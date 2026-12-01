"""
Moving-object detector used to filter SuperPoint keypoints.

The YOLO OBB detector (see ``detectors/``) finds road users in a full
resolution frame. Keypoints that fall inside a detected (slightly dilated)
oriented box are dropped before LightGlue matching, so vehicles and
pedestrians can never contribute correspondences to the registration.

Inference follows ``tile_infer.py`` from the OBB annotation loop: the frame is
cut into overlapping square tiles at native resolution (small vehicles vanish
if a 4K frame is simply downscaled to the network size), every tile is run
through the detector and the per-tile boxes are merged with rotated NMS.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[1]
    / "detectors"
    / "yolo26n-obb.pt"
)

# Feature entries that are indexed per keypoint (dim 1 of the batched dict).
_PER_KEYPOINT_KEYS = (
    "keypoints",
    "keypoint_scores",
    "descriptors",
)


def _tile_starts(
    length: int,
    tile: int,
    stride: int,
) -> list[int]:
    if length <= tile:
        return [0]

    starts = list(
        range(
            0,
            length - tile,
            stride,
        )
    )
    starts.append(
        length - tile
    )

    return starts


def _nms_rotated(
    boxes_xywhr: torch.Tensor,
    scores: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Greedy rotated NMS (ProbIoU); returns kept indices, best score first."""
    from ultralytics.utils.metrics import batch_probiou

    order = scores.argsort(
        descending=True
    )
    boxes = boxes_xywhr[
        order
    ]

    iou = batch_probiou(
        boxes,
        boxes,
    ).triu_(
        diagonal=1
    )

    keep = (
        iou.max(
            dim=0
        ).values
        < threshold
    ).nonzero().squeeze(
        -1
    )

    return order[
        keep
    ]


class MovingObjectDetector:
    """Tiled YOLO OBB detector returning polygons in full-frame pixels."""

    def __init__(
        self,
        weights: str | Path,
        device: torch.device,
        conf: float = 0.25,
        imgsz: int = 1024,
        tile: int = 1024,
        overlap: float = 0.25,
        nms_iou: float = 0.5,
        batch: int = 8,
        max_det: int = 1000,
        classes: list[int] | None = None,
    ):
        from ultralytics import YOLO

        weights = Path(
            weights
        )

        if not weights.is_file():
            raise FileNotFoundError(
                f"Detector weights not found: {weights}"
            )

        self.model = YOLO(
            str(weights)
        )
        self.device = device
        self.conf = float(
            conf
        )
        self.imgsz = int(
            imgsz
        )
        self.tile = int(
            tile
        )
        self.stride = max(
            1,
            int(
                self.tile
                * (
                    1.0
                    - overlap
                )
            ),
        )
        self.nms_iou = float(
            nms_iou
        )
        self.batch = int(
            batch
        )
        self.max_det = int(
            max_det
        )
        self.classes = classes
        fp16 = (
            device.type == "cuda"
        )
        # ultralytics >= 8.4 replaced ``half`` by ``quantize`` (16 = fp16,
        # 32 = fp32) and warns on every predict() call that still uses it;
        # older versions only know ``half``.
        from ultralytics.cfg import DEFAULT_CFG_DICT

        self.precision = (
            {"quantize": 16 if fp16 else 32}
            if "quantize" in DEFAULT_CFG_DICT
            else {"half": fp16}
        )

    @property
    def names(self) -> dict[int, str]:
        return self.model.names

    def detect(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (polygons [N, 4, 2] float32, confidences [N], classes [N])
        in the pixel coordinates of ``frame_bgr``.
        """
        height, width = frame_bgr.shape[:2]

        tiles = []
        origins = []

        for y0 in _tile_starts(
            height,
            self.tile,
            self.stride,
        ):
            for x0 in _tile_starts(
                width,
                self.tile,
                self.stride,
            ):
                tiles.append(
                    frame_bgr[
                        y0:y0 + self.tile,
                        x0:x0 + self.tile,
                    ]
                )
                origins.append(
                    (
                        x0,
                        y0,
                    )
                )

        boxes = []
        scores = []
        classes = []
        polygons = []

        for start in range(
            0,
            len(tiles),
            self.batch,
        ):
            batch_tiles = tiles[
                start:start + self.batch
            ]
            batch_origins = origins[
                start:start + self.batch
            ]

            results = self.model.predict(
                batch_tiles,
                imgsz=self.imgsz,
                conf=self.conf,
                device=str(
                    self.device
                ),
                max_det=self.max_det,
                classes=self.classes,
                verbose=False,
                **self.precision,
            )

            for result, (x0, y0) in zip(
                results,
                batch_origins,
            ):
                if (
                    result.obb is None
                    or len(result.obb) == 0
                ):
                    continue

                xywhr = result.obb.xywhr.clone()
                xywhr[
                    :,
                    0,
                ] += x0
                xywhr[
                    :,
                    1,
                ] += y0

                poly = result.obb.xyxyxyxy.clone()
                poly[
                    ...,
                    0,
                ] += x0
                poly[
                    ...,
                    1,
                ] += y0

                boxes.append(
                    xywhr
                )
                scores.append(
                    result.obb.conf.clone()
                )
                classes.append(
                    result.obb.cls.clone()
                )
                polygons.append(
                    poly
                )

        if not boxes:
            return (
                np.empty(
                    (0, 4, 2),
                    dtype=np.float32,
                ),
                np.empty(
                    0,
                    dtype=np.float32,
                ),
                np.empty(
                    0,
                    dtype=np.int32,
                ),
            )

        boxes_t = torch.cat(
            boxes
        )
        scores_t = torch.cat(
            scores
        )
        classes_t = torch.cat(
            classes
        )
        polygons_t = torch.cat(
            polygons
        )

        keep = _nms_rotated(
            boxes_t,
            scores_t,
            self.nms_iou,
        )

        return (
            polygons_t[
                keep
            ].float().cpu().numpy().astype(
                np.float32,
                copy=False,
            ),
            scores_t[
                keep
            ].float().cpu().numpy().astype(
                np.float32,
                copy=False,
            ),
            classes_t[
                keep
            ].cpu().numpy().astype(
                np.int32,
                copy=False,
            ),
        )


def polygons_to_mask(
    polygons_original: np.ndarray,
    shape_hw: tuple[int, int],
    sx: float,
    sy: float,
    margin_px: float,
) -> np.ndarray:
    """
    Rasterize polygons (original-frame pixels) into a boolean mask in the
    inference-resolution frame, grown by ``margin_px`` original pixels.
    """
    mask = np.zeros(
        shape_hw,
        dtype=np.uint8,
    )

    if len(polygons_original):
        scaled = polygons_original.astype(
            np.float64
        ).copy()
        scaled[
            ...,
            0,
        ] *= sx
        scaled[
            ...,
            1,
        ] *= sy

        cv2.fillPoly(
            mask,
            [
                np.round(
                    polygon
                ).astype(
                    np.int32
                )
                for polygon in scaled
            ],
            1,
        )

        radius = int(
            round(
                margin_px
                * (
                    sx
                    + sy
                )
                * 0.5
            )
        )

        if radius > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (
                    2 * radius + 1,
                    2 * radius + 1,
                ),
            )
            mask = cv2.dilate(
                mask,
                kernel,
            )

    return mask.astype(
        bool
    )


def filter_features_by_mask(
    features: dict,
    mask: np.ndarray,
) -> tuple[dict, int]:
    """
    Drop keypoints that lie inside ``mask`` (inference-resolution pixels).

    Returns (filtered features, number of removed keypoints). The batched
    ``[1, N, ...]`` layout and ``image_size`` are preserved.
    """
    keypoints = features[
        "keypoints"
    ]
    count = int(
        keypoints.shape[
            1
        ]
    )

    if count == 0 or not mask.any():
        return (
            features,
            0,
        )

    mask_h, mask_w = mask.shape

    xy = keypoints[
        0
    ].round().long()
    xs = xy[
        :,
        0,
    ].clamp(
        0,
        mask_w - 1,
    ).cpu().numpy()
    ys = xy[
        :,
        1,
    ].clamp(
        0,
        mask_h - 1,
    ).cpu().numpy()

    keep_np = ~mask[
        ys,
        xs,
    ]
    removed = int(
        count
        - keep_np.sum()
    )

    if removed == 0:
        return (
            features,
            0,
        )

    keep = torch.from_numpy(
        keep_np
    ).to(
        keypoints.device
    )

    filtered = dict(
        features
    )

    for key in _PER_KEYPOINT_KEYS:
        if key in filtered:
            filtered[
                key
            ] = features[
                key
            ][
                :,
                keep,
            ]

    return (
        filtered,
        removed,
    )
