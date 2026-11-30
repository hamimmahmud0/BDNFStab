# BDNFStab

Fixed-reference stabilization of stationary nadir drone video, with a
moving-object keypoint filter.

It is derived from [costab / lgstab](https://github.com/hamimmahmud0/costab):
SuperPoint + LightGlue register sampled frames directly against one fixed
reference frame, and intermediate frames are interpolated from those absolute
registrations (no sequential transform chaining).

**What is new:** a YOLO OBB detector (`detectors/yolo26n-obb.pt`) finds
vehicles, pedestrians and other road users. SuperPoint keypoints that fall
inside a detected (slightly grown) oriented box are removed from both the
reference and the current frame *before* LightGlue matching, so moving objects
never contribute correspondences. RANSAC no longer has to reject them as
outliers.

The detector runs the same way as the OBB annotation loop's `tile_infer.py`:
overlapping 1024 px tiles at native resolution, rotated NMS to merge boxes.

## Install

```bash
python -m pip install -e .
```

Needs Python 3.10+, FFmpeg on `PATH`, and a CUDA PyTorch (or `--devices cpu`).
`ultralytics` is required for the detector.

## Usage

```bash
bdstab -i video.mp4 -r run01 --devices cuda:0 --crf 14

# same run without the detector filter, for an A/B comparison
bdstab -i video.mp4 -r run01_nofilter --devices cuda:0 --crf 14 --no-detector-filter
```

Detector options: `--detector`, `--det-conf`, `--det-margin` (box growth in
original pixels), `--det-tile`, `--det-overlap`, `--det-nms`, `--det-batch`,
`--det-imgsz`, `--det-classes`. Every other option is inherited from lgstab
(`bdstab --help`).

Outputs go to `runs/<run-name>/`: everything lgstab writes (`stabilized.mp4`,
`motion_inliers_outliers.mp4`, `stabilization.npz`, `stabilization.yaml`) plus
`detector_reference.png`, the reference frame with the detected boxes drawn.
`stabilization.npz` also holds `sample_detections` and
`sample_filtered_keypoints`; `stabilization.yaml` has a `detector_filter`
section.

## Colab

[Open `notebooks/stabilize_colab.ipynb` in Colab](https://colab.research.google.com/github/hamimmahmud0/BDNFStab/blob/worktree-detector-filtered-stab/notebooks/stabilize_colab.ipynb).
Pick a GPU runtime, add a Colab secret `HF_TOKEN` (read access, only used to
download the video) and run all cells. It clones this repo, downloads the video,
runs `bdstab --crf 14` and shows the result in the notebook: the detector
reference frame, the stabilization stats and a short side-by-side clip
(original | stabilized). Nothing is uploaded; the full outputs stay in
`/content/runs/<run>/` until the runtime is disconnected.

## Kaggle

`kernels/stabilize/` is the Kaggle launcher (staged runner, Telegram progress,
upload to a Hugging Face bucket). Copy `config.yaml.example` to `config.yaml`,
fill in the tokens, then run `kernels/stabilize/push`.
