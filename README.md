# Football Action Detection Using YOLO11

A pretrained **YOLO11n** model is fine-tuned to detect three football actions — **challenge**, **play**, **throwin** — in images and video frames.

Everything runs from a single notebook:
[football_action_detection_yolo11.ipynb](football_action_detection_yolo11.ipynb)

## Results

Trained for 20 epochs (~17 minutes on an RTX 3050 Laptop GPU, batch 16, imgsz 640).

| Metric | Value |
|---|---|
| Precision | 0.8433 |
| Recall | 0.8210 |
| mAP50 | 0.8743 |
| mAP50-95 | 0.6477 |

Weights: `runs/football_yolo11n/weights/best.pt`
Curves and confusion matrix: `runs/football_yolo11n/*.png`

## Dataset

[Football Action Detection](https://www.kaggle.com/datasets/wadzim/football-action-detection)
(Kaggle, derived from DFL competition data), annotated in **LabelMe** format.

| | |
|---|---|
| Image / annotation pairs | 4501 |
| Boxes | 4501 (exactly one rectangle per image) |
| Image size | all 1920x1080 |
| Classes | `play` 2789, `challenge` 1314, `throwin` 398 |
| Split (seed 42) | train 3150 / val 900 / test 451 |

Two quirks the notebook handles automatically:

- 14 shapes are labelled `"c"` — a typo for `challenge` (they all sit inside `challenge/`).
  A printed `LABEL_FIX` map corrects them instead of creating a bogus 4th class.
- Every JSON's `imagePath` is the original author's absolute Linux path, so it never resolves.
  The image lookup falls back to matching the JSON's own filename.

## Folder layout

```
Footbalvision/
├── football_action_detection_yolo11.ipynb   the whole project
├── footbal/action_data/                     raw dataset (challenge/ play/ throwin/)
├── models/yolo11n.pt                        pretrained weights (transfer learning start)
├── football_yolo/                           generated YOLO-format dataset + data.yaml
├── runs/football_yolo11n/                   training results, curves, best.pt
├── runs/video_demo/                         annotated output videos (.mp4)
└── *.mp4                                    input videos for section 13
```

`football_yolo/` and `runs/` are generated — delete them and the notebook rebuilds both.

## How to run

**Locally (VS Code / Jupyter)**

1. Kernel: Python 3.12 (`python3`).
2. Skip the `!pip install` cell if `ultralytics` is already installed.
3. Run All. Training takes ~17 min on a 4 GB GPU; the cell auto-retries at batch 8 then 4 if
   the GPU runs out of memory.

**Google Colab**

1. Runtime → Change runtime type → **T4 GPU**.
2. Run the install cell, then upload the dataset (the Kaggle API cell in section 3 is
   optional and needs your own `kaggle.json` — no credentials are stored in the notebook).
3. `DATASET_DIR` auto-detects the dataset folder; `ROOT` becomes `/content`.

**Video demo (section 13)** — drop any `.mp4` / `.avi` / `.mov` / `.mkv` into the project
root and re-run the cell. Every video found is processed and written to
`runs/video_demo/<name>_detected.mp4`.

## Pipeline

```
LabelMe JSON  →  YOLO .txt labels  →  70/20/10 split  →  data.yaml
                                                            ↓
                       yolo11n.pt (pretrained)  →  fine-tune 20 epochs
                                                            ↓
                        evaluation  →  test images  →  video frames
```

Per frame: image → YOLO11n → feature extraction → detection → action class + bounding box +
confidence.

## Limitations

- The dataset is image-based, not temporal video data, so predictions are **frame-level** —
  each frame is judged on its own with no memory of previous frames. This is not temporal
  action spotting.
- A single frame may not carry enough context to separate similar actions.
- Boxes cover roughly 0.2% of a 1920x1080 frame (median ~53x67 px), shrinking to ~20 px at
  `imgsz=640`. Raising `imgsz` to 960 helps if the GPU allows.

## Future scope

Real-time detection · player tracking · ball tracking · temporal action recognition ·
more action classes · larger datasets.
