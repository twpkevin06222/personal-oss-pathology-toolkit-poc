# Tissue segmentation on TIGER

Trains a model that labels seven tissue types on breast cancer slides: a SegFormer decoder on
the midnight-12k encoder, with 224 px tiles at 0.5 mpp.

Set up the environment first: see the [main README](../../README.md). Run every command below
from this folder. `uv run` finds the repo's `.venv`; if another environment is active, run
`deactivate` first.

| File or folder | What it is |
|---|---|
| `preprocess_segmentation.py` | Splits the slides into train and val, converts the annotations to GeoJSON |
| `config.yaml` | Model, training and data settings |
| `train.py` | Starts the training |
| `runs/`, `mlflow.db`, `mlruns/` | Written by the training |

## 1. Prepare the data

Download the training data from the [TIGER challenge](https://tiger.grand-challenge.org/Home/).
This tutorial uses `wsirois/wsi-level-annotations`: the slides in `images/` and the
annotations in `annotations-tissue-bcss-xmls/`.

Set `wsi_dir`, `wsa_dir` and `output_dir` at the top of `preprocess_segmentation.py`, then:

```bash
uv run python preprocess_segmentation.py
```

**This moves the slides** out of `images/` into `output_dir`; it does not copy them. Slides
without an annotation stay where they are. The split is 80/20 by slide: 97 train and 25 val
slides here.

## 2. Train

Set the `slides` and `annotations` folders under `data:` in `config.yaml`, then:

```bash
uv run python train.py config.yaml
```

Continue a stopped run:

```bash
uv run python train.py config.yaml --resume runs/TIGER_seg_exp01/checkpoints/last.ckpt
```

- **New experiment:** change `name` and `output_dir` in the config. A changed config is refused
  in an existing run folder, but the same config runs again and replaces its checkpoints.
- **Out of GPU memory:** lower `batch_size` under `loader:`.
- **Rare classes:** `config.yaml` has a commented-out `sampling:` section that draws them more
  often.

The run folder gets `checkpoints/best.ckpt` (highest `val/miou`), `checkpoints/last.ckpt`,
`train.log` and the metrics of each epoch as CSV. To browse the runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## 3. Evaluate

```bash
uv run python -m pathotrain.segmentation.eval runs/TIGER_seg_exp01/checkpoints/best.ckpt --split val
```

Result of `TIGER_seg_exp01`. It stopped early after 26 of 50 epochs, about 70 minutes on an
RTX 5090; the best epoch was 16.

| Class | IoU on val |
|---|---:|
| Invasive tumor | 0.594 |
| Tumor-associated stroma | 0.632 |
| In-situ tumor | 0.217 |
| Healthy glands | 0.234 |
| Necrosis not in-situ | 0.679 |
| Inflamed stroma | 0.655 |
| Rest | 0.582 |
| **Mean of the seven classes** | **0.513** |

The mean including background is 0.478. These scores are optimistic, because the best epoch was
picked on the same val slides and there is no separate test split. In-situ tumor and healthy
glands are rare in the training data, and their scores jump around between epochs.

## Next step

[`pathoinfer_seg`](../../pathoinfer_tutorial/pathoinfer_seg/README.md) exports `best.ckpt` and
runs it on whole slides.
