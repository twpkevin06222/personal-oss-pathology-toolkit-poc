# Cell segmentation ablation on PanNuke

This folder compares four ways to find and type nuclei in H&E tiles: three trained models
and SAM 3 with no training. All four are scored on the same PanNuke test split with the
same panoptic quality (PQ) code from `pathotrain.cellseg`.

| Setup | Model | What trains |
|---|---|---|
| `hovernet` | HoVer-Net: pre-activation ResNet-50 (timm ImageNet weights) and HoVer-Net decoder | everything |
| `cellvit-midnight` | CellViT on midnight-12k (DINOv2 ViT-g/14, 1.1B parameters) | the decoder; the encoder is frozen |
| `cellvit-sam3-lora` | CellViT on SAM 3's image encoder (ViT-L/14, 446M parameters) | the decoder and LoRA adapters (rank 8) on the encoder |
| `prompted` | SAM 3 as released, prompted with one text per nucleus type | nothing (zero-shot) |

## Results (test split, 1,589 tiles)

| Setup | Binary PQ | Multi-class PQ | DQ | SQ |
|---|---|---|---|---|
| `hovernet` | 0.631 | 0.512 | 0.795 | 0.827 |
| `cellvit-midnight` | **0.637** | 0.527 | 0.795 | 0.822 |
| `cellvit-sam3-lora` | 0.630 | **0.530** | 0.793 | 0.823 |
| `prompted`, type prompts, threshold 0.6 | 0.575 | 0.413 | 0.740 | 0.836 |
| SAM 3 zero-shot, prompt "cell", threshold 0.5 (`zs_test.json`) | 0.626 | none (untyped) | 0.783 | 0.826 |

PQ per nucleus type on test:

| Setup | 1 inflammatory | 2 connective | 3 necrosis | 4 epithelial | 5 neoplastic |
|---|---|---|---|---|---|
| `hovernet` | 0.574 | 0.455 | **0.354** | 0.580 | 0.597 |
| `cellvit-midnight` | 0.578 | **0.476** | 0.326 | **0.634** | **0.618** |
| `cellvit-sam3-lora` | **0.586** | 0.473 | 0.348 | 0.631 | 0.612 |
| `prompted` | 0.552 | 0.235 | 0.147 | 0.513 | 0.618 |

What the metrics mean:

- **Binary PQ** treats every nucleus as one class and averages PQ over tiles, as PanNuke
  does.
- **Multi-class PQ** is CoNIC's PQ+: each type's PQ over the whole split, averaged over the
  five types. Published PanNuke results average per tissue instead, so they don't compare
  directly.
- **DQ** is detection quality and **SQ** is segmentation quality, both for binary nuclei.

## Findings

- The three trained models are close. CellViT on SAM 3 with LoRA and CellViT on
  midnight-12k are tied (multi-class PQ 0.530 vs 0.527, one seed), and HoVer-Net is a
  little behind (0.512). SAM 3's encoder is less than half the size of midnight-12k.
- Zero-shot SAM 3 finds nuclei almost as well as the trained models when prompted with
  "cell" (binary PQ 0.626). It types them much worse (multi-class PQ 0.413). It matches the
  trained models on neoplastic nuclei but is weak on connective (0.235) and necrosis (0.147).
- Prompt wording matters. SAM 3 finds almost nothing for "nucleus", and "neoplastic
  cell" works far better than "tumor cell". The prompts in `prompted.yaml` were chosen by
  looking at 16 val tiles, and the score threshold was chosen on the whole val split.

## Setup

- **Data:** `/home/kevinteng/Desktop/dataset/pannuke_split`, 256 px tiles at about
  0.25 µm/px: 5,675 train, 637 val and 1,589 test tiles. The instance masks in this
  conversion are 1 px nucleus outlines, so the configs set `contours: true` to derive
  instance ids from them.
- **Label order:** 1 inflammatory, 2 connective, 3 necrosis (dead), 4 non-neoplastic epithelial,
  5 neoplastic. This conversion moved PanNuke's neoplastic channel (0) to label 5; the
  other types keep their channel number. Confirmed 2026-11-11: each label's nucleus count in
  the train split is within about 2% of PanNuke's published total for that type (scaled to
  the split), and sample nuclei look right. The configs here ran without class names, so
  their logs say `pq_1` to `pq_5` in this order.
- **Training:** up to 40 epochs, AdamW at learning rate 1e-3 with 1 warmup epoch and
  cosine decay, batch size 16, bf16. Early stopping stops a run if val multi-class PQ
  doesn't improve for 8 epochs. `best.ckpt` is the epoch with the best val multi-class PQ
  (`hovernet` 0.505, `cellvit-midnight` 0.528, `cellvit-sam3-lora` 0.522).
- **Run times on one RTX 5090:**
  - `hovernet`: 40 epochs in 140 min.
  - `cellvit-midnight`: stopped early after 35 epochs, 64 min.
  - `cellvit-sam3-lora`: 40 epochs in 91 min.
  - `prompted`: about 7 min for the test split.
- **Code:** the runs used pathotrain on the `dev` branch at commit `2c4e02a`, plus
  `cellseg/prompted.py`, committed afterwards in `2e1602c`. The dataset class has since
  been renamed (`InstanceTileFolderDataset` in `pathotrain.dataloader`); the configs
  don't name it, so they still run.

## Rerunning

```bash
./run_all.sh   # zero-shot SAM 3 on val and test, then trains and test-scores the three models
```

The script uses this repo's `.venv`, and every config writes into this folder. To
score one checkpoint again:

```bash
env -u PYTHONPATH uv run python -m pathotrain.cellseg.eval \
    /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/cellvit-sam3-lora/checkpoints/best.ckpt \
    --split test
```

Browse the runs in MLflow:

```bash
env -u PYTHONPATH uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Files

| File or folder | Contents |
|---|---|
| `run_all.sh` | Reruns every experiment |
| `<setup>.yaml` | Config of each setup |
| `<setup>/` | Run folder: `checkpoints/best.ckpt` and `last.ckpt`, `train.log`, per-epoch CSV logs, the config as run |
| `<setup>.test.json`, `prompted_val.json`, `prompted_test.json` | Metrics |
| `<setup>.log`, `<setup>.eval.log`, `prompted_*.log` | Training and evaluation output |
| `sam3_zeroshot.py`, `zs_val.json`, `zs_test.json` | The first, exploratory zero-shot script, which also tried the single prompts "cell", "cells" and "dark purple nucleus". `pathotrain.cellseg.prompted` replaces it and gives the same numbers |
| `mlflow.db`, `mlruns/` | MLflow store for all runs |

## Licences

- **SAM 3** (`cellvit-sam3-lora` and `prompted`) uses Meta's gated `facebook/sam3` weights
  under the SAM License. Commercial use is allowed, but anything you distribute that's
  built on them, such as `cellvit-sam3-lora`'s checkpoints, must go out under the SAM
  License with a copy of it.
- **midnight-12k** is MIT.
- **timm's ResNetV2-50 ImageNet weights**, used by `hovernet`, are Apache-2.0.
- **PanNuke** is CC BY-NC-SA 4.0, so every model trained here is limited to non-commercial
  use.
