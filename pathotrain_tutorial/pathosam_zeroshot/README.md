# Zero-shot SAM 3 interactive segmentation on PanNuke

How well does SAM 3, with no training, segment a nucleus when an annotator boxes or clicks
it, or find all nuclei of a type from one example box? Prompts are simulated from the
ground truth with `pathotrain.pathosam.eval`. The results are the baseline that fine-tuning
SAM 3 (`pathosam`) has to beat.

## Results (test split: 1,589 tiles, 38,063 nuclei)

### SAM 3 point and box model (`Sam3TrackerModel`), one nucleus per prompt

| Prompt | Mean IoU |
|---|---|
| Exact box | 0.868 |
| Box, sides jittered by up to 5% | 0.865 |
| Box, sides jittered by up to 10% | 0.855 |
| 1 click (the nucleus centre) | 0.748 |
| 2 clicks | 0.825 |
| 3 clicks | 0.855 |
| 5 clicks | 0.881 |
| 10 clicks | 0.908 |
| 20 clicks | 0.927 |

| Target IoU | Mean clicks to reach it | Never reached in 20 clicks |
|---|---|---|
| 85% | 3.7 | 3.0% of nuclei |
| 90% | 7.4 | 14.5% of nuclei |

### SAM 3 concept model (`Sam3Model`), one example box per type in each tile

The score threshold was chosen on val (0.6). For comparison, the cellseg models from
`cellseg_ablation` were trained on the PanNuke train split.

| Setup | Binary PQ | Multi-class PQ | Inflammatory | Connective | Necrosis | Epithelial | Neoplastic |
|---|---|---|---|---|---|---|---|
| **SAM 3, one example box + text per type** (threshold 0.5) | **0.660** | **0.544** | 0.607 | 0.470 | 0.353 | 0.656 | 0.631 |
| SAM 3, one example box per type | 0.640 | 0.473 | 0.473 | 0.430 | 0.254 | 0.612 | 0.598 |
| SAM 3, one text prompt per type (zero-shot) | 0.575 | 0.413 | 0.552 | 0.235 | 0.147 | 0.513 | 0.618 |
| CellViT on SAM 3 + LoRA (trained) | 0.630 | 0.530 | 0.586 | 0.473 | 0.348 | 0.631 | 0.612 |
| CellViT on midnight-12k (trained) | 0.637 | 0.527 | 0.578 | 0.476 | 0.326 | 0.634 | 0.618 |

Val and test agree within 0.01 on every tracker metric and within 0.02 on the example-box
PQ at threshold 0.6. On val, the example boxes peak at 0.6: binary PQ 0.588, 0.626, 0.640,
0.600 and 0.476 at thresholds 0.4 to 0.8.

## Findings

- **A box is the best single prompt.** It gives IoU 0.87 against 0.75 for one click, and
  holds up when it's drawn loosely (0.855 with 10% jitter).
- **Clicks converge slowly.** 85% IoU takes about 4 clicks, 90% takes about 7, and one
  nucleus in seven never reaches 90% within 20. The 85 to 90% gap is boundary precision on
  small objects, which fine-tuning on nuclei should improve most.
- **One example box per type finds nuclei as well as the trained models** (binary PQ 0.640
  vs 0.630 to 0.637), and types them better than text prompts do (multi-class PQ 0.473 vs
  0.413). It's still 0.06 behind the trained models on typing, weakest on necrosis.
- **Text and example box together are the best zero-shot setup** (binary PQ 0.660,
  multi-class PQ 0.544, on test). They match or beat the trained CellViTs on every type
  except connective, which is level. The text mostly fixes types the box alone confused:
  inflammatory 0.473 to 0.607, necrosis 0.254 to 0.353. Threshold 0.5 was chosen on val
  (val 0.659 / 0.539).
- **Caveat on the example boxes:** the example nucleus is the annotator's own box, so it
  counts as found (one per type per tile, out of about 24 nuclei per tile). Text prompts
  get no such help.

## Setup

- **Data:** `/home/kevinteng/Desktop/dataset/pannuke_split` val (637 tiles) and test
  (1,589). Tiles are 256 px at about 0.25 µm/px, and SAM 3 resizes them to 1008 px.
  Instance ids are derived from the conversion's outline masks (`contours: true`). Nuclei
  under 10 px are not prompted.
- **Label order:** 1 inflammatory, 2 connective, 3 necrosis, 4 epithelial, 5 neoplastic.
- **Prompts** (`pathotrain.pathosam.prompts`):
  - a box from each nucleus mask;
  - the first click at the nucleus's deepest pixel;
  - each corrective click at the deepest pixel of the missed or extra region, whichever is
    deeper (RITM's NoC protocol), with the previous mask fed back each round.
- **Example boxes:** the box of one random nucleus of each type present (seed 0). Every
  detection takes that type, and overlaps go to the higher score.
- **Model:** `facebook/sam3` at revision `3c879f39`, fp32 for the tracker, bf16 for the
  concept model.
- **Hardware and time:** one RTX 5090; 8 min for val, 19 min for test.
- **Code:** pathotrain `dev` at `dfb1297`, which added `pathotrain/pathosam`.

## Rerunning

```bash
./run_all.sh   # val then test, writing val.json / test.json and their logs here
```

## Files

| File | Contents |
|---|---|
| `zeroshot.yaml` | The config, from `pathosam/configs/zeroshot.example.yaml` |
| `run_all.sh` | Runs val and test |
| `val.json`, `test.json` | Every metric, keyed `<split>/<evaluation>/<metric>` |
| `zeroshot_text.yaml`, `val_text.json`, `test_text.json` | Example boxes with text prompts (`exemplar_text`), pathotrain `39f1839` |
| `val.log`, `test.log` | Run output |

## Licence

SAM 3's weights are under the SAM License; PanNuke is CC BY-NC-SA 4.0.
