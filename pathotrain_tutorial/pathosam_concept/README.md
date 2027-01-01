# pathosam concept fine-tuning (text prompts), PanNuke

SAM 3's `Sam3Model` fine-tuned on text prompts with `pathotrain.pathosam.train` (`task_type: concept`, commit 17fa9d9 plus lr default 1e-5).
The phrases were "cell" (every nucleus) and "neoplastic cell" (type 5).
- `run_all.sh`: trains, then scores the test split (1,589 tiles).
- `test_text.py`: text F1 at mask IoU 0.5, at each score threshold (score x presence).
- `lr_sweep.py`: the 400-step lr sweep.

## Runs
- `run_lr1e-4/`: lr 1e-4. After one epoch, val F1 fell from 0.78 zero-shot to 0.02 and scores sank below 0.5. Stopped.
- Sweep, 400 steps, 64 val tiles, F1 at 0.5: 1e-4 0.557, 1e-5 0.806, 2e-6 0.810 (zero-shot 0.776).
- `run/`: lr 1e-5, 10 epochs, 86 min, 4 tiles per step, about 10 GB.
  - Best val F1 at 0.5 was 0.736 (epoch 4); `best.ckpt` is that epoch.

## Test (1,589 tiles): F1 / precision / recall, then F1 for cell and neoplastic cell

| threshold | zero-shot | fine-tuned |
|---|---|---|
| 0.3 | 0.637 / 0.496 / 0.891; 0.700, 0.524 | 0.775 / 0.711 / 0.850; 0.793, 0.731 |
| 0.4 | 0.715 / 0.614 / 0.857; 0.761, 0.624 | **0.798** / 0.829 / 0.769; 0.818, 0.745 |
| 0.5 | **0.754** / 0.711 / 0.803; 0.784, 0.691 | 0.748 / 0.903 / 0.638; 0.777, 0.669 |
| 0.6 | 0.749 / 0.789 / 0.713; 0.761, 0.724 | 0.669 / 0.950 / 0.470; 0.669, 0.518 |

At each model's best threshold, fine-tuning gains 0.044 F1: 0.798 at 0.4 against 0.754 at 0.5.
Per phrase, "cell" goes from 0.784 to 0.818 and "neoplastic cell" from 0.724 to 0.745.
The focal score loss moves the best threshold from 0.5 down to 0.4. At a fixed 0.5, fine-tuning is level with zero-shot or slightly below it.
Serving should use 0.4 with this checkpoint.
Licence: SAM License, and non-commercial because it is trained on PanNuke (CC BY-NC-SA).

## Serving folder (`serving/`, 3.4 GB)
The folder holds the fine-tuned tracker (`pathosam_finetune/run/checkpoints/best.ckpt`) and this run's `best.ckpt`, merged into one SAM 3 checkpoint by `pathosam.export --checkpoint ... --concept-checkpoint ... --mpp 0.25 --name pathosam-pannuke`; the log is `export.log`.
- Loaded with `from_pretrained`, every weight of both checkpoints matches: 1,468 for the detector and 685 for the tracker.
- The card's vocabulary is "cell" (nucleus, nuclei) as class 0 and "neoplastic cell" (tumour cell, tumor cell) as class 5.
- Serve it with `SAM3_TEXT_THRESHOLD=0.4`; patholamina's default is 0.5.
- Registered on 2026-11-30 in patholamina's Compose MLflow (http://localhost:5000) as `pathosam-pannuke` version 1, `models:/pathosam-pannuke/1`, with no alias.
  - Registered with `patholamina/infra/scripts/register_model.py`; the run id is `997ef5c54ee84900a96b07f732d685d5`.
