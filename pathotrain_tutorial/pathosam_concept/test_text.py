"""Score zero-shot SAM 3 or a concept checkpoint on a split with ConceptTask's validation
(text F1 at mask IoU 0.5, per score threshold): python test_text.py concept.yaml test out.json [best.ckpt]"""
import json, sys
import torch
from torch.utils.data import DataLoader
from pathotrain.engine import load_config
from pathotrain.pathosam.model import ConceptSam
from pathotrain.pathosam.task import ConceptTask
from pathotrain.pathosam.train import build_dataset, load_model

cfg_path, split, out = sys.argv[1:4]
cfg = load_config(cfg_path)
model = load_model(sys.argv[4])[0] if len(sys.argv) > 4 else ConceptSam()
task = ConceptTask(model, **cfg["task"]).cuda().eval()
cfg["data"][split] = {**cfg["data"]["val"], **{k: v.replace("/val/", f"/{split}/") for k, v in cfg["data"]["val"].items() if isinstance(v, str)}}
# One pass: counts per threshold (score x presence), so calibration shows separately.
thresholds = (0.2, 0.3, 0.4, 0.5, 0.6)
counts = {th: None for th in thresholds}
for x, t in DataLoader(build_dataset(cfg, split), batch_size=8, num_workers=8):
    for th in thresholds:
        task.threshold, task.counts = th, counts[th] or task.counts
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            task.validation_step((x.cuda(), {k: v.cuda() for k, v in t.items()}))
        counts[th], task.counts = task.counts, {k: __import__("numpy").zeros(3) for k in task.phrases}
metrics = {}
for th in thresholds:
    task.counts = counts[th]
    metrics |= {f"{k}@{th}": v for k, v in task.compute_metrics().items()}
print(json.dumps(metrics, indent=2))
open(out, "w").write(json.dumps(metrics, indent=2) + "\n")
