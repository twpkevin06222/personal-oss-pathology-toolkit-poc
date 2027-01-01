"""Short lr sweep: 400 steps per lr from zero-shot SAM 3, text F1 on 64 val tiles."""
import sys, time, torch
from torch.utils.data import DataLoader, Subset
from pathotrain.engine import load_config
from pathotrain.pathosam.model import ConceptSam
from pathotrain.pathosam.task import ConceptTask
from pathotrain.pathosam.train import build_dataset

cfg = load_config(sys.argv[1])
val = DataLoader(Subset(build_dataset(cfg, "val"), range(64)), batch_size=8)
val = [(x.cuda(), {k: v.cuda() for k, v in t.items()}) for x, t in val]
base = ConceptSam().cuda()
init = {k: v.clone() for k, v in base.state_dict().items()}

def score(task):
    task.model.eval(); out = {}
    for th in (0.3, 0.5):
        task.threshold = th
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            for b in val: task.validation_step(b)
        out[th] = round(task.compute_metrics()["val/text_f1"], 3)
    task.model.train(); return out

for lr in map(float, sys.argv[2:]):
    base.load_state_dict(init)
    torch.manual_seed(0)
    task = ConceptTask(base, **{**cfg["task"], "lr": lr})
    opt, _ = task.configure_optimizers(1, 1)
    train = DataLoader(build_dataset(cfg, "train", train=True), batch_size=4, shuffle=True, num_workers=8)
    t0, logs_sum = time.time(), {}
    task.model.train()
    for i, (x, t) in enumerate(train):
        with torch.autocast("cuda", torch.bfloat16):
            loss, logs = task.training_step((x.cuda(), {k: v.cuda() for k, v in t.items()}))
        opt.zero_grad(); loss.backward(); opt.step()
        if i >= 300:
            for k, v in logs.items(): logs_sum[k] = logs_sum.get(k, 0) + v.item() / 100
        if i == 399: break
    print(f"lr {lr:g}: f1 {score(task)}, last-100 losses", {k: round(v, 3) for k, v in logs_sum.items()}, f"{time.time()-t0:.0f}s", flush=True)
