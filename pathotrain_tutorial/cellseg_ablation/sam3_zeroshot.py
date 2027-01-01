"""Zero-shot SAM 3 (text prompts) on PanNuke val, scored with pathotrain's PQ.

python sam3_zeroshot.py OUT_JSON [--limit N]
"""

import argparse
import json
import time

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from pathotrain.cellseg.instances import instance_types
from pathotrain.cellseg.task import PanopticQuality
from pathotrain.dataloader import InstanceTileFolderDataset

REV = "3c879f39826c281e95690f02c7821c4de09afae7"
DATA = "/home/kevinteng/Desktop/dataset/pannuke_split"
BINARY = ["cell", "cells", "dark purple nucleus"]
# Guessed label order of this conversion (see the report): 1..5.
TYPES = {
    1: "inflammatory cell",
    2: "connective tissue cell",
    3: "dead cell",
    4: "epithelial cell",
    5: "neoplastic cell",
}
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]
MIN_SIZE = 10


def paint(dets, shape):
    """Instance map and per-id type from (score, mask, type) detections: higher scores
    claim pixels first; leftovers under MIN_SIZE px are dropped."""
    inst = np.zeros(shape, np.int32)
    types = [0]
    for score, mask, t in sorted(dets, key=lambda d: -d[0]):
        free = mask & (inst == 0)
        if free.sum() < MIN_SIZE:
            continue
        types.append(t)
        inst[free] = len(types) - 1
    return inst, np.array(types)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    ROOT = f"{DATA}/{args.split}"
    ds = InstanceTileFolderDataset(
        f"{ROOT}/images", f"{ROOT}/inst_masks", f"{ROOT}/sem_masks",
        image_prefix="img_", instance_prefix="inst_", type_prefix="sem_", contours=True,
    )
    n = min(len(ds), args.limit or len(ds))
    device = "cuda"
    processor = Sam3Processor.from_pretrained("facebook/sam3", revision=REV)
    model = Sam3Model.from_pretrained("facebook/sam3", revision=REV).to(device).eval()

    prompts = BINARY + list(TYPES.values())
    text = {}
    for p in prompts:
        t = processor(text=[p], return_tensors="pt").to(device)
        text[p] = (t["input_ids"], t["attention_mask"])

    # metrics[(prompt or "types", threshold)] -> PanopticQuality
    metrics = {(p, th): PanopticQuality(6) for p in BINARY + ["types"] for th in THRESHOLDS}
    counts = {(p, th): 0 for p in BINARY + ["types"] for th in THRESHOLDS}
    true_count = 0
    start = time.time()
    for b0 in range(0, n, args.batch):
        idx = range(b0, min(n, b0 + args.batch))
        images = [Image.open(ds.samples[i][0]).convert("RGB") for i in idx]
        targets = [ds[i][1] for i in idx]
        pix = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            vision = model.get_vision_features(pixel_values=pix)
            dets = {}  # prompt -> per image list of (score, mask)
            for p in prompts:
                ids, att = text[p]
                out = model(
                    vision_embeds=vision,
                    input_ids=ids.expand(len(images), -1),
                    attention_mask=att.expand(len(images), -1),
                )
                res = processor.post_process_instance_segmentation(
                    out, threshold=min(THRESHOLDS), mask_threshold=0.5,
                    target_sizes=[img.size[::-1] for img in images],
                )
                dets[p] = [
                    list(zip(r["scores"].float().cpu().numpy(), r["masks"].bool().cpu().numpy()))
                    for r in res
                ]
        for j, tgt in enumerate(targets):
            true = tgt["inst"].numpy()
            true_types = instance_types(true, tgt["type"].numpy(), 6)
            true_count += len(np.unique(true)) - 1
            for th in THRESHOLDS:
                for p in BINARY:
                    d = [(s, m, 1) for s, m in dets[p][j] if s >= th]
                    inst, ty = paint(d, true.shape)
                    metrics[(p, th)].update(true, true_types, inst, ty)
                    counts[(p, th)] += inst.max()
                d = [(s, m, t) for t, p in TYPES.items() for s, m in dets[p][j] if s >= th]
                inst, ty = paint(d, true.shape)
                metrics[("types", th)].update(true, true_types, inst, ty)
                counts[("types", th)] += inst.max()
        if b0 % (args.batch * 10) == 0:
            print(f"{b0 + len(idx)}/{n} tiles, {time.time() - start:.0f}s", flush=True)

    rows = []
    for (p, th), m in metrics.items():
        r = {k: v for k, v in m.compute().items()}
        rows.append({
            "prompt": p, "threshold": th,
            "bpq": float(r["bpq"]), "dq": float(r["dq"]), "sq": float(r["sq"]),
            "mpq": float(r["mpq"]), "pq": [float(x) for x in r["pq"][1:]],
            "pred_per_tile": counts[(p, th)] / n, "true_per_tile": true_count / n,
        })
    json.dump({"split": args.split, "tiles": n, "seconds": time.time() - start, "rows": rows}, open(args.out, "w"), indent=1)
    for r in rows:
        print(f"{r['prompt']:>14} th={r['threshold']}: bPQ {r['bpq']:.3f} DQ {r['dq']:.3f} "
              f"SQ {r['sq']:.3f} mPQ {r['mpq']:.3f} pred/tile {r['pred_per_tile']:.1f} "
              f"true/tile {r['true_per_tile']:.1f} pq {np.round(r['pq'], 3).tolist()}")


if __name__ == "__main__":
    main()
