"""Arm A's loop with the real loader: time waiting for batches vs the GPU step."""
import sys, time, torch
from torch.utils.data import DataLoader
from pathotrain.dataloader.caption import CaptionDataset
from pathotrain.pathoclip.config import Adaptation
from pathotrain.pathoclip.data import CaptionCollator
from pathotrain.pathoclip.models import load_clip
from pathotrain.pathoclip.task import sigmoid_loss
from pathotrain.pathoclip.train import adapt

if __name__ == "__main__":
    workers = int(sys.argv[1])
    model, proc = load_clip("siglip2-base-224")
    model = adapt(model, Adaptation()).cuda().train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    data = CaptionDataset("/home/kevinteng/Desktop/dataset/arch/train.jsonl")
    loader = DataLoader(data, batch_size=64, shuffle=True, num_workers=workers, pin_memory=True,
                        persistent_workers=True, collate_fn=CaptionCollator(proc))
    wait = step = 0.0
    t = time.perf_counter()
    for i, b in enumerate(loader):
        got = time.perf_counter()
        if i >= 5:
            wait += got - t
        with torch.autocast("cuda", torch.bfloat16):
            out = model(pixel_values=b["pixel_values"].cuda(non_blocking=True), input_ids=b["input_ids"].cuda())
            loss = sigmoid_loss(out.logits_per_text.float(), b["groups"].cuda())
        loss.backward(); opt.step(); opt.zero_grad()
        torch.cuda.synchronize()
        t = time.perf_counter()
        if i >= 5:
            step += t - got
        if i == 64:
            break
    print(f"workers {workers}: wait {wait / 60:.3f} s/batch, GPU step {step / 60:.3f} s/batch")
