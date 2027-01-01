"""Time arm A's training step (LoRA on both towers, batch 64) on synthetic data."""
import time, torch
from pathotrain.pathoclip.config import Adaptation
from pathotrain.pathoclip.models import load_clip
from pathotrain.pathoclip.task import sigmoid_loss
from pathotrain.pathoclip.train import adapt

model, _ = load_clip("siglip2-base-224")
print("attn:", model.config._attn_implementation)
model = adapt(model, Adaptation()).cuda().train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
px = torch.randn(64, 3, 224, 224, device="cuda")
ids = torch.randint(0, 1000, (64, 64), device="cuda")
groups = torch.arange(64, device="cuda")
for autocast in (True, False):
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize(); t = time.perf_counter()
        with torch.autocast("cuda", torch.bfloat16, enabled=autocast):
            out = model(pixel_values=px, input_ids=ids)
            loss = sigmoid_loss(out.logits_per_text.float(), groups)
        loss.backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    print(f"bf16 autocast={autocast}: {(time.perf_counter() - t) / 20:.3f} s/step")
