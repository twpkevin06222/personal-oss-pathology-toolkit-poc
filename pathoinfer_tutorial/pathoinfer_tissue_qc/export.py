"""Download JaumeLab/TissueQC and export it to ONNX: python export.py OUT.onnx"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REPO = "JaumeLab/TissueQC"
REVISION = "e4a814e830c86bde8cdf584dc6373c31d06dc0b0"  # v1.1.0

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)

# 1. Build the network and load the weights, as the model page shows.
cfg = json.loads(Path(hf_hub_download(REPO, "config.json", revision=REVISION)).read_text())
model = smp.Unet(
    encoder_name=cfg["encoder_name"],
    encoder_weights=None,
    decoder_channels=tuple(cfg["decoder_channels"]),
    classes=cfg["num_classes"],
)
model.load_state_dict(load_file(hf_hub_download(REPO, "model.safetensors", revision=REVISION)))
model.eval()

# 2. Export: fixed 512 x 512 tile, any batch size, weights inside the .onnx file.
size = cfg["input_size"]
torch.onnx.export(
    model,
    (torch.randn(2, 3, size, size),),
    out,
    input_names=["image"],
    output_names=["logits"],
    dynamic_shapes=({0: torch.export.Dim("batch")},),
    external_data=False,
    dynamo=True,
)

# 3. Check that ONNX gives the same output as PyTorch, at a batch size it was not traced with.
x = torch.randn(3, 3, size, size)
with torch.inference_mode():
    expected = model(x).numpy()
session = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
actual = session.run(["logits"], {"image": x.numpy()})[0]
np.testing.assert_allclose(actual, expected, atol=1e-2)
print(f"{out}: matches PyTorch, largest difference {np.abs(actual - expected).max():.1e}")
