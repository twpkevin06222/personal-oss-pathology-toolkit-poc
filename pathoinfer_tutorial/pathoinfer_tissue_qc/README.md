# pathoinfer tutorial - bring your own model (tissue QC)

Run a model that was not trained with pathotrain. The example is
[JaumeLab/TissueQC](https://huggingface.co/JaumeLab/TissueQC) (Apache-2.0), a U-Net that
labels every pixel as background (0), tissue (1) or artifact (2: folds, ink, blur, debris).
This tutorial keeps only the artifacts.

```bash
./export.sh           # Hugging Face -> ONNX -> models/TissueQC
./run_inference.sh    # run it on the slide in tissue_qc.yaml, about 20 s
```

![Slide and result: artifacts in red](example.jpg)

Set up the environment first: see the [main README](../../README.md).

## Files

| File | What it is |
|---|---|
| `export.py` | Downloads the weights, exports them to ONNX, checks the output against PyTorch |
| `card.yaml` | Describes the model to pathoinfer |
| `export.sh` | Runs `export.py`, then makes the model folder from the ONNX file and `card.yaml` |
| `tissue_qc.yaml` | The run config: slides, tiling, outputs |
| `run_inference.sh` | Checks the config, then runs |
| `fp8.yaml` | Calibration settings for the FP8 format |
| `benchmark/` | `benchmark.csv`: results of pathoinfer's benchmark. `summary.md`: whole-slide timings |

## 1. Export to ONNX

pathoinfer needs a segmentation model with one input, `(batch, 3, H, W)`, and one output,
`(batch, classes, H, W)`. In `export.py`:

- the tile is fixed at 512 x 512 and the batch size is free;
- normalisation stays out of the model, because pathoinfer does it from the card;
- `external_data=False` keeps the weights inside `model.onnx`. `pathoinfer card create`
  copies only that one file.

## 2. Describe the model

An ONNX file does not say how to read a slide for it. `card.yaml` does: 2 µm per pixel, the
normalisation, the class names, and which class is background. The tile size and tensor
names are read from the ONNX file.

```bash
uv run pathoinfer card create model.onnx models/TissueQC --fields card.yaml
uv run pathoinfer card validate models/TissueQC
```

Check these values against the model's own page. Wrong ones, such as the mpp or the class
order, raise no error; they only give bad results.

## 3. Run

Two settings in `tissue_qc.yaml` matter most:

- **Only artifacts are written.** `background_classes: [tissue]` counts tissue as background.
  Remove it to get tissue polygons and areas too.
- **pathoinfer's own filters are off** (`tissue:` and `artifacts:`). It normally skips glass
  and pen marks before the model runs, but here finding those is the model's job. The default
  tissue finder also skipped pale fat, so the model never saw it.

## 4. Outputs

In `outputs/`, per slide:

| File | Use |
|---|---|
| `<slide>.overlay.png` | The slide with artifacts in red |
| `<slide>.geojson.gz` | Artifact polygons for QuPath (File > Import objects) |
| `<slide>.labels.tiff` | Label map at 2 µm per pixel: 2 artifact, 0 everything else |
| `<slide>.summary.json` | Number and total area of the artifacts |
| `<slide>.objects.parquet` | One row per polygon |

Artifact area in mm²:

```python
import json
c = json.load(open("outputs/<slide>.summary.json"))["classes"]
print(c.get("artifact", {}).get("total_area_um2", 0) / 1e6)
```

These are the model's raw artifacts. The model page also describes clean-up steps (dropping
artifacts on bare glass, ignoring tiny ones), which this tutorial does not do. So specks on
the glass and slide edges can show up as artifact.

## 5. Faster formats

```bash
./export.sh --format trt_fp16     # or onnx_fp16, trt_fp8
```

Then set `model:` in `tissue_qc.yaml` to the folder it prints.

pathoinfer's own benchmark compares them. Results from 2027-01-02, with pathoinfer 0.2.4 on
an RTX 5090, batch size 32, median of 3 runs:

| Format | Tiles/s | Speedup | Latency p50 | Peak VRAM | Lowest class Dice against fp32 |
|---|---:|---:|---:|---:|---:|
| `onnx` (fp32) | 833 | 1.0x | 38.4 ms | 8.5 GB | - |
| `onnx_fp16` | 1413 | 1.7x | 22.7 ms | 5.3 GB | 0.995 (artifact) |
| **`trt_fp16`** | **2035** | **2.4x** | **15.7 ms** | **3.4 GB** | **0.996 (artifact)** |
| `trt_fp8` | 2721 | 3.3x | 11.8 ms | 3.0 GB | 0.951 (artifact) |

- **Use `trt_fp16`**, or `onnx_fp16` if the model must run on other GPUs.
- `trt_fp8` is below pathoinfer's parity limit of 0.97 on artifacts, the class that matters here.
- This is the model alone. Over whole slides the three faster formats take the same time,
  about 8.3 s per slide, because the model is only 4-6% of it (`benchmark/summary.md`).
- Dice compares each format with the fp32 model, not with annotations.

Run it again (about 7 minutes; keep the GPU free):

```bash
for f in onnx_fp16 trt_fp16 trt_fp8; do ./export.sh --format $f; done
uv run python -m pathoinfer.benchmark models/TissueQC \
  --slides "/path/to/val/slides/*.tif" --exclude trt onnx_fp8 --out benchmark/rerun.csv
```

`--out` must be a new file: the benchmark stops if it already exists.

Run `export.sh` first. The benchmark converts missing formats itself, but without the fix below.

**Check a converted model's output, not only its speed.** The first `onnx_fp16` export ran
without an error, but every output was NaN, so every pixel became background: ONNX Runtime
overflowed averaging the 256 x 256 feature maps in fp16. `export.sh` avoids it with
`--keep-fp32 ReduceMean`.

## Use your own model

1. In `export.py`, replace step 1 with your model, and set its tile size in step 2.
2. Edit `card.yaml`.
3. Change the folder name `models/TissueQC` in `export.sh` and `tissue_qc.yaml`.
4. Turn pathoinfer's tissue finder back on, unless your model also finds tissue: delete
   `tissue:` and `artifacts:` in `tissue_qc.yaml`.
5. Change or delete `background_classes:`, which names this model's tissue class.
