# pathoinfer tutorial - segmentation

Export the segmentation model trained with pathotrain (`TIGER_seg_exp01`) to ONNX or a
faster format, then run it on whole slides with pathoinfer.

```bash
./export.sh --format trt_fp16     # make the model
./run_inference.sh                # check it, then run it on the slides in segmentation.yaml
```

**Use `trt_fp16`**: 2.6x faster than the fp32 ONNX model over whole slides, with nearly the
same output ([benchmark](#5-benchmark)).

## Files

| File | What it is |
|---|---|
| `export.sh` | Exports the checkpoint and converts it to other formats |
| `fp8.yaml` | Calibration settings for the FP8 formats |
| `segmentation.yaml` | The run config: model folder, slides, tiling, outputs |
| `run_inference.sh` | Checks the model and config, then runs |
| `benchmark.py`, `benchmark_report.py` | Compare the formats; make the tables and charts below |
| `models/` | Written by `export.sh`, one folder per format |
| `outputs/` | Written by the run |
| `benchmark/` | Written by the benchmark |

Set up the environment first: see the [main README](../../README.md). `uv run` finds the
repo's `.venv` from this folder. If ROS is on your `PYTHONPATH`, run `unset PYTHONPATH`
before the commands below; the two `.sh` scripts do it themselves.

## 1. Export the model

```bash
./export.sh --format FORMAT       # ./export.sh -h lists the formats
```

| `FORMAT` | Folder in `models/` | Size | Made from |
|---|---|---:|---|
| `onnx` (default) | `TIGER_seg_exp01` | 4.3 GB | the checkpoint |
| `onnx_fp16` | `TIGER_seg_exp01_fp16` | 2.2 GB | `onnx` |
| `trt` | `TIGER_seg_exp01_trt` | 4.4 GB | `onnx` |
| `trt_fp16` | `TIGER_seg_exp01_fp16_trt` | 2.2 GB | `onnx_fp16` |
| `onnx_fp8` | `TIGER_seg_exp01_fp8` | 2.2 GB | `onnx`, calibrated with `fp8.yaml` (about 6 min) |
| `trt_fp8` | `TIGER_seg_exp01_fp8_trt` | 1.5 GB | `onnx_fp8` |

- Missing steps run first. Folders that exist are skipped: after retraining, delete them all.
- A `trt` model runs only on the GPU type and TensorRT version it was built with, and at
  batch sizes 1 to 64.
- Each folder has a `model_card.json`, which tells pathoinfer how to read tiles the way
  training did: 224 px at 0.5 mpp, ICC off, the normalisation and the class names.

## 2. Check the model and the config

`run_inference.sh` does this before it runs.

```bash
uv run pathoinfer info model models/TIGER_seg_exp01_fp16_trt  # tile size, mpp, classes, colours
uv run pathoinfer validate segmentation.yaml                  # config, model and slides; runs nothing
```

## 3. Run

```bash
uv run pathoinfer run segmentation.yaml
```

pathoinfer opens each slide, finds the tissue, and tiles it at the model's 0.5 mpp without
overlap (`tiling.overlap: 0`). It runs the model in batches on the GPU, joins the tiles,
and turns the label map into polygons. To use another format, change `model:` in
`segmentation.yaml` and `MODEL` in `run_inference.sh`.

### Which slides

`slides:` takes one of these. A bare directory is not accepted:

- one slide: `/path/to/slide.tif`
- a glob: `/path/to/slides/*.tif`
- a list file: `slides.txt` (one path per line), or a `.csv` or `.parquet` with a `path` column
- a YAML list of any of these

With `resume: true`, a second run skips the slides already finished with the same
settings and model.

## 4. Outputs

In `outputs/`, per slide (named by the slide's file name):

| File | Use |
|---|---|
| `<slide>.geojson.gz` | Polygons per class, for QuPath (File > Import objects) |
| `<slide>.objects.parquet` | One row per polygon: class, area, bounds (Polars or DuckDB) |
| `<slide>.summary.json` | Area per class (`summary_format: parquet` for Parquet) |
| `<slide>.overlay.png` | The slide with the polygons filled |
| `<slide>.labels.tiff` | The label map as a pyramidal TIFF; class ids, 255 where no tile reached. In QuPath, add it with the OpenSlide image server (the default, Bio-Formats, sees one level) |
| `<slide>.done.json` | Finish marker used by `resume` |

Per run: `batch-<time>.parquet` (one row per slide: status, tiles, seconds per stage) and
`run-<time>.log`.

Coordinates are level-0 slide pixels.

Example: area per class.

```python
import json
for name, c in json.load(open("outputs/<slide>.summary.json"))["classes"].items():
    print(name, c["total_area_um2"])
```

## 5. Benchmark

Measured on 2027-01-01 with pathoinfer 0.2.3 on an RTX 5090, batch size 32, 2 readers.
Every table is in `benchmark/summary.md`.

### Whole job: 10 slides, 115,496 tissue tiles

One `pathoinfer run` over validation slides of 2,115 to 25,679 tiles. Tiles/s covers
everything: start-up, reading, model, stitching and writing.

| Format | Tiles/s | Total time | Speedup | Peak RAM | Peak VRAM | Lowest class Dice against fp32 |
|---|---:|---:|---:|---:|---:|---:|
| `onnx` | 139 | 13.9 min | 1.0x | 4.6 GB | 6.7 GB | 1.000 |
| `onnx_fp16` | 245 | 7.9 min | 1.8x | 4.8 GB | 3.7 GB | 0.997 |
| `trt` (fp32) | 156 | 12.3 min | 1.1x | 5.2 GB | 6.9 GB | 1.000 |
| **`trt_fp16`** | **363** | **5.3 min** | **2.6x** | **4.4 GB** | **3.9 GB** | **0.994** |
| `trt_fp8` | 390 | 4.9 min | 2.8x | 4.0 GB | 2.8 GB | 0.937 |

![Speed against accuracy](benchmark/speed_accuracy.png)

- TensorRT alone adds little: `trt` at fp32 is 13% faster than `onnx`. Most of the gain comes
  from using it with fp16.
- `trt_fp8` is only 7% faster than `trt_fp16`, and falls below pathoinfer's parity limit of
  0.97 for in-situ tumor (0.937) and healthy glands (0.958).
- Dice here compares each format with the fp32 model, not with the annotations. It uses the
  merged classes of `segmentation.yaml`, over the pixels of all 10 slides together. Smaller
  samples with unmerged classes scored in-situ tumor lower: 0.90 for `trt_fp16` and 0.73 for
  FP8 on 376 tiles.
- Three repeats on 3 of the slides differed by about 1% or less.

### Time for a slide of any size

`seconds = fixed cost + tiles x time per tile`, fitted on the 10 slides (R² 0.99 or more):

| Format | Fixed cost per slide | Time per tile |
|---|---:|---:|
| `onnx` | 3.5 s | 6.88 ms |
| `onnx_fp16` | 3.5 s | 3.76 ms |
| `trt` | 3.0 s | 6.11 ms |
| `trt_fp16` | 3.3 s | 2.44 ms |
| `trt_fp8` | 3.7 s | 2.22 ms |

Add about 3 s per job to start pathoinfer and load the model. Example: 100 slides of 12,000
tiles with `trt_fp16` take about 54 minutes.

### Where the time goes

| Format | Model | Final stitching | Writing | Starting readers | Finding tissue | Waiting for tiles |
|---|---:|---:|---:|---:|---:|---:|
| `onnx` | 85% | 9% | 2% | 2% | 1% | 0% |
| `onnx_fp16` | 74% | 17% | 3% | 3% | 2% | 0% |
| `trt` | 83% | 10% | 2% | 2% | 1% | 0% |
| `trt_fp16` | 62% | 24% | 5% | 5% | 3% | 0% |
| `trt_fp8` | 59% | 26% | 5% | 5% | 3% | 0% |

### Model alone, with and without warmup

120 batches of 32 real tiles, already in memory; medians of 3 runs. Latency is after 20
warmup batches.

| Format | Tiles/s | Latency p50 | Latency p99 | Load | First batch, no warmup | Total warmup cost | Peak RAM | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `onnx` | 163 | 196 ms | 196 ms | 1.0 s | 441 ms | 0.24 s | 1.5 GB | 6.7 GB |
| `onnx_fp16` | 334 | 96 ms | 96 ms | 0.7 s | 418 ms | 0.32 s | 1.5 GB | 3.7 GB |
| `trt` | 189 | 169 ms | 170 ms | 1.8 s | 202 ms | 0.02 s | 5.1 GB | 6.8 GB |
| `trt_fp16` | 588 | 54 ms | 55 ms | 1.0 s | 85 ms | 0.01 s | 3.0 GB | 3.7 GB |
| `onnx_fp8` | 302 | 106 ms | 106 ms | 13.1 s | 226 ms | 0.12 s | 1.9 GB | 3.7 GB |
| `trt_fp8` | 668 | 48 ms | 48 ms | 0.7 s | 90 ms | 0.03 s | 2.1 GB | 2.6 GB |

![Throughput by batch size](benchmark/model.png)

- Warmup costs at most a third of a second, once per job, so it does not matter for whole slides.
- Batch size 32 is the fastest, or within 1% of it, for every format.
- `onnx_fp8` is slower than `onnx_fp16`, so it was left out of the whole job.

### Number of readers

Readers are the CPU processes that load tiles (`loader.num_workers`). pathoinfer starts new
ones for every slide, at about 0.75 s each, and the model is the bottleneck, so more readers
make a job slower. `trt_fp16`, 3 slides, one run each (2 readers ran three times: 360-364):

| Readers | Tiles/s | Peak RAM |
|---:|---:|---:|
| 1 | 376 | 2.8 GB |
| 2 | 364 | 3.1 GB |
| 4 (`segmentation.yaml`) | 344 | 4.4 GB |
| 8 | 307 | 6.8 GB |
| 16 | 256 | 11.7 GB |

Model files were read into memory before each run, and most slides had been read before, so
a first run from a slow disk takes longer and may need more readers.

### Run it again

Keep the GPU free; it takes about 100 minutes. Finished runs are skipped, so move `benchmark/`
away first to measure again.

```bash
uv run python benchmark.py slides --workers 2 --repeats 1     # whole job, 10 slides
uv run python benchmark.py model                              # model alone
uv run python benchmark.py slides --workers 2 --slides TCGA-AC-A2BK TCGA-E2-A158 TCGA-AN-A0AT   # repeats
uv run python benchmark.py slides --formats trt_fp16 --workers 1 4 8 16 --repeats 1 \
  --slides TCGA-AC-A2BK TCGA-E2-A158 TCGA-AN-A0AT            # readers
uv run python benchmark_report.py                             # tables and charts
```
