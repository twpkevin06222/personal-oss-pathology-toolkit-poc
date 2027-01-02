### Whole job: 5 slides, 2216 tiles

| Format | Runs | Job, s: median (range) | Per slide, s | Model per slide, s | Peak RAM, GB | Peak VRAM, GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_fp16` | 3 | 44.5 (44.5-44.5) | 8.3 | 0.51 | 7.2 | 5.0 |
| `trt_fp16` | 3 | 43.1 (43.0-43.1) | 8.3 | 0.38 | 6.3 | 4.0 |
| `trt_fp8` | 3 | 43.0 (42.9-43.0) | 8.3 | 0.32 | 6.2 | 3.7 |

### Mean seconds per slide, by stage

| Format | Starting readers | Grid | Waiting for tiles | Model | Waiting for stitching | Final stitching | Writing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_fp16` | 2.92 | 0.31 | 1.03 | 0.51 | 0.60 | 1.84 | 1.03 |
| `trt_fp16` | 2.94 | 0.31 | 1.12 | 0.38 | 0.61 | 1.81 | 1.03 |
| `trt_fp8` | 2.93 | 0.31 | 1.17 | 0.32 | 0.62 | 1.81 | 1.03 |

### Model alone, batch 32

| Format | Tiles/s: median (range) | p50, ms | p99, ms | Load, s | First batch, ms | Peak VRAM, GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_fp16` | 1413 (1410-1416) | 22.6 | 22.8 | 0.1 | 1242 | 4.9 |
| `trt_fp16` | 2035 (2034-2035) | 15.7 | 15.8 | 0.1 | 51 | 3.1 |
| `trt_fp8` | 2718 (2716-2718) | 11.8 | 11.8 | 0.1 | 47 | 2.7 |

### Model alone, tiles/s by batch size

| Format | Batch 8 | Batch 32 | Batch 64 |
| --- | ---: | ---: | ---: |
| `onnx_fp16` | 1632 (1626-1634) | 1413 (1410-1416) | 1330 (1330-1331) |
| `trt_fp16` | 2043 (2039-2044) | 2035 (2034-2035) | 1960 (1960-1962) |
| `trt_fp8` | 2744 (2743-2745) | 2718 (2716-2718) | 2640 (2638-2643) |

### Dice against fp32: every pixel of 10 slides (4343 tiles)

| Format | background | tissue | artifact |
| --- | ---: | ---: | ---: |
| `onnx_fp16` | 1.0000 | 0.9999 | 0.9985 |
| `trt_fp16` | 1.0000 | 1.0000 | 0.9987 |
| `trt_fp8` | 0.9995 | 0.9991 | 0.9631 |
