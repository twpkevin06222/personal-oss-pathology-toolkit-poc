### Whole job

| Format | Tiles/s | Total | Speedup | Fixed cost per slide | Time per tile | Fit R² | Peak RAM | Peak VRAM | Worst-class Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx` | 139 | 13.9 min | 1.0x | 3.5 s | 6.88 ms | 0.999 | 4.6 GB | 6.7 GB | 1.000 |
| `onnx_fp16` | 245 | 7.9 min | 1.8x | 3.5 s | 3.76 ms | 0.998 | 4.8 GB | 3.7 GB | 0.997 |
| `trt` | 156 | 12.3 min | 1.1x | 3.0 s | 6.11 ms | 0.999 | 5.2 GB | 6.9 GB | 1.000 |
| `trt_fp16` | 363 | 5.3 min | 2.6x | 3.3 s | 2.44 ms | 0.996 | 4.4 GB | 3.9 GB | 0.994 |
| `trt_fp8` | 390 | 4.9 min | 2.8x | 3.7 s | 2.22 ms | 0.991 | 4.0 GB | 2.8 GB | 0.937 |

### Where the time goes

| Format | Model | Final stitching | Writing | Starting readers | Finding tissue | Waiting for tiles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx` | 85% | 9% | 2% | 2% | 1% | 0% |
| `onnx_fp16` | 74% | 17% | 3% | 3% | 2% | 0% |
| `trt` | 83% | 10% | 2% | 2% | 1% | 0% |
| `trt_fp16` | 62% | 24% | 5% | 5% | 3% | 0% |
| `trt_fp8` | 59% | 26% | 5% | 5% | 3% | 0% |

### Dice against fp32

| Format | tumor | stroma | in-situ tumor | healthy glands | necrosis not in-situ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `onnx` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `onnx_fp16` | 0.999 | 0.999 | 0.997 | 0.998 | 0.999 |
| `trt` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `trt_fp16` | 0.999 | 0.998 | 0.994 | 0.996 | 0.998 |
| `trt_fp8` | 0.986 | 0.985 | 0.937 | 0.958 | 0.982 |

### Run-to-run variation (3 slides)

| Format | Runs | Tiles/s: median (range) |
| --- | ---: | ---: |
| `onnx` | 3 | 138 (138-138) |
| `onnx_fp16` | 3 | 245 (245-245) |
| `trt` | 3 | 155 (155-155) |
| `trt_fp16` | 3 | 361 (360-364) |
| `trt_fp8` | 3 | 391 (391-392) |

### Model alone, batch 32

| Format | Tiles/s | p50 | p95 | p99 | Load | First batch | Warmup cost | Peak RAM | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx` | 163 (163-164) | 196.0 ms | 196.2 ms | 196.2 ms | 1.0 s | 441 ms | 0.24 s | 1.5 GB | 6.7 GB |
| `onnx_fp16` | 334 (333-336) | 95.9 ms | 96.0 ms | 96.0 ms | 0.7 s | 418 ms | 0.32 s | 1.5 GB | 3.7 GB |
| `trt` | 189 (188-190) | 169.2 ms | 169.6 ms | 169.6 ms | 1.8 s | 202 ms | 0.02 s | 5.1 GB | 6.8 GB |
| `trt_fp16` | 588 (584-614) | 54.4 ms | 54.5 ms | 54.5 ms | 1.0 s | 85 ms | 0.01 s | 3.0 GB | 3.7 GB |
| `onnx_fp8` | 302 (302-302) | 106.0 ms | 106.1 ms | 106.2 ms | 13.1 s | 226 ms | 0.12 s | 1.9 GB | 3.7 GB |
| `trt_fp8` | 668 (665-668) | 47.9 ms | 48.0 ms | 48.0 ms | 0.7 s | 90 ms | 0.03 s | 2.1 GB | 2.6 GB |

### Model alone, by batch size (tiles/s, peak VRAM)

| Format | Batch 8 | Batch 32 | Batch 64 |
| --- | ---: | ---: | ---: |
| `onnx` | 164, 5.7 GB | 163, 6.7 GB | 154, 9.7 GB |
| `onnx_fp16` | 298, 3.7 GB | 334, 3.7 GB | 316, 4.7 GB |
| `trt` | 182, 6.7 GB | 189, 6.8 GB | 181, 6.9 GB |
| `trt_fp16` | 486, 3.6 GB | 588, 3.7 GB | 542, 3.8 GB |
| `onnx_fp8` | 255, 2.6 GB | 302, 3.7 GB | 286, 3.7 GB |
| `trt_fp8` | 590, 2.5 GB | 668, 2.6 GB | 610, 2.7 GB |

### Number of readers (`trt_fp16`, 3 slides)

| Readers | Tiles/s | Peak RAM |
| --- | ---: | ---: |
| 1 | 376 | 2.8 GB |
| 2 | 364 | 3.1 GB |
| 4 | 344 | 4.4 GB |
| 8 | 307 | 6.8 GB |
| 16 | 256 | 11.7 GB |
