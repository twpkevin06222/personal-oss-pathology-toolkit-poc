#!/usr/bin/env bash
# Export the pathotrain checkpoint to ONNX and convert it to a faster format.
#
#   ./export.sh                       # onnx (fp32)
#   ./export.sh --format onnx_fp16
#   ./export.sh --format trt
#   ./export.sh --format trt_fp16
#   ./export.sh --format onnx_fp8
#   ./export.sh --format trt_fp8
#
# Each format is a new model folder, made from the one before it:
#
#   format     folder                           command
#   onnx       models/TIGER_seg_exp01           python -m pathotrain.segmentation.export CKPT FOLDER/model.onnx
#   onnx_fp16  models/TIGER_seg_exp01_fp16      pathoinfer convert fp16 ONNX_FOLDER FOLDER
#   trt        models/TIGER_seg_exp01_trt       pathoinfer convert trt ONNX_FOLDER FOLDER --batch 1 32 64
#   trt_fp16   models/TIGER_seg_exp01_fp16_trt  pathoinfer convert trt ONNX_FP16_FOLDER FOLDER --batch 1 32 64
#   onnx_fp8   models/TIGER_seg_exp01_fp8       pathoinfer convert ptq ONNX_FOLDER FOLDER --config fp8.yaml
#   trt_fp8    models/TIGER_seg_exp01_fp8_trt   pathoinfer convert trt ONNX_FP8_FOLDER FOLDER --batch 1 32 64
#
# Missing steps run first; folders that exist are skipped, so delete them to redo them
# (after retraining: all of them). A trt plan runs only on the GPU type and TensorRT
# version it was built with, and at a batch size within --batch MIN OPT MAX.
# onnx_fp16 needs a GPU too: ONNX Runtime fails on it on the CPU.
# fp8 is calibrated on the training slides in fp8.yaml. It loses accuracy on this model:
# worst-class Dice against fp32 was 0.73 (in-situ tumor; pathoinfer's parity gate wants 0.97).
set -euo pipefail
cd "$(dirname "$0")" || exit 1

CKPT=/home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/segmentation_TIGER/runs/TIGER_seg_exp01/checkpoints/best.ckpt
MODEL=models/TIGER_seg_exp01
run() { env -u PYTHONPATH uv run "$@"; }   # uses the repo's .venv; ROS puts packages on PYTHONPATH, keep them out

usage() { echo "usage: $0 [--format onnx|onnx_fp16|trt|trt_fp16|onnx_fp8|trt_fp8]   (default: onnx)"; }

FORMAT=onnx
while [ $# -gt 0 ]; do
  case "$1" in
    -f|--format) FORMAT="${2:-}"; shift 2 || { usage >&2; exit 2; } ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

to_onnx() {   # model.onnx (+ model.onnx.data, the weights) and model_card.json
  [ -f "$MODEL/model.onnx" ] || run python -m pathotrain.segmentation.export "$CKPT" "$MODEL/model.onnx"
}
to_fp16() {   # SOURCE OUT
  [ -d "$2" ] || run pathoinfer convert fp16 "$1" "$2"
}
to_fp8() {    # SOURCE OUT
  [ -d "$2" ] || run pathoinfer convert ptq "$1" "$2" --config fp8.yaml
}
to_trt() {    # SOURCE OUT; the plan has the source's precision
  [ -d "$2" ] || run pathoinfer convert trt "$1" "$2" --batch 1 32 64
}

case "$FORMAT" in
  onnx)      OUT=$MODEL;             to_onnx ;;
  onnx_fp16) OUT=${MODEL}_fp16;      to_onnx; to_fp16 "$MODEL" "$OUT" ;;
  trt)       OUT=${MODEL}_trt;       to_onnx; to_trt "$MODEL" "$OUT" ;;
  trt_fp16)  OUT=${MODEL}_fp16_trt;  to_onnx; to_fp16 "$MODEL" "${MODEL}_fp16"; to_trt "${MODEL}_fp16" "$OUT" ;;
  onnx_fp8)  OUT=${MODEL}_fp8;       to_onnx; to_fp8 "$MODEL" "$OUT" ;;
  trt_fp8)   OUT=${MODEL}_fp8_trt;   to_onnx; to_fp8 "$MODEL" "${MODEL}_fp8"; to_trt "${MODEL}_fp8" "$OUT" ;;
  *) echo "unknown format: '$FORMAT'" >&2; usage >&2; exit 2 ;;
esac
echo "$FORMAT model: $OUT   (use it as 'model:' in segmentation.yaml)"
