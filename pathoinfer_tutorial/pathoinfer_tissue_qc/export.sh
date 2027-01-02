#!/usr/bin/env bash
# Make the model folder models/TissueQC (model.onnx + model_card.json), or a faster format of it.
#
#   ./export.sh                      # onnx (fp32)   models/TissueQC
#   ./export.sh --format onnx_fp16   #               models/TissueQC_fp16
#   ./export.sh --format trt_fp16    #               models/TissueQC_fp16_trt
#   ./export.sh --format trt_fp8     #               models/TissueQC_fp8_trt, calibrated with fp8.yaml
#
# Missing steps run first; folders that exist are skipped, so delete them to redo them.
# A trt model runs only on the GPU type and TensorRT version it was built with, and at
# batch sizes 1 to 64.
set -euo pipefail
cd "$(dirname "$0")" || exit 1

MODEL=models/TissueQC
run() { env -u PYTHONPATH uv run "$@"; }   # uses the repo's .venv; ROS puts packages on PYTHONPATH, keep them out

usage() { echo "usage: $0 [--format onnx|onnx_fp16|trt_fp16|trt_fp8]   (default: onnx)"; }

FORMAT=onnx
case "${1:-}" in
  "") ;;
  -f|--format) FORMAT="${2:-}" ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

to_onnx() {
  [ -d "$MODEL" ] && return
  TMP=$(mktemp -d)
  trap 'rm -rf "$TMP"' EXIT
  run python export.py "$TMP/model.onnx"                                     # Hugging Face -> ONNX
  run pathoinfer card create "$TMP/model.onnx" "$MODEL" --fields card.yaml   # add the model card
  run pathoinfer card validate "$MODEL"
}
# In fp16, ONNX Runtime overflows averaging the 256 x 256 feature maps, and every output is NaN.
to_fp16() { [ -d "${MODEL}_fp16" ] || run pathoinfer convert fp16 "$MODEL" "${MODEL}_fp16" --keep-fp32 ReduceMean; }
to_fp8() { [ -d "${MODEL}_fp8" ] || run pathoinfer convert ptq "$MODEL" "${MODEL}_fp8" --config fp8.yaml; }
to_trt() { [ -d "$1_trt" ] || run pathoinfer convert trt "$1" "$1_trt" --batch 1 32 64; }

case "$FORMAT" in
  onnx)      OUT=$MODEL;            to_onnx ;;
  onnx_fp16) OUT=${MODEL}_fp16;     to_onnx; to_fp16 ;;
  trt_fp16)  OUT=${MODEL}_fp16_trt; to_onnx; to_fp16; to_trt "${MODEL}_fp16" ;;
  trt_fp8)   OUT=${MODEL}_fp8_trt;  to_onnx; to_fp8; to_trt "${MODEL}_fp8" ;;
  *) echo "unknown format: '$FORMAT'" >&2; usage >&2; exit 2 ;;
esac
echo "$FORMAT model: $OUT   (use it as 'model:' in tissue_qc.yaml)"
