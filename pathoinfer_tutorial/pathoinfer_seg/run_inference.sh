#!/usr/bin/env bash
# Run pathoinfer on the slide(s) in segmentation.yaml. Make the model first:
# ./export.sh --format trt_fp16
set -euo pipefail
cd "$(dirname "$0")" || exit 1

MODEL=models/TIGER_seg_exp01_fp16_trt   # the same folder as model: in segmentation.yaml
run() { env -u PYTHONPATH uv run "$@"; }   # uses the repo's .venv; ROS puts packages on PYTHONPATH, keep them out

# 1. Check the model, the config and the slides without running.
run pathoinfer info model "$MODEL"
run pathoinfer validate segmentation.yaml

# 2. Run. Outputs go to outputs/ (see segmentation.yaml).
run pathoinfer run segmentation.yaml
ls -la outputs
