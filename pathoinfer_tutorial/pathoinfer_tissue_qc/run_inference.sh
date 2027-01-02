#!/usr/bin/env bash
# Run TissueQC on the slide(s) in tissue_qc.yaml. Make the model first: ./export.sh
set -euo pipefail
cd "$(dirname "$0")" || exit 1

run() { env -u PYTHONPATH uv run "$@"; }   # uses the repo's .venv; ROS puts packages on PYTHONPATH, keep them out

run pathoinfer validate tissue_qc.yaml   # checks the config, model and slides; runs nothing
run pathoinfer run tissue_qc.yaml
ls -la outputs
