#!/bin/bash
# PQ of text prompts: zero-shot SAM 3 vs the fine-tuned concept model (../run/checkpoints/best.ckpt).
set -e
cd "$(dirname "$0")" || exit 1
PY="uv run python"
for prompts in cell typed; do for split in val test; do
  for model in zeroshot finetuned; do
    ck=(); [ $model = finetuned ] && ck=(--checkpoint ../run/checkpoints/best.ckpt)
    HF_HUB_OFFLINE=1 MLFLOW_DISABLE_AGENT_HINT=1 env -u PYTHONPATH $PY \
      -m pathotrain.pathosam.eval $prompts.yaml --split $split --only text "${ck[@]}" \
      --out ${prompts}_${split}_${model}.json > ${prompts}_${split}_${model}.log 2>&1
    echo "done $prompts $split $model"
  done
done; done
