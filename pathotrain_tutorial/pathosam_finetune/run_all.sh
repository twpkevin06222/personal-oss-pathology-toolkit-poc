#!/usr/bin/env bash
# Fine-tune SAM 3's point/box model on PanNuke train, then score it on test.
# test_zeroshot.json: zero-shot SAM 3 scored by the same code (run once, before training).
cd "$(dirname "$0")" || exit 1
export PYTHONPATH= MLFLOW_DISABLE_AGENT_HINT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
t=$SECONDS
uv run python -m pathotrain.pathosam.train /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/interactive.yaml > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/train.log 2>&1
echo "train exit $? in $(( (SECONDS-t)/60 )) min"
uv run python -m pathotrain.pathosam.eval /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/eval.yaml --split test --only tracker --checkpoint /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/run/checkpoints/best.ckpt --out /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/test_finetuned.json > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_finetune/test_finetuned.log 2>&1
echo "finetuned test exit $?"
