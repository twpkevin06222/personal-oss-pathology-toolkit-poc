#!/usr/bin/env bash
# Prompted SAM 3 on val and test, then three converged trainings, each scored on test.
cd "$(dirname "$0")" || exit 1
export PYTHONPATH= MLFLOW_DISABLE_AGENT_HINT=1
for split in val test; do
  uv run python -m pathotrain.cellseg.prompted /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/prompted.yaml --split $split --out /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/prompted_$split.json > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/prompted_$split.log 2>&1
  echo "prompted $split exit $?"
done
for run in hovernet cellvit-midnight cellvit-sam3-lora; do
  t=$SECONDS
  uv run python -m pathotrain.cellseg.train /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run.yaml > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run.log 2>&1
  echo "$run train exit $? in $(( (SECONDS-t)/60 )) min, $(grep -c 'epoch [0-9]*/' /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run.log) epochs"
  uv run python -m pathotrain.cellseg.eval /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run/checkpoints/best.ckpt --split test > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run.test.json 2> /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/cellseg_ablation/$run.eval.log
  echo "$run eval exit $?"
done
