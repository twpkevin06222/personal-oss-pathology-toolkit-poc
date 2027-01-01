#!/usr/bin/env bash
# Zero-shot SAM 3 interactive baselines (point/box tracker, example boxes) on val and test.
cd "$(dirname "$0")" || exit 1
export PYTHONPATH= MLFLOW_DISABLE_AGENT_HINT=1
for split in val test; do
  t=$SECONDS
  uv run python -m pathotrain.pathosam.eval /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/zeroshot.yaml --split $split --out /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/$split.json > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/$split.log 2>&1
  echo "$split exit $? in $(( (SECONDS-t)/60 )) min"
done
# Example boxes together with each type's text (exemplar_text).
for split in val test; do
  t=$SECONDS
  uv run python -m pathotrain.pathosam.eval /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/zeroshot_text.yaml --split $split --only exemplar --out /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/${split}_text.json > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_zeroshot/${split}_text.log 2>&1
  echo "$split text exit $? in $(( (SECONDS-t)/60 )) min"
done
