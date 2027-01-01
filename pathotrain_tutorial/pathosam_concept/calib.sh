#!/bin/bash
# Score-loss calibration: focal without alpha vs BCE, 5 epochs each, then PQ eval (cell, typed) on val and test.
PY="uv run python"
export PYTHONPATH= MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept || exit 1
for arm in focal_noalpha bce; do
  t=$SECONDS
  $PY -m pathotrain.pathosam.train /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/concept_$arm.yaml > train_$arm.log 2>&1
  echo "$arm train exit $? in $(( (SECONDS-t)/60 )) min"
  cd eval_pq || exit 1
  for prompts in cell typed; do for split in val test; do
    $PY -m pathotrain.pathosam.eval $prompts.yaml --split $split --only text \
      --checkpoint ../run_$arm/checkpoints/best.ckpt --out ${prompts}_${split}_$arm.json > ${prompts}_${split}_$arm.log 2>&1
    echo "$arm eval $prompts $split exit $?"
  done; done
  cd ..
done
