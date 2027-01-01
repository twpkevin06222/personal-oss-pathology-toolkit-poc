#!/usr/bin/env bash
# Fine-tune SAM 3's concept model (text prompts) on PanNuke train; score zero-shot and
# fine-tuned on test with ConceptTask's validation (text F1 at mask IoU 0.5).
cd "$(dirname "$0")" || exit 1
export PYTHONPATH= MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="uv run python"
t=$SECONDS
$PY -m pathotrain.pathosam.train /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/concept.yaml > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/train.log 2>&1
echo "train exit $? in $(( (SECONDS-t)/60 )) min"
$PY /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_text.py /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/concept.yaml test /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_zeroshot.json > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_zeroshot.log 2>&1
echo "zero-shot test exit $?"
$PY /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_text.py /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/concept.yaml test /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_finetuned.json /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/run/checkpoints/best.ckpt > /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathosam_concept/test_finetuned.log 2>&1
echo "finetuned test exit $?"
