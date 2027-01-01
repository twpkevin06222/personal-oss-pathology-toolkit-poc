set -e
cd /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/smoke/step9 || exit 1
export MLFLOW_DISABLE_AGENT_HINT=1
CK=/home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/runs/pathovlm_qwen2b_01/checkpoint-7371
D=~/Desktop/dataset/pathvqa
/usr/bin/time -f "sample train %e s" env -u PYTHONPATH uv run python -m pathotrain.pathovlm.sample $CK $D/train.jsonl samples/train.jsonl --max-samples 1024 > sample_train.log 2>&1
/usr/bin/time -f "sample val %e s" env -u PYTHONPATH uv run python -m pathotrain.pathovlm.sample $CK $D/validation.jsonl samples/val.jsonl --max-samples 256 > sample_val.log 2>&1
for s in dpo kto; do
  (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done) > mem_$s.txt &
  M=$!
  /usr/bin/time -f "$s %e s" env -u PYTHONPATH uv run python -m pathotrain.pathovlm.train $s.yaml > $s.log 2>&1 || echo "$s FAILED"
  kill $M
  echo "$s peak MiB: $(sort -n mem_$s.txt | tail -1)"
done
