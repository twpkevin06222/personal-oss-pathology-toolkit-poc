cd /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/smoke/step10 || exit 1
export MLFLOW_DISABLE_AGENT_HINT=1
for s in grpo gspo rloo; do
  (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done) > mem_$s.txt &
  M=$!
  /usr/bin/time -f "$s %e s" env -u PYTHONPATH uv run python -m pathotrain.pathovlm.train $s.yaml > $s.log 2>&1 || echo "$s FAILED"
  kill $M
  echo "$s peak MiB: $(sort -n mem_$s.txt | tail -1)"
done
