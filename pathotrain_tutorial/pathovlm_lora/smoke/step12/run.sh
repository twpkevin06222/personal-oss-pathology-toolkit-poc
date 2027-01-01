cd /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/smoke/step12 || exit 1
export MLFLOW_DISABLE_AGENT_HINT=1
(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done) > mem.txt &
M=$!
/usr/bin/time -f "online_dpo %e s" env -u PYTHONPATH uv run python -m pathotrain.pathovlm.train online_dpo.yaml > online_dpo.log 2>&1 || echo "online_dpo FAILED"
kill $M
echo "peak MiB: $(sort -n mem.txt | tail -1)"
