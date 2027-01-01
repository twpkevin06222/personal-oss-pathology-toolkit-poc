#!/usr/bin/env bash
# Each smoke config in turn: peak GPU memory (nvidia-smi, 1 s), training rate before the first eval, wall time.
cd "$(dirname "$0")" || exit 1
P=~/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/smoke
for n in a_4x2_ckpt b_8x1_ckpt c_4x2_nockpt; do
  start=$(date +%s)
  env -u PYTHONPATH HF_HUB_OFFLINE=1 MLFLOW_DISABLE_AGENT_HINT=1 uv run python -m pathotrain.pathovlm.train $P/$n.yaml > $P/$n.log 2>&1 &
  pid=$!; peak=0
  while kill -0 $pid 2>/dev/null; do
    m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ "$m" -gt "$peak" ] && peak=$m; sleep 1
  done
  wait $pid; code=$?
  rate=$(tr '\r' '\n' < $P/$n.log | grep -E "^ *[0-9]+%.* 2[0-4]/[0-9]+ \[" | tail -1 | grep -oE "[0-9.]+(it/s|s/it)")
  rt=$(tr '\r' '\n' < $P/$n.log | grep -o "'train_runtime': '[0-9.]*'")
  echo "$n exit=$code peak_MiB=$peak train_rate=$rate $rt wall_s=$(( $(date +%s) - start ))"
  [ $code -ne 0 ] && tr '\r' '\n' < $P/$n.log | grep -E "Error|Traceback" | tail -3
done
