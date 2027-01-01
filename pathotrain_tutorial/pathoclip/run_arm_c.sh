set -e
S=~/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathoclip; cd $S
export MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_OFFLINE=1
(while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done) > mem_arm_c.txt &
M=$!
/usr/bin/time -f "train %e s" env -u PYTHONPATH uv run python -m pathotrain.pathoclip.train arm_c_01.yaml > arm_c_01.log 2>&1
kill $M; echo "peak $(sort -n mem_arm_c.txt | tail -1) MiB"
mkdir -p test
for m in runs/arm_c_01/checkpoints/best.ckpt runs/arm_c_01/checkpoints/last.ckpt; do
  n=$(echo $m | sed 's#runs/arm_c_01/checkpoints/##; s#\.ckpt##')
  env -u PYTHONPATH uv run python -m pathotrain.pathoclip.eval $m --captions ~/Desktop/dataset/arch/test.jsonl --config arm_c_01.yaml --num-workers 8 > test/arm_c_$n.json 2> test/arm_c_$n.log
  echo "$n done"
done
