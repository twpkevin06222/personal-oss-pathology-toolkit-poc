# Post-training stages from the qwen3-vl-2b SFT final checkpoint, on PathVQA
# validation questions (posttrain_train / posttrain_val, split by image), each
# scored on PathVQA test. A failed stage is logged and the next one runs.
cd /home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_posttrain || exit 1
export MLFLOW_DISABLE_AGENT_HINT=1 HF_HUB_OFFLINE=1
PY="env -u PYTHONPATH uv run python"
SFT=/home/kevinteng/Desktop/dev/testing/personal-oss-pathology-toolkit-demo/pathotrain_tutorial/pathovlm_lora/runs/pathovlm_qwen2b_01/checkpoint-7371
D=/home/kevinteng/Desktop/dataset/pathvqa
mkdir -p samples test

# The SFT parent on the held-out val rows: the reference for every stage's val curve.
[ -f test/sft_posttrain_val/metrics.json ] || \
  $PY -m pathotrain.pathovlm.eval qwen3-vl-2b $D/posttrain_val.jsonl --adapter $SFT \
    --out test/sft_posttrain_val > test/sft_posttrain_val.log 2>&1

[ -f samples/train.jsonl ] || /usr/bin/time -f "sample train %e s" \
  $PY -m pathotrain.pathovlm.sample $SFT $D/posttrain_train.jsonl samples/train.jsonl --n 4 > sample_train.log 2>&1
[ -f samples/val.jsonl ] || /usr/bin/time -f "sample val %e s" \
  $PY -m pathotrain.pathovlm.sample $SFT $D/posttrain_val.jsonl samples/val.jsonl --n 4 > sample_val.log 2>&1

for s in ${STAGES:-dpo kto distill online_dpo grpo gspo rloo}; do
  if [ ! -d runs/$s ]; then
    (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done) > mem_$s.txt &
    M=$!
    /usr/bin/time -f "$s train %e s" $PY -m pathotrain.pathovlm.train $s.yaml > $s.log 2>&1 || echo "$s FAILED"
    kill $M
    echo "$s peak MiB: $(sort -n mem_$s.txt | tail -1)"
  fi
  # Test: the last checkpoint and, if different, the best by val/closed_acc.
  last=$(ls -d runs/$s/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
  best=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]+'/trainer_state.json')).get('best_model_checkpoint') or '')" $last 2>/dev/null)
  for ck in $last $best; do
    n=${s}_$(basename $ck)
    [ -f test/$n/metrics.json ] && continue
    /usr/bin/time -f "$n test %e s" $PY -m pathotrain.pathovlm.eval qwen3-vl-2b $D/test.jsonl \
      --adapter $ck --out test/$n > test/$n.log 2>&1 || echo "$n test FAILED"
  done
done
echo ALL DONE
