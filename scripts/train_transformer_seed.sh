#!/bin/bash
# The step 6 main model from scratch with another seed: base run, then 20k more teacher-forced steps, then the
# test evaluation and the paired bootstrap against the GRU baseline. About 4.6 h of training on an M4 Pro.
#
#   bash scripts/train_transformer_seed.sh 1              # seed 1
#   OUT=/tmp/x bash scripts/train_transformer_seed.sh 1 steps=4 eval_every=2     # quick test of the whole chain
#
# Extra key=value arguments go to both training stages. Stops at the first error; refuses to overwrite a run.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=$1; shift
OUT=${OUT:-runs}
PY=.venv/bin/python
BASE=token_transformer_parallel_s$SEED
FINAL=token_transformer_parallel_rollout_control_s$SEED
GRU=token_gru_corrupt_s1
for r in "$BASE" "$FINAL"; do
  if [ -e "$OUT/$r" ]; then echo "$OUT/$r already exists; move it away first"; exit 1; fi
done

echo "== stage 1: $BASE  $(date)"
$PY -u scripts/train_token_model.py --config configs/token_transformer_parallel.yaml \
  name="$BASE" out_dir="$OUT" seed="$SEED" noise_seed=$((SEED + 1)) "$@"
echo "== stage 2: $FINAL  $(date)"
$PY -u scripts/train_token_model.py --config configs/token_transformer_parallel_rollout_control.yaml \
  name="$FINAL" out_dir="$OUT" seed="$SEED" noise_seed=$((SEED + 1)) init_from="$OUT/$BASE/model_best.pt" "$@"
echo "== evaluation  $(date)"
$PY -u scripts/eval_token_models.py --runs runs/$GRU runs/token_transformer_parallel_rollout_control "$OUT/$FINAL" \
  --splits val test --out "$OUT/token_eval_seed$SEED"
$PY -u scripts/drift_anatomy.py --rollouts-only --split test --out "$OUT/bootstrap_test_seed$SEED" \
  --runs runs/$GRU "$OUT/$FINAL"
$PY -u scripts/bootstrap_compare.py --dir "$OUT/bootstrap_test_seed$SEED" --a "$FINAL" --b $GRU
echo "== all done  $(date)"
