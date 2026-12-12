# Scores Method 3's splits and the shared splits with a run's best LoRA adapter.
# Usage: bash lora_score.sh <run name> [device] [selection|test]
# "selection" scores only dev and validation splits, "test" only the test splits (default: all).
set -e
run=$1; dev=${2:-cuda:0}; part=${3:-all}
sel="dev_4k:dev val_3k:val shared_val_tune:shared_val_tune"
tst="test_sub3k:test shared_test_sub:shared_test_sub"
case $part in selection) todo=$sel;; test) todo=$tst;; *) todo="$sel $tst";; esac
for s in $todo; do
  python experiments.py run --data data/${s%%:*}.csv --out results/lora/$run/${s##*:} \
    --variants civ_c_agent --lora checkpoints/lora/$run/best --device $dev
done
