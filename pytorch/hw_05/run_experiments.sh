#!/bin/bash
# Все запуски для REPORT.md: бейзлайны, два варианта TIGER на val (отличаются числом эпох),
# выбор варианта по NDCG@10 на val, затем test и разбор запроса для выбранного.
# Запуск из папки задания: bash run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python3}
SEED=42
EPOCHS_A=3
EPOCHS_B=6
mkdir -p results

timed() {  # timed <имя> <команда...>: JSON в results/<имя>.json, время в results/times.txt
  local name=$1; shift
  local start=$(date +%s)
  "$@" > "results/$name.json"
  echo "$name $(( $(date +%s) - start )) с: $*" >> results/times.txt
}

[ -f data/catalog.json ] || $PY prepare.py
: > results/times.txt
{ $PY --version; $PY -c 'import torch; print("torch", torch.__version__)'; uname -m; } > results/env.txt 2>&1

timed baseline_val $PY run.py --model baseline --split val
timed bert4rec_both $PY run.py --model bert4rec --split both

# два варианта TIGER параллельно, по 6 потоков на каждый
timed tiger_e${EPOCHS_A}_val env OMP_NUM_THREADS=6 $PY run.py --model tiger --seed $SEED --epochs $EPOCHS_A --split val &
timed tiger_e${EPOCHS_B}_val env OMP_NUM_THREADS=6 $PY run.py --model tiger --seed $SEED --epochs $EPOCHS_B --split val &
wait

BEST=$($PY -c "
import json
a = json.load(open('results/tiger_e${EPOCHS_A}_val.json'))['val']['NDCG@10']
b = json.load(open('results/tiger_e${EPOCHS_B}_val.json'))['val']['NDCG@10']
print(${EPOCHS_B} if b > a else ${EPOCHS_A})")
echo "выбрано эпох: $BEST" >> results/times.txt

# test выбранного варианта и разбор запроса в одном обучении (тот же seed и число эпох)
start=$(date +%s)
$PY analysis.py --epochs "$BEST" --seed $SEED --split test --out results/analysis_test.json > /dev/null
echo "analysis_test $(( $(date +%s) - start )) с: $PY analysis.py --epochs $BEST --seed $SEED --split test" >> results/times.txt
echo "готово, результаты в results/"
