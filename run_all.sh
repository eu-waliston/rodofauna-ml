#!/usr/bin/env bash
# Uso: bash run_all.sh          -> teste rapido (~3 min)
#      bash run_all.sh full     -> execucao completa dos resultados do relatorio (~10-15 min)
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
DATA=data/raw/rodofauna_ibram.csv
if [ "$1" = "full" ]; then
  python main.py --data $DATA --out results --trials 25
else
  python main.py --data $DATA --out results_quick --quick --trials 3 --epochs 20
fi
