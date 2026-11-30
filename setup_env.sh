#!/usr/bin/env bash
# Cria o ambiente virtual (.venv) e instala as dependencias. Uso: bash setup_env.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
$PY - <<'PYV'
import sys
assert sys.version_info >= (3, 10), f"Precisa de Python >= 3.10 (encontrado {sys.version.split()[0]})"
PYV
$PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
python -c "import numpy,pandas,scipy,sklearn,matplotlib,optuna,openpyxl;print('Ambiente OK: sklearn',sklearn.__version__,'| optuna',optuna.__version__,'| pandas',pandas.__version__)"
echo "Para ativar depois: source .venv/bin/activate"
