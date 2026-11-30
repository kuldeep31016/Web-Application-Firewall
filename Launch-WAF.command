#!/usr/bin/env bash
###############################################################################
#  Transformer WAF — one-click launcher (macOS / Linux)
#
#  Double-click this file in Finder (macOS) to:
#    1. create the Python environment the first time,
#    2. install dependencies the first time,
#    3. train the models if they are missing,
#    4. start the detection service, and
#    5. open the dashboard in your browser.
#
#  To stop the server, close this window or press Ctrl+C.
###############################################################################
set -euo pipefail

# Always run from the folder this script lives in, then enter the app.
cd "$(dirname "$0")/transformer-waf"

PORT="${PORT:-8000}"
URL="http://localhost:${PORT}"

echo "============================================================"
echo "  Transformer WAF  —  starting up"
echo "============================================================"

# --- pick a Python that has PyTorch wheels (3.12 / 3.11 preferred) ----------
PY=""
for cand in python3.12 python3.11 python3.13 python3; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  echo "ERROR: Python 3 not found. Install it from https://www.python.org/downloads/"
  read -r -p "Press Enter to close..." _; exit 1
fi

# --- virtual environment + dependencies (first run only) --------------------
if [ ! -d venv ]; then
  echo "[1/4] Creating virtual environment (first run only)..."
  "$PY" -m venv venv
fi
# shellcheck disable=SC1091
source venv/bin/activate

echo "[2/4] Installing / checking dependencies (first run downloads PyTorch, ~150 MB)..."
pip install -q --upgrade pip
pip install -q -r requirements.txt

# --- models (train only if missing) -----------------------------------------
echo "[3/4] Checking trained models..."
if [ ! -f models/checkpoints/best.pt ]; then
  echo "       WAF anomaly model missing -> training (a few minutes)..."
  PYTHONPATH=. python scripts/prepare_waf_data.py
  PYTHONPATH=. python scripts/train_quick.py --epochs 40 --batch 64 --vocab 5000 --embed 128 --heads 4 --layers 3 --ff 256 --maxlen 128 --lr 5e-4
  PYTHONPATH=. python scripts/calibrate_threshold.py --benign-percentile 0.99 --write
fi
if [ ! -f data/phishing/urls.csv ]; then
  echo "       Phishing dataset missing -> downloading PhiUSIIL (~15 MB)..."
  PYTHONPATH=. python scripts/fetch_phishing_dataset.py
fi
if [ ! -f models/phishing/url_classifier_baseline.pt ] || [ ! -f models/phishing/url_classifier_robust.pt ]; then
  echo "       URL classifiers missing -> training both variants (~15 min on CPU)..."
  PYTHONPATH=. python scripts/train_url_classifier.py --variant both --epochs 3 --rebuild-vocab
fi

# --- open the browser once the server answers -------------------------------
(
  for _ in $(seq 1 60); do
    if curl -s -o /dev/null "http://localhost:${PORT}/"; then break; fi
    sleep 1
  done
  if command -v open  >/dev/null 2>&1; then open  "$URL";        # macOS
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$URL"; # Linux
  fi
) &

echo "[4/4] Starting the service on ${URL}"
echo "       API key: dev-key    (close this window or press Ctrl+C to stop)"
echo "============================================================"
PYTHONPATH=. exec python -m uvicorn src.api.detection_api:app --host 0.0.0.0 --port "${PORT}"
