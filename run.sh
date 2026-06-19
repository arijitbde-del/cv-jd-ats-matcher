#!/usr/bin/env bash
# Launches the ATS ML system: FastAPI backend (port 8000) + static frontend (port 5500).
# Usage: bash run.sh

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Checking trained model artifacts..."
if [ ! -f "models/ats_classifier.joblib" ]; then
  echo "No trained model found. Training now (this generates the dataset + trains the model)..."
  python3 data/generate_dataset.py
  python3 models/train.py
else
  echo "Found trained model artifacts in models/."
fi

echo ""
echo "Starting FastAPI backend on http://localhost:8000 ..."
python3 -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

sleep 2

echo "Starting frontend on http://localhost:5500 ..."
cd frontend
python3 -m http.server 5500 &
FRONTEND_PID=$!
cd "$SCRIPT_DIR"

echo ""
echo "================================================================"
echo " Scanline ATS is running:"
echo "   Frontend:  http://localhost:5500"
echo "   Backend:   http://localhost:8000  (docs at /docs)"
echo "================================================================"
echo " Press Ctrl+C to stop both servers."
echo ""

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT
wait
