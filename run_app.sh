#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_PY="$SCRIPT_DIR/.venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "[1/3] Creating virtual environment (.venv)..."
    python3 -m venv "$SCRIPT_DIR/.venv"
fi

if ! "$VENV_PY" -c "import numpy, scipy, matplotlib, gradio" >/dev/null 2>&1; then
    echo "[2/3] Installing Python dependencies from requirements.txt..."
    "$VENV_PY" -m pip install --upgrade pip
    "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

echo "[3/3] Launching Audio Noise Reduction GUI (browser will open automatically)..."
exec "$VENV_PY" "$SCRIPT_DIR/app.py" --inbrowser "$@"
