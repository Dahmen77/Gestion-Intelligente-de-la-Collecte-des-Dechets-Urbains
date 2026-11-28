#!/usr/bin/env bash
cd "$(dirname "$0")"
PY=python3.11; command -v "$PY" >/dev/null || PY=python3.12; command -v "$PY" >/dev/null || PY=python3
[ -d .venv ] || "$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt && python app.py
