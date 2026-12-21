#!/bin/bash
# Double-click to run on macOS (first run installs dependencies).
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/ then double-click again."
  read -p "Press Enter to close..."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo ""
echo "Starting CLV Intelligence at http://localhost:8501"
echo "Press Ctrl+C in this window to stop."
streamlit run app.py
