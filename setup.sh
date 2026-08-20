#!/bin/bash
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
playwright install chromium
echo "Setup complete. Run:  source .venv/bin/activate  &&  python -m codebot --prompt 'your task'"
