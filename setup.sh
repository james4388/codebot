#!/bin/bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
echo "Setup complete! Run 'source venv/bin/activate' then 'python main.py' to start."
