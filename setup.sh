#!/usr/bin/env bash
set -e

python -m pip install --upgrade pip
pip install -r requirements.txt
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
