#!/usr/bin/env bash
set -euo pipefail
python -m pytest -q
python -m scripts.plots
python -m scripts.feature_analysis
python -m scripts.demo_monitor
python -m scripts.smoke_api
