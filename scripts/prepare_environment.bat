@echo off
REM ==============================================================================
REM Windows Environment Setup Script for Biomedical KG Reasoning Experiment
REM ==============================================================================

echo === [1/4] Checking Python Version ===
python --version

echo === [2/4] Installing Pinned Dependencies ===
pip install -r requirements.txt

echo === [3/4] Running Hardware & GPU Preflight Diagnostics ===
python scripts/diagnose_gpu.py

echo === [4/4] Environment Ready! ===
echo Next steps:
echo   1. python scripts/download_datasets.py
echo   2. python scripts/build_graph.py --smoke-test (or with --primekg-path data/raw/primekg.csv)
echo   3. python scripts/build_index.py
echo   4. python scripts/smoke_test_llm.py
echo   5. python scripts/run_pilot.py
