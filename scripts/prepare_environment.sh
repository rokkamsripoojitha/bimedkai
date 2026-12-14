#!/usr/bin/env bash
# ==============================================================================
# Linux Environment Setup Script for Biomedical KG Reasoning Experiment
# ==============================================================================
set -e

echo "=== [1/5] Checking Python Version ==="
python3 --version

echo "=== [2/5] Installing / Upgrading PyTorch with CUDA 12.1 ==="
# Install PyTorch with CUDA support if nvidia-smi is available
if command -v nvidia-smi &> /dev/null; then
    echo "NVIDIA GPU detected. Installing CUDA 12.1 PyTorch wheels..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
else
    echo "No NVIDIA GPU detected. Installing standard PyTorch..."
    pip install torch
fi

echo "=== [3/5] Installing Pinned Project Dependencies ==="
pip install -r requirements.txt

echo "=== [4/5] Running Hardware & GPU Preflight Diagnostics ==="
python scripts/diagnose_gpu.py

echo "=== [5/5] Environment Ready! ==="
echo "Next steps:"
echo "  1. python scripts/download_datasets.py"
echo "  2. python scripts/build_graph.py --smoke-test (or with --primekg-path data/raw/primekg.csv)"
echo "  3. python scripts/build_index.py"
echo "  4. python scripts/smoke_test_llm.py"
echo "  5. python scripts/run_pilot.py"
