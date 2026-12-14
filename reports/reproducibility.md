# Reproducibility Guide and System Audit

This document details the exact replication protocol, deterministic seeds, directory layout, and verification commands for:
**"Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning: BiomedKAI, KRAGEN, and HyperGraphRAG Against a Matched Chain-of-Thought Control"**

---

## 1. System Environment & Hardware Profiles

### Profile A: Laboratory NVIDIA GPU Computer (Recommended for Genuine Research Sweeps)
- **Target OS:** Ubuntu Linux (20.04/22.04 LTS) or Windows 10/11 x64
- **GPU:** NVIDIA GPU with $\ge 8$ GB VRAM (e.g. RTX 3080/4080/4090, A100, V100, T4)
- **CUDA:** 12.1+ / 11.8+
- **Python:** 3.10+ (recommended 3.11)
- **Key Libraries:** `torch>=2.4.0`, `transformers>=4.40.0`, `accelerate>=0.30.0`, `bitsandbytes>=0.43.0`, `faiss-cpu>=1.8.0`

### Profile B: Local Development / CI Environment (Unit Testing & Pipeline Validation)
- **Target OS:** Windows 11 / 10 x64 or macOS / Linux
- **RAM:** 8.0 GB
- **Execution:** CPU mode (`allow_test_mode=True` for automated tests)

---

## 2. Experimental Seeds and Determinism

All sampling, partitioning, and model operations are governed by fixed seeds:
- Seed 1: `42`
- Seed 2: `123`
- Seed 3: `999`

Seeds are set across Python `random`, `numpy`, and `torch` via `src.shared.reproducibility.set_seed()`.

Sample questions for each seed are cached in `data/processed/`:
- `medmcqa_seed_42_size_300.json`
- `medmcqa_seed_123_size_300.json`
- `medmcqa_seed_999_size_300.json`
- `pubmedqa_seed_42_size_300.json`
- `pubmedqa_seed_123_size_300.json`
- `pubmedqa_seed_999_size_300.json`

---

## 3. End-to-End Replication Workflow (CUDA GPU or Dedicated HF Inference Endpoint)

Option A (Dedicated NVIDIA GPU >= 8 GB VRAM) or Option B (Hosted `HF_INFERENCE_ENDPOINT` + `HF_TOKEN` serving `BioMistral/BioMistral-7B`):

```bash
# Option A: CUDA GPU Diagnostics
python scripts/diagnose_gpu.py

# Option B (Hosted Endpoint on CPU Laptop — requires explicit endpoint URL & HF token):
# set HF_TOKEN=hf_...          (PowerShell: $env:HF_TOKEN="hf_...")
# set HF_INFERENCE_ENDPOINT=https://...endpoints.huggingface.cloud
# python scripts/smoke_test_llm.py --backend hf_endpoint

# 1. Verify Leakage-Free Datasets, KG & FAISS Index
python scripts/validate_graph_and_index.py

# 2. Execute Automated Test Suite (71 tests)
python -m pytest tests/ -v

# 3. Run 1-Question Genuine Model Smoke Tests
python scripts/smoke_test_llm.py --backend auto
python scripts/smoke_test_embeddings.py

# 4. Run 20-Question Pilot Verification Sweep (seed=100, disjoint from eval)
python scripts/run_pilot.py --backend auto

# 5. Run Full Experimental Sweep (72 configurations: 4 methods x 2 datasets x 3 depths x 3 seeds)
python scripts/run_experiments.py --sample-size 300 --backend auto

# 6. Run Result Audit, Statistical Analysis (Holm-corrected), & 10 Publication Plots
python src/evaluation/validate_results.py
python scripts/analyze_results.py

# 7. Re-generate Final Comprehensive Research Report
python scripts/generate_report.py
```

---

## 4. Result Artifact Schema & Directory Separation

- **Genuine GPU Research Runs:** Stored atomically in `results/raw/*.jsonl`.
- **Pipeline-Validation / CPU Test-Only Runs:** Strictly isolated into `results/test_only/raw/*.jsonl`.
- **Derived CSV Tables:** Saved in `results/tables/*.csv` (or `results/test_only/tables/*.csv`).
- **Publication Figures:** Saved in `results/figures/*.png` and `results/figures/*.pdf`.
- **Per-Question Record Schema:**
  - `question_id`: Unique question identifier.
  - `dataset`: `medmcqa` or `pubmedqa`.
  - `method`: `biomedkai`, `kragen`, `hypergraph_rag`, or `flat_control`.
  - `depth`: `1`, `2`, or `3`.
  - `seed`: Random seed integer (`42`, `123`, `999`).
  - `predicted_answer`: Extracted model answer.
  - `reference_answer`: Ground truth label.
  - `is_correct`: `1` if exact match, else `0`.
  - `prompt_tokens`: Exact prompt token count via official BioMistral tokenizer.
  - `completion_tokens`: Exact generated token count.
  - `total_tokens`: Sum of prompt and completion tokens.
  - `llm_calls`: Number of actual LLM generation calls.
  - `retrieval_calls`: Number of vector store searches.
  - `reasoning_iterations`: Number of reasoning loops executed.
  - `wall_clock_time`: Elapsed seconds.
  - `peak_gpu_memory_mb`: Peak VRAM allocated during generation (MB).
  - `is_genuine_inference`: Boolean confirming genuine model weights were executed.
  - `model_backend`: `transformers` or `test_only_mode`.
