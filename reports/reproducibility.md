# Reproducibility Guide and Execution Commands

This guide provides exact, audited commands to reproduce environment validation, leakage checks, automated tests, the 1-hour balanced GPU execution mode, and full-scale evaluation for:
**"Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning: BiomedKAI, KRAGEN, and HyperGraphRAG Against a Matched Chain-of-Thought Control."**

---

## 1. Hardware & Software Profiles

- **GPU Execution Profile (Required for Genuine Inference):** NVIDIA GPU with $\ge 8\text{ GB}$ VRAM (e.g., Colab Tesla T4 `14.56 GB`, RTX 3080/4090, A100), CUDA 11.8+/12.x+, Python 3.10+, `torch>=2.4.0`, `transformers>=4.40.0`, `accelerate>=0.30.0`, `bitsandbytes>=0.43.0`, `faiss-cpu>=1.8.0`, `reportlab`.
- **Hosted Endpoint Profile:** Dedicated `HF_INFERENCE_ENDPOINT` + `HF_TOKEN` environment variables serving exact checkpoint `BioMistral/BioMistral-7B` (`backend="hf_endpoint"`).
- **Local CPU Profile (Tests & Auditing Only):** CPU host runs all `70` non-CUDA unit tests cleanly (`test_gpu_integration.py` requires CUDA and skips automatically on CPU).

---

## 2. Deterministic Seeds & Disjoint Splits (`data/processed/`)

- **Pilot Split:** `seed=100` (`N=20`, strictly disjoint from evaluation splits).
- **Evaluation Splits:** `seeds = {42, 123, 999}` (`N=300` cached per dataset/seed; `N=10` balanced subset uses deterministic slice of `seed=42`).
- **Retrieval Corpus & KG Isolation:** `scripts/build_index.py` and `scripts/build_graph.py --smoke-test` ingest strictly `MedMCQA train` explanations (`0` overlap verified across `1,531` split IDs). Optional full PrimeKG integration runs with `--primekg-path data/raw/primekg.csv`.

---

## 3. Verified Commands

### A. Local Verification, Leakage Audit & Full Unit Suite
```bash
python scripts/validate_graph_and_index.py
python src/evaluation/validate_results.py
python -m pytest tests/ -v
```
Expected local CPU outputs:
- `validate_graph_and_index.py` $\rightarrow$ `AUDIT STATUS: ALL ARTIFACTS VERIFIED AND VALID (ZERO LEAKAGE)`
- `validate_results.py` $\rightarrow$ `Status: NO_DATA` (when `results/raw/` contains no sweep files)
- `pytest tests/ -v` $\rightarrow$ `70 passed, 1 skipped` (`test_gpu_integration.py` skipped without CUDA)

### B. One-Hour Balanced GPU Execution (`240` Genuine Evaluations, `~42–48` min on Tesla T4)
Execute in Google Colab (`notebooks/run_biomedkai_gpu.ipynb`) or on a CUDA workstation:
```bash
python scripts/diagnose_gpu.py
python scripts/download_datasets.py
python scripts/build_graph.py --smoke-test
python scripts/build_index.py --device cuda --max-docs 1000 --batch-size 16
python scripts/validate_graph_and_index.py
python scripts/smoke_test_llm.py --backend transformers --quantization 4bit
python scripts/run_experiments.py --backend transformers --quantization 4bit --sample-size 10 --seeds 42
python src/evaluation/validate_results.py
python scripts/analyze_results.py
python scripts/generate_report.py
python scripts/export_paper_pdf.py
```

### C. Batched Pilot & Full Multi-Seed Sweep (Dedicated GPU / Uninterrupted Compute)
```bash
# Disjoint Pilot batched by dataset (~38 min each on T4)
python scripts/run_pilot.py --backend transformers --quantization 4bit --seed 100 --sample-size 20 --datasets medmcqa
python scripts/run_pilot.py --backend transformers --quantization 4bit --seed 100 --sample-size 20 --datasets pubmedqa

# Full 72-configuration sweep (resumable per-question JSONL checkpoints)
python scripts/run_experiments.py --backend transformers --quantization 4bit --sample-size 300 --seeds 42 123 999
```

---

## 4. Result Isolation & PDF Compilation

- **Genuine Evaluation Logs:** `results/raw/{method}_{dataset}_depth{depth}_seed{seed}.jsonl`
- **Genuine Pilot Logs:** `results/pilot/{method}_{dataset}_depth{depth}_seed{seed}.jsonl`
- **Quarantined Legacy CPU Simulations:** `results/test_only/` (never read by `validate_results.py` or `analyze_results.py`)
- **PDF Manuscript Export:** `python scripts/export_paper_pdf.py` compiles `reports/research_paper.md` (with genuine PNG plots when present) into `reports/research_paper.pdf`.
