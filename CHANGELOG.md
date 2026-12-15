# Changelog: Research-Grade Architecture, Fairness Audits, and Reproducibility

All notable technical changes, methodological audits, and experimental safeguards implemented in this repository are documented below.

---

## [2.1.1] - Colab T4 GPU Verification, Chat Template Fix & Pilot Batching

- **Mistral Instruct Template & T4 Precision (`src/shared/llm.py`):** Applied `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` (`<s>[INST] ... [/INST]`) with `add_special_tokens=False` to fix instruction-following on `BioMistral/BioMistral-7B`; switched Turing GPUs (SM < 8.0, including Tesla T4 SM 7.5) from emulated `bfloat16` to native `float16` 4-bit NF4 compute dtype (`1.111–1.114s` smoke-test latency vs `13.275s` previously, `4119.6 MB` peak VRAM, `Match: True`), and fixed `_commit_hash` revision capture on fresh HF caches (`9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`).
- **Pilot Isolation & Batching (`scripts/run_pilot.py`, `src/evaluation/pilot.py`):** Isolated pilot checkpoints (`seed=100`) to `results/pilot/` and added `--datasets` batching so each dataset finishes within ~40-minute Colab GPU windows.
- **Colab GPU Verification & Observed Quota Blocker:** Verified genuine 4-bit NF4 `BioMistral/BioMistral-7B` smoke test + `tests/test_gpu_integration.py` PASSED on Google Colab `Tesla T4` (`14.56 GB` VRAM). Pilot reached 23/24 configurations (~79 min) before Colab's ~90-minute session limit disconnected the runtime and subsequently hit free Colab GPU quota limits.

---

## [2.1.0] - Zero-Leakage Audit, Method Fairness, Validator Fix & Hosted/Colab GPU Support

### 1. Zero-Leakage Dataset & Retrieval Pipeline (`scripts/download_datasets.py`, `scripts/build_index.py`, `scripts/build_graph.py`)
- **Eliminated Evaluation Leakage:** Replaced `medmcqa(split="validation")` explanations in FAISS index and smoke-test KG construction with strictly disjoint `medmcqa(split="train")` explanations and non-evaluation `PubMedQA` abstracts (`0` overlap verified across all `1,531` split IDs).
- **Pilot Isolation:** Assigned pilot evaluation to dedicated `seed=100` (`N=20`) and excluded pilot IDs from evaluation seeds `42, 123, 999`.

### 2. Method Fairness & Multi-Step Reasoning (`src/methods/`)
- **Matched Retrieval & LLM Budgets:** Updated `KRAGENMethod` to query `self.kg`, condition subproblem decomposition on prior reasoning and KG entities, and match `retrieval_calls == llm_calls == reasoning_iterations == depth` (`top_k=3`).
- **Readable Entity Names & Provenance:** Updated `BiomedKAIMethod` and `HyperGraphRAGMethod` to resolve canonical graph node IDs to human-readable biomedical names, separate `graph_operations` from `hypergraph_operations`, accumulate intermediate `[Iteration i Reasoning]` steps cleanly, and propagate `response.error`.

### 3. BioMistral-7B Client & Validator Integrity (`src/shared/llm.py`, `src/evaluation/validate_results.py`, `src/evaluation/full_sweep.py`)
- **Hosted Endpoint Client:** Added `backend="hf_endpoint"` supporting `HF_TOKEN` + `HF_INFERENCE_ENDPOINT` with exponential-backoff retries, checkpoint revision tracking, latency decomposition, and mandatory live test-question verification.
- **Balanced Sweep Ordering:** Reordered `FullSweepOrchestrator` (`seed -> dataset -> method -> depth`) so each completed seed covers both datasets, all 4 methods, and all 3 depths.
- **Validator Fix (`NO_DATA` & Cross-File Duplicates):** Fixed `validate_results_directory()` to return `overall_status="NO_DATA"` on empty result directories and detect duplicate `(dataset, method, depth, seed, question_id)` records across JSONL files.

### 4. Statistical Analysis, 10 Figures & Notebooks (`src/evaluation/statistical_analysis.py`, `notebooks/run_biomedkai_gpu.ipynb`)
- **Holm-Bonferroni & Effect Sizes:** Added step-down Holm-Bonferroni correction, discordant pairs, odds ratios, Cohen's $g$, deduplicated pooled Wilson 95% CIs, cost per correct answer, and all 10 PNG/PDF figure exporters.
- **Colab / GPU Runner Notebook:** Added `notebooks/run_biomedkai_gpu.ipynb` for end-to-end execution of genuine `BioMistral-7B` inference on T4/A100 GPUs.

---

## [2.0.0] - Hardware-Safe Architecture & PrimeKG Integration
- Upgraded `BioMistralLLM` with 4-bit NF4 quantization (`bitsandbytes`), singleton caching, and fail-loud semantics (`allow_test_mode=False`).
- Quarantined historical `test_only_mode` outputs from `results/raw/` into `results/test_only/`.
- Added `load_primekg_csv()` and $O(M)$ inverted $n$-gram entity lookup in `BiomedicalKnowledgeGraph`.
- Added hard 2,048-token evidence limits and 3,840-token prompt bounds in `src/shared/prompts.py`.
