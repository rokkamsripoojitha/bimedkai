# Experimental Results and Execution Audit

**Status:** PENDING FULL GENUINE SWEEP (Colab T4 4-Bit Inference & GPU Integration Verified; Free GPU Quota Exhausted After Interrupted Pilot)

**Total Verified Genuine Evaluation Records in `results/raw/`:** `0` / `21,600` planned (`validation_audit.json` status: `NO_DATA`)

---

## 1. Genuine Hardware & Model Verification Results (Observed on Google Colab Tesla T4)

Before launching multi-hour sweeps, genuine 4-bit NF4 `BioMistral/BioMistral-7B` execution was verified live on an NVIDIA `Tesla T4` GPU (`14.56 GB` VRAM, Turing Compute Capability `7.5`).

| Verification Check | Observed Value / Outcome | Environment & Notes |
| :--- | :--- | :--- |
| **Model Identity & Revision** | `BioMistral/BioMistral-7B` (`9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`) | Verified loaded into CUDA VRAM (`allow_test_mode=False`) |
| **Quantization & Compute Dtype** | `4bit` NF4 (`bitsandbytes`), native `float16` | Switched SM 7.5 from slow `bfloat16` emulation to `float16` |
| **Smoke Test (Before `[INST]` Fix)** | Latency `13.275s`, `235` prompt / `39` comp tokens | Emitted raw continuation `[ev1] ...` without `Answer:`; `[None]` |
| **Smoke Test (After `[INST]` + FP16 Fix)** | Latency **`1.114s`** (`1.111s` first run), `243` prompt / `4` comp tokens, **`4119.6 MB` peak VRAM** | Generated exact **`Answer: B`** (`Extracted: [B]`, Reference: `[B]`, **`Match: True`**) |
| **GPU Integration Pytest** | `tests/test_gpu_integration.py::test_genuine_biomistral_4bit_gpu_loading` | **PASSED** (`1 passed in 76.71s`) |
| **Embeddings & FAISS Audit** | `NeuML/biomedbert-base-embeddings` (`dim=768`, `norm=1.000000`) | `1,000` FAISS docs on Colab (`500` locally), `0` eval overlap, `0.06 ms` KG lookup |

---

## 2. Planned vs. Completed Evaluation Coverage

Per open-science reporting rules, we strictly distinguish the full planned matrix, the interrupted pilot execution, and the 1-hour balanced GPU execution configuration designed for constrained T4 sessions:

| Experimental Tier | Scope (`Datasets × Seeds × N × Methods × Depths`) | Planned Evals | Completed & Persisted | Status / Cause |
| :--- | :--- | :---: | :---: | :--- |
| **Original Full Target** | `2 × 3 × 300 × 4 × 3` (MedMCQA & PubMedQA; seeds `42, 123, 999`) | `21,600` | `0` | Requires `~60–65` T4 GPU hours (`~10.3s/eval`) |
| **Disjoint Pilot (`seed=100`)** | `2 × 1 × 20 × 4 × 3` | `480` | `0` persisted (`23/24` configs ran in `~79m`) | Colab ~90m runtime limit disconnected ephemeral VM before zipping |
| **1-Hour Balanced T4 Target** | `2 × 1 × 10 × 4 × 3` (`seed=42`, `10` paired Qs/dataset) | `240` | `0` (ready to run) | Blocked by Colab free-tier GPU quota & reCAPTCHA verification |
| **Legacy CPU Validation (`test_only_mode`)** | Quarantined in `results/test_only/` (`N=50`) | — | Excluded | Heuristic keyword placeholder (`is_genuine_inference=False`); never reported |

### Measured Throughput Breakdown (From Interrupted Colab T4 Pilot Logs)
Direct console timestamps observed during the live Colab T4 pilot (`seed=100`, `N=20` MedMCQA) revealed asymmetric depth cost driven by intermediate reasoning token generation (`max_new_tokens=256`):
- **`flat_control` (`MedMCQA`, `N=20`):** Depth 1 = `21s` (`1.05s/q`); Depth 2 = `3m 38s` (`10.9s/q`); Depth 3 = `6m 34s` (`19.7s/q`).
- **`biomedkai` (`MedMCQA`, `N=20`):** Depth 1 = `31s` (`1.55s/q`); Depth 2 = `4m 18s` (`12.9s/q`); Depth 3 = `7m 36s` (`22.8s/q`).
- **`kragen` (`MedMCQA`, `N=20`):** Depth 1 = `27s` (`1.35s/q`); Depth 2 = `3m 18s` (`9.9s/q`).
- **Observed Mean Cost Across Depths 1–3:** `~10.3 seconds` per question evaluation (`23/24` configs $\approx 460$ evaluations completed in `~79 minutes`), establishing that **`N=10` paired questions across both datasets and all 4 methods × 3 depths (`240` evaluations, `~41–44m` runtime)** is the largest balanced genuine experiment feasible inside a strict 60-minute T4 session.

---

## 3. Empirical Tables & Statistical Outputs

**No empirical accuracy tables, Wilson confidence intervals, Holm-corrected McNemar p-values, or result graphs are populated in `results/tables/` or `results/figures/` yet** because zero genuine sweep JSONL records exist on disk (`results/processed/validation_audit.json` reports `overall_status: "NO_DATA"`).

Once a genuine T4 / workstation sweep completes (`python scripts/run_experiments.py --sample-size 10 --seeds 42`), executing:
```bash
python src/evaluation/validate_results.py
python scripts/analyze_results.py
python scripts/generate_report.py
python scripts/export_paper_pdf.py
```
automatically populates `accuracy_summary.csv`, `confidence_intervals.csv`, `statistical_tests.csv`, `depth_analysis.csv`, `latency_summary.csv`, `token_summary.csv`, `cost_comparison.csv`, `method_comparison.csv`, and all 13 PNG/PDF figures into `results/` and updates this file.
