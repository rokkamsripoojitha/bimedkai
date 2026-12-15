# Threats to Validity, Limitations, and Hardware Blocker Audit

This document records all verified methodological, infrastructure, data, and compute limitations for the BiomedKAI reasoning-depth study.

---

## 1. Hardware, Inference Quota, and Execution Blockers

- **Local CPU Development Host:** Windows 10 x64 with `7.69 GB` physical RAM and no CUDA GPU (`torch.cuda.is_available() == False`). Unquantized `BioMistral/BioMistral-7B` weights require `13.49 GB` (`pytorch_model.bin`, `~14.5 GB` FP16 / `~29 GB` FP32), exceeding physical RAM. All unit tests running on the CPU host use `allow_test_mode=True` strictly within temporary directories (`test_end_to_end.py` isolated to `tmp_path`).
- **Absence of Free Serverless Inference Providers:** Online verification via `HfApi().model_info('BioMistral/BioMistral-7B')` confirmed `Inference: None` / `Provider Mapping: []`, and OpenRouter returned `[]` for `BioMistral-7B`. No hosted endpoint (`HF_INFERENCE_ENDPOINT`) is active without user-provisioned paid compute.
- **Google Colab Free-Tier Limits Observed Live:**
  - Genuine 4-bit NF4 inference was verified on Colab `Tesla T4` (`14.56 GB` VRAM, `4119.6 MB` peak allocated, `1.114s` smoke test, `test_gpu_integration.py` PASSED).
  - However, free Colab runtimes enforce ~90-minute maximum/inactivity cutoffs—disconnecting the ephemeral VM at `23/24` pilot configurations (`~79m` pilot execution) before archive creation.
  - Subsequent reconnection attempts encountered Colab free-tier GPU usage limits (`"Cannot connect to GPU backend — You cannot currently connect to a GPU due to usage limits in Colab"`) and human-verification (reCAPTCHA) challenges, which are strictly never bypassed.
- **Quantization Threat to Validity:** 4-bit NF4 quantization (`bitsandbytes`) introduces minor numerical precision differences relative to unquantized FP16/BF16 inference, though all four compared methods share identical quantized weights.

---

## 2. Knowledge Graph Provenance and Coverage

- **PrimeKG Absence on Current Host:** The pipeline fully implements and unit-tests (`tests/test_primekg_loader.py`) streaming ingestion of Harvard Dataverse **PrimeKG** (`129,375` nodes, `4,050,249` edges; Chandak et al., 2023) when placed at `data/raw/primekg.csv`. Because `primekg.csv` is not present locally, verified graph runs rely on the leakage-free `MedMCQA train` co-occurrence graph (`546` nodes, `294` edges, `60` hyperedges).
- **Structural Implications:** A `546`-node domain graph under-represents multi-hop relational coverage compared to full PrimeKG (`129K+` nodes), creating a concrete threat to external validity for graph-traversal advantage until full `primekg.csv` is mounted.

---

## 3. Sample Size and Statistical Power Under a 1-Hour Budget

- Full planned study scope (`21,600` evaluations across `3` seeds $\times$ `300` questions) requires `~60–65` continuous T4 GPU hours (`~10.3s/eval` average across Depths 1–3).
- Under a strict 60-minute GPU limit, the largest balanced single-session target is `N=10` paired questions across both datasets, 4 methods, and 3 depths (`240` genuine evaluations on `seed=42`, `~42m`). At `N=10`, Wilson 95% confidence intervals are wide ($\pm 25\text{--}30$ percentage points), and McNemar tests possess limited power to detect modest accuracy deltas ($<20$ pp), requiring explicit labeling as **exploratory / resource-bounded** findings rather than definitive confirmatory evidence.

---

## 4. Dataset Splits and Metric Boundaries

- **MedMCQA Test Labels Unavailable:** Evaluation uses the official labeled `validation` split (`4,183` items) with `train` (`182,822` items) reserved exclusively for leakage-free retrieval indexing (`0` overlap verified across `1,531` split IDs).
- **Regex Answer Extraction Sensitivity:** Exact-match scoring parses `Answer: [A/B/C/D]` or `Answer: [yes/no/maybe]` (with strict fallback patterns). Malformed or truncated completions that omit the answer tag before hitting `max_new_tokens=256` are logged transparently (`predicted_answer=None`) rather than guessed.
