# Research Report: Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning

**Project Title:** Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning: BiomedKAI, KRAGEN, and HyperGraphRAG Against a Matched Chain-of-Thought Control

**Status:** PENDING GENUINE BIOMISTRAL-7B EXECUTION (Code Audit, Leakage Fixes, & CPU Verification Complete)

**Total Verified Records in `results/raw/`:** 0 (Genuine BioMistral-7B: 0)

---

## 1. Abstract & Executive Status

This study evaluates whether knowledge-graph-grounded biomedical RAG methods (**BiomedKAI / CARE-RAG**, **KRAGEN**, and **HyperGraphRAG**) outperform a matched-budget **Flat Chain-of-Thought Control** over **MedMCQA** and **PubMedQA** across reasoning depths $d \in \{1, 2, 3\}$, using the shared backbone **`BioMistral/BioMistral-7B`** and embedding model **`NeuML/biomedbert-base-embeddings`** with FAISS `IndexFlatIP`.

> [!IMPORTANT]
> **Integrity Notice:** Historical CPU outputs previously generated in `results/raw/` used `test_only_mode` heuristic keyword matching (`model_loaded=false`, `N=50`) and contained FAISS/KG data leakage. Those legacy records have been quarantined in `results/test_only/`, data leakage has been eliminated (`train` split corpus only, `0` eval overlap), and all four methods plus Holm-corrected statistical tests have been fixed and unit-verified. Genuine `BioMistral-7B` sweep execution awaits hardware capable of running 7B inference (the local CPU laptop has 7.69 GB total physical RAM without CUDA).

---

## 2. Research Questions & Experimental Design

1. **RQ1 (Accuracy Comparison):** Does any graph-structured method outperform the matched-budget flat control at depth 1, 2, or 3?
2. **RQ2 (Depth-Scaling Slope):** Does any graph method exhibit a greater accuracy-versus-depth slope than the flat control?
3. **RQ3 (Plateau Dynamics):** Does accuracy plateau or decline from depth 2 to depth 3?
4. **RQ4 (Computational Cost Overhead):** What additional latency, token usage, retrieval calls, and graph operations does graph structure introduce?
5. **RQ5 (Architectural Justification):** Does any empirical accuracy gain justify the engineering and runtime overhead?

### Shared Experimental Infrastructure
- **Backbone LLM:** `BioMistral/BioMistral-7B` (zero fine-tuning; identical decoding configuration across methods).
- **Embedding Model:** `NeuML/biomedbert-base-embeddings` (768-dim mean pooling, strict L2-normalization).
- **Vector Index:** FAISS `IndexFlatIP` built strictly from leakage-free `MedMCQA train` explanations (`0` overlap with validation/pilot/eval splits) + disjoint abstracts.
- **Matched Budget Protocol ($d \in \{1, 2, 3\}$):** Every method executes exactly $d$ vector retrieval calls (`top_k=3`) and $d$ LLM generation calls (`max_evidence_tokens=2048`, `max_total_tokens=3840`).
- **Random Seeds:** `42`, `123`, `999` (disjoint from Pilot `seed=100`).

---
## 3. Empirical Results (Genuine Runs Only)

**Status: Pending Full Sweep (Genuine BioMistral-7B Smoke Test & GPU Integration Verified).** No complete genuine `BioMistral-7B` sweep records are committed in `results/raw/` yet.
All placeholder/heuristic outputs (`test_only_mode`) are quarantined in `results/test_only/` and excluded from scientific claims.

### 3.1 Live GPU Verification & Measured Throughput (Google Colab Tesla T4)

- **Hardware Verified:** NVIDIA `Tesla T4` (`14.56 GB` VRAM, SM 7.5 Turing).
- **Model Verified:** `BioMistral/BioMistral-7B` (HF revision `9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`, 4-bit NF4 via `bitsandbytes`, `float16` compute dtype).
- **Smoke Test (`scripts/smoke_test_llm.py`):** `4119.6 MB` peak VRAM, `1.114s` latency, `243` prompt / `4` completion tokens, `Extracted Answer: [B] (Reference: [B]) -> Match: True`.
- **GPU Integration Test (`tests/test_gpu_integration.py`):** `1 passed in 76.71s`.
- **Pilot Timing & External Compute Blocker:** Disjoint pilot (`seed=100`, `N=20`, 480 evaluations) completed 23/24 configurations in ~79 minutes (~10.3s/eval across Depths 1–3) before Colab's ~90-minute runtime limit disconnected the VM prior to zipping; subsequent reconnection hit Google Colab free GPU usage limits. Full 72-configuration sweep execution requires dedicated/uninterrupted GPU quota or a hosted `HF_INFERENCE_ENDPOINT`.


---

## 4. Audit & Verification Artifacts

- **Complete Research Paper:** [`reports/research_paper.md`](research_paper.md) ([PDF](research_paper.pdf))
- **Independent Code Audit:** [`reports/code_audit.md`](code_audit.md)
- **Methodology & Literature Fidelity:** [`reports/methodology.md`](methodology.md)
- **Limitations & Threats to Validity:** [`reports/limitations.md`](limitations.md)
- **Reproducibility Guide:** [`reports/reproducibility.md`](reproducibility.md)
