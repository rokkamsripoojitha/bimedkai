# Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning: BiomedKAI, KRAGEN, and HyperGraphRAG Against a Matched Chain-of-Thought Control

**Execution Status:** Audited & GPU-Verified Pipeline; Full Genuine Sweep Pending GPU Allocation (`results/raw/` = `0` records, `NO_DATA`)  
**Backbone Model:** `BioMistral/BioMistral-7B` (Revision `9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`, 4-bit NF4 `float16`)  
**Embedding & Index:** `NeuML/biomedbert-base-embeddings` (768-dim L2-normalized) + `FAISS IndexFlatIP`

---

## Abstract

Knowledge-graph-augmented retrieval-augmented generation (Graph-RAG) is frequently credited with improving biomedical question answering over dense text baselines. Yet standard benchmark comparisons rarely equate computational budgets across methods: graph pipelines routinely execute extra retrieval hops, entity traversals, and multi-stage decompositions while flat controls run single-pass prompting. To decouple relational topology from raw reasoning compute, we evaluate three Graph-RAG architectures—**BiomedKAI / CARE-RAG** (depth-governed knowledge-graph traversal), **KRAGEN** (Graph-of-Thoughts subproblem decomposition grounded in KG relations; Matsumoto et al., 2024), and **HyperGraphRAG** (multi-entity hyperedge expansion; Luo et al., 2025)—against a strictly matched **Flat Chain-of-Thought Control** at identical reasoning depths $d \in \{1, 2, 3\}$ on **MedMCQA** (Pal et al., 2022) and **PubMedQA** (Jin et al., 2019). All architectures share an un-tuned `BioMistral/BioMistral-7B` backbone (Labrak et al., 2024), shared dense vector index (`NeuML/biomedbert-base-embeddings`), leakage-free corpus construction (`0` overlap across `1,531` split IDs), strict $2,048$-token evidence limits, and $3,840$-token prompt bounds. Live execution on Google Colab (`Tesla T4`, `14.56 GB` VRAM) confirmed genuine 4-bit NF4 `BioMistral-7B` inference (`4119.6 MB` peak VRAM, `1.114s` smoke-test latency, exact answer match `[B]`), resolved Mistral `[INST]` template formatting, and passed the dedicated CUDA GPU integration test (`70 passed, 1 skipped` locally; `1 passed` on T4). Full multi-seed empirical execution (`21,600` planned evaluations; `480`-eval disjoint pilot reached `23/24` configs in `~79m` before session timeout) remains incomplete due to Colab free-tier GPU usage limits and human-verification gates. Accordingly, zero fabricated empirical results are reported; instead, we deliver the fully verified software, audit trail, 1-hour balanced T4 protocol (`240` evaluations, `~42m`), and Holm-Bonferroni statistical analysis harness.

---

## 1. Introduction and Research Motivation

Large language models (LLMs) deployed in clinical decision support and biomedical QA remain vulnerable to factual hallucinations when parametric memory is queried without external grounding. Domain-specific pretraining—exemplified by `BioMistral-7B` (Labrak et al., 2024)—improves medical fluency, while dense Retrieval-Augmented Generation (RAG) reduces unsupported claims by conditioning generation on literature snippets. Recently, structured **Graph-RAG** methods have proposed organizing biomedical knowledge into relational triples or hyperedges to enable multi-hop mechanistic inference across diseases, drugs, genes, and phenotypes (Chandak et al., 2023; Matsumoto et al., 2024; Luo et al., 2025).

Despite encouraging empirical claims, cross-architecture comparisons often suffer from a critical methodological confounder: **unmatched inference budgets**. A Graph-RAG system that performs $d=2$ or $d=3$ decomposition, retrieval, and synthesis steps is commonly compared against a $d=1$ flat dense-RAG baseline. Any observed accuracy improvement could reflect either genuine structural benefit from graph connectivity or simply extra LLM reasoning turns and additional retrieved passages. This work enforces exact matched logical-depth, LLM-call, and dense-retrieval budgets ($I = C_{\text{LLM}} = C_{\text{ret}} = d$) across three Graph-RAG variants and a sequential flat CoT control to test whether biomedical graph topology provides independent explanatory power.

---

## 2. Research Questions and Hypotheses

1. **RQ1 (Matched-Budget Accuracy):** At equal logical depth $d \in \{1, 2, 3\}$, does BiomedKAI, KRAGEN, or HyperGraphRAG outperform the Flat Chain-of-Thought Control on MedMCQA or PubMedQA?
2. **RQ2 (Depth-Scaling Slope):** Does any graph-structured method exhibit a steeper positive accuracy slope across $d \in \{1, 2, 3\}$ than flat iterative retrieval-and-reasoning?
3. **RQ3 (Context Dilution & Saturation):** Does accuracy plateau or decline from $d=2$ to $d=3$ ($\Delta(2 \rightarrow 3) \le 0$) as retrieved passages and intermediate traces accumulate?
4. **RQ4 (Latency & Token Overhead):** What additional wall-clock latency, token consumption, and graph/hypergraph traversal cost does graph machinery impose?
5. **RQ5 (Accuracy–Cost Trade-off):** Under paired evaluation, do potential accuracy gains justify knowledge-graph construction and traversal complexity?

**Null Hypothesis ($H_0$):** Under identical LLM backbone, retriever, corpus, token ceilings, and $d$-step call budgets, no graph method achieves a statistically significant paired accuracy difference versus `flat_control` after Holm-Bonferroni correction ($\alpha = 0.05$).

---

## 3. Related Work

- **Biomedical Language Models & Embeddings:** `BioMistral-7B` adapts Mistral-7B-Instruct via continued pretraining on PubMed Central open-access literature (Labrak et al., 2024). Dense passage encoding leverages domain-specific `PubMedBERT` / `BiomedBERT` encoders (Gu et al., 2021) via `NeuML/biomedbert-base-embeddings` paired with exact inner-product search in FAISS (`IndexFlatIP`; Johnson et al., 2019).
- **BiomedKAI / CARE-RAG:** Modular context-aware Graph-RAG routing traverses biomedical relational paths around extracted query seed entities over $d$ controlled hops before evidence fusion and clinical evaluation.
- **KRAGEN (Matsumoto et al., 2024):** Combines Graph-of-Thoughts prompting (Besta et al., 2024) with vectorized knowledge-graph retrieval to decompose complex biomedical queries into subproblems, retrieve evidence per node, and aggregate answers.
- **HyperGraphRAG (Luo et al., 2025):** Generalizes binary KG edges $(u, v)$ to $n$-ary hyperedges $e = \{v_1, \dots, v_k\}$ representing multi-entity clinical syndromes and pathways, performing $d$-order hyperedge neighborhood intersection expansion.
- **Biomedical Knowledge Graphs:** **PrimeKG** (Chandak et al., 2023) integrates 20 biomedical resources across `129,375` nodes and `4,050,249` edges spanning 10 biological scales.

---

## 4. Dataset Descriptions and Leakage Prevention

| Dataset | Source & License | Task Format | Eval Split & Size | Leakage-Free Corpus Source |
| :--- | :--- | :--- | :--- | :--- |
| **MedMCQA** (Pal et al., 2022) | `openlifescienceai/medmcqa` (AIIMS/NEET-PG) | 4-option MCQA (`A/B/C/D`) | `validation` (`4,183` items) | Explanations strictly from `train` (`2,000` items sampled) |
| **PubMedQA** (Jin et al., 2019) | `qiaojin/PubMedQA` (`pqa_labeled`) | Literature ternary QA (`yes/no/maybe`) | `train` (`1,000` labeled items partitioned) | Disjoint non-eval abstracts (`0` ID overlap) |

*Table 1: Benchmark datasets and corpus separation.* Automated auditing (`scripts/validate_graph_and_index.py` and `tests/test_dataset_and_leakage.py`) verified **`0` overlap** across all `1,531` pilot (`seed=100`, `N=20`) and evaluation (`seeds 42, 123, 999`) question IDs against both `FAISS` metadata documents and `BiomedicalKnowledgeGraph` nodes.

---

## 5. Experimental Design and Matched Reasoning Budgets

Every evaluated method (`flat_control`, `biomedkai`, `kragen`, `hypergraph_rag`) runs under identical runtime invariants verified by `ExperimentRunner` (`strict_budget_check=True`):

| Dimension | BiomedKAI | KRAGEN | HyperGraphRAG | Flat Control |
| :--- | :--- | :--- | :--- | :--- |
| **Reasoning Iterations ($I$)** | $d$ | $d$ | $d$ | $d$ |
| **LLM Calls ($C_{\text{LLM}}$)** | $d$ | $d$ | $d$ | $d$ |
| **FAISS Calls ($C_{\text{ret}}$)** | $d$ (`top_k=3`) | $d$ (`top_k=3`) | $d$ (`top_k=3`) | $d$ (`top_k=3`) |
| **Structural Mechanism** | Pairwise $d$-hop KG traversal | KG-grounded GoT subproblem DAG | $d$-order hyperedge expansion | **None (`0` graph ops)** |
| **Max Evidence / Prompt Tokens** | `2,048` / `3,840` | `2,048` / `3,840` | `2,048` / `3,840` | `2,048` / `3,840` |

*Table 2: Matched-budget experimental controls across all four reasoning methods.*

---

## 6. Model and Implementation Details

- **LLM Engine (`src/shared/llm.py`):** Singleton `BioMistral/BioMistral-7B` loader supporting CUDA 4-bit NF4 (`bitsandbytes`), dedicated `HF_INFERENCE_ENDPOINT`, deterministic decoding (`temperature=0.0`, `max_new_tokens=256`), true tokenizer counting, peak CUDA memory tracking, and fail-loud execution (`allow_test_mode=False`). Prompts wrap `(system_prompt, user_prompt)` via `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` (`<s>[INST] ... [/INST]`) with `add_special_tokens=False`. On Turing SM 7.5 hardware (`Tesla T4`), 4-bit compute dtype uses native `float16` rather than emulated `bfloat16`.
- **Fast Entity Lookup (`src/shared/knowledge_graph.py`):** $O(M)$ inverted token $n$-gram lookup index avoiding $O(N)$ per-question graph scans (`0.06 ms` lookup on smoke-test KG; benchmarked `< 1.0 ms` on `100,000` synthetic nodes in `tests/test_entity_lookup.py`).
- **Context Safety (`src/shared/prompts.py`):** Boundary-safe `build_evidence_block(max_tokens=2048)` plus `validate_prompt_budget(max_total_tokens=3840)` protecting the question and answer-format instructions.
- **Atomic Checkpointing (`src/utils/checkpointing.py`):** Question-level JSONL append checkpointing isolated between `results/raw/` (main evaluation), `results/pilot/` (`seed=100`), and `results/test_only/` (legacy CPU unit tests).

---

## 7. Genuine Experimental Results and Execution Accounting

### 7.1 Planned vs. Completed Evaluation Matrix

| Experimental Tier | Planned Evaluations | Persisted Genuine Evals | Status |
| :--- | :---: | :---: | :--- |
| **Original Full Target** (`2 datasets × 3 seeds × 300 Qs × 4 methods × 3 depths`) | `21,600` | `0` | Requires `~60–65` continuous T4 GPU hours |
| **Disjoint Pilot** (`seed=100`, `N=20 × 2 datasets × 12 configs`) | `480` | `0` saved (`23/24` ran in `~79m`) | Interrupted by Colab ~90m session disconnect before zip |
| **One-Hour Balanced T4 Protocol** (`seed=42`, `N=10 × 2 datasets × 12 configs`) | `240` (`~42m`) | `0` (ready in notebook) | Blocked by Colab free-tier GPU quota & CAPTCHA gate |

*Table 3: Transparent accounting of planned versus completed genuine evaluations (`results/processed/validation_audit.json` = `NO_DATA`).*

### 7.2 Live Tesla T4 GPU Verification Benchmarks

On Google Colab (`Tesla T4`, `14.56 GB` VRAM):
- **Genuine 4-Bit Smoke Test (`scripts/smoke_test_llm.py`):** Loaded `BioMistral/BioMistral-7B` rev `9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5` (`4119.6 MB` peak VRAM). Applying `[INST]` templating and Turing `float16` compute dtype reduced latency from `13.275s` (unformatted, `[None]`) to **`1.114s`** (`243` prompt + `4` completion tokens), yielding exact **`Answer: B`** (`Match: True`).
- **GPU Integration Test:** `tests/test_gpu_integration.py` **PASSED** in `76.71s`.
- **Empirical Depth-Timing Measurement:** Interrupted pilot logs on `MedMCQA` (`N=20`) demonstrated asymmetric wall-clock latency: `1.05–1.55s/q` at $d=1$ (short final answer) vs. `9.9–12.9s/q` at $d=2$ and `19.7–22.8s/q` at $d=3$ (`~10.3s/eval` average across Depths 1–3).

*(Empirical accuracy tables and figures from `results/tables/` and `results/figures/` are omitted while `results/raw/` contains `0` genuine records; no simulated `results/test_only/` data is included here.)*

---

## 8. Statistical Analysis Framework

All inference outputs stored in `results/raw/*.jsonl` are audited by `src/evaluation/validate_results.py` (enforcing `NO_DATA` on empty directories and flagging cross-file duplicates) and analyzed by `src/evaluation/statistical_analysis.py`, which computes:
1. Pooled and seed-level accuracy with **95% Wilson score confidence intervals** (Wilson, 1927).
2. Paired two-sided **McNemar tests** (McNemar, 1947) on matched `question_id` pairs (`biomedkai`, `kragen`, `hypergraph_rag` vs. `flat_control`, plus pairwise graph comparisons) with discordant counts $(n_{10}, n_{01})$, odds ratios, Cohen's $g$, and step-down **Holm-Bonferroni correction** (Holm, 1979).
3. Accuracy slopes across $d \in \{1, 2, 3\}$, marginal step deltas $\Delta(1 \rightarrow 2)$ and $\Delta(2 \rightarrow 3)$, cost-per-correct-answer metrics, and 13 publication PNG/PDF plots.

---

## 9. Discussion

Even without completed sweep accuracies, systems and methodological verification yielded three concrete findings:
1. **Budget Parity Requires Architectural Auditing:** Removing hidden retrieval asymmetries in KRAGEN and separating `graph_operations` from `retrieval_calls` ensures fair evaluation of whether graph topology improves accuracy beyond multi-turn CoT.
2. **Instruction Template & Turing Precision Sensitivity:** Omitting `[INST] ... [/INST]` on `BioMistral-7B` degrades instruction compliance (`[None]`), while defaulting SM 7.5 GPUs to `bfloat16` incurs a $>10\times$ latency penalty compared to native `float16` Tensor Core execution under 4-bit NF4.
3. **Feasible 1-Hour GPU Sizing:** Based on verified `~10.3s/eval` T4 throughput, `N=10` paired questions across both datasets and all 4 methods $\times$ 3 depths (`240` evaluations, `~42m`) maximizes balanced paired coverage within a strict 60-minute T4 allocation.

---

## 10. Threats to Validity and Limitations

1. **Compute & Quota Constraints:** Local CPU (`7.69 GB` RAM) cannot host `BioMistral-7B`; Colab free-tier T4 sessions enforce ~90-minute timeouts, daily GPU quotas, and interactive human verification.
2. **Knowledge Graph Scope:** Local runs use the `546`-node `MedMCQA train` graph because `data/raw/primekg.csv` (`129,375` nodes) is absent locally.
3. **Low Statistical Power at `N=10`:** A 1-hour balanced `N=10` run is strictly exploratory with wide Wilson CIs, requiring full `N=300 × 3` seed execution for confirmatory power.
4. **4-Bit Quantization:** NF4 quantization may introduce slight divergence from FP16 weights, held constant across all methods.

---

## 11. Conclusion and Future Work

We built and unit-verified a zero-leakage, depth-budgeted experimental benchmark comparing `BiomedKAI`, `KRAGEN`, `HyperGraphRAG`, and a matched `Flat Control` on `BioMistral/BioMistral-7B` (`70` local tests + `1` live T4 CUDA test passing). Live T4 benchmarks validated 4-bit NF4 inference (`1.114s`, `4119.6 MB` VRAM) and established exact throughput bounds (`~10.3s/eval`) for a `240`-evaluation 1-hour balanced run. Immediate future work consists of executing the `N=10` and full `N=300 × 3` sweeps on dedicated GPU hardware (optionally mounting full `primekg.csv`) and regenerating final empirical tables and figures via `analyze_results.py`, `generate_report.py`, and `export_paper_pdf.py`.

---

## 12. Reproducibility Statement

All source code, configs, disjoint dataset splits, `notebooks/run_biomedkai_gpu.ipynb`, validation checks, statistical scripts, and PDF export tooling (`scripts/export_paper_pdf.py`) are published at `https://github.com/rokkamsripoojitha/bimedkai`. Full replication commands are provided in [`reports/reproducibility.md`](reproducibility.md).

---

## 13. References

1. Labrak, Y., Bazoge, A., Morin, E., Gourraud, P.-A., Rouvier, M., & Dufour, R. (2024). BioMistral: A Collection of Open-Source Pretrained Large Language Models for Medical Domains. *Findings of the Association for Computational Linguistics: ACL 2024* (`arXiv:2402.10373`).
2. Matsumoto, N., Moran, J., Choi, H., Hernandez, M. E., Venkatesan, M., Wang, P., & Moore, J. H. (2024). KRAGEN: a knowledge graph-enhanced RAG framework for biomedical problem solving using large language models. *Bioinformatics*, 40(6).
3. Luo, H., E, H., Chen, G., Zheng, Y., Wu, X., Guo, Y., Lin, Q., Feng, Y., Kuang, Z., Song, M., Zhu, Y., & Tuan, L. A. (2025). HyperGraphRAG: Retrieval-Augmented Generation via Hypergraph-Structured Knowledge Representation. `arXiv:2503.21322`.
4. Chandak, P., Huang, K., & Zitnik, M. (2023). Building a knowledge graph to enable precision medicine. *Scientific Data*, 10(1), 67 (`doi:10.1038/s41597-023-01960-3`).
5. Pal, A., Umapathi, L. K., & Sankarasubbu, M. (2022). MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering. *Proceedings of ACM CHIL 2022* / PMLR (`arXiv:2203.14371`).
6. Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. *Proceedings of EMNLP-IJCNLP 2019*.
7. Gu, Y., Tinn, R., Cheng, H., Lucas, M., Usuyama, N., Liu, X., Naumann, T., Gao, J., & Poon, H. (2021). Domain-Specific Language Model Pretraining for Biomedical Natural Language Processing. *ACM Transactions on Computing for Healthcare*, 3(1), Article 2 (`doi:10.1145/3458754`).
8. Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *NeurIPS 2022*.
9. Besta, M., Blach, N., Kubicek, A., Gerstenberger, R., Podstawski, M., Gianinazzi, L., Gajda, J., Lehmann, T., Niewiadomski, H., Nyczyk, P., & Hoefler, T. (2024). Graph of Thoughts: Solving Elaborate Problems with Large Language Models. *Proceedings of AAAI 2024*.
10. Johnson, J., Douze, M., & Jégou, H. (2021). Billion-Scale Similarity Search with GPUs. *IEEE Transactions on Big Data*, 7(3), 535–547.
11. Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212.
12. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
13. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
