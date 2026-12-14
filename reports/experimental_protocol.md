# Experimental Protocol and Matched-Budget Specification

**Project:** Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning (`BiomedKAI`, `KRAGEN`, `HyperGraphRAG`, `Flat Control`)  
**Status:** Audited, Fixed, and Verified (Genuine LLM Execution Pending Hardware)

---

## 1. Research Objective & Core Hypothesis

**Research Question:**  
*Do knowledge-graph-based biomedical RAG systems genuinely improve clinical question-answering accuracy because of their graph structure, or do their improvements primarily come from having multiple retrieval-and-reasoning iterations?*

- **$H_0$ (Null Hypothesis):** Given identical reasoning-depth budgets $d \in \{1, 2, 3\}$, identical vector retrieval call counts ($= d$), identical LLM call counts ($= d$), and identical backbone (`BioMistral-7B`) and embedding (`NeuML/biomedbert-base-embeddings`) infrastructure, graph-structured methods achieve statistically indistinguishable accuracy relative to the matched Flat Chain-of-Thought Control ($\Delta_{\text{acc}} = 0$).
- **$H_1$ (Alternative Hypothesis):** Explicit KG traversal, Graph-of-Thoughts DAG decomposition, or multi-entity hyperedge expansion provides statistically significant accuracy gains after Holm-Bonferroni correction.

---

## 2. Shared Infrastructure & Fairness Controls

| Component | Exact Specification | Shared Across All 4 Methods? |
|---|---|---|
| **Backbone LLM** | `BioMistral/BioMistral-7B` (zero fine-tuning) | Yes (single shared checkpoint) |
| **Decoding Settings** | Greedy (`temperature=0.0`, `do_sample=False`, `max_new_tokens=256`) | Yes |
| **Tokenizer & Token Budget** | Official `BioMistral/BioMistral-7B` tokenizer (`max_evidence_tokens=2048`, `max_total_tokens=3840`) | Yes |
| **Embedding Model** | `NeuML/biomedbert-base-embeddings` (768-dim, mean-pooled, L2-normalized) | Yes |
| **Vector Store** | FAISS `IndexFlatIP` with SHA-256 corpus fingerprint | Yes |
| **Retrieval Corpus** | 500 leakage-free biomedical texts (`MedMCQA train` + disjoint non-eval `PubMedQA`) | Yes |
| **Evaluation Question Sets** | Exact matched question IDs per `(dataset, seed)` | Yes |

---

## 3. Matched-Budget Definition Across Methods ($d \in \{1, 2, 3\}$)

| Method | Logical Iterations | LLM Calls | Vector Retrieval Calls (`top_k=3`) | Graph / Hypergraph Operations | Structural Context Included |
|---|---|---|---|---|---|
| **Flat Control (`flat_control`)** | $d$ | $d$ | $d$ | **$0$ (Strictly isolated)** | Sequential prior reasoning + flat text passages only |
| **BiomedKAI (`biomedkai`)** | $d$ | $d$ | $d$ | $1$ seed extraction + $d$ $k$-hop traversals | Active entity names + directed KG triples `(head -[rel]-> tail)` |
| **KRAGEN (`kragen`)** | $d$ | $d$ | $d$ | $1$ seed extraction + $d$ KG traversals + Thought DAG | Parent-child subproblem DAG + KG relational links |
| **HyperGraphRAG (`hypergraph_rag`)** | $d$ | $d$ | $d$ | $1$ seed extraction + $d$ hyperedge expansions | Multi-entity hyperedges $\{v_1,\dots,v_k\}$ + syndrome bundles |

### Methodological Deviations Logged Explicitly
1. **Retrieval vs. Graph Traversal Parity:** Vector retrieval calls and LLM calls are matched identically ($= d$ across all four methods). However, graph methods incur additional deterministic graph lookup/traversal operations (`graph_operations = d + 1`) and longer prompt serialization (`~20-35%` additional prompt tokens when matched graph facts exist). Both the matched logical-depth comparison and measured resource differences are reported separately.
2. **KG Coverage Scope:** When `data/raw/primekg.csv` (129,375 nodes, 4,050,249 edges) is absent, the smoke-test KG (`546 nodes, 294 edges, 60 hyperedges` extracted strictly from `MedMCQA train`) is used. Unlinked questions fall back to vector retrieval.
3. **KRAGEN Fidelity:** Original KRAGEN generates free-form LLM subproblems dynamically, which would double the LLM call count relative to the flat control. To preserve strict $d$-call LLM parity, KRAGEN here executes structured, KG-grounded Graph-of-Thoughts decomposition conditioned on prior iteration thoughts inside each of the $d$ steps.

---

## 4. Dataset Provenance, Split Isolation, and Leakage Prevention

- **MedMCQA (`openlifescienceai/medmcqa`):**
  - Evaluation split: `validation` (4,183 questions; 4 options A/B/C/D).
  - Corpus / KG construction split: **`train`** only (148,613 explanations; 0% overlap with `validation`).
- **PubMedQA (`qiaojin/PubMedQA`, `pqa_labeled`):**
  - Evaluation pool: `train` (1,000 labeled questions; `yes`/`no`/`maybe`).
  - Disjointness: Any `pqa_labeled` ID included in the pilot (`seed=100`, $N=20$) or evaluation sets (`seeds 42, 123, 999`, $N=300$ per seed) is **strictly excluded** from corpus construction (`0` overlap verified automatically).
- **Pilot vs Evaluation Isolation:**
  - Pilot uses `seed=100` ($N=20$ per dataset).
  - Final evaluation uses independent seeds `42`, `123`, `999` sampled strictly after excluding pilot IDs (`0` pilot overlap verified).
