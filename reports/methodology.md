# Research Methodology, Algorithmic Fidelity, and Matched-Budget Protocol

This document details the algorithms, shared infrastructure, leakage safeguards, and matched computational-budget equations for:
**"Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning: BiomedKAI, KRAGEN, and HyperGraphRAG Against a Matched Chain-of-Thought Control."**

---

## 1. Central Research Questions & Hypotheses

- **RQ1 (Accuracy Under Matched Depth):** Given an identical logical depth $d \in \{1, 2, 3\}$, does any graph-structured method (**BiomedKAI**, **KRAGEN**, or **HyperGraphRAG**) outperform the **Flat Chain-of-Thought Control** on MedMCQA or PubMedQA?
- **RQ2 (Depth-Scaling Slope):** Does any graph architecture exhibit a steeper accuracy-versus-depth slope across $d \in \{1, 2, 3\}$ than flat iterative retrieval-and-reasoning?
- **RQ3 (Saturation and Context Dilution):** Does accuracy plateau or degrade from $d=2$ to $d=3$ as accumulated context approaches prompt token limits?
- **RQ4 (Computational & Latency Overhead):** What additional wall-clock latency, prompt/completion tokens, and graph traversal operations does relational structure introduce relative to flat dense retrieval?
- **RQ5 (Practical Trade-off):** When total LLM calls and dense retrieval calls are strictly matched, do empirical accuracy gains justify knowledge-graph construction and traversal costs?

---

## 2. Evaluated Reasoning Architectures

All four methods subclass `BaseReasoningMethod` (`src/methods/_base.py`) and implement `solve(question_item, depth, seed)`.

### 2.1 Method A: BiomedKAI / CARE-RAG (`src/methods/biomedkai.py`)
Inspired by context-aware knowledge-graph RAG architectures (*BiomedKAI / CARE-RAG* modular single-agent KG routing):
1. At each iteration $t \in \{1, \dots, d\}$, extracts canonical biomedical seed entities from the query and prior reasoning using the $O(M)$ inverted $n$-gram index (`BiomedicalKnowledgeGraph.extract_seed_entities`).
2. Performs depth-governed $t$-hop neighborhood traversal (`traverse(seeds, depth=t)`), resolving canonical node identifiers to human-readable biomedical names alongside relation predicates $(h, r, t)$.
3. Queries `BiomedicalVectorStore` (`top_k=3`) conditioned on query + entity terms, formats evidence under the strict `2,048`-token ceiling, and calls `BioMistralLLM.generate()`.
4. Records `graph_operations` distinctly from vector `retrieval_calls` and carries `[Iteration t Reasoning]` forward to iteration $t+1$.

### 2.2 Method B: KRAGEN (`src/methods/kragen.py`)
Grounds Graph-of-Thoughts biomedical decomposition (Matsumoto et al., *Bioinformatics*, 2024) inside the matched budget:
1. Extracts KG seed entities and 1-hop graph relations at iteration $t$ (`kg_subproblem_expansion`) so subproblem generation is genuinely conditioned on structured graph triples rather than prompt-only templates.
2. Constructs an explicit subproblem DAG node per iteration (primary pathology identification $\rightarrow$ physiological mechanism & KG dependency linkage $\rightarrow$ differential synthesis).
3. Executes exactly one `top_k=3` dense FAISS retrieval query per iteration focused on the active subproblem, combines graph triples + dense passages within the `2,048`-token budget, and synthesizes prior subproblem thoughts into `BioMistralLLM.generate()`.
4. **Protocol Difference:** Original KRAGEN encodes KG subgraphs via an external graph-vector database with unconstrained LLM decomposition prompts; our controlled adaptation shares the exact `NeuML/biomedbert-base-embeddings` FAISS index and caps LLM calls at $d$ to isolate topological GoT + KG grounding under identical compute.

### 2.3 Method C: HyperGraphRAG (`src/methods/hypergraph_rag.py`)
Implements $n$-ary hypergraph retrieval and expansion (Luo et al., `arXiv:2503.21322`, 2025):
1. Rather than restricting knowledge to binary edges $(u, v)$, hyperedges $e = \{v_1, v_2, \dots, v_k\}$ encode multi-entity biomedical syndromes, disease-pathway-symptom clusters, and therapeutic associations (`hyperedges` in `BiomedicalKnowledgeGraph`).
2. Identifies seed entities in the query and executes $t$-order hyperedge neighborhood expansion (`expand_hyperedges(seeds, depth=t)`), retrieving multi-entity bundles connected by shared entities.
3. Pairs hyperedge bundles with `top_k=3` dense passage retrieval per iteration and records `hypergraph_operations` independently.
4. **Protocol Difference:** Full PrimeKG (`129,375` nodes; Chandak et al., 2023) is supported via `scripts/build_graph.py --primekg-path`; when `primekg.csv` is absent locally, experiments use the audited `MedMCQA train` co-occurrence graph (`546` nodes, `294` edges, `60` hyperedges).

### 2.4 Method D: Flat Chain-of-Thought Control (`src/methods/flat_control.py`)
The critical experimental control for separating graph utility from multi-step CoT compute:
1. Uses zero knowledge-graph access, zero entity extraction, zero hyperedges, and zero DAG subproblem templates (`graph_operations = 0`, `hypergraph_operations = 0`).
2. At $t = 1$: embeds the clinical question and retrieves `top_k=3` passages from FAISS, generating Iteration 1 reasoning (or final answer if $d=1$).
3. At $t > 1$: appends prior CoT reasoning context to form an enriched dense retrieval query, retrieves `top_k=3` passages, and executes Iteration $t$ reasoning.

---

## 3. Strictly Matched Computational Budget Specification

For every method $m \in \{\text{biomedkai}, \text{kragen}, \text{hypergraph\_rag}, \text{flat\_control}\}$, dataset, question, and depth $d \in \{1, 2, 3\}$:

| Controlled Variable | Value / Invariant | Enforcement Mechanism |
| :--- | :--- | :--- |
| **Reasoning Iterations** | $I = d$ | `ExperimentRunner` hard assertion (`strict_budget_check=True`) |
| **LLM Generation Calls** | $C_{\text{LLM}} = d$ | One `BioMistralLLM.generate()` call per iteration |
| **Dense Retrieval Calls** | $C_{\text{ret}} = d$ (`top_k = 3`) | One `FAISS IndexFlatIP` query per iteration |
| **Evidence Token Ceiling** | $T_{\text{ev}} \le 2,048$ tokens | `build_evidence_block()` boundary-safe truncation |
| **Total Prompt Ceiling** | $T_{\text{prompt}} \le 3,840$ tokens | `validate_prompt_budget()` prunes history before evidence |
| **Max New Tokens** | $T_{\text{out}} \le 256$ tokens/call | Shared `config/models.yaml` (`temperature=0.0`, `do_sample=False`) |
| **Graph / Hypergraph Ops** | Logged separately ($0$ for Control) | `graph_operations`, `hypergraph_operations` audited per record |

---

## 4. Backbone LLM, Prompt Formatting, Embeddings, and Vector Store

1. **Backbone Model (`src/shared/llm.py`):** `BioMistral/BioMistral-7B` (HF commit `9a11e1ffa817c211cbb52ee1fb312dc6b61b40a5`). Loaded in 4-bit NF4 quantization via `bitsandbytes` (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`). On Turing SM 7.5 GPUs (Tesla T4), compute dtype is set to native hardware `float16` rather than emulated `bfloat16` (Ampere SM $\ge 8.0$). Prompts are formatted with the official Mistral-Instruct `chat_template` (`<s>[INST] {system_prompt}\n\n{prompt} [/INST]`) and tokenized with `add_special_tokens=False` to prevent duplicate BOS tokens.
2. **Dense Retriever (`src/shared/embeddings.py`, `src/shared/vector_store.py`):** `NeuML/biomedbert-base-embeddings` (768-dimensional mean pooling, strict L2 normalization validated to unit norm `1.000000`), indexed via `FAISS IndexFlatIP` for exact cosine similarity ranking and protected by a SHA-256 corpus fingerprint.

---

## 5. Datasets and Zero-Leakage Integrity

- **MedMCQA (Pal et al., 2022):** 4-option clinical entrance-exam MCQA (`A/B/C/D`), sampled deterministically from the `validation` split (`4,183` questions). All retrieval explanations (`1,000` FAISS documents) and smoke-test KG relations are extracted strictly from the disjoint `train` split (`2,000` training items), verified at `0` overlap against all `1,531` pilot and evaluation IDs.
- **PubMedQA (Jin et al., 2019):** Biomedical literature `yes/no/maybe` QA loaded from Parquet-native `qiaojin/PubMedQA` (`pqa_labeled`, `1,000` expert-annotated items). Context abstracts for evaluation IDs are excluded from the FAISS retrieval corpus.
- **Pilot vs. Main Splits:** Pilot evaluation uses `seed=100` (`N=20`); evaluation splits (`seeds 42, 123, 999`, up to `N=300`) explicitly exclude all pilot IDs (`tests/test_dataset_and_leakage.py`).

---

## 6. Statistical Analysis Protocol

Implemented in `src/shared/metrics.py` and `src/evaluation/statistical_analysis.py`:
1. **Confidence Intervals:** 95% Wilson score intervals (Wilson, 1927) computed per `(dataset, method, depth)` on pooled deduplicated unique questions (alongside per-seed mean $\pm$ SD).
2. **Paired Hypothesis Tests:** Exact two-sided / continuity-corrected McNemar's test (McNemar, 1947) on matched `question_id` outcomes comparing `biomedkai vs flat_control`, `kragen vs flat_control`, `hypergraph_rag vs flat_control`, `biomedkai vs kragen`, and `biomedkai vs hypergraph_rag`, reporting discordant counts $(n_{10}, n_{01})$, odds ratios, Cohen's $g$, and step-down **Holm-Bonferroni** adjusted p-values ($\alpha = 0.05$; Holm, 1979).
3. **Depth-Scaling Dynamics:** Linear least-squares accuracy slope across $d \in \{1, 2, 3\}$ plus step deltas $\Delta(1 \rightarrow 2)$ and $\Delta(2 \rightarrow 3)$.
