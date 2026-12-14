# Research Limitations, Threats to Validity, and Hardware Integrity

This document records all methodological, technical, and computational limitations of the study in accordance with open-science and research integrity standards.

---

## 1. Hardware, Execution Environment, and Inference Integrity
- **Local Development Environment:** Windows x64 with 8.0 GB RAM and CPU execution (`torch.cuda.is_available() == False`).
  - Full unquantized weights of `BioMistral/BioMistral-7B` require $\ge 14.5$ GB of RAM in FP16 or $\ge 29$ GB in FP32. Instantiating weights directly in CPU memory on an 8 GB host machine would trigger operating system memory crashes.
  - On this development host, the official `BioMistral/BioMistral-7B` tokenizer and `NeuML/biomedbert-base-embeddings` are loaded and executed for 100% genuine token counting and vector embeddings. Pipeline validation runs were conducted in an explicitly flagged test mode (`backend="test_only_mode"`, `is_genuine_inference=False`).
  - All test-mode outputs are strictly isolated into `results/test_only/raw/` and `results/test_only/tables/` to prevent contamination of genuine research directories.
- **Laboratory GPU Environment Requirements:**
  - Genuine LLM generation requires an NVIDIA GPU with $\ge 8$ GB VRAM using 4-bit NF4 quantization via `bitsandbytes`, or $\ge 16$ GB VRAM for unquantized FP16/BF16 inference.
  - The codebase enforces fail-loud semantics (`allow_test_mode=False` by default in experiment scripts): if genuine inference cannot be executed on the target device, execution halts immediately with actionable diagnostics rather than silently substituting fake outputs.
- **Threat to Validity:** 4-bit NF4 quantization introduces minor numerical precision divergence relative to full-precision FP32/BF16 backbones. While literature shows $< 1\%$ accuracy delta for 4-bit NF4 Mistral architectures, empirical results should report the exact quantization mode utilized.

---

## 2. Knowledge Graph Coverage & Source Provenance
- **Full PrimeKG Integration:** The pipeline supports the Harvard Dataverse **Precision Medicine Knowledge Graph (PrimeKG)** (`data/raw/primekg.csv`), containing 129,375 nodes and 4,050,249 edges across 10 biological scales.
- **Smoke-Test Fallback:** For lightweight local testing and CI environments, a synthetic multi-scale clinical knowledge graph is generated via `scripts/build_graph.py --smoke-test`.
- **Coverage Limitation:** While PrimeKG covers comprehensive disease-drug-gene relationships, newly approved pharmaceuticals or ultra-specialized surgical techniques published after PrimeKG's release may lack direct relational links.

---

## 3. Matched-Budget Reasoning Protocol Fidelity
- **Strict Depth Budgeting:** All four methods (BiomedKAI, KRAGEN, HyperGraphRAG, Flat Control) are evaluated at matched reasoning depths $d \in \{1, 2, 3\}$.
- **Control Isolation:** The Flat Chain-of-Thought Control baseline is strictly isolated from knowledge graph structures, hyperedges, and graph decomposition logic. It uses identical sequential retrieve-and-reason iteration counts.
- **Token Budget Ceiling:** Evidence blocks are strictly constrained to 2,048 tokens (`max_tokens=2048`) with boundary-safe truncation and prompt safety checks (3,840-token limit), preventing context overflow on the 4,096-token BioMistral-7B backbone.

---

## 4. Dataset Preprocessing & Loading Variations
- **PubMedQA Loading Script:** In recent releases of Hugging Face `datasets` ($\ge 3.0$), legacy loading scripts are blocked by `trust_remote_code=True`. We utilize the official Parquet-based distribution `qiaojin/PubMedQA` (`pqa_labeled`), ensuring stable, schema-verified execution without external scripts.
- **MedMCQA Split Selection:** We evaluated on the official `validation` split (4,183 samples) rather than the test split to prevent test-label contamination and ensure reference answer availability for scoring.
- **Corpus Fingerprinting:** The FAISS vector store incorporates a SHA-256 corpus fingerprint, ensuring the retrieval index cannot be stale or out of sync with reference documents.
