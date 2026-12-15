# Discussion and Engineering Interpretation

Because `results/raw/` currently contains `0` completed genuine `BioMistral/BioMistral-7B` sweep records (`Status: NO_DATA`), we strictly refrain from claiming whether Graph-RAG methods outperform the matched flat control on accuracy. Instead, this discussion synthesizes verified architectural, methodological, and systems findings established through code auditing, zero-leakage validation, and live Tesla T4 GPU testing.

---

## 1. Matched Computational Budgets Resolve Common Graph-RAG Confounders

A central methodological finding of our repository audit is how easily ostensibly "depth-matched" RAG implementations introduce hidden compute asymmetries:
- Prior to remediation, `KRAGENMethod` bypassed `BiomedicalKnowledgeGraph` altogether and relied exclusively on dense vector retrieval, blurring the experimental boundary between Graph-of-Thoughts KG grounding and flat multi-step CoT.
- Unifying all four implementations under `BaseReasoningMethod` with `ExperimentRunner` hard assertions guarantees $C_{\text{LLM}} = C_{\text{ret}} = I = d$ (`top_k=3`) and shared prompt/evidence ceilings ($2,048$ evidence tokens; $3,840$ total input tokens), while preserving distinct graph traversal (`graph_operations`) and hyperedge expansion (`hypergraph_operations`) telemetry.
- Eliminating validation-split explanations from the shared FAISS corpus (`1,531` pilot/eval IDs checked at `0` overlap) prevents optimistic retrieval leakage that would otherwise mask differences across reasoning depths.

---

## 2. Critical Impact of Prompt Chat Formatting and Tensor Core Precision on `BioMistral-7B`

Live inference testing on Colab `Tesla T4` (`14.56 GB` VRAM) exposed two systems effects with major implications for reproducible biomedical LLM benchmarking:
1. **Instruct Chat Template Compliance:** Sending unformatted Markdown prompts to `BioMistral/BioMistral-7B` caused the model to treat retrieval blocks as plain-text pretraining continuations—echoing `[ev1] ...` for 39 tokens and failing to emit `Answer: [B]`. Applying the model's official Mistral-Instruct `chat_template` (`<s>[INST] ... [/INST]`) with `add_special_tokens=False` converted an unparseable `[None]` failure into an exact deterministic **`Answer: B`** prediction (`Match: True`).
2. **Turing SM 7.5 Compute Precision (`float16` vs. `bfloat16`):** Standard Hugging Face `torch.cuda.is_bf16_supported()` queries can report `True` on modern CUDA drivers even on Turing (`Tesla T4`, SM `7.5`) hardware that lacks native `bfloat16` Tensor Cores. Explicitly dispatching `float16` compute dtype on SM $< 8.0$ reduced 4-bit NF4 smoke-test latency by more than an order of magnitude (`13.275s` $\rightarrow$ `1.114s`) while keeping peak VRAM at `4119.6 MB`.

---

## 3. Asymmetric Depth-Cost Scaling on Generation-Bound Hardware

Console timestamps recorded during the live T4 pilot demonstrate a pronounced non-linear wall-clock cost curve across reasoning depths:
- **Depth 1 (`~1.0–1.6s/question`):** Because `iteration == depth`, the prompt requests direct answer synthesis (`Answer: [X]`), yielding very short greedy completions (`~4` tokens).
- **Depth 2 & Depth 3 (`~10–13s/question` at $d=2$; `~20–23s/question` at $d=3$):** Intermediate iterations (`iteration < depth`) instruct the model to record physiological/pathological reasoning without choosing a final option yet, routinely saturating the `256`-token generation budget. Consequently, $d=3$ requires roughly $14\text{--}20\times$ the wall-clock time of $d=1$ rather than $3\times$.
- **Implication for Research Budgeting:** Under strict 60-minute GPU budgets (e.g., Colab Free T4 sessions), `240` balanced paired evaluations (`N=10` per dataset, `seed=42`, `4` methods $\times$ `3` depths) represents the realistic completion ceiling (`~42m` runtime), whereas full `21,600`-evaluation sweeps require `~60–65` dedicated T4 hours or faster Ampere/Hopper GPUs (`A100` / `H100`).

---

## 4. Future Analytical Directions Upon Sweep Completion

Once GPU quota permits completion of the `N=10` (or full `N=300 × 3` seed) genuine sweep, the Holm-corrected McNemar and Wilson CI pipeline is poised to directly resolve **RQ1–RQ5** by comparing discordant win/loss pairs against `flat_control`, testing whether $\Delta(2 \rightarrow 3)$ turns negative due to context dilution, and quantifying cost-per-correct-answer frontiers across dense and hypergraph retrievers.
