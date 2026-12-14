"""Flat Chain-of-Thought Control: Sequential Retrieve-and-Reason Baseline Without Graph Machinery."""

import time
from typing import Dict, Any, List
from src.shared.llm import BioMistralLLM
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.prompts import (
    build_system_prompt,
    build_evidence_block,
    build_reasoning_prompt,
)
from src.methods._base import (
    format_question_prompt,
    accumulate_prior_reasoning,
    finalize_method_result,
)


class FlatControlMethod:
    """
    Matched Flat Chain-of-Thought Baseline Control.
    Executes exactly `depth` sequential retrieve-and-reason iterations over plain text
    without any knowledge graph, hypergraph, or graph-of-thoughts structure.
    """

    def __init__(
        self,
        llm: BioMistralLLM,
        embedder: BiomedicalEmbedder,
        vector_store: BiomedicalVectorStore,
    ):
        self.llm = llm
        self.embedder = embedder
        self.vector_store = vector_store
        self.name = "flat_control"

    def run(
        self,
        question_item: Dict[str, Any],
        depth: int = 1,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute matched flat sequential retrieve-and-reason control at depth 1, 2, or 3."""
        t0 = time.perf_counter()
        dataset_type = question_item.get("dataset", "medmcqa")
        q_text = question_item["question"]
        formatted_q = format_question_prompt(question_item)
        system_prompt = build_system_prompt()

        reasoning_trace: List[Dict[str, Any]] = []
        retrieved_evidence: List[Dict[str, Any]] = []
        seen_doc_ids = set()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        retrieval_calls = 0
        retrieval_latency = 0.0
        llm_latency = 0.0
        retry_count = 0
        error_msg = None

        # Perform exactly `depth` sequential retrieve-and-reason iterations
        for current_iteration in range(1, depth + 1):
            prior_reasoning = accumulate_prior_reasoning(reasoning_trace)
            if current_iteration == 1:
                search_query = q_text
            else:
                last_out = reasoning_trace[-1]["output_text"] if reasoning_trace else ""
                search_query = f"{q_text} {last_out[:250]}"

            t_ret = time.perf_counter()
            q_emb = self.embedder.embed_query(search_query)
            evidence_items = self.vector_store.search(q_emb, top_k=3)
            retrieval_latency += time.perf_counter() - t_ret
            retrieval_calls += 1

            for ev in evidence_items:
                ev_id = ev.get("id", ev.get("text", "")[:40])
                if ev_id not in seen_doc_ids:
                    seen_doc_ids.add(ev_id)
                    retrieved_evidence.append(ev)

            evidence_text = build_evidence_block(
                retrieved_evidence, max_tokens=2048, tokenizer=self.llm.tokenizer
            )
            # Strictly NO graph_context for the flat control
            prompt = build_reasoning_prompt(
                question_text=formatted_q,
                evidence_text=evidence_text,
                depth=depth,
                iteration=current_iteration,
                prior_reasoning=prior_reasoning,
                dataset_type=dataset_type,
                method_name=self.name,
                graph_context=None,
                tokenizer=self.llm.tokenizer,
            )

            t_llm = time.perf_counter()
            response = self.llm.generate(prompt=prompt, system_prompt=system_prompt)
            llm_latency += time.perf_counter() - t_llm
            total_prompt_tokens += response.prompt_tokens
            total_completion_tokens += response.completion_tokens
            retry_count += getattr(response, "retry_count", 0)

            step_record = {
                "iteration": current_iteration,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "latency": response.latency_seconds,
                "output_text": response.text,
                "error": response.error,
            }
            reasoning_trace.append(step_record)

            if response.error:
                error_msg = response.error
                break

        return finalize_method_result(
            method_name=self.name,
            question_item=question_item,
            depth=depth,
            seed=seed,
            reasoning_trace=reasoning_trace,
            retrieved_evidence=retrieved_evidence,
            retrieval_calls=retrieval_calls,
            retrieval_latency=retrieval_latency,
            llm_latency=llm_latency,
            wall_clock_time=time.perf_counter() - t0,
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            llm=self.llm,
            graph_operations=0,
            hypergraph_operations=0,
            retry_count=retry_count,
            error_message=error_msg,
        )
