"""BiomedKAI / CARE-RAG: Depth-Governed Biomedical Knowledge Graph Traversal."""

import time
from typing import Dict, Any, List
from src.shared.llm import BioMistralLLM
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.shared.prompts import (
    build_system_prompt,
    build_evidence_block,
    build_reasoning_prompt,
)
from src.methods._base import (
    format_question_prompt,
    accumulate_prior_reasoning,
    resolve_node_names,
    finalize_method_result,
)


class BiomedKAIMethod:
    """BiomedKAI / CARE-RAG implementation with depth-governed knowledge graph traversal."""

    def __init__(
        self,
        llm: BioMistralLLM,
        embedder: BiomedicalEmbedder,
        vector_store: BiomedicalVectorStore,
        knowledge_graph: BiomedicalKnowledgeGraph,
    ):
        self.llm = llm
        self.embedder = embedder
        self.vector_store = vector_store
        self.kg = knowledge_graph
        self.name = "biomedkai"

    def run(
        self,
        question_item: Dict[str, Any],
        depth: int = 1,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute BiomedKAI reasoning for a question at prescribed depth (1, 2, or 3)."""
        t0 = time.perf_counter()
        dataset_type = question_item.get("dataset", "medmcqa")
        q_text = question_item["question"]
        formatted_q = format_question_prompt(question_item)
        system_prompt = build_system_prompt()

        # Extract seed entities from the biomedical KG
        t_ret = time.perf_counter()
        seed_entities = self.kg.extract_seed_entities(q_text)
        retrieval_latency = time.perf_counter() - t_ret
        graph_operations = 1

        reasoning_trace: List[Dict[str, Any]] = []
        retrieved_evidence: List[Dict[str, Any]] = []
        seen_doc_ids = set()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        retrieval_calls = 0
        llm_latency = 0.0
        retry_count = 0
        error_msg = None

        # Perform exactly `depth` iterations
        for current_iteration in range(1, depth + 1):
            prior_reasoning = accumulate_prior_reasoning(reasoning_trace)

            t_step_ret = time.perf_counter()
            traversal_result = self.kg.traverse_subgraph(
                seed_entities=seed_entities,
                depth=current_iteration,
                max_neighbors=4,
            )
            graph_operations += 1

            subgraph_nodes = traversal_result["visited_nodes"]
            entity_names = resolve_node_names(self.kg, subgraph_nodes, limit=5)

            search_query = f"{q_text} {' '.join(entity_names)}".strip()
            q_emb = self.embedder.embed_query(search_query)
            evidence_items = self.vector_store.search(q_emb, top_k=3)
            retrieval_latency += time.perf_counter() - t_step_ret
            retrieval_calls += 1

            for ev in evidence_items:
                ev_id = ev.get("id", ev.get("text", "")[:40])
                if ev_id not in seen_doc_ids:
                    seen_doc_ids.add(ev_id)
                    retrieved_evidence.append(ev)

            # Also include traceable KG edge evidence statements
            edges_summary = []
            for e in traversal_result["visited_edges"][:6]:
                h_name = resolve_node_names(self.kg, [e["head"]], limit=1)[0]
                t_name = resolve_node_names(self.kg, [e["tail"]], limit=1)[0]
                edges_summary.append(f"({h_name}) -[{e['relation']}]-> ({t_name})")
                if e.get("evidence"):
                    kg_ev_id = f"kg_edge_{e['head']}_{e['relation']}_{e['tail']}"
                    if kg_ev_id not in seen_doc_ids:
                        seen_doc_ids.add(kg_ev_id)
                        retrieved_evidence.append({
                            "id": kg_ev_id,
                            "text": f"[KG Path Hop {e.get('hop', current_iteration)}] {h_name} {e['relation']} {t_name}: {e['evidence']}",
                            "source": e.get("source", "KG"),
                        })

            if entity_names or edges_summary:
                graph_context = (
                    f"Active Entities (Hop {current_iteration}): {', '.join(entity_names)}\n"
                    f"Graph Paths:\n" + "\n".join(edges_summary)
                )
            else:
                graph_context = "No matching biomedical KG entities extracted for this query."

            evidence_text = build_evidence_block(
                retrieved_evidence, max_tokens=2048, tokenizer=self.llm.tokenizer
            )
            prompt = build_reasoning_prompt(
                question_text=formatted_q,
                evidence_text=evidence_text,
                depth=depth,
                iteration=current_iteration,
                prior_reasoning=prior_reasoning,
                dataset_type=dataset_type,
                method_name=self.name,
                graph_context=graph_context,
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
                "traversal": traversal_result,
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
            graph_operations=graph_operations,
            hypergraph_operations=0,
            retry_count=retry_count,
            error_message=error_msg,
        )
