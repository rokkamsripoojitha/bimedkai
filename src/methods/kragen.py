"""KRAGEN: Knowledge Retrieval Augmented Generation ENgine with Graph-of-Thoughts Subproblem Decomposition."""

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


class KRAGENMethod:
    """
    KRAGEN method implementing Graph-of-Thoughts subproblem decomposition grounded
    in the shared biomedical knowledge graph and vector retrieval store.
    Matches LLM and vector retrieval call counts (exactly `depth` each) across depths 1, 2, and 3
    for a rigorously fair comparison against the Flat Control.
    """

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
        self.name = "kragen"

    def _decompose_subproblem(
        self,
        question: str,
        iteration: int,
        entity_names: List[str],
        prior_reasoning: str,
    ) -> Dict[str, Any]:
        """
        Construct the Graph-of-Thoughts subproblem node for the current reasoning depth,
        conditioned on KG seed concepts and accumulated prior thought outputs.
        """
        ent_focus = ", ".join(entity_names[:4]) if entity_names else "primary clinical concepts"
        prior_hint = prior_reasoning.split("\n")[-1][:180] if prior_reasoning else ""

        if iteration == 1:
            subproblem = f"Identify core biomedical entities ({ent_focus}) and primary etiology: {question}"
            node_role = "entity_and_etiology_identification"
            parent_ids: List[str] = []
        elif iteration == 2:
            subproblem = (
                f"Analyze causal mechanisms and pathological pathways linking ({ent_focus}) "
                f"building on prior analysis [{prior_hint}]: {question}"
            )
            node_role = "mechanistic_causal_synthesis"
            parent_ids = ["thought_1"]
        else:
            subproblem = (
                f"Evaluate differential diagnoses, contraindications, and discriminative criteria "
                f"across ({ent_focus}) given [{prior_hint}]: {question}"
            )
            node_role = "differential_verification_and_decision"
            parent_ids = ["thought_1", "thought_2"]

        return {
            "thought_id": f"thought_{iteration}",
            "parent_ids": parent_ids,
            "role": node_role,
            "subproblem": subproblem,
            "entity_focus": entity_names[:4],
        }

    def run(
        self,
        question_item: Dict[str, Any],
        depth: int = 1,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Execute KRAGEN Graph-of-Thoughts decomposition reasoning at depth 1, 2, or 3."""
        t0 = time.perf_counter()
        dataset_type = question_item.get("dataset", "medmcqa")
        q_text = question_item["question"]
        formatted_q = format_question_prompt(question_item)
        system_prompt = build_system_prompt()

        # Ground subproblem graph in KG seed entities
        t_ret0 = time.perf_counter()
        seed_entities = self.kg.extract_seed_entities(q_text)
        seed_names = resolve_node_names(self.kg, seed_entities, limit=5)
        retrieval_latency = time.perf_counter() - t_ret0
        graph_operations = 1

        subproblem_dag: List[Dict[str, Any]] = []
        reasoning_trace: List[Dict[str, Any]] = []
        retrieved_evidence: List[Dict[str, Any]] = []
        seen_doc_ids = set()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        retrieval_calls = 0
        llm_latency = 0.0
        retry_count = 0
        error_msg = None

        # Perform exactly `depth` matched Graph-of-Thoughts iterations
        for current_iteration in range(1, depth + 1):
            prior_reasoning = accumulate_prior_reasoning(reasoning_trace)

            t_step_ret = time.perf_counter()
            # Retrieve KG triples linked to subproblem hop
            traversal_result = self.kg.traverse_subgraph(
                seed_entities=seed_entities,
                depth=current_iteration,
                max_neighbors=3,
            )
            graph_operations += 1
            active_names = resolve_node_names(self.kg, traversal_result["visited_nodes"], limit=5) or seed_names

            thought_node = self._decompose_subproblem(
                question=q_text,
                iteration=current_iteration,
                entity_names=active_names,
                prior_reasoning=prior_reasoning,
            )

            # Exactly 1 vector retrieval per depth iteration (matched budget with Flat Control)
            sp_emb = self.embedder.embed_query(thought_node["subproblem"])
            ev_items = self.vector_store.search(sp_emb, top_k=3)
            retrieval_latency += time.perf_counter() - t_step_ret
            retrieval_calls += 1

            thought_node["retrieved_count"] = len(ev_items)
            subproblem_dag.append(thought_node)

            for ev in ev_items:
                ev_id = ev.get("id", ev.get("text", "")[:40])
                if ev_id not in seen_doc_ids:
                    seen_doc_ids.add(ev_id)
                    retrieved_evidence.append(ev)

            # Format Graph-of-Thoughts DAG + KG relational links
            dag_lines = []
            for node in subproblem_dag:
                parents_str = f" <- depends on {node['parent_ids']}" if node["parent_ids"] else " (root)"
                dag_lines.append(f"[{node['thought_id']}{parents_str}] ({node['role']}): {node['subproblem']}")

            kg_relations = []
            for e in traversal_result["visited_edges"][:4]:
                h_n = resolve_node_names(self.kg, [e["head"]], limit=1)[0]
                t_n = resolve_node_names(self.kg, [e["tail"]], limit=1)[0]
                kg_relations.append(f"  KG Link: ({h_n}) -[{e['relation']}]-> ({t_n})")

            graph_context = "Graph-of-Thoughts Subproblem DAG:\n" + "\n".join(dag_lines)
            if kg_relations:
                graph_context += "\nSupporting KG Relations:\n" + "\n".join(kg_relations)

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
                "thought_node": thought_node,
                "kg_edges_count": len(traversal_result["visited_edges"]),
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
