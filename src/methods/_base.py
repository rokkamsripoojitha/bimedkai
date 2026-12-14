"""Shared reasoning execution helpers and standardized output formatting for all four methods."""

from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from src.shared.prompts import (
    PROMPT_VERSION,
    format_question_mcqa,
    format_question_pubmedqa,
)
from src.shared.metrics import (
    extract_medmcqa_answer,
    extract_pubmedqa_answer,
    score_answer,
)


def format_question_prompt(question_item: Dict[str, Any]) -> str:
    """Format question consistently across all evaluated methods."""
    dataset_type = question_item.get("dataset", "medmcqa")
    q_text = question_item["question"]
    if dataset_type == "medmcqa":
        return format_question_mcqa(q_text, question_item.get("options", {}))
    return format_question_pubmedqa(q_text)


def accumulate_prior_reasoning(trace: List[Dict[str, Any]]) -> str:
    """Concatenate intermediate reasoning outputs across iterations 1..t-1."""
    if not trace:
        return ""
    parts = []
    for step in trace:
        it = step.get("iteration", "?")
        txt = (step.get("output_text") or "").strip()
        if txt:
            parts.append(f"[Iteration {it} Reasoning]: {txt}")
    return "\n\n".join(parts)


def resolve_node_names(kg: Any, node_ids: List[str], limit: int = 6) -> List[str]:
    """Resolve canonical graph node IDs to human-readable biomedical names."""
    resolved = []
    for nid in node_ids[:limit]:
        if kg is not None and hasattr(kg, "graph") and kg.graph.has_node(nid):
            name = kg.graph.nodes[nid].get("name") or nid
            resolved.append(str(name))
        else:
            resolved.append(str(nid))
    return resolved


def finalize_method_result(
    method_name: str,
    question_item: Dict[str, Any],
    depth: int,
    seed: int,
    reasoning_trace: List[Dict[str, Any]],
    retrieved_evidence: List[Dict[str, Any]],
    retrieval_calls: int,
    retrieval_latency: float,
    llm_latency: float,
    wall_clock_time: float,
    total_prompt_tokens: int,
    total_completion_tokens: int,
    llm: Any,
    graph_operations: int = 0,
    hypergraph_operations: int = 0,
    retry_count: int = 0,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct standardized, audit-complete evaluation record across all methods."""
    dataset_type = question_item.get("dataset", "medmcqa")
    q_id = question_item["id"]
    q_text = question_item["question"]
    ref_ans = question_item["reference_answer"]

    has_error = error_message is not None
    final_text = reasoning_trace[-1]["output_text"] if reasoning_trace else ""

    if has_error:
        pred_answer = None
        is_correct = 0
    else:
        if dataset_type == "medmcqa":
            pred_answer = extract_medmcqa_answer(final_text)
        else:
            pred_answer = extract_pubmedqa_answer(final_text)
        is_correct = score_answer(pred_answer, ref_ans, dataset_type=dataset_type)

    return {
        "question_id": q_id,
        "dataset": dataset_type,
        "question": q_text,
        "predicted_answer": pred_answer,
        "reference_answer": ref_ans,
        "is_correct": is_correct,
        "supporting_evidence": retrieved_evidence,
        "reasoning_trace": reasoning_trace,
        "retrieval_calls": retrieval_calls,
        "reasoning_iterations": len(reasoning_trace),
        "llm_calls": sum(1 for step in reasoning_trace if not step.get("error")),
        "graph_operations": graph_operations,
        "hypergraph_operations": hypergraph_operations,
        "prompt_version": PROMPT_VERSION,
        "retrieval_latency_sec": retrieval_latency,
        "llm_latency_sec": llm_latency,
        "wall_clock_time": wall_clock_time,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "retry_count": retry_count,
        "error_status": has_error,
        "error_message": error_message,
        "method": method_name,
        "depth": depth,
        "seed": seed,
        "config_id": f"{method_name}_{dataset_type}_d{depth}_s{seed}",
        "model_id": getattr(llm, "model_id", "unknown"),
        "model_revision": getattr(llm, "model_revision", "unknown"),
        "model_backend": getattr(llm, "backend", "unknown"),
        "model_loaded": getattr(llm, "model_loaded", False),
        "is_genuine_inference": getattr(llm, "is_genuine_inference", False),
        "quantization": getattr(llm, "quantization", None),
        "peak_gpu_memory_mb": getattr(llm, "get_peak_gpu_memory_mb", lambda: 0.0)(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
