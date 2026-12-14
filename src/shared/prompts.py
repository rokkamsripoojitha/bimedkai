"""Prompt templates, token-budgeted evidence builders, and context-window safety validators."""

import re
from typing import List, Dict, Any, Optional

PROMPT_VERSION = "v2.0_matched_budget"


def count_tokens(text: str, tokenizer: Optional[Any] = None) -> int:
    """
    Count tokens using the provided Hugging Face tokenizer (e.g. BioMistral-7B).
    Falls back to deterministic character/word heuristic (~4 chars/token) if tokenizer is absent.
    """
    if not text:
        return 0
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    # Fallback heuristic: 1 token ~= 4 characters or max(1, words * 1.3)
    return max(1, int(len(text) / 3.8))


def build_system_prompt() -> str:
    """Return standard biomedical expert system prompt."""
    return (
        "You are an expert biomedical artificial intelligence assistant. "
        "Your task is to analyze biomedical questions using provided evidence "
        "and logical reasoning, and arrive at the strictly correct answer."
    )


def format_question_mcqa(question: str, options: Dict[str, str]) -> str:
    """Format multiple choice question with options A, B, C, D."""
    formatted_options = "\n".join([f"({k}) {v}" for k, v in sorted(options.items())])
    return f"Question:\n{question}\n\nOptions:\n{formatted_options}"


def format_question_pubmedqa(question: str) -> str:
    """Format PubMedQA question requiring yes/no/maybe."""
    return (
        f"Question:\n{question}\n\n"
        "Valid answers: (yes) / (no) / (maybe)"
    )


def _truncate_text_to_tokens(
    text: str,
    max_tokens: int,
    tokenizer: Optional[Any] = None,
    marker: str = "",
) -> str:
    """Safely truncate text to at most max_tokens using tokenizer if available, else char estimate."""
    if max_tokens <= 0:
        return marker.strip()
    if tokenizer is not None and hasattr(tokenizer, "encode") and hasattr(tokenizer, "decode"):
        try:
            token_ids = tokenizer.encode(text, add_special_tokens=False)
            if len(token_ids) <= max_tokens:
                return text
            truncated = tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True).strip()
            return f"{truncated} {marker}".strip() if marker else truncated
        except Exception:
            pass
    char_limit = max(0, int(max_tokens * 3.5))
    if len(text) <= char_limit:
        return text
    truncated = text[:char_limit].rstrip()
    return f"{truncated} {marker}".strip() if marker else truncated


def build_evidence_block(
    evidence_items: List[Dict[str, Any]],
    max_tokens: int = 2048,
    tokenizer: Optional[Any] = None,
) -> str:
    """
    Format retrieved evidence snippets into a structured text block with traceable IDs.
    Enforces a strict, hard token budget (default 2048 tokens).
    Truncates at item boundaries whenever possible, or safely truncates individual items.
    Preserves most relevant evidence items first and removes exact duplicate texts.
    """
    if not evidence_items:
        return "No specific external evidence retrieved."

    lines = []
    seen_texts = set()
    current_tokens = 0

    for idx, item in enumerate(evidence_items, 1):
        if not isinstance(item, dict):
            continue

        raw_text = str(item.get("text", "")).strip()
        if not raw_text or raw_text in seen_texts:
            continue
        seen_texts.add(raw_text)

        source_id = str(item.get("id", f"doc_{idx}"))
        score = item.get("score")
        score_str = f" [Score: {score:.4f}]" if isinstance(score, (int, float)) else ""

        line = f"[{source_id}]{score_str} {raw_text}"
        line_tokens = count_tokens(line + "\n", tokenizer)

        if current_tokens + line_tokens <= max_tokens:
            lines.append(line)
            current_tokens += line_tokens
        else:
            remaining_tokens = max_tokens - current_tokens
            trunc_marker = "... [truncated]"
            marker_tokens = count_tokens(trunc_marker, tokenizer)
            prefix = f"[{source_id}]{score_str} "
            prefix_tokens = count_tokens(prefix, tokenizer)

            available_for_text = remaining_tokens - prefix_tokens - marker_tokens
            if available_for_text >= 15:
                truncated_line = _truncate_text_to_tokens(
                    raw_text, available_for_text, tokenizer=tokenizer, marker=trunc_marker
                )
                lines.append(f"{prefix}{truncated_line}")
                current_tokens = max_tokens
            break

    if not lines:
        return "No specific external evidence retrieved."

    return "\n".join(lines)


def _prune_section(
    prompt: str,
    header: str,
    max_total_tokens: int,
    tokenizer: Optional[Any],
    marker: str,
) -> str:
    """Prune a specific markdown section body in prompt until total tokens fit max_total_tokens."""
    total_tokens = count_tokens(prompt, tokenizer)
    if total_tokens <= max_total_tokens or header not in prompt:
        return prompt

    pattern = rf"({re.escape(header)}\n)(.*?)(?=\n### (?:Instructions|Graph Structure|Retrieved Evidence|Prior Reasoning Context)|$)"
    match = re.search(pattern, prompt, re.DOTALL)
    if not match:
        return prompt

    excess = total_tokens - max_total_tokens
    body = match.group(2)
    body_tokens = count_tokens(body, tokenizer)
    allowed_tokens = max(32, body_tokens - excess - 24)
    pruned = _truncate_text_to_tokens(body, allowed_tokens, tokenizer=tokenizer, marker=marker)
    return prompt[: match.start(2)] + pruned + prompt[match.end(2) :]


def validate_prompt_budget(
    prompt: str,
    max_total_tokens: int = 3840,
    tokenizer: Optional[Any] = None,
) -> str:
    """
    Context-window safety validator for BioMistral-7B (4096 / 8192 context).
    Verifies that the complete assembled prompt does not exceed max_total_tokens.
    Prunes Prior Reasoning Context first, then Graph Structure, then Retrieved Evidence,
    while strictly protecting the question text and final answering instructions.
    """
    if count_tokens(prompt, tokenizer) <= max_total_tokens:
        return prompt

    prompt = _prune_section(
        prompt,
        "### Prior Reasoning Context:",
        max_total_tokens,
        tokenizer,
        "\n... [prior reasoning truncated to protect context window]",
    )
    prompt = _prune_section(
        prompt,
        "### Graph Structure & Trace:",
        max_total_tokens,
        tokenizer,
        "\n... [graph context truncated to protect context window]",
    )
    prompt = _prune_section(
        prompt,
        "### Retrieved Evidence:",
        max_total_tokens,
        tokenizer,
        "\n... [evidence truncated to protect context window]",
    )
    return prompt


def build_reasoning_prompt(
    question_text: str,
    evidence_text: str,
    depth: int,
    iteration: int,
    prior_reasoning: Optional[str] = None,
    dataset_type: str = "medmcqa",
    method_name: str = "flat_control",
    graph_context: Optional[str] = None,
    tokenizer: Optional[Any] = None,
    max_total_tokens: int = 3840,
) -> str:
    """Build standardized reasoning prompt for a specific iteration under the depth budget."""
    parts = []

    if iteration == 1:
        parts.append("### Task: Initial Reasoning and Evidence Analysis (Iteration 1)")
    else:
        parts.append(f"### Task: Iterative Refinement and Deepened Analysis (Iteration {iteration}/{depth})")

    parts.append(f"\n{question_text}\n")

    if evidence_text:
        parts.append(f"### Retrieved Evidence:\n{evidence_text}\n")

    if graph_context:
        parts.append(f"### Graph Structure & Trace:\n{graph_context}\n")

    if prior_reasoning:
        parts.append(f"### Prior Reasoning Context:\n{prior_reasoning}\n")

    is_final_step = (iteration == depth)

    if is_final_step:
        if dataset_type == "medmcqa":
            format_rule = (
                "Synthesize your final medical evaluation.\n"
                "Conclude with your final answer choice on its own line in this exact format:\n"
                "Answer: [A/B/C/D]"
            )
        else:  # pubmedqa
            format_rule = (
                "Synthesize your final medical evaluation.\n"
                "Conclude with your final answer on its own line in this exact format:\n"
                "Answer: [yes/no/maybe]"
            )
        parts.append(f"### Instructions:\n{format_rule}")
    else:
        parts.append(
            "### Instructions:\n"
            "Analyze the evidence thoroughly. Identify key physiological mechanisms, pathological factors, "
            "and intermediate conclusions. Do NOT produce a final answer yet; record your intermediate reasoning."
        )

    assembled_prompt = "\n".join(parts)
    return validate_prompt_budget(assembled_prompt, max_total_tokens=max_total_tokens, tokenizer=tokenizer)
