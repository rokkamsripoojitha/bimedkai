"""One-question genuine BioMistral-7B inference smoke-test script."""

import sys
import os
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.llm import BioMistralLLM
from src.shared.prompts import build_system_prompt, format_question_mcqa, build_evidence_block, build_reasoning_prompt
from src.shared.metrics import extract_medmcqa_answer, score_answer
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.smoke_test_llm")


def run_smoke_test(backend: str = "auto", quantization: str = "4bit", device: str = "auto", endpoint_url: str = None) -> int:
    print("=" * 75)
    print("       BIOMISTRAL-7B GENUINE INFERENCE SMOKE TEST")
    print("=" * 75)

    quant_val = None if quantization == "none" else quantization
    print(f"Target Configuration: Backend={backend}, Quantization={quant_val}, Device={device}")
    print("Loading pretrained BioMistral-7B model / endpoint (allow_test_mode=False)...")

    try:
        llm = BioMistralLLM(
            model_id="BioMistral/BioMistral-7B",
            backend=backend,
            device=device,
            quantization=quant_val,
            allow_test_mode=False,
            endpoint_url=endpoint_url,
        )
    except Exception as e:
        print("\n[ERROR] Failed to initialize genuine BioMistral-7B inference:")
        print(f"  {type(e).__name__}: {str(e)}")
        print("\nDiagnostics:")
        print("  - If CUDA out of memory: Try 4-bit quantization (--quantization 4bit).")
        print("  - If bitsandbytes error: Run `pip install bitsandbytes` or verify CUDA toolkit.")
        print("  - If model weights not downloaded: Run `python scripts/download_models.py`.")
        return 1

    print("\n[OK] Model / endpoint operational:", llm.device)
    print(f"     Model Revision          : {llm.model_revision}")
    print(f"     Genuine Inference Active: {llm.is_genuine_inference}")
    print(f"     Quantization Mode       : {llm.quantization}")
    print(f"     Precision               : {llm.precision}")

    # Test Question
    test_q = {
        "id": "smoke_test_q1",
        "question": "Which histological change is characteristic of chronic pressure atrophy in the kidney?",
        "options": {
            "A": "Hyperplasia of cortical tubules",
            "B": "Thinning of parenchyma and dilation of calyces",
            "C": "Cellular pleomorphism with atypical mitosis",
            "D": "Focal nodular hyperplasia without capsule",
        },
        "reference_answer": "B",
    }

    formatted_q = format_question_mcqa(test_q["question"], test_q["options"])
    evidence = [
        {"id": "ev1", "text": "Chronic increased intrapelvic pressure leads to flattening of papillae and parenchyma atrophy with calyx dilation."}
    ]
    evidence_text = build_evidence_block(evidence, max_tokens=1024, tokenizer=llm.tokenizer)
    system_prompt = build_system_prompt()

    prompt = build_reasoning_prompt(
        question_text=formatted_q,
        evidence_text=evidence_text,
        depth=1,
        iteration=1,
        prior_reasoning="",
        dataset_type="medmcqa",
        method_name="smoke_test",
        graph_context=None,
        tokenizer=llm.tokenizer,
    )

    print("\nExecuting genuine LLM generation...")
    resp = llm.generate(prompt=prompt, system_prompt=system_prompt)

    print("\n--- LLM Response Received ---")
    print(f"Generated Output Text:\n{resp.text}\n")
    print(f"Prompt Tokens     : {resp.prompt_tokens}")
    print(f"Completion Tokens : {resp.completion_tokens}")
    print(f"Total Tokens      : {resp.total_tokens}")
    print(f"Wall-Clock Latency: {resp.latency_seconds:.3f} seconds")
    print(f"Peak GPU Memory   : {resp.peak_gpu_memory_mb:.1f} MB")

    pred = extract_medmcqa_answer(resp.text)
    is_corr = score_answer(pred, test_q["reference_answer"], dataset_type="medmcqa")
    print(f"Extracted Answer  : [{pred}] (Reference: [{test_q['reference_answer']}]) -> Match: {bool(is_corr)}")

    if resp.completion_tokens > 0 and llm.is_genuine_inference:
        print("\n" + "=" * 75)
        print("SMOKE TEST STATUS: PASSED (Genuine BioMistral-7B inference verified)")
        print("=" * 75)
        return 0
    else:
        print("\n" + "=" * 75)
        print("SMOKE TEST STATUS: FAILED (No tokens generated or model was not genuine)")
        print("=" * 75)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test genuine BioMistral-7B inference.")
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "transformers", "hf_endpoint"], help="Inference backend (default: auto)")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "bf16", "fp16", "none"], help="LLM quantization (default: 4bit)")
    parser.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, or cpu (default: auto)")
    parser.add_argument("--endpoint-url", type=str, default=None, help="Hosted endpoint URL if using hf_endpoint")
    args = parser.parse_args()

    exit_code = run_smoke_test(backend=args.backend, quantization=args.quantization, device=args.device, endpoint_url=args.endpoint_url)
    sys.exit(exit_code)
