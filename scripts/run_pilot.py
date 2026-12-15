"""Run 20-question pilot evaluation across all 4 methods and depths 1, 2, 3 with genuine inference."""

import sys
import os
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.llm import BioMistralLLM
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.shared.datasets import BiomedicalDatasetLoader
from src.evaluation.runner import ExperimentRunner
from src.evaluation.pilot import PilotEvaluator
from src.utils.checkpointing import CheckpointManager
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.run_pilot")


def main():
    parser = argparse.ArgumentParser(description="Run 20-question pilot evaluation.")
    parser.add_argument("--sample-size", type=int, default=20, help="Questions per dataset (default: 20)")
    parser.add_argument("--seed", type=int, default=100, help="Dedicated pilot random seed (default: 100)")
    parser.add_argument("--datasets", type=str, nargs="+", default=["medmcqa", "pubmedqa"], help="Datasets to run in pilot")
    parser.add_argument("--backend", type=str, default="transformers", choices=["transformers", "hf_endpoint", "auto", "test_only_mode"], help="Inference backend (default: transformers)")
    parser.add_argument("--endpoint-url", type=str, default=None, help="Optional hosted BioMistral endpoint URL (or set HF_INFERENCE_ENDPOINT)")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "bf16", "fp16", "none"], help="LLM quantization (default: 4bit)")
    parser.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, or cpu (default: auto)")
    parser.add_argument("--allow-test-mode", action="store_true", default=False, help="Explicitly permit test-only simulation when GPU is unavailable")
    args = parser.parse_args()

    quant_val = None if args.quantization == "none" else args.quantization

    logger.info(
        f"Initializing Pilot Infrastructure:\n"
        f"  Sample Size: {args.sample_size}\n"
        f"  Seed: {args.seed}\n"
        f"  Backend: {args.backend} (Quantization: {quant_val}, Device: {args.device})\n"
        f"  Allow Test Mode: {args.allow_test_mode}"
    )

    llm = BioMistralLLM(
        backend=args.backend,
        device=args.device,
        quantization=quant_val,
        allow_test_mode=args.allow_test_mode,
        endpoint_url=args.endpoint_url,
    )

    embedder_device = "cuda" if (llm.cuda_available and args.device != "cpu") else "cpu"
    embedder = BiomedicalEmbedder(device=embedder_device)

    vstore = BiomedicalVectorStore()
    vstore.load("data/indexes/faiss_index.bin", "data/indexes/index_metadata.json")

    kg = BiomedicalKnowledgeGraph("data/graph/biomed_kg.json")
    dataset_loader = BiomedicalDatasetLoader()

    checkpoint_manager = CheckpointManager(
        raw_results_dir="results/pilot",
        test_only_results_dir="results/test_only/pilot",
    )

    runner = ExperimentRunner(
        llm=llm,
        embedder=embedder,
        vector_store=vstore,
        knowledge_graph=kg,
        checkpoint_manager=checkpoint_manager,
    )

    output_csv = "results/tables/pilot_summary.csv" if llm.is_genuine_inference else "results/test_only/tables/pilot_summary.csv"

    evaluator = PilotEvaluator(runner=runner, dataset_loader=dataset_loader)
    df_pilot = evaluator.run_pilot(
        sample_size=args.sample_size,
        seed=args.seed,
        output_csv=output_csv,
        datasets=args.datasets,
    )

    print("\n" + "=" * 70)
    print("PILOT EVALUATION SUMMARY RESULTS")
    print(f"Genuine Inference Executed: {llm.is_genuine_inference}")
    print(f"Results Saved To: {output_csv}")
    print("=" * 70)
    print(df_pilot[["dataset", "method", "depth", "accuracy", "mean_tokens", "mean_latency_sec"]].to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    main()
