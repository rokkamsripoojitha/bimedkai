"""Full experiment execution orchestrator with CLI flags, incremental checkpoints, and resume support."""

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
from src.evaluation.full_sweep import FullSweepOrchestrator
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.experiments")


def main():
    parser = argparse.ArgumentParser(description="Run full experimental evaluation sweep with genuine inference.")
    parser.add_argument("--sample-size", type=int, default=300, help="Questions per dataset per seed (default: 300)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 999], help="Random seeds (default: 42 123 999)")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3], help="Reasoning depths (default: 1 2 3)")
    parser.add_argument("--methods", type=str, nargs="+", default=["flat_control", "biomedkai", "kragen", "hypergraph_rag"], help="Methods to evaluate")
    parser.add_argument("--datasets", type=str, nargs="+", default=["medmcqa", "pubmedqa"], help="Datasets to evaluate")
    parser.add_argument("--backend", type=str, default="transformers", choices=["transformers", "hf_endpoint", "auto", "test_only_mode"], help="Inference backend (default: transformers)")
    parser.add_argument("--endpoint-url", type=str, default=None, help="Optional hosted BioMistral endpoint URL (or set HF_INFERENCE_ENDPOINT)")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "bf16", "fp16", "none"], help="LLM quantization (default: 4bit)")
    parser.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, or cpu (default: auto)")
    parser.add_argument("--allow-test-mode", action="store_true", default=False, help="Explicitly permit test-only simulation when GPU is unavailable (NEVER writes to genuine results/raw)")
    parser.add_argument("--kg-path", type=str, default="data/graph/biomed_kg.json", help="Path to knowledge graph JSON")
    parser.add_argument("--index-path", type=str, default="data/indexes/faiss_index.bin", help="Path to FAISS binary index")
    parser.add_argument("--metadata-path", type=str, default="data/indexes/index_metadata.json", help="Path to index metadata JSON")
    parser.add_argument("--max-configs", type=int, default=None, help="Limit number of configurations (optional)")
    args = parser.parse_args()

    quant_val = None if args.quantization == "none" else args.quantization

    logger.info(
        f"Initializing Experiment Infrastructure:\n"
        f"  Sample Size: {args.sample_size} questions/dataset/seed\n"
        f"  Seeds: {args.seeds}\n"
        f"  Depths: {args.depths}\n"
        f"  Methods: {args.methods}\n"
        f"  Datasets: {args.datasets}\n"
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
    vstore.load(args.index_path, args.metadata_path)

    kg = BiomedicalKnowledgeGraph(args.kg_path)
    dataset_loader = BiomedicalDatasetLoader()

    runner = ExperimentRunner(
        llm=llm,
        embedder=embedder,
        vector_store=vstore,
        knowledge_graph=kg,
    )

    orchestrator = FullSweepOrchestrator(
        runner=runner,
        dataset_loader=dataset_loader,
        methods=args.methods,
        datasets=args.datasets,
        depths=args.depths,
        seeds=args.seeds,
        sample_size_per_seed=args.sample_size,
    )

    summary_csv = "results/tables/full_sweep_summary.csv" if llm.is_genuine_inference else "results/test_only/tables/full_sweep_summary.csv"
    manifest_json = "results/processed/sweep_manifest.json" if llm.is_genuine_inference else "results/test_only/sweep_manifest.json"

    df_sweep = orchestrator.run_sweep(
        output_summary_csv=summary_csv,
        manifest_path=manifest_json,
        max_configs=args.max_configs,
    )

    print("\n" + "=" * 70)
    print("EXPERIMENTAL SWEEP EXECUTION COMPLETED")
    print(f"Total Configurations Evaluated: {len(df_sweep)}")
    print(f"Genuine Inference Executed: {llm.is_genuine_inference}")
    print(f"Summary saved to: {summary_csv}")
    print("=" * 70)


if __name__ == "__main__":
    main()
