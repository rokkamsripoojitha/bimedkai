"""Master orchestration script running the full end-to-end research project pipeline in sequence."""

import os
import sys
import argparse
import subprocess
import time


def run_stage(title: str, command: list):
    print("\n" + "=" * 80)
    print(f"STAGE: {title}")
    print(f"Command: {' '.join(command)}")
    print("=" * 80)
    t0 = time.perf_counter()
    ret = subprocess.run(command, text=True)
    elapsed = time.perf_counter() - t0
    if ret.returncode != 0:
        print(f"\n[FAILURE] Stage '{title}' failed with exit code {ret.returncode} after {elapsed:.2f}s.")
        sys.exit(ret.returncode)
    print(f"[SUCCESS] Stage '{title}' completed in {elapsed:.2f}s.")


def main():
    parser = argparse.ArgumentParser(description="Master end-to-end research pipeline orchestrator.")
    parser.add_argument("--sample-size", type=int, default=300, help="Questions per dataset per seed (default: 300)")
    parser.add_argument("--quantization", type=str, default="4bit", choices=["4bit", "8bit", "bf16", "fp16", "none"], help="LLM quantization (default: 4bit)")
    parser.add_argument("--smoke-test-graph", action="store_true", help="Build synthetic smoke-test graph instead of full PrimeKG")
    parser.add_argument("--allow-test-mode", action="store_true", help="Allow test-only simulation mode if running on CPU without 28GB RAM")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest verification")
    args = parser.parse_args()

    print("=" * 80)
    print("STARTING COMPLETE BIOMEDICAL KG REASONING RESEARCH PIPELINE")
    print(f"Configuration: SampleSize={args.sample_size}, Quantization={args.quantization}, AllowTestMode={args.allow_test_mode}")
    print("=" * 80)

    py = sys.executable

    # 1. Environment & GPU Diagnostic
    run_stage("GPU & Environment Diagnostics", [py, "scripts/diagnose_gpu.py"])

    # 2. Dataset Preparation
    run_stage("Download & Deterministic Split Preparation", [py, "scripts/download_datasets.py"])

    # 3. FAISS Index Construction
    run_stage("Vector Store & Embedding Indexing", [py, "scripts/build_index.py"])

    # 4. Knowledge Graph & Hypergraph Construction
    graph_cmd = [py, "scripts/build_graph.py"]
    if args.smoke_test_graph or not os.path.exists("data/raw/primekg.csv"):
        graph_cmd.append("--smoke-test")
    else:
        graph_cmd.extend(["--primekg-path", "data/raw/primekg.csv"])
    run_stage("Biomedical Knowledge Graph & Hypergraph Construction", graph_cmd)

    # 5. Graph and Index Validation Audit
    run_stage("Knowledge Graph & Index Validation", [py, "scripts/validate_graph_and_index.py"])

    # 6. Automated Tests & Quality Assurance
    if not args.skip_tests:
        run_stage("Automated Test Suite (pytest)", [py, "-m", "pytest", "tests/", "-v"])

    # 7. Smoke Test Real Inference
    if not args.allow_test_mode:
        run_stage("BioMistral-7B Real Inference Smoke Test", [py, "scripts/smoke_test_llm.py", "--quantization", args.quantization])
        run_stage("Biomedical Embeddings Smoke Test", [py, "scripts/smoke_test_embeddings.py"])

    # 8. Pilot Evaluation
    pilot_cmd = [py, "scripts/run_pilot.py", "--quantization", args.quantization]
    if args.allow_test_mode:
        pilot_cmd.append("--allow-test-mode")
    run_stage("20-Question Pilot Sweep (All Methods x Depths)", pilot_cmd)

    # 9. Full Experimental Sweep Execution
    sweep_cmd = [
        py, "scripts/run_experiments.py",
        "--sample-size", str(args.sample_size),
        "--quantization", args.quantization,
    ]
    if args.allow_test_mode:
        sweep_cmd.append("--allow-test-mode")
    run_stage(f"Full Experimental Sweep (N={args.sample_size})", sweep_cmd)

    # 10. Statistical Analysis & Figures
    run_stage("Statistical Analysis & Figure Plotting", [py, "scripts/analyze_results.py"])

    # 11. Research Report Generation
    run_stage("Comprehensive Research Report Generation", [py, "scripts/generate_report.py"])

    print("\n" + "=" * 80)
    print("ALL EXPERIMENTAL STAGES COMPLETED SUCCESSFULLY!")
    print("Research deliverables generated in reports/, results/tables/, and results/figures/.")
    print("=" * 80)


if __name__ == "__main__":
    main()
