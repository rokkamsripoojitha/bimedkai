"""Pilot evaluation suite: 20-question verification across all 4 methods and depths 1, 2, 3."""

import os
import json
import pandas as pd
from typing import Dict, Any, List, Optional
from src.evaluation.runner import ExperimentRunner
from src.shared.datasets import BiomedicalDatasetLoader
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.pilot")


class PilotEvaluator:
    """Runs and validates the 20-question pilot across methods and depths before full sweep."""

    def __init__(self, runner: ExperimentRunner, dataset_loader: BiomedicalDatasetLoader):
        self.runner = runner
        self.dataset_loader = dataset_loader

    def run_pilot(
        self,
        sample_size: int = 20,
        seed: int = 100,
        output_csv: str = "results/tables/pilot_summary.csv",
        datasets: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Execute 20-question pilot across all 4 methods and depths 1, 2, 3 on MedMCQA and PubMedQA.
        """
        logger.info(f"Starting Pilot Evaluation (N={sample_size}, Seed={seed})...")

        target_datasets = datasets or ["medmcqa", "pubmedqa"]
        datasets_to_test = [
            (ds_name, self.dataset_loader.get_sample(ds_name, sample_size=sample_size, seed=seed))
            for ds_name in target_datasets
        ]

        methods = ["flat_control", "biomedkai", "kragen", "hypergraph_rag"]
        depths = [1, 2, 3]

        for ds_name, sample_items in datasets_to_test:
            logger.info(f"--- Pilot Dataset: {ds_name} ({len(sample_items)} samples) ---")
            for method in methods:
                for depth in depths:
                    logger.info(f"Executing Pilot: Method={method}, Dataset={ds_name}, Depth={depth}")
                    res = self.runner.run_configuration(
                        method_name=method,
                        dataset_name=ds_name,
                        depth=depth,
                        seed=seed,
                        questions=sample_items,
                        strict_budget_check=True,
                    )

                    # Verify records
                    records = self.runner.checkpoint_manager.load_records(res["results_filepath"])
                    for rec in records:
                        assert rec["reasoning_iterations"] == depth, (
                            f"Pilot verification failed! Record has {rec['reasoning_iterations']} iterations, expected {depth}."
                        )
                        assert "total_tokens" in rec and rec["total_tokens"] > 0, "Pilot token counting failed!"

        # Build summary from all available pilot checkpoint files for this seed
        summary_rows = []
        is_genuine = getattr(self.runner.llm, "is_genuine_inference", False)
        for ds_name in ["medmcqa", "pubmedqa"]:
            for method in methods:
                for depth in depths:
                    fpath = self.runner.checkpoint_manager.get_run_filepath(
                        method, ds_name, depth, seed, is_genuine=is_genuine
                    )
                    records = self.runner.checkpoint_manager.load_records(fpath)
                    if not records:
                        continue
                    correct_cnt = sum(1 for r in records if r.get("is_correct") == 1 and not r.get("error_status"))
                    mean_latency = sum(r["wall_clock_time"] for r in records) / len(records)
                    mean_tokens = sum(r["total_tokens"] for r in records) / len(records)
                    mean_retrievals = sum(r["retrieval_calls"] for r in records) / len(records)
                    error_count = sum(1 for r in records if r.get("error_status"))

                    summary_rows.append({
                        "dataset": ds_name,
                        "method": method,
                        "depth": depth,
                        "seed": seed,
                        "sample_size": len(records),
                        "correct_count": correct_cnt,
                        "accuracy": correct_cnt / len(records),
                        "error_rate": error_count / len(records),
                        "mean_latency_sec": mean_latency,
                        "mean_tokens": mean_tokens,
                        "mean_retrieval_calls": mean_retrievals,
                    })

        df_summary = pd.DataFrame(summary_rows)
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df_summary.to_csv(output_csv, index=False)
        logger.info(f"Pilot evaluation finished successfully! Summary saved to {output_csv}")

        return df_summary
