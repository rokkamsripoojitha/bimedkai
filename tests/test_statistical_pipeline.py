"""Tests verifying statistical analyzer tables, Holm correction, Wilson CIs, and 10 figures."""

import os
import json
import pandas as pd
from src.evaluation.statistical_analysis import ResearchStatisticalAnalyzer
from src.evaluation.validate_results import validate_results_directory


class TestStatisticalAnalysisPipeline:

    def test_full_statistical_outputs_and_ten_figures(self, tmp_path):
        raw_dir = str(tmp_path / "raw")
        tables_dir = str(tmp_path / "tables")
        figures_dir = str(tmp_path / "figures")
        audit_path = str(tmp_path / "audit.json")
        os.makedirs(raw_dir, exist_ok=True)

        # Create paired synthetic records across 2 datasets x 4 methods x 3 depths x 10 questions
        methods = ["flat_control", "biomedkai", "kragen", "hypergraph_rag"]
        for ds in ["medmcqa", "pubmedqa"]:
            for m in methods:
                for d in [1, 2, 3]:
                    fpath = os.path.join(raw_dir, f"{m}_{ds}_depth{d}_seed42.jsonl")
                    with open(fpath, "w", encoding="utf-8") as f:
                        for i in range(10):
                            is_corr = 1 if (i < 4 + d or (m == "biomedkai" and i == 8)) else 0
                            rec = {
                                "question_id": f"{ds}_q_{i}",
                                "dataset": ds,
                                "question": f"Clinical question {i}?",
                                "predicted_answer": "A" if ds == "medmcqa" else "yes",
                                "reference_answer": "A" if ds == "medmcqa" else "yes",
                                "is_correct": is_corr,
                                "reasoning_trace": [{"iteration": k + 1} for k in range(d)],
                                "reasoning_iterations": d,
                                "retrieval_calls": d,
                                "llm_calls": d,
                                "graph_operations": 0 if m == "flat_control" else d + 1,
                                "prompt_tokens": 300 * d,
                                "completion_tokens": 50 * d,
                                "total_tokens": 350 * d,
                                "retrieval_latency_sec": 0.05 * d,
                                "llm_latency_sec": 0.2 * d,
                                "wall_clock_time": 0.25 * d,
                                "error_status": False,
                                "is_genuine_inference": False,
                                "model_loaded": False,
                                "method": m,
                                "depth": d,
                                "seed": 42,
                            }
                            f.write(json.dumps(rec) + "\n")

        audit = validate_results_directory(raw_dir=raw_dir, audit_output_path=audit_path)
        assert audit["overall_status"] == "PASSED"
        assert audit["valid_records"] == 240

        # Empty directory must return NO_DATA, not PASSED
        empty_dir = str(tmp_path / "empty_raw")
        os.makedirs(empty_dir, exist_ok=True)
        empty_audit = validate_results_directory(raw_dir=empty_dir, audit_output_path=str(tmp_path / "empty_audit.json"))
        assert empty_audit["overall_status"] == "NO_DATA"
        assert empty_audit["valid_records"] == 0

        # Cross-file duplicates must fail validation
        dup_dir = str(tmp_path / "dup_raw")
        os.makedirs(dup_dir, exist_ok=True)
        dup_rec = {
            "question_id": "q_dup", "dataset": "medmcqa", "question": "Q?",
            "predicted_answer": "A", "reference_answer": "A", "is_correct": 1,
            "reasoning_trace": [{"iteration": 1}], "reasoning_iterations": 1,
            "retrieval_calls": 1, "total_tokens": 100, "wall_clock_time": 0.1,
            "method": "flat_control", "depth": 1, "seed": 42,
        }
        with open(os.path.join(dup_dir, "part1.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(dup_rec) + "\n")
        with open(os.path.join(dup_dir, "part2.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(dup_rec) + "\n")
        dup_audit = validate_results_directory(raw_dir=dup_dir, audit_output_path=str(tmp_path / "dup_audit.json"))
        assert dup_audit["overall_status"] == "FAILED"
        assert dup_audit["cross_file_duplicate_records"] == 1

        analyzer = ResearchStatisticalAnalyzer(raw_results_dir=raw_dir, tables_dir=tables_dir, figures_dir=figures_dir)
        out = analyzer.run_full_analysis()

        assert out["num_records"] == 240
        expected_tables = [
            "accuracy_summary.csv", "confidence_intervals.csv", "statistical_tests.csv",
            "depth_analysis.csv", "latency_summary.csv", "token_summary.csv",
            "cost_comparison.csv", "method_comparison.csv",
        ]
        for tbl in expected_tables:
            assert os.path.exists(os.path.join(tables_dir, tbl)), f"Missing table: {tbl}"

        df_tests = pd.read_csv(os.path.join(tables_dir, "statistical_tests.csv"))
        assert "holm_adjusted_p_value" in df_tests.columns
        assert "discordant_pairs" in df_tests.columns
        assert (df_tests["holm_adjusted_p_value"] >= df_tests["p_value"]).all()

        assert os.path.exists(os.path.join(raw_dir, "question_level_results.csv"))

        expected_figs = [
            "accuracy_vs_depth_medmcqa", "accuracy_vs_depth_pubmedqa",
            "latency_vs_depth", "token_consumption", "accuracy_vs_cost",
            "depth_improvement", "method_comparison", "statistical_significance",
            "error_analysis", "resource_comparison",
        ]
        for fg in expected_figs:
            assert os.path.exists(os.path.join(figures_dir, f"{fg}.png")), f"Missing figure PNG: {fg}"
            assert os.path.exists(os.path.join(figures_dir, f"{fg}.pdf")), f"Missing figure PDF: {fg}"
