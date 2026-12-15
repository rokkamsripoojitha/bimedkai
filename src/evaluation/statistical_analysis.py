"""Comprehensive statistical analysis, Holm-corrected hypothesis testing, tables, and 10 publication figures."""

import os
import glob
import json
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
from src.shared.metrics import (
    calculate_wilson_score_interval,
    calculate_linear_slope,
    calculate_depth_changes,
    mcnemar_test,
    holm_bonferroni_correction,
)


class ResearchStatisticalAnalyzer:
    """Computes statistical metrics, regression slopes, Holm-corrected McNemar tests, and 10 figures."""

    def __init__(
        self,
        raw_results_dir: str = "results/raw",
        tables_dir: str = "results/tables",
        figures_dir: str = "results/figures",
    ):
        self.raw_results_dir = raw_results_dir
        self.tables_dir = tables_dir
        self.figures_dir = figures_dir
        os.makedirs(tables_dir, exist_ok=True)
        os.makedirs(figures_dir, exist_ok=True)
        self.raw_df: pd.DataFrame = pd.DataFrame()

    def load_all_raw_data(self) -> pd.DataFrame:
        """Load, deduplicate per configuration, and normalize question-level JSONL records."""
        files = sorted(glob.glob(os.path.join(self.raw_results_dir, "*.jsonl")))
        all_records = []
        seen_keys = set()
        for f in files:
            with open(f, "r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    dedup_key = (
                        rec.get("dataset"),
                        rec.get("method"),
                        rec.get("depth"),
                        rec.get("seed"),
                        rec.get("question_id"),
                    )
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    rec.setdefault("error_status", False)
                    rec.setdefault("llm_calls", len(rec.get("reasoning_trace", [])) if not rec["error_status"] else 0)
                    rec.setdefault("graph_operations", 0)
                    rec.setdefault("hypergraph_operations", 0)
                    rec.setdefault("retrieval_latency_sec", 0.0)
                    rec.setdefault("llm_latency_sec", 0.0)
                    rec.setdefault("retry_count", 0)
                    rec.setdefault("is_genuine_inference", False)
                    all_records.append(rec)

        if not all_records:
            self.raw_df = pd.DataFrame()
            return self.raw_df

        self.raw_df = pd.DataFrame(all_records)
        return self.raw_df

    def export_question_level_csv(self) -> str:
        """Export flattened per-question audit table (excluding heavy nested trace blobs)."""
        if self.raw_df.empty:
            return ""
        export_cols = [
            c for c in [
                "config_id", "dataset", "method", "depth", "seed", "question_id",
                "reference_answer", "predicted_answer", "is_correct", "error_status",
                "error_message", "retry_count", "retrieval_calls", "reasoning_iterations",
                "llm_calls", "graph_operations", "hypergraph_operations", "prompt_version",
                "prompt_tokens", "completion_tokens", "total_tokens",
                "retrieval_latency_sec", "llm_latency_sec", "wall_clock_time",
                "model_id", "model_revision", "model_backend", "model_loaded",
                "is_genuine_inference", "timestamp",
            ] if c in self.raw_df.columns
        ]
        csv_path = os.path.join(self.raw_results_dir, "question_level_results.csv")
        os.makedirs(self.raw_results_dir, exist_ok=True)
        self.raw_df[export_cols].to_csv(csv_path, index=False)
        return csv_path

    def compute_accuracy_and_cis(self) -> pd.DataFrame:
        """
        Calculate exact-match accuracy and 95% Wilson CIs.
        Produces per-(dataset, method, depth, seed) rows and pooled unique-question CIs.
        """
        if self.raw_df.empty:
            self.load_all_raw_data()
        if self.raw_df.empty:
            return pd.DataFrame()

        rows = []
        for (ds, m, d, s), group in self.raw_df.groupby(["dataset", "method", "depth", "seed"]):
            total = len(group)
            failed = int(group["error_status"].astype(bool).sum())
            valid_group = group[~group["error_status"].astype(bool)]
            valid_n = len(valid_group)
            invalid_pred = int(valid_group["predicted_answer"].isna().sum())
            correct = int(valid_group["is_correct"].sum()) if valid_n > 0 else 0
            acc = correct / total if total > 0 else 0.0
            acc_valid = correct / valid_n if valid_n > 0 else 0.0
            ci_low, ci_high = calculate_wilson_score_interval(correct, total)
            rows.append({
                "dataset": ds,
                "method": m,
                "depth": int(d),
                "seed": int(s),
                "total_questions": total,
                "valid_questions": valid_n,
                "failed_questions": failed,
                "invalid_predictions": invalid_pred,
                "correct_count": correct,
                "accuracy": acc,
                "accuracy_on_valid": acc_valid,
                "accuracy_pct": acc * 100.0,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
            })

        df_acc = pd.DataFrame(rows)
        df_acc.to_csv(os.path.join(self.tables_dir, "accuracy_and_confidence_intervals.csv"), index=False)
        df_acc.to_csv(os.path.join(self.tables_dir, "accuracy_summary.csv"), index=False)

        # Compute pooled Wilson CIs over deduplicated unique questions per (dataset, method, depth)
        ci_rows = []
        for (ds, m, d), group in self.raw_df.groupby(["dataset", "method", "depth"]):
            dedup = group.drop_duplicates(subset=["question_id"])
            n_unique = len(dedup)
            corr_unique = int(dedup[~dedup["error_status"].astype(bool)]["is_correct"].sum())
            p_acc = corr_unique / n_unique if n_unique > 0 else 0.0
            ci_low, ci_high = calculate_wilson_score_interval(corr_unique, n_unique)
            seed_accs = df_acc[(df_acc["dataset"] == ds) & (df_acc["method"] == m) & (df_acc["depth"] == d)]["accuracy"]
            ci_rows.append({
                "dataset": ds,
                "method": m,
                "depth": int(d),
                "n_unique_questions": n_unique,
                "n_total_evals": len(group),
                "correct_unique": corr_unique,
                "pooled_accuracy": p_acc,
                "pooled_accuracy_pct": p_acc * 100.0,
                "seed_mean_accuracy": float(seed_accs.mean()) if not seed_accs.empty else 0.0,
                "seed_std_accuracy": float(seed_accs.std()) if len(seed_accs) > 1 else 0.0,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
            })
        df_ci = pd.DataFrame(ci_rows)
        df_ci.to_csv(os.path.join(self.tables_dir, "confidence_intervals.csv"), index=False)
        return df_acc

    def compute_accuracy_slopes(self, df_acc: pd.DataFrame) -> pd.DataFrame:
        """Compute linear regression slopes and delta step changes across depths 1, 2, and 3."""
        if df_acc.empty:
            return pd.DataFrame()

        agg = df_acc.groupby(["dataset", "method", "depth"])["accuracy"].mean().reset_index()
        rows = []
        for (ds, m), group in agg.groupby(["dataset", "method"]):
            sorted_g = group.sort_values("depth")
            depths = sorted_g["depth"].tolist()
            accs = sorted_g["accuracy"].tolist()
            acc_dict = dict(zip(depths, accs))
            slope = calculate_linear_slope(depths, accs)
            changes = calculate_depth_changes(acc_dict)

            rows.append({
                "dataset": ds,
                "method": m,
                "slope_per_depth": slope,
                "acc_depth_1": acc_dict.get(1, 0.0),
                "acc_depth_2": acc_dict.get(2, 0.0),
                "acc_depth_3": acc_dict.get(3, 0.0),
                "delta_1_to_2": changes["delta_1_to_2"],
                "delta_2_to_3": changes["delta_2_to_3"],
                "total_delta_1_to_3": changes["total_delta_1_to_3"],
            })

        df_slopes = pd.DataFrame(rows)
        df_slopes.to_csv(os.path.join(self.tables_dir, "accuracy_slopes.csv"), index=False)
        df_slopes.to_csv(os.path.join(self.tables_dir, "depth_analysis.csv"), index=False)
        return df_slopes

    def compute_paired_comparisons_vs_control(self) -> pd.DataFrame:
        """
        Perform paired McNemar tests for each graph method vs flat_control on identical questions,
        reporting discordant pairs, effect direction, effect sizes, and Holm-Bonferroni corrected p-values.
        """
        if self.raw_df.empty:
            self.load_all_raw_data()
        if self.raw_df.empty:
            return pd.DataFrame()

        comparison_pairs = [
            ("biomedkai", "flat_control"),
            ("kragen", "flat_control"),
            ("hypergraph_rag", "flat_control"),
            ("biomedkai", "kragen"),
            ("biomedkai", "hypergraph_rag"),
        ]
        rows = []

        # Deduplicated per-(dataset, depth) across unique question_ids avoids pseudoreplication
        for (ds, d), group in self.raw_df.groupby(["dataset", "depth"]):
            for method_a, method_b in comparison_pairs:
                sub_b = (
                    group[(group["method"] == method_b) & (~group["error_status"].astype(bool))]
                    .drop_duplicates(subset=["question_id"])
                    .set_index("question_id")
                )
                sub_a = (
                    group[(group["method"] == method_a) & (~group["error_status"].astype(bool))]
                    .drop_duplicates(subset=["question_id"])
                    .set_index("question_id")
                )
                if sub_a.empty or sub_b.empty:
                    continue

                common_ids = list(set(sub_b.index).intersection(set(sub_a.index)))
                if not common_ids:
                    continue

                both_corr = int(((sub_b.loc[common_ids, "is_correct"] == 1) & (sub_a.loc[common_ids, "is_correct"] == 1)).sum())
                a_only = int(((sub_b.loc[common_ids, "is_correct"] == 0) & (sub_a.loc[common_ids, "is_correct"] == 1)).sum())
                b_only = int(((sub_b.loc[common_ids, "is_correct"] == 1) & (sub_a.loc[common_ids, "is_correct"] == 0)).sum())
                both_inc = int(((sub_b.loc[common_ids, "is_correct"] == 0) & (sub_a.loc[common_ids, "is_correct"] == 0)).sum())

                mc = mcnemar_test((both_corr, a_only, b_only, both_inc))
                a_acc = (both_corr + a_only) / len(common_ids)
                b_acc = (both_corr + b_only) / len(common_ids)
                diff = a_acc - b_acc
                direction = "positive" if diff > 0 else ("negative" if diff < 0 else "null")

                rows.append({
                    "dataset": ds,
                    "depth": int(d),
                    "comparison": f"{method_a} vs {method_b}",
                    "graph_method": method_a,
                    "baseline_method": method_b,
                    "n_paired_questions": len(common_ids),
                    "both_correct": mc["both_correct"],
                    "method_only": mc["method_only"],
                    "control_only": mc["control_only"],
                    "both_incorrect": mc["both_incorrect"],
                    "discordant_pairs": mc["discordant_pairs"],
                    "graph_method_accuracy": a_acc,
                    "control_accuracy": b_acc,
                    "accuracy_difference": diff,
                    "effect_direction": direction,
                    "odds_ratio": mc["odds_ratio"],
                    "cohens_g": mc["cohens_g"],
                    "mcnemar_statistic": mc["statistic"],
                    "p_value": mc["p_value"],
                })

        df_paired = pd.DataFrame(rows)
        if not df_paired.empty:
            adj_p = holm_bonferroni_correction(df_paired["p_value"].tolist())
            df_paired["holm_adjusted_p_value"] = adj_p
            df_paired["statistically_significant_raw"] = df_paired["p_value"] < 0.05
            df_paired["statistically_significant"] = df_paired["holm_adjusted_p_value"] < 0.05

        df_paired.to_csv(os.path.join(self.tables_dir, "paired_comparisons_vs_control.csv"), index=False)
        df_paired.to_csv(os.path.join(self.tables_dir, "statistical_tests.csv"), index=False)
        return df_paired

    def compute_latency_and_tokens_summary(self) -> pd.DataFrame:
        """Compute mean, median, std of latency, tokens, retrieval/LLM/graph ops, and cost per correct answer."""
        if self.raw_df.empty:
            self.load_all_raw_data()
        if self.raw_df.empty:
            return pd.DataFrame()

        rows = []
        for (ds, m, d), group in self.raw_df.groupby(["dataset", "method", "depth"]):
            correct_total = int(group["is_correct"].sum())
            total_tokens_sum = float(group["total_tokens"].sum())
            total_time_sum = float(group["wall_clock_time"].sum())
            err_mask = group["error_status"].astype(bool)
            invalid_mask = group["predicted_answer"].isna() & (~err_mask)

            rows.append({
                "dataset": ds,
                "method": m,
                "depth": int(d),
                "total_evals": len(group),
                "correct_count": correct_total,
                "mean_latency_sec": group["wall_clock_time"].mean(),
                "median_latency_sec": group["wall_clock_time"].median(),
                "std_latency_sec": group["wall_clock_time"].std(ddof=1) if len(group) > 1 else 0.0,
                "mean_retrieval_latency_sec": group["retrieval_latency_sec"].mean(),
                "mean_llm_latency_sec": group["llm_latency_sec"].mean(),
                "mean_total_tokens": group["total_tokens"].mean(),
                "median_total_tokens": group["total_tokens"].median(),
                "std_total_tokens": group["total_tokens"].std(ddof=1) if len(group) > 1 else 0.0,
                "mean_prompt_tokens": group["prompt_tokens"].mean(),
                "mean_completion_tokens": group["completion_tokens"].mean(),
                "total_tokens_consumed": total_tokens_sum,
                "mean_retrievals": group["retrieval_calls"].mean(),
                "mean_llm_calls": group["llm_calls"].mean(),
                "mean_graph_operations": group["graph_operations"].mean(),
                "mean_hypergraph_operations": group["hypergraph_operations"].mean(),
                "tokens_per_correct_answer": (total_tokens_sum / correct_total) if correct_total > 0 else np.nan,
                "seconds_per_correct_answer": (total_time_sum / correct_total) if correct_total > 0 else np.nan,
                "error_rate": float(err_mask.mean()),
                "invalid_rate": float(invalid_mask.mean()),
            })

        df_stats = pd.DataFrame(rows)
        df_stats.to_csv(os.path.join(self.tables_dir, "latency_and_tokens_summary.csv"), index=False)

        lat_cols = ["dataset", "method", "depth", "mean_latency_sec", "median_latency_sec", "std_latency_sec", "mean_retrieval_latency_sec", "mean_llm_latency_sec"]
        tok_cols = ["dataset", "method", "depth", "mean_prompt_tokens", "mean_completion_tokens", "mean_total_tokens", "median_total_tokens", "std_total_tokens", "total_tokens_consumed"]
        cost_cols = ["dataset", "method", "depth", "mean_llm_calls", "mean_retrievals", "mean_graph_operations", "mean_hypergraph_operations", "tokens_per_correct_answer", "seconds_per_correct_answer", "error_rate", "invalid_rate"]

        df_stats[lat_cols].to_csv(os.path.join(self.tables_dir, "latency_summary.csv"), index=False)
        df_stats[tok_cols].to_csv(os.path.join(self.tables_dir, "token_summary.csv"), index=False)
        df_stats[cost_cols].to_csv(os.path.join(self.tables_dir, "cost_comparison.csv"), index=False)
        return df_stats

    def compute_method_comparison(self, df_stats: pd.DataFrame, df_paired: pd.DataFrame) -> pd.DataFrame:
        """Build consolidated comparison of each graph method relative to matched flat_control."""
        if df_stats.empty:
            return pd.DataFrame()
        ctrl = df_stats[df_stats["method"] == "flat_control"].set_index(["dataset", "depth"])
        rows = []
        for _, row in df_stats.iterrows():
            if row["method"] == "flat_control":
                continue
            key = (row["dataset"], row["depth"])
            if key not in ctrl.index:
                continue
            c_row = ctrl.loc[key]
            p_sub = df_paired[(df_paired["dataset"] == row["dataset"]) & (df_paired["depth"] == row["depth"]) & (df_paired["graph_method"] == row["method"])] if not df_paired.empty else pd.DataFrame()
            acc_diff = float(p_sub["accuracy_difference"].iloc[0]) if not p_sub.empty else np.nan
            p_adj = float(p_sub["holm_adjusted_p_value"].iloc[0]) if not p_sub.empty and "holm_adjusted_p_value" in p_sub.columns else np.nan
            rows.append({
                "dataset": row["dataset"],
                "depth": int(row["depth"]),
                "graph_method": row["method"],
                "accuracy_diff_vs_control": acc_diff,
                "holm_adjusted_p_value": p_adj,
                "token_ratio_vs_control": row["mean_total_tokens"] / c_row["mean_total_tokens"] if c_row["mean_total_tokens"] > 0 else np.nan,
                "latency_ratio_vs_control": row["mean_latency_sec"] / c_row["mean_latency_sec"] if c_row["mean_latency_sec"] > 0 else np.nan,
                "retrieval_diff_vs_control": row["mean_retrievals"] - c_row["mean_retrievals"],
                "graph_operations": row["mean_graph_operations"],
            })
        df_cmp = pd.DataFrame(rows)
        df_cmp.to_csv(os.path.join(self.tables_dir, "method_comparison.csv"), index=False)
        return df_cmp

    def _save_fig(self, basename: str) -> None:
        plt.savefig(os.path.join(self.figures_dir, f"{basename}.png"), dpi=300)
        plt.savefig(os.path.join(self.figures_dir, f"{basename}.pdf"))
        plt.close("all")

    def generate_all_figures(
        self,
        df_acc: pd.DataFrame,
        df_stats: pd.DataFrame,
        df_paired: pd.DataFrame,
    ) -> List[str]:
        """Generate all 10 publication-quality figures as PNG and PDF."""
        if df_acc.empty or df_stats.empty:
            return []

        methods = ["flat_control", "biomedkai", "kragen", "hypergraph_rag"]
        colors = {"flat_control": "#2b5c8f", "biomedkai": "#2ca02c", "kragen": "#ff7f0e", "hypergraph_rag": "#d62728"}
        markers = {"flat_control": "o", "biomedkai": "s", "kragen": "^", "hypergraph_rag": "D"}
        generated = []

        ci_csv = os.path.join(self.tables_dir, "confidence_intervals.csv")
        df_ci = pd.read_csv(ci_csv) if os.path.exists(ci_csv) else pd.DataFrame()

        # Figures 1 & 2: Accuracy vs Depth per dataset with 95% Wilson CIs
        for ds in sorted(df_acc["dataset"].unique()):
            plt.figure(figsize=(7.5, 5.2))
            for m in methods:
                if not df_ci.empty:
                    sub = df_ci[(df_ci["dataset"] == ds) & (df_ci["method"] == m)].sort_values("depth")
                    y_vals = sub["pooled_accuracy"] * 100.0
                    yerr_low = np.clip((sub["pooled_accuracy"] - sub["ci_95_low"]) * 100.0, 0.0, None)
                    yerr_high = np.clip((sub["ci_95_high"] - sub["pooled_accuracy"]) * 100.0, 0.0, None)
                    if not sub.empty:
                        plt.errorbar(
                            sub["depth"], y_vals, yerr=[yerr_low, yerr_high],
                            marker=markers[m], color=colors[m], label=m.replace("_", " ").title(),
                            linewidth=2.0, markersize=7, capsize=4,
                        )
            plt.title(f"Accuracy vs Reasoning Depth ({ds.upper()}) with 95% Wilson CIs", fontsize=12, fontweight="bold")
            plt.xlabel("Reasoning Depth Budget (d)", fontsize=11)
            plt.ylabel("Exact Match Accuracy (%)", fontsize=11)
            plt.xticks([1, 2, 3])
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.legend(frameon=True)
            plt.tight_layout()
            self._save_fig(f"accuracy_vs_depth_{ds}")
            generated.append(f"accuracy_vs_depth_{ds}")

        # Figure 3: Latency vs Depth (with std error bars)
        plt.figure(figsize=(7.5, 5.2))
        mean_lat = df_stats.groupby(["method", "depth"])[["mean_latency_sec", "std_latency_sec"]].mean().reset_index()
        for m in methods:
            sub = mean_lat[mean_lat["method"] == m].sort_values("depth")
            if not sub.empty:
                plt.errorbar(
                    sub["depth"], sub["mean_latency_sec"], yerr=sub["std_latency_sec"].fillna(0),
                    marker=markers[m], color=colors[m], label=m.replace("_", " ").title(),
                    linewidth=2.0, markersize=7, capsize=4,
                )
        plt.title("Wall-Clock Latency vs Reasoning Depth", fontsize=12, fontweight="bold")
        plt.xlabel("Reasoning Depth Budget (d)", fontsize=11)
        plt.ylabel("Mean Latency per Question (s)", fontsize=11)
        plt.xticks([1, 2, 3])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        self._save_fig("latency_vs_depth")
        generated.append("latency_vs_depth")

        # Figure 4: Token Consumption vs Depth (Input vs Output vs Total)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        mean_tok = df_stats.groupby(["method", "depth"])[["mean_prompt_tokens", "mean_completion_tokens", "mean_total_tokens"]].mean().reset_index()
        for m in methods:
            sub = mean_tok[mean_tok["method"] == m].sort_values("depth")
            if not sub.empty:
                axes[0].plot(sub["depth"], sub["mean_total_tokens"], marker=markers[m], color=colors[m], label=m.replace("_", " ").title(), linewidth=2.0)
                axes[1].plot(sub["depth"], sub["mean_prompt_tokens"], marker=markers[m], color=colors[m], linestyle="-", label=f"{m.replace('_', ' ').title()} Prompt", linewidth=1.8)
                axes[1].plot(sub["depth"], sub["mean_completion_tokens"], marker=markers[m], color=colors[m], linestyle="--", alpha=0.7, linewidth=1.5)
        axes[0].set_title("Total Tokens vs Depth", fontweight="bold")
        axes[0].set_xlabel("Depth (d)")
        axes[0].set_ylabel("Mean Total Tokens")
        axes[0].set_xticks([1, 2, 3])
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8)
        axes[1].set_title("Prompt (Solid) vs Completion (Dashed) Tokens", fontweight="bold")
        axes[1].set_xlabel("Depth (d)")
        axes[1].set_ylabel("Mean Tokens")
        axes[1].set_xticks([1, 2, 3])
        axes[1].grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        self._save_fig("token_consumption")
        generated.append("token_consumption")

        # Figure 5: Accuracy vs Cost Frontier
        plt.figure(figsize=(8, 5.8))
        for m in methods:
            m_acc = df_acc[df_acc["method"] == m].groupby("depth")["accuracy"].mean().to_dict()
            m_tok = df_stats[df_stats["method"] == m].groupby("depth")["mean_total_tokens"].mean().to_dict()
            pts = [(m_tok[d], m_acc[d] * 100.0, d) for d in [1, 2, 3] if d in m_tok and d in m_acc]
            if pts:
                plt.plot([p[0] for p in pts], [p[1] for p in pts], marker=markers[m], color=colors[m], label=m.replace("_", " ").title(), linewidth=2.0, markersize=8)
                for x_p, y_p, d_v in pts:
                    plt.annotate(f"d={d_v}", (x_p, y_p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        plt.title("Accuracy vs Computational Cost Frontier", fontsize=12, fontweight="bold")
        plt.xlabel("Mean Total Tokens per Question", fontsize=11)
        plt.ylabel("Exact Match Accuracy (%)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        self._save_fig("accuracy_vs_cost")
        generated.append("accuracy_vs_cost")

        # Figure 6: Depth Improvement Delta (1->2 and 2->3)
        delta_rows = []
        for ds in df_acc["dataset"].unique():
            mean_map = df_acc[df_acc["dataset"] == ds].groupby(["method", "depth"])["accuracy"].mean().to_dict()
            for m in methods:
                a1, a2, a3 = mean_map.get((m, 1), 0.0), mean_map.get((m, 2), 0.0), mean_map.get((m, 3), 0.0)
                delta_rows.append({"method": m, "step": "Depth 1 -> 2", "delta_pct": (a2 - a1) * 100})
                delta_rows.append({"method": m, "step": "Depth 2 -> 3", "delta_pct": (a3 - a2) * 100})
        df_d = pd.DataFrame(delta_rows)
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(methods))
        w = 0.35
        for idx, step in enumerate(["Depth 1 -> 2", "Depth 2 -> 3"]):
            vals = [df_d[(df_d["method"] == m) & (df_d["step"] == step)]["delta_pct"].mean() for m in methods]
            ax.bar(x + (idx - 0.5) * w, vals, w, label=step)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel("Accuracy Change (Percentage Points)")
        ax.set_title("Marginal Accuracy Change Across Reasoning Depths", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", " ").title() for m in methods])
        ax.legend()
        ax.grid(True, axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        self._save_fig("depth_improvement")
        generated.append("depth_improvement")

        # Figures 7 & 8: Method Comparison & Statistical Significance
        if not df_paired.empty:
            ctrl_paired = df_paired[df_paired["baseline_method"] == "flat_control"] if "baseline_method" in df_paired.columns else df_paired
            plt.figure(figsize=(9, 5))
            g_methods = ["biomedkai", "kragen", "hypergraph_rag"]
            x = np.arange(3)
            w = 0.25
            for idx, gm in enumerate(g_methods):
                diffs = [ctrl_paired[(ctrl_paired["graph_method"] == gm) & (ctrl_paired["depth"] == d)]["accuracy_difference"].mean() * 100.0 for d in [1, 2, 3]]
                diffs = [0.0 if np.isnan(v) else v for v in diffs]
                plt.bar(x + (idx - 1) * w, diffs, w, label=gm.replace("_", " ").title(), color=colors[gm])
            plt.axhline(0, color="black", linewidth=0.8)
            plt.xticks(x, ["Depth 1", "Depth 2", "Depth 3"])
            plt.ylabel("Accuracy Difference vs Flat Control (pp)")
            plt.title("Graph Methods vs Matched Flat Control", fontweight="bold")
            plt.legend()
            plt.grid(True, axis="y", linestyle="--", alpha=0.5)
            plt.tight_layout()
            self._save_fig("method_comparison")
            generated.append("method_comparison")

            plt.figure(figsize=(11, 5.2))
            p_col = "holm_adjusted_p_value" if "holm_adjusted_p_value" in df_paired.columns else "p_value"
            labels = [f"{r['dataset'].upper()} d={r['depth']}\n{r['comparison']}" for _, r in df_paired.iterrows()]
            neg_log_p = [-np.log10(max(r[p_col], 1e-12)) for _, r in df_paired.iterrows()]
            bar_cols = [colors.get(r["graph_method"], "#555555") for _, r in df_paired.iterrows()]
            plt.bar(range(len(labels)), neg_log_p, color=bar_cols)
            plt.axhline(-np.log10(0.05), color="red", linestyle="--", label="alpha = 0.05 (Holm-corrected)")
            plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
            plt.ylabel("-log10(Holm-Adjusted p-value)")
            plt.title("Statistical Significance of Paired McNemar Comparisons", fontweight="bold")
            plt.legend()
            plt.tight_layout()
            self._save_fig("statistical_significance")
            generated.append("statistical_significance")

        # Figure 9: Error Analysis (Correct vs Incorrect vs Failed/Invalid)
        err_rows = []
        for m in methods:
            sub = self.raw_df[self.raw_df["method"] == m]
            if len(sub) == 0:
                continue
            err_n = int(sub["error_status"].astype(bool).sum())
            inv_n = int((sub["predicted_answer"].isna() & (~sub["error_status"].astype(bool))).sum())
            corr_n = int((~sub["error_status"].astype(bool) & (sub["is_correct"] == 1)).sum())
            inc_n = len(sub) - err_n - inv_n - corr_n
            tot = len(sub)
            err_rows.append({"method": m.replace("_", " ").title(), "Correct": corr_n / tot * 100, "Incorrect": inc_n / tot * 100, "Invalid/Failed": (err_n + inv_n) / tot * 100})
        if err_rows:
            df_e = pd.DataFrame(err_rows).set_index("method")
            df_e.plot(kind="bar", stacked=True, color=["#2ca02c", "#ff9896", "#7f7f7f"], figsize=(8, 5))
            plt.ylabel("Percentage of Evaluations (%)")
            plt.title("Response Outcome Distribution by Method", fontweight="bold")
            plt.xticks(rotation=15)
            plt.tight_layout()
            self._save_fig("error_analysis")
            generated.append("error_analysis")

        # Figure 10: Resource & Runtime Comparison
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        res_m = df_stats.groupby("method")[["mean_retrieval_latency_sec", "mean_llm_latency_sec", "mean_retrievals", "mean_graph_operations"]].mean().reindex(methods).dropna(how="all")
        if not res_m.empty:
            res_m[["mean_retrieval_latency_sec", "mean_llm_latency_sec"]].plot(kind="bar", stacked=True, ax=axes[0], color=["#1f77b4", "#ff7f0e"])
            axes[0].set_title("Mean Latency Breakdown (Retrieval vs LLM)", fontweight="bold")
            axes[0].set_ylabel("Seconds per Question")
            axes[0].tick_params(axis="x", rotation=15)
            res_m[["mean_retrievals", "mean_graph_operations"]].plot(kind="bar", ax=axes[1], color=["#2b5c8f", "#2ca02c"])
            axes[1].set_title("Vector Retrievals vs Graph Operations", fontweight="bold")
            axes[1].set_ylabel("Operations per Question")
            axes[1].tick_params(axis="x", rotation=15)
            plt.tight_layout()
            self._save_fig("resource_comparison")
            generated.append("resource_comparison")

        # Figure 11: MedMCQA vs PubMedQA Direct Comparison across Methods
        ds_list = sorted(df_acc["dataset"].unique())
        if len(ds_list) >= 2 and not df_ci.empty:
            fig, ax = plt.subplots(figsize=(9, 5.2))
            x = np.arange(len(methods))
            w = 0.35
            for idx, ds in enumerate(ds_list[:2]):
                vals = []
                for m in methods:
                    sub = df_ci[(df_ci["dataset"] == ds) & (df_ci["method"] == m)]
                    vals.append(float(sub["pooled_accuracy"].mean() * 100.0) if not sub.empty else 0.0)
                n_u = int(df_ci[df_ci["dataset"] == ds]["n_unique_questions"].max()) if not df_ci[df_ci["dataset"] == ds].empty else 0
                ax.bar(x + (idx - 0.5) * w, vals, w, label=f"{ds.upper()} (n={n_u}/depth)")
            ax.set_ylabel("Mean Exact Match Accuracy (%)")
            ax.set_title("MedMCQA vs PubMedQA Accuracy Across Methods (Pooled Over Depths 1-3)", fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([m.replace("_", " ").title() for m in methods])
            ax.grid(True, axis="y", linestyle="--", alpha=0.5)
            ax.legend()
            plt.tight_layout()
            self._save_fig("medmcqa_vs_pubmedqa")
            generated.append("medmcqa_vs_pubmedqa")

        # Figure 12: Accuracy vs Inference Latency Frontier
        plt.figure(figsize=(8, 5.5))
        for m in methods:
            m_acc = df_acc[df_acc["method"] == m].groupby("depth")["accuracy"].mean().to_dict()
            m_lat = df_stats[df_stats["method"] == m].groupby("depth")["mean_latency_sec"].mean().to_dict()
            pts = [(m_lat[d], m_acc[d] * 100.0, d) for d in [1, 2, 3] if d in m_lat and d in m_acc]
            if pts:
                plt.plot([p[0] for p in pts], [p[1] for p in pts], marker=markers[m], color=colors[m], label=m.replace("_", " ").title(), linewidth=2.0, markersize=8)
                for x_p, y_p, d_v in pts:
                    plt.annotate(f"d={d_v}", (x_p, y_p), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        plt.title("Accuracy vs Mean Wall-Clock Latency Frontier", fontsize=12, fontweight="bold")
        plt.xlabel("Mean Latency per Question (s)", fontsize=11)
        plt.ylabel("Exact Match Accuracy (%)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend()
        plt.tight_layout()
        self._save_fig("accuracy_vs_latency")
        generated.append("accuracy_vs_latency")

        # Figure 13: Actual Genuine Evaluation Coverage per Configuration
        cov = self.raw_df.groupby(["dataset", "method", "depth"]).size().reset_index(name="completed_evals")
        if not cov.empty:
            fig, ax = plt.subplots(figsize=(10, 5))
            cov["label"] = cov.apply(lambda r: f"{r['dataset'][:3].upper()}-d{int(r['depth'])}", axis=1)
            pivot_cov = cov.pivot_table(index="label", columns="method", values="completed_evals", fill_value=0)
            pivot_cov = pivot_cov.reindex(columns=[m for m in methods if m in pivot_cov.columns])
            pivot_cov.plot(kind="bar", ax=ax, color=[colors[c] for c in pivot_cov.columns])
            ax.set_title(f"Genuine Evaluation Coverage by Dataset & Depth (Total={len(self.raw_df)} vs Planned=21,600)", fontweight="bold")
            ax.set_ylabel("Completed Question Evaluations")
            ax.set_xlabel("Dataset and Reasoning Depth")
            ax.tick_params(axis="x", rotation=25)
            ax.grid(True, axis="y", linestyle="--", alpha=0.5)
            plt.tight_layout()
            self._save_fig("evaluation_coverage")
            generated.append("evaluation_coverage")

        return generated

    def run_full_analysis(self) -> Dict[str, Any]:
        """Run all calculations, Holm-corrected tests, CSV exports, and 10 publication figures."""
        df_acc = self.compute_accuracy_and_cis()
        df_slopes = self.compute_accuracy_slopes(df_acc)
        df_paired = self.compute_paired_comparisons_vs_control()
        df_stats = self.compute_latency_and_tokens_summary()
        self.compute_method_comparison(df_stats, df_paired)
        q_csv = self.export_question_level_csv()
        figs = self.generate_all_figures(df_acc, df_stats, df_paired)

        return {
            "num_records": len(self.raw_df),
            "question_level_csv": q_csv,
            "tables_generated": sorted([f for f in os.listdir(self.tables_dir) if f.endswith(".csv")]),
            "figures_generated": figs,
        }
