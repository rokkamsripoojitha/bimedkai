"""Data validation and experimental integrity auditor."""

import os
import json
import glob
from typing import Dict, Any


def validate_results_directory(
    raw_dir: str = "results/raw",
    audit_output_path: str = "results/processed/validation_audit.json",
) -> Dict[str, Any]:
    """
    Audit all JSONL result files in raw results directory.
    Returns overall_status='NO_DATA' when directory contains no valid JSONL records,
    'FAILED' on schema corruption, cross-file/in-file duplicates, or non-error depth violations,
    and 'PASSED' when all checks succeed on non-empty records.
    """
    files = sorted(glob.glob(os.path.join(raw_dir, "*.jsonl"))) if os.path.exists(raw_dir) else []
    audit_report = {
        "raw_dir": raw_dir,
        "total_files": len(files),
        "total_records_checked": 0,
        "valid_records": 0,
        "failed_records": 0,
        "invalid_prediction_records": 0,
        "duplicate_records": 0,
        "cross_file_duplicate_records": 0,
        "corrupt_records": 0,
        "depth_budget_violations": 0,
        "genuine_inference_records": 0,
        "test_only_records": 0,
        "file_summaries": [],
        "overall_status": "NO_DATA",
    }

    required_keys = [
        "question_id",
        "dataset",
        "question",
        "predicted_answer",
        "reference_answer",
        "is_correct",
        "reasoning_trace",
        "reasoning_iterations",
        "retrieval_calls",
        "total_tokens",
        "wall_clock_time",
        "method",
        "depth",
        "seed",
    ]

    global_seen_keys = set()

    for fpath in files:
        fname = os.path.basename(fpath)
        file_qids = set()
        file_valid = 0
        file_failed = 0
        file_duplicates = 0
        file_cross_dups = 0
        file_violations = 0
        file_corrupt = 0

        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                audit_report["total_records_checked"] += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    file_corrupt += 1
                    audit_report["corrupt_records"] += 1
                    continue

                missing = [k for k in required_keys if k not in rec]
                if missing:
                    file_corrupt += 1
                    audit_report["corrupt_records"] += 1
                    continue

                qid = rec["question_id"]
                global_key = (
                    rec.get("dataset"),
                    rec.get("method"),
                    rec.get("depth"),
                    rec.get("seed"),
                    qid,
                )

                if qid in file_qids:
                    file_duplicates += 1
                    audit_report["duplicate_records"] += 1
                else:
                    file_qids.add(qid)

                if global_key in global_seen_keys:
                    file_cross_dups += 1
                    audit_report["cross_file_duplicate_records"] += 1
                else:
                    global_seen_keys.add(global_key)

                is_err = bool(rec.get("error_status"))
                if is_err:
                    file_failed += 1
                    audit_report["failed_records"] += 1
                else:
                    if rec.get("predicted_answer") is None:
                        audit_report["invalid_prediction_records"] += 1
                    expected_depth = rec.get("depth")
                    actual_iterations = rec.get("reasoning_iterations")
                    if expected_depth != actual_iterations:
                        file_violations += 1
                        audit_report["depth_budget_violations"] += 1

                if rec.get("is_genuine_inference") and rec.get("model_loaded"):
                    audit_report["genuine_inference_records"] += 1
                else:
                    audit_report["test_only_records"] += 1

                file_valid += 1
                audit_report["valid_records"] += 1

        audit_report["file_summaries"].append({
            "filename": fname,
            "valid_records": file_valid,
            "failed_records": file_failed,
            "unique_questions": len(file_qids),
            "duplicates": file_duplicates,
            "cross_file_duplicates": file_cross_dups,
            "corrupt": file_corrupt,
            "depth_violations": file_violations,
        })

    if audit_report["total_files"] == 0 or audit_report["valid_records"] == 0:
        audit_report["overall_status"] = "NO_DATA"
    elif (
        audit_report["corrupt_records"] > 0
        or audit_report["depth_budget_violations"] > 0
        or audit_report["duplicate_records"] > 0
        or audit_report["cross_file_duplicate_records"] > 0
    ):
        audit_report["overall_status"] = "FAILED"
    else:
        audit_report["overall_status"] = "PASSED"

    if audit_output_path:
        os.makedirs(os.path.dirname(audit_output_path), exist_ok=True)
        with open(audit_output_path, "w", encoding="utf-8") as f:
            json.dump(audit_report, f, indent=2)

    return audit_report


if __name__ == "__main__":
    rep = validate_results_directory()
    print("Audit Report Summary:")
    print(
        f"Total files: {rep['total_files']}, Checked: {rep['valid_records']}, "
        f"Genuine: {rep['genuine_inference_records']}, Test-Only: {rep['test_only_records']}, "
        f"Status: {rep['overall_status']}"
    )
