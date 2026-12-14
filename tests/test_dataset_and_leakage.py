"""Tests verifying dataset split disjointness, pilot isolation, and zero leakage in persisted index."""

import os
import json
import glob
import pytest


class TestDatasetAndLeakageIntegrity:

    def test_persisted_splits_disjoint_from_pilot_and_unique_ids(self):
        processed_dir = "data/processed"
        pilot_med = os.path.join(processed_dir, "medmcqa_seed_100_size_20.json")
        pilot_pub = os.path.join(processed_dir, "pubmedqa_seed_100_size_20.json")
        if not (os.path.exists(pilot_med) and os.path.exists(pilot_pub)):
            pytest.skip("Regenerated pilot splits not present yet.")

        pilot_med_ids = {x["id"] for x in json.load(open(pilot_med, encoding="utf-8"))}
        pilot_pub_ids = {x["id"] for x in json.load(open(pilot_pub, encoding="utf-8"))}

        for seed in [42, 123, 999]:
            f_med = os.path.join(processed_dir, f"medmcqa_seed_{seed}_size_300.json")
            if os.path.exists(f_med):
                items = json.load(open(f_med, encoding="utf-8"))
                ids = [x["id"] for x in items]
                assert len(ids) == len(set(ids)), f"Duplicate IDs in {f_med}"
                assert len(set(ids) & pilot_med_ids) == 0, f"Pilot-Eval leakage in {f_med}"

            f_pub = os.path.join(processed_dir, f"pubmedqa_seed_{seed}_size_300.json")
            if os.path.exists(f_pub):
                items = json.load(open(f_pub, encoding="utf-8"))
                ids = [x["id"] for x in items]
                assert len(ids) == len(set(ids)), f"Duplicate IDs in {f_pub}"
                assert len(set(ids) & pilot_pub_ids) == 0, f"Pilot-Eval leakage in {f_pub}"

    def test_faiss_index_metadata_zero_eval_leakage(self):
        meta_path = "data/indexes/index_metadata.json"
        if not os.path.exists(meta_path):
            pytest.skip("FAISS index metadata not present.")

        meta = json.load(open(meta_path, encoding="utf-8"))
        assert isinstance(meta, dict) and "corpus_fingerprint" in meta, "Stale metadata format missing corpus_fingerprint!"
        corpus_sources = {d.get("source") for d in meta["documents"] if d.get("source")}

        eval_ids = set()
        for fp in glob.glob("data/processed/*.json"):
            for item in json.load(open(fp, encoding="utf-8")):
                if isinstance(item, dict) and item.get("id"):
                    eval_ids.add(item["id"])

        overlap = corpus_sources & eval_ids
        assert len(overlap) == 0, f"Data leakage: {len(overlap)} eval IDs found inside FAISS index!"
