"""Tests for checkpointing, resumption, atomic writes, and test-only vs genuine directory isolation."""

import os
import json
import pytest
from src.utils.checkpointing import CheckpointManager
from src.shared.llm import BioMistralLLM
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.evaluation.runner import ExperimentRunner


class TestCheckpointingAndIsolation:

    def test_checkpointing_atomic_append_and_load(self, tmp_path):
        mgr = CheckpointManager(
            raw_results_dir=str(tmp_path / "genuine_raw"),
            test_only_results_dir=str(tmp_path / "test_only_raw"),
        )
        filepath = mgr.get_run_filepath("biomedkai", "medmcqa", depth=1, seed=42, is_genuine=True)

        rec1 = {"question_id": "q1", "is_correct": 1, "predicted_answer": "A"}
        rec2 = {"question_id": "q2", "is_correct": 0, "predicted_answer": "B"}

        mgr.append_record(filepath, rec1)
        mgr.append_record(filepath, rec2)

        completed = mgr.get_completed_question_ids(filepath)
        assert completed == {"q1", "q2"}

        loaded = mgr.load_records(filepath)
        assert len(loaded) == 2
        assert loaded[0]["question_id"] == "q1"
        assert loaded[1]["question_id"] == "q2"

    def test_prevention_of_test_only_outputs_entering_genuine_directories(self, tmp_path):
        """Verifies that test-only mode runs are routed strictly to test_only directory, never genuine raw."""
        genuine_dir = str(tmp_path / "genuine_raw")
        test_dir = str(tmp_path / "test_only_raw")

        mgr = CheckpointManager(
            raw_results_dir=genuine_dir,
            test_only_results_dir=test_dir,
        )

        # 1. Genuine filepath
        genuine_fp = mgr.get_run_filepath("biomedkai", "medmcqa", depth=1, seed=42, is_genuine=True)
        assert genuine_dir in genuine_fp
        assert test_dir not in genuine_fp

        # 2. Test-only filepath
        test_fp = mgr.get_run_filepath("biomedkai", "medmcqa", depth=1, seed=42, is_genuine=False)
        assert test_dir in test_fp
        assert genuine_dir not in test_fp

        # 3. Test through ExperimentRunner with allow_test_mode=True
        llm = BioMistralLLM(backend="auto", allow_test_mode=True)
        assert llm.is_genuine_inference is False

        embedder = BiomedicalEmbedder(device="cpu")
        vstore = BiomedicalVectorStore(dimension=768)
        import numpy as np
        dummy_vecs = np.zeros((1, 768), dtype=np.float32)
        dummy_vecs[0, 0] = 1.0
        vstore.build_index(dummy_vecs, [{"id": "d1", "text": "reference text"}])

        kg = BiomedicalKnowledgeGraph(kg_path=None)
        runner = ExperimentRunner(llm, embedder, vstore, kg, checkpoint_manager=mgr)

        sample_q = [{
            "id": "q_iso_1",
            "dataset": "medmcqa",
            "question": "Is this a test question?",
            "options": {"A": "Yes", "B": "No"},
            "reference_answer": "A",
        }]

        res = runner.run_configuration(
            method_name="flat_control",
            dataset_name="medmcqa",
            depth=1,
            seed=42,
            questions=sample_q,
            strict_budget_check=True,
        )

        # Verify that output was written to test_dir and NOT genuine_dir
        assert os.path.exists(res["results_filepath"])
        assert test_dir in res["results_filepath"]
        assert len(os.listdir(genuine_dir)) == 0, "Genuine results directory must remain clean of test-only outputs!"
