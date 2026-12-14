"""Tests verifying strict matched depth budgets across all four reasoning methods in isolated tmp_path."""

import pytest
import numpy as np
from src.shared.llm import BioMistralLLM
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.utils.checkpointing import CheckpointManager
from src.evaluation.runner import ExperimentRunner


class TestDepthBudgets:

    @pytest.fixture(scope="class")
    def runner(self, tmp_path_factory):
        tmp_dir = str(tmp_path_factory.mktemp("depth_budget_raw"))
        llm = BioMistralLLM(backend="auto", allow_test_mode=True)
        embedder = BiomedicalEmbedder(device="cpu")
        vstore = BiomedicalVectorStore(dimension=768)

        dummy_embs = np.zeros((1, 768), dtype=np.float32)
        dummy_embs[0, 0] = 1.0
        vstore.build_index(dummy_embs, [{"id": "d1", "text": "Medical reference text."}])

        kg = BiomedicalKnowledgeGraph(kg_path=None)
        kg.add_entity("condition", name="condition", entity_type="disease")
        kg.add_entity("outcome", name="outcome", entity_type="phenotype")
        kg.add_relation("condition", "leads_to", "outcome", "Condition leads to outcome.")
        kg.add_hyperedge("he1", ["condition", "outcome", "marker"], "rel", "text")
        kg.build_entity_lookup_index()

        mgr = CheckpointManager(raw_results_dir=tmp_dir, test_only_results_dir=tmp_dir)
        return ExperimentRunner(llm, embedder, vstore, kg, checkpoint_manager=mgr)

    @pytest.fixture
    def question(self):
        return {
            "id": "q_budget_1",
            "dataset": "medmcqa",
            "question": "Does condition lead to outcome?",
            "options": {"A": "Yes", "B": "No", "C": "Maybe", "D": "Neither"},
            "reference_answer": "A",
        }

    @pytest.mark.parametrize("method", ["flat_control", "biomedkai", "kragen", "hypergraph_rag"])
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_strict_depth_budget(self, runner, question, method, depth):
        # Use unique question ID per method-depth to exercise fresh execution under tmp_dir
        q_item = dict(question)
        q_item["id"] = f"q_budget_{method}_d{depth}"
        res = runner.run_configuration(
            method_name=method,
            dataset_name="medmcqa",
            depth=depth,
            seed=42,
            questions=[q_item],
            strict_budget_check=True,
        )
        assert res["total_questions"] == 1
        assert res["total_retrieval_calls"] == depth
        records = runner.checkpoint_manager.load_records(res["results_filepath"])
        rec = [r for r in records if r["question_id"] == q_item["id"]][-1]
        assert rec["reasoning_iterations"] == depth
        assert rec["llm_calls"] == depth
        assert rec["retrieval_calls"] == depth
        if method == "flat_control":
            assert rec["graph_operations"] == 0
            assert rec["hypergraph_operations"] == 0
        elif method == "hypergraph_rag":
            assert rec["hypergraph_operations"] >= 1
        else:
            assert rec["graph_operations"] >= 1
