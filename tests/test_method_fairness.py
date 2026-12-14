"""Tests verifying algorithmic fairness, multi-step reasoning accumulation, name resolution, and error propagation."""

import pytest
import numpy as np
from src.shared.llm import BioMistralLLM, LLMResponse
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.methods import BiomedKAIMethod, KRAGENMethod, HyperGraphRAGMethod, FlatControlMethod


class TestMethodFairness:

    @pytest.fixture(scope="class")
    def infra(self):
        llm = BioMistralLLM(backend="auto", allow_test_mode=True)
        embedder = BiomedicalEmbedder(device="cpu")
        vstore = BiomedicalVectorStore(dimension=768)
        embs = np.zeros((2, 768), dtype=np.float32)
        embs[:, 0] = 1.0
        docs = [
            {"id": "d1", "text": "Benign prostatic hyperplasia causes urinary tract obstruction."},
            {"id": "d2", "text": "Chronic urinary obstruction leads to hydronephrosis and renal atrophy."},
        ]
        vstore.build_index(embs, docs)

        kg = BiomedicalKnowledgeGraph(kg_path=None)
        kg.add_entity("mondo:001", name="benign prostatic hyperplasia", entity_type="disease")
        kg.add_entity("hp:002", name="hydronephrosis", entity_type="phenotype")
        kg.add_entity("hp:003", name="renal atrophy", entity_type="phenotype")
        kg.add_relation("mondo:001", "causes", "hp:002", "BPH leads to hydronephrosis.")
        kg.add_relation("hp:002", "causes", "hp:003", "Hydronephrosis causes renal atrophy.")
        kg.add_hyperedge("he_1", ["mondo:001", "hp:002", "hp:003"], "obstructive_uropathy", "Syndrome progression.")
        kg.build_entity_lookup_index()
        return llm, embedder, vstore, kg

    @pytest.fixture
    def question(self):
        return {
            "id": "q_fair_1",
            "dataset": "medmcqa",
            "question": "In benign prostatic hyperplasia, chronic obstruction produces which change?",
            "options": {"A": "Hyperplasia", "B": "Renal atrophy", "C": "Metaplasia", "D": "Dysplasia"},
            "reference_answer": "B",
        }

    def test_matched_calls_and_human_readable_names(self, infra, question):
        llm, embedder, vstore, kg = infra
        methods = [
            FlatControlMethod(llm, embedder, vstore),
            BiomedKAIMethod(llm, embedder, vstore, kg),
            KRAGENMethod(llm, embedder, vstore, kg),
            HyperGraphRAGMethod(llm, embedder, vstore, kg),
        ]
        for m in methods:
            res = m.run(question, depth=3, seed=42)
            assert res["reasoning_iterations"] == 3
            assert res["llm_calls"] == 3
            assert res["retrieval_calls"] == 3
            assert res["error_status"] is False
            assert res["retrieval_latency_sec"] >= 0.0
            assert res["llm_latency_sec"] >= 0.0
            if m.name == "flat_control":
                assert res["graph_operations"] == 0
                assert res["hypergraph_operations"] == 0
            elif m.name == "hypergraph_rag":
                assert res["hypergraph_operations"] >= 1
            else:
                assert res["graph_operations"] >= 1

    def test_llm_error_propagates_to_error_status(self, infra, question, monkeypatch):
        llm, embedder, vstore, kg = infra

        def failing_generate(prompt, system_prompt=None):
            return LLMResponse(
                text="", prompt_tokens=50, completion_tokens=0, total_tokens=50,
                latency_seconds=0.01, model_id=llm.model_id,
                model_revision=llm.model_revision, backend=llm.backend,
                is_genuine_inference=False, model_loaded=False, device="cpu",
                precision="float32", error="Simulated OOM Failure",
            )

        monkeypatch.setattr(llm, "generate", failing_generate)
        method = BiomedKAIMethod(llm, embedder, vstore, kg)
        res = method.run(question, depth=2, seed=42)
        assert res["error_status"] is True
        assert "Simulated OOM Failure" in res["error_message"]
        assert res["predicted_answer"] is None
        assert res["is_correct"] == 0
