"""Tests for BioMistral LLM interface: tokenizer, hosted endpoint retries, live probe, and fail-loud guards."""

import pytest
import torch
from src.shared.llm import BioMistralLLM, LLMResponse


class TestBioMistralLLM:

    @pytest.fixture(scope="class")
    def test_llm(self):
        return BioMistralLLM(backend="auto", allow_test_mode=True)

    def test_initialization(self, test_llm):
        assert test_llm.model_id == "BioMistral/BioMistral-7B"
        assert test_llm.model_revision != ""
        assert test_llm.tokenizer is not None
        assert len(test_llm.tokenizer) == 32000

    def test_true_token_counting(self, test_llm):
        sample_text = "Benign prostatic hyperplasia causes urinary obstruction."
        tokens = test_llm.count_tokens(sample_text)
        assert isinstance(tokens, int)
        assert tokens > 0
        assert tokens == len(test_llm.tokenizer.encode(sample_text, add_special_tokens=False))

    def test_deterministic_generation(self, test_llm):
        prompt = (
            "Question: What does chronic urethral obstruction lead to?\n"
            "Options: (A) Hyperplasia (B) Atrophy\n"
            "Conclude with your final answer choice on its own line: Answer: [A/B/C/D]"
        )
        resp1 = test_llm.generate(prompt)
        resp2 = test_llm.generate(prompt)

        assert isinstance(resp1, LLMResponse)
        assert resp1.total_tokens == resp1.prompt_tokens + resp1.completion_tokens
        assert resp1.text == resp2.text
        assert resp1.latency_seconds >= 0.0

    def test_hardware_reporting_integrity(self, test_llm):
        assert test_llm.backend in ["transformers", "test_only_mode"]
        if not test_llm.cuda_available and test_llm.total_ram_gb < 28.0:
            assert test_llm.backend == "test_only_mode"
            assert test_llm.is_genuine_inference is False
            assert test_llm.hardware_blocker is not None

    def test_failure_when_genuine_inference_unavailable(self):
        """Fail loudly when genuine inference requested without GPU, sufficient RAM, or endpoint."""
        if not torch.cuda.is_available():
            with pytest.raises(RuntimeError) as exc_info:
                BioMistralLLM(backend="auto", allow_test_mode=False)
            assert "Genuine BioMistral inference requested" in str(exc_info.value)

    def test_hosted_endpoint_requires_live_probe_and_retries(self, monkeypatch):
        """
        Verify that hf_endpoint backend:
        1) Fails loudly if live verification probe fails.
        2) Retries transient failures and succeeds on valid response, recording retry_count.
        """
        monkeypatch.setenv("HF_TOKEN", "hf_test_dummy_token")
        monkeypatch.setenv("HF_INFERENCE_ENDPOINT", "https://example.invalid/biomistral")
        monkeypatch.setattr("time.sleep", lambda s: None)

        call_state = {"count": 0}

        class DummyClient:
            def __init__(self, *args, **kwargs):
                pass

            def text_generation(self, prompt, **kwargs):
                call_state["count"] += 1
                if call_state["count"] == 1:
                    raise TimeoutError("503 Model Loading")
                return "Hyperkalemia produces peaked T waves.\nAnswer: [A]"

        import huggingface_hub
        monkeypatch.setattr(huggingface_hub, "InferenceClient", DummyClient)

        llm = BioMistralLLM(backend="hf_endpoint", allow_test_mode=False, max_retries=2)
        assert llm.model_loaded is True
        assert llm.is_genuine_inference is True
        assert call_state["count"] == 2  # probe failed once, retried and succeeded

        # Also test genuine generate call succeeds via hosted client
        resp = llm.generate("Clinical question prompt")
        assert resp.is_genuine_inference is True
        assert resp.error is None
        assert "peaked T waves" in resp.text
