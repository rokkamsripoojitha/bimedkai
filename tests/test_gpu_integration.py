"""Integration tests requiring genuine NVIDIA GPU and CUDA execution environment."""

import pytest
import torch
from src.shared.llm import BioMistralLLM


@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA GPU required for real-model integration tests")
class TestGPUIntegration:

    def test_genuine_biomistral_4bit_gpu_loading(self):
        """Verifies real BioMistral-7B model loading on GPU with 4-bit NF4 quantization."""
        llm = BioMistralLLM(
            model_id="BioMistral/BioMistral-7B",
            backend="transformers",
            device="cuda",
            quantization="4bit",
            allow_test_mode=False,
        )

        assert llm.model_loaded is True
        assert llm.is_genuine_inference is True
        assert "cuda" in str(llm.model.device)
        assert llm.quantization == "4bit"

        prompt = "Question: What is the primary role of aldosterone in the renal collecting duct?\nAnswer:"
        resp = llm.generate(prompt)

        assert resp.is_genuine_inference is True
        assert resp.completion_tokens > 0
        assert resp.prompt_tokens > 0
        assert resp.peak_gpu_memory_mb > 0.0
        assert len(resp.text.strip()) > 0
