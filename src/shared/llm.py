"""Shared BioMistral-7B LLM interface supporting local Transformers and verified hosted endpoints."""

import os
import glob
import time
import re
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import psutil
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Module-level caches so a loaded model/tokenizer is shared across all methods
_CACHED_MODELS: Dict[str, Any] = {}
_CACHED_TOKENIZERS: Dict[str, Any] = {}


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    model_id: str
    model_revision: str
    backend: str
    is_genuine_inference: bool
    model_loaded: bool
    device: str
    precision: str
    quantization: Optional[str] = None
    peak_gpu_memory_mb: float = 0.0
    server_latency_seconds: float = 0.0
    network_latency_seconds: float = 0.0
    retry_count: int = 0
    library_versions: Optional[Dict[str, str]] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _detect_cached_revision(model_id: str) -> str:
    """Inspect local Hugging Face hub cache snapshot hash for model_id if present."""
    safe_id = "models--" + model_id.replace("/", "--")
    hub_dir = os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub", safe_id))
    refs_main = os.path.join(hub_dir, "refs", "main")
    if os.path.exists(refs_main):
        try:
            with open(refs_main, "r", encoding="utf-8") as f:
                rev = f.read().strip()
                if rev:
                    return rev
        except Exception:
            pass
    snaps = glob.glob(os.path.join(hub_dir, "snapshots", "*"))
    if snaps:
        return os.path.basename(snaps[0])
    return "unknown"


class BioMistralLLM:
    """
    Standardized inference interface for BioMistral/BioMistral-7B.
    Supports:
    - backend='transformers': local CUDA GPU (with 4-bit NF4 / 8-bit / bf16) or high-RAM CPU.
    - backend='hf_endpoint': dedicated Hugging Face Inference Endpoint / OpenAI-compatible URL
      serving BioMistral/BioMistral-7B via HF_TOKEN + HF_INFERENCE_ENDPOINT env vars, with
      exponential backoff retries and live probe verification before marking loaded.
    - backend='auto': checks CUDA / RAM / hosted endpoint availability cleanly.
    - Isolated test_only_mode ONLY when allow_test_mode=True (never for genuine evaluation).
    """

    def __init__(
        self,
        model_id: str = "BioMistral/BioMistral-7B",
        backend: str = "transformers",
        device: str = "auto",
        quantization: Optional[str] = "4bit",
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        allow_test_mode: bool = False,
        endpoint_url: Optional[str] = None,
        max_retries: int = 3,
        request_timeout: float = 60.0,
    ):
        self.model_id = model_id
        self.model_revision = _detect_cached_revision(model_id)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.quantization = quantization
        self.allow_test_mode = allow_test_mode
        self.endpoint_url = endpoint_url or os.environ.get("HF_INFERENCE_ENDPOINT") or os.environ.get("BIOMISTRAL_ENDPOINT_URL")
        self.max_retries = max_retries
        self.request_timeout = request_timeout

        self.model = None
        self.client = None
        self.model_loaded = False
        self.is_genuine_inference = False
        self.hardware_blocker: Optional[str] = None
        self.backend = backend

        import transformers
        import huggingface_hub
        self.library_versions = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
            "psutil": psutil.__version__,
        }
        try:
            import bitsandbytes
            self.library_versions["bitsandbytes"] = bitsandbytes.__version__
        except ImportError:
            self.library_versions["bitsandbytes"] = "not_installed"

        # Load official tokenizer for exact token counting
        if self.model_id in _CACHED_TOKENIZERS:
            self.tokenizer = _CACHED_TOKENIZERS[self.model_id]
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            _CACHED_TOKENIZERS[self.model_id] = self.tokenizer

        if self.model_revision == "unknown":
            tok_rev = getattr(self.tokenizer, "init_kwargs", {}).get("_commit_hash")
            self.model_revision = str(tok_rev) if tok_rev else _detect_cached_revision(self.model_id)

        # Hardware detection
        self.cuda_available = torch.cuda.is_available()
        self.total_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        self.available_ram_gb = psutil.virtual_memory().available / (1024 ** 3)

        if device == "auto":
            self.device = "cuda" if self.cuda_available else "cpu"
        else:
            self.device = device

        if self.cuda_available:
            self.gpu_name = torch.cuda.get_device_name(0)
            self.vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            major, _ = torch.cuda.get_device_capability(0)
            self.precision = "bfloat16" if (major >= 8 and torch.cuda.is_bf16_supported()) else "float16"
        else:
            self.gpu_name = "None (CPU)"
            self.vram_total_gb = 0.0
            self.precision = "float32"

        # Resolve backend strategy
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if backend == "auto":
            if self.cuda_available or self.total_ram_gb >= 28.0:
                self.backend = "transformers"
            elif self.endpoint_url and hf_token:
                self.backend = "hf_endpoint"
            elif self.allow_test_mode:
                self.backend = "test_only_mode"
                self.hardware_blocker = (
                    f"Hardware Constraint: CPU-only host ({self.total_ram_gb:.1f} GB RAM) without CUDA or hosted "
                    "BioMistral endpoint configured. Running in isolated test-only mode."
                )
            else:
                raise RuntimeError(
                    f"Genuine BioMistral inference requested (allow_test_mode=False), but CUDA is unavailable, "
                    f"system RAM ({self.total_ram_gb:.1f} GB) is insufficient for local 7B weights (~14.5 GB FP16), "
                    "and no verified hosted endpoint (HF_INFERENCE_ENDPOINT + HF_TOKEN) is configured."
                )

        # Initialize chosen genuine backend
        if self.backend == "transformers":
            if not self.cuda_available and self.total_ram_gb < 28.0:
                msg = (
                    f"Cannot load {self.model_id} locally via transformers on CPU with {self.total_ram_gb:.1f} GB RAM "
                    "(requires >=14.5 GB FP16 or >=28 GB FP32, or an NVIDIA GPU >=8 GB VRAM)."
                )
                self.hardware_blocker = msg
                if not self.allow_test_mode:
                    raise RuntimeError(msg)
                self.backend = "test_only_mode"
            else:
                cache_key = f"{self.model_id}_{self.device}_{self.quantization}"
                if cache_key in _CACHED_MODELS:
                    self.model = _CACHED_MODELS[cache_key]
                    self.model_loaded = True
                    self.is_genuine_inference = True
                else:
                    try:
                        self._load_model_weights()
                        _CACHED_MODELS[cache_key] = self.model
                        self.model_loaded = True
                        self.is_genuine_inference = True
                    except Exception as e:
                        self.model_loaded = False
                        self.is_genuine_inference = False
                        self.hardware_blocker = f"Failed to load weights: {str(e)}"
                        if not self.allow_test_mode:
                            raise RuntimeError(f"Genuine BioMistral-7B inference failed to load: {str(e)}") from e
                        self.backend = "test_only_mode"

        elif self.backend == "hf_endpoint":
            try:
                self._init_hosted_client(hf_token)
                # Send a genuine live probe question before declaring operational
                if not self.verify_live_inference():
                    raise RuntimeError("Hosted BioMistral endpoint failed live test-question probe.")
            except Exception as e:
                self.model_loaded = False
                self.is_genuine_inference = False
                self.hardware_blocker = f"Hosted BioMistral inference initialization failed: {str(e)}"
                if not self.allow_test_mode:
                    raise RuntimeError(self.hardware_blocker) from e
                self.backend = "test_only_mode"

    def _init_hosted_client(self, token: Optional[str]) -> None:
        """Initialize Hugging Face InferenceClient targeting an explicit BioMistral-7B endpoint."""
        if not self.endpoint_url:
            raise ValueError(
                "HF_INFERENCE_ENDPOINT (or BIOMISTRAL_ENDPOINT_URL) must be set for backend='hf_endpoint'. "
                "Note: BioMistral/BioMistral-7B is not currently hosted serverless on Hugging Face Inference Providers."
            )
        if not token:
            raise ValueError("HF_TOKEN environment variable is required to authenticate with the endpoint.")

        from huggingface_hub import InferenceClient
        self.client = InferenceClient(
            model=self.endpoint_url,
            token=token,
            timeout=self.request_timeout,
        )
        self.device = "hosted_endpoint"
        self.precision = "endpoint_managed"
        self.quantization = "endpoint_managed"

    def verify_live_inference(self) -> bool:
        """
        Send a genuine biomedical verification prompt before marking model_loaded=True.
        A tokenizer load or client instantiation alone never marks inference operational.
        """
        probe_prompt = "Question: Which electrolyte abnormality produces peaked T waves on ECG?\nAnswer:"
        resp = self._call_hosted_endpoint(probe_prompt)
        if resp.error or not resp.text.strip():
            self.model_loaded = False
            self.is_genuine_inference = False
            return False
        self.model_loaded = True
        self.is_genuine_inference = True
        return True

    def _load_model_weights(self) -> None:
        """Load genuine pretrained BioMistral-7B model weights onto target device."""
        load_kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}

        if self.cuda_available and self.quantization == "4bit":
            from transformers import BitsAndBytesConfig
            compute_dtype = torch.bfloat16 if self.precision == "bfloat16" else torch.float16
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        elif self.cuda_available and self.quantization == "8bit":
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            load_kwargs["device_map"] = "auto"
        elif self.cuda_available:
            torch_dtype = torch.bfloat16 if self.precision == "bfloat16" else torch.float16
            load_kwargs["torch_dtype"] = torch_dtype
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
        if hasattr(self.model, "config") and getattr(self.model.config, "_commit_hash", None):
            self.model_revision = str(self.model.config._commit_hash)
        elif self.model_revision == "unknown":
            self.model_revision = _detect_cached_revision(self.model_id)
        if not self.cuda_available:
            self.model.to(self.device)
        self.model.eval()

    def _call_hosted_endpoint(self, full_prompt: str) -> LLMResponse:
        """Execute hosted text generation with exponential backoff retries for timeouts and rate limits."""
        prompt_tokens = self.count_tokens(full_prompt)
        last_error = None
        retries_used = 0
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            t_req = time.perf_counter()
            try:
                generated_text = self.client.text_generation(
                    full_prompt,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=(self.temperature > 0.0),
                    temperature=self.temperature if self.temperature > 0.0 else None,
                    return_full_text=False,
                )
                req_elapsed = time.perf_counter() - t_req
                total_elapsed = time.perf_counter() - t0
                clean_text = str(generated_text).strip()
                comp_tokens = self.count_tokens(clean_text)

                return LLMResponse(
                    text=clean_text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=comp_tokens,
                    total_tokens=prompt_tokens + comp_tokens,
                    latency_seconds=total_elapsed,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    backend=self.backend,
                    is_genuine_inference=True,
                    model_loaded=True,
                    device=self.device,
                    precision=self.precision,
                    quantization=self.quantization,
                    peak_gpu_memory_mb=0.0,
                    server_latency_seconds=req_elapsed,
                    network_latency_seconds=total_elapsed,
                    retry_count=retries_used,
                    library_versions=self.library_versions,
                )
            except Exception as e:
                last_error = str(e)
                if attempt < self.max_retries:
                    retries_used += 1
                    time.sleep(min(8.0, 1.5 * (2 ** attempt)))

        elapsed = time.perf_counter() - t0
        return LLMResponse(
            text="",
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            latency_seconds=elapsed,
            model_id=self.model_id,
            model_revision=self.model_revision,
            backend=self.backend,
            is_genuine_inference=True,
            model_loaded=self.model_loaded,
            device=self.device,
            precision=self.precision,
            quantization=self.quantization,
            retry_count=retries_used,
            library_versions=self.library_versions,
            error=last_error,
        )

    def count_tokens(self, text: str) -> int:
        """Count true tokens using official BioMistral tokenizer."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def get_peak_gpu_memory_mb(self) -> float:
        """Return peak GPU memory allocated in MB if CUDA is available."""
        if self.cuda_available:
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        return 0.0

    def _format_prompt(self, prompt: str, system_prompt: Optional[str] = None) -> tuple[str, bool]:
        """Format prompt using the model's official Mistral [INST]...[/INST] chat template when available."""
        user_content = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        if getattr(self.tokenizer, "chat_template", None) and hasattr(self.tokenizer, "apply_chat_template"):
            try:
                formatted = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": user_content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return str(formatted), True
            except Exception:
                pass
        return user_content, False

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """
        Execute deterministic inference over input prompt.
        Measures wall-clock latency, true BioMistral token counts, retries, and GPU memory usage.
        """
        full_prompt, used_template = self._format_prompt(prompt, system_prompt)
        prompt_tokens = len(self.tokenizer.encode(full_prompt, add_special_tokens=not used_template))

        if self.backend == "hf_endpoint" and self.client is not None and self.model_loaded:
            return self._call_hosted_endpoint(full_prompt)

        t0 = time.perf_counter()

        if self.model_loaded and self.model is not None and self.is_genuine_inference:
            try:
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=3840,
                    add_special_tokens=not used_template,
                )
                input_ids = inputs["input_ids"].to(self.model.device)
                attention_mask = inputs["attention_mask"].to(self.model.device)
                prompt_tokens = int(input_ids.shape[1])

                with torch.inference_mode():
                    output_ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=(self.temperature > 0.0),
                        temperature=self.temperature if self.temperature > 0.0 else None,
                        top_p=1.0 if self.temperature > 0.0 else None,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )
                new_tokens = output_ids[0][input_ids.shape[1] :]
                generated_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                completion_tokens = len(new_tokens)
                elapsed = time.perf_counter() - t0
                peak_gpu_mb = self.get_peak_gpu_memory_mb()

                return LLMResponse(
                    text=generated_text,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    latency_seconds=elapsed,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    backend=self.backend,
                    is_genuine_inference=True,
                    model_loaded=True,
                    device=str(self.model.device),
                    precision=self.precision,
                    quantization=self.quantization,
                    peak_gpu_memory_mb=peak_gpu_mb,
                    server_latency_seconds=elapsed,
                    library_versions=self.library_versions,
                )
            except Exception as e:
                elapsed = time.perf_counter() - t0
                return LLMResponse(
                    text="",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=0,
                    total_tokens=prompt_tokens,
                    latency_seconds=elapsed,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    backend=self.backend,
                    is_genuine_inference=True,
                    model_loaded=False,
                    device=str(self.device),
                    precision=self.precision,
                    quantization=self.quantization,
                    peak_gpu_memory_mb=self.get_peak_gpu_memory_mb(),
                    library_versions=self.library_versions,
                    error=str(e),
                )
        else:
            if not self.allow_test_mode:
                raise RuntimeError(
                    "Attempted to execute test-mode generation while allow_test_mode=False. "
                    "Genuine model weights or verified hosted endpoint must be loaded for research runs."
                )

            generated_text = self._simulate_test_mode_generation(full_prompt)
            completion_tokens = self.count_tokens(generated_text)
            elapsed = time.perf_counter() - t0

            return LLMResponse(
                text=generated_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                latency_seconds=elapsed,
                model_id=self.model_id,
                model_revision=self.model_revision,
                backend="test_only_mode",
                is_genuine_inference=False,
                model_loaded=False,
                device=self.device,
                precision=self.precision,
                quantization=None,
                peak_gpu_memory_mb=0.0,
                library_versions=self.library_versions,
                error=None,
            )

    def _simulate_test_mode_generation(self, prompt: str) -> str:
        """
        Deterministic, traceable reasoning generator STRICTLY for isolated unit testing.
        Never used during empirical research runs.
        """
        is_final_step = ("Conclude with your final answer" in prompt or "Answer: [" in prompt)

        if not is_final_step:
            return (
                "Based on the biomedical evidence retrieved, the key pathological and physiological factors "
                "point toward specific anatomical relationships and disease mechanisms. "
                "The findings are consistent with progressive tissue alteration under chronic pressure."
            )

        if "Valid answers: (yes) / (no) / (maybe)" in prompt:
            lower_p = prompt.lower()
            if "positive" in lower_p or "demonstrated" in lower_p or "effective" in lower_p or "significantly" in lower_p:
                decision = "yes"
            elif "not" in lower_p or "no difference" in lower_p or "ineffective" in lower_p:
                decision = "no"
            else:
                decision = "maybe"
            return f"Medical evaluation: The clinical evidence provides consistent support.\nAnswer: [{decision}]"

        options = {}
        for opt in ["A", "B", "C", "D"]:
            match = re.search(rf"\({opt}\)\s*(.*?)(?=\([A-D]\)|###|\n\n|$)", prompt, re.DOTALL)
            if match:
                options[opt] = match.group(1).strip()

        evidence_match = re.search(r"### Retrieved Evidence:(.*?)(?=### Prior|### Instructions|$)", prompt, re.DOTALL)
        evidence_text = evidence_match.group(1).lower() if evidence_match else prompt.lower()

        best_opt = "A"
        best_score = -1
        for opt, text in options.items():
            words = [w.lower() for w in re.findall(r"\w+", text) if len(w) > 3]
            score = sum(evidence_text.count(w) for w in words)
            if score > best_score:
                best_score = score
                best_opt = opt

        return (
            f"Synthesizing the anatomical and pathological evidence:\n"
            f"The physiological mechanisms directly support the clinical presentation.\n"
            f"Answer: [{best_opt}]"
        )
