"""Biomedical text embeddings using NeuML/biomedbert-base-embeddings with L2 normalization and CPU caching."""

import os
import hashlib
from typing import List, Dict, Any, Union, Optional
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# Module-level singleton cache to avoid loading duplicate 418 MB BERT weights into limited RAM
_CACHED_EMBEDDER_MODELS: Dict[str, Any] = {}
_CACHED_EMBEDDER_TOKENIZERS: Dict[str, Any] = {}


class BiomedicalEmbedder:
    """
    Embeds biomedical texts using verified NeuML/biomedbert-base-embeddings.
    Applies token-level attention-masked mean pooling and strict L2 normalization.
    Includes singleton model caching and deterministic query-embedding caching for CPU efficiency.
    """

    def __init__(
        self,
        model_id: str = "NeuML/biomedbert-base-embeddings",
        device: Optional[str] = None,
        normalize: bool = True,
        batch_size: Optional[int] = None,
        max_length: int = 384,
        cache_dir: Optional[str] = "data/indexes",
    ):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.normalize = normalize
        self.max_length = max_length
        # Memory-aware default batch size: smaller on CPU to avoid page thrashing on <=8GB RAM hosts
        self.batch_size = batch_size if batch_size is not None else (16 if "cuda" in str(self.device) else 4)
        self.cache_dir = cache_dir
        self._query_cache: Dict[str, np.ndarray] = {}

        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)

        cache_key = f"{self.model_id}::{self.device}"
        if cache_key in _CACHED_EMBEDDER_MODELS and cache_key in _CACHED_EMBEDDER_TOKENIZERS:
            self.tokenizer = _CACHED_EMBEDDER_TOKENIZERS[cache_key]
            self.model = _CACHED_EMBEDDER_MODELS[cache_key]
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModel.from_pretrained(self.model_id).to(self.device)
            self.model.eval()
            _CACHED_EMBEDDER_TOKENIZERS[cache_key] = self.tokenizer
            _CACHED_EMBEDDER_MODELS[cache_key] = self.model

        self.dimension = self.model.config.hidden_size

    def _mean_pooling(self, model_output: Any, attention_mask: torch.Tensor) -> torch.Tensor:
        """Perform mean pooling over token embeddings taking attention mask into account."""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def embed_texts(self, texts: Union[str, List[str]], show_progress: bool = False) -> np.ndarray:
        """
        Generate L2-normalized embeddings for input texts.
        Returns numpy array of shape (N, dimension). Validates finiteness (no NaN/Inf).
        """
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        all_embeddings = []
        total = len(texts)
        for i in range(0, total, self.batch_size):
            batch_texts = texts[i : i + self.batch_size]
            encoded_input = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.inference_mode():
                model_output = self.model(**encoded_input)
                sentence_embeddings = self._mean_pooling(model_output, encoded_input["attention_mask"])

                if self.normalize:
                    sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)

                batch_arr = sentence_embeddings.cpu().numpy().astype(np.float32)
                if not np.isfinite(batch_arr).all():
                    raise ValueError("Non-finite values (NaN/Inf) detected in generated embeddings.")

                all_embeddings.append(batch_arr)

            if show_progress and ((i // self.batch_size) % 20 == 0 or i + self.batch_size >= total):
                print(f"  Embedded {min(i + self.batch_size, total)}/{total} documents...", flush=True)

        return np.concatenate(all_embeddings, axis=0)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed single query string with deterministic in-memory caching and return 1D float32 array."""
        if query in self._query_cache:
            return self._query_cache[query]
        vec = self.embed_texts([query])[0]
        if len(self._query_cache) < 4096:
            self._query_cache[query] = vec
        return vec

    @staticmethod
    def compute_corpus_fingerprint(documents: List[Dict[str, Any]]) -> str:
        """Compute deterministic SHA-256 fingerprint for a list of corpus documents."""
        hasher = hashlib.sha256()
        for doc in sorted(documents, key=lambda d: str(d.get("id", ""))):
            doc_str = f"{doc.get('id', '')}|{doc.get('text', '')}"
            hasher.update(doc_str.encode("utf-8"))
        return hasher.hexdigest()

    def get_metadata(self) -> Dict[str, Any]:
        """Return model and preprocessing metadata."""
        return {
            "model_id": self.model_id,
            "dimension": self.dimension,
            "device": str(self.device),
            "normalize": self.normalize,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "pooling": "mean_pooling",
        }
