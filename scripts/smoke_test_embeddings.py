"""Biomedical embeddings smoke-test script using NeuML/biomedbert-base-embeddings."""

import sys
import os
import argparse
import time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.embeddings import BiomedicalEmbedder
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.smoke_test_embeddings")


def run_embedding_smoke_test(device: str = "auto") -> int:
    print("=" * 75)
    print("    NEUML/BIOMEDBERT-BASE-EMBEDDINGS GENUINE INFERENCE SMOKE TEST")
    print("=" * 75)

    target_dev = None if device == "auto" else device
    print(f"Loading pretrained NeuML/biomedbert-base-embeddings (target device: {device})...")

    t0 = time.perf_counter()
    try:
        embedder = BiomedicalEmbedder(device=target_dev)
    except Exception as e:
        print(f"\n[ERROR] Failed to load embedding model: {e}")
        return 1

    load_time = time.perf_counter() - t0
    print(f"[OK] Model successfully loaded in {load_time:.2f}s onto device: {embedder.device}")
    print(f"     Embedding Dimension: {embedder.dimension}")
    print(f"     L2 Normalization   : {embedder.normalize}")

    # Test texts
    query = "What is the primary mechanism of renal atrophy in obstructive uropathy?"
    doc_match = "Chronic intrapelvic pressure elevation in obstructive uropathy leads to progressive renal tubular atrophy and parenchymal loss."
    doc_unrelated = "Cardiac troponin I is a highly specific circulating biomarker for acute myocardial infarction."

    print("\nComputing embeddings for test query and 2 reference passages...")
    t_start = time.perf_counter()
    embs = embedder.embed_texts([query, doc_match, doc_unrelated])
    embed_elapsed = time.perf_counter() - t_start

    print(f"Embedding Shape    : {embs.shape} (Expected: (3, {embedder.dimension}))")
    print(f"Embedding Dtype    : {embs.dtype}")
    print(f"Inference Latency  : {embed_elapsed:.3f}s for 3 passages ({embed_elapsed/3*1000:.1f} ms/passage)")

    # Assertions
    assert embs.shape == (3, embedder.dimension), f"Shape mismatch: {embs.shape}"
    assert np.isfinite(embs).all(), "Non-finite values (NaN/Inf) found in embeddings!"

    # Normalization check
    norms = np.linalg.norm(embs, axis=1)
    print(f"L2 Norms           : [{norms[0]:.6f}, {norms[1]:.6f}, {norms[2]:.6f}] (Expected ~ 1.000000)")
    assert np.allclose(norms, 1.0, atol=1e-3), "L2 normalization check failed!"

    # Cosine Similarity Check via Inner Product
    cos_match = float(np.dot(embs[0], embs[1]))
    cos_unrelated = float(np.dot(embs[0], embs[2]))

    print(f"\nSimilarity Scores:")
    print(f"  Query vs Relevant Passage   : {cos_match:.4f}")
    print(f"  Query vs Unrelated Passage  : {cos_unrelated:.4f}")

    assert cos_match > cos_unrelated, f"Semantic discrimination failure: {cos_match} <= {cos_unrelated}"
    assert cos_match > 0.4, f"Semantic alignment lower than expected: {cos_match}"

    print("\n" + "=" * 75)
    print("EMBEDDING SMOKE TEST STATUS: PASSED (Genuine biomedical embeddings verified)")
    print("=" * 75)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smoke test NeuML/biomedbert-base-embeddings.")
    parser.add_argument("--device", type=str, default="auto", help="Execution device: auto, cuda, or cpu.")
    args = parser.parse_args()

    exit_code = run_embedding_smoke_test(device=args.device)
    sys.exit(exit_code)
