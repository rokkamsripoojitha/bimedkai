"""Build and persist leakage-free shared FAISS vector store using NeuML/biomedbert-base-embeddings."""

import sys
import os
import json
import glob
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.datasets import BiomedicalDatasetLoader
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.build_index")


def _collect_all_eval_ids(processed_dir: str = "data/processed") -> set:
    """Collect all question IDs from persisted pilot and evaluation splits to prevent leakage."""
    eval_ids = set()
    for fp in glob.glob(os.path.join(processed_dir, "*.json")):
        try:
            with open(fp, "r", encoding="utf-8") as f:
                items = json.load(f)
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        eval_ids.add(item["id"])
        except Exception:
            continue
    return eval_ids


def build_shared_index(max_docs: int = 500, device: str = "auto", batch_size: int = 4, output_dir: str = "data/indexes"):
    logger.info("Initializing dataset loader to collect strictly leakage-free biomedical corpus...")
    loader = BiomedicalDatasetLoader()
    eval_ids = _collect_all_eval_ids(loader.processed_dir)
    logger.info(f"Loaded {len(eval_ids)} unique evaluation/pilot IDs to exclude from corpus.")

    # Use MedMCQA TRAIN split (disjoint from validation) and non-evaluation PubMedQA items
    medmcqa_train = loader.load_medmcqa(split="train", max_items=max_docs * 3)
    pubmedqa_all = loader.load_pubmedqa(split="train")

    documents = []
    seen_texts = set()

    for item in medmcqa_train:
        if item["id"] in eval_ids:
            continue
        exp = (item.get("explanation") or "").strip()
        if len(exp) > 40 and exp not in seen_texts:
            seen_texts.add(exp)
            documents.append({
                "id": f"corpus_medtrain_{len(documents)}",
                "text": exp,
                "source": item["id"],
                "subject": item["metadata"].get("subject", ""),
                "split_origin": "medmcqa_train",
            })
            if len(documents) >= int(max_docs * 0.75):
                break

    for item in pubmedqa_all:
        # Exclude any PubMedQA item present in any evaluation/pilot split
        if item["id"] in eval_ids:
            continue
        ctx = (item.get("context") or "").strip()
        if len(ctx) > 40 and ctx not in seen_texts:
            seen_texts.add(ctx)
            documents.append({
                "id": f"corpus_pubnoneval_{len(documents)}",
                "text": ctx,
                "source": item["id"],
                "subject": "PubMed Abstract (Non-Eval)",
                "split_origin": "pubmedqa_disjoint",
            })
            if len(documents) >= max_docs:
                break

    # Backfill remainder from MedMCQA train if disjoint PubMedQA abstracts < 25%
    if len(documents) < max_docs:
        for item in medmcqa_train:
            if item["id"] in eval_ids:
                continue
            exp = (item.get("explanation") or "").strip()
            if len(exp) > 40 and exp not in seen_texts:
                seen_texts.add(exp)
                documents.append({
                    "id": f"corpus_medtrain_{len(documents)}",
                    "text": exp,
                    "source": item["id"],
                    "subject": item["metadata"].get("subject", ""),
                    "split_origin": "medmcqa_train",
                })
                if len(documents) >= max_docs:
                    break

    corpus_sources = {d["source"] for d in documents}
    leakage = corpus_sources & eval_ids
    assert len(leakage) == 0, f"DATA LEAKAGE DETECTED in reference corpus: {len(leakage)} overlapping IDs!"

    logger.info(f"Collected {len(documents)} verified leakage-free corpus documents (0 eval overlaps).")

    target_device = None if device == "auto" else device
    logger.info(f"Loading NeuML/biomedbert-base-embeddings model (target device: {device}, batch_size: {batch_size})...")
    embedder = BiomedicalEmbedder(device=target_device, batch_size=batch_size)

    doc_texts = [d["text"] for d in documents]
    logger.info(f"Embedding {len(doc_texts)} documents with mean pooling and L2 normalization...")
    embeddings = embedder.embed_texts(doc_texts, show_progress=True)

    corpus_fingerprint = BiomedicalEmbedder.compute_corpus_fingerprint(documents)
    logger.info(f"Computed corpus fingerprint (SHA-256): {corpus_fingerprint}")

    logger.info(f"Constructing FAISS IndexFlatIP (dim={embedder.dimension})...")
    vstore = BiomedicalVectorStore(dimension=embedder.dimension)
    vstore.build_index(embeddings=embeddings, documents=documents, corpus_fingerprint=corpus_fingerprint)

    os.makedirs(output_dir, exist_ok=True)
    index_file = os.path.join(output_dir, "faiss_index.bin")
    meta_file = os.path.join(output_dir, "index_metadata.json")
    vstore.save(index_file, meta_file)
    logger.info(f"Leakage-free FAISS index and metadata persisted to {index_file} and {meta_file}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build shared leakage-free FAISS vector store.")
    parser.add_argument("--max-docs", type=int, default=500, help="Maximum reference documents to index.")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto, cuda, or cpu.")
    parser.add_argument("--batch-size", type=int, default=4, help="Embedding batch size (default 4 for CPU RAM safety).")
    parser.add_argument("--output-dir", type=str, default="data/indexes", help="Output directory for index artifacts.")
    args = parser.parse_args()

    build_shared_index(max_docs=args.max_docs, device=args.device, batch_size=args.batch_size, output_dir=args.output_dir)
