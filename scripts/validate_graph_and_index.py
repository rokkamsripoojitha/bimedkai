"""Knowledge Graph, Hypergraph, FAISS Vector Store, Embedding & Leakage Integrity Audit."""

import sys
import os
import json
import glob
import argparse
import time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.knowledge_graph import BiomedicalKnowledgeGraph
from src.shared.vector_store import BiomedicalVectorStore
from src.shared.embeddings import BiomedicalEmbedder
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.validate_artifacts")


def validate_artifacts(
    kg_path: str = "data/graph/biomed_kg.json",
    index_path: str = "data/indexes/faiss_index.bin",
    meta_path: str = "data/indexes/index_metadata.json",
    processed_dir: str = "data/processed",
    test_retrieval: bool = True,
) -> int:
    print("=" * 75)
    print("       BIOMEDICAL KG, HYPERGRAPH & VECTOR STORE VALIDATION AUDIT")
    print("=" * 75)

    errors = []

    # 1. Knowledge Graph & Hypergraph Validation
    print(f"\n[1] Auditing Knowledge Graph at: {kg_path}")
    if not os.path.exists(kg_path):
        print(f"    [FAIL] KG file does not exist at {kg_path}!")
        errors.append("Missing KG file")
    else:
        try:
            t0 = time.perf_counter()
            kg = BiomedicalKnowledgeGraph(kg_path=kg_path)
            load_time = time.perf_counter() - t0

            num_nodes = kg.graph.number_of_nodes()
            num_edges = kg.graph.number_of_edges()
            num_hyperedges = len(kg.hyperedges)
            num_indexed_names = kg._indexed_names_count

            print(f"    [OK] KG Loaded in {load_time:.2f}s")
            print(f"         Total Graph Nodes       : {num_nodes}")
            print(f"         Total Graph Edges       : {num_edges}")
            print(f"         Total Hyperedges        : {num_hyperedges}")
            print(f"         Indexed Names & Aliases : {num_indexed_names}")

            if num_nodes == 0 or num_edges == 0:
                errors.append("Empty graph (0 nodes or 0 edges)")

            test_query = "A 65-year-old male with benign prostatic hyperplasia presents with hydronephrosis."
            t_lookup = time.perf_counter()
            seeds = kg.extract_seed_entities(test_query)
            lookup_latency = time.perf_counter() - t_lookup

            print(f"         Lookup Test Latency     : {lookup_latency*1000:.2f} ms")
            print(f"         Extracted Seeds         : {seeds}")

            for s in seeds:
                if not kg.graph.has_node(s):
                    errors.append(f"Seed entity '{s}' does not exist in graph nodes!")

            if seeds:
                trav = kg.traverse_subgraph(seeds, depth=2, max_neighbors=4)
                exp = kg.expand_hypergraph(seeds, depth=1)
                print(f"         Subgraph Traversal (d=2): {len(trav['visited_nodes'])} nodes, {len(trav['visited_edges'])} edges")
                print(f"         Hyperedge Expansion (d=1): {len(exp['hyperedges'])} hyperedges, {len(exp['total_entities_covered'])} entities")

        except Exception as e:
            print(f"    [FAIL] Exception during KG audit: {e}")
            errors.append(str(e))

    # 2. Vector Store & Leakage Validation
    print(f"\n[2] Auditing FAISS Vector Store at: {index_path}")
    vstore = None
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        print(f"    [FAIL] Index binary or metadata file missing: {index_path}, {meta_path}")
        errors.append("Missing FAISS index or metadata")
    else:
        try:
            t0 = time.perf_counter()
            vstore = BiomedicalVectorStore(index_path=index_path, metadata_path=meta_path)
            vstore.load(index_path, meta_path)
            load_time = time.perf_counter() - t0

            total_docs = len(vstore.documents)
            ntotal = vstore.index.ntotal if vstore.index else 0
            fingerprint = vstore.corpus_fingerprint

            print(f"    [OK] Index Loaded in {load_time:.2f}s")
            print(f"         FAISS Index ntotal      : {ntotal}")
            print(f"         Metadata Documents      : {total_docs}")
            print(f"         Corpus Fingerprint      : {fingerprint}")

            if ntotal != total_docs:
                errors.append(f"Index mismatch: {ntotal} vectors vs {total_docs} document records")
            if ntotal == 0:
                errors.append("FAISS index contains 0 vectors")
            if not fingerprint:
                errors.append("Missing SHA-256 corpus fingerprint in metadata")

            # Data leakage check against all persisted splits
            eval_ids = set()
            for fp in glob.glob(os.path.join(processed_dir, "*.json")):
                with open(fp, "r", encoding="utf-8") as f:
                    for item in json.load(f):
                        if isinstance(item, dict) and item.get("id"):
                            eval_ids.add(item["id"])
            corpus_sources = {d.get("source") for d in vstore.documents if d.get("source")}
            leakage = corpus_sources & eval_ids
            print(f"         Eval/Pilot Overlap      : {len(leakage)} (against {len(eval_ids)} split IDs)")
            if leakage:
                errors.append(f"Leakage detected: {len(leakage)} evaluation IDs inside FAISS corpus!")

        except Exception as e:
            print(f"    [FAIL] Exception during Vector Store audit: {e}")
            errors.append(str(e))

    # 3. Real Embedding + Retrieval End-to-End Verification
    if test_retrieval and vstore is not None and not errors:
        print("\n[3] Verifying Real Biomedical Embeddings + FAISS Search:")
        try:
            embedder = BiomedicalEmbedder(device=None)
            q_vec = embedder.embed_query("What pathological changes occur in chronic urinary tract obstruction?")
            norm = float(np.linalg.norm(q_vec))
            hits = vstore.search(q_vec, top_k=3)
            print(f"    [OK] Embedder: {embedder.model_id} (dim={embedder.dimension}, norm={norm:.6f})")
            print(f"         Retrieved {len(hits)} hits; top-1 score={hits[0]['score']:.4f}, source={hits[0].get('source')}")
            if len(hits) == 0 or not hits[0].get("text"):
                errors.append("FAISS retrieval returned empty results.")
        except Exception as e:
            print(f"    [FAIL] Embedding/retrieval verification failed: {e}")
            errors.append(str(e))

    print("\n" + "=" * 75)
    if not errors:
        print("AUDIT STATUS: ALL ARTIFACTS VERIFIED AND VALID (ZERO LEAKAGE)")
        print("=" * 75)
        return 0
    else:
        print(f"AUDIT STATUS: FAILED ({len(errors)} issues identified)")
        for err in errors:
            print(f"  - {err}")
        print("=" * 75)
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate KG, Hypergraph, Embeddings, and Vector Store artifacts.")
    parser.add_argument("--kg-path", type=str, default="data/graph/biomed_kg.json", help="Path to KG JSON")
    parser.add_argument("--index-path", type=str, default="data/indexes/faiss_index.bin", help="Path to FAISS index")
    parser.add_argument("--metadata-path", type=str, default="data/indexes/index_metadata.json", help="Path to metadata JSON")
    parser.add_argument("--skip-retrieval", action="store_true", help="Skip loading embedder for live search check")
    args = parser.parse_args()

    sys.exit(validate_artifacts(args.kg_path, args.index_path, args.metadata_path, test_retrieval=not args.skip_retrieval))
