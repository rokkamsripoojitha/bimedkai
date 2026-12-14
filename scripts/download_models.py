"""Pre-download and cache pretrained model weights for BioMistral-7B and NeuML/biomedbert-base-embeddings."""

import sys
import os
import argparse
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM


def download_models(download_llm: bool = True, download_embeddings: bool = True, token: str = None):
    print("=" * 75)
    print("       BIOMEDICAL AI: MODEL DOWNLOAD & CACHING SCRIPT")
    print("=" * 75)

    hf_token = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    if download_embeddings:
        emb_id = "NeuML/biomedbert-base-embeddings"
        print(f"\n[1] Downloading Embedding Model: {emb_id}...")
        try:
            tok = AutoTokenizer.from_pretrained(emb_id, token=hf_token)
            mod = AutoModel.from_pretrained(emb_id, token=hf_token)
            print(f"    [OK] Successfully downloaded and cached {emb_id}")
            print(f"         Hidden size: {mod.config.hidden_size}, Vocab size: {tok.vocab_size}")
        except Exception as e:
            print(f"    [ERROR] Failed to download {emb_id}: {e}")

    if download_llm:
        llm_id = "BioMistral/BioMistral-7B"
        print(f"\n[2] Downloading LLM Checkpoint: {llm_id}...")
        print("    Note: BioMistral-7B weights are ~14.5 GB in FP16. This may take several minutes.")
        try:
            tok = AutoTokenizer.from_pretrained(llm_id, token=hf_token)
            print(f"    [OK] Tokenizer cached (Vocab size: {tok.vocab_size})")
            print("    Downloading model weights...")
            mod = AutoModelForCausalLM.from_pretrained(
                llm_id,
                token=hf_token,
                low_cpu_mem_usage=True,
            )
            print(f"    [OK] Successfully downloaded and cached {llm_id}")
        except Exception as e:
            print(f"    [ERROR] Failed to download {llm_id}: {e}")
            print("    Remediation:")
            print("      - Check internet connectivity.")
            print("      - If access is restricted, export HF_TOKEN=\"your_huggingface_token\".")

    print("\n" + "=" * 75)
    print("MODEL CACHING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and cache model checkpoints.")
    parser.add_argument("--llm-only", action="store_true", help="Download only BioMistral-7B")
    parser.add_argument("--embeddings-only", action="store_true", help="Download only embedding model")
    parser.add_argument("--token", type=str, default=None, help="HuggingFace API token")
    args = parser.parse_args()

    dl_llm = not args.embeddings_only
    dl_emb = not args.llm_only

    download_models(download_llm=dl_llm, download_embeddings=dl_emb, token=args.token)
