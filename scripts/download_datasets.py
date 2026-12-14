"""Download, inspect, and prepare leakage-free deterministic evaluation splits for MedMCQA and PubMedQA."""

import sys
import os
import argparse
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.shared.datasets import BiomedicalDatasetLoader
from src.shared.logging_utils import setup_logger

logger = setup_logger("biomedkai.download")


def download_and_prepare_datasets(
    seeds=[42, 123, 999],
    sample_size=300,
    pilot_size=20,
    pilot_seed=100,
    force_regenerate=False,
):
    loader = BiomedicalDatasetLoader()

    logger.info("Loading full MedMCQA validation dataset...")
    medmcqa_full = loader.load_medmcqa(split="validation")
    logger.info(f"Loaded {len(medmcqa_full)} valid MedMCQA samples.")

    logger.info("Loading full PubMedQA labeled dataset...")
    pubmedqa_full = loader.load_pubmedqa(split="train")
    logger.info(f"Loaded {len(pubmedqa_full)} valid PubMedQA samples.")

    # Generate distinct pilot splits using dedicated pilot_seed so pilot does not contaminate eval seeds
    logger.info(f"Generating distinct pilot splits (N={pilot_size}, seed={pilot_seed})...")
    pilot_med = loader.get_sample("medmcqa", sample_size=pilot_size, seed=pilot_seed, force_regenerate=force_regenerate)
    pilot_pub = loader.get_sample("pubmedqa", sample_size=pilot_size, seed=pilot_seed, force_regenerate=force_regenerate)
    pilot_ids_med = {x["id"] for x in pilot_med}
    pilot_ids_pub = {x["id"] for x in pilot_pub}
    logger.info(f"Pilot samples ready: MedMCQA={len(pilot_med)}, PubMedQA={len(pilot_pub)}")

    # Generate evaluation splits excluding pilot IDs to guarantee zero pilot/eval contamination
    for seed in seeds:
        logger.info(f"Generating evaluation splits for seed={seed} (target N={sample_size})...")
        s_med = loader.get_sample(
            "medmcqa", sample_size=sample_size, seed=seed, exclude_ids=pilot_ids_med, force_regenerate=force_regenerate
        )
        s_pub = loader.get_sample(
            "pubmedqa", sample_size=sample_size, seed=seed, exclude_ids=pilot_ids_pub, force_regenerate=force_regenerate
        )
        assert not (pilot_ids_med & {x["id"] for x in s_med}), "Pilot-Eval overlap detected in MedMCQA!"
        assert not (pilot_ids_pub & {x["id"] for x in s_pub}), "Pilot-Eval overlap detected in PubMedQA!"
        logger.info(f"Seed {seed}: MedMCQA={len(s_med)} items, PubMedQA={len(s_pub)} items (0 pilot overlap).")

    logger.info("Dataset preparation complete! All sample splits persisted to data/processed/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare deterministic, leakage-free MedMCQA and PubMedQA splits.")
    parser.add_argument("--sample-size", type=int, default=300, help="Questions per dataset per seed.")
    parser.add_argument("--pilot-size", type=int, default=20, help="Pilot questions per dataset.")
    parser.add_argument("--pilot-seed", type=int, default=100, help="Dedicated pilot seed.")
    parser.add_argument("--force", action="store_true", help="Regenerate cached split JSON files.")
    args = parser.parse_args()

    download_and_prepare_datasets(
        sample_size=args.sample_size,
        pilot_size=args.pilot_size,
        pilot_seed=args.pilot_seed,
        force_regenerate=args.force,
    )
