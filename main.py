#!/usr/bin/env python3
"""
AML Agent Evaluation Data — end-to-end generation pipeline.

Orchestrates:
  1. Build the internal knowledge-base / watchlist  (internal_kb_watchlist.json)
  2. Build test cases from KYC source + watchlist   (test_cases.csv, test_cases_config.json)
  3. Generate synthetic wire transactions           (transactions.csv)
  4. Finalise test cases with transaction matches

Usage
-----
    python main.py
    python main.py --config path/to/config.yaml
    python main.py --skip-gemini          # run without Gemini (uses fallback extraction)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings

# Suppress Vertex AI SDK deprecation warning
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=".*This feature is deprecated as of June 24, 2025.*",
)

import yaml

from src.build_kb_watchlist import build_kb_watchlist
from src.build_test_cases import build_test_cases, finalize_test_cases, write_test_cases
from src.generate_transactions import generate_transactions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not cfg:
        raise ValueError(f"Empty or invalid config: {path}")
    return cfg


def main(config_path: str = "config.yaml", skip_gemini: bool = False) -> None:
    cfg = _load_config(config_path)
    logger.info("Config loaded from %s", config_path)

    # --- optional Gemini client ---
    gemini = None
    if not skip_gemini:
        try:
            from src.gemini_client import GeminiClient
            gemini = GeminiClient(config_path)
            logger.info("Gemini client initialised.")
        except Exception as exc:
            logger.warning("Could not initialise Gemini client (%s). "
                           "Falling back to non-Gemini mode.", exc)

    # ── Step 1: Knowledge-base watchlist ──────────────────────────────────
    logger.info("═" * 60)
    logger.info("STEP 1 — Building internal KB watchlist")
    kb_path = build_kb_watchlist(cfg)
    with open(kb_path, "r", encoding="utf-8") as fh:
        kb_entities = json.load(fh)
    logger.info("KB contains %d entities.", len(kb_entities))

    # ── Step 2: Build test cases (phase 1) ────────────────────────────────
    logger.info("═" * 60)
    logger.info("STEP 2 — Building test cases")
    test_cases, test_config, entity_pool = build_test_cases(cfg, kb_entities, gemini)
    logger.info("Created %d test cases.", len(test_cases))

    # ── Step 3: Generate transactions ─────────────────────────────────────
    logger.info("═" * 60)
    logger.info("STEP 3 — Generating synthetic transactions")
    txn_path, entity_txn_map, variation_log = generate_transactions(
        cfg, entity_pool, kb_entities, gemini
    )

    # ── Step 4: Finalise test cases with transaction links ────────────────
    logger.info("═" * 60)
    logger.info("STEP 4 — Finalising test cases with transaction matches")
    finalize_test_cases(test_cases, entity_txn_map)
    csv_path, json_path = write_test_cases(test_cases, test_config, cfg)

    # ── Summary ─────────────────────────────────────────────────────
    processing_dir = os.path.join(cfg["paths"]["data_dir"], "processing")
    logger.info("═" * 60)
    logger.info("Pipeline complete.")
    logger.info("  KB watchlist      : %s", kb_path)
    logger.info("  Transactions      : %s", txn_path)
    logger.info("  Test cases CSV    : %s", csv_path)
    logger.info("  Test config       : %s", json_path)
    logger.info("  Entity registry   : %s", os.path.join(processing_dir, "entity_registry.json"))
    logger.info("  Variation log     : %s", os.path.join(processing_dir, "variation_log.json"))
    logger.info(
        "  Variations: %d total (%d Gemini, %d code-fallback)",
        len(variation_log),
        sum(1 for v in variation_log if v.get("source") == "gemini"),
        sum(1 for v in variation_log if v.get("source") == "code_fallback"),
    )

    # ── Token usage & cost summary ────────────────────────────────────────
    if gemini is not None:
        tracker = gemini.tracker
        if tracker.total_tokens > 0:
            logger.info("═" * 60)
            logger.info("Gemini token usage & estimated cost (GCP Vertex AI, USD/1M tokens)")
            logger.info("  %-35s  %10s  %10s  %10s  %10s",
                        "Model", "Input tok", "Output tok", "Total tok", "Cost USD")
            logger.info("  %s", "-" * 80)
            for model, stats in tracker.breakdown().items():
                logger.info("  %-35s  %10s  %10s  %10s  %10s",
                            model,
                            f"{stats['input_tokens']:,}",
                            f"{stats['output_tokens']:,}",
                            f"{stats['total_tokens']:,}",
                            f"${stats['total_cost_usd']:.4f}")
            logger.info("  %s", "-" * 80)
            logger.info("  %-35s  %10s  %10s  %10s  %10s",
                        "TOTAL",
                        f"{tracker.total_input:,}",
                        f"{tracker.total_output:,}",
                        f"{tracker.total_tokens:,}",
                        f"${tracker.estimated_cost_usd():.4f}")
        else:
            logger.info("  (No Gemini API calls recorded.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AML Agent Evaluation Data pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config YAML")
    parser.add_argument("--skip-gemini", action="store_true",
                        help="Skip Gemini API calls (use fallback extraction)")
    args = parser.parse_args()
    main(config_path=args.config, skip_gemini=args.skip_gemini)
