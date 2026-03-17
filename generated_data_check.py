#!/usr/bin/env python3
"""
generated_data_check.py — validate that all expected output files exist and
contain the required columns / structure described in README.md.

Checks
------
Processed Data
  - data/processed/internal_kb_watchlist.json   (exists, is valid JSON list)
  - data/processed/transactions.csv             (exists, required columns)

Test Cases
  - data/test_cases/test_cases.csv              (exists, required columns)
  - data/test_cases/test_cases_config.json       (exists, is valid JSON)

Usage
-----
    python generated_data_check.py
    python generated_data_check.py --data-dir path/to/data
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------
_TTY = sys.stdout.isatty()
_GREEN = "\033[32m" if _TTY else ""
_RED = "\033[31m" if _TTY else ""
_CYAN = "\033[36m" if _TTY else ""
_RESET = "\033[0m" if _TTY else ""
PASS = f"{_GREEN}PASS{_RESET}"
FAIL = f"{_RED}FAIL{_RESET}"

# ---------------------------------------------------------------------------
# Expected schemas
# ---------------------------------------------------------------------------

TRANSACTIONS_COLUMNS = [
    "transaction_id",
    "amount",
    "currency",
    "transaction_datetime",
    "sender_name",
    "sender_address",
    "receiver_name",
    "receiver_address",
    "memo",
    "sender_entity_id",
    "receiver_entity_id",
    "memo_entity_ids",
]

TEST_CASES_COLUMNS = [
    "test_case_id",
    "test_case_entity_id",
    "test_case_info_input",
    "test_case_details",
    "expected_kb_watchlist_matches",
    "expected_open_search_results",
    "expected_transaction_matches",
    "expected_transaction_matches_details",
]

KB_WATCHLIST_REQUIRED_KEYS = [
    "entity_id",
    "name",
    "source",
    "description",
]

TEST_CONFIG_REQUIRED_KEYS = [
    "generation_config",
    "test_cases",
]


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def check_file_exists(path: str, label: str) -> Tuple[bool, str]:
    if os.path.isfile(path):
        return True, f"{label} exists"
    return False, f"{label} NOT FOUND at {path}"


def check_json_structure(
    path: str,
    label: str,
    required_keys: Optional[List[str]] = None,
    expect_list: bool = False,
) -> Tuple[bool, str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        return False, f"{label}: invalid JSON — {exc}"

    if expect_list:
        if not isinstance(data, list):
            return False, f"{label}: expected a JSON array, got {type(data).__name__}"
        if len(data) == 0:
            return False, f"{label}: JSON array is empty"
        sample = data[0]
    else:
        sample = data

    if required_keys:
        missing = [k for k in required_keys if k not in sample]
        if missing:
            return False, f"{label}: missing keys {missing}"

    if expect_list:
        return True, f"{label}: valid JSON array with {len(data)} entries"
    return True, f"{label}: valid JSON with expected keys"


def check_csv_columns(
    path: str,
    label: str,
    required_columns: List[str],
) -> Tuple[bool, str]:
    try:
        df = pd.read_csv(path, nrows=5)
    except Exception as exc:
        return False, f"{label}: cannot read CSV — {exc}"

    actual = set(df.columns)
    missing = [c for c in required_columns if c not in actual]
    if missing:
        return False, f"{label}: missing columns {missing}"

    row_count = sum(1 for _ in open(path, encoding="utf-8")) - 1  # subtract header
    return True, f"{label}: {row_count} rows, all {len(required_columns)} required columns present"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_checks(data_dir: str = "data") -> int:
    results: List[Tuple[bool, str]] = []

    processed_dir = os.path.join(data_dir, "processed")
    test_dir = os.path.join(data_dir, "test_cases")

    # ── Processed Data ────────────────────────────────────────────────────

    # internal_kb_watchlist.json
    kb_path = os.path.join(processed_dir, "internal_kb_watchlist.json")
    ok, msg = check_file_exists(kb_path, "internal_kb_watchlist.json")
    results.append((ok, msg))
    if ok:
        ok2, msg2 = check_json_structure(
            kb_path, "internal_kb_watchlist.json",
            required_keys=KB_WATCHLIST_REQUIRED_KEYS,
            expect_list=True,
        )
        results.append((ok2, msg2))

    # transactions.csv
    txn_path = os.path.join(processed_dir, "transactions.csv")
    ok, msg = check_file_exists(txn_path, "transactions.csv")
    results.append((ok, msg))
    if ok:
        ok2, msg2 = check_csv_columns(
            txn_path, "transactions.csv", TRANSACTIONS_COLUMNS,
        )
        results.append((ok2, msg2))

    # ── Test Cases ────────────────────────────────────────────────────────

    # test_cases.csv
    tc_path = os.path.join(test_dir, "test_cases.csv")
    ok, msg = check_file_exists(tc_path, "test_cases.csv")
    results.append((ok, msg))
    if ok:
        ok2, msg2 = check_csv_columns(
            tc_path, "test_cases.csv", TEST_CASES_COLUMNS,
        )
        results.append((ok2, msg2))

    # test_cases_config.json
    cfg_path = os.path.join(test_dir, "test_cases_config.json")
    ok, msg = check_file_exists(cfg_path, "test_cases_config.json")
    results.append((ok, msg))
    if ok:
        ok2, msg2 = check_json_structure(
            cfg_path, "test_cases_config.json",
            required_keys=TEST_CONFIG_REQUIRED_KEYS,
        )
        results.append((ok2, msg2))

    # ── Summary ───────────────────────────────────────────────────────────

    print(f"\n{_CYAN}=== Generated Data Check ==={_RESET}\n")
    n_pass = n_fail = 0
    for ok, msg in results:
        status = PASS if ok else FAIL
        print(f"  [{status}]  {msg}")
        if ok:
            n_pass += 1
        else:
            n_fail += 1

    print(f"\n{_CYAN}Summary:{_RESET}  {n_pass} passed, {n_fail} failed\n")
    return 1 if n_fail else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate generated AML data outputs")
    parser.add_argument("--data-dir", default="data", help="Root data directory")
    args = parser.parse_args()
    sys.exit(run_checks(data_dir=args.data_dir))
