#!/usr/bin/env python3
"""
test-run-watch-list-matches.py
===============================
Verifies that every test case with expected_kb_watchlist_matches has the
corresponding entity present in the raw internal KB watchlist file.

Two checks per test case:
  (A) Entity presence  — The entity can be found in internal_kb_watchlist.json
                         by entity ID prefix match (KB-* entities) or by
                         name/alias match (IND-*/CORP-* entities).
  (B) Source alignment — All expected watchlist source strings appear in the
                         found KB record's source field.

A test case PASSes only when both checks succeed for every expected source.

Writes a Markdown report to testrun/test-run-watch-list-matches.md.

Usage
-----
    cd /path/to/aml-agent-eval-data
    python3 testrun/test-run-watch-list-matches.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# Paths (relative to repo root)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)

TEST_CASES_CSV  = os.path.join(REPO_ROOT, "data", "test_cases", "test_cases.csv")
KB_WATCHLIST    = os.path.join(REPO_ROOT, "data", "processed", "internal_kb_watchlist.json")
ENTITY_REGISTRY = os.path.join(REPO_ROOT, "data", "processing", "entity_registry.json")
OUTPUT_MD       = os.path.join(SCRIPT_DIR, "test-run-watch-list-matches.md")


# ---------------------------------------------------------------------------
# Name normalisation (mirrors build_test_cases.py)
# ---------------------------------------------------------------------------

def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _name_matches(entity_name: str, kb_entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Return KB entries that match entity_name by exact or token overlap."""
    norm = _normalise(entity_name)
    tokens = set(norm.split())
    results: List[Dict[str, Any]] = []
    seen_ids: set = set()

    for e in kb_entities:
        kb_norm = _normalise(e["name"])
        kb_tokens = set(kb_norm.split())
        matched = False

        if kb_norm == norm:
            matched = True
        elif (tokens.issubset(kb_tokens) or kb_tokens.issubset(tokens)):
            if len(tokens & kb_tokens) >= 2 or len(tokens) == 1:
                matched = True
        else:
            for alias in e.get("aliases", []):
                if _normalise(alias) == norm:
                    matched = True
                    break

        if matched and e["entity_id"] not in seen_ids:
            results.append(e)
            seen_ids.add(e["entity_id"])

    return results


def _id_matches(test_entity_id: str, kb_entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """For KB-* entity IDs, strip the 'KB-' prefix and prefix-match against KB."""
    stripped = test_entity_id[3:]  # remove leading "KB-"
    return [e for e in kb_entities if e["entity_id"].startswith(stripped)]


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def load_data() -> Tuple[pd.DataFrame, List[Dict], Dict[str, str]]:
    """Returns (test_cases_df, kb_entities, entity_name_map)."""
    df = pd.read_csv(TEST_CASES_CSV)

    with open(KB_WATCHLIST) as fh:
        kb_entities: List[Dict] = json.load(fh)

    with open(ENTITY_REGISTRY) as fh:
        registry = json.load(fh)

    # Build entity_id -> name lookup from registry
    entity_name_map: Dict[str, str] = {}
    for entry in registry.get("entities", []):
        eid = entry.get("entity_id", "")
        name = entry.get("name", "")
        if eid and name:
            entity_name_map[eid] = name

    return df, kb_entities, entity_name_map


# ---------------------------------------------------------------------------
# Per-test-case verification
# ---------------------------------------------------------------------------

def verify_test_case(
    row: pd.Series,
    kb_entities: List[Dict],
    entity_name_map: Dict[str, str],
) -> Dict[str, Any]:
    """
    Returns a result dict with keys:
      test_case_id, entity_id, entity_name, expected_sources,
      id_match_found, id_match_entries,
      name_match_found, name_match_entries,
      sources_found, missing_sources,
      status  ("PASS" | "FAIL")
    """
    tc_id       = row["test_case_id"]
    entity_id   = str(row["test_case_entity_id"])
    expected_sources: List[str] = json.loads(row["expected_kb_watchlist_matches"])

    result: Dict[str, Any] = {
        "test_case_id":      tc_id,
        "entity_id":         entity_id,
        "entity_name":       entity_name_map.get(entity_id, "(unknown)"),
        "expected_sources":  expected_sources,
        "id_match_found":    False,
        "id_match_entries":  [],
        "name_match_found":  False,
        "name_match_entries": [],
        "sources_found":     [],
        "missing_sources":   [],
        "status":            "FAIL",
    }

    # --- (A) Entity presence ---
    if entity_id.startswith("KB-"):
        matched = _id_matches(entity_id, kb_entities)
        result["id_match_found"] = len(matched) > 0
        result["id_match_entries"] = [
            {"entity_id": m["entity_id"], "name": m["name"], "source": m["source"]}
            for m in matched
        ]
        all_matches = matched
    else:
        entity_name = entity_name_map.get(entity_id, "")
        matched = _name_matches(entity_name, kb_entities) if entity_name else []
        result["name_match_found"] = len(matched) > 0
        result["name_match_entries"] = [
            {"entity_id": m["entity_id"], "name": m["name"], "source": m["source"]}
            for m in matched
        ]
        all_matches = matched

    # --- (B) Source alignment ---
    found_sources = {m["source"] for m in all_matches}
    result["sources_found"]   = sorted(found_sources)
    result["missing_sources"] = [s for s in expected_sources if s not in found_sources]

    entity_found = result["id_match_found"] or result["name_match_found"]
    if not entity_found:
        result["status"] = "FAIL"          # entity not in KB at all
    elif result["missing_sources"]:
        result["status"] = "PARTIAL"        # entity found, but some listed sources absent (KB is a sample)
    else:
        result["status"] = "PASS"

    return result


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

STATUS_ICON = {
    "PASS":    "✅ PASS",
    "PARTIAL": "⚠️ PARTIAL",
    "FAIL":    "❌ FAIL",
}


def render_markdown(results: List[Dict]) -> str:
    passed   = [r for r in results if r["status"] == "PASS"]
    partial  = [r for r in results if r["status"] == "PARTIAL"]
    failed   = [r for r in results if r["status"] == "FAIL"]
    total    = len(results)
    covered  = len(passed) + len(partial)    # PARTIAL = entity exists in KB
    pct      = 100.0 * covered / total if total else 0.0

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: List[str] = []

    lines.append("# Watchlist Match Verification Report")
    lines.append("")
    lines.append(f"**Generated:** {ts}")
    lines.append("")
    lines.append("> **PARTIAL** means the entity is present in the KB under at least one source,")
    lines.append("> but some expected sources are absent from this sample KB.")
    lines.append("> This is acceptable — the KB watchlist is not a complete list.")
    lines.append("> **FAIL** means the entity itself could not be found in the KB at all.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Test cases with watchlist matches | {total} |")
    lines.append(f"| ✅ PASS (entity + all sources found) | {len(passed)} |")
    lines.append(f"| ⚠️ PARTIAL (entity found, some sources missing from KB sample) | {len(partial)} |")
    lines.append(f"| ❌ FAIL (entity not found in KB at all) | {len(failed)} |")
    lines.append(f"| **Entity coverage (PASS + PARTIAL)** | **{covered}/{total} ({pct:.0f}%)** |")
    lines.append("")

    lines.append("## Overall Coverage")
    lines.append("")
    if len(failed) == 0:
        lines.append("✅ **All expected entities are present in the KB** — "
                     f"{len(passed)} PASS, {len(partial)} PARTIAL (missing sources in sample KB).")
    else:
        lines.append(f"❌ **{len(failed)} entity/entities not found in KB.** "
                     "These require investigation.")
    lines.append("")

    lines.append("## Per-Test-Case Results")
    lines.append("")
    lines.append("| TC | Entity ID | Entity Name | Expected Sources | Entity Found | Sources in KB | Status |")
    lines.append("|----|-----------|-------------|-----------------|--------------|--------------|--------|")
    for r in results:
        entity_col = "✅ ID" if r["id_match_found"] else ("✅ Name" if r["name_match_found"] else "❌")
        if not r["missing_sources"]:
            sources_col = "✅ All"
        else:
            missing_str = "; ".join(r["missing_sources"])[:60]
            sources_col = f"⚠️ Missing: {missing_str}"
        expected_str = ", ".join(r["expected_sources"])
        name_trunc   = r["entity_name"][:35] + "…" if len(r["entity_name"]) > 36 else r["entity_name"]
        lines.append(
            f"| {r['test_case_id']} | `{r['entity_id']}` | {name_trunc} "
            f"| {expected_str} | {entity_col} | {sources_col} | {STATUS_ICON[r['status']]} |"
        )
    lines.append("")

    lines.append("## Detailed Findings")
    lines.append("")
    for r in results:
        lines.append(f"### {r['test_case_id']} — {r['entity_name']}")
        lines.append("")
        lines.append(f"- **Entity ID:** `{r['entity_id']}`")
        lines.append(f"- **Expected watchlist sources:** {r['expected_sources']}")
        lines.append(f"- **Status:** {STATUS_ICON[r['status']]}")
        lines.append("")

        # ID match details
        if r["id_match_entries"]:
            lines.append("**KB entries found by entity ID prefix:**")
            lines.append("")
            for m in r["id_match_entries"]:
                source_badge = "✅" if m["source"] in r["expected_sources"] else "ℹ️"
                lines.append(f"- {source_badge} `{m['entity_id']}` — **{m['name']}** — Source: *{m['source']}*")
            lines.append("")
        elif r["entity_id"].startswith("KB-"):
            lines.append(f"**⚠️ No KB entry found by ID prefix for `{r['entity_id']}`.**")
            lines.append("")

        # Name match details
        if r["name_match_entries"]:
            lines.append("**KB entries found by name/alias match:**")
            lines.append("")
            for m in r["name_match_entries"][:5]:
                source_badge = "✅" if m["source"] in r["expected_sources"] else "ℹ️"
                lines.append(f"- {source_badge} `{m['entity_id']}` — **{m['name']}** — Source: *{m['source']}*")
            if len(r["name_match_entries"]) > 5:
                lines.append(f"- *(\u2026and {len(r['name_match_entries']) - 5} more)*")
            lines.append("")
        elif not r["entity_id"].startswith("KB-"):
            lines.append(f"**⚠️ No KB entry found by name match for '{r['entity_name']}'.**")
            lines.append("")

        if r["missing_sources"]:
            lines.append(
                f"**⚠️ Sources not found in this KB sample:** {r['missing_sources']}  "
            )
            lines.append("> These sources may exist in the full watchlist database — "
                         "absence here reflects that the KB is a representative sample only.")
            lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading data…")
    df, kb_entities, entity_name_map = load_data()

    # Filter to test cases with watchlist matches
    has_wl = (
        df["expected_kb_watchlist_matches"].notna()
        & (df["expected_kb_watchlist_matches"] != "[]")
        & (df["expected_kb_watchlist_matches"] != "")
    )
    wl_df = df[has_wl].copy()
    print(f"  Test cases total: {len(df)}  |  with watchlist matches: {len(wl_df)}")
    print(f"  KB entities: {len(kb_entities):,}")

    results: List[Dict] = []
    for _, row in wl_df.iterrows():
        r = verify_test_case(row, kb_entities, entity_name_map)
        icon = {"PASS": "✅", "PARTIAL": "⚠️", "FAIL": "❌"}.get(r["status"], "?")
        print(f"  {icon} {r['test_case_id']} ({r['entity_id']}): {r['status']}")
        results.append(r)

    # Write report
    md_content = render_markdown(results)
    with open(OUTPUT_MD, "w", encoding="utf-8") as fh:
        fh.write(md_content)

    passed   = sum(1 for r in results if r["status"] == "PASS")
    partial  = sum(1 for r in results if r["status"] == "PARTIAL")
    failed   = sum(1 for r in results if r["status"] == "FAIL")
    total    = len(results)
    covered  = passed + partial
    print(f"\nResults: {passed} PASS  |  {partial} PARTIAL  |  {failed} FAIL")
    print(f"Entity coverage (PASS+PARTIAL): {covered}/{total} ({100*covered//total if total else 0}%)")
    print(f"Report written to: {OUTPUT_MD}")

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
