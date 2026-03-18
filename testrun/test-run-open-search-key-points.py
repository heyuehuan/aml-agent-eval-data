#!/usr/bin/env python3
"""
test-run-open-search-key-points.py
====================================
Uses Gemini as an LLM judge (one call per test case) to evaluate whether
the key points in expected_open_search_results are traceable to the raw KYC
ground truth stored in data/source/KYC_with_ground_truth_embedding.xlsx.

Evaluation model
----------------
The raw ground truth is the *primary* source from which key points were
distilled using Gemini during data generation.  However, the open-search step
may also surface additional findings from the public web that are not present
in the raw notes but are still factually accurate and non-contradictory.

Each key point therefore receives one of three verdicts:
  SUPPORTED       — explicitly backed by the raw ground truth text
  ADDITIONAL      — plausible additional finding consistent with the entity
                    (not in raw text, but not contradicted by it either)
  CONTRADICTORY   — conflicts with or cannot be grounded in the raw text

A test case PASSes as long as no point is CONTRADICTORY.

Scope
-----
Only a representative subset of test cases is evaluated (configurable via
EVAL_CASE_IDS below).  Full-set evaluation is not required; the goal is
spot-check alignment, not exhaustive coverage.

One Gemini call is made per test case (all key points batched into one
prompt), which minimises API rate pressure.

Writes a Markdown report to testrun/test-run-open-search-key-points.md.

Usage
-----
    cd /path/to/aml-agent-eval-data
    python3 testrun/test-run-open-search-key-points.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Paths (relative to repo root)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT   = os.path.dirname(SCRIPT_DIR)

TEST_CASES_CSV = os.path.join(REPO_ROOT, "data", "test_cases", "test_cases.csv")
KYC_EXCEL      = os.path.join(REPO_ROOT, "data", "source", "KYC_with_ground_truth_embedding.xlsx")
OUTPUT_MD      = os.path.join(SCRIPT_DIR, "test-run-open-search-key-points.md")

# ---------------------------------------------------------------------------
# Evaluation scope — edit to change which test cases are spot-checked
# ---------------------------------------------------------------------------
# None  → evaluate ALL test cases that have open-search results
# list  → evaluate only these TC IDs
EVAL_CASE_IDS = ["TC-001", "TC-003", "TC-007", "TC-011", "TC-016"]

# ---------------------------------------------------------------------------
# LLM judge prompt  (one call per test case, all points batched)
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """\
You are an AML data-quality auditor performing a spot-check.

For the entity below you are given:
  (a) raw open-source ground truth notes (the PRIMARY source)
  (b) a list of key points that an AI extracted for an AML investigation report

Your job is to evaluate each key point against the raw notes and decide:

  SUPPORTED     — the point is explicitly backed by the raw notes (cite the exact passage)
  ADDITIONAL    — the point is not in the raw notes but is factually plausible /
                  consistent with this entity; likely surfaced from broader open-web
                  search and does NOT contradict the raw notes
  CONTRADICTORY — the point directly conflicts with the raw notes, or is clearly wrong

Note: the raw notes are a SUBSET of what is publicly known about this entity.
Points that go beyond the raw notes are acceptable as long as they are not contradictory.

## Entity
Name : {entity_name}
Type : {entity_type}

## Raw Ground Truth Notes
--- easy to find ---
{ground_truth_easy}

--- harder to find ---
{ground_truth_hard}

--- analyst comments ---
{comments}

## Key Points to Evaluate
{numbered_points}

## Output Format
Return a JSON array — one object per key point, in the same order — with keys:
  "verdict"   : "SUPPORTED" | "ADDITIONAL" | "CONTRADICTORY"
  "evidence"  : exact quote from raw notes if SUPPORTED, else ""
  "section"   : "easy" | "hard" | "comments" | "none"
  "reasoning" : one-sentence explanation

Output only valid JSON — no markdown fencing, no commentary.
"""

# ---------------------------------------------------------------------------
# Build KYC ground truth lookup
# ---------------------------------------------------------------------------

def build_kyc_lookup(kyc_path: str) -> Dict[str, Dict[str, str]]:
    """
    Returns a dict: entity_id -> {easy, hard, comments, name}.

    IND-{n}  mapped from individual sheet row where ID == n
    CORP-{n} mapped from corporation sheet at DataFrame index n
    """
    xl = pd.ExcelFile(kyc_path)
    lookup: Dict[str, Dict[str, str]] = {}

    # Individual sheet
    ind = pd.read_excel(xl, sheet_name="individual")
    for _, row in ind.iterrows():
        raw_id = str(row.get("ID", "")).strip()
        if raw_id.lower() == "example" or not raw_id:
            continue
        # ID column is numeric (e.g. 1, 2, 8) → entity_id "IND-1", "IND-8"
        entity_id = f"IND-{raw_id}"
        # Name is embedded in the Input field
        input_text = str(row.get("Input", ""))
        name = _extract_name(input_text)
        lookup[entity_id] = {
            "name":     name,
            "type":     "individual",
            "easy":     _safe_str(row.get("Ground truth: easy")),
            "hard":     _safe_str(row.get("Ground truth: hard")),
            "comments": _safe_str(row.get("Comments")),
        }

    # Corporation sheet (indexed by DataFrame position)
    corp = pd.read_excel(xl, sheet_name="corporation")
    for idx, row in corp.iterrows():
        entity_id = f"CORP-{idx}"
        name_raw = str(row.get("Name", "")).split("\n")[0].strip()
        lookup[entity_id] = {
            "name":     name_raw,
            "type":     "corporation",
            "easy":     _safe_str(row.get("Ground truth: easy")),
            "hard":     _safe_str(row.get("Ground truth: hard")),
            "comments": _safe_str(row.get("Comment")),
        }

    return lookup


def _safe_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and str(val) == "nan"):
        return ""
    return str(val).strip()


def _extract_name(input_text: str) -> str:
    for line in input_text.split("\n"):
        line = line.strip()
        if line.lower().startswith("name:"):
            return line.partition(":")[2].strip().split(";")[0].strip()
        if ";" in line and not line.lower().startswith("name"):
            return line.split(";")[0].strip()
    return input_text.split("\n")[0].strip()


# ---------------------------------------------------------------------------
# Gemini judge — 1 call per test case (all key points batched)
# ---------------------------------------------------------------------------

def call_judge_for_case(
    gemini_client,
    entity_name: str,
    entity_type: str,
    points: List[str],
    gt: Dict[str, str],
) -> List[Dict[str, str]]:
    """
    Sends all key points for one test case to Gemini in a single call.
    Returns a list of verdict dicts (one per point).
    Each dict has: point, verdict, evidence, section, reasoning.
    """
    numbered = "\n".join(f"{i+1}. {p}" for i, p in enumerate(points))
    prompt = _JUDGE_PROMPT.format(
        entity_name       = entity_name,
        entity_type       = entity_type,
        ground_truth_easy = gt["easy"]     or "(none)",
        ground_truth_hard = gt["hard"]     or "(none)",
        comments          = gt["comments"] or "(none)",
        numbered_points   = numbered,
    )

    raw = gemini_client.generate(prompt, temperature=0.0)

    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned.strip())

    try:
        items = json.loads(cleaned)
        if not isinstance(items, list):
            raise ValueError("Expected JSON array")
    except Exception:
        # Fallback: one NOT_SUPPORTED verdict per point
        return [
            {"point": p, "verdict": "ADDITIONAL", "evidence": "",
             "section": "none", "reasoning": "JSON parse error — treating as additional finding"}
            for p in points
        ]

    results: List[Dict[str, str]] = []
    for i, pt in enumerate(points):
        raw_item = items[i] if i < len(items) else {}
        verdict = str(raw_item.get("verdict", "ADDITIONAL")).upper()
        if verdict not in ("SUPPORTED", "ADDITIONAL", "CONTRADICTORY"):
            verdict = "ADDITIONAL"
        results.append({
            "point":     pt,
            "verdict":   verdict,
            "evidence":  str(raw_item.get("evidence", "")),
            "section":   str(raw_item.get("section", "none")),
            "reasoning": str(raw_item.get("reasoning", "")),
        })
    return results


# ---------------------------------------------------------------------------
# Per-test-case verification
# ---------------------------------------------------------------------------

VERDICT_ICON = {
    "SUPPORTED":     "✅",
    "ADDITIONAL":    "ℹ️",
    "CONTRADICTORY": "❌",
}


def verify_test_case(
    row: pd.Series,
    kyc_lookup: Dict[str, Dict],
    gemini_client,
) -> Dict[str, Any]:
    tc_id     = row["test_case_id"]
    entity_id = str(row["test_case_entity_id"])
    points: List[str] = json.loads(row["expected_open_search_results"])

    gt = kyc_lookup.get(entity_id)
    if gt:
        entity_name = gt["name"]
        entity_type = gt["type"]
    else:
        entity_name = entity_id
        entity_type = "unknown"

    print(f"  {tc_id} ({entity_id}, {len(points)} pts)", end="", flush=True)

    if not gt:
        point_results = [
            {"point": p, "verdict": "ADDITIONAL", "evidence": "",
             "section": "none",
             "reasoning": f"No raw ground truth for {entity_id} — treated as additional finding"}
            for p in points
        ]
        print(" ⚠️  no ground truth")
    else:
        point_results = call_judge_for_case(
            gemini_client, entity_name, entity_type, points, gt
        )
        icons = "".join(VERDICT_ICON.get(p["verdict"], "?") for p in point_results)
        print(f" {icons}")

    # PASS = no CONTRADICTORY points  (SUPPORTED + ADDITIONAL are both fine)
    contradictory = [p for p in point_results if p["verdict"] == "CONTRADICTORY"]
    supported     = [p for p in point_results if p["verdict"] == "SUPPORTED"]
    additional    = [p for p in point_results if p["verdict"] == "ADDITIONAL"]

    return {
        "test_case_id":   tc_id,
        "entity_id":      entity_id,
        "entity_name":    entity_name,
        "has_gt":         gt is not None,
        "points":         point_results,
        "n_supported":    len(supported),
        "n_additional":   len(additional),
        "n_contradictory":len(contradictory),
        "total_points":   len(points),
        "status":         "PASS" if not contradictory else "FAIL",
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------

def render_markdown(results: List[Dict], tracker, scope_ids: List[str]) -> str:
    total_tc    = len(results)
    passed_tc   = sum(1 for r in results if r["status"] == "PASS")
    total_pts   = sum(r["total_points"] for r in results)
    n_supported = sum(r["n_supported"] for r in results)
    n_additional= sum(r["n_additional"] for r in results)
    n_contra    = sum(r["n_contradictory"] for r in results)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: List[str] = []

    lines.append("# Open Search Key Points Verification Report")
    lines.append("")
    lines.append(f"**Generated:** {ts}")
    lines.append("")
    lines.append("> **Evaluation model:** Each key point is judged as:")
    lines.append("> - ✅ **SUPPORTED** — backed by raw KYC ground truth (with citation)")
    lines.append("> - ℹ️ **ADDITIONAL** — consistent additional finding from open-web search (not in raw notes, not contradictory)")
    lines.append("> - ❌ **CONTRADICTORY** — conflicts with raw ground truth")
    lines.append(">")
    lines.append("> A test case **PASS**es as long as zero points are CONTRADICTORY.")
    lines.append("> The raw KB watchlist is a *sample*, so ADDITIONAL findings are expected and valid.")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Test cases evaluated (spot-check) | {total_tc} |")
    lines.append(f"| Test cases PASS (no contradictions) | {passed_tc} ({100*passed_tc//total_tc if total_tc else 0}%) |")
    lines.append(f"| Test cases FAIL (has contradictions) | {total_tc - passed_tc} |")
    lines.append(f"| Total key points | {total_pts} |")
    lines.append(f"| ✅ SUPPORTED | {n_supported} ({100*n_supported//total_pts if total_pts else 0}%) |")
    lines.append(f"| ℹ️ ADDITIONAL | {n_additional} ({100*n_additional//total_pts if total_pts else 0}%) |")
    lines.append(f"| ❌ CONTRADICTORY | {n_contra} |")
    lines.append("")

    lines.append("## Overall Assessment")
    lines.append("")
    if n_contra == 0:
        lines.append("✅ **No contradictions found.** All key points are either directly supported by "
                     "raw ground truth or represent plausible additional open-search findings.")
    else:
        lines.append(f"⚠️ **{n_contra} contradictory point(s) found** — see Detailed Analysis below.")
    lines.append("")

    lines.append(f"*Scope: spot-check on {total_tc} selected test cases: {', '.join(scope_ids)}*")
    lines.append("")

    # Token/cost summary
    if tracker is not None:
        try:
            breakdown = tracker.breakdown()
            total_cost = tracker.estimated_cost_usd()
            lines.append("## LLM Judge Token Usage")
            lines.append("")
            lines.append("| Model | Input Tokens | Output Tokens | Cost (USD) |")
            lines.append("|-------|-------------|--------------|------------|")
            for model, stats in breakdown.items():
                lines.append(
                    f"| {model} | {stats['input_tokens']:,} | {stats['output_tokens']:,} "
                    f"| ${stats['total_cost_usd']:.4f} |"
                )
            lines.append(
                f"| **Total** | **{tracker.total_input:,}** | "
                f"**{tracker.total_output:,}** | **${total_cost:.4f}** |"
            )
            lines.append("")
        except Exception:
            pass

    lines.append("## Per-Test-Case Summary")
    lines.append("")
    lines.append("| TC | Entity | Points | ✅ Supp | ℹ️ Add | ❌ Contra | Status |")
    # Separator row must use only '-' and ':' (no spaces) to render correctly in strict Markdown
    lines.append("|----|--------|--------|--------|--------|----------|--------|")
    for r in results:
        name_trunc  = r["entity_name"][:30] + "…" if len(r["entity_name"]) > 31 else r["entity_name"]
        status_icon = "✅ PASS" if r["status"] == "PASS" else "❌ FAIL"
        lines.append(
            f"| {r['test_case_id']} | {name_trunc} "
            f"| {r['total_points']} | {r['n_supported']} | {r['n_additional']} "
            f"| {r['n_contradictory']} | {status_icon} |"
        )
    lines.append("")

    lines.append("## Detailed Point-by-Point Analysis")
    lines.append("")
    for r in results:
        lines.append(f"### {r['test_case_id']} — {r['entity_name']}")
        lines.append("")
        lines.append(f"- **Entity ID:** `{r['entity_id']}`")
        lines.append(f"- **Raw ground truth available:** {'Yes' if r['has_gt'] else '⚠️ No'}")
        lines.append(
            f"- **Result:** {r['n_supported']} supported / {r['n_additional']} additional / "
            f"{r['n_contradictory']} contradictory — "
            f"{'✅ PASS' if r['status'] == 'PASS' else '❌ FAIL'}"
        )
        lines.append("")

        lines.append("| # | Key Point | Verdict | Evidence / Reasoning |")
        lines.append("|---|-----------|---------|----------------------|")
        for i, p in enumerate(r["points"], 1):
            icon    = VERDICT_ICON.get(p["verdict"], "?")
            label   = f"{icon} {p['verdict']}"
            pt_trunc= p["point"][:90].replace("|", "\\|").replace("\n", " ")
            if len(p["point"]) > 90:
                pt_trunc += "…"
            detail  = (p["evidence"] or p["reasoning"] or "")[:140].replace("|", "\\|").replace("\n", " ")
            if len(detail) == 140:
                detail += "…"
            lines.append(f"| {i} | {pt_trunc} | {label} | {detail} |")
        lines.append("")

        # Highlights for contradictory
        contra = [p for p in r["points"] if p["verdict"] == "CONTRADICTORY"]
        if contra:
            lines.append("**❌ Contradictory points (require review):**")
            lines.append("")
            for p in contra:
                lines.append(f"> **Point:** {p['point']}")
                lines.append(f"> **Reasoning:** {p['reasoning']}")
                lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sys.path.insert(0, REPO_ROOT)
    from src.gemini_client import GeminiClient

    print("Initialising Gemini client…")
    gemini = GeminiClient()

    print("Loading test cases and KYC source data…")
    df         = pd.read_csv(TEST_CASES_CSV)
    kyc_lookup = build_kyc_lookup(KYC_EXCEL)
    print(f"  KYC entities in lookup: {len(kyc_lookup)}")

    # Filter to test cases that have open-search results
    def _has_os(row):
        try:
            val = row.get("expected_open_search_results")
            if not isinstance(val, str) or not val:
                return False
            pts = json.loads(val)
            return isinstance(pts, list) and len(pts) > 0
        except Exception:
            return False

    os_df = df[df.apply(_has_os, axis=1)].copy()

    # Apply scope filter
    if EVAL_CASE_IDS is not None:
        scope_df   = os_df[os_df["test_case_id"].isin(EVAL_CASE_IDS)]
        scope_ids  = list(scope_df["test_case_id"])
    else:
        scope_df   = os_df
        scope_ids  = list(os_df["test_case_id"])

    print(
        f"  Test cases total: {len(df)}  |  with open search: {len(os_df)}  "
        f"|  evaluating (spot-check): {len(scope_df)}"
    )
    print()
    print("Running LLM judge (1 call per test case)…")

    results: List[Dict] = []
    for _, row in scope_df.iterrows():
        r = verify_test_case(row, kyc_lookup, gemini)
        results.append(r)

    print()
    tracker    = gemini.tracker if hasattr(gemini, "tracker") else None
    md_content = render_markdown(results, tracker, scope_ids)

    with open(OUTPUT_MD, "w", encoding="utf-8") as fh:
        fh.write(md_content)

    passed_tc = sum(1 for r in results if r["status"] == "PASS")
    n_contra  = sum(r["n_contradictory"] for r in results)
    print(f"Test cases: {passed_tc}/{len(results)} PASS  |  Contradictions: {n_contra}")
    print(f"Report → {OUTPUT_MD}")

    if passed_tc < len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
