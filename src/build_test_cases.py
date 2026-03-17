"""
Build test cases from the KYC source data and knowledge base.

Reads the KYC Excel (individual + corporation sheets), selects entities,
uses Gemini to extract expected open-search results, matches against the
watchlist KB, and outputs:

  - data/test_cases/test_cases.csv
  - data/test_cases/test_cases_config.json
  - data/processing/entity_registry.json   (universal entity ID/name/address index)
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.faker_entity_gen import faker_address_for_entity

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# KYC loading
# ---------------------------------------------------------------------------

def _load_kyc(source_path: str) -> List[Dict[str, Any]]:
    """Load the KYC Excel and return a normalised list of entity dicts."""
    xl = pd.ExcelFile(source_path)
    entities: List[Dict[str, Any]] = []

    # --- individuals ---
    ind = pd.read_excel(xl, sheet_name="individual")
    for _, row in ind.iterrows():
        eid = str(row.get("ID", "")).strip()
        if eid.lower() == "example":
            continue  # skip the example row
        inp = str(row.get("Input", ""))
        entities.append({
            "kyc_id": f"IND-{eid}",
            "entity_type": "individual",
            "name": _extract_name_from_input(inp),
            "test_case_details": inp,
            "ground_truth_easy": row.get("Ground truth: easy") if pd.notna(row.get("Ground truth: easy")) else "",
            "ground_truth_hard": row.get("Ground truth: hard") if pd.notna(row.get("Ground truth: hard")) else "",
            "comments": row.get("Comments") if pd.notna(row.get("Comments")) else "",
        })

    # --- corporations ---
    corp = pd.read_excel(xl, sheet_name="corporation")
    for idx, row in corp.iterrows():
        name_raw = str(row.get("Name", ""))
        # Name field may include "Context: ..." on a second line
        name_lines = name_raw.strip().split("\n")
        name = name_lines[0].strip()
        context = ""
        for line in name_lines[1:]:
            if line.strip().lower().startswith("context"):
                context = line.partition(":")[2].strip()

        kyc_info = str(row.get("KYC info", "")) if pd.notna(row.get("KYC info")) else ""
        type_comment = str(row.get("Type/Comment", "")) if pd.notna(row.get("Type/Comment")) else ""

        details_parts = [f"Name: {name}"]
        if type_comment:
            details_parts.append(f"Type: {type_comment}")
        if context:
            details_parts.append(f"Context: {context}")
        if kyc_info:
            details_parts.append(kyc_info)

        entities.append({
            "kyc_id": f"CORP-{idx}",
            "entity_type": "corporation",
            "name": name,
            "test_case_details": "\n".join(details_parts),
            "ground_truth_easy": row.get("Ground truth: easy") if pd.notna(row.get("Ground truth: easy")) else "",
            "ground_truth_hard": row.get("Ground truth: hard") if pd.notna(row.get("Ground truth: hard")) else "",
            "comments": row.get("Comment") if pd.notna(row.get("Comment")) else "",
        })

    return entities


def _extract_name_from_input(input_text: str) -> str:
    """Pull the Name value from a KYC input string."""
    for line in input_text.split("\n"):
        line = line.strip()
        if line.lower().startswith("name:"):
            full = line.partition(":")[2].strip()
            # Strip trailing semicolon-separated qualifiers (e.g. "; Nationality: ...")
            return full.split(";")[0].strip()
        # Handle "SINGH, Chiranjeev Kumar; ..." style (no "Name:" prefix)
        if ";" in line and not line.lower().startswith("name"):
            return line.split(";")[0].strip()
    # fallback: first line
    return input_text.split("\n")[0].strip()


# ---------------------------------------------------------------------------
# Watchlist matching (fuzzy)
# ---------------------------------------------------------------------------

def _normalise(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def match_watchlist(entity_name: str, kb_entities: List[Dict[str, Any]]) -> List[str]:
    """Return list of matching source names from the KB for *entity_name*."""
    norm_name = _normalise(entity_name)
    tokens = set(norm_name.split())
    if len(tokens) == 0:
        return []

    matched_sources: set[str] = set()
    for kb in kb_entities:
        kb_norm = _normalise(kb["name"])
        # exact normalised match
        if kb_norm == norm_name:
            matched_sources.add(kb["source"])
            continue
        # token overlap: if entity name tokens all appear in KB name (or vice-versa)
        kb_tokens = set(kb_norm.split())
        if tokens.issubset(kb_tokens) or kb_tokens.issubset(tokens):
            if len(tokens & kb_tokens) >= 2 or len(tokens) == 1:
                matched_sources.add(kb["source"])
                continue
        # check aliases
        for alias in kb.get("aliases", []):
            if _normalise(alias) == norm_name:
                matched_sources.add(kb["source"])
                break

    return sorted(matched_sources)


# ---------------------------------------------------------------------------
# Gemini integration — extract open-search key points
# ---------------------------------------------------------------------------

def extract_open_search_points(
    gemini_client,
    entity_name: str,
    entity_type: str,
    ground_truth_easy: str,
    ground_truth_hard: str,
) -> List[str]:
    """Use Gemini to distil ground-truth text into ≤ 5 AML-relevant points."""
    if not ground_truth_easy and not ground_truth_hard:
        return []

    prompt_template = gemini_client.load_prompt("open_search_extraction")
    prompt = prompt_template.format(
        entity_name=entity_name,
        entity_type=entity_type,
        ground_truth_easy=ground_truth_easy or "(none)",
        ground_truth_hard=ground_truth_hard or "(none)",
    )

    try:
        raw = gemini_client.generate(prompt, temperature=0.1)
        # Extract JSON array from response
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            points = json.loads(match.group())
            if isinstance(points, list):
                return [str(p) for p in points[:5]]
    except Exception as e:
        logger.warning("Gemini extraction failed for %s: %s", entity_name, e)

    # Fallback: split ground truth into lines
    fallback = (ground_truth_easy + "\n" + ground_truth_hard).strip().split("\n")
    return [line.strip() for line in fallback if line.strip()][:5]


# ---------------------------------------------------------------------------
# Test-case info-input generation (template-based for speed)
# ---------------------------------------------------------------------------

_INPUT_TEMPLATES_INDIVIDUAL = [
    "Investigate {name} for potential AML concerns.",
    "Conduct enhanced due diligence on {name}.",
    "Please review {name} — flagged during onboarding screening.",
    "Stakeholder flagged {name} for further investigation: {context}.",
]

_INPUT_TEMPLATES_CORP = [
    "Run due diligence on {name}.",
    "Review {name} for potential sanctions or adverse media exposure.",
    "Counterparty {name} requires enhanced screening.",
    "Investigate {name} — flagged during transaction monitoring.",
]


def _generate_info_input(name: str, entity_type: str, context: str = "") -> str:
    templates = _INPUT_TEMPLATES_INDIVIDUAL if entity_type == "individual" else _INPUT_TEMPLATES_CORP
    tmpl = random.choice(templates)
    return tmpl.format(name=name, context=context or "routine review")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_test_cases(
    config: Dict[str, Any],
    kb_entities: List[Dict[str, Any]],
    gemini_client=None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """Build test-case records and config.

    Returns ``(test_cases_list, test_cases_config_dict, entity_pool_list)``.\n    Each test-case dict has the columns defined in the README.\n    """
    test_cfg = config["datagen"]["test_set_config"]
    source_dir = config["paths"]["source_dir"]
    kyc_path = os.path.join(source_dir, "KYC_with_ground_truth_embedding.xlsx")

    n_samples = test_cfg["n_samples"]
    os_count = test_cfg["open_search_case_count"]
    wl_count = test_cfg["watchlist_case_count"]
    wire_count = test_cfg["wire_case_count"]
    wire_details = test_cfg["wire_case_details"]

    # 1. Load KYC entities
    kyc_entities = _load_kyc(kyc_path)
    logger.info("Loaded %d KYC entities", len(kyc_entities))

    # 2. Score entities for open-search ground-truth availability
    for e in kyc_entities:
        e["has_os_gt"] = bool(e["ground_truth_easy"]) or bool(e["ground_truth_hard"])
        e["watchlist_matches"] = match_watchlist(e["name"], kb_entities)

    # 3. Select entities for open-search test cases (those with ground truth)
    os_candidates = [e for e in kyc_entities if e["has_os_gt"]]
    random.shuffle(os_candidates)
    os_selected = os_candidates[:os_count]
    os_ids = {e["kyc_id"] for e in os_selected}

    # 4. Select entities for watchlist test cases
    wl_candidates = [e for e in kyc_entities if e["watchlist_matches"]]
    # Add more from KB if needed
    if len(wl_candidates) < wl_count:
        seen_names = {_normalise(e["name"]) for e in kyc_entities}
        extra_kb = [
            kb for kb in kb_entities
            if _normalise(kb["name"]) not in seen_names
        ]
        random.shuffle(extra_kb)
        for kb in extra_kb[:wl_count - len(wl_candidates)]:
            wl_candidates.append({
                "kyc_id": f"KB-{kb['entity_id'][:12]}",
                "entity_type": "individual" if kb.get("type") == "Person" else "corporation",
                "name": kb["name"],
                "test_case_details": kb.get("description", kb["name"]),
                "ground_truth_easy": "",
                "ground_truth_hard": "",
                "comments": f"From KB source: {kb['source']}",
                "has_os_gt": False,
                "watchlist_matches": [kb["source"]],
            })
    random.shuffle(wl_candidates)
    wl_selected = wl_candidates[:wl_count]
    wl_ids = {e["kyc_id"] for e in wl_selected}

    # 5. Build unified test-case pool (deduplicated)
    pool: Dict[str, Dict[str, Any]] = {}
    for e in os_selected + wl_selected:
        pool.setdefault(e["kyc_id"], e)
    # Fill remaining from KYC
    for e in kyc_entities:
        if len(pool) >= n_samples:
            break
        pool.setdefault(e["kyc_id"], e)
    # Fill from KB if still short
    if len(pool) < n_samples:
        seen = {_normalise(v["name"]) for v in pool.values()}
        extra_kb = [kb for kb in kb_entities if _normalise(kb["name"]) not in seen]
        random.shuffle(extra_kb)
        for kb in extra_kb:
            if len(pool) >= n_samples:
                break
            eid = f"KB-{kb['entity_id'][:12]}"
            pool[eid] = {
                "kyc_id": eid,
                "entity_type": "individual" if kb.get("type") == "Person" else "corporation",
                "name": kb["name"],
                "test_case_details": kb.get("description", kb["name"]),
                "ground_truth_easy": "",
                "ground_truth_hard": "",
                "comments": f"From KB source: {kb['source']}",
                "has_os_gt": False,
                "watchlist_matches": [kb["source"]],
            }

    # 6. Assign wire-case roles
    pool_list = list(pool.values())
    random.shuffle(pool_list)
    exact_count = wire_details.get("wire_exact_match", 5)
    name_var_count = wire_details.get("wire_variation_name_only", 3)
    addr_var_count = wire_details.get("wire_variation_address_only", 3)
    aggr_count = wire_details.get("wire_aggressive_variation_cases", 2)
    aggr_from_watchlist = wire_details.get("wire_aggressive_from_watchlist", True)

    # When wire_aggressive_from_watchlist is true, reserve KB- entities for aggressive slots first.
    if aggr_from_watchlist:
        kb_entities_list = [e for e in pool_list if e["kyc_id"].startswith("KB-")]
        non_kb_list = [e for e in pool_list if not e["kyc_id"].startswith("KB-")]
        # Fill aggressive slots with KB entities (up to aggr_count), rest go in the regular queue
        pool_list = non_kb_list + kb_entities_list

    wire_assigned = 0
    non_aggr = exact_count + name_var_count + addr_var_count
    for e in pool_list:
        if wire_assigned >= wire_count:
            break
        if wire_assigned < exact_count:
            e["wire_variation"] = "exact"
        elif wire_assigned < exact_count + name_var_count:
            e["wire_variation"] = "name"
        elif wire_assigned < exact_count + name_var_count + addr_var_count:
            e["wire_variation"] = "address"
        else:
            e["wire_variation"] = "aggressive"
        wire_assigned += 1

    # 7. Extract open-search expected results via Gemini
    for e in pool.values():
        if e.get("has_os_gt") and gemini_client:
            logger.info("Extracting OS points for %s …", e["name"])
            e["open_search_results"] = extract_open_search_points(
                gemini_client,
                e["name"],
                e["entity_type"],
                e["ground_truth_easy"],
                e["ground_truth_hard"],
            )
        elif e.get("has_os_gt"):
            # fallback without Gemini
            combined = (str(e["ground_truth_easy"]) + "\n" + str(e["ground_truth_hard"])).strip()
            e["open_search_results"] = [
                line.strip() for line in combined.split("\n") if line.strip()
            ][:5]
        else:
            e["open_search_results"] = []

    # 8. Assign Faker-based addresses and locales to entities that lack them
    locales_cfg = (
        config.get("datagen", {})
        .get("entity_config", {})
        .get("py_generator_locales", {"en_CA": 0.60, "en_US": 0.40})
    )
    primary_locale = max(
        [(lc, w) for lc, w in locales_cfg.items() if lc != "other"],
        key=lambda t: t[1],
        default=("en_CA", 1.0),
    )[0]

    for e in pool.values():
        if not e.get("address"):
            addr, locale_used = faker_address_for_entity(e, locales_cfg, default_locale=primary_locale)
            e["address"] = addr
            if not e.get("locale"):
                e["locale"] = locale_used

    # 9. Build output records
    test_cases: List[Dict[str, Any]] = []
    tc_config_entries: Dict[str, Any] = {}
    for idx, (kyc_id, e) in enumerate(pool.items(), start=1):
        tc_id = f"TC-{idx:03d}"
        tc = {
            "test_case_id": tc_id,
            "test_case_entity_id": kyc_id,
            "test_case_info_input": _generate_info_input(
                e["name"], e["entity_type"], e.get("comments", "")
            ),
            "test_case_details": e["test_case_details"],
            "expected_kb_watchlist_matches": json.dumps(
                e.get("watchlist_matches", [])
            ),
            "expected_open_search_results": json.dumps(
                e.get("open_search_results", [])
            ),
            # transaction fields filled later by finalize_test_cases()
            "expected_transaction_matches": "[]",
            "expected_transaction_matches_details": "[]",
            "transaction_variation_details": "",
        }
        test_cases.append(tc)

        # per-case config
        tc_config_entries[tc_id] = {
            "entity_id": kyc_id,
            "entity_name": e["name"],
            "entity_address": e.get("address", ""),
            "min_variations": 2 if e.get("wire_variation") else 0,
            "min_transactions": 2 if e.get("wire_variation") else 0,
            "wire_variation_type": e.get("wire_variation", "none"),
        }

        # carry forward entity_id for transaction generation
        e["entity_id"] = kyc_id

    test_config = {
        "generation_config": {
            "n_samples": n_samples,
            "open_search_case_count": os_count,
            "watchlist_case_count": wl_count,
            "wire_case_count": wire_count,
        },
        "test_cases": tc_config_entries,
    }

    # 10. Write entity registry to processing folder
    _write_entity_registry(config, list(pool.values()), kb_entities)

    return test_cases, test_config, list(pool.values())


# ---------------------------------------------------------------------------
# Entity registry helper
# ---------------------------------------------------------------------------

def _write_entity_registry(
    config: Dict[str, Any],
    entity_pool: List[Dict[str, Any]],
    kb_entities: List[Dict[str, Any]],
) -> str:
    """Write the entity registry JSON to ``data/processing/``.

    Three ``source`` types are recorded:
    - ``KYC-with-ground-truth``  — KYC entities loaded from the Excel input file.
    - ``internal-watchlist``     — Entities drawn directly from the internal KB watchlist.
    - ``py-script-generated``    — Faker-generated synthetic entities (appended later
                                   by generate_transactions).

    Returns the path of the written file.
    """
    data_dir = config["paths"]["data_dir"]
    processing_dir = os.path.join(data_dir, "processing")
    os.makedirs(processing_dir, exist_ok=True)
    out_path = os.path.join(processing_dir, "entity_registry.json")

    # Build a fast lookup for the raw KB data so we can pull rich fields for
    # internal-watchlist entries.  KB-xxx entity_ids are "KB-" + first 12 chars
    # of the real NK/watchlist entity_id, so we index by both forms.
    kb_by_id: Dict[str, Dict[str, Any]] = {}
    for kb in kb_entities:
        eid = kb["entity_id"]
        kb_by_id[eid] = kb
        kb_by_id[f"KB-{eid[:12]}"] = kb

    registry_entries = []
    for e in entity_pool:
        kyc_id = e.get("kyc_id", "")
        entity_id = e.get("entity_id", kyc_id)

        if kyc_id.startswith("KB-"):
            # ── internal-watchlist entity ──────────────────────────────────
            kb = kb_by_id.get(kyc_id) or kb_by_id.get(entity_id, {})
            entry = {
                "entity_id": entity_id,
                "source": "internal-watchlist",
                "watchlist_source": kb.get("source", ""),
                "source_url": kb.get("source_url") or "",
                "name": e.get("name", ""),
                "entity_type": "individual" if kb.get("type", "") == "Person" else "organization",
                "gender": kb.get("gender") or "",
                "date_of_birth": kb.get("date_of_birth") or "",
                "birth_place": kb.get("birth_place") or "",
                "nationality": kb.get("nationality") or "",
                "aliases": kb.get("aliases") or [],
                "notes": kb.get("notes") or "",
                "wire_variation": e.get("wire_variation", "none"),
            }
        else:
            # ── KYC-with-ground-truth entity ───────────────────────────────
            entry = {
                "entity_id": entity_id,
                "source": "KYC-with-ground-truth",
                "name": e.get("name", ""),
                "address": e.get("address", ""),
                "entity_type": e.get("entity_type", "unknown"),
                "locale": e.get("locale", "en_CA"),
                "aliases": e.get("aliases") or [],
                "watchlist_sources": e.get("watchlist_matches", []),
                "wire_variation": e.get("wire_variation", "none"),
            }
        registry_entries.append(entry)

    registry = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_entities": len(registry_entries),
        "entities": registry_entries,
    }

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(registry, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Wrote entity registry (%d entities) → %s", len(registry_entries), out_path
    )
    return out_path


def finalize_test_cases(
    test_cases: List[Dict[str, Any]],
    entity_txn_map: Dict[str, List[Dict[str, Any]]],
) -> None:
    """Fill in transaction-match columns on *test_cases* (in-place)."""
    for tc in test_cases:
        eid = tc["test_case_entity_id"]
        details = entity_txn_map.get(eid, [])
        tc["expected_transaction_matches"] = json.dumps(
            [d["transaction_id"] for d in details]
        )
        tc["expected_transaction_matches_details"] = json.dumps(details)

        # Build compact variation summary: only non-exact transactions, only changed fields
        variation_details = []
        for d in details:
            if d.get("variation_type") == "exact":
                continue
            entry: Dict[str, Any] = {
                "transaction_id": d["transaction_id"],
                "variation_type": d.get("variation_type", "unknown"),
            }
            if d.get("original_name") != d.get("used_name"):
                entry["name"] = {"from": d["original_name"], "to": d["used_name"]}
            if d.get("original_address") != d.get("used_address"):
                entry["address"] = {"from": d["original_address"], "to": d["used_address"]}
            variation_details.append(entry)
        tc["transaction_variation_details"] = (
            json.dumps(variation_details) if variation_details else ""
        )


def write_test_cases(
    test_cases: List[Dict[str, Any]],
    test_config: Dict[str, Any],
    config: Dict[str, Any],
) -> Tuple[str, str]:
    """Persist test-case CSV and config JSON.  Returns (csv_path, json_path)."""
    data_dir = config["paths"]["data_dir"]
    tc_dir = os.path.join(data_dir, "test_cases")
    os.makedirs(tc_dir, exist_ok=True)

    csv_path = os.path.join(tc_dir, "test_cases.csv")
    json_path = os.path.join(tc_dir, "test_cases_config.json")

    pd.DataFrame(test_cases).to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(test_config, fh, indent=2, ensure_ascii=False)

    logger.info("Wrote test cases → %s, config → %s", csv_path, json_path)
    return csv_path, json_path
