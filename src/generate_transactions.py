"""
Generate synthetic wire-transfer transactions for AML agent evaluation.

Output:
  data/processed/transactions.csv
  data/processing/variation_log.json   (intermediate — variation audit trail)
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import string
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from unidecode import unidecode

from src.faker_entity_gen import generate_faker_entities, make_faker_generator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# SWIFT normalization (uppercase, romanize accents/Cyrillic, clean non-SWIFT chars)
# ---------------------------------------------------------------------------


def normalize_swift(text: str) -> str:
    """Normalize text for SWIFT wire fields.

    Rules:
      1. Romanize accented characters (é → E, ñ → N, Ā → A, etc.)
      2. Romanize Cyrillic characters (Russian, Ukrainian, etc.)
      3. Convert to uppercase
      4. Keep alphanumerics, spaces, and SWIFT-safe punctuation: / , - ( ) .
      5. Remove all other characters
    """
    if not text:
        return text
    # Romanize using unidecode (é → e, ñ → n, ш → sh, ы → y, etc.)
    romanized = unidecode(text)
    # Convert to uppercase
    upper = romanized.upper()
    # Keep alphanumerics, spaces, and SWIFT-safe punctuation
    # SWIFT allows: A-Z, 0-9, space, /, -, (, ), comma, period
    cleaned = re.sub(r"[^A-Z0-9 /,.\-()]+", "", upper)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Code-based name / address variation (no Gemini needed)
# ---------------------------------------------------------------------------

_WORD_ABBREVS = {
    "CORPORATION": "CORP", "INCORPORATED": "INC", "INTERNATIONAL": "INTL",
    "COMPANY": "CO", "LIMITED": "LTD", "TECHNOLOGIES": "TECH",
    "DEVELOPMENT": "DEV", "MANAGEMENT": "MGMT", "ASSOCIATES": "ASSOC",
    "BROTHERS": "BROS", "STREET": "ST", "AVENUE": "AVE",
    "BOULEVARD": "BLVD", "ROAD": "RD", "APARTMENT": "APT",
    "SUITE": "STE", "BUILDING": "BLDG", "NORTH": "N", "SOUTH": "S",
    "EAST": "E", "WEST": "W",
}


def _abbreviate(text: str) -> str:
    tokens = text.split()
    out, changed = [], False
    for t in tokens:
        up = t.upper().rstrip(".,")
        if up in _WORD_ABBREVS and random.random() < 0.6:
            out.append(_WORD_ABBREVS[up])
            changed = True
        else:
            out.append(t)
    if not changed:
        for i, t in enumerate(tokens):
            if t.upper().rstrip(".,") in _WORD_ABBREVS:
                out[i] = _WORD_ABBREVS[t.upper().rstrip(".,")]
                break
    return " ".join(out)


def _typo(text: str) -> str:
    if len(text) < 4:
        return text
    chars = list(text)
    pos = random.randint(1, len(chars) - 2)
    if random.random() < 0.5 and pos < len(chars) - 1:
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
    else:
        chars.pop(pos)
    return "".join(chars)


def _drop_token(text: str) -> str:
    tokens = text.split()
    if len(tokens) <= 2:
        return text
    idx = random.randint(1, len(tokens) - 2)
    return " ".join(tokens[:idx] + tokens[idx + 1:])


def vary_name(name: str, level: str = "mild") -> str:
    """Return a name variation.  *level*: ``exact``, ``mild``, ``hard``."""
    if level == "exact":
        return name
    if level == "mild":
        fn = random.choice([_abbreviate, _typo, lambda n: n.upper()])
        return fn(name)
    # hard
    fn = random.choice([_drop_token, lambda n: _typo(_abbreviate(n)), lambda n: _typo(_typo(n))])
    return fn(name)


def vary_address(address: str, level: str = "mild") -> str:
    if level == "exact" or not address:
        return address
    if level == "mild":
        return _abbreviate(address)
    parts = _abbreviate(address).split(",")
    return ",".join(parts[:2]).strip() if len(parts) > 2 else _abbreviate(address)


# ---------------------------------------------------------------------------
# Helpers shared with caller
# ---------------------------------------------------------------------------

# Memo templates split by what entity info they carry
# Distribution: 75% ref-only | 10% name | 10% address | 5% name+address
_MEMO_TEMPLATES_REF = [
    "Payment for invoice {ref}",
    "Wire transfer - {ref}",
    "Commercial payment ref {ref}",
    "Trade settlement {ref}",
    "Service fee payment {ref}",
    "Consulting services {ref}",
    "Import/export settlement {ref}",
    "Loan repayment {ref}",
    "Investment proceeds {ref}",
    "Operational expenses {ref}",
]

_MEMO_TEMPLATES_NAME = [
    "Payment to {name} ref {ref}",
    "Wire transfer on behalf of {name} - {ref}",
    "Commercial payment - beneficiary {name} - {ref}",
    "Settlement re {name} {ref}",
    "Funds transfer for {name} {ref}",
]

_MEMO_TEMPLATES_ADDR = [
    "Delivery to {address} ref {ref}",
    "Wire to account at {address} - {ref}",
    "Payment for services at {address} {ref}",
    "Remittance for property at {address} {ref}",
    "Trade settlement - address {address} - {ref}",
]

_MEMO_TEMPLATES_NAME_ADDR = [
    "Payment to {name} at {address} ref {ref}",
    "Wire transfer - beneficiary {name} / {address} - {ref}",
    "Settlement for {name} c/o {address} {ref}",
    "Remittance to {name} address {address} ref {ref}",
    "Commercial transfer {name} ({address}) {ref}",
]

# Module-level Faker callable: initialised lazily inside generate_transactions()
_faker_gen = None
# Tracks every entity produced by _get_random_entity() so their name/address
# can be written to the registry after transactions are generated.
_faker_entity_cache: Dict[str, Dict[str, Any]] = {}


def _get_random_entity() -> Dict[str, Any]:
    """Return a random synthetic entity dict from the module-level Faker generator."""
    if _faker_gen is None:
        raise RuntimeError("Faker generator not initialised — call generate_transactions() first.")
    entity = _faker_gen()
    _faker_entity_cache[entity["entity_id"]] = entity
    return entity


def _rand_name() -> str:
    """Backwards-compat shim: return a random Faker name."""
    return _get_random_entity()["name"]


def _rand_address() -> str:
    """Backwards-compat shim: return a random Faker address."""
    return _get_random_entity()["address"]


def _rand_dt(start: str, end: str) -> str:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    dt = s + timedelta(seconds=random.randint(0, int((e - s).total_seconds())))
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _rand_currency(dist: Dict[str, Any]) -> str:
    others = [c.strip() for c in str(dist.get("other_currencies", "EUR,GBP,JPY,AUD,CHF")).split(",")]
    roll = random.random()
    cum = 0.0
    for k, v in dist.items():
        if k == "other_currencies":
            continue
        try:
            w = float(v)
        except (TypeError, ValueError):
            continue
        cum += w
        if roll < cum:
            return random.choice(others) if k == "other" else k
    return "USD"


def _build_memo(
    sender_name: str,
    sender_addr: str,
    sender_id: str,
    receiver_name: str,
    receiver_addr: str,
    receiver_id: str,
    third_party: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """Build a SWIFT memo and return ``(memo_text, memo_entity_id)``.

    Template distribution:
      75 % ref-only  — no entity info embedded
      10 % name-only — ``{name}`` placeholder filled
      10 % addr-only — ``{address}`` placeholder filled
       5 % name+addr — both placeholders filled

    When entity info is embedded, injection source (40 / 50 / 10):
      40 % → sender
      50 % → receiver
      10 % → third-party (falls back to sender when *third_party* is None)
    """
    ref = "".join(random.choices(string.ascii_uppercase + string.digits, k=8))

    roll = random.random()
    if roll < 0.75:
        # ref-only — no entity info in memo
        memo = random.choice(_MEMO_TEMPLATES_REF).format(ref=ref)
        return memo, ""

    # Determine which entity's info to embed
    src = random.random()
    if src < 0.40:
        inject_name, inject_addr, inject_id = sender_name, sender_addr, sender_id
    elif src < 0.90:
        inject_name, inject_addr, inject_id = receiver_name, receiver_addr, receiver_id
    else:
        if third_party:
            inject_name = normalize_swift(third_party["name"])
            inject_addr = normalize_swift(third_party["address"])
            inject_id = third_party.get("entity_id", "")
        else:
            inject_name, inject_addr, inject_id = sender_name, sender_addr, sender_id

    if roll < 0.85:
        # name-only
        memo = random.choice(_MEMO_TEMPLATES_NAME).format(name=inject_name, ref=ref)
    elif roll < 0.95:
        # address-only
        memo = random.choice(_MEMO_TEMPLATES_ADDR).format(address=inject_addr, ref=ref)
    else:
        # name + address
        memo = random.choice(_MEMO_TEMPLATES_NAME_ADDR).format(
            name=inject_name, address=inject_addr, ref=ref
        )

    return memo, inject_id


# ---------------------------------------------------------------------------
# Gemini-based variation generation
# ---------------------------------------------------------------------------

_VAR_KIND_LABEL = {
    "name": "name_only",
    "address": "address_only",
    "aggressive": "both",
}


def _generate_gemini_variations(
    gemini_client,
    name: str,
    address: str,
    entity_type: str,
    locale: str,
    variation_kind: str,  # "name" | "address" | "aggressive"
    n_variations: int = 4,
) -> List[Dict[str, Any]]:
    """Ask Gemini to generate *n_variations* realistic variations with explanations.

    Returns a (possibly empty) list of dicts with keys:
    ``variation_name``, ``variation_address``, ``variation_type``, ``explanation``.
    Falls back to an empty list on any failure so the caller can use code-based
    fallbacks.
    """
    try:
        prompt_template = gemini_client.load_prompt("variation_gen")
    except Exception as exc:
        logger.warning("Could not load variation_gen prompt: %s", exc)
        return []

    focus = _VAR_KIND_LABEL.get(variation_kind, "both")
    prompt = prompt_template.format(
        name=name,
        address=address or "(not available)",
        entity_type=entity_type,
        locale=locale,
        variation_kind=focus,
        n_variations=n_variations,
    )

    try:
        # Use the advance model for variation generation (more creative/diverse)
        model_name = gemini_client._cfg.get("gemini", {}).get("model_advance")
        if model_name:
            original = gemini_client._model_name
            gemini_client._model_name = model_name
            raw = gemini_client.generate(prompt, temperature=0.8)
            gemini_client._model_name = original
        else:
            raw = gemini_client.generate(prompt, temperature=0.8)

        # Strip optional markdown code fence before parsing
        raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
        raw = re.sub(r"```\s*$", "", raw.strip())

        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            items = json.loads(match.group())
            if isinstance(items, list) and items:
                # Validate required keys are present
                valid = [
                    v for v in items
                    if isinstance(v, dict)
                    and "variation_name" in v
                    and "variation_address" in v
                    and "explanation" in v
                ]
                if valid:
                    logger.debug(
                        "Gemini returned %d/%d valid variations for '%s'",
                        len(valid), n_variations, name,
                    )
                    return valid
    except Exception as exc:
        logger.warning("Gemini variation generation failed for '%s': %s", name, exc)

    return []


def _code_fallback_variation(
    ename: str,
    eaddr: str,
    variation_kind: str,
    txn_idx: int,
) -> Dict[str, Any]:
    """Return a code-based variation when Gemini is unavailable.

    Uses different strategies per *txn_idx* so that multiple transactions
    for one entity still receive diverse variations.
    """
    strategies_name = [
        ("typo",         lambda n: _typo(n),                     "Adjacent-letter transposition — common keyboard slip."),
        ("abbreviation", lambda n: _abbreviate(n),               "Common word abbreviation used in wire systems."),
        ("truncation",   lambda n: _drop_token(n),               "One word dropped — often middle name or legal suffix."),
        ("formatting",   lambda n: n.upper(),                    "Full capitalisation — some wire systems use ALL CAPS."),
        ("typo",         lambda n: _typo(_typo(n)),              "Two-character transposition — fast-typing error."),
    ]
    strategies_addr = [
        ("abbreviation", lambda a: _abbreviate(a),               "Street-type word abbreviated as per standard notation."),
        ("truncation",   lambda a: ",".join(a.split(",")[:2]),   "Postal code and country suffix omitted."),
        ("abbreviation", lambda a: _abbreviate(a).split(",")[0], "Only street line kept — city/country dropped."),
    ]

    if variation_kind == "name":
        vt, fn, expl = strategies_name[txn_idx % len(strategies_name)]
        return {
            "variation_name": fn(ename),
            "variation_address": eaddr,
            "variation_type": vt,
            "explanation": expl + " (code-based fallback)",
        }
    elif variation_kind == "address":
        vt, fa, expl = strategies_addr[txn_idx % len(strategies_addr)]
        return {
            "variation_name": ename,
            "variation_address": fa(eaddr) if eaddr else eaddr,
            "variation_type": vt,
            "explanation": expl + " (code-based fallback)",
        }
    else:  # aggressive — vary both
        ni = txn_idx % len(strategies_name)
        ai = txn_idx % len(strategies_addr)
        nvt, nfn, nexpl = strategies_name[ni]
        avt, afn, aexpl = strategies_addr[ai]
        return {
            "variation_name": nfn(ename),
            "variation_address": afn(eaddr) if eaddr else eaddr,
            "variation_type": f"{nvt}+{avt}",
            "explanation": f"{nexpl} / {aexpl} (code-based fallback)",
        }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_transactions(
    config: Dict[str, Any],
    test_case_entities: List[Dict[str, Any]],
    kb_entities: List[Dict[str, Any]],
    gemini_client=None,
) -> Tuple[str, Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Generate ``transactions.csv``.

    Parameters
    ----------
    config
        Full config dict.
    test_case_entities
        List of dicts with *entity_id*, *name*, *address*, *locale* (optional),
        and *wire_variation* (``exact`` | ``name`` | ``address`` | ``aggressive``).
    kb_entities
        Full knowledge-base list (used for sprinkling extra names).
    gemini_client
        Optional :class:`~src.gemini_client.GeminiClient` instance.  When
        provided and ``variation_on_test_cases_only`` is enabled in config,
        Gemini is used to generate realistic, explained variations for test
        case entities.

    Returns
    -------
    (output_path, entity_txn_map, variation_log)
        *entity_txn_map* maps ``entity_id → [detail_dict, …]``.
        *variation_log* is the full list of variation records (written to
        ``data/processing/variation_log.json`` by this function).
    """
    global _faker_gen  # noqa: PLW0603

    wire_cfg = config["datagen"]["wire_config"]
    n_total = wire_cfg["n_total_wires"]
    start_date = str(wire_cfg["start_date"])
    end_date = str(wire_cfg["end_date"])
    currency_dist = wire_cfg["currency_distribution"]

    # True  → Gemini varies only the ~20 test-case wire entities (~20 API calls).
    # False → Also pre-generate Gemini variations for the ~50 background watchlist
    #         entities that appear in benign transactions (~70 API calls total).
    variation_on_test_cases_only: bool = (
        config["datagen"].get("test_set_config", {}).get(
            "variation_on_test_cases_only", True
        )
    )

    # Initialise the module-level Faker generator using config locale weights
    locales_cfg = (
        config.get("datagen", {})
        .get("entity_config", {})
        .get("py_generator_locales", {"en_CA": 0.60, "en_US": 0.40})
    )
    _faker_gen = make_faker_generator(locales_cfg)
    _faker_entity_cache.clear()  # reset cache for this run

    # Pre-generate background Faker entities with stable IDs
    n_py_gen = (
        config.get("datagen", {})
        .get("entity_config", {})
        .get("n_entities_from_py_generator", 800)
    )
    bg_faker_entities = generate_faker_entities(config, n_py_gen)
    logger.info("Pre-generated %d background Faker entities.", len(bg_faker_entities))

    transactions: List[Dict[str, Any]] = []
    entity_txn_map: Dict[str, List[Dict[str, Any]]] = {}
    variation_log: List[Dict[str, Any]] = []

    # ── Entity-linked (test-case) transactions ────────────────────────────
    # Only entities assigned a wire role are included; non-wire test-case
    # entities have no "wire_variation" key and are skipped entirely here —
    # no transactions and no Gemini variation calls are made for them.
    # Within wire entities, var_kind=="exact" also skips Gemini (no variation needed).
    # Coverage minimums — read once; applied per entity after initial generation
    _min_wire_det = (
        config["datagen"].get("test_set_config", {}).get("wire_case_details", {})
    )
    _min_sender = max(
        _min_wire_det.get("minimum_num_transactions_with_sender_name_entity", 0),
        _min_wire_det.get("minimum_num_transactions_with_sender_address_entity", 0),
    )
    _min_receiver = max(
        _min_wire_det.get("minimum_num_transactions_with_receiver_name_entity", 0),
        _min_wire_det.get("minimum_num_transactions_with_receiver_address_entity", 0),
    )
    _min_memo = _min_wire_det.get("minimum_num_transactions_with_memo_entity", 0)

    wire_entities = [e for e in test_case_entities if e.get("wire_variation")]

    for entity in wire_entities:
        eid = entity["entity_id"]
        ename = entity["name"]
        eaddr = entity.get("address") or _rand_address()
        var_kind = entity["wire_variation"]  # exact / name / address / aggressive
        entity_locale = entity.get("locale", "en_CA")
        entity_type = entity.get("entity_type", "individual")
        entity_txn_map[eid] = []

        # Decide how many transactions this entity gets
        n_txns = random.randint(2, 4)

        # Pre-generate Gemini variations in one batch call per entity.
        # Gemini is always used when a client is available — variation_on_test_cases_only
        # only controls whether BACKGROUND watchlist entities also get varied (see below).
        gemini_variations: List[Dict[str, Any]] = []
        if var_kind != "exact" and gemini_client is not None:
            logger.info(
                "Generating Gemini variations for '%s' (%s, %s) …",
                ename, var_kind, entity_locale,
            )
            gemini_variations = _generate_gemini_variations(
                gemini_client,
                name=ename,
                address=eaddr,
                entity_type=entity_type,
                locale=entity_locale,
                variation_kind=var_kind,
                n_variations=n_txns + 1,  # request one extra for safety
            )

        for txn_idx in range(n_txns):
            txn_id = str(uuid.uuid4())
            var_source: str

            if var_kind == "exact":
                used_name = ename
                used_addr = eaddr
                var_type = "exact"
                explanation = "Exact match — no variation applied."
                var_source = "exact"
            elif txn_idx < len(gemini_variations):
                gv = gemini_variations[txn_idx]
                used_name = gv.get("variation_name") or ename
                used_addr = gv.get("variation_address") or eaddr
                var_type = gv.get("variation_type", "unknown")
                explanation = gv.get("explanation", "")
                var_source = "gemini"
            else:
                # Pre-generated batch exhausted — try a Gemini top-up before code.
                if gemini_client is not None:
                    extra = _generate_gemini_variations(
                        gemini_client,
                        name=ename,
                        address=eaddr,
                        entity_type=entity_type,
                        locale=entity_locale,
                        variation_kind=var_kind,
                        n_variations=2,
                    )
                    gemini_variations.extend(extra)
                if txn_idx < len(gemini_variations):
                    gv = gemini_variations[txn_idx]
                    used_name = gv.get("variation_name") or ename
                    used_addr = gv.get("variation_address") or eaddr
                    var_type = gv.get("variation_type", "unknown")
                    explanation = gv.get("explanation", "")
                    var_source = "gemini_topup"
                else:
                    # Hard fallback: code-based (Gemini unavailable or exhausted)
                    fb = _code_fallback_variation(ename, eaddr, var_kind, txn_idx)
                    used_name = fb["variation_name"]
                    used_addr = fb["variation_address"]
                    var_type = fb["variation_type"]
                    explanation = fb["explanation"]
                    var_source = "code_fallback"

            var_desc = (
                f"{var_type}: '{ename}'→'{used_name}'; '{eaddr}'→'{used_addr}'"
            )

            is_sender = random.random() < 0.5
            cp = _get_random_entity()
            cp_id = cp["entity_id"]

            # Apply SWIFT normalization first so memo builder sees final field values
            swift_used_name = normalize_swift(used_name)
            swift_used_addr = normalize_swift(used_addr)
            swift_cp_name = normalize_swift(cp["name"])
            swift_cp_addr = normalize_swift(cp["address"])

            if is_sender:
                txn_s_name, txn_s_addr, txn_s_id = swift_used_name, swift_used_addr, eid
                txn_r_name, txn_r_addr, txn_r_id = swift_cp_name, swift_cp_addr, cp_id
            else:
                txn_s_name, txn_s_addr, txn_s_id = swift_cp_name, swift_cp_addr, cp_id
                txn_r_name, txn_r_addr, txn_r_id = swift_used_name, swift_used_addr, eid

            tp = _get_random_entity()  # potential third-party for memo
            memo, memo_entity_id = _build_memo(
                txn_s_name, txn_s_addr, txn_s_id,
                txn_r_name, txn_r_addr, txn_r_id,
                third_party=tp,
            )

            txn = {
                "transaction_id": txn_id,
                "amount": round(random.uniform(500, 500_000), 2),
                "currency": _rand_currency(currency_dist),
                "transaction_datetime": _rand_dt(start_date, end_date),
                "sender_name": txn_s_name,
                "sender_address": txn_s_addr,
                "receiver_name": txn_r_name,
                "receiver_address": txn_r_addr,
                "memo": memo,
                "sender_entity_id": txn_s_id,
                "receiver_entity_id": txn_r_id,
                "memo_entity_ids": memo_entity_id,
            }
            transactions.append(txn)

            # Track whether the test-case entity appeared in the memo
            mention_in_memo = (memo_entity_id == eid)
            occurrence = "sender" if is_sender else "receiver"
            if mention_in_memo:
                occurrence += ",memo"

            detail = {
                "transaction_id": txn_id,
                "occurrence": occurrence,
                "variation": var_desc,
                "variation_type": var_type,
                "explanation": explanation,
                "original_name": ename,
                "used_name": used_name,
                "original_address": eaddr,
                "used_address": used_addr,
            }
            entity_txn_map[eid].append(detail)

            # Accumulate for variation log
            variation_log.append({
                "entity_id": eid,
                "entity_name": ename,
                "entity_address": eaddr,
                "wire_variation": var_kind,
                "transaction_id": txn_id,
                "variation_type": var_type,
                "variation_name": used_name,
                "variation_address": used_addr,
                "swift_variation_name": swift_used_name,
                "swift_variation_address": swift_used_addr,
                "explanation": explanation,
                "source": var_source,
            })

    # ── Combined coverage top-up (across all wire entities) ───────────────
    # Count totals across every wire entity and top up until all minimums are met.
    def _combined_counts() -> Dict[str, int]:
        total = {"sender": 0, "receiver": 0, "memo": 0}
        for details in entity_txn_map.values():
            for d in details:
                occ = d["occurrence"].split(",")
                if "sender"   in occ: total["sender"]   += 1
                if "receiver" in occ: total["receiver"] += 1
                if "memo"     in occ: total["memo"]     += 1
        return total

    def _topup_txn_for(entity: Dict[str, Any], force_role: str, var_idx: int) -> None:
        """Emit one top-up transaction for *entity* in *force_role*."""
        eid_  = entity["entity_id"]
        ename_ = entity["name"]
        eaddr_ = entity.get("address", "")
        vkind_ = entity.get("wire_variation", "exact")

        if vkind_ == "exact":
            tu_name, tu_addr = ename_, eaddr_
            tu_type, tu_expl = "exact", "Exact match — no variation applied."
        else:
            fb = _code_fallback_variation(ename_, eaddr_, vkind_, var_idx)
            tu_name = fb["variation_name"]
            tu_addr = fb["variation_address"]
            tu_type = fb["variation_type"]
            tu_expl = fb["explanation"]

        sw_tu_name = normalize_swift(tu_name)
        sw_tu_addr = normalize_swift(tu_addr)
        cp_        = _get_random_entity()
        sw_cp_name = normalize_swift(cp_["name"])
        sw_cp_addr = normalize_swift(cp_["address"])
        cp_id_     = cp_["entity_id"]
        txn_id_    = str(uuid.uuid4())

        if force_role == "receiver":
            s_name_, s_addr_, s_id_ = sw_cp_name, sw_cp_addr, cp_id_
            r_name_, r_addr_, r_id_ = sw_tu_name, sw_tu_addr, eid_
            occ_ = "receiver"
        else:
            s_name_, s_addr_, s_id_ = sw_tu_name, sw_tu_addr, eid_
            r_name_, r_addr_, r_id_ = sw_cp_name, sw_cp_addr, cp_id_
            occ_ = "sender"

        if force_role == "memo":
            _ref = "".join(random.choices(string.ascii_uppercase + string.digits, k=8))
            memo_ = random.choice(_MEMO_TEMPLATES_NAME_ADDR).format(
                name=sw_tu_name, address=sw_tu_addr, ref=_ref
            )
            memo_eid_ = eid_
            occ_ += ",memo"
        else:
            tp_ = _get_random_entity()
            memo_, memo_eid_ = _build_memo(
                s_name_, s_addr_, s_id_,
                r_name_, r_addr_, r_id_,
                third_party=tp_,
            )
            if memo_eid_ == eid_:
                occ_ += ",memo"

        transactions.append({
            "transaction_id": txn_id_,
            "amount": round(random.uniform(500, 500_000), 2),
            "currency": _rand_currency(currency_dist),
            "transaction_datetime": _rand_dt(start_date, end_date),
            "sender_name": s_name_,
            "sender_address": s_addr_,
            "receiver_name": r_name_,
            "receiver_address": r_addr_,
            "memo": memo_,
            "sender_entity_id": s_id_,
            "receiver_entity_id": r_id_,
            "memo_entity_ids": memo_eid_,
        })
        var_desc_ = f"{tu_type}: '{ename_}'→'{tu_name}'; '{eaddr_}'→'{tu_addr}'"
        entity_txn_map[eid_].append({
            "transaction_id": txn_id_,
            "occurrence": occ_,
            "variation": var_desc_,
            "variation_type": tu_type,
            "explanation": tu_expl + " [coverage top-up]",
            "original_name": ename_,
            "used_name": tu_name,
            "original_address": eaddr_,
            "used_address": tu_addr,
        })
        variation_log.append({
            "entity_id": eid_,
            "entity_name": ename_,
            "entity_address": eaddr_,
            "wire_variation": vkind_,
            "transaction_id": txn_id_,
            "variation_type": tu_type,
            "variation_name": tu_name,
            "variation_address": tu_addr,
            "swift_variation_name": sw_tu_name,
            "swift_variation_address": sw_tu_addr,
            "explanation": tu_expl + " [coverage top-up]",
            "source": "coverage_topup",
        })

    if wire_entities:
        # Round-robin across wire entities when adding top-ups so load is spread evenly
        _tu_idx = 0
        _c = _combined_counts()

        for _role, _min in [
            ("sender",   _min_sender),
            ("receiver", _min_receiver),
        ]:
            while _c[_role] < _min:
                _entity = wire_entities[_tu_idx % len(wire_entities)]
                _topup_txn_for(_entity, _role, _tu_idx)
                _tu_idx += 1
                _c = _combined_counts()

        # Recount after sender/receiver top-ups before enforcing memo minimum
        _c = _combined_counts()
        while _c["memo"] < _min_memo:
            _entity = wire_entities[_tu_idx % len(wire_entities)]
            _topup_txn_for(_entity, "memo", _tu_idx)
            _tu_idx += 1
            _c = _combined_counts()

        _topup_total = sum(
            1 for v in variation_log if v.get("source") == "coverage_topup"
        )
        if _topup_total:
            _fc = _combined_counts()
            logger.info(
                "Combined coverage top-up: +%d txns "
                "(sender=%d≥%d, receiver=%d≥%d, memo=%d≥%d)",
                _topup_total,
                _fc["sender"],   _min_sender,
                _fc["receiver"], _min_receiver,
                _fc["memo"],     _min_memo,
            )

    # ── Background (benign) transactions ─────────────────────────────────
    wb_sample = random.sample(kb_entities, min(50, len(kb_entities)))

    # When variation_on_test_cases_only=False, pre-generate Gemini name variations
    # for each unique watchlist entity in wb_sample so that their ~10% appearances
    # in background transactions also use realistic varied names.
    wb_gemini_variations: Dict[str, List[Dict[str, Any]]] = {}
    if not variation_on_test_cases_only and gemini_client is not None:
        logger.info(
            "Pre-generating Gemini variations for %d background watchlist entities …",
            len(wb_sample),
        )
        for wb in wb_sample:
            vlist = _generate_gemini_variations(
                gemini_client,
                name=wb["name"],
                address=wb.get("birth_place") or "",
                entity_type=wb.get("type", "Person").lower(),
                locale="en_CA",
                variation_kind="name",
                n_variations=3,
            )
            if vlist:
                wb_gemini_variations[wb["name"]] = vlist
        logger.info(
            "Background watchlist variations ready for %d/%d entities.",
            len(wb_gemini_variations), len(wb_sample),
        )

    n_remaining = n_total - len(transactions)

    for _ in range(n_remaining):
        # ~10 % chance a watchlist name slips in (not tracked as test matches)
        if random.random() < 0.10 and wb_sample:
            wb = random.choice(wb_sample)
            fe = random.choice(bg_faker_entities)
            # Use a Gemini-generated variation if available, otherwise exact name
            vlist = wb_gemini_variations.get(wb["name"])
            wb_used_name = random.choice(vlist)["variation_name"] if vlist else wb["name"]
            wb_eid = wb.get("entity_id", "")
            if random.random() < 0.5:
                s_name, s_addr, s_eid = wb_used_name, fe["address"], wb_eid
                r_ent = random.choice(bg_faker_entities)
                r_name, r_addr, r_eid = r_ent["name"], r_ent["address"], r_ent["entity_id"]
            else:
                s_ent = random.choice(bg_faker_entities)
                s_name, s_addr, s_eid = s_ent["name"], s_ent["address"], s_ent["entity_id"]
                r_name, r_addr, r_eid = wb_used_name, fe["address"], wb_eid
        else:
            s_ent = random.choice(bg_faker_entities)
            r_ent = random.choice(bg_faker_entities)
            s_name, s_addr, s_eid = s_ent["name"], s_ent["address"], s_ent["entity_id"]
            r_name, r_addr, r_eid = r_ent["name"], r_ent["address"], r_ent["entity_id"]

        s_name_sw = normalize_swift(s_name)
        s_addr_sw = normalize_swift(s_addr)
        r_name_sw = normalize_swift(r_name)
        r_addr_sw = normalize_swift(r_addr)

        tp = _get_random_entity()  # potential third-party for memo
        memo, memo_entity_id = _build_memo(
            s_name_sw, s_addr_sw, s_eid,
            r_name_sw, r_addr_sw, r_eid,
            third_party=tp,
        )

        transactions.append({
            "transaction_id": str(uuid.uuid4()),
            "amount": round(random.uniform(100, 1_000_000), 2),
            "currency": _rand_currency(currency_dist),
            "transaction_datetime": _rand_dt(start_date, end_date),
            "sender_name": s_name_sw,
            "sender_address": s_addr_sw,
            "receiver_name": r_name_sw,
            "receiver_address": r_addr_sw,
            "memo": memo,
            "sender_entity_id": s_eid,
            "receiver_entity_id": r_eid,
            "memo_entity_ids": memo_entity_id,
        })

    random.shuffle(transactions)

    # ── Write transactions CSV ────────────────────────────────────────────
    output_path = os.path.join(config["paths"]["processed_dir"], "transactions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pd.DataFrame(transactions).to_csv(output_path, index=False)
    logger.info("Generated %d transactions → %s", len(transactions), output_path)

    # ── Write variation log to processing folder ──────────────────────────
    processing_dir = os.path.join(config["paths"]["data_dir"], "processing")
    os.makedirs(processing_dir, exist_ok=True)
    var_log_path = os.path.join(processing_dir, "variation_log.json")
    with open(var_log_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "total_variations": len(variation_log),
                "gemini_generated": sum(1 for v in variation_log if v["source"] == "gemini"),
                "code_fallback": sum(1 for v in variation_log if v["source"] == "code_fallback"),
                "variations": variation_log,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    logger.info("Wrote %d variation records → %s", len(variation_log), var_log_path)

    # ── Append GEN-xxx faker entities to entity registry ─────────────────
    # Collect every GEN-xxx ID that actually appears in the transactions so
    # the registry has a complete id → name/address index for all rows.
    reg_path = os.path.join(processing_dir, "entity_registry.json")
    if os.path.isfile(reg_path):
        with open(reg_path, "r", encoding="utf-8") as fh:
            registry = json.load(fh)

        # Build a lookup from the pre-generated pool + on-the-fly cache
        faker_by_id: Dict[str, Dict[str, Any]] = {e["entity_id"]: e for e in bg_faker_entities}
        faker_by_id.update(_faker_entity_cache)  # cache wins for on-the-fly entities

        # Collect every GEN-xxx referenced in the transactions CSV
        txn_df = pd.read_csv(output_path)
        referenced_ids: set = set()
        for col in ("sender_entity_id", "receiver_entity_id", "memo_entity_ids"):
            referenced_ids.update(
                txn_df[col].dropna().loc[txn_df[col].str.startswith("GEN-", na=False)]
            )

        # Also catch any GEN-xxx that _get_random_entity() generated on-the-fly
        # (counterparties for wire txns are drawn from _faker_gen, not bg_faker_entities)
        existing_ids = {e["entity_id"] for e in registry["entities"]}
        faker_entries = []
        for eid in sorted(referenced_ids):
            if eid in existing_ids:
                continue
            if eid in faker_by_id:
                src = faker_by_id[eid]
            else:
                src = {"name": "", "address": "", "locale": "", "entity_type": "unknown"}
            faker_entries.append({
                "entity_id": eid,
                "source": "py-script-generated",
                "name": src.get("name", ""),
                "address": src.get("address", ""),
                "entity_type": src.get("entity_type", "unknown"),
                "locale": src.get("locale", ""),
            })

        if faker_entries:
            registry["entities"].extend(faker_entries)
            registry["total_entities"] = len(registry["entities"])
            with open(reg_path, "w", encoding="utf-8") as fh:
                json.dump(registry, fh, indent=2, ensure_ascii=False)
            logger.info(
                "Appended %d GEN-xxx faker entities to registry → %s",
                len(faker_entries), reg_path,
            )

    return output_path, entity_txn_map, variation_log
