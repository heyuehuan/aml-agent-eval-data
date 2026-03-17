"""Faker-based synthetic entity generator for AML evaluation data.

Uses locale weights from ``config["datagen"]["entity_config"]["py_generator_locales"]``
to produce realistic, locale-appropriate names and addresses.

Each generated entity receives a universally unique ``entity_id`` so that it
can be tracked through the full pipeline (transactions, variation log, entity
registry).
"""

from __future__ import annotations

import random
import uuid
from typing import Any, Callable, Dict, List, Optional

from faker import Faker

# ---------------------------------------------------------------------------
# Locale helpers
# ---------------------------------------------------------------------------

# Fallback locales used when config specifies the catch-all "other" key
_OTHER_LOCALES = ["de_DE", "ja_JP", "es_MX", "zh_TW", "ko_KR"]

# Best-effort mapping: ISO-3166-1 alpha-2 country/nationality → Faker locale
_NATIONALITY_TO_LOCALE: Dict[str, str] = {
    "US": "en_US",
    "CA": "en_CA",
    "GB": "en_GB",
    "AU": "en_AU",
    "FR": "fr_FR",
    "DE": "de_DE",
    "JP": "ja_JP",
    "CN": "zh_CN",
    "TW": "zh_TW",
    "MX": "es_MX",
    "ES": "es_ES",
    "CO": "es_CO",
    "AR": "es_AR",
    "KR": "ko_KR",
    "IT": "it_IT",
    "PT": "pt_PT",
    "BR": "pt_BR",
    "NL": "nl_NL",
    "PL": "pl_PL",
    "SE": "sv_SE",
    "NO": "no_NO",
    "DK": "da_DK",
    "FI": "fi_FI",
    "CZ": "cs_CZ",
    "HU": "hu_HU",
    "RO": "ro_RO",
    "RU": "ru_RU",
    "UK": "uk_UA",  # note: UK in some lists = Ukraine
}

_DEFAULT_LOCALE = "en_CA"


def _safe_faker(locale: str) -> Faker:
    """Return a Faker instance for *locale*, falling back to ``en_CA``."""
    try:
        f = Faker(locale)
        # Quick sanity-check: ensure basic providers work
        _ = f.name()
        return f
    except Exception:
        return Faker(_DEFAULT_LOCALE)


# ---------------------------------------------------------------------------
# Generator factory
# ---------------------------------------------------------------------------


def make_faker_generator(
    locales_cfg: Dict[str, float],
) -> Callable[..., Dict[str, Any]]:
    """Return a callable that produces one random synthetic entity dict.

    Parameters
    ----------
    locales_cfg:
        Mapping of Faker locale string → probability weight, plus the
        special key ``"other"`` for a spread of miscellaneous locales.

    Returns
    -------
    Callable
        ``gen(prefer_company=None) -> dict`` with fields::

            entity_id   str   "GEN-<12-hex>"
            name        str   locale-appropriate name
            address     str   locale-appropriate address (newlines replaced)
            locale      str   Faker locale used
            entity_type str   "individual" or "company"
            aliases     list  always empty for generated entities
    """
    weighted: List[tuple[float, Faker, str]] = []

    for locale, weight in locales_cfg.items():
        if locale == "other":
            per = float(weight) / len(_OTHER_LOCALES)
            for ol in _OTHER_LOCALES:
                weighted.append((per, _safe_faker(ol), ol))
        else:
            weighted.append((float(weight), _safe_faker(locale), locale))

    total = sum(w for w, _, _ in weighted)
    weights_norm = [w / total for w, _, _ in weighted]
    fakers_locales = [(f, lc) for _, f, lc in weighted]

    def _gen(prefer_company: Optional[bool] = None) -> Dict[str, Any]:
        faker, locale = random.choices(fakers_locales, weights=weights_norm)[0]

        is_company = (random.random() < 0.25) if prefer_company is None else prefer_company
        if is_company:
            name = faker.company()
            entity_type = "company"
        else:
            name = faker.name()
            entity_type = "individual"

        address = faker.address().replace("\n", ", ")

        return {
            "entity_id": f"GEN-{uuid.uuid4().hex[:12]}",
            "name": name,
            "address": address,
            "locale": locale,
            "entity_type": entity_type,
            "aliases": [],
        }

    return _gen


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------


def generate_faker_entities(config: Dict[str, Any], n: int) -> List[Dict[str, Any]]:
    """Generate *n* synthetic entities using the locale weights in *config*.

    Parameters
    ----------
    config:
        Full pipeline config dict (reads
        ``datagen.entity_config.py_generator_locales``).
    n:
        Number of entities to produce.

    Returns
    -------
    list[dict]
        Each dict has the fields described in :func:`make_faker_generator`.
    """
    locales_cfg: Dict[str, float] = (
        config.get("datagen", {})
        .get("entity_config", {})
        .get("py_generator_locales", {"en_CA": 0.60, "en_US": 0.40})
    )
    gen = make_faker_generator(locales_cfg)
    return [gen() for _ in range(n)]


# ---------------------------------------------------------------------------
# Single-entity address generation (for enriching existing entity dicts)
# ---------------------------------------------------------------------------


def faker_address_for_entity(
    entity: Dict[str, Any],
    locales_cfg: Dict[str, float],
    default_locale: str = _DEFAULT_LOCALE,
) -> tuple[str, str]:
    """Generate a Faker address (and record the locale used) for *entity*.

    Infers the best locale from ``entity["locale"]`` or ``entity["nationality"]``,
    falling back to *default_locale*.

    Returns
    -------
    (address, locale_used)
    """
    locale = entity.get("locale")
    if not locale:
        nat = (entity.get("nationality") or "").upper()
        locale = _NATIONALITY_TO_LOCALE.get(nat, default_locale)

    # Verify locale is in the configured set; fall back otherwise
    configured = set(locales_cfg.keys()) - {"other"}
    if locale not in configured:
        # Use the primary (highest-weight) configured locale
        locale = max(
            [(lc, w) for lc, w in locales_cfg.items() if lc != "other"],
            key=lambda t: t[1],
            default=(default_locale, 1.0),
        )[0]

    faker = _safe_faker(locale)
    address = faker.address().replace("\n", ", ")
    return address, locale
