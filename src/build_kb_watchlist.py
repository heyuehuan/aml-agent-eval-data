"""
Build internal knowledge base / watchlist JSON from processed_entities.csv.

Output: data/processed/internal_kb_watchlist.json
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _parse_description(description: str) -> Dict[str, str]:
    """Parse a free-text entity description into key-value fields."""
    fields: Dict[str, str] = {}
    if not isinstance(description, str):
        return fields
    lines = description.split("\n")
    for line in lines[1:]:  # skip first line (source name)
        if ":" in line:
            key, _, value = line.partition(":")
            key, value = key.strip(), value.strip()
            if key and value:
                fields[key] = value
    return fields


def _parse_aliases(alias_str: str | None) -> List[str]:
    """Split an alias string (delimiters: / ; a.k.a.) into a list."""
    if not alias_str:
        return []
    parts = re.split(r"[/;]|a\.k\.a\.", alias_str)
    return [p.strip() for p in parts if p.strip()]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_kb_watchlist(config: Dict[str, Any]) -> str:
    """Build ``internal_kb_watchlist.json`` from source entities.

    Returns the output file path.
    """
    source_dir = config["paths"]["source_dir"]
    processed_dir = config["paths"]["processed_dir"]

    input_path = os.path.join(source_dir, "processed_entities.csv")
    output_path = os.path.join(processed_dir, "internal_kb_watchlist.json")

    logger.info("Reading entities from %s", input_path)
    df = pd.read_csv(input_path)

    kb_entries: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        parsed = _parse_description(row.get("Description", ""))
        entry = {
            "entity_id": row["ID"],
            "name": row["Name"],
            "source": row["Source"],
            "type": parsed.get("Type", "Unknown"),
            "gender": parsed.get("Gender"),
            "date_of_birth": parsed.get("Date of Birth"),
            "birth_place": parsed.get("Birth Place", parsed.get("Place of Birth")),
            "nationality": parsed.get("Nationality"),
            "aliases": _parse_aliases(parsed.get("Alias")),
            "source_url": parsed.get("Source URL"),
            "notes": parsed.get("Notes"),
            "description": row["Description"],
        }
        kb_entries.append(entry)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(kb_entries, fh, indent=2, ensure_ascii=False)

    logger.info("Wrote %d entities to %s", len(kb_entries), output_path)
    return output_path


if __name__ == "__main__":
    import yaml

    logging.basicConfig(level=logging.INFO)
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    build_kb_watchlist(cfg)
