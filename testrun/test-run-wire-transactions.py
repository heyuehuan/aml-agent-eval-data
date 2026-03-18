#!/usr/bin/env python3
"""
test-run-wire-transactions.py
=============================
Loads all transactions into an in-memory SQLite database and verifies that
every wire-entity transaction can be recovered by SQL name queries.

Two query strategies tested:
  (A) Exact  — UPPER(sender_name) = UPPER(<canonical entity name>)
               OR UPPER(receiver_name) = UPPER(<canonical entity name>)
               Simulates an analyst who knows only the canonical KYC name.

  (B) Fuzzy  — Same SQL, but the query value is the SWIFT-normalised variation
               name taken from variation_log.json.
               [Cheating: the variation is known from the data generator.
                Simulates using both canonical + all known aliases/variants.]

SQL tricks used:  UPPER() for case-insensitive comparison, LIKE for partial
address substring matching (address column cross-check).

Writes a full Markdown report to test-run-result-wire-transactions.md.

Usage
-----
    cd /path/to/aml-agent-eval-data
    python3 testrun/test-run-wire-transactions.py
"""

from __future__ import annotations

import csv
import json
import sqlite3
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT    = Path(__file__).parent.parent
TXN_CSV = ROOT / "data" / "processed" / "transactions.csv"
VAR_LOG = ROOT / "data" / "processing" / "variation_log.json"
REG_JSON= ROOT / "data" / "processing" / "entity_registry.json"
REPORT  = Path(__file__).parent / "test-run-result-wire-transactions.md"

# ---------------------------------------------------------------------------
# 1. Load source data
# ---------------------------------------------------------------------------
vlog       = json.loads(VAR_LOG.read_text(encoding="utf-8"))
variations = vlog["variations"]

registry    = json.loads(REG_JSON.read_text(encoding="utf-8"))
entity_by_id: dict[str, dict] = {e["entity_id"]: e for e in registry["entities"]}

# Group variations by entity
by_entity: dict[str, list[dict]] = defaultdict(list)
for v in variations:
    by_entity[v["entity_id"]].append(v)

all_expected: set[str] = {v["transaction_id"] for v in variations}

# ---------------------------------------------------------------------------
# 2. Load transactions into SQLite (in-memory)
# ---------------------------------------------------------------------------
conn = sqlite3.connect(":memory:")
conn.row_factory = sqlite3.Row
cur  = conn.cursor()

cur.execute("""
    CREATE TABLE transactions (
        transaction_id      TEXT PRIMARY KEY,
        amount              REAL,
        currency            TEXT,
        transaction_datetime TEXT,
        sender_name         TEXT,
        sender_address      TEXT,
        receiver_name       TEXT,
        receiver_address    TEXT,
        memo                TEXT,
        sender_entity_id    TEXT,
        receiver_entity_id  TEXT,
        memo_entity_ids     TEXT
    )
""")

with open(TXN_CSV, newline="", encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    cur.executemany(
        "INSERT INTO transactions VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                r["transaction_id"],
                float(r["amount"]),
                r["currency"],
                r["transaction_datetime"],
                r["sender_name"],
                r["sender_address"],
                r["receiver_name"],
                r["receiver_address"],
                r["memo"],
                r.get("sender_entity_id") or None,
                r.get("receiver_entity_id") or None,
                r.get("memo_entity_ids") or None,
            )
            for r in reader
        ],
    )
conn.commit()

total_loaded = cur.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
print(f"Loaded {total_loaded} transactions into SQLite.")

# ---------------------------------------------------------------------------
# 3. SQL query templates
# ---------------------------------------------------------------------------
# Strategy A — exact canonical name match (UPPER for case-insensitivity)
EXACT_SQL = """
    SELECT transaction_id FROM transactions
    WHERE  UPPER(sender_name)   = UPPER(:name)
        OR UPPER(receiver_name) = UPPER(:name)
"""

# Strategy B — variation name match (same SQL, different query value)
# "Cheating": we know the variation from the variation log.
VAR_SQL = """
    SELECT transaction_id FROM transactions
    WHERE  UPPER(sender_name)   = UPPER(:name)
        OR UPPER(receiver_name) = UPPER(:name)
"""

# Address cross-check — LIKE substring on address column (supplementary)
ADDR_SQL = """
    SELECT transaction_id FROM transactions
    WHERE  UPPER(sender_address)   LIKE UPPER(:addr_pat)
        OR UPPER(receiver_address) LIKE UPPER(:addr_pat)
"""

# ---------------------------------------------------------------------------
# 4. Run queries and record timing
# ---------------------------------------------------------------------------
entity_results: dict[str, dict] = {}

t0 = time.perf_counter()

for eid, var_entries in by_entity.items():
    expected_ids: set[str] = {v["transaction_id"] for v in var_entries}
    ent = entity_by_id.get(eid, {})
    # Prefer registry name; fall back to variation log entity_name
    orig_name: str = ent.get("name") or var_entries[0].get("entity_name", "")
    orig_addr: str = ent.get("address") or var_entries[0].get("entity_address", "")

    # ── (A) Exact match using canonical entity name ───────────────────────
    cur.execute(EXACT_SQL, {"name": orig_name})
    exact_found: set[str] = {
        row["transaction_id"] for row in cur.fetchall()
    } & expected_ids

    # ── (B) Variation match using swift_variation_name from log ───────────
    seen_names: set[str] = {orig_name.upper()}
    var_found: set[str] = set()
    for v in var_entries:
        vname = v.get("swift_variation_name", "").strip()
        if vname and vname.upper() not in seen_names:
            seen_names.add(vname.upper())
            cur.execute(VAR_SQL, {"name": vname})
            var_found.update(
                row["transaction_id"]
                for row in cur.fetchall()
                if row["transaction_id"] in expected_ids
                and row["transaction_id"] not in exact_found
            )

    # ── Address substring cross-check (supplementary, address-variant roles) ──
    # Uses first token of street number as anchor: e.g. "123 Main St" → "%123%"
    addr_found: set[str] = set()
    addr_token = orig_addr.split(",")[0].strip()  # street + number part
    if addr_token:
        addr_pat = f"%{addr_token}%"
        cur.execute(ADDR_SQL, {"addr_pat": addr_pat})
        addr_found = {
            row["transaction_id"]
            for row in cur.fetchall()
            if row["transaction_id"] in expected_ids
            and row["transaction_id"] not in exact_found
            and row["transaction_id"] not in var_found
        }

    all_found   = exact_found | var_found | addr_found
    missing     = expected_ids - all_found

    entity_results[eid] = {
        "entity_id":   eid,
        "name":        orig_name,
        "entity_type": ent.get("entity_type", "?"),
        "source":      ent.get("source", "?"),
        "wire_variation": ent.get("wire_variation") or var_entries[0].get("wire_variation", "?"),
        "expected":    expected_ids,
        "exact_found": exact_found,
        "var_found":   var_found,
        "addr_found":  addr_found,
        "all_found":   all_found,
        "missing":     missing,
    }

t_total = time.perf_counter() - t0

# ---------------------------------------------------------------------------
# 5. Aggregate totals
# ---------------------------------------------------------------------------
total_expected = len(all_expected)
agg_exact = set().union(*(r["exact_found"] for r in entity_results.values()))
agg_var   = set().union(*(r["var_found"]   for r in entity_results.values()))
agg_addr  = set().union(*(r["addr_found"]  for r in entity_results.values()))
agg_found = set().union(*(r["all_found"]   for r in entity_results.values()))
agg_miss  = all_expected - agg_found

pct_exact = 100 * len(agg_exact) / total_expected if total_expected else 0
pct_total = 100 * len(agg_found) / total_expected if total_expected else 0

# ---------------------------------------------------------------------------
# 6. Variation-type breakdown
# ---------------------------------------------------------------------------
by_vtype: dict[str, dict[str, set]] = defaultdict(lambda: {"expected": set(), "exact": set(), "var": set(), "addr": set()})
for eid, res in entity_results.items():
    for v in by_entity[eid]:
        vtype = v.get("variation_type", "unknown")
        tid   = v["transaction_id"]
        by_vtype[vtype]["expected"].add(tid)
        if tid in res["exact_found"]:
            by_vtype[vtype]["exact"].add(tid)
        elif tid in res["var_found"]:
            by_vtype[vtype]["var"].add(tid)
        elif tid in res["addr_found"]:
            by_vtype[vtype]["addr"].add(tid)

# ---------------------------------------------------------------------------
# 7. Wire-variation role breakdown
# ---------------------------------------------------------------------------
by_wire_var: dict[str, dict[str, set]] = defaultdict(lambda: {"expected": set(), "exact": set(), "var": set(), "addr": set()})
for eid, res in entity_results.items():
    wv = res["wire_variation"]
    for v in by_entity[eid]:
        tid = v["transaction_id"]
        by_wire_var[wv]["expected"].add(tid)
        if tid in res["exact_found"]:
            by_wire_var[wv]["exact"].add(tid)
        elif tid in res["var_found"]:
            by_wire_var[wv]["var"].add(tid)
        elif tid in res["addr_found"]:
            by_wire_var[wv]["addr"].add(tid)

# ---------------------------------------------------------------------------
# 8. Write Markdown report
# ---------------------------------------------------------------------------
lines: list[str] = []

lines += [
    "# Wire Transaction SQL Test Report",
    "",
    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
    f"Database : in-memory SQLite ({total_loaded} rows loaded from `data/processed/transactions.csv`)",
    "",
    "---",
    "",
    "## Summary",
    "",
    "| Metric | Value |",
    "|---|---|",
    f"| Wire transactions expected | **{total_expected}** |",
    f"| Total query time | **{t_total * 1000:.1f} ms** |",
    f"| (A) Exact name match | **{len(agg_exact)}** ({pct_exact:.1f}%) |",
    f"| (B) Fuzzy / variation name match | **{len(agg_var)}** |",
    f"| Address substring cross-check | **{len(agg_addr)}** |",
    f"| **Total found  A ∪ B ∪ addr** | **{len(agg_found)} / {total_expected}** ({pct_total:.1f}%) |",
    f"| Missing | **{len(agg_miss)}** |",
    "",
]

if pct_total == 100.0:
    lines += [
        f"> ✅ **All {total_expected} wire transaction IDs recovered.**  ",
        "> Generated data verified — SQL name matching is complete.",
        "",
    ]
else:
    lines += [
        f"> ⚠️ **{len(agg_miss)} transaction(s) NOT recovered.**",
        "",
    ]

lines += [
    "## Query Strategy",
    "",
    "```sql",
    "-- (A) Exact canonical-name match",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_name)   = UPPER(:canonical_name)",
    "    OR UPPER(receiver_name) = UPPER(:canonical_name);",
    "",
    "-- (B) Fuzzy variation-name match  [cheating: variation known from generator]",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_name)   = UPPER(:swift_variation_name)",
    "    OR UPPER(receiver_name) = UPPER(:swift_variation_name);",
    "",
    "-- Address cross-check (supplementary)",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_address)   LIKE UPPER(:street_token_pattern)",
    "    OR UPPER(receiver_address) LIKE UPPER(:street_token_pattern);",
    "```",
    "",
    "**UPPER()** normalises case so that `Wang Mingming` matches `WANG MINGMING` in the SWIFT-formatted store.  ",
    "**LIKE `%token%`** anchors on the street-number+name portion of the address for the address-variation cross-check.",
    "",
    "---",
    "",
    "## Per-Entity Results",
    "",
    "| Entity ID | Name | Wire Role | Expected | (A) Exact | (B) Fuzzy | (addr) | Total | Missing |",
    "|---|---|---|---|---|---|---|---|---|",
]

for eid, r in sorted(entity_results.items()):
    total_str   = f"{len(r['all_found'])}/{len(r['expected'])}"
    missing_str = str(len(r["missing"])) if r["missing"] else "—"
    lines.append(
        f"| `{eid}` | {r['name']} | `{r['wire_variation']}` | {len(r['expected'])} "
        f"| {len(r['exact_found'])} | {len(r['var_found'])} | {len(r['addr_found'])} "
        f"| {total_str} | {missing_str} |"
    )

lines += [
    "",
    "---",
    "",
    "## Variation-Type Breakdown",
    "",
    "Shows how each SQL strategy handles each variation type.",
    "",
    "| `variation_type` | Count | (A) Exact | (B) Fuzzy | (addr) | Missing |",
    "|---|---|---|---|---|---|",
]
for vtype, counts in sorted(by_vtype.items()):
    n  = len(counts["expected"])
    ne = len(counts["exact"])
    nv = len(counts["var"])
    na = len(counts["addr"])
    nm = n - ne - nv - na
    miss_str = str(nm) if nm else "—"
    lines.append(f"| `{vtype}` | {n} | {ne} | {nv} | {na} | {miss_str} |")

lines += [
    "",
    "---",
    "",
    "## Wire-Variation Role Breakdown",
    "",
    "| Entity role | Count | (A) Exact | (B) Fuzzy | (addr) | Missing |",
    "|---|---|---|---|---|---|",
]
for wv, counts in sorted(by_wire_var.items()):
    n  = len(counts["expected"])
    ne = len(counts["exact"])
    nv = len(counts["var"])
    na = len(counts["addr"])
    nm = n - ne - nv - na
    miss_str = str(nm) if nm else "—"
    lines.append(f"| `{wv}` | {n} | {ne} | {nv} | {na} | {miss_str} |")

lines += ["", "---", ""]

if agg_miss:
    lines += [
        f"## Missing Transaction IDs  ({len(agg_miss)})",
        "",
        "| Transaction ID | Entity | Variation type | Stored sender name | Stored receiver name |",
        "|---|---|---|---|---|",
    ]
    txn_rows = {
        r["transaction_id"]: r
        for r in csv.DictReader(open(TXN_CSV, newline="", encoding="utf-8"))
    }
    for tid in sorted(agg_miss):
        v   = next((x for x in variations if x["transaction_id"] == tid), {})
        row = txn_rows.get(tid, {})
        lines.append(
            f"| `{tid[:16]}…` | `{v.get('entity_id','')}` "
            f"| `{v.get('variation_type','')}` "
            f"| {row.get('sender_name','')} "
            f"| {row.get('receiver_name','')} |"
        )
    lines += [""]
else:
    lines += ["## Missing Transaction IDs", "", "_None — 100 % recovered._", ""]

lines += [
    "---",
    "",
    "*Report generated by `testrun/test-run-wire-transactions.py`*",
]

REPORT.write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------------------
# 9. Console summary
# ---------------------------------------------------------------------------
print()
print("=" * 62)
print("  Wire Transaction SQL Test Results")
print("=" * 62)
print(f"  Total loaded      : {total_loaded} transactions in SQLite")
print(f"  Wire expected     : {total_expected} transactions")
print(f"  Query time        : {t_total * 1000:.1f} ms")
print()
print(f"  (A) Exact match   : {len(agg_exact):>4} / {total_expected}  ({pct_exact:.1f}%)")
print(f"  (B) Fuzzy / var.  : {len(agg_var):>4} additional")
print(f"      Address check  : {len(agg_addr):>4} additional")
print(f"  ─────────────────────────────────")
print(f"  Total A ∪ B ∪ addr: {len(agg_found):>4} / {total_expected}  ({pct_total:.1f}%)")
print(f"  Missing           : {len(agg_miss)}")
print()
if agg_miss:
    print("  ⚠  Missing IDs:")
    for tid in sorted(agg_miss):
        v = next((x for x in variations if x["transaction_id"] == tid), {})
        print(f"     {tid}  [{v.get('entity_id','')}  {v.get('variation_type','')}]")
else:
    print("  ✅  All wire transaction IDs recovered.")
print()
print(f"  Report → {REPORT}")
print()
