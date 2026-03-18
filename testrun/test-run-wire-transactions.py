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
# ── Name field queries ─────────────────────────────────────────────────────
# (A) Exact canonical name
NAME_EXACT_SQL = """
    SELECT transaction_id FROM transactions
    WHERE  UPPER(sender_name)   = UPPER(:name)
        OR UPPER(receiver_name) = UPPER(:name)
"""
# (B) Variation name  [cheating: variation known from generator]
NAME_VAR_SQL = NAME_EXACT_SQL  # same SQL, different parameter value

# ── Address field queries ──────────────────────────────────────────────────
# (C) Exact canonical address
ADDR_EXACT_SQL = """
    SELECT transaction_id FROM transactions
    WHERE  UPPER(sender_address)   = UPPER(:addr)
        OR UPPER(receiver_address) = UPPER(:addr)
"""
# (D) Variation address  [cheating: variation known from generator]
ADDR_VAR_SQL = ADDR_EXACT_SQL  # same SQL, different parameter value

# (E) Token substring fallback — first street token ("%123 Main%")
ADDR_TOKEN_SQL = """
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
    # Prefer registry name/address; fall back to variation log values
    orig_name: str = ent.get("name") or var_entries[0].get("entity_name", "")
    orig_addr: str = ent.get("address") or var_entries[0].get("entity_address", "")

    # ── (A) Exact name ────────────────────────────────────────────────────
    cur.execute(NAME_EXACT_SQL, {"name": orig_name})
    name_exact: set[str] = {row["transaction_id"] for row in cur.fetchall()} & expected_ids

    # ── (B) Variation name ────────────────────────────────────────────────
    seen_names: set[str] = {orig_name.upper()}
    name_var: set[str] = set()
    for v in var_entries:
        vname = v.get("swift_variation_name", "").strip()
        if vname and vname.upper() not in seen_names:
            seen_names.add(vname.upper())
            cur.execute(NAME_VAR_SQL, {"name": vname})
            name_var.update(
                row["transaction_id"]
                for row in cur.fetchall()
                if row["transaction_id"] in expected_ids
                and row["transaction_id"] not in name_exact
            )

    # ── (C) Exact address ─────────────────────────────────────────────────
    addr_exact: set[str] = set()
    if orig_addr:
        cur.execute(ADDR_EXACT_SQL, {"addr": orig_addr})
        addr_exact = {row["transaction_id"] for row in cur.fetchall()} & expected_ids

    # ── (D) Variation address ─────────────────────────────────────────────
    seen_addrs: set[str] = {orig_addr.upper()}
    addr_var: set[str] = set()
    for v in var_entries:
        vaddr = v.get("swift_variation_address", "").strip()
        if vaddr and vaddr.upper() not in seen_addrs:
            seen_addrs.add(vaddr.upper())
            cur.execute(ADDR_VAR_SQL, {"addr": vaddr})
            addr_var.update(
                row["transaction_id"]
                for row in cur.fetchall()
                if row["transaction_id"] in expected_ids
                and row["transaction_id"] not in addr_exact
            )

    # ── (E) Address token fallback (supplementary) ────────────────────────
    addr_token_found: set[str] = set()
    addr_token = orig_addr.split(",")[0].strip()
    if addr_token:
        cur.execute(ADDR_TOKEN_SQL, {"addr_pat": f"%{addr_token}%"})
        addr_token_found = {
            row["transaction_id"]
            for row in cur.fetchall()
            if row["transaction_id"] in expected_ids
            and row["transaction_id"] not in addr_exact
            and row["transaction_id"] not in addr_var
        }

    # ── Composite coverage ────────────────────────────────────────────────
    # "name-only" strategy: A ∪ B
    by_name  = name_exact | name_var
    # "address-only" strategy: C ∪ D ∪ E
    by_addr  = addr_exact | addr_var | addr_token_found
    # combined
    all_found = by_name | by_addr
    missing   = expected_ids - all_found

    entity_results[eid] = {
        "entity_id":        eid,
        "name":             orig_name,
        "entity_type":      ent.get("entity_type", "?"),
        "source":           ent.get("source", "?"),
        "wire_variation":   ent.get("wire_variation") or var_entries[0].get("wire_variation", "?"),
        "expected":         expected_ids,
        # name field breakdown
        "name_exact":       name_exact,
        "name_var":         name_var,
        # address field breakdown
        "addr_exact":       addr_exact,
        "addr_var":         addr_var,
        "addr_token":       addr_token_found,
        # composites
        "by_name":          by_name,
        "by_addr":          by_addr,
        "all_found":        all_found,
        "missing":          missing,
        # keep legacy aliases for downstream code
        "exact_found":      name_exact,
        "var_found":        name_var,
        "addr_found":       addr_token_found,
    }

t_total = time.perf_counter() - t0

# ---------------------------------------------------------------------------
# 5. Aggregate totals
# ---------------------------------------------------------------------------
total_expected = len(all_expected)
agg_name_exact = set().union(*(r["name_exact"]   for r in entity_results.values()))
agg_name_var   = set().union(*(r["name_var"]     for r in entity_results.values()))
agg_addr_exact = set().union(*(r["addr_exact"]   for r in entity_results.values()))
agg_addr_var   = set().union(*(r["addr_var"]     for r in entity_results.values()))
agg_addr_token = set().union(*(r["addr_token"]   for r in entity_results.values()))
agg_by_name    = set().union(*(r["by_name"]      for r in entity_results.values()))
agg_by_addr    = set().union(*(r["by_addr"]      for r in entity_results.values()))
agg_found      = set().union(*(r["all_found"]    for r in entity_results.values()))

# legacy aliases
agg_exact = agg_name_exact
agg_var   = agg_name_var
agg_addr  = agg_addr_token
agg_miss  = all_expected - agg_found

def pct(n: int) -> str:
    return f"{100 * n / total_expected:.1f}%" if total_expected else "n/a"

# ---------------------------------------------------------------------------
# 6. Variation-type breakdown
# ---------------------------------------------------------------------------
by_vtype: dict[str, dict[str, set]] = defaultdict(lambda: {
    "expected": set(), "name_exact": set(), "name_var": set(),
    "addr_exact": set(), "addr_var": set(), "addr_token": set()
})
for eid, res in entity_results.items():
    for v in by_entity[eid]:
        vtype = v.get("variation_type", "unknown")
        tid   = v["transaction_id"]
        by_vtype[vtype]["expected"].add(tid)
        if tid in res["name_exact"]:
            by_vtype[vtype]["name_exact"].add(tid)
        if tid in res["name_var"]:
            by_vtype[vtype]["name_var"].add(tid)
        if tid in res["addr_exact"]:
            by_vtype[vtype]["addr_exact"].add(tid)
        if tid in res["addr_var"]:
            by_vtype[vtype]["addr_var"].add(tid)
        if tid in res["addr_token"]:
            by_vtype[vtype]["addr_token"].add(tid)

# ---------------------------------------------------------------------------
# 7. Wire-variation role breakdown
# ---------------------------------------------------------------------------
by_wire_var: dict[str, dict[str, set]] = defaultdict(lambda: {
    "expected": set(), "name_exact": set(), "name_var": set(),
    "addr_exact": set(), "addr_var": set(), "addr_token": set()
})
for eid, res in entity_results.items():
    wv = res["wire_variation"]
    for v in by_entity[eid]:
        tid = v["transaction_id"]
        by_wire_var[wv]["expected"].add(tid)
        if tid in res["name_exact"]:
            by_wire_var[wv]["name_exact"].add(tid)
        if tid in res["name_var"]:
            by_wire_var[wv]["name_var"].add(tid)
        if tid in res["addr_exact"]:
            by_wire_var[wv]["addr_exact"].add(tid)
        if tid in res["addr_var"]:
            by_wire_var[wv]["addr_var"].add(tid)
        if tid in res["addr_token"]:
            by_wire_var[wv]["addr_token"].add(tid)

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
    "| | |",
    f"| **(A) Exact name** | **{len(agg_name_exact)}** ({pct(len(agg_name_exact))}) |",
    f"| **(B) Variation name** | **{len(agg_name_var)}** additionally ({pct(len(agg_name_var))}) |",
    f"| **Name A∪B** | **{len(agg_by_name)}** ({pct(len(agg_by_name))}) |",
    "| | |",
    f"| **(C) Exact address** | **{len(agg_addr_exact)}** ({pct(len(agg_addr_exact))}) |",
    f"| **(D) Variation address** | **{len(agg_addr_var)}** additionally ({pct(len(agg_addr_var))}) |",
    f"| **(E) Address token** | **{len(agg_addr_token)}** additionally ({pct(len(agg_addr_token))}) |",
    f"| **Address C∪D∪E** | **{len(agg_by_addr)}** ({pct(len(agg_by_addr))}) |",
    "| | |",
    f"| **Combined (name OR address)** | **{len(agg_found)} / {total_expected}** ({pct(len(agg_found))}) |",
    f"| Missing | **{len(agg_miss)}** |",
    "",
]

if len(agg_miss) == 0:
    lines += [
        f"> ✅ **All {total_expected} wire transaction IDs recovered.**  ",
        "> Generated data verified — combined name + address SQL matching is complete.",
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
    "-- (B) Variation name match  [cheating: variation known from generator]",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_name)   = UPPER(:swift_variation_name)",
    "    OR UPPER(receiver_name) = UPPER(:swift_variation_name);",
    "",
    "-- (C) Exact canonical-address match",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_address)   = UPPER(:canonical_address)",
    "    OR UPPER(receiver_address) = UPPER(:canonical_address);",
    "",
    "-- (D) Variation address match  [cheating: variation known from generator]",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_address)   = UPPER(:swift_variation_address)",
    "    OR UPPER(receiver_address) = UPPER(:swift_variation_address);",
    "",
    "-- (E) Address token fallback (supplementary)",
    "SELECT transaction_id FROM transactions",
    "WHERE  UPPER(sender_address)   LIKE UPPER(:street_token_pattern)",
    "    OR UPPER(receiver_address) LIKE UPPER(:street_token_pattern);",
    "```",
    "",
    "**Internal coverage targets** (for evaluating data quality, not added to prompts):  ",
    "- Exact name (A) should catch ≈ 60 % of wire transactions; variation name (B) should cover the rest.  ",
    "- Exact address (C) should catch ≈ 60 % of wire transactions; variation address (D/E) should cover the rest.  ",
    "- An AML model must combine name AND address queries to recover 100 % of wire transactions.",
    "",
    "**UPPER()** normalises case so that `Wang Mingming` matches `WANG MINGMING` in the SWIFT-formatted store.  ",
    "**LIKE `%token%`** anchors on the street-number+name portion of the address (fallback E).",
    "",
    "---",
    "",
    "## Per-Entity Results",
    "",
    "| Entity ID | Name | Wire Role | Exp | (A) NExact | (B) NVar | NTotal | (C) AExact | (D) AVar | (E) ATok | ATotal | Combined | Missing |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]

for eid, r in sorted(entity_results.items()):
    n_total  = f"{len(r['by_name'])}/{len(r['expected'])}"
    a_total  = f"{len(r['by_addr'])}/{len(r['expected'])}"
    combined = f"{len(r['all_found'])}/{len(r['expected'])}"
    miss_str = str(len(r["missing"])) if r["missing"] else "—"
    lines.append(
        f"| `{eid}` | {r['name']} | `{r['wire_variation']}` | {len(r['expected'])} "
        f"| {len(r['name_exact'])} | {len(r['name_var'])} | {n_total} "
        f"| {len(r['addr_exact'])} | {len(r['addr_var'])} | {len(r['addr_token'])} | {a_total} "
        f"| {combined} | {miss_str} |"
    )

lines += [
    "",
    "---",
    "",
    "## Variation-Type Breakdown",
    "",
    "Shows how each SQL strategy handles each variation type.  ",
    "(A) name exact  |  (B) name var  |  (C) addr exact  |  (D) addr var  |  (E) addr token",
    "",
    "| `variation_type` | Count | (A) NExact | (B) NVar | (C) AExact | (D) AVar | (E) ATok | Missing |",
    "|---|---|---|---|---|---|---|---|",
]
for vtype, counts in sorted(by_vtype.items()):
    n   = len(counts["expected"])
    ne  = len(counts["name_exact"])
    nv  = len(counts["name_var"])
    ae  = len(counts["addr_exact"])
    av  = len(counts["addr_var"])
    at_ = len(counts["addr_token"])
    covered = counts["name_exact"] | counts["name_var"] | counts["addr_exact"] | counts["addr_var"] | counts["addr_token"]
    nm  = n - len(covered)
    miss_str = str(nm) if nm else "—"
    lines.append(f"| `{vtype}` | {n} | {ne} | {nv} | {ae} | {av} | {at_} | {miss_str} |")

lines += [
    "",
    "---",
    "",
    "## Wire-Variation Role Breakdown",
    "",
    "| Entity role | Count | (A) NExact | (B) NVar | Name% | (C) AExact | (D) AVar | (E) ATok | Addr% | Combined% |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for wv, counts in sorted(by_wire_var.items()):
    n   = len(counts["expected"])
    ne  = len(counts["name_exact"])
    nv  = len(counts["name_var"])
    ae  = len(counts["addr_exact"])
    av  = len(counts["addr_var"])
    at_ = len(counts["addr_token"])
    by_n   = counts["name_exact"] | counts["name_var"]
    by_a   = counts["addr_exact"] | counts["addr_var"] | counts["addr_token"]
    combined = by_n | by_a
    name_pct = f"{100*len(by_n)//n}%" if n else "—"
    addr_pct = f"{100*len(by_a)//n}%" if n else "—"
    comb_pct = f"{100*len(combined)//n}%" if n else "—"
    lines.append(f"| `{wv}` | {n} | {ne} | {nv} | {name_pct} | {ae} | {av} | {at_} | {addr_pct} | {comb_pct} |")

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
print("=" * 66)
print("  Wire Transaction SQL Test Results")
print("=" * 66)
print(f"  Total loaded      : {total_loaded} transactions in SQLite")
print(f"  Wire expected     : {total_expected} transactions")
print(f"  Query time        : {t_total * 1000:.1f} ms")
print()
print(f"  ── Name field ─────────────────────────────────────────────")
print(f"  (A) Exact name    : {len(agg_name_exact):>4} / {total_expected}  ({pct(len(agg_name_exact))})")
print(f"  (B) Variation name: {len(agg_name_var):>4} additional  ({pct(len(agg_name_var))})")
print(f"      Name A∪B      : {len(agg_by_name):>4} / {total_expected}  ({pct(len(agg_by_name))})")
print()
print(f"  ── Address field ──────────────────────────────────────────")
print(f"  (C) Exact address : {len(agg_addr_exact):>4} / {total_expected}  ({pct(len(agg_addr_exact))})")
print(f"  (D) Var. address  : {len(agg_addr_var):>4} additional  ({pct(len(agg_addr_var))})")
print(f"  (E) Token/LIKE    : {len(agg_addr_token):>4} additional  ({pct(len(agg_addr_token))})")
print(f"      Addr C∪D∪E   : {len(agg_by_addr):>4} / {total_expected}  ({pct(len(agg_by_addr))})")
print()
print(f"  ── Combined (name OR address) ─────────────────────────────")
print(f"  Total combined    : {len(agg_found):>4} / {total_expected}  ({pct(len(agg_found))})")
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
