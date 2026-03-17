"""Quick sanity-check: cross-reference variation_log.json with transactions.csv."""
import csv
import json

with open("data/processing/variation_log.json", "r", encoding="utf-8") as f:
    vlog = json.load(f)

# variation_log has structure: {"total_variations": int, ..., "variations": [...]}
variations = vlog.get("variations", [])
wire_txn_ids = {e["transaction_id"] for e in variations if "transaction_id" in e}
print(f"Wire entity transactions: {len(wire_txn_ids)}")

with open("data/processed/transactions.csv", "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

wire_rows = [r for r in rows if r['transaction_id'] in wire_txn_ids]
print(f'Wire rows found in CSV: {len(wire_rows)}')

s_empty = [r for r in wire_rows if not r['sender_entity_id']]
r_empty = [r for r in wire_rows if not r['receiver_entity_id']]
m_empty = [r for r in wire_rows if not r['memo_entity_ids']]
print(f'Wire rows: sender_entity_id empty: {len(s_empty)}')
print(f'Wire rows: receiver_entity_id empty: {len(r_empty)}')
print(f'Wire rows: memo_entity_ids empty: {len(m_empty)}/{len(wire_rows)}')

for r in wire_rows[:5]:
    print(f"  txn={r['transaction_id'][:8]} sender={r['sender_entity_id']} receiver={r['receiver_entity_id']} memo={r['memo_entity_ids']}")

# Also check overall non-wire rows
bg_rows = [r for r in rows if r['transaction_id'] not in wire_txn_ids]
print(f'\nBackground transactions: {len(bg_rows)}')
bs = sum(1 for r in bg_rows if not r['sender_entity_id'])
br = sum(1 for r in bg_rows if not r['receiver_entity_id'])
bm = sum(1 for r in bg_rows if not r['memo_entity_ids'])
print(f'BG: sender_entity_id empty: {bs}')
print(f'BG: receiver_entity_id empty: {br}')
print(f'BG: memo_entity_ids empty: {bm}')
