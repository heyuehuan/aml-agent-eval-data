# Lessons from Sanction NER for Synthetic Wire Dataset

This note summarizes key lessons learned from the **Sanction NER dataset** from the NLP team and how they inform the design of the **synthetic wire transaction dataset** used for AML agent building and evaluation.

The primary goal of the wire dataset is **focal-party retrieval**:  
given a name, alias, or address, the system should reliably retrieve related transactions.

---

# Core Design Principle: Retrieval First

Unlike the sanction NER dataset (which prioritizes entity labeling diversity), the wire dataset should prioritize:

- **entity matchability**
- **controlled variations**
- **traceable identity linkage**

Generation should focus on ensuring that queries using realistic name variations still return the correct wires.

---

# Controlled Name Variations

Variation should be **limited and realistic**, not unrestricted.

Recommended mutation budget:

- **Few edits per variant**

Common mutation types observed in the sanction dataset:

- abbreviation (`CORPORATION → CORP`)
- truncation (`INTERNATIONAL → INTL`)
- token removal
- minor typos
- punctuation normalization
- transliteration
- roman numeral swaps

---

# Recommended Variation Distribution

For robust retrieval testing:

| Variant Type    | Target Share |
| --------------- | ------------ |
| Exact canonical | 35–45%       |
| Mild variants   | 40–50%       |
| Hard variants   | 10–20%       |

Hard variants should exist but remain limited so retrieval quality does not collapse.

---

# Field Importance for Retrieval

For wire transaction search, field importance should be:

1. **Party names and entity IDs**
2. **Memo references**
3. **Address information**

Address details can remain **compact or optional** unless required by a scenario.

---

# Memo Design Principles

Memos help improve discoverability and should often contain:

- focal-party name or alias fragments
- operational tokens
