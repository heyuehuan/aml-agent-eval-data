# AML Agent Evaluation Data

This repository generates evaluation datasets for **AML (Anti-Money Laundering) Agent Evaluation**.  
The datasets support development, testing, and benchmarking of AML agents across a range of investigation tasks and scenarios.

The repository produces:

- **Input data** used by AML agents during investigations (e.g., watch lists, transaction data)
- **Expected outputs** used to evaluate the correctness and quality of agent responses

These datasets enable systematic evaluation of agent capabilities such as entity search, transaction analysis, external information retrieval, and report generation.

---

## Quick Start

### Prerequisites

- Python 3.10+
- A GCP project with Vertex AI API enabled
- A GCP service-account key with access to Vertex AI

### Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure credentials — copy the example files and fill in real values
cp .env.example .env           # set GCP_PROJECT_ID, GCP_CREDENTIALS_PATH
cp config.yaml.example config.yaml  # adjust data-generation parameters if needed

# 3. Verify setup
python health_check.py         # full check (requires GCP connectivity)
python health_check.py --skip-llm  # config + credentials only

# 4. Run the pipeline
python main.py
python main.py --skip-gemini   # run without Gemini (uses code-based fallbacks)

# 5. Validate outputs
python generated_data_check.py
```

---

## AML Agent

The AML agent is designed with the following core functionalities.

### (1) Knowledge Base and Internal Watch Lists

The agent searches internal knowledge bases and watch lists to identify potential matches for individuals or entities.

The knowledge base currently includes:

- Canada Sanctions List
- US OFAC Sanctions List
- US FBI Most Wanted List
- Toronto Police Most Wanted List

The structure is intentionally flexible and designed to support **embedding-based retrieval and semantic search**.  
It can be extended to include additional data sources such as PEP lists, internal customer records, adverse media datasets, and other compliance or risk intelligence sources.

### (2) Open Search

Open-source intelligence search is a critical step in many AML investigations.

The AML agent integrates the following open-search capability:

- **Google Search** (via **Gemini Grounded Search**)

This allows the agent to retrieve publicly available information that may help validate identities, uncover risk signals, or provide additional investigation context.

### (3) Transaction Database

Transaction analysis is central to AML investigations and supports the principle of **"follow the money."**

The AML agent interacts with a **synthetic wire transaction database**. The agent can query this database to identify:

- matches between entities and transaction participants
- suspicious transaction patterns
- relevant transaction histories

Transaction search results can be combined with information from the **knowledge base** and **open search** to support a more comprehensive investigation.

### (4) Reporting

The AML agent generates investigation reports based on findings gathered from knowledge base searches, open-source intelligence, and transaction analysis.

---

![AML Agent Flow Diagram](figures/aml_agent.png)

## Data for Building Agent and Evaluation

### Source

- `data/source/processed_entities.csv` — Processed entities from Open Sanctions and Toronto Police Most Wanted List. Used to build the knowledge base.
- `data/source/KYC_with_ground_truth_embedding.xlsx` — Manually prepared dataset containing open-search results for a subset of entities. Used to evaluate open-search capability. Note: this dataset was collected around mid-2025; open-search results may change over time.
- `data/source/sanction_ner_insight.md` — Design notes on name-variation strategies derived from sanction NER analysis.

### Processed Data (Generated)

The main output of this repository — core datasets for building and evaluating the AML agent:

- `data/processed/internal_kb_watchlist.json` — Knowledge base structured for embedding-based retrieval and semantic search.
- `data/processed/transactions.csv` — Synthetic wire transaction data with columns:
  `transaction_id`, `amount`, `currency`, `transaction_datetime`, `sender_name`, `sender_address`, `receiver_name`, `receiver_address`, `memo`, `sender_entity_id`, `receiver_entity_id`, `memo_entity_ids`

### Test Cases (Generated)

Test cases for evaluating AML agent performance across its core functionalities:

- `data/test_cases/test_cases.csv` — Test cases with columns:
  `test_case_id`, `test_case_entity_id`, `test_case_info_input`, `test_case_details`, `expected_kb_watchlist_matches`, `expected_open_search_results`, `expected_transaction_matches`, `expected_transaction_matches_details`
- `data/test_cases/test_cases_config.json` — Configuration metadata for each test case (minimum variation counts, transaction requirements, etc.)

### Intermediate (Generated)

- `data/processing/entity_registry.json` — Universal entity ID/name/address index
- `data/processing/variation_log.json` — Audit trail of all name/address variations applied to transactions

---

## Project Structure

```
main.py                         # End-to-end pipeline entry point
health_check.py                 # GCP / Vertex AI connectivity check
generated_data_check.py         # Validate generated output files
_check.py                       # Quick cross-reference sanity check
config.yaml.example             # Configuration template
.env.example                    # Environment variable template
requirements.txt                # Python dependencies
src/
  gemini_client.py              # Vertex AI / Gemini client with token tracking
  build_kb_watchlist.py         # Step 1: Build KB from source entities
  build_test_cases.py           # Step 2: Build test cases from KYC data
  generate_transactions.py      # Step 3: Generate synthetic wire transactions
  faker_entity_gen.py           # Locale-aware synthetic entity generator
  prompts/
    variation_gen.txt            # Prompt: Gemini name/address variation
    open_search_extraction.txt   # Prompt: Extract key findings from open-source data
data/
  source/                       # Input source files (committed)
  processed/                    # Generated outputs (gitignored)
  processing/                   # Intermediate files (gitignored)
  test_cases/                   # Generated test cases (committed)
testrun/                        # Integration test scripts and reports
```
