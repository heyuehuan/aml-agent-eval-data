# AML Agent Evaluation Data

This repository contains evaluation datasets for **AML Agent Evaluation**.  
The datasets are designed to support the development, testing, and benchmarking of AML agents across a range of investigation tasks and scenarios.

The repository includes:

- **Input data** used by AML agents during investigations (e.g., watch lists, transaction data, open-source search results)
- **Expected outputs** used to evaluate the correctness and quality of agent responses

These datasets enable systematic evaluation of agent capabilities such as entity search, transaction analysis, external information retrieval, and report generation.

---

## AML Agent

For the purpose of learning and within the scope of the bootcamp, the AML agent is designed with the following core functionalities.

### (1) Knowledge Base and Internal Watch Lists

The agent can search internal knowledge bases and watch lists to identify potential matches for individuals or entities.

For the bootcamp and open-source setup, the knowledge base currently includes:

- Canada Sanctions List
- US OFAC Sanctions List
- US FBI Most Wanted List
- Toronto Police Most Wanted List

The structure of the knowledge base is intentionally flexible and designed to support **embedding-based retrieval and semantic search**.  
It can be extended to include additional data sources such as:

- Politically Exposed Persons (PEP)
- Internal customer records
- Adverse media datasets
- Other compliance or risk intelligence sources

---

### (2) Open Search

Open-source intelligence search is a critical step in many AML investigations.

For the learning scope of the bootcamp, the AML agent integrates the following open search capability:

- **Google Search** (via **Gemini Grounded Search**)

This allows the agent to retrieve publicly available information that may help validate identities, uncover risk signals, or provide additional investigation context.

---

### (3) Transaction Database

Transaction analysis is central to AML investigations and supports the principle of **"follow the money."**

For the bootcamp environment, the AML agent interacts with a **synthetic wire transaction database**. The agent can query this database to identify:

- matches between entities and transaction participants
- suspicious transaction patterns
- relevant transaction histories

Transaction search results can be combined with information from the **knowledge base** and **open search** to support a more comprehensive investigation.

---

### (4) Reporting

The AML agent generates investigation reports based on the findings gathered from:

- Knowledge base searches
- Open-source intelligence
- Transaction analysis

The generated report should summarize key findings and present them in a structured format suitable for further review or escalation.

---

![AML Agent Flow Diagram](figures/aml_agent.png)

## Data for Building Agent and Evaluation

### Source

- `data/source/processed_entities.csv`: contains the processed entities from Open Sanctions and Toronto Police Most Wanted List. This file is used to build the knowledge base for the AML agent.
- `/Users/yuehuan/workplace/aml-agent-eval-data/data/source/KYC_with_ground_truth_embedding.xlsx`: this is a manually prepared dataset that contains open search results for a subset of entities. It could be used to evaluate the open search capability of the AML agent. While limitation are this dataset is collected around mid 2025, and there could be changes in the open search results over time.

### Processed Data

This is the main goal for this repository, which is to create core datasets for building the AML agent. The processed data includes:

- `data/processed/internal_kb_watchlist.json`: this file contains the processed knowledge base for the AML agent, which is built from the source data. It is structured to support embedding-based retrieval and other similar search methods.

- `data/processed/transactions.csv`: this file contains synthetic wire transaction data that the AML agent can query during investigations. The columns are:
  - `transaction_id`: unique identifier for each transaction
  - `amount`: transaction amount
  - `currency`: transaction currency
  - `transaction_datetime`: date and time of the transaction
  - `sender_name`: name of the sender
  - `sender_address`: address of the sender
  - `receiver_name`: name of the receiver
  - `receiver_address`: address of the receiver
  - `memo`: additional information about the transaction
  - `sender_entity_id`: entity ID of the sender
  - `receiver_entity_id`: entity ID of the receiver
  - `memo_entity_ids`: list of entity IDs mentioned in the memo field

### Test Cases

The test cases are designed to evaluate the performance of the AML agent across its core functionalities. Each test case includes specific input data and expected outputs from each component that can be used to assess the agent's capabilities in a systematic way.

- `data/test_cases/test_cases.csv`: this file contains a set of test cases for evaluating the AML agent. The columns are:
  - `test_case_id`: unique identifier for each test case
  - `test_case_entity_id`: entity ID that the test case is focused on
  - `test_case_info_input`: simulated input from stakeholers or investigators for the test case
  - `test_case_details`: detailed name, address, additional details etc. for the entity in the test case
  - `expected_kb_watchlist_matches`: list of sources that are expected to match the entity in the knowledge base and watch lists, if any
  - `expected_open_search_results`: list of expected search highlights from the open search reference dataset, if any
  - `expected_transaction_matches`: list of transaction IDs that are expected to match the entity in the transaction database, if any
  - `expected_transaction_matches_details`: for each transaciton id, the occurence of the entity in the transaction (e.g., sender, receiver, memo; as well as name or address) and the variation of the entity details in the transaction compared to the test case details (original value vs altered value)
- `data/test_cases/test_cases_config.json`: this file contains configuration information for the test cases, such as minimum number of variation for that test case, and minimum number of transactions for that test case, which can be used to assist generation of core datasets.

### Intermediate

Intermediate results such as retrieved variations, Gemini generated template and variations.
