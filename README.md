# BankAssist

**COE548 Final Project — Specialized Multi-Agent LLM System**

BankAssist is an educational banking assistant built with LangChain, LangGraph, Pydantic and Streamlit. It supports general banking explanations, practical troubleshooting and a restricted set of US consumer banking regulatory investigations. It does not access bank accounts, verify transactions, submit disputes, or establish legal rights.

## Architecture

Three distinct LLM agents coordinate through a shared Pydantic `BankingState`:

| Agent | Responsibility | Tools and structured outputs |
| --- | --- | --- |
| Triage | Domain screening, intent classification and routing | `DomainScopeResult`, `search_banking_intents`, `TriageResult` |
| Investigator | General/practical assistance or conditional regulatory investigation | `search_regulations`, `calculate_dispute_timeline` when applicable; `GeneralAssistanceResult` or `InvestigationResult` |
| Reviewer | Review the proposed answer and prepare eligible dispute drafts | `ReviewResult`, `prepare_dispute_case` after approval of an eligible regulatory case |

```mermaid
flowchart TD
    S([Start]) --> V[Validate case]
    V --> P[Safety precheck]
    P --> T[Triage]
    T -->|assist / investigate| I[Investigator]
    T -->|clarify| C[Clarification: interrupt]
    C -->|resume| T
    T -->|refer / incomplete| F[Finalize]
    I -->|review| R[Reviewer]
    I -->|clarify| C
    R -->|clarify| C
    R -->|revise| X[Revision]
    X --> I
    R -->|approve / refer / incomplete| F
    F --> E([End])
```

Exceptional failure paths also reach Finalize. The application limits clarification to two rounds and revision to one round. MemorySaver checkpoints the graph in memory under a thread ID; clarification resumes the same thread. Ordinary chat follow-ups start a new case with bounded approved conversation history, rather than automatically inheriting transaction facts. Checkpoints are not durable across process restarts.

Vectorized RAG uses normalized 384-dimensional `sentence-transformers/all-MiniLM-L6-v2` embeddings and persistent local ChromaDB collections. Triage retrieves BANKING77 training examples for classification; the regulatory Investigator retrieves official CFPB passages. The test split is not indexed. Complaint analytics are descriptive and separate from regulatory evidence.

## Quick start

### 1. Prerequisites

- Python 3.11 (tested on Windows with Python 3.11.9).
- Git if cloning the repository; alternatively extract the submitted repository ZIP.
- Internet access for package installation, initial embedding-model download and live LLM requests.
- A working API key and compatible model for one supported provider: Google Gemini, Groq or OpenRouter.
- Sufficient local disk space for dependencies, the embedding-model cache and generated vector index. CPU execution is supported; a GPU is not required.

Open a terminal at the repository root (the directory containing `app.py`).

### 2. Create a virtual environment

Windows, Git Bash:

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
```

Windows, PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux (not independently tested by the team in this setup):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Use the supplied tested lock file on the tested Windows/Python 3.11 platform:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The additional package index makes CPU-specific PyTorch wheels available. If the lock file contains a wheel unavailable on your platform, use a compatible Python/platform combination or resolve the platform-specific dependency using `requirements.txt`. A different dependency resolution is not the identical tested environment. Do not arbitrarily upgrade LangChain, LangGraph or their provider adapters.

### 4. Configure an LLM provider

Copy the supplied `.env.example` file to `.env` (Git Bash: `cp .env.example .env`; PowerShell: `Copy-Item .env.example .env`). Edit the new file locally. Set the default provider, the selected provider's API key and compatible model ID using the variable names in the template. For the tested Gemini configuration, select `gemini` as the default provider. Leave unused provider credentials blank. Review any free-tier confirmation settings and set them truthfully for your account.

API Settings displays the preferred provider, configured model and key presence without revealing the key. Key presence is not proof of authentication, free-tier eligibility or model availability. Provider quotas and costs vary, and the local free-tier guard is not a billing guarantee. No automatic paid fallback should be used.

Never commit `.env` or actual API keys. Only send fictional or non-sensitive public test inputs to external providers.

### 5. Prepare local data and build the index

For the submitted package to support a quick start, retain the prepared public inputs used by the project:

- `data/banking77/train.csv`, `test.csv` and `categories.json` (the test CSV is for evaluation only).
- The official reference inventory, source extracts, generated `data/references/chunks.jsonl` and associated preparation metadata required by the index builder.
- The prepared CFPB complaint CSV for the Data Analytics page, at `PROCESSED_COMPLAINTS_FILE` in `bankassist/config.py`.

Preserve the original relative paths and required manifests. The raw multi-gigabyte complaint archive is not needed if the prepared analytics dataset is supplied. The embedding model, virtual environment and generated ChromaDB index are local build artifacts, not source dependencies to copy between computers.

From the repository root, run:

```bash
python scripts/build_index.py
```

This builds the local vector collections from the prepared inputs; no external LLM API calls are needed for embedding/index construction. If required files or manifests are missing, restore them from the submitted data package before building the index. Data source links are listed below. The `scripts/inspect_data.py` and `scripts/prepare_documents.py` source files document the project's data inspection and preparation implementation.

### 6. Launch the application

```bash
python -m streamlit run app.py
```

Open <http://localhost:8501> if the browser does not open automatically. Stop the server with Ctrl+C in the terminal.

## Using the application

| Page | Purpose |
| --- | --- |
| Overview | Architecture, RAG diagram and agent responsibilities |
| Banking Chat | Ask non-sensitive banking questions, clarify issues and continue a conversation |
| System Demo | Execute fictional scenarios and inspect actual graph execution |
| Data Analytics | Explore the prepared 2025 CFPB complaint subset and charts |
| API Settings | Set the preferred provider and inspect configuration and usage |

For a reproducible demonstration, open System Demo, choose the duplicate debit card payment scenario, select a configured provider, consent to fictional data processing and run the workflow. Inspect Final answer, Workflow, Tools & RAG, Messages & SOM, and State & checkpoints. The selected model determines the actual execution path; the application does not guarantee successful responses or force a successful regulatory result.

Use the missing-context scenario to demonstrate a clarification interrupt and resume when the model selects clarification. Use the unrelated question to demonstrate referral without BANKING77 retrieval. Use the fictional sensitive-information scenario to demonstrate local privacy screening. Do not enter real credentials or account identifiers.

## Command-line interface

Run a controlled fictional case with the execution trace, actual LangChain message inspection and a saved JSON report:

```bash
python main.py --demo --provider gemini --trace --messages --save-demo
```

Use `--messages` only for non-sensitive examples. The CLI asks for consent before sending information to the selected provider. The supported provider choices are `gemini`, `groq` and `openrouter`.

For an interactive CLI case:

```bash
python main.py --provider gemini
```

## Testing and evaluation

Run the ordinary regression suite:

```bash
python -m pytest tests/ -q
```

Recorded development result: **95 passed, 7 skipped, 1 non-blocking deprecation warning (16.02 s)**. The skipped live tests are opt-in; the ordinary suite does not establish live model accuracy. Do not assume identical results on a different machine.

Offline intent benchmark:

```bash
python evaluation/evaluate_intents.py
```

The benchmark loads cached model weights, excludes seven normalized exact train/test overlaps and compares three classifiers on 3,073 held-out BANKING77 records. It does not call an external LLM. Preserve the original recorded files under `results/evaluation/` before rerunning because the script writes to those paths.

| Method | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF Top 1 | 73.61% | 74.36% | 73.60% | 73.54% |
| Semantic Top 1 | 92.03% | 92.18% | 92.03% | 92.01% |
| Semantic 5-NN | 91.90% | 92.25% | 91.90% | 91.88% |

Semantic category hit@5: **97.01%**. Recorded offline runtime: **43.91 seconds**. These measurements use exact cosine search, not end-to-end LLM classification or approximate ChromaDB search. Near duplicates and within-test duplicates may remain. Batch processing time is not interactive latency.

Two repeated controlled Gemini regulatory runs after domain screening was introduced both completed with seven successful API requests each, five retrieved passages per report, and conditional timelines marked indeterminate. Reported API latency was 12.95 and 8.63 seconds, respectively. These are repeatability observations for one fictional scenario, not a legal-accuracy benchmark. Provider-reported monetary cost was unavailable.

## Data and attribution

- **BANKING77**: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (2020), <https://arxiv.org/abs/2003.04807>. Published data: <https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data>. Original splits: 10,003 training and 3,080 test records across 77 intents. Retain upstream licensing and attribution files when distributing the dataset.
- **CFPB official references**: 496 indexed passages prepared from official source extracts. The source inventory and passage metadata identify original URLs. Example: Regulation E error resolution, <https://www.consumerfinance.gov/rules-policy/regulations/1005/11/>. Retrieved material is not a substitute for checking current official requirements.
- **CFPB Consumer Complaint Database**: <https://www.consumerfinance.gov/data-research/consumer-complaints/>. The prepared analytics subset contains 258,792 records received during 2025 in the selected banking product groups. Complaint records are consumer reports, not verified outcomes or representative measures of bank quality. They are not regulatory evidence.
- **Libraries**: LangChain, LangGraph, Pydantic, Sentence Transformers, ChromaDB, Streamlit, pandas, Plotly, NumPy and scikit-learn. See the supplied requirements files for dependency versions.

## Limitations and responsible use

This is an academic prototype, not a bank or professional financial/legal service. General and practical responses are AI-generated and are not independently verified regulatory guidance. Detailed investigations are limited to supported US consumer cases. Official extracts have not all been independently content-reviewed. Timeline calculations are conditional and deliberately indeterminate when necessary facts are missing. Automated LLM review can miss errors. Privacy screening reduces risk but cannot guarantee de-identification. No sensitive personal information should be entered. API failures and rate limits may cause incomplete cases; no unsupported answer should be presented as approved.

## Project organization

```text
app.py                  Streamlit entry point
main.py                 CLI entry point
agents/                 Triage, Investigator, Reviewer
bankassist/             Configuration, schemas, state, graph, model, retrieval,
                        messages, privacy and usage accounting
tools/                  Retrieval, timeline and dispute-draft tools
ui/                     Application pages
scripts/                Data inspection, preparation and vector indexing
data/                   Public data and prepared inputs
tests/                  Regression and opt-in live tests
evaluation/             Benchmark scripts
results/evaluation/     Recorded public benchmark results
docs/                   Project documentation
requirements.txt        Dependency declarations
requirements-lock.txt   Tested resolved dependencies
.env.example            Credential-free configuration template
```

## Troubleshooting

- **Missing dependency**: activate the intended virtual environment and run `python -m pip check`. Use `python -m streamlit` rather than a globally installed executable.
- **Missing vector index**: verify the prepared data files and run the index-building script from the repository root.
- **API authentication or quota failure**: check the selected provider's configuration and account availability. Do not reveal credentials or repeatedly retry rate-limited requests.
- **Missing analytics data**: restore the prepared complaint CSV at the configured path. Do not substitute fabricated records.
- **Port already in use**: stop the earlier Streamlit process or run `python -m streamlit run app.py --server.port 8502`.
