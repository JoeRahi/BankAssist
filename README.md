# BankAssist

COE548 Final Project — Multi-Agent LLM System

BankAssist is a banking assistant developed using LangChain and LangGraph. It answers general banking questions, helps users troubleshoot transaction problems and investigates supported US consumer banking disputes using official regulatory references. It is an educational prototype, not a banking service.

## Main features

- Interactive banking chat with conversation history and clarification questions.
- Three cooperating LLM agents with different responsibilities and tools.
- Semantic retrieval using Sentence Transformers and ChromaDB.
- Pydantic structured outputs, shared state and MemorySaver checkpoints.
- Privacy screening and conditional routing for different types of questions.
- A system demonstration page with actual tool calls, messages and state history.
- Charts based on real CFPB consumer complaint data and configurable AI providers.

## System architecture

| Agent | Responsibility |
| --- | --- |
| Triage | Checks the domain, retrieves BANKING77 examples, classifies the intent and selects a route. |
| Investigator | Provides banking guidance or retrieves official regulatory passages and assesses conditional timelines. |
| Reviewer | Reviews the answer, requests revisions or clarification when needed and prepares eligible dispute drafts. |

```mermaid
flowchart TD
    S([Start]) --> V[Validate case]
    V --> P[Safety precheck]
    P --> T[Triage]
    T -->|assist or investigate| I[Investigator]
    T -->|clarify| C[Clarification]
    C -->|resume| T
    T -->|refer| F[Finalize]
    I -->|review| R[Reviewer]
    I -->|clarify| C
    R -->|clarify| C
    R -->|revise| X[Revision]
    X --> I
    R -->|approve or refer| F
    F --> E([End])
```

The diagram shows the main execution paths; error paths also reach Finalize. The agents use a shared Pydantic `BankingState`. LangGraph's MemorySaver saves intermediate states so a clarification can resume the same thread. The Triage and Investigator agents use separate retrieval tools. Both retrieval collections use normalized 384-dimensional `all-MiniLM-L6-v2` embeddings and cosine similarity.

## Installation

We developed and tested BankAssist on Windows using Python 3.11.9 and CPU PyTorch. A GPU is not required. Install Python 3.11 and make sure the `python` command is available in your terminal. Internet access is needed for package installation, the first embedding-model download and LLM API requests. A working API key for one supported provider is needed for live banking assistance.

Download the repository using GitHub’s **Code → Download ZIP** option and extract it, or clone the repository using Git. Open a terminal in the extracted or cloned project root (the folder containing `app.py`, `requirements-lock.txt` and `.env.example`). Run all commands below from this folder. These instructions are for a new installation; do not recreate an existing working environment unnecessarily.

### 1. Create a virtual environment

Windows (Git Bash):

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
```

Check that `python --version` reports Python 3.11 before creating the environment. For Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead of the `source` command. The following Python commands work in either shell after activation.

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The lock file records the tested Windows dependency versions, including CPU PyTorch. A successful `pip check` reports `No broken requirements found`. On other operating systems, compatible dependencies may need to be resolved using `requirements.txt` and the appropriate PyTorch build; those environments have not been independently tested.

### 3. Configure an API provider

```bash
cp -n .env.example .env
```

In PowerShell, use `if (!(Test-Path .env)) { Copy-Item .env.example .env }`. These commands preserve an existing `.env` file.

Open `.env` in a text editor. Only one working provider is required. Gemini was used in our live development demonstrations. For example, to use Gemini, set the following variables (replace the placeholder with your own key, obtained from your provider account):

```dotenv
DEFAULT_PROVIDER=gemini
FREE_TIER_ONLY=true
GOOGLE_API_KEY=YOUR_OWN_API_KEY
GOOGLE_MODEL=gemini-3.5-flash-lite
GOOGLE_FREE_ACCOUNT_CONFIRMED=true
```

Set `GOOGLE_FREE_ACCOUNT_CONFIRMED=true` only after verifying that your account is configured for free-tier usage. For Groq, set `DEFAULT_PROVIDER=groq`, fill `GROQ_API_KEY` and `GROQ_MODEL`, and set `GROQ_FREE_ACCOUNT_CONFIRMED=true` only after the same verification. For OpenRouter, set `DEFAULT_PROVIDER=openrouter`, fill `OPENROUTER_API_KEY` and use a supported free model in free-tier-only mode. Keep the other template variables, including disabled tracing. Provider availability, quotas and billing depend on your own account; the application does not guarantee zero charges.

Never commit `.env` or API keys to GitHub.

### 4. Build the vector index

The repository supplies the prepared public datasets. Keep these files in the following locations, relative to the project root:

```text
data/banking77/train.csv
data/banking77/test.csv
data/banking77/categories.json
data/references/chunks.jsonl
data/references/sources.csv
data/references/extracted/
data/manifests/reference_preparation.json
data/complaints/processed.csv
```

If the repository layout is preserved, no manual data relocation should be needed. If you move the data to another location, review the path constants in `bankassist/config.py`, including `PROCESSED_COMPLAINTS_FILE` for the analytics CSV. Run the index builder from the project root:

```bash
python -m scripts.build_index
```

This builds the local ChromaDB database in `data/chroma/` and generates `data/manifests/vector_index.json`. The first run may download the embedding model. A successful build should index 10,003 BANKING77 training examples and 496 CFPB reference passages. The original large CFPB complaint archive is not needed for the supplied analytics CSV. The scripts in `scripts/` contain data inspection and preparation code.

## Running BankAssist

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Stop the application with Ctrl+C in the terminal. If port 8501 is already in use, run `python -m streamlit run app.py --server.port 8502` instead and open http://localhost:8502.

The interface contains five pages:

- **Overview:** workflow and RAG diagrams.
- **Banking Chat:** interactive questions and follow-ups.
- **System Demo:** fictional scenarios and inspection of actual workflow execution.
- **Data Analytics:** CFPB complaint statistics and charts.
- **API Settings:** provider configuration.

To check the installation:

1. Open Overview and confirm both architecture diagrams appear.
2. Open Data Analytics and confirm complaint charts load.
3. Open System Demo, choose your configured AI provider, select the duplicate debit card payment scenario, confirm consent to send fictional scenario data and click **Run workflow**.
4. Inspect Workflow, Tools & RAG, Messages & SOM, State & checkpoints and Final answer.
5. If the case requests clarification, provide the missing fictional details and resume. The missing-context scenario can also be used to demonstrate this route.

If an API request fails, check the key, provider selection, model, account confirmation and quota. If retrieval fails, check the data paths and rebuild the index from the project root.

Optional command-line demonstration (example using Gemini):

```bash
python main.py --demo --provider gemini --trace --messages --save-demo
```

Use fictional or non-sensitive information only. Do not enter real account numbers, card numbers, PINs or passwords.

## Datasets

| Dataset | Use |
| --- | --- |
| BANKING77 | 10,003 training questions and 3,080 test questions across 77 intents. Only training questions are indexed. |
| Official CFPB references | 496 prepared regulatory passages for evidence retrieval. |
| CFPB consumer complaints | 258,792 selected complaint records from 2025 for descriptive analytics. |

Complaint statistics are separate from regulatory evidence and do not verify individual transactions.

## Testing and results

These commands are optional and are not required to launch the application. Run them from the project root after setup.

```bash
python -m pytest tests/ -q
python evaluation/evaluate_intents.py
```

Our recorded regression test result was 95 passed and 7 skipped (opt-in live tests). The offline classification benchmark excluded seven normalized train/test overlaps, leaving 3,073 held-out questions.

| Method | Accuracy | Macro F1 |
| --- | ---: | ---: |
| TF-IDF | 73.61% | 73.54% |
| Semantic Top 1 | 92.03% | 92.01% |
| Semantic 5-NN | 91.90% | 91.88% |

Semantic retrieval hit@5 was 97.01%. These are offline retrieval-based results, not end-to-end LLM accuracy. The benchmark uses exact cosine search rather than ChromaDB approximate search. It requires cached embedding-model weights and writes results to `results/evaluation/`; preserve the original results before rerunning.

Two repeated Gemini demonstrations of the fictional duplicate payment case completed with seven successful API requests each. These runs show workflow functionality, not independent legal correctness. BankAssist does not verify transactions, guarantee refunds or submit disputes. Regulatory extracts and automated reviews have limitations.

## Project files

```text
agents/       LLM agents
bankassist/   State, graph, schemas, configuration and supporting modules
tools/        Retrieval and custom banking tools
ui/           Streamlit pages
scripts/      Data preparation and index building
data/         Prepared public datasets
tests/        Automated tests
evaluation/   Evaluation scripts
results/      Recorded benchmark results
app.py        Streamlit entry point
main.py       Command-line entry point
```

## Team and references

<!-- Replace this note with the actual team members and their contributions before submission. -->

Team members: [Add actual names and contributions]

- BANKING77: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (2020), [paper](https://arxiv.org/abs/2003.04807), [dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data).
- CFPB [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) and [official regulatory references](https://www.consumerfinance.gov/rules-policy/regulations/). Original source URLs are recorded in the prepared reference inventory.
- LangChain, LangGraph, Pydantic, Sentence Transformers, ChromaDB, Streamlit, pandas and scikit-learn. See the requirements files for dependencies.

Retain upstream dataset licensing and attribution files with the distributed data. Acknowledge reused code and AI assistance as required by the course.
