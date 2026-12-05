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

We developed and tested the project on Windows with Python 3.11.9. A GPU is not required. Internet access is needed to install packages, download the embedding model initially and call the selected LLM provider.

Download or clone the repository, then open a terminal in the folder containing `app.py`.

### 1. Create a virtual environment

Windows (Git Bash):

```bash
python --version
python -m venv .venv
source .venv/Scripts/activate
```

For Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead.

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The lock file records the tested dependencies, including CPU PyTorch. Other platforms may require compatible dependency versions from `requirements.txt`.

### 3. Configure an API provider

```bash
cp -n .env.example .env
```

In PowerShell, use `Copy-Item .env.example .env`.

Open `.env` and configure an API key and model for Gemini, Groq or OpenRouter using the supplied template. Set `DEFAULT_PROVIDER` to the chosen provider. Only one working provider is required. Gemini was used for our recorded demonstrations. Review the free-tier settings according to your own account; they do not guarantee zero billing.

Never commit `.env` or API keys to GitHub.

For Gemini or Groq in free-tier-only mode, set `GOOGLE_FREE_ACCOUNT_CONFIRMED=true` or `GROQ_FREE_ACCOUNT_CONFIRMED=true`, respectively, only after confirming your provider account's free-tier settings.

### 4. Build the vector index

Keep the supplied BANKING77 CSV files, prepared CFPB reference extracts, `data/references/chunks.jsonl` and associated manifests in their original paths. Keep the prepared complaint CSV at the path specified by `PROCESSED_COMPLAINTS_FILE` in `bankassist/config.py` for the analytics page.

```bash
python -m scripts.build_index
```

This creates the local ChromaDB index. The original large CFPB complaint archive is not needed when the prepared analytics CSV is supplied. The scripts in `scripts/` contain the data inspection and preparation code.

## Running BankAssist

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser. Stop the application with Ctrl+C.

The interface contains five pages:

- **Overview:** workflow and RAG diagrams.
- **Banking Chat:** interactive questions and follow-ups.
- **System Demo:** fictional scenarios and inspection of actual workflow execution.
- **Data Analytics:** CFPB complaint statistics and charts.
- **API Settings:** provider configuration.

To test the complete regulatory workflow, select the duplicate debit card payment scenario in System Demo. After execution, inspect the workflow, tools, messages, structured outputs and checkpoints. The missing-context scenario can demonstrate clarification and resumption when the model requests clarification.

The command-line demonstration is also available:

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

Add the actual team members and their contributions here before submission.

- BANKING77: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders* (2020), [paper](https://arxiv.org/abs/2003.04807), [dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data).
- CFPB [Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) and [official regulatory references](https://www.consumerfinance.gov/rules-policy/regulations/). Original source URLs are recorded in the prepared reference inventory.
- LangChain, LangGraph, Pydantic, Sentence Transformers, ChromaDB, Streamlit, pandas and scikit-learn. See the requirements files for dependencies.

Retain upstream dataset licensing and attribution files with the distributed data. Acknowledge reused code and AI assistance as required by the course.
