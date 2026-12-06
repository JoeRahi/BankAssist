# BankAssist

COE548 Final Project — Multi-Agent LLM System

BankAssist is an educational banking assistant built with LangChain and LangGraph. It answers banking questions, helps users troubleshoot transactions and investigates supported US consumer banking disputes using official CFPB references.

## Main features

- Banking chat with conversation history and clarification questions.
- Three agents: Triage, Investigator and Reviewer, with separate responsibilities and tools.
- Vectorized RAG using Sentence Transformers and ChromaDB, Pydantic structured outputs, conditional routing and LangGraph checkpoints.
- System Demo for inspecting actual agent execution, tool calls, messages and state changes.
- Complaint analytics based on real CFPB data and configurable API providers.

## Project scope and limitations

BankAssist provides general banking explanations and practical troubleshooting without requiring a US account. Detailed regulatory investigations are limited to supported US consumer banking cases: duplicate or unrecognized card payments, compromised or lost cards, unrecognized ATM withdrawals or direct debits, and failed or missing transfers. The system checks the confirmed jurisdiction, account purpose, payment method and intent before choosing a regulatory route. It asks for missing essential details or provides practical guidance when regulatory investigation is not supported. Unrelated questions are referred instead of triggering banking retrieval.

The reference collection is a selected set of CFPB regulations and guidance, not a complete legal database. The analytics dataset is a 2025 subset covering credit cards, checking/savings accounts and money transfers or related money services. Complaint records are used only for descriptive charts, not as evidence for individual disputes. BankAssist does not access bank accounts, verify transactions or submit disputes.

## Requirements

- Windows with Python 3.11 (tested with Python 3.11.9).
- Git Bash for the commands below.
- Internet access for dependencies, the initial embedding-model download and API requests.
- An API key for Gemini, Groq or OpenRouter. Only one provider is needed.

A GPU is not required.

## Installation and setup

Follow these steps for a new installation.

### 1. Download the project

On the GitHub repository, select **Code → Download ZIP**, then extract it. Alternatively, clone the repository using Git.

Open the extracted project folder in VS Code and open a Git Bash terminal in the folder containing `app.py`. Run all the following commands from this folder.

### 2. Create a virtual environment

Check that Python 3.11 is installed and available on your PATH:

```bash
python --version
```

Create and activate the environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

If using PowerShell instead of Git Bash, activate with `.\.venv\Scripts\Activate.ps1`.

### 3. Install dependencies

```bash
python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The lock file contains the tested dependency versions, including CPU PyTorch. The last command should report `No broken requirements found`. `requirements.txt` also lists the project's direct dependencies. Other operating systems have not been independently tested.

### 4. Configure the API

Create a local configuration file from the supplied template:

```bash
cp -n .env.example .env
```

In PowerShell, use `if (!(Test-Path .env)) { Copy-Item .env.example .env }` instead.

Open `.env` in VS Code. Gemini was used for our live demonstrations. To use Gemini, edit these entries in the template:

```dotenv
DEFAULT_PROVIDER=gemini
FREE_TIER_ONLY=true
GOOGLE_API_KEY=YOUR_OWN_API_KEY
GOOGLE_MODEL=gemini-3.5-flash-lite
GOOGLE_FREE_ACCOUNT_CONFIRMED=true
```

Replace `YOUR_OWN_API_KEY` with your own Gemini API key. Set the free-account confirmation to `true` only after checking that your account is configured for free-tier use. Provider quotas, model availability and billing depend on your account.

Alternatively, choose Groq (`DEFAULT_PROVIDER=groq`, `GROQ_API_KEY`, `GROQ_MODEL`, and `GROQ_FREE_ACCOUNT_CONFIRMED=true` after checking your account) or OpenRouter (`DEFAULT_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`; use a supported free model in free-tier-only mode). Keep the remaining template settings unchanged, including disabled tracing.

Never commit `.env` or share actual API keys.

### 5. Prepare the data and build the vector database

The prepared datasets are included in the repository. Keep their original paths:

```text
data/banking77/train.csv
data/banking77/test.csv
data/banking77/categories.json
data/references/original/
data/references/chunks.jsonl
data/references/sources.csv
data/references/extracted/
data/manifests/reference_preparation.json
data/complaints/processed.csv
```
The original CFPB reference documents and their prepared extracts are included because the vector index builder verifies source-file integrity before creating the index. No additional regulatory document downloads are required.

No path changes are needed if this folder structure is preserved. If you relocate the datasets, review the path constants in `bankassist/config.py`.

Build the vector index:

```bash
python -m scripts.build_index
```

The script creates the local ChromaDB database in `data/chroma/` and its index manifest. The first run may download the `all-MiniLM-L6-v2` embedding model. The expected index contains 10,003 BANKING77 training examples and 496 CFPB reference passages. The original large complaint archive is not required for the included analytics CSV.

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). If port 8501 is occupied, use `python -m streamlit run app.py --server.port 8502` and open http://localhost:8502. To stop the application, press Ctrl+C in the terminal.

## Using BankAssist

| Page | Purpose |
| --- | --- |
| Overview | Project architecture and RAG diagrams |
| Banking Chat | Banking questions and follow-ups |
| System Demo | Agent workflow, tools, messages and checkpoints |
| Data Analytics | Real CFPB complaint charts |
| API Settings | Provider configuration |

To verify the installation, open Data Analytics and check that the charts load. Then open System Demo, choose your configured provider, select the duplicate debit card payment scenario, confirm consent to send fictional scenario data and click **Run workflow**. Inspect the resulting workflow and answer. If an API call fails, check the key, model, account confirmation and provider quota.

Use fictional or non-sensitive information only. This educational prototype does not guarantee refunds.

## Optional: automated tests

To check the implementation without running the interactive demo, run the automated tests from the project root:

```bash
python -m pytest tests/ -q
```

The opt-in live tests are skipped by default. Evaluation methodology and results are presented in the project report; running an evaluation is not required to launch BankAssist.

## Datasets and references

- [BANKING77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data): 10,003 training and 3,080 test questions across 77 intents. Only training examples are indexed. Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) (2020).
- [CFPB regulatory references](https://www.consumerfinance.gov/rules-policy/regulations/): 496 prepared passages for regulatory retrieval. Original source URLs are in `data/references/sources.csv`.
- [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/): 258,792 selected records from 2025 used for descriptive charts, not regulatory evidence.

See `data/README.md` for dataset information. Retain the upstream licenses and attribution notices with distributed datasets.

## Project structure

```text
agents/       LLM agents
bankassist/   Graph, state, schemas and configuration
tools/        Retrieval and banking tools
ui/           Streamlit pages
scripts/      Data preparation and index building
data/         Prepared datasets
tests/        Automated tests
evaluation/   Evaluation scripts
results/      Recorded benchmark results
app.py        Streamlit entry point
main.py       Command-line entry point
```

## Team members

Joe Rahi ([@JoeRahi](https://github.com/JoeRahi)) and Mabelle Attieh ([@MabelleAttieh](https://github.com/MabelleAttieh)), Lebanese American University, Department of Electrical and Computer Engineering, COE548 final project.

Both members worked collaboratively throughout the development of BankAssist. They took part in designing the system architecture and implemented the project step by step, without a strict division of tasks. They jointly contributed to agent development, tool integration, retrieval mechanisms, interface development, testing, debugging and evaluation. All major technical decisions were made collaboratively.
