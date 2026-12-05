"""Central configuration for BankAssist."""

import os
from pathlib import Path

from dotenv import load_dotenv


# ==================================================
# Project paths
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

BANKING77_DIR = DATA_DIR / "banking77"

TRAIN_FILE = BANKING77_DIR / "train.csv"
TEST_FILE = BANKING77_DIR / "test.csv"
CATEGORIES_FILE = BANKING77_DIR / "categories.json"

REFERENCES_DIR = DATA_DIR / "references"
ORIGINAL_REFERENCES_DIR = REFERENCES_DIR / "original"
EXTRACTED_REFERENCES_DIR = REFERENCES_DIR / "extracted"

SOURCES_FILE = REFERENCES_DIR / "sources.csv"
CHUNKS_FILE = REFERENCES_DIR / "chunks.jsonl"

COMPLAINTS_DIR = DATA_DIR / "complaints"
COMPLAINTS_FILE = COMPLAINTS_DIR / "raw" / "complaints.csv"


PROCESSED_COMPLAINTS_FILE = (
    COMPLAINTS_DIR / "processed.csv"
)

MANIFESTS_DIR = DATA_DIR / "manifests"
CHROMA_DIR = DATA_DIR / "chroma"


# ==================================================
# Application information
# ==================================================

APP_NAME = "BankAssist"
APP_VERSION = "1.0.0"

SUPPORTED_JURISDICTION = "US"


# ==================================================
# Embedding and retrieval settings
# ==================================================

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"

EMBEDDING_DIMENSIONS = 384
EMBEDDING_MAX_TOKENS = 256

CHUNK_SIZE_TOKENS = 200
CHUNK_OVERLAP_TOKENS = 40

INTENT_COLLECTION = "banking77_train_v1"
REGULATION_COLLECTION = "cfpb_regulations_v1"

INTENT_TOP_K = 5
REGULATION_TOP_K = 5


# ==================================================
# Workflow limits
# ==================================================

MAX_DESCRIPTION_LENGTH = 4000

MAX_CLARIFICATIONS = 2
MAX_REVISIONS = 1
MAX_TOOL_ROUNDS = 3

MAX_API_ATTEMPTS_PER_CASE = 24
API_TIMEOUT_SECONDS = 30
MAX_API_RETRIES = 2


# ==================================================
# Supported detailed resolution intents
# ==================================================

SUPPORTED_INTENTS = frozenset({
    "card_payment_not_recognised",
    "transaction_charged_twice",
    "compromised_card",
    "lost_or_stolen_card",
    "cash_withdrawal_not_recognised",
    "direct_debit_payment_not_recognised",
    "transfer_not_received_by_recipient",
    "failed_transfer",
})


# ==================================================
# Environment configuration
# ==================================================

load_dotenv(ROOT_DIR / ".env")

DEFAULT_PROVIDER = os.getenv(
    "DEFAULT_PROVIDER", "groq"
).strip().lower()

FREE_TIER_ONLY = os.getenv(
    "FREE_TIER_ONLY", "true"
).strip().lower() == "true"

AVAILABLE_PROVIDERS = (
    "groq",
    "gemini",
    "openrouter",
)


def get_provider_config(provider: str) -> dict:
    """Return configuration for the requested LLM provider."""

    provider = provider.strip().lower()

    variables = {
        "groq": ("GROQ_API_KEY", "GROQ_MODEL"),
        "gemini": ("GOOGLE_API_KEY", "GOOGLE_MODEL"),
        "openrouter": (
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL",
        ),
    }

    if provider not in variables:
        raise ValueError(
            f"Unsupported provider: {provider}"
        )

    key_variable, model_variable = variables[provider]

    return {
        "provider": provider,
        "api_key": os.getenv(key_variable, "").strip(),
        "model": os.getenv(model_variable, "").strip(),
    }


def ensure_directories() -> None:
    """Create directories required for generated application data."""

    directories = [
        EXTRACTED_REFERENCES_DIR,
        MANIFESTS_DIR,
        CHROMA_DIR,
        RESULTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
