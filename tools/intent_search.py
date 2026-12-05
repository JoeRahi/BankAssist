"""BANKING77 semantic intent retrieval tool."""

import json

from functools import lru_cache

from pydantic import BaseModel, Field, ConfigDict

from langchain_core.tools import tool

from bankassist.config import (
    CATEGORIES_FILE,
    INTENT_TOP_K,
    MAX_DESCRIPTION_LENGTH,
    SUPPORTED_INTENTS,
)

from bankassist.retrieval import search_intents

from bankassist.schemas import IntentExample

from bankassist.privacy import require_safe_text


# ==================================================
# Authentic BANKING77 label vocabulary
# ==================================================

@lru_cache(maxsize=1)
def get_intent_categories() -> frozenset[str]:
    """Load the original BANKING77 category vocabulary."""

    categories = json.loads(
        CATEGORIES_FILE.read_text(
            encoding="utf-8-sig"
        )
    )

    if not isinstance(categories, list):

        raise ValueError(
            "Invalid BANKING77 category format."
        )

    if not all(
        isinstance(category, str)
        and category.strip()
        for category in categories
    ):

        raise ValueError(
            "Invalid BANKING77 category value."
        )

    vocabulary = frozenset(categories)

    if len(categories) != 77 or len(vocabulary) != 77:

        raise ValueError(
            "Expected exactly 77 unique categories."
        )

    if not SUPPORTED_INTENTS.issubset(vocabulary):

        raise ValueError(
            "Supported intents do not match "
            "the original BANKING77 vocabulary."
        )

    return vocabulary


def is_valid_intent(intent: str) -> bool:
    """Check a classification against the real vocabulary."""

    return (
        intent in get_intent_categories()
        or intent in {
            "unknown",
            "out_of_domain",
        }
    )


def is_supported_intent(intent: str) -> bool:
    """Check whether detailed investigation is supported."""

    return intent in SUPPORTED_INTENTS


# ==================================================
# Tool argument schema
# ==================================================

class IntentSearchInput(BaseModel):
    """Validated arguments for intent retrieval."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(
        min_length=1,
        max_length=MAX_DESCRIPTION_LENGTH,
        description=(
            "A short, non-sensitive description "
            "of the user's banking issue."
        ),
    )

    k: int = Field(
        default=INTENT_TOP_K,
        ge=1,
        le=10,
        description=(
            "Number of similar BANKING77 "
            "training examples to retrieve."
        ),
    )


# ==================================================
# Actual RAG tool
# ==================================================

@tool(args_schema=IntentSearchInput)
def search_banking_intents(
    query: str,
    k: int = INTENT_TOP_K,
) -> dict:
    """Search authentic BANKING77 training examples.

    Retrieve semantically similar banking queries with
    their original category labels. Use these examples
    as classification evidence. Cosine distance is not
    a probability, and retrieved labels do not guarantee
    that the user's issue belongs to a particular category.
    """

    safe_query = require_safe_text(query)

    vocabulary = get_intent_categories()

    retrieved = search_intents(
        query=safe_query,
        k=k,
    )

    examples = []

    for record in retrieved:

        example = IntentExample.model_validate(
            record
        )

        if example.category not in vocabulary:

            raise ValueError(
                "Retrieved an unknown BANKING77 label."
            )

        examples.append(example)

    return {
        "dataset": "BANKING77",
        "split": "train",
        "query": safe_query,
        "requested_k": k,
        "returned_count": len(examples),
        "examples": [
            example.model_dump(mode="json")
            for example in examples
        ],
        "retrieved_categories": sorted({
            example.category
            for example in examples
        }),
        "supported_categories": sorted(
            SUPPORTED_INTENTS
        ),
        "distance_metric": "cosine",
        "interpretation": (
            "Lower distance indicates closer semantic "
            "similarity. Retrieved examples are "
            "classification evidence, not verified facts "
            "about the user's banking transaction."
        ),
    }
