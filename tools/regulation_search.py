"""Official CFPB regulatory evidence retrieval tool."""

import hashlib
import json

from functools import lru_cache
from urllib.parse import urlparse

from pydantic import BaseModel, Field, ConfigDict

from langchain_core.tools import tool

from bankassist.config import (
    REGULATION_TOP_K,
    MAX_DESCRIPTION_LENGTH,
    CHUNKS_FILE,
)

from bankassist.retrieval import (
    search_regulations as retrieve_regulations,
    validate_index,
)

from bankassist.schemas import (
    Evidence,
    RegulatoryFamily,
)

from bankassist.privacy import require_safe_text


# ==================================================
# Original regulatory passage inventory
# ==================================================

@lru_cache(maxsize=1)
def get_evidence_inventory() -> dict:
    """Load original source-linked regulatory chunks."""

    validate_index()

    inventory = {}

    with CHUNKS_FILE.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            chunk_id = chunk["chunk_id"]

            if chunk_id in inventory:

                raise ValueError(
                    "Duplicate regulatory chunk identifier."
                )

            inventory[chunk_id] = chunk

    return inventory


# ==================================================
# Validate retrieved evidence
# ==================================================

def validate_evidence(
    record: dict,
) -> Evidence:
    """Verify a retrieved passage against original data."""

    evidence = Evidence.model_validate(
        record
    )

    parsed_url = urlparse(
        evidence.url
    )

    if (
        parsed_url.scheme != "https"
        or parsed_url.hostname
        != "www.consumerfinance.gov"
    ):

        raise ValueError(
            "Evidence must originate from "
            "an approved CFPB source."
        )

    if (
        evidence.publisher
        != "Consumer Financial Protection Bureau"
    ):

        raise ValueError(
            "Unexpected evidence publisher."
        )

    actual_hash = hashlib.sha256(
        evidence.text.encode("utf-8")
    ).hexdigest()

    if actual_hash != evidence.text_sha256:

        raise ValueError(
            "Retrieved evidence checksum mismatch."
        )

    inventory = get_evidence_inventory()

    original = inventory.get(
        evidence.id
    )

    if original is None:

        raise ValueError(
            "Evidence identifier is absent "
            "from the original inventory."
        )

    fields = (
        "source_id",
        "title",
        "section",
        "text",
        "url",
        "family",
        "kind",
        "publisher",
        "jurisdiction",
        "source_sha256",
        "text_sha256",
        "token_count",
    )

    for field_name in fields:

        if (
            getattr(evidence, field_name)
            != original[field_name]
        ):

            raise ValueError(
                f"Evidence metadata mismatch: "
                f"{field_name}"
            )

    return evidence


# ==================================================
# Regulatory search arguments
# ==================================================

class RegulationSearchInput(BaseModel):
    """Validated regulatory retrieval arguments."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    query: str = Field(
        min_length=1,
        max_length=MAX_DESCRIPTION_LENGTH,
        description=(
            "A non-sensitive regulatory question "
            "describing the specific banking issue "
            "or provision that requires evidence."
        ),
    )

    family: RegulatoryFamily | None = Field(
        default=None,
        description=(
            "Optional regulatory family: reg_e for "
            "electronic fund transfers, reg_z for "
            "credit card billing and liability, "
            "remittance for remittance transfers, "
            "or general for consumer guidance."
        ),
    )

    k: int = Field(
        default=REGULATION_TOP_K,
        ge=1,
        le=8,
        description=(
            "Number of relevant official "
            "regulatory passages to retrieve."
        ),
    )


# ==================================================
# Actual regulatory RAG tool
# ==================================================

@tool(args_schema=RegulationSearchInput)
def search_regulations(
    query: str,
    family: RegulatoryFamily | None = None,
    k: int = REGULATION_TOP_K,
) -> dict:
    """Retrieve official US consumer banking evidence.

    Search original CFPB regulatory passages using
    semantic similarity and optional regulatory family
    filtering.

    Use retrieved passages as evidence, not as automatic
    proof that a regulation applies to a particular case.

    Check the exact provision, jurisdiction, account
    purpose, payment method, relevant dates, conditions
    and exceptions before making regulatory claims.

    If the retrieved passages do not answer the question,
    perform a more targeted search or state that the
    available evidence is insufficient.
    """

    safe_query = require_safe_text(
        query
    )

    retrieved = retrieve_regulations(
        query=safe_query,
        family=family,
        k=k,
    )

    evidence_records = []

    for record in retrieved:

        evidence = validate_evidence(
            record
        )

        if (
            family is not None
            and evidence.family != family
        ):

            raise ValueError(
                "Regulatory family filter mismatch."
            )

        evidence_records.append(
            evidence
        )

    return {
        "query": safe_query,
        "jurisdiction": "US",
        "requested_family": family,
        "requested_k": k,
        "returned_count": len(
            evidence_records
        ),
        "evidence": [
            evidence.model_dump(mode="json")
            for evidence in evidence_records
        ],
        "sources": sorted({
            evidence.source_id
            for evidence in evidence_records
        }),
        "distance_metric": "cosine",
        "limitations": [
            (
                "Retrieved passages are authentic "
                "source extracts, not independently "
                "verified legal conclusions."
            ),
            (
                "Semantic relevance does not establish "
                "regulatory applicability."
            ),
            (
                "Some regulatory passages contain "
                "both regulation text and commentary."
            ),
            (
                "Do not invent deadlines, liability "
                "amounts, reimbursement guarantees "
                "or bank-specific policies."
            ),
            (
                "Consult the original source for "
                "complete provisions and exceptions."
            ),
        ],
    }
