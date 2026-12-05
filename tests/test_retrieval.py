"""Integration tests using the real BankAssist knowledge base."""

import csv
import hashlib
import json

import pytest

from bankassist.config import (
    TRAIN_FILE,
    CHUNKS_FILE,
    INTENT_COLLECTION,
    REGULATION_COLLECTION,
)

from bankassist.retrieval import (
    embed_query,
    get_collection,
    validate_index,
    search_intents,
    search_regulations,
)


# ==================================================
# Test 1: Index manifest
# ==================================================

def test_index_manifest():

    manifest = validate_index()

    assert (
        manifest["collections"][INTENT_COLLECTION]
        == 10003
    )

    assert manifest["distance_metric"] == "cosine"

    assert manifest["normalized_embeddings"] is True


# ==================================================
# Test 2: Embedding dimensions and normalization
# ==================================================

def test_embedding_dimensions():

    vector = embed_query(
        "Card transaction dispute"
    )

    assert len(vector) == 384

    squared_norm = sum(
        value ** 2
        for value in vector
    )

    assert abs(squared_norm - 1.0) < 0.001


# ==================================================
# Test 3: BANKING77 collection integrity
# ==================================================

def test_intent_collection():

    collection = get_collection(
        INTENT_COLLECTION
    )

    assert collection.count() == 10003

    records = collection.get(
        include=["metadatas"]
    )

    assert all(
        metadata["split"] == "train"
        for metadata in records["metadatas"]
    )

    categories = {
        metadata["category"]
        for metadata in records["metadatas"]
    }

    assert len(categories) == 77


# ==================================================
# Test 4: Regulatory collection integrity
# ==================================================

def test_regulation_collection():

    collection = get_collection(
        REGULATION_COLLECTION
    )

    with CHUNKS_FILE.open(
        encoding="utf-8"
    ) as file:

        expected_count = sum(
            bool(line.strip())
            for line in file
        )

    assert collection.count() == expected_count

    records = collection.get(
        include=["metadatas"]
    )

    sources = {
        metadata["source_id"]
        for metadata in records["metadatas"]
    }

    assert len(sources) == 15

    assert "cfpb_reuse_policy" not in sources


# ==================================================
# Test 5: Actual BANKING77 retrieval
# ==================================================

def test_intent_retrieval():

    # Use a genuine training example to check
    # that stored data can be retrieved.
    with TRAIN_FILE.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        original = next(
            csv.DictReader(file)
        )

    results = search_intents(
        original["text"],
        k=5,
    )

    assert len(results) == 5

    assert any(
        result["category"]
        == original["category"]
        for result in results
    )

    print("\nOriginal training query:")
    print(original["text"])

    print("\nExpected category:")
    print(original["category"])

    print("\nRetrieved examples:")

    for result in results:

        print(
            result["category"],
            "| distance:",
            round(result["distance"], 4),
        )


# ==================================================
# Test 6: Actual CFPB regulatory retrieval
# ==================================================

def test_regulation_retrieval():

    # Retrieve an actual indexed CFPB passage.
    with CHUNKS_FILE.open(
        encoding="utf-8"
    ) as file:

        chunks = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    original = next(
        chunk for chunk in chunks
        if (
            chunk["source_id"]
            == "reg_e_1005_11"
            and "no later than 60 days"
            in chunk["text"].lower()
        )
    )

    results = search_regulations(
        original["text"],
        family="reg_e",
        k=5,
    )

    assert results

    assert any(
        result["id"] == original["chunk_id"]
        for result in results
    )

    for result in results:

        assert result["family"] == "reg_e"

        assert result["jurisdiction"] == "US"

        assert result["url"].startswith(
            "https://www.consumerfinance.gov/"
        )

        actual_hash = hashlib.sha256(
            result["text"].encode("utf-8")
        ).hexdigest()

        assert (
            actual_hash
            == result["text_sha256"]
        )

    print("\nRetrieved regulatory sources:")

    for result in results:

        print(
            result["source_id"],
            "| distance:",
            round(result["distance"], 4),
        )


# ==================================================
# Test 7: Regulatory family filtering
# ==================================================

def test_family_filter():

    results = search_regulations(
        "Credit card billing error",
        family="reg_z",
        k=3,
    )

    assert len(results) == 3

    assert all(
        result["family"] == "reg_z"
        for result in results
    )


# ==================================================
# Test 8: Empty query handling
# ==================================================

def test_empty_query():

    with pytest.raises(ValueError):

        search_intents("   ")


# ==================================================
# Test 9: Invalid retrieval limit
# ==================================================

def test_invalid_top_k():

    with pytest.raises(ValueError):

        search_intents(
            "Bank transfer",
            k=0,
        )


# ==================================================
# Test 10: Invalid regulatory family
# ==================================================

def test_invalid_family():

    with pytest.raises(ValueError):

        search_regulations(
            "Payment dispute",
            family="invalid",
        )
