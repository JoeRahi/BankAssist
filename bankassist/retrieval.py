"""Shared embedding and vector retrieval for BankAssist."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import chromadb

from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from bankassist.config import (
    CHROMA_DIR,
    MANIFESTS_DIR,
    TRAIN_FILE,
    CHUNKS_FILE,
    SOURCES_FILE,
    ORIGINAL_REFERENCES_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_DEVICE,
    EMBEDDING_DIMENSIONS,
    INTENT_COLLECTION,
    REGULATION_COLLECTION,
    INTENT_TOP_K,
    REGULATION_TOP_K,
    ensure_directories,
)


INDEX_MANIFEST = MANIFESTS_DIR / "vector_index.json"

PREPARATION_MANIFEST = (
    MANIFESTS_DIR / "reference_preparation.json"
)

EXPECTED_TRAIN_HASH = (
    "b06e26ac675513959a63135f11b94ea7786"
    "ed02da65db93a5650d8838cbc664b"
)

REGULATORY_FAMILIES = {
    "reg_e",
    "reg_z",
    "remittance",
    "general",
}


# ==================================================
# Source integrity verification
# ==================================================

def file_hash(path: Path) -> str:
    """Calculate a file's SHA-256 hash."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(65536), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def input_fingerprints() -> dict:
    """Verify that the index input files are unchanged."""

    train_hash = file_hash(TRAIN_FILE)

    if train_hash != EXPECTED_TRAIN_HASH:
        raise ValueError(
            "BANKING77 training checksum mismatch."
        )

    preparation = json.loads(
        PREPARATION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    chunks_hash = file_hash(CHUNKS_FILE)

    if chunks_hash != preparation["chunks_sha256"]:
        raise ValueError(
            "Reference chunks have changed. "
            "Run document preparation again."
        )

    if preparation["embedding_model"] != EMBEDDING_MODEL:
        raise ValueError(
            "Document preparation used a "
            "different embedding model."
        )

    source_hashes = {}

    for document in preparation["documents"]:

        filename = document["filename"]

        path = ORIGINAL_REFERENCES_DIR / filename

        actual_hash = file_hash(path)

        if actual_hash != document["source_sha256"]:
            raise ValueError(
                f"Original reference changed: {filename}"
            )

        source_hashes[filename] = actual_hash

    if len(source_hashes) != 15:
        raise ValueError(
            "Expected 15 indexed reference documents."
        )

    return {
        "train_sha256": train_hash,
        "chunks_sha256": chunks_hash,
        "sources_sha256": file_hash(SOURCES_FILE),
        "reference_hashes": source_hashes,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
    }


# ==================================================
# Local embedding model
# ==================================================

@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the cached embedding model once per process."""

        try:
        # Use the local cache first (fast, works offline).
        model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE,
            local_files_only=True,
        )
    except OSError:
        # Not cached yet (fresh install): download it once.
        model = SentenceTransformer(
            EMBEDDING_MODEL,
            device=EMBEDDING_DEVICE,
            local_files_only=False,
        )

    if (
        model.get_embedding_dimension()
        != EMBEDDING_DIMENSIONS
    ):
        raise ValueError(
            "Unexpected embedding dimensions."
        )

    return model


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """Generate normalized local embeddings."""

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError(
            "Cannot embed empty text."
        )

    model = get_embedding_model()

    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Embed one search query."""

    query = query.strip()

    if not query:
        raise ValueError(
            "Search query cannot be empty."
        )

    return embed_texts([query])[0]


# ==================================================
# Persistent Chroma database
# ==================================================

@lru_cache(maxsize=1)
def get_client():
    """Connect to the persistent local Chroma database."""

    ensure_directories()

    return chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(
            anonymized_telemetry=False
        ),
    )


@lru_cache(maxsize=1)
def validate_index():
    """Check index provenance and collection sizes."""

    if not INDEX_MANIFEST.is_file():
        raise RuntimeError(
            "Vector index has not been built. "
            "Run python -m scripts.build_index"
        )

    manifest = json.loads(
        INDEX_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    if (
        manifest["fingerprints"]
        != input_fingerprints()
    ):
        raise RuntimeError(
            "Vector index is outdated. "
            "Rebuild it before searching."
        )

    client = get_client()

    for name, expected_count in (
        manifest["collections"].items()
    ):

        collection = client.get_collection(
            name=name,
            embedding_function=None,
        )

        if collection.count() != expected_count:
            raise RuntimeError(
                f"Unexpected index size: {name}"
            )

    return manifest


@lru_cache(maxsize=2)
def get_collection(name: str):
    """Open one of the two validated collections."""

    if name not in {
        INTENT_COLLECTION,
        REGULATION_COLLECTION,
    }:
        raise ValueError(
            f"Unknown collection: {name}"
        )

    validate_index()

    return get_client().get_collection(
        name=name,
        embedding_function=None,
    )


# ==================================================
# Semantic similarity search
# ==================================================

def query_collection(
    collection_name: str,
    query: str,
    k: int,
    where: dict | None = None,
) -> list[dict]:
    """Execute a semantic similarity search."""

    if not isinstance(k, int) or not 1 <= k <= 10:
        raise ValueError(
            "k must be between 1 and 10."
        )

    collection = get_collection(
        collection_name
    )

    count = collection.count()

    if count == 0:
        return []

    arguments = {
        "query_embeddings": [
            embed_query(query)
        ],
        "n_results": min(k, count),
        "include": [
            "documents",
            "metadatas",
            "distances",
        ],
    }

    if where is not None:
        arguments["where"] = where

    result = collection.query(
        **arguments
    )

    matches = []

    for record_id, text, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):

        matches.append({
            **metadata,
            "id": record_id,
            "text": text,
            "distance": float(distance),
        })

    return matches


# ==================================================
# Banking intent retrieval
# ==================================================

def search_intents(
    query: str,
    k: int = INTENT_TOP_K,
) -> list[dict]:
    """Retrieve similar BANKING77 training examples."""

    return query_collection(
        collection_name=INTENT_COLLECTION,
        query=query,
        k=k,
    )


# ==================================================
# Regulatory evidence retrieval
# ==================================================

def search_regulations(
    query: str,
    family: str | None = None,
    k: int = REGULATION_TOP_K,
) -> list[dict]:
    """Retrieve official CFPB source passages."""

    if not 1 <= k <= 8:
        raise ValueError(
            "Regulation search k must be 1 to 8."
        )

    where = None

    if family is not None:

        if family not in REGULATORY_FAMILIES:
            raise ValueError(
                f"Unknown regulatory family: {family}"
            )

        where = {
            "family": family
        }

    return query_collection(
        collection_name=REGULATION_COLLECTION,
        query=query,
        k=k,
        where=where,
    )
