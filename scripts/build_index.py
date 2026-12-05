"""Build the two persistent BankAssist vector collections."""

import csv
import hashlib
import json

from datetime import datetime, timezone
from time import perf_counter

from bankassist.config import (
    TRAIN_FILE,
    CATEGORIES_FILE,
    CHUNKS_FILE,
    SOURCES_FILE,
    INTENT_COLLECTION,
    REGULATION_COLLECTION,
    CHROMA_DIR,
    EMBEDDING_MODEL,
    ensure_directories,
)

from bankassist.retrieval import (
    get_client,
    get_embedding_model,
    embed_texts,
    input_fingerprints,
    INDEX_MANIFEST,
)


BATCH_SIZE = 128


# ==================================================
# Load authentic BANKING77 training records
# ==================================================

def load_intent_records():
    """Load original BANKING77 training records."""

    categories = set(
        json.loads(
            CATEGORIES_FILE.read_text(
                encoding="utf-8-sig"
            )
        )
    )

    if len(categories) != 77:
        raise ValueError(
            "Invalid BANKING77 category vocabulary."
        )

    records = []

    with TRAIN_FILE.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for number, row in enumerate(
            reader,
            start=1,
        ):

            text = row["text"]
            label = row["category"]

            if not text.strip():
                raise ValueError(
                    f"Empty training record: {number}"
                )

            if label not in categories:
                raise ValueError(
                    f"Unknown label: {label}"
                )

            records.append({
                "id": f"banking77_train_{number:05d}",
                "text": text,
                "metadata": {
                    "category": label,
                    "dataset": "BANKING77",
                    "split": "train",
                    "row_number": number,
                    "source_url": (
                        "https://github.com/"
                        "PolyAI-LDN/"
                        "task-specific-datasets/"
                        "tree/master/banking_data"
                    ),
                },
            })

    if len(records) != 10003:
        raise ValueError(
            "Expected 10,003 training records."
        )

    return records


# ==================================================
# Load authentic CFPB regulatory passages
# ==================================================

def load_regulation_records():
    """Load source-linked CFPB regulatory chunks."""

    with SOURCES_FILE.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        sources = {
            row["source_id"]: row
            for row in csv.DictReader(file)
            if row["index"] == "yes"
        }

    records = []
    seen_ids = set()
    seen_sources = set()

    with CHUNKS_FILE.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            chunk = json.loads(line)

            chunk_id = chunk["chunk_id"]
            source_id = chunk["source_id"]
            text = chunk["text"]

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk: {chunk_id}"
                )

            if source_id not in sources:
                raise ValueError(
                    f"Unexpected source: {source_id}"
                )

            source = sources[source_id]

            if chunk["url"] != source["url"]:
                raise ValueError(
                    f"Source URL mismatch: {chunk_id}"
                )

            if chunk["family"] != source["family"]:
                raise ValueError(
                    f"Regulatory family mismatch: {chunk_id}"
                )

            actual_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            if actual_hash != chunk["text_sha256"]:
                raise ValueError(
                    f"Passage checksum mismatch: {chunk_id}"
                )

            if not text.strip():
                raise ValueError(
                    f"Empty chunk: {chunk_id}"
                )

            if chunk["token_count"] > 254:
                raise ValueError(
                    f"Chunk too long: {chunk_id}"
                )

            seen_ids.add(chunk_id)
            seen_sources.add(source_id)

            records.append({
                "id": chunk_id,
                "text": text,
                "metadata": {
                    "source_id": source_id,
                    "title": chunk["title"],
                    "section": chunk["section"],
                    "url": chunk["url"],
                    "family": chunk["family"],
                    "kind": chunk["kind"],
                    "publisher": chunk["publisher"],
                    "jurisdiction": chunk["jurisdiction"],
                    "source_sha256": chunk["source_sha256"],
                    "text_sha256": chunk["text_sha256"],
                    "token_count": chunk["token_count"],
                    "review_status": "pending_content_review",
                },
            })

    if seen_sources != set(sources):
        raise ValueError(
            "Not all indexable sources are represented."
        )

    if len(seen_sources) != 15:
        raise ValueError(
            "Expected 15 regulatory sources."
        )

    return records


# ==================================================
# Create persistent Chroma collections
# ==================================================

def recreate_collection(client, name):
    """Replace only the selected BankAssist collection."""

    existing = {
        collection.name
        if hasattr(collection, "name")
        else str(collection)
        for collection in client.list_collections()
    }

    if name in existing:

        print(
            f"Removing previous collection: {name}"
        )

        client.delete_collection(name=name)

    return client.create_collection(
        name=name,
        embedding_function=None,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )


# ==================================================
# Generate embeddings and store records
# ==================================================

def index_records(collection, records):
    """Embed and store original records in batches."""

    total = len(records)

    print(
        f"\nIndexing {total:,} records "
        f"into {collection.name}"
    )

    started = perf_counter()

    for offset in range(
        0,
        total,
        BATCH_SIZE,
    ):

        batch = records[
            offset:offset + BATCH_SIZE
        ]

        texts = [
            record["text"]
            for record in batch
        ]

        embeddings = embed_texts(
            texts,
            batch_size=32,
        )

        collection.add(
            ids=[
                record["id"]
                for record in batch
            ],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                record["metadata"]
                for record in batch
            ],
        )

        completed = offset + len(batch)

        if (
            completed % 1024 == 0
            or completed == total
        ):
            print(
                f"  Indexed {completed:,}/{total:,}",
                flush=True,
            )

    elapsed = perf_counter() - started

    actual_count = collection.count()

    if actual_count != total:
        raise RuntimeError(
            f"Index count mismatch: "
            f"{actual_count} != {total}"
        )

    print(
        f"[PASS] {collection.name}: "
        f"{actual_count:,} records"
    )

    print(
        f"Indexing duration: {elapsed:.2f} seconds"
    )

    return actual_count


# ==================================================
# Main indexing pipeline
# ==================================================

def main():

    started = perf_counter()

    ensure_directories()

    print("=" * 65)
    print("BANKASSIST VECTOR INDEX BUILDER")
    print("=" * 65)

    print("\nVerifying index inputs...")

    fingerprints = input_fingerprints()

    intent_records = load_intent_records()

    regulation_records = (
        load_regulation_records()
    )

    print(
        "BANKING77 training records:",
        len(intent_records),
    )

    print(
        "Official regulatory chunks:",
        len(regulation_records),
    )

    print("\nLoading embedding model...")

    get_embedding_model()

    client = get_client()

    # Remove the old completion manifest first.
    # An interrupted rebuild must not appear complete.
    INDEX_MANIFEST.unlink(
        missing_ok=True
    )

    intents = recreate_collection(
        client,
        INTENT_COLLECTION,
    )

    intent_count = index_records(
        intents,
        intent_records,
    )

    regulations = recreate_collection(
        client,
        REGULATION_COLLECTION,
    )

    regulation_count = index_records(
        regulations,
        regulation_records,
    )

    manifest = {
        "built_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "fingerprints": fingerprints,
        "distance_metric": "cosine",
        "normalized_embeddings": True,
        "reference_review_status":
            "pending_content_review",
        "collections": {
            INTENT_COLLECTION: intent_count,
            REGULATION_COLLECTION: regulation_count,
        },
        "build_seconds": round(
            perf_counter() - started,
            2,
        ),
    }

    temporary = INDEX_MANIFEST.with_suffix(
        ".json.part"
    )

    temporary.write_text(
        json.dumps(
            manifest,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary.replace(
        INDEX_MANIFEST
    )

    print("\n" + "=" * 65)
    print("VECTOR INDEX BUILD COMPLETED")
    print("=" * 65)

    print(
        "Intent vectors:",
        intent_count,
    )

    print(
        "Regulatory vectors:",
        regulation_count,
    )

    print(
        "Total vectors:",
        intent_count + regulation_count,
    )

    print(
        "Build duration:",
        manifest["build_seconds"],
        "seconds",
    )

    print("Database path:", CHROMA_DIR)
    print("Manifest path:", INDEX_MANIFEST)

    print("\nNo test records were indexed.")
    print("No complaint records were indexed.")
    print("No LLM API calls were made.")


if __name__ == "__main__":
    main()
