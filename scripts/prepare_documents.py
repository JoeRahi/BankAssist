"""Prepare authentic CFPB reference documents for RAG."""

import csv
import hashlib
import json
import re

from datetime import datetime, timezone
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString
from transformers import AutoTokenizer

from bankassist.config import (
    ROOT_DIR,
    SOURCES_FILE,
    ORIGINAL_REFERENCES_DIR,
    EXTRACTED_REFERENCES_DIR,
    CHUNKS_FILE,
    MANIFESTS_DIR,
    EMBEDDING_MODEL,
    EMBEDDING_MAX_TOKENS,
    CHUNK_SIZE_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    ensure_directories,
)


PUBLISHER = "Consumer Financial Protection Bureau"

REUSE_POLICY = (
    "https://www.consumerfinance.gov/"
    "privacy/website-privacy-policy/"
)

MANIFEST_FILE = (
    MANIFESTS_DIR / "reference_preparation.json"
)


# ==================================================
# Utility functions
# ==================================================

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_text(text: str) -> str:
    """Normalize whitespace without rewriting source text."""

    return re.sub(r"\s+", " ", text).strip()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


# ==================================================
# Load source inventory
# ==================================================

def load_sources() -> list[dict]:

    with SOURCES_FILE.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        required_columns = {
            "source_id",
            "filename",
            "family",
            "kind",
            "expected_heading",
            "url",
            "index",
        }

        require(
            required_columns.issubset(
                reader.fieldnames or []
            ),
            "Invalid source inventory columns.",
        )

        sources = list(reader)

    require(
        len(sources) == 16,
        "Expected 16 source inventory entries.",
    )

    require(
        len({s["source_id"] for s in sources})
        == len(sources),
        "Duplicate source IDs.",
    )

    for source in sources:

        parsed = urlparse(source["url"])

        require(
            parsed.scheme == "https"
            and parsed.hostname
            == "www.consumerfinance.gov",
            f"Unexpected URL: {source['url']}",
        )

        require(
            source["index"] in {"yes", "no"},
            f"Invalid index flag: {source['source_id']}",
        )

        require(
            re.fullmatch(
                r"[a-z0-9_]+",
                source["source_id"],
            ) is not None,
            "Invalid source ID.",
        )

        require(
            source["filename"]
            == source["source_id"] + ".html",
            "Unexpected source filename.",
        )

        path = (
            ORIGINAL_REFERENCES_DIR
            / source["filename"]
        )

        require(
            path.is_file(),
            f"Missing document: {path}",
        )

    require(
        sum(s["index"] == "yes" for s in sources)
        == 15,
        "Expected 15 indexable references.",
    )

    return sources


# ==================================================
# HTML extraction
# ==================================================

def find_document_heading(soup, expected_heading):

    expected = normalize_text(
        expected_heading
    ).casefold()

    for heading in soup.find_all("h1"):

        text = normalize_text(
            heading.get_text(" ", strip=True)
        )

        if expected in text.casefold():
            return heading

    raise ValueError(
        "Expected document heading not found: "
        f"{expected_heading}"
    )


def find_content_container(heading):
    """Locate the main region containing the document."""

    for parent in heading.parents:

        if (
            parent.name == "main"
            or parent.get("role") == "main"
            or parent.get("id") in {
                "main",
                "main-content",
                "content",
            }
        ):
            return parent

    raise ValueError(
        "Main content container was not found. "
        "Inspect the saved HTML structure."
    )


def collect_text_blocks(container, heading):
    """
    Extract source text in document order.

    Preserve text from paragraphs, headings,
    list items, tables and nested regulatory content.
    """

    block_tags = {
        "h1", "h2", "h3", "h4", "h5", "h6",
        "p", "li", "dt", "dd",
        "div", "section", "article",
        "td", "th", "blockquote",
    }

    blocks = []
    current_parent = None
    buffer = []
    started = False

    def flush():

        if not buffer:
            return

        text = normalize_text("".join(buffer))

        if text:
            tag_name = (
                current_parent.name
                if current_parent is not None
                else "text"
            )

            blocks.append({
                "tag": tag_name,
                "text": text,
            })

        buffer.clear()

    for element in container.descendants:

        if element is heading:
            started = True
            continue

        if not started:
            continue

        if not isinstance(element, NavigableString):
            continue

        parent = element.parent

        if parent is None:
            continue

        nearest_block = None

        for ancestor in element.parents:

            if ancestor is container:
                break

            if ancestor.name in block_tags:
                nearest_block = ancestor
                break

        if nearest_block is not current_parent:

            flush()
            current_parent = nearest_block

        buffer.append(str(element))

    flush()

    return blocks


def extract_document(source: dict) -> dict:

    path = (
        ORIGINAL_REFERENCES_DIR
        / source["filename"]
    )

    raw_bytes = path.read_bytes()

    soup = BeautifulSoup(
        raw_bytes,
        "html.parser",
    )

    heading = find_document_heading(
        soup,
        source["expected_heading"],
    )

    title = normalize_text(
        heading.get_text(" ", strip=True)
    )

    container = find_content_container(heading)

    # Remove non-document interface elements.
    # Do not remove hidden interpretation panels.
    for element in container.find_all([
        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "form",
        "button",
        "svg",
        "iframe",
    ]):
        element.decompose()

    blocks = collect_text_blocks(
        container,
        heading,
    )

    cleaned = []

    ignored_lines = {
        "back to top",
        "search this regulation",
        "view all versions of this regulation",
        "skip to main content",
    }

    for block in blocks:

        text = block["text"]
        lower = text.casefold()

        if lower in ignored_lines:
            continue

        if lower.startswith("page last modified"):
            continue

        cleaned.append(block)

    text = "\n\n".join(
        block["text"]
        for block in cleaned
    )

    require(
        len(text) >= 100,
        f"Extracted text too short: {source['source_id']}",
    )

    require(
        title.casefold() in text.casefold(),
        f"Document title missing: {source['source_id']}",
    )

    kind = source["kind"]

    if kind == "regulation":
        kind = "regulation_with_commentary"

    return {
        "source_id": source["source_id"],
        "title": title,
        "filename": source["filename"],
        "url": source["url"],
        "family": source["family"],
        "kind": kind,
        "publisher": PUBLISHER,
        "jurisdiction": "US",
        "source_sha256": sha256_bytes(raw_bytes),
        "retrieved_at_utc": None,
        "reuse_policy_url": REUSE_POLICY,
        "blocks": cleaned,
        "text": text,
    }


# ==================================================
# Section grouping
# ==================================================

def group_sections(document: dict) -> list[dict]:
    """
    Keep original heading boundaries where available.
    Regulatory numbering remains in the source text.
    """

    sections = []

    current_heading = document["title"]
    current_blocks = []

    for block in document["blocks"]:

        text = block["text"]
        tag = block["tag"]

        is_heading = tag in {
            "h1", "h2", "h3", "h4", "h5", "h6"
        }

        # CFPB regulations also use numbered
        # paragraphs for subsection headings.
        is_regulatory_heading = (
            document["family"]
            in {"reg_e", "reg_z", "remittance"}
            and re.match(
                r"^\([a-z]\)\s+",
                text,
            )
            is not None
            and len(text) < 180
        )

        if (
            is_heading or is_regulatory_heading
        ) and current_blocks:

            sections.append({
                "heading": current_heading,
                "text": "\n\n".join(current_blocks),
            })

            current_heading = text
            current_blocks = []

        elif is_heading:
            current_heading = text

        current_blocks.append(text)

    if current_blocks:
        sections.append({
            "heading": current_heading,
            "text": "\n\n".join(current_blocks),
        })

    return sections


# ==================================================
# Token-based chunking
# ==================================================

def split_text(text: str, tokenizer) -> list[str]:
    """
    Use actual model token boundaries.

    Preserve original character spans rather than
    generating or paraphrasing document text.
    """

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )

    offsets = encoded["offset_mapping"]

    if not offsets:
        return []

    chunks = []

    start = 0
    total = len(offsets)

    while start < total:

        end = min(
            start + CHUNK_SIZE_TOKENS,
            total,
        )

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk = text[
            char_start:char_end
        ].strip()

        if chunk:
            chunks.append(chunk)

        if end == total:
            break

        start = end - CHUNK_OVERLAP_TOKENS

    return chunks


def create_chunks(document, tokenizer):

    chunks = []

    sections = group_sections(document)

    for section in sections:

        pieces = split_text(
            section["text"],
            tokenizer,
        )

        for text in pieces:

            number = len(chunks) + 1

            token_count = len(
                tokenizer.encode(
                    text,
                    add_special_tokens=False,
                )
            )

            model_token_count = len(
                tokenizer.encode(
                    text,
                    add_special_tokens=True,
                )
            )

            require(
                model_token_count
                <= EMBEDDING_MAX_TOKENS,
                "Chunk exceeds embedding model limit.",
            )

            text_hash = sha256_bytes(
                text.encode("utf-8")
            )

            chunk_id = (
                f"{document['source_id']}:"
                f"{number:04d}:"
                f"{text_hash[:12]}"
            )

            chunks.append({
                "chunk_id": chunk_id,
                "source_id": document["source_id"],
                "title": document["title"],
                "section": section["heading"],
                "text": text,
                "token_count": token_count,
                "url": document["url"],
                "family": document["family"],
                "kind": document["kind"],
                "publisher": document["publisher"],
                "jurisdiction": "US",
                "source_sha256":
                    document["source_sha256"],
                "text_sha256": text_hash,
            })

    require(
        bool(chunks),
        f"No chunks created: {document['source_id']}",
    )

    return chunks


# ==================================================
# Main pipeline
# ==================================================

def main():

    ensure_directories()

    require(
        0 <= CHUNK_OVERLAP_TOKENS < CHUNK_SIZE_TOKENS,
        "Invalid chunk configuration.",
    )

    sources = load_sources()

    print("=" * 65)
    print("BANKASSIST DOCUMENT PREPARATION")
    print("=" * 65)

    print("\nLoading local embedding tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL,
        use_fast=True,
        local_files_only=True,
    )

    require(
        tokenizer.is_fast,
        "Fast tokenizer is required.",
    )

    all_chunks = []
    documents = []
    manifest_documents = []

    for source in sources:

        if source["index"] != "yes":

            print(
                "[SKIP DOCUMENTATION]",
                source["filename"],
            )

            continue

        document = extract_document(source)

        chunks = create_chunks(
            document,
            tokenizer,
        )

        documents.append(document)
        all_chunks.extend(chunks)

        manifest_documents.append({
            "source_id": document["source_id"],
            "title": document["title"],
            "filename": document["filename"],
            "url": document["url"],
            "publisher": document["publisher"],
            "family": document["family"],
            "kind": document["kind"],
            "jurisdiction": "US",
            "source_sha256":
                document["source_sha256"],
            "retrieved_at_utc": None,
            "reuse_policy_url": REUSE_POLICY,
            "characters": len(document["text"]),
            "chunks": len(chunks),
            "status": "pending_content_review",
        })

        print(
            f"[PASS] {document['source_id']}"
            f" | {len(document['text']):,} characters"
            f" | {len(chunks)} chunks"
        )

    require(
        len(documents) == 15,
        "Expected 15 extracted documents.",
    )

    require(
        len({
            chunk["chunk_id"]
            for chunk in all_chunks
        }) == len(all_chunks),
        "Duplicate chunk identifiers.",
    )

    # Check a provision required by our future
    # deterministic timeline tool.
    timeline_document = next(
        document
        for document in documents
        if document["source_id"] == "reg_e_1005_11"
    )

    timeline_text = normalize_text(
        timeline_document["text"]
    ).casefold()

    require(
        "no later than 60 days" in timeline_text,
        "Expected timeline provision was not extracted.",
    )

    # Save output only after all extraction checks.
    for document in documents:

        output_path = (
            EXTRACTED_REFERENCES_DIR
            / f"{document['source_id']}.txt"
        )

        output_path.write_text(
            document["text"],
            encoding="utf-8",
        )

    temporary_file = CHUNKS_FILE.with_suffix(
        ".jsonl.part"
    )

    with temporary_file.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:

        for chunk in all_chunks:

            file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False,
                ) + "\n"
            )

    temporary_file.replace(CHUNKS_FILE)

    manifest = {
        "publisher": PUBLISHER,
        "prepared_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size_tokens": CHUNK_SIZE_TOKENS,
        "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS,
        "document_count": len(documents),
        "chunk_count": len(all_chunks),
        "chunks_sha256": sha256_bytes(
            CHUNKS_FILE.read_bytes()
        ),
        "status": "pending_content_review",
        "documents": manifest_documents,
    }

    MANIFEST_FILE.write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("DOCUMENT PREPARATION COMPLETED")
    print("=" * 65)

    print("Documents:", len(documents))
    print("Chunks:", len(all_chunks))

    print(
        "Maximum chunk tokens:",
        max(c["token_count"] for c in all_chunks),
    )

    print(
        "Extracted directory:",
        EXTRACTED_REFERENCES_DIR.relative_to(ROOT_DIR),
    )

    print(
        "Chunks file:",
        CHUNKS_FILE.relative_to(ROOT_DIR),
    )

    print(
        "Manifest:",
        MANIFEST_FILE.relative_to(ROOT_DIR),
    )

    print("\nOriginal HTML files remain unchanged.")
    print("Content review required before indexing.")
    print("No LLM API calls were made.")


if __name__ == "__main__":
    main()
