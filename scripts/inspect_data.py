"""Validate and inspect BankAssist's original source data."""

import csv
import hashlib
import json
from collections import Counter

from bs4 import BeautifulSoup

from bankassist.config import (
    ROOT_DIR,
    BANKING77_DIR,
    TRAIN_FILE,
    TEST_FILE,
    CATEGORIES_FILE,
    ORIGINAL_REFERENCES_DIR,
    COMPLAINTS_FILE,
    SUPPORTED_INTENTS,
)


REFERENCE_FILES = (
    "reg_e_1005_2.html",
    "reg_e_1005_3.html",
    "reg_e_1005_6.html",
    "reg_e_1005_11.html",
    "reg_e_interp_11.html",
    "reg_e_1005_30.html",
    "reg_e_1005_33.html",
    "reg_z_1026_12.html",
    "reg_z_1026_13.html",
    "eft_faqs.html",
    "unauthorized_transactions.html",
    "card_security.html",
    "credit_card_disputes.html",
    "money_transfers.html",
    "complaint_process.html",
    "cfpb_reuse_policy.html",
)

EXPECTED_COUNTS = {
    "train.csv": 10003,
    "test.csv": 3080,
}

EXPECTED_HASHES = {
    "train.csv": (
        "b06e26ac675513959a63135f11b94ea7786"
        "ed02da65db93a5650d8838cbc664b"
    ),
    "test.csv": (
        "d12d6e3bc4c3103966ae786dc435913c0"
        "c563dfa328f5a3646d0e62cfeeb474d"
    ),
}


def heading(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)

    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files():
    heading("1. REQUIRED SOURCE FILES")

    files = [
        TRAIN_FILE,
        TEST_FILE,
        CATEGORIES_FILE,
        BANKING77_DIR / "BANKING77_Paper.pdf",
        COMPLAINTS_FILE,
        COMPLAINTS_FILE.parent
        / "complaint_dataset_documentation.html",
    ]

    files.extend(
        ORIGINAL_REFERENCES_DIR / name
        for name in REFERENCE_FILES
    )

    missing = []

    for path in files:
        relative = path.relative_to(ROOT_DIR)

        if not path.is_file() or path.stat().st_size == 0:
            missing.append(str(relative))
            print(f"[FAIL] {relative}")
        else:
            size = path.stat().st_size / 1024
            print(f"[OK] {relative} ({size:,.1f} KB)")

    require(
        not missing,
        f"Missing or empty files: {missing}",
    )

    print(f"\nAll {len(files)} source files are present.")


def load_categories():
    with CATEGORIES_FILE.open(
        encoding="utf-8-sig"
    ) as file:
        categories = json.load(file)

    require(
        isinstance(categories, list)
        and all(
            isinstance(item, str) and item.strip()
            for item in categories
        ),
        "Invalid categories.json format.",
    )

    require(
        len(categories) == 77
        and len(set(categories)) == 77,
        "Expected 77 unique categories.",
    )

    return set(categories)


def load_banking_partition(path, categories):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        require(
            {"text", "category"}.issubset(
                reader.fieldnames or []
            ),
            f"Invalid CSV columns: {path.name}",
        )

        rows = list(reader)

    require(
        len(rows) == EXPECTED_COUNTS[path.name],
        f"Incorrect record count in {path.name}: "
        f"{len(rows)}",
    )

    require(
        all(
            (row.get("text") or "").strip()
            and (row.get("category") or "").strip()
            for row in rows
        ),
        f"Empty records in {path.name}",
    )

    labels = set(row["category"] for row in rows)

    require(
        labels == categories,
        f"Invalid categories in {path.name}",
    )

    checksum = sha256_file(path)

    print(f"\nFile: {path.name}")
    print(f"Records: {len(rows):,}")
    print(f"Categories: {len(labels)}")
    print(f"SHA-256: {checksum}")

    require(
        checksum == EXPECTED_HASHES[path.name],
        f"Published checksum mismatch: {path.name}",
    )

    print("Checksum: MATCH")

    return rows


def normalize_text(text):
    return " ".join(text.casefold().split())


def inspect_banking77():
    heading("2. BANKING77")

    categories = load_categories()

    require(
        SUPPORTED_INTENTS.issubset(categories),
        "A supported resolution intent is missing "
        "from the original category vocabulary.",
    )

    train = load_banking_partition(
        TRAIN_FILE, categories
    )

    test = load_banking_partition(
        TEST_FILE, categories
    )

    train_texts = {
        normalize_text(row["text"])
        for row in train
    }

    test_texts = {
        normalize_text(row["text"])
        for row in test
    }

    overlap = train_texts & test_texts

    print("\nTotal records:", len(train) + len(test))
    print("Original intent categories:", len(categories))

    print(
        "Repeated training texts:",
        len(train) - len(train_texts),
    )

    print(
        "Repeated testing texts:",
        len(test) - len(test_texts),
    )

    print(
        "Shared normalized texts across partitions:",
        len(overlap),
    )

    print(
        "Test records overlapping training:",
        sum(
            normalize_text(row["text"]) in train_texts
            for row in test
        ),
    )

    print("\nFirst three training records:")

    for row in train[:3]:
        print(f"  Text: {row['text']}")
        print(f"  Label: {row['category']}\n")

    with (
        BANKING77_DIR / "BANKING77_Paper.pdf"
    ).open("rb") as file:
        require(
            file.read(5) == b"%PDF-",
            "Invalid research paper PDF header.",
        )

    print("[PASS] BANKING77 inspection")


def inspect_references():
    heading("3. CFPB REFERENCE DOCUMENTS")

    error_markers = (
        "access denied",
        "page not found",
        "403 forbidden",
        "404 not found",
        "just a moment",
        "service unavailable",
    )

    for filename in REFERENCE_FILES:
        path = ORIGINAL_REFERENCES_DIR / filename

        soup = BeautifulSoup(
            path.read_bytes(),
            "html.parser",
        )

        title = (
            soup.title.get_text(strip=True)
            if soup.title
            else ""
        )

        require(
            bool(title),
            f"Missing HTML title: {filename}",
        )

        require(
            not any(
                marker in title.casefold()
                for marker in error_markers
            ),
            f"Possible error page: {filename}",
        )

        for element in soup(
            ["script", "style", "noscript"]
        ):
            element.decompose()

        text = soup.get_text(
            separator=" ",
            strip=True,
        )

        require(
            len(text) >= 500,
            f"Unexpectedly short document: {filename}",
        )

        print(f"[OK] {filename}")
        print(f"     Title: {title}")
        print(f"     Characters: {len(text):,}")

    print("\n[PASS] Preliminary reference inspection")


def inspect_complaints():
    from datetime import date, datetime

    heading("4. CFPB CONSUMER COMPLAINTS")

    selected_products = {
        "Checking or savings account",
        "Credit card",
        "Money transfer, virtual currency, or money service",
    }

    output_columns = [
        "Complaint ID",
        "Date received",
        "Product",
        "Sub-product",
        "Issue",
        "Sub-issue",
        "Company",
        "Company response to consumer",
        "Timely response?",
    ]

    output_path = (
        COMPLAINTS_FILE.parent.parent / "processed.csv"
    )

    temporary_path = output_path.with_suffix(".csv.part")

    csv.field_size_limit(10_000_000)

    total = 0
    selected = 0
    invalid_dates = 0

    products = Counter()
    months = Counter()
    issues = Counter()
    responses = Counter()
    timely_responses = Counter()

    print("Processing original complaint dataset...")
    print("The original file will remain unchanged.")
    print("Filtering year: 2025")

    try:
        with (
            COMPLAINTS_FILE.open(
                encoding="utf-8-sig",
                newline="",
            ) as source,
            temporary_path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as destination,
        ):

            reader = csv.DictReader(source)

            original_columns = set(
                reader.fieldnames or []
            )

            missing_columns = (
                set(output_columns) - original_columns
            )

            require(
                not missing_columns,
                f"Missing complaint columns: "
                f"{sorted(missing_columns)}",
            )

            print("\nOriginal CSV columns:")

            for column in reader.fieldnames:
                print(f"  - {column}")

            has_narratives = (
                "Consumer complaint narrative"
                in original_columns
            )

            print(
                "\nNarrative column available:",
                has_narratives,
            )

            if not has_narratives:
                print(
                    "Narratives unavailable in this "
                    "database export."
                )
                print(
                    "Using complaint records "
                    "for analytics only."
                )

            writer = csv.DictWriter(
                destination,
                fieldnames=output_columns,
                extrasaction="ignore",
            )

            writer.writeheader()

            for row in reader:
                total += 1

                if total % 1_000_000 == 0:
                    print(
                        f"Scanned {total:,} records | "
                        f"Selected {selected:,}"
                    )

                received = (
                    row.get("Date received") or ""
                ).strip()

                try:
                    received_date = date.fromisoformat(
                        received[:10]
                    )
                except ValueError:
                    try:
                        received_date = datetime.strptime(
                            received, "%m/%d/%Y"
                        ).date()
                    except ValueError:
                        invalid_dates += 1
                        continue

                if received_date.year != 2025:
                    continue

                product = (
                    row.get("Product") or ""
                )

                if product not in selected_products:
                    continue

                writer.writerow(row)

                selected += 1

                products[product] += 1

                months[
                    received_date.strftime("%Y-%m")
                ] += 1

                issues[
                    row.get("Issue") or "Missing"
                ] += 1

                responses[
                    row.get("Company response to consumer")
                    or "Missing"
                ] += 1

                timely_responses[
                    row.get("Timely response?")
                    or "Missing"
                ] += 1

        require(
            total > 0,
            "Original complaint dataset is empty.",
        )

        require(
            selected > 0,
            "No complaints match the selected filters.",
        )

        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print("\nComplaint processing results")
    print("-" * 50)

    print(f"Original records: {total:,}")
    print(f"Selected records: {selected:,}")
    print(f"Excluded records: {total - selected:,}")
    print(f"Invalid or missing dates: {invalid_dates:,}")

    print("\nSelected financial products:")

    for product, count in products.most_common():
        print(f"  {product}: {count:,}")

    print("\nMonthly distribution:")

    for month, count in sorted(months.items()):
        print(f"  {month}: {count:,}")

    print("\nTop 10 reported issues:")

    for issue, count in issues.most_common(10):
        print(f"  {issue}: {count:,}")

    print("\nCompany responses:")

    for response, count in responses.most_common():
        print(f"  {response}: {count:,}")

    print("\nTimely responses:")

    for response, count in timely_responses.most_common():
        print(f"  {response}: {count:,}")

    print(
        "\nOriginal file size:",
        f"{COMPLAINTS_FILE.stat().st_size / 1024**3:.2f} GiB",
    )

    print(
        "Processed file size:",
        f"{output_path.stat().st_size / 1024**2:.2f} MiB",
    )

    print(
        "Processed dataset:",
        output_path.relative_to(ROOT_DIR),
    )

    print("[PASS] Complaint dataset processing")


def main():
    try:
        check_files()
        inspect_banking77()
        inspect_references()
        inspect_complaints()

    except (OSError, ValueError, csv.Error) as error:
        print(f"\n[FAILED] {error}")
        raise SystemExit(1) from error

    heading("DATA INSPECTION COMPLETED")

    print("All initial data checks passed.")
    print("Original data remains unchanged.")
    print("Detailed regulatory verification is pending.")
    print("No LLM API calls were made.")


if __name__ == "__main__":
    main()
