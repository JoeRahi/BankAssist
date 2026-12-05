"""Offline BANKING77 intent classification benchmark."""

import hashlib
import json
import time
import unicodedata

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "banking77"

OUTPUT_DIR = ROOT / "results" / "evaluation"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5

BATCH_SIZE = 64


# ==================================================
# Dataset integrity and overlap checking
# ==================================================

def normalize_text(text):

    text = unicodedata.normalize(
        "NFKC",
        str(text),
    )

    return " ".join(
        text.casefold().split()
    )


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_dataset():

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    required = {"text", "category"}

    for name, frame in [
        ("train", train),
        ("test", test),
    ]:

        if not required.issubset(frame.columns):

            raise ValueError(
                f"Invalid {name} dataset columns."
            )

        if frame[["text", "category"]].isna().any().any():

            raise ValueError(
                f"Missing values in {name} dataset."
            )

        if frame["text"].map(normalize_text).eq("").any():

            raise ValueError(
                f"Empty question in {name} dataset."
            )

    train_categories = set(train["category"])
    test_categories = set(test["category"])

    if len(train_categories) != 77:

        raise ValueError(
            "Expected 77 BANKING77 training categories."
        )

    if train_categories != test_categories:

        raise ValueError(
            "Train/test category mismatch."
        )

    original_test_count = len(test)

    test["original_test_row"] = np.arange(
        1,
        len(test) + 1,
    )

    train_normalized = set(
        train["text"].map(normalize_text)
    )

    overlap = test["text"].map(
        normalize_text
    ).isin(train_normalized)

    overlap_count = int(overlap.sum())

    # Exclude test records appearing in training.
    # Retain the original training split.

    clean_test = test.loc[
        ~overlap
    ].reset_index(drop=True)

    metadata = {
        "dataset": "BANKING77",
        "train_rows": int(len(train)),
        "original_test_rows": int(original_test_count),
        "excluded_train_test_overlap": overlap_count,
        "evaluated_test_rows": int(len(clean_test)),
        "number_of_categories": len(train_categories),
        "train_sha256": sha256_file(train_path),
        "test_sha256": sha256_file(test_path),
        "overlap_normalization": (
            "Unicode NFKC, casefold, whitespace normalization"
        ),
    }

    print("\nDATASET INFORMATION")

    print(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    return (
        train,
        clean_test,
        sorted(train_categories),
        metadata,
    )


# ==================================================
# Classification metrics
# ==================================================

def calculate_metrics(
    expected,
    predicted,
    labels,
):

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            expected,
            predicted,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(
                expected,
                predicted,
            )
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "correct_predictions": int(
            np.sum(
                np.asarray(expected)
                == np.asarray(predicted)
            )
        ),
        "evaluated_predictions": len(expected),
    }


# ==================================================
# Baseline: TF-IDF lexical similarity
# ==================================================

def evaluate_tfidf(
    train_texts,
    train_labels,
    test_texts,
):

    print("\nRunning TF-IDF baseline...")

    start = time.perf_counter()

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        norm="l2",
        sublinear_tf=True,
    )

    train_vectors = vectorizer.fit_transform(
        train_texts
    )

    preparation_seconds = (
        time.perf_counter() - start
    )

    predictions = []

    start = time.perf_counter()

    test_vectors = vectorizer.transform(
        test_texts
    )

    for offset in range(
        0,
        len(test_texts),
        BATCH_SIZE,
    ):

        batch = test_vectors[
            offset:offset + BATCH_SIZE
        ]

        similarities = (
            batch @ train_vectors.T
        ).toarray()

        best_indices = similarities.argmax(
            axis=1
        )

        predictions.extend(
            train_labels[best_indices].tolist()
        )

    query_seconds = (
        time.perf_counter() - start
    )

    timing = {
        "preparation_seconds": preparation_seconds,
        "test_processing_seconds": query_seconds,
        "mean_ms_per_test_query": (
            query_seconds * 1000
            / len(test_texts)
        ),
    }

    return predictions, timing


# ==================================================
# Semantic retrieval: Top 1 and 5-NN
# ==================================================

def evaluate_semantic(
    train_texts,
    train_labels,
    test_texts,
    expected,
):

    print("\nLoading the local embedding model...")

    start = time.perf_counter()

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
        local_files_only=True,
    )

    model_loading_seconds = (
        time.perf_counter() - start
    )

    print("\nEncoding training examples...")

    start = time.perf_counter()

    train_vectors = model.encode(
        train_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    train_encoding_seconds = (
        time.perf_counter() - start
    )

    print("\nEncoding held-out test examples...")

    start = time.perf_counter()

    test_vectors = model.encode(
        test_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    test_encoding_seconds = (
        time.perf_counter() - start
    )

    top1_predictions = []
    knn_predictions = []
    retrieved_categories = []
    nearest_distances = []

    retrieval_hits = 0

    print("\nRunning semantic similarity search...")

    start = time.perf_counter()

    for offset in range(
        0,
        len(test_vectors),
        BATCH_SIZE,
    ):

        batch = test_vectors[
            offset:offset + BATCH_SIZE
        ]

        # Normalized embeddings:
        # dot product equals cosine similarity.

        scores = batch @ train_vectors.T

        # Stable ranking makes tie behavior reproducible.

        indices = np.argsort(
            -scores,
            axis=1,
            kind="stable",
        )[:, :TOP_K]

        for row, neighbors in enumerate(indices):

            categories = train_labels[
                neighbors
            ].tolist()

            top1_predictions.append(
                categories[0]
            )

            # Majority vote.
            # Ties favor the closest retrieved category.

            votes = Counter(categories)

            prediction = max(
                categories,
                key=lambda label: votes[label],
            )

            knn_predictions.append(
                prediction
            )

            retrieved_categories.append(
                categories
            )

            nearest_distances.append(
                float(
                    np.clip(
                        1.0 - scores[
                            row,
                            neighbors[0]
                        ],
                        0.0,
                        2.0,
                    )
                )
            )

            if expected[
                offset + row
            ] in categories:

                retrieval_hits += 1

    retrieval_seconds = (
        time.perf_counter() - start
    )

    timing = {
        "model_loading_seconds": model_loading_seconds,
        "train_encoding_seconds": train_encoding_seconds,
        "test_encoding_seconds": test_encoding_seconds,
        "retrieval_seconds": retrieval_seconds,
        "test_processing_seconds": (
            test_encoding_seconds
            + retrieval_seconds
        ),
        "mean_ms_per_test_query": (
            (
                test_encoding_seconds
                + retrieval_seconds
            )
            * 1000
            / len(test_texts)
        ),
    }

    return {
        "top1_predictions": top1_predictions,
        "knn_predictions": knn_predictions,
        "retrieved_categories": retrieved_categories,
        "nearest_distances": nearest_distances,
        "retrieval_hit_at_5": (
            retrieval_hits / len(expected)
        ),
        "embedding_dimension": int(
            train_vectors.shape[1]
        ),
        "timing": timing,
    }


# ==================================================
# Main evaluation
# ==================================================

def main():

    total_start = time.perf_counter()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, test, labels, metadata = (
        load_dataset()
    )

    train_texts = train["text"].tolist()

    train_labels = train[
        "category"
    ].to_numpy()

    test_texts = test["text"].tolist()

    expected = test["category"].tolist()

    tfidf_predictions, tfidf_timing = (
        evaluate_tfidf(
            train_texts,
            train_labels,
            test_texts,
        )
    )

    semantic = evaluate_semantic(
        train_texts,
        train_labels,
        test_texts,
        expected,
    )

    methods = {
        "tfidf_top1": tfidf_predictions,
        "semantic_top1": semantic[
            "top1_predictions"
        ],
        "semantic_knn5": semantic[
            "knn_predictions"
        ],
    }

    metrics = {}

    reports = {}

    for method, predictions in methods.items():

        metrics[method] = calculate_metrics(
            expected,
            predictions,
            labels,
        )

        reports[method] = classification_report(
            expected,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        )

    summary = {
        "dataset": metadata,
        "embedding_model": MODEL_NAME,
        "embedding_dimension": semantic[
            "embedding_dimension"
        ],
        "distance_metric": "cosine",
        "top_k": TOP_K,
        "metrics": metrics,
        "retrieval_hit_at_5": semantic[
            "retrieval_hit_at_5"
        ],
        "timing": {
            "tfidf": tfidf_timing,
            "semantic": semantic["timing"],
        },
        "external_llm_api_requests": 0,
        "limitations": [
            "Offline retrieval-based benchmark.",
            "Does not measure full LLM agent accuracy.",
            "Exact cosine search, not approximate ChromaDB search.",
            "Batch average processing time, not interactive latency.",
            "Only normalized exact train-test overlap is excluded.",
            "Near duplicates and within-test duplicates may remain.",
        ],
    }

    predictions_frame = test[
        [
            "original_test_row",
            "text",
            "category",
        ]
    ].copy()

    predictions_frame = predictions_frame.rename(
        columns={
            "category": "expected_intent"
        }
    )

    for method, predictions in methods.items():

        predictions_frame[method] = predictions

        predictions_frame[
            method + "_correct"
        ] = (
            predictions_frame[method]
            == predictions_frame["expected_intent"]
        )

    predictions_frame[
        "retrieved_categories"
    ] = [
        json.dumps(categories)
        for categories in semantic[
            "retrieved_categories"
        ]
    ]

    predictions_frame[
        "nearest_cosine_distance"
    ] = semantic["nearest_distances"]

    predictions_frame.to_csv(
        OUTPUT_DIR / "intent_predictions.csv",
        index=False,
    )

    with (
        OUTPUT_DIR / "intent_classification_reports.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            reports,
            file,
            indent=2,
        )

    summary["total_runtime_seconds"] = (
        time.perf_counter() - total_start
    )

    with (
        OUTPUT_DIR / "intent_metrics.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    print("\n" + "=" * 65)

    print("BANKING77 EVALUATION RESULTS")

    print("=" * 65)

    table = pd.DataFrame(metrics).T

    print(
        table.to_string(
            float_format=lambda value: (
                f"{value:.4f}"
            )
        )
    )

    print(
        "\nSemantic retrieval hit@5: "
        f"{summary['retrieval_hit_at_5']:.2%}"
    )

    print(
        "\nTiming information:"
    )

    print(
        json.dumps(
            summary["timing"],
            indent=2,
        )
    )

    print(
        "\nTotal runtime: "
        f"{summary['total_runtime_seconds']:.2f}s"
    )

    print(
        "\nResults saved to:"
    )

    print(OUTPUT_DIR)

    print("\nEvaluation completed.")


if __name__ == "__main__":

    main()
