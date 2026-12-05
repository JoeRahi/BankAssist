"""API usage tracking, request budgets and bounded retries."""

import json
import sqlite3

from contextlib import closing
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter, sleep
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage

from bankassist.config import (
    DATA_DIR,
    MAX_API_ATTEMPTS_PER_CASE,
    MAX_API_RETRIES,
    get_provider_config,
)

from bankassist.model import MAX_OUTPUT_TOKENS

from bankassist.schemas import UsageRecord


USAGE_DB = DATA_DIR / "usage.sqlite3"

MAX_CASE_API_SECONDS = 120

MAX_RETRY_DELAY = 10


# ==================================================
# Invocation result
# ==================================================

@dataclass
class InvocationResult:
    """Return an actual response and its usage records."""

    value: Any = None

    records: list[UsageRecord] = field(
        default_factory=list
    )

    error: str | None = None

    @property
    def success(self) -> bool:
        return self.error is None


class UsageBudgetError(RuntimeError):
    """The local application budget has been exhausted."""


# ==================================================
# Local SQLite usage ledger
# ==================================================

def connect_ledger(
    db_path: Path = USAGE_DB,
):

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        str(db_path),
        timeout=10,
    )

    connection.execute("""
        CREATE TABLE IF NOT EXISTS api_attempts (
            case_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            estimated_tokens INTEGER NOT NULL,
            latency_seconds REAL NOT NULL DEFAULT 0,
            record_json TEXT,
            PRIMARY KEY (case_id, attempt)
        )
    """)

    connection.commit()

    return connection


def reserve_attempt(
    case_id: UUID | str,
    estimated_tokens: int,
    db_path: Path = USAGE_DB,
) -> int:
    """Reserve an API attempt before making a request."""

    case_id = str(case_id)

    with closing(connect_ledger(db_path)) as connection:

        with connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            count, elapsed, pending = (
                connection.execute(
                    """
                    SELECT
                        COUNT(*),
                        COALESCE(SUM(latency_seconds), 0),
                        COALESCE(SUM(
                            CASE WHEN record_json IS NULL
                            THEN 1 ELSE 0 END
                        ), 0)
                    FROM api_attempts
                    WHERE case_id = ?
                    """,
                    (case_id,),
                ).fetchone()
            )

            if pending:

                raise UsageBudgetError(
                    "This case has an unfinished API "
                    "attempt. Start a new case if the "
                    "previous execution was interrupted."
                )

            if count >= MAX_API_ATTEMPTS_PER_CASE:

                raise UsageBudgetError(
                    "The maximum API attempts "
                    "for this case has been reached."
                )

            if elapsed >= MAX_CASE_API_SECONDS:

                raise UsageBudgetError(
                    "The case API time budget "
                    "has been reached."
                )

            attempt = count + 1

            connection.execute(
                """
                INSERT INTO api_attempts (
                    case_id,
                    attempt,
                    estimated_tokens
                )
                VALUES (?, ?, ?)
                """,
                (
                    case_id,
                    attempt,
                    estimated_tokens,
                ),
            )

    return attempt


def finish_attempt(
    case_id: UUID | str,
    record: UsageRecord,
    db_path: Path = USAGE_DB,
):
    """Save the actual outcome of a reserved request."""

    with closing(connect_ledger(db_path)) as connection:

        with connection:

            cursor = connection.execute(
                """
                UPDATE api_attempts
                SET latency_seconds = ?,
                    record_json = ?
                WHERE case_id = ?
                  AND attempt = ?
                  AND record_json IS NULL
                """,
                (
                    record.latency_seconds,
                    record.model_dump_json(),
                    str(case_id),
                    record.attempt,
                ),
            )

            if cursor.rowcount != 1:

                raise RuntimeError(
                    "API ledger reservation not found."
                )


def read_case_usage(
    case_id: UUID | str,
    db_path: Path = USAGE_DB,
) -> list[UsageRecord]:
    """Read completed API attempts for one case."""

    with closing(connect_ledger(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT record_json
            FROM api_attempts
            WHERE case_id = ?
              AND record_json IS NOT NULL
            ORDER BY attempt
            """,
            (str(case_id),),
        ).fetchall()

    return [
        UsageRecord.model_validate_json(row[0])
        for row in rows
    ]


# ==================================================
# Request size estimate
# ==================================================

def estimate_request_tokens(
    messages,
    request_schema=None,
) -> int:
    """Estimate request size for local bookkeeping.

    This is a rough heuristic, not a provider tokenizer
    or a measurement of actual token consumption.
    """

    payload = json.dumps(
        {
            "messages": messages,
            "schema_or_tools": request_schema,
        },
        default=str,
        ensure_ascii=False,
    )

    estimated_input = len(
        payload.encode("utf-8")
    )

    return estimated_input + MAX_OUTPUT_TOKENS


# ==================================================
# Extract actual provider usage
# ==================================================

def valid_token_count(value):

    if (
        type(value) is int
        and value >= 0
    ):
        return value

    return None


def extract_usage(response) -> dict:
    """Extract only genuinely reported API statistics."""

    raw = (
        response.get("raw")
        if isinstance(response, dict)
        else response
    )

    if not isinstance(raw, AIMessage):

        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "reported_model": None,
            "reported_cost": None,
        }

    usage = raw.usage_metadata or {}

    metadata = raw.response_metadata or {}

    provider_usage = (
        metadata.get("token_usage") or {}
    )

    cost = provider_usage.get("cost")

    reported_cost = None

    if cost is not None:

        try:

            value = Decimal(str(cost))

            if value.is_finite() and value >= 0:

                reported_cost = value

        except (InvalidOperation, ValueError):

            pass

    return {
        "input_tokens": valid_token_count(
            usage.get("input_tokens")
        ),
        "output_tokens": valid_token_count(
            usage.get("output_tokens")
        ),
        "total_tokens": valid_token_count(
            usage.get("total_tokens")
        ),
        "reported_model": (
            metadata.get("model_name")
            or metadata.get("model")
        ),
        "reported_cost": reported_cost,
    }


# ==================================================
# Rate-limit detection
# ==================================================

def is_rate_limit(error: Exception) -> bool:
    """Recognize rate-limit errors across providers."""

    current = error

    for _ in range(5):

        if current is None:
            break

        if getattr(
            current,
            "status_code",
            None,
        ) == 429:

            return True

        if type(current).__name__ in {
            "RateLimitError",
            "ResourceExhausted",
            "TooManyRequests",
        }:

            return True

        current = current.__cause__

    return False


def get_retry_delay(
    error: Exception,
    retry_number: int,
) -> float:
    """Respect numeric Retry-After hints when available."""

    response = getattr(
        error,
        "response",
        None,
    )

    headers = getattr(
        response,
        "headers",
        {},
    )

    delay = float(2 ** (retry_number - 1))

    hints = [
        headers.get("Retry-After")
    ]

    body = getattr(
        error,
        "body",
        None,
    )

    if isinstance(body, dict):

        details = body.get("error", body)

        if isinstance(details, dict):

            metadata = (
                details.get("metadata") or {}
            )

            hints.append(
                metadata.get(
                    "retry_after_seconds"
                )
            )

    for hint in hints:

        try:

            seconds = float(hint)

            if seconds >= 0:

                delay = max(delay, seconds)

        except (TypeError, ValueError):

            continue

    return delay


# ==================================================
# Shared controlled LLM invocation
# ==================================================

def invoke_with_usage(
    runnable,
    messages,
    *,
    case_id: UUID | str,
    provider: str,
    agent: str,
    operation: str,
    request_schema=None,
    db_path: Path = USAGE_DB,
) -> InvocationResult:
    """Invoke an LLM and record every actual attempt."""

    records = []

    model_name = get_provider_config(
        provider
    )["model"]

    estimated_tokens = (
        estimate_request_tokens(
            messages,
            request_schema,
        )
    )

    for retry_index in range(
        MAX_API_RETRIES + 1
    ):

        # Reserve before contacting the provider.

        try:

            attempt = reserve_attempt(
                case_id,
                estimated_tokens,
                db_path,
            )

        except UsageBudgetError as error:

            return InvocationResult(
                records=records,
                error=str(error),
            )

        started = perf_counter()

        try:

            response = runnable.invoke(
                messages
            )

        except Exception as error:

            elapsed = (
                perf_counter() - started
            )

            rate_limited = is_rate_limit(
                error
            )

            record = UsageRecord(
                provider=provider,
                requested_model=model_name,
                agent=agent,
                operation=operation,
                attempt=attempt,
                status=(
                    "rate_limited"
                    if rate_limited
                    else "error"
                ),
                latency_seconds=round(
                    elapsed, 4
                ),
                error_type=type(
                    error
                ).__name__,
            )

            finish_attempt(
                case_id,
                record,
                db_path,
            )

            records.append(record)

            if (
                rate_limited
                and retry_index < MAX_API_RETRIES
            ):

                delay = get_retry_delay(
                    error,
                    retry_index + 1,
                )

                if delay <= MAX_RETRY_DELAY:

                    sleep(delay)

                    continue

            message = (
                "The selected provider is "
                "temporarily rate-limited."
                if rate_limited
                else
                "The selected provider could not "
                "complete the API request."
            )

            return InvocationResult(
                records=records,
                error=message,
            )

        # Successful API response.

        elapsed = (
            perf_counter() - started
        )

        metrics = extract_usage(
            response
        )

        record = UsageRecord(
            provider=provider,
            requested_model=model_name,
            agent=agent,
            operation=operation,
            attempt=attempt,
            status="success",
            latency_seconds=round(
                elapsed, 4
            ),
            **metrics,
        )

        finish_attempt(
            case_id,
            record,
            db_path,
        )

        records.append(record)

        return InvocationResult(
            value=response,
            records=records,
        )

    return InvocationResult(
        records=records,
        error="API retry limit reached.",
    )


# ==================================================
# Aggregate actual usage
# ==================================================

def summarize_usage(
    records: list[UsageRecord],
) -> dict:
    """Aggregate known usage without inventing missing data."""

    successful = [
        record
        for record in records
        if record.status == "success"
    ]

    def sum_known(field_name):

        values = [
            getattr(record, field_name)
            for record in records
            if getattr(record, field_name) is not None
        ]

        return sum(values) if values else None

    return {
        "attempts": len(records),
        "successful_requests": len(successful),
        "failed_requests": (
            len(records) - len(successful)
        ),
        "rate_limited_requests": sum(
            record.status == "rate_limited"
            for record in records
        ),
        "known_input_tokens": sum_known(
            "input_tokens"
        ),
        "known_output_tokens": sum_known(
            "output_tokens"
        ),
        "known_total_tokens": sum_known(
            "total_tokens"
        ),
        "requests_with_unknown_token_usage": sum(
            record.total_tokens is None
            for record in records
        ),
        "known_reported_cost": sum_known(
            "reported_cost"
        ),
        "requests_with_unknown_cost": sum(
            record.reported_cost is None
            for record in records
        ),
        "api_latency_seconds": round(
            sum(
                record.latency_seconds
                for record in records
            ),
            4,
        ),
    }
