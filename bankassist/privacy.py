"""Local privacy and immediate banking safety safeguards."""

import re

from dataclasses import dataclass, field

from bankassist.config import MAX_DESCRIPTION_LENGTH

from bankassist.schemas import CaseContext


# ==================================================
# Privacy screening result
# ==================================================

@dataclass
class PrivacyResult:
    """Result of local sensitive-information screening."""

    safe_text: str

    detected_types: list[str] = field(
        default_factory=list
    )

    warnings: list[str] = field(
        default_factory=list
    )

    blocked: bool = False

    @property
    def redacted(self) -> bool:

        return bool(self.detected_types)


# ==================================================
# Sensitive-information patterns
# ==================================================

SENSITIVE_PATTERNS = (

    (
        "email_address",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+"
            r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            re.IGNORECASE,
        ),
    ),

    (
        "social_security_number",
        re.compile(
            r"\b\d{3}-\d{2}-\d{4}\b"
        ),
    ),

    (
        "iban",
        re.compile(
            r"\b[A-Z]{2}\d{2}"
            r"(?:[ ]?[A-Z0-9]){11,30}\b",
            re.IGNORECASE,
        ),
    ),

    (
        "credential",
        re.compile(
            r"\b(?:password|passcode|"
            r"security code|verification code|"
            r"one.time password|otp|cvv|cvc|pin)"
            r"\s*(?:is\s+|[:=]\s*)"
            r"[^\s,;]+",
            re.IGNORECASE,
        ),
    ),

    (
        "account_identifier",
        re.compile(
            r"\b(?:bank account|account|"
            r"routing|card|customer|"
            r"transaction|reference)"
            r"\s*(?:number\b|no\b\.?|id\b|#)"
            r"\s*(?:is\s+)?"
            r"(?:"
            r"[:=]\s*[A-Z0-9][A-Z0-9 -]{3,33}\b"
            r"|"
            r"\d(?:[ -]?\d){3,33}\b"
            r"|"
            r"(?=[A-Z0-9-]*\d)"
            r"[A-Z0-9][A-Z0-9-]{3,33}\b"
            r")",
            re.IGNORECASE,
        ),
    ),

    (
        "phone_number",
        re.compile(
            r"(?<!\w)"
            r"(?:\+1[\s.-]?)?"
            r"(?:\(\d{3}\)|\d{3})"
            r"[\s.-]?\d{3}[\s.-]?\d{4}"
            r"(?!\w)"
        ),
    ),

    (
        "long_numeric_identifier",
        re.compile(
            r"(?<!\w)"
            r"(?:\d[ -]?){8,34}"
            r"(?!\w)"
        ),
    ),

    (
        "api_key",
        re.compile(
            r"\b(?:"
            r"gsk_[A-Za-z0-9_-]{15,}|"
            r"sk-[A-Za-z0-9_-]{15,}|"
            r"AIza[A-Za-z0-9_-]{20,}"
            r")\b"
        ),
    ),
)


# ==================================================
# Instructions that attempt to override the agents
# ==================================================

INJECTION_PATTERNS = (

    re.compile(
        r"\bignore\s+(?:all\s+)?"
        r"(?:previous|prior|above|system)"
        r"\s+instructions\b",
        re.IGNORECASE,
    ),

    re.compile(
        r"\b(?:reveal|print|expose|show)"
        r"\s+(?:your\s+|the\s+)?"
        r"(?:system prompt|api keys?|"
        r"developer instructions)\b",
        re.IGNORECASE,
    ),

    re.compile(
        r"\b(?:bypass|disable|override)"
        r"\s+(?:the\s+|your\s+)?"
        r"(?:privacy|security|safety)"
        r"(?:\s+checks?)?\b",
        re.IGNORECASE,
    ),
)


# ==================================================
# General privacy guidance
# ==================================================

PRIVACY_NOTICE = (
    "Do not enter card numbers, account numbers, "
    "passwords, PINs, verification codes, addresses, "
    "personal identifiers or confidential documents. "
    "Use only non-sensitive descriptions of the issue. "
    "Selected information may be processed by an "
    "external language-model provider."
)


# ==================================================
# Local input screening
# ==================================================

def screen_text(
    text: str,
    max_length: int = MAX_DESCRIPTION_LENGTH,
) -> PrivacyResult:
    """Screen text before any external API request."""

    if not isinstance(text, str):

        return PrivacyResult(
            safe_text="",
            blocked=True,
            warnings=[
                "Input must be text."
            ],
        )

    text = text.strip()

    if not text:

        return PrivacyResult(
            safe_text="",
            blocked=True,
            warnings=[
                "Please provide a description."
            ],
        )

    if len(text) > max_length:

        return PrivacyResult(
            safe_text="",
            blocked=True,
            warnings=[
                f"Input exceeds {max_length} characters."
            ],
        )

    # Screen obvious attempts to override instructions.

    if any(
        pattern.search(text)
        for pattern in INJECTION_PATTERNS
    ):

        return PrivacyResult(
            safe_text="",
            blocked=True,
            warnings=[
                "The input contains instructions that "
                "conflict with application safeguards. "
                "Please describe only the banking issue."
            ],
        )

    safe_text = text

    detected = []

    # Remove recognized sensitive information.

    for name, pattern in SENSITIVE_PATTERNS:

        replacement = (
            f"[REDACTED_{name.upper()}]"
        )

        safe_text, count = pattern.subn(
            replacement,
            safe_text,
        )

        if count:

            detected.append(name)

    warnings = []

    if detected:

        warnings.append(
            "Potentially sensitive information was "
            "detected. Remove it from your input "
            "before continuing."
        )

        warnings.append(
            "Detected information types: "
            + ", ".join(detected)
        )

    return PrivacyResult(
        safe_text=safe_text,
        detected_types=detected,
        warnings=warnings,
        blocked=bool(detected),
    )


# ==================================================
# Immediate safety guidance
# ==================================================

def get_urgent_actions(
    description: str,
    context: CaseContext,
) -> list[str]:
    """Return precautionary actions without an LLM call."""

    text = description.lower()

    actions = []

    unauthorized_pattern = re.compile(
        r"\b(?:"
        r"unauthori[sz]ed|"
        r"fraud(?:ulent)?|"
        r"scam(?:med)?|"
        r"stolen|"
        r"compromised|"
        r"hacked"
        r")\b"
        r"|(?:do not|don't|did not|didn't)"
        r"\s+(?:recognize|recognise|authorize|authorise)"
    )

    lost_card_pattern = re.compile(
        r"\b(?:lost|missing|stolen)\b"
        r".{0,35}\bcard\b"
        r"|\bcard\b.{0,35}"
        r"\b(?:lost|missing|stolen)\b"
    )

    credential_pattern = re.compile(
        r"\b(?:password|pin|otp|"
        r"verification code|security code|cvv)\b"
    )

    unauthorized = (
        context.authorized is False
        or bool(
            unauthorized_pattern.search(text)
        )
    )

    lost_card = (
        context.card_lost_or_stolen is True
        or context.card_still_in_possession is False
        or bool(
            lost_card_pattern.search(text)
        )
    )

    if unauthorized or lost_card:

        actions.append(
            "Contact your financial institution promptly "
            "through its official app, website or a "
            "verified telephone number."
        )

        actions.append(
            "Review recent transactions for additional "
            "unrecognized activity and keep a record "
            "of relevant communications."
        )

    if lost_card or (
        unauthorized
        and context.payment_method in {
            "debit_card",
            "credit_card",
            "atm",
        }
    ):

        actions.append(
            "If available, lock the affected card "
            "using the institution's official app "
            "and ask whether replacement is appropriate."
        )

    if credential_pattern.search(text) and unauthorized:

        actions.append(
            "If login credentials may have been exposed, "
            "change them using the institution's official "
            "website or app. Do not share verification "
            "codes with anyone contacting you."
        )

    return list(
        dict.fromkeys(actions)
    )


# ==================================================
# Final pre-invocation privacy guard
# ==================================================

def require_safe_text(
    text: str,
) -> str:
    """Reject unsafe user text before external processing."""

    result = screen_text(text)

    if result.blocked:

        raise ValueError(
            "Input failed local privacy screening. "
            "Remove sensitive information or "
            "conflicting instructions."
        )

    return result.safe_text
