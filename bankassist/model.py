"""Central LLM provider gateway for BankAssist."""

import os

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from bankassist.config import (
    DEFAULT_PROVIDER,
    FREE_TIER_ONLY,
    AVAILABLE_PROVIDERS,
    API_TIMEOUT_SECONDS,
    get_provider_config,
)


# ==================================================
# Model configuration
# ==================================================

MAX_OUTPUT_TOKENS = 2048

OPENROUTER_BASE_URL = (
    "https://openrouter.ai/api/v1"
)

APPROVED_MODELS = {
    "groq": {
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    },
    "gemini": {
        "gemini-3.5-flash-lite",
    },
}


class ModelConfigurationError(RuntimeError):
    """Invalid or incomplete provider configuration."""


# ==================================================
# Validate provider configuration
# ==================================================

def validate_provider(provider: str) -> dict:
    """Validate settings before creating an LLM client."""

    provider = provider.strip().lower()

    if provider not in AVAILABLE_PROVIDERS:
        raise ModelConfigurationError(
            f"Unsupported provider: {provider}"
        )

    config = get_provider_config(provider)

    if not config["api_key"]:
        raise ModelConfigurationError(
            f"API key not configured for {provider}."
        )

    if not config["model"]:
        raise ModelConfigurationError(
            f"Model not configured for {provider}."
        )

    if not FREE_TIER_ONLY:
        raise ModelConfigurationError(
            "BankAssist currently requires "
            "FREE_TIER_ONLY=true."
        )

    model_name = config["model"]

    if provider == "groq":

        confirmed = os.getenv(
            "GROQ_FREE_ACCOUNT_CONFIRMED",
            "false",
        ).strip().lower()

        if confirmed != "true":
            raise ModelConfigurationError(
                "Confirm that your Groq account "
                "is on the free tier."
            )

        if model_name not in APPROVED_MODELS["groq"]:
            raise ModelConfigurationError(
                "Groq model has not been approved "
                "for this application."
            )

    elif provider == "gemini":

        confirmed = os.getenv(
            "GOOGLE_FREE_ACCOUNT_CONFIRMED",
            "false",
        ).strip().lower()

        if confirmed != "true":
            raise ModelConfigurationError(
                "Confirm that your Gemini project "
                "uses the free tier."
            )

        if model_name not in APPROVED_MODELS["gemini"]:
            raise ModelConfigurationError(
                "Gemini model has not been approved "
                "for this application."
            )

    elif provider == "openrouter":

        if not (
            model_name == "openrouter/free"
            or model_name.endswith(":free")
        ):
            raise ModelConfigurationError(
                "Only explicitly free OpenRouter "
                "models are permitted."
            )

    return config


# ==================================================
# Create the selected LLM
# ==================================================

def get_model(provider: str | None = None):
    """Create a LangChain chat model for one provider."""

    provider = (
        provider or DEFAULT_PROVIDER
    ).strip().lower()

    config = validate_provider(provider)

    model_name = config["model"]
    api_key = config["api_key"]

    # ------------------------------------------------
    # Groq
    # ------------------------------------------------

    if provider == "groq":

        return ChatGroq(
            model=model_name,
            api_key=api_key,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=API_TIMEOUT_SECONDS,
            max_retries=0,
        )

    # ------------------------------------------------
    # Google Gemini
    # ------------------------------------------------

    if provider == "gemini":

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            timeout=API_TIMEOUT_SECONDS,
            max_retries=0,
        )

    # ------------------------------------------------
    # OpenRouter
    # ------------------------------------------------

    if provider == "openrouter":

        return ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            temperature=0,
            max_tokens=MAX_OUTPUT_TOKENS,
            timeout=API_TIMEOUT_SECONDS,
            max_retries=0,
            extra_body={
                "provider": {
                    "require_parameters": True,
                },
            },
        )

    raise ModelConfigurationError(
        f"Unable to initialize provider: {provider}"
    )


# ==================================================
# Safe provider status information
# ==================================================

def get_provider_status() -> list[dict]:
    """Return provider settings without exposing secrets."""

    statuses = []

    for provider in AVAILABLE_PROVIDERS:

        config = get_provider_config(provider)

        status = {
            "provider": provider,
            "model": config["model"],
            "key_configured": bool(
                config["api_key"]
            ),
            "ready": False,
            "message": "",
        }

        try:

            validate_provider(provider)

            status["ready"] = True
            status["message"] = (
                "Configuration accepted. "
                "Live connection not yet verified."
            )

        except ModelConfigurationError as error:

            status["message"] = str(error)

        statuses.append(status)

    return statuses


# ==================================================
# Structured output mode
# ==================================================

def get_structured_model(
    schema,
    provider: str | None = None,
):
    """Create a model that returns Pydantic output."""

    provider = (
        provider or DEFAULT_PROVIDER
    ).strip().lower()

    model = get_model(provider)

    method = (
        "json_schema"
        if provider == "openrouter"
        else "function_calling"
    )

    if (
        provider in {"groq", "gemini"}
        and schema.__name__ in {
            "InvestigationResult",
            "GeneralAssistanceResult",
        }
    ):

        method = "json_mode"

    return model.with_structured_output(
        schema,
        method=method,
        include_raw=True,
    )


# ==================================================
# Tool-enabled model
# ==================================================

def get_tool_model(
    tools: list,
    provider: str | None = None,
):
    """Create a model with the supplied LangChain tools."""

    if not tools:
        raise ValueError(
            "At least one tool must be supplied."
        )

    model = get_model(provider)

    return model.bind_tools(tools)
