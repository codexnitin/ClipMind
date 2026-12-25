"""Summarization, title generation, and pluggable LLM helpers (Gemini or Mistral)."""

import os

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import get_api_max_retries, get_api_timeout_seconds
from core.errors import ExternalServiceError, MissingDependencyError, ValidationError
from core.logging_config import get_logger

logger = get_logger("summarizer")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MISTRAL_MODEL = "mistral-small-latest"


def _get_gemini_api_key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def _get_mistral_api_key() -> str | None:
    return os.getenv("MISTRAL_API_KEY")


def get_llm_provider() -> str:
    """Resolve the active LLM provider (`gemini` or `mistral`).

    Honors `LLM_PROVIDER` when explicitly set; otherwise prefers Gemini when a
    Gemini/Google API key is present, falling back to Mistral.
    """
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit in {"gemini", "google"}:
        return "gemini"
    if explicit == "mistral":
        return "mistral"
    if explicit and explicit != "auto":
        raise ValidationError(
            f"Unsupported LLM_PROVIDER '{explicit}'. Choose 'gemini', 'mistral', or 'auto'."
        )

    if _get_gemini_api_key():
        return "gemini"
    if _get_mistral_api_key():
        return "mistral"
    return "gemini"


def get_llm_provider_label() -> str:
    return "Gemini" if get_llm_provider() == "gemini" else "Mistral"


def has_llm_api_key() -> bool:
    """Return True if the API key for the active LLM provider is configured."""
    provider = get_llm_provider()
    if provider == "gemini":
        return bool(_get_gemini_api_key())
    return bool(_get_mistral_api_key())


def get_llm(temperature: float = 0.3):
    """Return a configured chat model (Gemini free tier or Mistral) with retries and timeout."""
    provider = get_llm_provider()

    if provider == "gemini":
        api_key = _get_gemini_api_key()
        if not api_key:
            raise MissingDependencyError(
                "GEMINI_API_KEY is not set. Get a free key from Google AI Studio and add it to .env."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            google_api_key=api_key,
            temperature=temperature,
            max_retries=get_api_max_retries(),
            timeout=get_api_timeout_seconds(),
        )

    api_key = _get_mistral_api_key()
    if not api_key:
        raise MissingDependencyError(
            "MISTRAL_API_KEY is not set. Add it to your .env file (or set GEMINI_API_KEY for the free tier)."
        )
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model=os.getenv("MISTRAL_MODEL", DEFAULT_MISTRAL_MODEL),
        api_key=api_key,
        temperature=temperature,
        max_retries=get_api_max_retries(),
        timeout=get_api_timeout_seconds(),
    )


def invoke_llm(chain, payload, action: str = "LLM request") -> str:
    """Invoke a LangChain runnable and convert provider failures into friendly errors."""
    provider_label = get_llm_provider_label()
    try:
        response = chain.invoke(payload)
        return response if isinstance(response, str) else str(response)
    except Exception as exc:
        message = str(exc).lower()
        logger.error("%s failed (%s): %s", action, provider_label, type(exc).__name__)
        if "401" in message or "unauthorized" in message or "invalid api key" in message or "api_key_invalid" in message:
            raise ExternalServiceError(
                f"{provider_label} authentication failed. Check your API key in .env."
            ) from exc
        if "402" in message or "billing" in message or "subscription" in message:
            raise ExternalServiceError(
                f"{provider_label} billing/budget is not configured for this API key (HTTP 402). "
                f"Add a budget in the {provider_label} console or switch to GEMINI_API_KEY (free tier)."
            ) from exc
        if "429" in message or "rate limit" in message or "resource_exhausted" in message or "quota" in message:
            raise ExternalServiceError(
                f"{provider_label} rate limit or free quota reached. Wait a moment and try again."
            ) from exc
        if "404" in message or "not found" in message:
            raise ExternalServiceError(
                f"Configured {provider_label} model was not found. Check GEMINI_MODEL / MISTRAL_MODEL in .env."
            ) from exc
        if "timeout" in message or "timed out" in message:
            raise ExternalServiceError(
                f"{provider_label} timed out during {action}. Please try again."
            ) from exc
        raise ExternalServiceError(
            f"{provider_label} request failed during {action}. Please try again later."
        ) from exc


def _require_transcript(transcript: str) -> str:
    cleaned = (transcript or "").strip()
    if not cleaned:
        raise ValidationError("Transcript is empty — cannot generate notes.")
    return cleaned


def split_transcript(transcript: str) -> list[str]:
    """Split a long transcript into overlapping chunks for map-reduce summarization."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)
    return splitter.split_text(transcript)


def summarize(transcript: str) -> str:
    """Summarize a transcript using a map-reduce LCEL chain."""
    cleaned = _require_transcript(transcript)
    llm = get_llm(temperature=0.3)

    map_chain = (
        ChatPromptTemplate.from_messages(
            [
                ("system", "Summarize this portion of a video transcript concisely."),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )

    chunks = split_transcript(cleaned)
    logger.info("Summarizing transcript in %d chunk(s) via %s", len(chunks), get_llm_provider_label())
    partial_summaries = [
        invoke_llm(map_chain, {"text": chunk}, action="summarization") for chunk in chunks
    ]

    if len(partial_summaries) == 1:
        return partial_summaries[0]

    reduce_chain = (
        ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert video note-taker. Combine these partial summaries "
                    "into one clear, concise summary using bullet points.",
                ),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )
    return invoke_llm(
        reduce_chain,
        {"text": "\n\n".join(partial_summaries)},
        action="summary synthesis",
    )


def generate_title(transcript: str) -> str:
    """Generate a concise title (max 8 words) from the start of the transcript."""
    cleaned = _require_transcript(transcript)
    llm = get_llm(temperature=0.3)
    title_chain = (
        ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Generate a short, clear title (max 8 words) for this video transcript. "
                    "Return only the title text, with no quotes.",
                ),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )
    return invoke_llm(title_chain, {"text": cleaned[:2000]}, action="title generation").strip()
