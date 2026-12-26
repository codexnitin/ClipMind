"""ClipMind pipeline facade — coordinates validation, audio, transcription, LLM notes, RAG, and history."""

import os
from collections.abc import Callable

from core.errors import ExternalServiceError, MissingDependencyError, ValidationError
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.history_store import (
    clear_chat_messages,
    delete_analysis_record,
    generate_analysis_id,
    get_analysis,
    get_chat_messages,
    list_analyses,
    save_analysis,
    save_chat_message,
)
from core.logging_config import get_logger
from core.rag_engine import (
    ask_question,
    ask_question_with_sources,
    build_rag_chain,
    load_rag_chain,
)
from core.summarizer import (
    generate_title,
    get_llm_provider,
    has_llm_api_key,
    summarize,
)
from core.transcriber import (
    fetch_youtube_captions,
    get_last_fallback_errors,
    transcribe_all_segments,
    transcribe_youtube_with_gemini,
)
from core.vector_store import collection_exists, delete_collection
from utils.audio_processor import is_url, prepare_audio_chunks

logger = get_logger("engine")

SUPPORTED_LANGUAGES = frozenset({"english", "hindi", "hinglish"})
ProgressCallback = Callable[[str, str], None]


def _validate_language(language: str) -> str:
    cleaned = (language or "english").strip().lower()
    if cleaned not in SUPPORTED_LANGUAGES:
        raise ValidationError(
            f"Unsupported language '{language}'. Choose one of: english, hindi, hinglish."
        )
    return cleaned


def _validate_api_keys(language: str) -> None:
    """Fail fast before downloading or transcribing if required API keys are missing."""
    if not has_llm_api_key():
        provider = get_llm_provider()
        key_name = "GEMINI_API_KEY" if provider == "gemini" else "MISTRAL_API_KEY"
        raise MissingDependencyError(
            f"{key_name} is not set. Add GEMINI_API_KEY (free tier) or MISTRAL_API_KEY to your .env file."
        )
    if language in {"hindi", "hinglish"} and not os.getenv("SARVAM_API_KEY"):
        raise MissingDependencyError(
            "SARVAM_API_KEY is not set. Add it to your .env file for Hindi/Hinglish transcription."
        )


def analyze_media(
    source: str,
    language: str = "english",
    on_step: ProgressCallback | None = None,
    display_source: str | None = None,
) -> dict:
    """Run the full ClipMind pipeline, preserving timestamps, isolating Chroma, and saving to SQLite."""
    lang = _validate_language(language)
    _validate_api_keys(lang)

    def notify(step: str, state: str) -> None:
        if on_step is not None:
            on_step(step, state)

    logger.info("Starting ClipMind analysis (language=%s)", lang)

    used_fallback: str | None = None
    try:
        with prepare_audio_chunks(source) as chunks:
            notify("audio", "active")
            notify("audio", "done")

            notify("transcript", "active")
            transcript, segments = transcribe_all_segments(chunks, language=lang)
            notify("transcript", "done")
    except ExternalServiceError as exc:
        if not is_url(source):
            raise
        logger.warning("Audio download failed (%s); trying Gemini native YouTube URL", exc)

        # Tier 2: Official Gemini native YouTube URL support (no captions or audio download needed)
        fallback_result = transcribe_youtube_with_gemini(source)
        if fallback_result is not None:
            used_fallback = "gemini_youtube"
        else:
            # Tier 3: Existing YouTube captions (manual or auto-generated, any language)
            fallback_result = fetch_youtube_captions(source)
            if fallback_result is not None:
                used_fallback = "youtube_captions"

        if fallback_result is None:
            details = get_last_fallback_errors()
            detail_text = " | ".join(f"{k}: {v}" for k, v in details.items())
            suffix = f"\n\nDetails: {detail_text}" if detail_text else ""
            raise ExternalServiceError(
                "Could not process this YouTube link from the cloud server (make sure the video is "
                "public, not private/age-restricted). You can also use Upload file to analyze any "
                f"audio or video file directly.{suffix}"
            ) from exc
        transcript, segments = fallback_result
        notify("audio", "done")
        notify("transcript", "done")

    notify("title", "active")
    title = generate_title(transcript)
    notify("title", "done")

    notify("summary", "active")
    summary = summarize(transcript)
    notify("summary", "done")

    notify("extract", "active")
    action_items = extract_action_items(transcript)
    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    notify("extract", "done")

    analysis_id, collection_name = generate_analysis_id()
    source_label = display_source or source.strip()
    source_type = "youtube" if is_url(source_label) else "file"

    notify("rag", "active")
    rag_chain = build_rag_chain(
        transcript,
        collection_name=collection_name,
        segments=segments,
    )
    notify("rag", "done")

    try:
        record = save_analysis(
            analysis_id=analysis_id,
            title=title,
            source=source_label,
            source_type=source_type,
            language=lang,
            collection_name=collection_name,
            transcript=transcript,
            segments=segments,
            summary=summary,
            action_items=action_items,
            key_decisions=decisions,
            open_questions=questions,
        )
    except Exception:
        # Roll back orphaned vectors if SQLite persistence fails.
        delete_collection(collection_name)
        raise

    record["rag_chain"] = rag_chain
    record["chat_history"] = []
    record["used_fallback"] = used_fallback
    record["used_captions_fallback"] = used_fallback == "youtube_captions"
    logger.info("ClipMind analysis complete: '%s' (id=%s)", title, analysis_id)
    return record


def list_history() -> list[dict]:
    """Return saved analyses (metadata only), newest first."""
    return list_analyses()


def open_analysis(analysis_id: str) -> dict:
    """Reopen a saved analysis and its Chroma RAG chain without reprocessing the video."""
    if not has_llm_api_key():
        provider = get_llm_provider()
        key_name = "GEMINI_API_KEY" if provider == "gemini" else "MISTRAL_API_KEY"
        raise MissingDependencyError(
            f"{key_name} is not set. Add it to your .env file to chat with saved videos."
        )

    record = get_analysis(analysis_id)
    if not record:
        raise ValidationError("That saved analysis could not be found.")

    collection_name = record["collection_name"]
    if not collection_exists(collection_name):
        raise ValidationError(
            "The vector index for this saved analysis is missing on disk. "
            "Delete this entry and analyze the video again."
        )

    record["rag_chain"] = load_rag_chain(collection_name=collection_name)
    record["chat_history"] = [
        {
            "role": msg["role"],
            "content": msg["content"],
            "sources": msg.get("sources", []),
        }
        for msg in get_chat_messages(analysis_id)
    ]
    logger.info("Reopened analysis '%s' (id=%s)", record["title"], analysis_id)
    return record


def delete_analysis(analysis_id: str) -> bool:
    """Delete an analysis from SQLite and drop its isolated Chroma collection."""
    deleted = delete_analysis_record(analysis_id)
    if not deleted:
        return False
    delete_collection(deleted["collection_name"])
    logger.info("Removed analysis '%s' (id=%s)", deleted["title"], analysis_id)
    return True


def record_chat_message(
    analysis_id: str,
    role: str,
    content: str,
    sources: list[dict] | None = None,
) -> None:
    """Persist one chat message (with optional timestamp sources) for a saved analysis."""
    save_chat_message(analysis_id, role, content, sources=sources)


def clear_analysis_chat(analysis_id: str) -> None:
    """Clear persisted chat messages for one saved analysis."""
    clear_chat_messages(analysis_id)


__all__ = [
    "analyze_media",
    "ask_question",
    "ask_question_with_sources",
    "build_rag_chain",
    "clear_analysis_chat",
    "delete_analysis",
    "list_history",
    "load_rag_chain",
    "open_analysis",
    "record_chat_message",
]
