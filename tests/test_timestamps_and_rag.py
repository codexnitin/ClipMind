from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from core import errors, rag_engine, summarizer, timestamps, vector_store


def test_format_timestamp():
    assert timestamps.format_timestamp(0) == "00:00"
    assert timestamps.format_timestamp(65.4) == "01:05"
    assert timestamps.format_timestamp(3725) == "01:02:05"
    assert timestamps.format_timestamp(-3) == "00:00"


def test_build_youtube_timestamp_url():
    assert (
        timestamps.build_youtube_timestamp_url("https://www.youtube.com/watch?v=abc123&list=PL1", 85.9)
        == "https://www.youtube.com/watch?v=abc123&t=85s"
    )
    assert (
        timestamps.build_youtube_timestamp_url("https://youtu.be/xyz789", 12)
        == "https://www.youtube.com/watch?v=xyz789&t=12s"
    )
    assert timestamps.build_youtube_timestamp_url("local_talk.mp4", 30) is None
    assert timestamps.build_youtube_timestamp_url("https://example.com/video", 30) is None


def test_chunk_segments_preserves_times_without_duplicate_overlap():
    segs = [
        {"start": 0.0, "end": 5.0, "text": "Welcome everyone to the sprint review."},
        {"start": 5.0, "end": 12.0, "text": "Today we launched the new dashboard."},
        {"start": 65.0, "end": 80.0, "text": "A" * 600},
    ]
    chunks = timestamps.chunk_segments(segs, max_chars=200, overlap_segments=1)
    assert chunks[0]["start"] == 0.0
    assert chunks[0]["end"] == 12.0
    assert all(chunk["start"] == 65.0 for chunk in chunks[1:])


def test_vector_store_documents_carry_timestamp_metadata():
    segs = [{"start": 14.5, "end": 22.0, "text": "We agreed to ship on Tuesday."}]
    docs = vector_store._build_documents("", segments=segs)
    assert docs[0].metadata["start_seconds"] == 14.5
    assert docs[0].metadata["end_seconds"] == 22.0


def test_rag_chain_returns_sorted_deduplicated_sources():
    docs = [
        Document(page_content="Second point.", metadata={"start_seconds": 95.0, "end_seconds": 110.0, "chunk_index": 2}),
        Document(page_content="First point.", metadata={"start_seconds": 10.0, "end_seconds": 25.0, "chunk_index": 0}),
        Document(page_content="First point.", metadata={"start_seconds": 10.0, "end_seconds": 25.0, "chunk_index": 0}),
    ]
    retriever = MagicMock()
    retriever.invoke.return_value = docs
    answer_chain = MagicMock()
    answer_chain.invoke.return_value = "Discussed at [00:10]."

    chain = rag_engine.ClipMindRAGChain(retriever, answer_chain)
    result = chain.invoke_with_sources("When was it discussed?", source_url="https://youtu.be/demo123")

    passed_context = answer_chain.invoke.call_args[0][0]["context"]
    assert "[00:10]" in passed_context
    assert "[01:35]" in passed_context
    assert result["answer"] == "Discussed at [00:10]."
    assert len(result["sources"]) == 2
    assert result["sources"][0]["url"] == "https://www.youtube.com/watch?v=demo123&t=10s"
    assert result["sources"][1]["label"] == "01:35"


def test_validate_question(monkeypatch):
    with pytest.raises(errors.ValidationError):
        rag_engine.validate_question("   ")

    monkeypatch.setenv("MAX_CHAT_QUESTION_CHARS", "10")
    with pytest.raises(errors.ValidationError):
        rag_engine.validate_question("this question is too long")


@pytest.mark.parametrize(
    "raw_error,expected_word",
    [
        ("HTTP 401 Unauthorized", "authentication"),
        ("HTTP 402 billing required", "billing"),
        ("429 rate limit exceeded", "rate limit"),
        ("request timed out", "timed out"),
    ],
)
def test_invoke_llm_maps_api_errors(raw_error, expected_word):
    bad_chain = MagicMock()
    bad_chain.invoke.side_effect = RuntimeError(raw_error)
    with pytest.raises(errors.ExternalServiceError) as exc_info:
        summarizer.invoke_llm(bad_chain, {"text": "hi"}, action="test")
    assert expected_word in str(exc_info.value).lower()


def test_llm_provider_selection(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    monkeypatch.setenv("MISTRAL_API_KEY", "m-key")
    assert summarizer.get_llm_provider() == "mistral"

    monkeypatch.setenv("GEMINI_API_KEY", "g-key")
    assert summarizer.get_llm_provider() == "gemini"

    monkeypatch.setenv("LLM_PROVIDER", "mistral")
    assert summarizer.get_llm_provider() == "mistral"
