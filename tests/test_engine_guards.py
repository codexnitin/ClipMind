from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

import engine
from core import errors, history_store


def test_analyze_media_fails_fast_on_missing_keys_and_bad_language(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    with pytest.raises(errors.MissingDependencyError, match="GEMINI_API_KEY"):
        engine.analyze_media("https://youtu.be/abc123", language="english")

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    with pytest.raises(errors.MissingDependencyError, match="SARVAM_API_KEY"):
        engine.analyze_media("https://youtu.be/abc123", language="hinglish")

    with pytest.raises(errors.ValidationError, match="Unsupported language"):
        engine.analyze_media("https://youtu.be/abc123", language="spanish")


def test_analyze_media_rolls_back_chroma_if_sqlite_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))

    @contextmanager
    def fake_chunks(_source):
        yield ["fake_chunk.wav"]

    with (
        patch("engine.prepare_audio_chunks", fake_chunks),
        patch(
            "engine.transcribe_all_segments",
            return_value=("[00:00] Hello", [{"start": 0.0, "end": 1.0, "text": "Hello"}]),
        ),
        patch("engine.generate_title", return_value="Test Video"),
        patch("engine.summarize", return_value="Summary"),
        patch("engine.extract_action_items", return_value="Action"),
        patch("engine.extract_key_decisions", return_value="Decision"),
        patch("engine.extract_questions", return_value="Question"),
        patch("engine.build_rag_chain", return_value=MagicMock()),
        patch("engine.save_analysis", side_effect=RuntimeError("db write failed")),
        patch("engine.delete_collection") as mock_delete_col,
    ):
        with pytest.raises(RuntimeError, match="db write failed"):
            engine.analyze_media("https://youtu.be/abc123", language="english")

    mock_delete_col.assert_called_once()


def test_open_and_delete_analysis_without_reprocessing(tmp_path, monkeypatch):
    db_path = str(tmp_path / "clipsage.db")
    monkeypatch.setenv("DB_PATH", db_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test")

    aid, col = history_store.generate_analysis_id()
    history_store.save_analysis(
        analysis_id=aid,
        title="Saved Talk",
        source="https://youtu.be/saved1",
        source_type="youtube",
        language="english",
        collection_name=col,
        transcript="[00:05] Saved content",
        segments=[{"start": 5.0, "end": 9.0, "text": "Saved content"}],
        summary="Sum",
        action_items="Act",
        key_decisions="Dec",
        open_questions="Q",
    )
    history_store.save_chat_message(aid, "user", "Hi?")
    history_store.save_chat_message(aid, "assistant", "Hello!", sources=[{"label": "00:05"}])

    fake_chain = MagicMock()
    with (
        patch("engine.collection_exists", return_value=True),
        patch("engine.load_rag_chain", return_value=fake_chain) as mock_load,
    ):
        reopened = engine.open_analysis(aid)

    mock_load.assert_called_once_with(collection_name=col)
    assert reopened["title"] == "Saved Talk"
    assert reopened["chat_history"][1]["sources"] == [{"label": "00:05"}]

    with patch("engine.delete_collection") as mock_drop:
        assert engine.delete_analysis(aid) is True
    mock_drop.assert_called_once_with(col)
    assert history_store.get_analysis(aid) is None


def test_analyze_media_falls_back_to_gemini_youtube_first(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "gemini_fb.db"))

    with (
        patch("engine.prepare_audio_chunks", side_effect=errors.ExternalServiceError("HTTP 403")),
        patch(
            "engine.transcribe_youtube_with_gemini",
            return_value=("[00:02] Gemini transcript", [{"start": 2.0, "end": 7.0, "text": "Gemini transcript"}]),
        ) as mock_gemini_yt,
        patch("engine.fetch_youtube_captions") as mock_captions,
        patch("engine.generate_title", return_value="Gemini YT Title"),
        patch("engine.summarize", return_value="Gemini YT summary"),
        patch("engine.extract_action_items", return_value="None"),
        patch("engine.extract_key_decisions", return_value="None"),
        patch("engine.extract_questions", return_value="None"),
        patch("engine.build_rag_chain", return_value=MagicMock()),
    ):
        result = engine.analyze_media("https://youtu.be/abc123", language="english")

    mock_gemini_yt.assert_called_once_with("https://youtu.be/abc123")
    mock_captions.assert_not_called()
    assert result["used_fallback"] == "gemini_youtube"
    assert result["segments"][0]["start"] == 2.0


def test_analyze_media_falls_back_to_youtube_captions_on_download_error(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("DB_PATH", str(tmp_path / "fallback.db"))

    with (
        patch("engine.prepare_audio_chunks", side_effect=errors.ExternalServiceError("HTTP 403")),
        patch("engine.transcribe_youtube_with_gemini", return_value=None),
        patch(
            "engine.fetch_youtube_captions",
            return_value=("[00:05] Caption text", [{"start": 5.0, "end": 8.0, "text": "Caption text"}]),
        ) as mock_captions,
        patch("engine.generate_title", return_value="Fallback Title"),
        patch("engine.summarize", return_value="Fallback summary"),
        patch("engine.extract_action_items", return_value="None"),
        patch("engine.extract_key_decisions", return_value="None"),
        patch("engine.extract_questions", return_value="None"),
        patch("engine.build_rag_chain", return_value=MagicMock()),
    ):
        result = engine.analyze_media("https://youtu.be/abc123", language="english")

    mock_captions.assert_called_once_with("https://youtu.be/abc123")
    assert result["title"] == "Fallback Title"
    assert result["used_captions_fallback"] is True
    assert result["segments"][0]["start"] == 5.0
