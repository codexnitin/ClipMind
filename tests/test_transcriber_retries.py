from unittest.mock import MagicMock, patch

import pytest

from core import errors, transcriber


def test_lazy_env_var_loading(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "base")
    monkeypatch.setenv("SARVAM_STT_MODEL", "saaras:v4")
    assert transcriber._get_whisper_model_name() == "base"
    assert transcriber._get_sarvam_model_name() == "saaras:v4"
    assert transcriber.SARVAM_STT_URL == "https://api.sarvam.ai/speech-to-text"


def test_sarvam_retries_transient_errors_then_succeeds(tmp_path, monkeypatch):
    monkeypatch.setenv("API_MAX_RETRIES", "3")
    wav_file = tmp_path / "piece.wav"
    wav_file.write_bytes(b"RIFF0000WAVE")

    r429 = MagicMock(status_code=429, ok=False)
    r503 = MagicMock(status_code=503, ok=False)
    r200 = MagicMock(status_code=200, ok=True)
    r200.json.return_value = {"transcript": "Hello from Sarvam"}

    with (
        patch("core.transcriber.requests.post", side_effect=[r429, r503, r200]) as mock_post,
        patch("time.sleep"),
    ):
        text = transcriber._send_piece_to_sarvam(str(wav_file), "secret-key-xyz")

    assert text == "Hello from Sarvam"
    assert mock_post.call_count == 3


def test_sarvam_does_not_retry_auth_error_and_redacts_key(tmp_path, monkeypatch):
    monkeypatch.setenv("API_MAX_RETRIES", "3")
    wav_file = tmp_path / "piece.wav"
    wav_file.write_bytes(b"RIFF0000WAVE")

    r401 = MagicMock(status_code=401, ok=False)
    with patch("core.transcriber.requests.post", return_value=r401) as mock_post:
        with pytest.raises(errors.ExternalServiceError) as exc_info:
            transcriber._send_piece_to_sarvam(str(wav_file), "secret-key-xyz")

    assert mock_post.call_count == 1
    assert "secret-key-xyz" not in str(exc_info.value)


def test_whisper_multi_chunk_timestamp_offsets():
    fake_model = MagicMock()
    fake_model.transcribe.side_effect = [
        {"segments": [{"start": 5.0, "end": 9.0, "text": "First line."}]},
        {"segments": [{"start": 12.0, "end": 16.0, "text": "Second line."}]},
    ]
    with (
        patch("core.transcriber.load_whisper_model", return_value=fake_model),
        patch("core.transcriber._get_audio_duration_seconds", return_value=600.0),
    ):
        transcript, segments = transcriber.transcribe_all_segments(["c0.wav", "c1.wav"], language="english")

    assert segments[0]["start"] == 5.0
    assert segments[1]["start"] == 612.0
    assert "[00:05] First line." in transcript
    assert "[10:12] Second line." in transcript


def test_sarvam_piece_timestamp_slicing(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    fake_audio = MagicMock()
    fake_audio.__len__.return_value = 35000  # 35s -> 2 pieces
    fake_audio.__getitem__.return_value = MagicMock()

    with (
        patch("core.transcriber.AudioSegment.from_wav", return_value=fake_audio),
        patch("core.transcriber._send_piece_to_sarvam", side_effect=["Part one", "Part two"]),
    ):
        segments = transcriber.transcribe_chunk_sarvam_segments("c1.wav", offset_seconds=100.0)

    assert segments == [
        {"start": 100.0, "end": 125.0, "text": "Part one"},
        {"start": 125.0, "end": 135.0, "text": "Part two"},
    ]


def test_transcribe_all_rejects_empty_transcript():
    with patch("core.transcriber.transcribe_chunk_segments", return_value=[]):
        with patch("core.transcriber._get_audio_duration_seconds", return_value=10.0):
            with pytest.raises(errors.ValidationError, match="No speech"):
                transcriber.transcribe_all_segments(["c0.wav"], language="english")


def test_parse_timestamped_transcript():
    raw = """Here is the transcript:
[00:05] Hello everyone.
[01:12] Let us review the roadmap.
[01:02:03] Final wrap up.
"""
    segs = transcriber.parse_timestamped_transcript(raw)
    assert len(segs) == 3
    assert segs[0] == {"start": 5.0, "end": 72.0, "text": "Hello everyone."}
    assert segs[1] == {"start": 72.0, "end": 3723.0, "text": "Let us review the roadmap."}
    assert segs[2]["start"] == 3723.0
