import os
from unittest.mock import MagicMock, patch

import pytest

from core import errors
from utils import audio_processor


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=abc123",
        "https://youtu.be/abc123",
        "https://youtube.com/shorts/abc123",
        "https://m.youtube.com/live/abc123",
        "https://www.youtube.com/embed/abc123",
    ],
)
def test_validate_youtube_url_accepts_valid_links(url):
    assert audio_processor.validate_youtube_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.com/watch?v=123",
        "https://youtube.com/playlist?list=PL123",
        "https://youtube.com/@handle",
        "not-a-url",
        "ftp://youtube.com/watch?v=1",
        "https://www.youtube.com/watch",
    ],
)
def test_validate_youtube_url_rejects_invalid_links(url):
    with pytest.raises(errors.ValidationError):
        audio_processor.validate_youtube_url(url)


def test_validate_media_extension():
    audio_processor.validate_media_extension("meeting.mp4")
    audio_processor.validate_media_extension("notes.WAV")
    for bad in ["notes.txt", "script.exe", "noext"]:
        with pytest.raises(errors.ValidationError):
            audio_processor.validate_media_extension(bad)


def test_validate_file_size(monkeypatch):
    with pytest.raises(errors.ValidationError):
        audio_processor.validate_file_size(0)

    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")
    audio_processor.validate_file_size(1024 * 1024, label="ok.mp4")
    with pytest.raises(errors.MediaLimitError):
        audio_processor.validate_file_size(2 * 1024 * 1024, label="big.mp4")


def test_validate_duration_limit(monkeypatch):
    monkeypatch.setenv("MAX_MEDIA_MINUTES", "10")
    audio_processor._validate_duration_seconds(10 * 60)
    with pytest.raises(errors.MediaLimitError):
        audio_processor._validate_duration_seconds(11 * 60)


def test_save_uploaded_media_cleans_up_on_success_and_error():
    seen = []
    with audio_processor.save_uploaded_media("sample.wav", b"RIFF0000WAVE") as path:
        seen.append(path)
        assert os.path.exists(path)
    assert not os.path.exists(seen[0])

    with pytest.raises(RuntimeError, match="boom"):
        with audio_processor.save_uploaded_media("sample.wav", b"RIFF0000WAVE") as path:
            seen.append(path)
            raise RuntimeError("boom")
    assert not os.path.exists(seen[1])


def test_missing_ffmpeg_raises_clear_error():
    with patch("utils.audio_processor.shutil.which", return_value=None):
        with pytest.raises(errors.MissingDependencyError, match="FFmpeg"):
            audio_processor._ensure_ffmpeg()


def test_youtube_download_rejects_live_stream():
    fake_ydl = MagicMock()
    fake_ydl.__enter__.return_value.extract_info.return_value = {"is_live": True}
    with (
        patch("utils.audio_processor.shutil.which", return_value="ffmpeg"),
        patch("utils.audio_processor.yt_dlp.YoutubeDL", return_value=fake_ydl),
    ):
        with pytest.raises(errors.ValidationError, match="Live streams"):
            audio_processor.download_youtube_audio("https://youtu.be/abc123", ".")


def test_ytdlp_js_opts_falls_back_to_node_when_deno_missing():
    with patch(
        "utils.audio_processor.shutil.which",
        side_effect=lambda name: "/usr/bin/node" if name == "node" else None,
    ):
        assert audio_processor._get_ytdlp_js_opts() == {"js_runtimes": {"node": {}}}

    with patch(
        "utils.audio_processor.shutil.which",
        side_effect=lambda name: "/usr/local/bin/deno" if name == "deno" else "/usr/bin/node",
    ):
        assert audio_processor._get_ytdlp_js_opts() == {}
