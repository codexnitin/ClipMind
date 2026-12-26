"""Audio download, validation, conversion, chunking, and temp-file cleanup."""

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from urllib.parse import parse_qs, urlparse

import yt_dlp
from pydub import AudioSegment

from core.config import (
    ALLOWED_MEDIA_EXTENSIONS,
    YOUTUBE_HOSTS,
    get_max_file_size_mb,
    get_max_media_minutes,
)
from core.errors import (
    ExternalServiceError,
    MediaLimitError,
    MissingDependencyError,
    ValidationError,
)
from core.logging_config import get_logger

logger = get_logger("audio")

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
BYTES_PER_MB = 1024 * 1024


def _ensure_ffmpeg() -> None:
    """Raise a clear error early if FFmpeg is not installed on PATH."""
    if shutil.which("ffmpeg") is None:
        raise MissingDependencyError(
            "FFmpeg was not found on your PATH. Install FFmpeg (e.g. "
            "`winget install Gyan.FFmpeg` on Windows) and restart your terminal."
        )


def is_url(source: str) -> bool:
    """Return True if the input looks like an HTTP(S) URL."""
    stripped = source.strip().lower()
    return stripped.startswith("http://") or stripped.startswith("https://")


def validate_youtube_url(url: str) -> str:
    """Validate that a URL points to a single supported YouTube video."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValidationError("Please enter a valid YouTube URL starting with https://.")

    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise ValidationError(
            f"Unsupported URL host '{host}'. Please paste a valid YouTube video link."
        )

    path = parsed.path or ""
    query = parse_qs(parsed.query)

    if host == "youtu.be":
        has_video_id = bool(path.strip("/"))
    elif path == "/watch":
        has_video_id = bool(query.get("v", [""])[0].strip())
    elif path.startswith(("/shorts/", "/embed/", "/live/")):
        has_video_id = len([part for part in path.split("/") if part]) >= 2
    else:
        has_video_id = False

    if not has_video_id:
        raise ValidationError(
            "This link does not look like a single YouTube video (playlists and channels are not supported)."
        )

    return cleaned


def validate_media_extension(filename: str) -> None:
    """Ensure the media file uses a supported audio or video extension."""
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_MEDIA_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_MEDIA_EXTENSIONS))
        raise ValidationError(
            f"Unsupported file format '{ext or 'none'}'. Supported formats: {allowed}."
        )


def validate_file_size(size_bytes: int, label: str = "File") -> None:
    """Ensure a file is non-empty and within the configured MB limit."""
    if size_bytes <= 0:
        raise ValidationError(f"{label} is empty (0 bytes).")

    max_mb = get_max_file_size_mb()
    if size_bytes > max_mb * BYTES_PER_MB:
        actual_mb = size_bytes / BYTES_PER_MB
        raise MediaLimitError(
            f"{label} is {actual_mb:.1f} MB, which exceeds the {max_mb} MB limit."
        )


def validate_local_file(path: str) -> str:
    """Validate that a local media path exists, is supported, and fits size limits."""
    cleaned = path.strip().strip('"').strip("'")
    if not cleaned:
        raise ValidationError("Please provide a YouTube URL or local media file path.")
    if not os.path.exists(cleaned):
        raise ValidationError(f"File not found: {cleaned}")
    if not os.path.isfile(cleaned):
        raise ValidationError(f"Expected a file, not a directory: {cleaned}")

    validate_media_extension(cleaned)
    validate_file_size(os.path.getsize(cleaned), label=os.path.basename(cleaned))
    return cleaned


def _validate_duration_seconds(duration_seconds: float | None) -> None:
    """Reject media longer than MAX_MEDIA_MINUTES."""
    if duration_seconds is None:
        return
    max_minutes = get_max_media_minutes()
    max_seconds = max_minutes * 60
    if duration_seconds > max_seconds:
        actual_minutes = duration_seconds / 60
        raise MediaLimitError(
            f"Media is {actual_minutes:.1f} minutes long, which exceeds the {max_minutes}-minute limit."
        )


def _normalize_to_wav(input_path: str, output_path: str) -> str:
    """Convert media to mono 16 kHz WAV and verify decoded duration."""
    try:
        audio = AudioSegment.from_file(input_path)
    except Exception as exc:
        raise ValidationError(
            f"Could not decode media file. Make sure it is a valid audio/video file ({exc})."
        ) from exc

    _validate_duration_seconds(len(audio) / 1000.0)
    audio = audio.set_channels(TARGET_CHANNELS).set_frame_rate(TARGET_SAMPLE_RATE)
    audio.export(output_path, format="wav")
    return output_path


def _get_ytdlp_js_opts() -> dict:
    """Enable Node.js for yt-dlp-ejs when Deno is not installed (e.g. Streamlit Cloud)."""
    if shutil.which("deno") is None and shutil.which("node") is not None:
        return {"js_runtimes": {"node": {}}}
    return {}


def download_youtube_audio(url: str, work_dir: str) -> str:
    """Inspect metadata limits, then download YouTube audio as a 16 kHz mono WAV."""
    _ensure_ffmpeg()
    validated_url = validate_youtube_url(url)
    js_opts = _get_ytdlp_js_opts()

    probe_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, **js_opts}
    try:
        with yt_dlp.YoutubeDL(probe_opts) as ydl:
            info = ydl.extract_info(validated_url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise ExternalServiceError(
            f"Could not fetch video metadata from YouTube. Check the link or try again ({exc})."
        ) from exc

    if info.get("is_live"):
        raise ValidationError("Live streams are not supported. Please use a recorded video.")

    _validate_duration_seconds(info.get("duration"))

    output_template = os.path.join(work_dir, "%(id)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 3,
        **js_opts,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": True,
        "no_warnings": True,
    }
    custom_client = os.getenv("YTDLP_PLAYER_CLIENT", "").strip()
    if custom_client:
        ydl_opts["extractor_args"] = {"youtube": {"player_client": [c.strip() for c in custom_client.split(",") if c.strip()]}}

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            downloaded_info = ydl.extract_info(validated_url, download=True)
            raw_path = ydl.prepare_filename(downloaded_info)
    except yt_dlp.utils.DownloadError as exc:
        msg = str(exc)
        if "403" in msg or "Forbidden" in msg:
            raise ExternalServiceError(
                "YouTube returned HTTP 403 Forbidden for this server's request "
                "(YouTube often blocks anonymous downloads from shared cloud hosting IPs). "
                "Please use the Upload file tab with an .mp3/.mp4 clip, or run ClipSage locally via Docker."
            ) from exc
        raise ExternalServiceError(
            f"Failed to download audio from YouTube ({exc})."
        ) from exc

    wav_path = os.path.splitext(raw_path)[0] + ".wav"
    if not os.path.exists(wav_path):
        raise ExternalServiceError("Audio download completed, but the WAV file was not created.")

    normalized_path = os.path.splitext(raw_path)[0] + "_16k.wav"
    logger.info("Downloaded YouTube audio (duration=%ss)", info.get("duration"))
    return _normalize_to_wav(wav_path, normalized_path)


def convert_to_wav(input_path: str, work_dir: str) -> str:
    """Validate and convert a local audio/video file to mono 16 kHz WAV."""
    _ensure_ffmpeg()
    validated_path = validate_local_file(input_path)
    base_name = os.path.splitext(os.path.basename(validated_path))[0]
    output_path = os.path.join(work_dir, f"{base_name}_16k.wav")
    logger.info("Converting local file '%s' to 16 kHz mono WAV", os.path.basename(validated_path))
    return _normalize_to_wav(validated_path, output_path)


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list[str]:
    """Split a WAV file into fixed-length chunks (default: 10 minutes each)."""
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000

    chunk_paths: list[str] = []
    for index, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{os.path.splitext(wav_path)[0]}_chunk_{index}.wav"
        chunk.export(chunk_path, format="wav")
        chunk_paths.append(chunk_path)

    return chunk_paths


@contextmanager
def prepare_audio_chunks(source: str) -> Iterator[list[str]]:
    """Prepare WAV chunks inside a temporary directory and clean them up on exit."""
    cleaned = (source or "").strip()
    if not cleaned:
        raise ValidationError("Please enter a YouTube URL or local media file path.")

    with tempfile.TemporaryDirectory(prefix="clipsage_") as work_dir:
        try:
            if is_url(cleaned):
                logger.info("Processing URL source")
                wav_path = download_youtube_audio(cleaned, work_dir)
            else:
                logger.info("Processing local file source")
                wav_path = convert_to_wav(cleaned, work_dir)

            chunks = chunk_audio(wav_path)
            logger.info("Audio ready: %d chunk(s)", len(chunks))
            yield chunks
        finally:
            logger.info("Cleaning up temporary audio directory")


@contextmanager
def save_uploaded_media(filename: str, data: bytes) -> Iterator[str]:
    """Validate uploaded bytes, write to a temp file, and guarantee deletion."""
    validate_media_extension(filename)
    validate_file_size(len(data), label=filename)

    ext = os.path.splitext(filename)[1].lower()
    with tempfile.TemporaryDirectory(prefix="clipsage_upload_") as upload_dir:
        temp_path = os.path.join(upload_dir, f"upload{ext}")
        with open(temp_path, "wb") as handle:
            handle.write(data)
        try:
            yield temp_path
        finally:
            logger.info("Cleaning up uploaded temporary file")
