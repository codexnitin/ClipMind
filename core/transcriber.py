"""Transcription with segment timestamps via Whisper (English) or Sarvam AI (Hindi/Hinglish)."""

import os
import re
import threading

import requests
import torch
import whisper
from pydub import AudioSegment
from tenacity import (
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from core.config import RETRYABLE_HTTP_STATUS_CODES, get_api_max_retries
from core.errors import ExternalServiceError, MissingDependencyError, ValidationError
from core.logging_config import get_logger
from core.timestamps import extract_youtube_video_id, format_transcript_with_timestamps

logger = get_logger("transcriber")

# Sarvam's synchronous REST endpoint accepts audio up to 30 seconds.
# Slice into 25-second pieces to leave a safety margin.
SARVAM_PIECE_SECONDS = 25
SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"

_whisper_model = None
_loaded_whisper_name = None
_whisper_lock = threading.Lock()


class _RetryableSarvamError(Exception):
    """Internal marker for transient HTTP errors (429 / 5xx)."""


def _get_whisper_model_name() -> str:
    return os.getenv("WHISPER_MODEL", "small")


def _get_sarvam_model_name() -> str:
    return os.getenv("SARVAM_STT_MODEL", "saaras:v4")


def _is_retryable_sarvam_error(exc: BaseException) -> bool:
    return isinstance(
        exc,
        (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            _RetryableSarvamError,
        ),
    )


def load_whisper_model():
    """Lazily load and cache the local Whisper model."""
    global _whisper_model, _loaded_whisper_name
    model_name = _get_whisper_model_name()

    if _whisper_model is None or _loaded_whisper_name != model_name:
        logger.info("Loading Whisper model '%s'", model_name)
        _whisper_model = whisper.load_model(model_name)
        _loaded_whisper_name = model_name
        logger.info("Whisper model '%s' ready", model_name)
    return _whisper_model


def transcribe_chunk_whisper_segments(
    chunk_path: str,
    offset_seconds: float = 0.0,
) -> list[dict]:
    """Transcribe an English chunk via Whisper (thread-safe) and preserve absolute timestamps."""
    use_fp16 = torch.cuda.is_available()
    with _whisper_lock:
        model = load_whisper_model()
        result = model.transcribe(chunk_path, task="transcribe", fp16=use_fp16)

    segments: list[dict] = []
    for seg in result.get("segments") or []:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = offset_seconds + float(seg.get("start", 0.0))
        end = offset_seconds + float(seg.get("end", seg.get("start", 0.0)))
        segments.append({"start": round(start, 2), "end": round(end, 2), "text": text})

    if not segments:
        fallback_text = str(result.get("text", "")).strip()
        if fallback_text:
            segments.append(
                {
                    "start": round(offset_seconds, 2),
                    "end": round(offset_seconds, 2),
                    "text": fallback_text,
                }
            )
    return segments


def _post_piece_to_sarvam(piece_path: str, api_key: str) -> str:
    """Perform one HTTP POST to Sarvam AI's unified STT endpoint."""
    headers = {"api-subscription-key": api_key}
    data = {
        "model": _get_sarvam_model_name(),
        "mode": "translate",
    }

    with open(piece_path, "rb") as audio_file:
        files = {"file": (os.path.basename(piece_path), audio_file, "audio/wav")}
        response = requests.post(
            SARVAM_STT_URL,
            headers=headers,
            files=files,
            data=data,
            timeout=120,
        )

    if response.status_code in RETRYABLE_HTTP_STATUS_CODES:
        raise _RetryableSarvamError(
            f"Sarvam AI temporarily unavailable (HTTP {response.status_code})."
        )
    if response.status_code in {401, 403}:
        raise ExternalServiceError(
            "Sarvam AI authentication failed. Check your SARVAM_API_KEY in .env."
        )
    if not response.ok:
        raise ExternalServiceError(
            f"Sarvam AI request failed (HTTP {response.status_code})."
        )

    try:
        payload = response.json()
    except ValueError as exc:
        raise ExternalServiceError("Sarvam AI returned an invalid JSON response.") from exc

    return str(payload.get("transcript", "")).strip()


def _send_piece_to_sarvam(piece_path: str, api_key: str) -> str:
    """Send one <=30s WAV piece to Sarvam AI with exponential-backoff retries."""
    max_attempts = get_api_max_retries()

    def _log_retry(retry_state) -> None:
        logger.warning(
            "Retrying Sarvam AI request (attempt %d/%d) after error: %s",
            retry_state.attempt_number,
            max_attempts,
            retry_state.outcome.exception(),
        )

    try:
        retrying = Retrying(
            retry=retry_if_exception(_is_retryable_sarvam_error),
            stop=stop_after_attempt(max_attempts),
            wait=wait_exponential_jitter(initial=1, max=16, jitter=1),
            before_sleep=_log_retry,
            reraise=True,
        )
        return retrying(_post_piece_to_sarvam, piece_path, api_key)
    except (requests.exceptions.RequestException, _RetryableSarvamError) as exc:
        raise ExternalServiceError(
            f"Sarvam AI request failed after {max_attempts} attempt(s). Please try again shortly."
        ) from exc


def transcribe_chunk_sarvam_segments(
    chunk_path: str,
    offset_seconds: float = 0.0,
) -> list[dict]:
    """Slice a chunk into 25s pieces and return timestamped English-translated segments."""
    api_key = os.getenv("SARVAM_API_KEY")
    if not api_key:
        raise MissingDependencyError(
            "SARVAM_API_KEY is not set. Add it to your .env file for Hindi/Hinglish transcription."
        )

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    total_pieces = (len(audio) + piece_ms - 1) // piece_ms
    segments: list[dict] = []

    for index, start_ms in enumerate(range(0, len(audio), piece_ms)):
        end_ms = min(start_ms + piece_ms, len(audio))
        piece = audio[start_ms:end_ms]
        piece_path = f"{os.path.splitext(chunk_path)[0]}_sv_{index}.wav"
        piece.export(piece_path, format="wav")
        try:
            logger.info("Sending Sarvam piece %d/%d", index + 1, total_pieces)
            text = _send_piece_to_sarvam(piece_path, api_key)
            if text:
                segments.append(
                    {
                        "start": round(offset_seconds + start_ms / 1000.0, 2),
                        "end": round(offset_seconds + end_ms / 1000.0, 2),
                        "text": text,
                    }
                )
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)

    return segments


def _get_audio_duration_seconds(wav_path: str) -> float:
    return len(AudioSegment.from_wav(wav_path)) / 1000.0


def transcribe_chunk_segments(
    chunk_path: str,
    language: str = "english",
    offset_seconds: float = 0.0,
) -> list[dict]:
    """Route a chunk to Whisper or Sarvam AI and return timestamped segments."""
    if language.lower() in {"hindi", "hinglish"}:
        return transcribe_chunk_sarvam_segments(chunk_path, offset_seconds=offset_seconds)
    return transcribe_chunk_whisper_segments(chunk_path, offset_seconds=offset_seconds)


def transcribe_all_segments(
    chunks: list[str],
    language: str = "english",
) -> tuple[str, list[dict]]:
    """Transcribe all chunks with running timestamp offsets.

    Returns `(formatted_timestamped_transcript, segments)`.
    """
    if not chunks:
        raise ValidationError("No audio chunks were produced from this media.")

    all_segments: list[dict] = []
    offset_seconds = 0.0
    engine_name = "Sarvam AI" if language.lower() in {"hindi", "hinglish"} else "Whisper"
    logger.info("Transcribing %d chunk(s) with %s", len(chunks), engine_name)

    for index, chunk in enumerate(chunks):
        logger.info("Transcribing chunk %d/%d (offset=%.1fs)", index + 1, len(chunks), offset_seconds)
        chunk_segments = transcribe_chunk_segments(
            chunk,
            language=language,
            offset_seconds=offset_seconds,
        )
        all_segments.extend(chunk_segments)
        offset_seconds += _get_audio_duration_seconds(chunk)

    transcript = format_transcript_with_timestamps(all_segments).strip()
    if not transcript:
        raise ValidationError(
            "No speech was detected in this media. Please try a file with clear spoken audio."
        )
    return transcript, all_segments


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """Convenience helper returning plain text for one chunk."""
    segments = transcribe_chunk_segments(chunk_path, language=language)
    return " ".join(seg["text"] for seg in segments).strip()


_TIMESTAMP_LINE_RE = re.compile(
    r"^(?:[-*]\s*)?\*{0,2}\[?(\d{1,2}):(\d{2})(?::(\d{2}))?\]?\*{0,2}\s*(?:[-–—:]\s*)?(.+)$"
)
_last_fallback_errors: dict[str, str] = {}


def _redact_secret(message: str, *secrets: str | None) -> str:
    """Strip API keys/tokens before logging or displaying upstream errors."""
    cleaned = str(message or "")
    for secret in secrets:
        if secret and len(secret) >= 6:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned[:240]


def get_last_fallback_errors() -> dict[str, str]:
    """Return redacted diagnostic details from the most recent YouTube fallback attempt."""
    return dict(_last_fallback_errors)


def parse_timestamped_transcript(raw_text: str) -> list[dict]:
    """Parse `[MM:SS] text`, `01:10 - text`, `**02:30** text`, or `[HH:MM:SS] text` lines."""
    segments: list[dict] = []
    for line in str(raw_text or "").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        match = _TIMESTAMP_LINE_RE.match(cleaned)
        if not match:
            continue
        p1, p2, p3, text = match.groups()
        if p3 is not None:
            start = int(p1) * 3600 + int(p2) * 60 + int(p3)
        else:
            start = int(p1) * 60 + int(p2)
        text = text.strip()
        if not text:
            continue
        segments.append({"start": float(start), "end": float(start), "text": text})

    for idx in range(len(segments) - 1):
        segments[idx]["end"] = max(segments[idx]["start"], segments[idx + 1]["start"])
    if segments:
        segments[-1]["end"] = segments[-1]["start"] + 5.0
    return segments


def transcribe_youtube_with_gemini(url: str) -> tuple[str, list[dict]] | None:
    """Transcribe a public YouTube URL directly via Gemini's native YouTube support.

    Runs on Google's servers, so it works even when cloud hosting IPs are blocked
    by YouTube (HTTP 403) and even when the video has no captions.
    """
    _last_fallback_errors.pop("gemini_youtube", None)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    video_id = extract_youtube_video_id(url)
    if not api_key:
        _last_fallback_errors["gemini_youtube"] = "GEMINI_API_KEY not found in environment"
        return None
    if not video_id:
        _last_fallback_errors["gemini_youtube"] = "Could not extract YouTube video ID"
        return None

    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    configured_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    candidate_models = [configured_model]
    if configured_model != "gemini-3.5-flash-lite":
        candidate_models.append("gemini-3.5-flash-lite")

    prompt = (
        "Provide a verbatim timestamped transcript of all speech in this video, "
        "one sentence or natural phrase per line, formatted strictly as:\n"
        "[MM:SS] spoken text\n"
        "Use [HH:MM:SS] if the video exceeds one hour. Output only the transcript lines."
    )

    raw_text = ""
    last_exc: Exception | None = None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        for model in candidate_models:
            try:
                logger.info("Transcribing YouTube video directly via Gemini (%s)", model)
                response = client.models.generate_content(
                    model=model,
                    contents=types.Content(
                        parts=[
                            types.Part(file_data=types.FileData(file_uri=canonical_url, mime_type="video/mp4")),
                            types.Part(text=prompt),
                        ]
                    ),
                )
                raw_text = (response.text or "").strip()
                if raw_text:
                    last_exc = None
                    break
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Gemini YouTube URL failed on model '%s': %s",
                    model,
                    _redact_secret(f"{type(exc).__name__}: {exc}", api_key),
                )
                # Retry fallback model only if configured model was not found/deprecated (404).
                if "404" not in str(exc) and "not found" not in str(exc).lower():
                    break
    except Exception as exc:
        last_exc = exc

    if last_exc is not None or not raw_text:
        reason = (
            _redact_secret(f"{type(last_exc).__name__}: {last_exc}", api_key)
            if last_exc is not None
            else "empty response from Gemini"
        )
        _last_fallback_errors["gemini_youtube"] = reason
        return None

    segments = parse_timestamped_transcript(raw_text)
    if not segments:
        segments = [{"start": 0.0, "end": 5.0, "text": raw_text}]

    transcript = format_transcript_with_timestamps(segments).strip()
    if not transcript:
        _last_fallback_errors["gemini_youtube"] = "empty formatted transcript"
        return None

    logger.info("Gemini YouTube URL transcription succeeded (%d segment(s))", len(segments))
    return transcript, segments


def fetch_youtube_captions(url: str) -> tuple[str, list[dict]] | None:
    """Fetch any available YouTube captions (manual or auto-generated) as a fallback."""
    _last_fallback_errors.pop("youtube_captions", None)
    video_id = extract_youtube_video_id(url)
    if not video_id:
        _last_fallback_errors["youtube_captions"] = "Could not extract YouTube video ID"
        return None

    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
        except Exception:
            transcript_list = list(api.list(video_id))
            if not transcript_list:
                _last_fallback_errors["youtube_captions"] = "no caption tracks listed"
                return None
            chosen = transcript_list[0]
            if getattr(chosen, "is_translatable", False):
                try:
                    fetched = chosen.translate("en").fetch()
                except Exception:
                    fetched = chosen.fetch()
            else:
                fetched = chosen.fetch()
    except Exception as exc:
        reason = f"{type(exc).__name__}: {str(exc)[:180]}"
        _last_fallback_errors["youtube_captions"] = reason
        logger.warning("YouTube captions fallback unavailable (%s)", reason)
        return None

    segments: list[dict] = []
    for snippet in fetched:
        text = str(getattr(snippet, "text", "")).replace("\n", " ").strip()
        if not text:
            continue
        start = float(getattr(snippet, "start", 0.0))
        duration = float(getattr(snippet, "duration", 0.0))
        segments.append(
            {
                "start": round(start, 2),
                "end": round(start + max(0.0, duration), 2),
                "text": text,
            }
        )

    if not segments:
        return None

    transcript = format_transcript_with_timestamps(segments).strip()
    if not transcript:
        return None

    logger.info("Fetched %d YouTube caption segment(s) as fallback", len(segments))
    return transcript, segments


def transcribe_all(chunks: list[str], language: str = "english") -> str:
    """Convenience helper returning the formatted timestamped transcript."""
    transcript, _ = transcribe_all_segments(chunks, language=language)
    return transcript
