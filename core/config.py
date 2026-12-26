"""Centralized configuration and safety limits for ClipMind.

Values are read lazily from environment variables so overrides placed in `.env`
take effect even if modules are imported before `load_dotenv()`.
"""

import os

ALLOWED_MEDIA_EXTENSIONS = frozenset(
    {
        ".mp3",
        ".wav",
        ".m4a",
        ".flac",
        ".ogg",
        ".opus",
        ".aac",
        ".wma",
        ".mp4",
        ".mkv",
        ".webm",
        ".mov",
        ".avi",
    }
)

YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
    }
)

RETRYABLE_HTTP_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _get_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = int(raw)
        return max(value, minimum)
    except ValueError:
        return default


def get_max_media_minutes() -> int:
    return _get_int_env("MAX_MEDIA_MINUTES", 60)


def get_max_file_size_mb() -> int:
    return _get_int_env("MAX_FILE_SIZE_MB", 200)


def get_max_chat_question_chars() -> int:
    return _get_int_env("MAX_CHAT_QUESTION_CHARS", 500)


def get_max_chat_questions_per_session() -> int:
    return _get_int_env("MAX_CHAT_QUESTIONS_PER_SESSION", 30)


def get_api_max_retries() -> int:
    return _get_int_env("API_MAX_RETRIES", 3)


def get_api_timeout_seconds() -> int:
    return _get_int_env("API_TIMEOUT_SECONDS", 60)


def get_log_level() -> str:
    return os.getenv("LOG_LEVEL", "INFO").upper()
