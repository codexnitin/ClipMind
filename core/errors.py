"""Custom exception hierarchy for clear, user-friendly error handling."""


class ClipMindError(Exception):
    """Base exception for expected ClipMind errors."""


class ValidationError(ClipMindError):
    """Raised when user input or generated transcript fails validation."""


class MediaLimitError(ClipMindError):
    """Raised when media size, duration, or session usage exceeds configured limits."""


class MissingDependencyError(ClipMindError):
    """Raised when a required external tool (FFmpeg) or API key is missing."""


class ExternalServiceError(ClipMindError):
    """Raised when an external service (yt-dlp, Sarvam AI, Mistral) fails."""
