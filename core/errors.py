"""Custom exception hierarchy for clear, user-friendly error handling."""


class ClipSageError(Exception):
    """Base exception for expected ClipSage errors."""


class ValidationError(ClipSageError):
    """Raised when user input or generated transcript fails validation."""


class MediaLimitError(ClipSageError):
    """Raised when media size, duration, or session usage exceeds configured limits."""


class MissingDependencyError(ClipSageError):
    """Raised when a required external tool (FFmpeg) or API key is missing."""


class ExternalServiceError(ClipSageError):
    """Raised when an external service (yt-dlp, Sarvam AI, Mistral) fails."""
