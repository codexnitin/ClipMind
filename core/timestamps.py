"""Timestamp formatting, YouTube deep-linking, and segment-aware chunking."""

from urllib.parse import parse_qs, urlparse

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import YOUTUBE_HOSTS


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS, or HH:MM:SS for media 1 hour or longer."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def extract_youtube_video_id(url: str | None) -> str | None:
    """Extract the video ID from a supported YouTube URL, or return None."""
    if not url:
        return None
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None

    path = parsed.path or ""
    if host == "youtu.be":
        video_id = path.strip("/").split("/")[0]
        return video_id or None
    if path == "/watch":
        return parse_qs(parsed.query).get("v", [""])[0].strip() or None
    if path.startswith(("/shorts/", "/embed/", "/live/")):
        parts = [part for part in path.split("/") if part]
        return parts[1] if len(parts) >= 2 else None
    return None


def build_youtube_timestamp_url(url: str | None, start_seconds: float | None) -> str | None:
    """Build a YouTube link jumping to `start_seconds`, or None for non-YouTube sources."""
    if start_seconds is None:
        return None
    video_id = extract_youtube_video_id(url)
    if not video_id:
        return None
    t = max(0, int(start_seconds))
    return f"https://www.youtube.com/watch?v={video_id}&t={t}s"


def format_transcript_with_timestamps(segments: list[dict]) -> str:
    """Render transcript segments as newline-separated `[MM:SS] text` lines."""
    lines: list[str] = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = float(seg.get("start", 0.0))
        lines.append(f"[{format_timestamp(start)}] {text}")
    return "\n".join(lines)


def chunk_segments(
    segments: list[dict],
    max_chars: int = 500,
    overlap_segments: int = 1,
) -> list[dict]:
    """Group consecutive transcript segments into retrieval chunks with start/end times."""
    cleaned = [
        {
            "start": max(0.0, float(seg.get("start", 0.0))),
            "end": max(0.0, float(seg.get("end", seg.get("start", 0.0)))),
            "text": str(seg.get("text", "")).strip(),
        }
        for seg in segments
        if str(seg.get("text", "")).strip()
    ]
    if not cleaned:
        return []

    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=50)
    chunks: list[dict] = []
    current: list[dict] = []
    current_len = 0

    def flush(keep_overlap: bool = True) -> None:
        nonlocal current, current_len
        if not current:
            return
        chunks.append(
            {
                "text": " ".join(item["text"] for item in current),
                "start": current[0]["start"],
                "end": current[-1]["end"],
                "chunk_index": len(chunks),
            }
        )
        if keep_overlap and overlap_segments > 0 and len(current) > overlap_segments:
            current = current[-overlap_segments:]
            current_len = sum(len(item["text"]) + 1 for item in current)
        else:
            current = []
            current_len = 0

    for seg in cleaned:
        seg_len = len(seg["text"])
        if seg_len > max_chars:
            flush(keep_overlap=False)
            for piece in splitter.split_text(seg["text"]):
                chunks.append(
                    {
                        "text": piece,
                        "start": seg["start"],
                        "end": seg["end"],
                        "chunk_index": len(chunks),
                    }
                )
            continue

        if current and current_len + seg_len + 1 > max_chars:
            flush(keep_overlap=True)

        current.append(seg)
        current_len += seg_len + 1

    flush(keep_overlap=False)
    return chunks
