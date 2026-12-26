import base64
import html
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
from dotenv import load_dotenv

def _sync_streamlit_secrets() -> None:
    """Copy top-level Streamlit Cloud secrets into os.environ if not already present."""
    try:
        for key, value in st.secrets.items():
            if isinstance(value, (str, int, float, bool)) and key not in os.environ:
                os.environ[str(key)] = str(value)
    except Exception:
        pass


_sync_streamlit_secrets()

from core.config import (
    ALLOWED_MEDIA_EXTENSIONS,
    get_max_chat_question_chars,
    get_max_chat_questions_per_session,
    get_max_file_size_mb,
    get_max_media_minutes,
)
from core.errors import ClipMindError, MediaLimitError
from core.exporter import export_markdown, export_pdf, make_export_filename
from core.logging_config import get_logger
from core.summarizer import get_llm_provider, get_llm_provider_label, has_llm_api_key
from core.timestamps import build_youtube_timestamp_url, extract_youtube_video_id, format_timestamp
from engine import (
    analyze_media,
    ask_question_with_sources,
    clear_analysis_chat,
    delete_analysis,
    list_history,
    open_analysis,
    record_chat_message,
)
from utils.audio_processor import save_uploaded_media

logger = get_logger("app")

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "clipmind_logo.png"

st.set_page_config(
    page_title="ClipMind — Ask your videos anything",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _logo_img_tag(size: int = 24) -> str:
    """Return an inline base64 <img> tag for the ClipMind logo (reliable in Docker/browser)."""
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return (
        f'<img src="data:image/png;base64,{encoded}" width="{size}" height="{size}" '
        f'alt="ClipMind" style="border-radius:6px;display:block;flex-shrink:0;" />'
    )


BRAND_LOGO_SM = _logo_img_tag(24)
BRAND_LOGO_MD = _logo_img_tag(28)

# ── Cinema Research Desk Design System (Instrument Serif + Inter + JetBrains Mono) ──
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg: #0a0a0b;
    --surface: #111114;
    --surface-2: #18181d;
    --surface-hover: #1f1f26;
    --border: rgba(244, 243, 239, 0.085);
    --border-strong: rgba(244, 243, 239, 0.16);
    --text: #f4f3ef;
    --text-secondary: #a3a3ab;
    --text-muted: #71717a;
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.12);
    --ok: #34d399;
    --danger: #f87171;
}

/* Base typography — preserve Streamlit's Material Symbols icon font */
html, body, p, li, label, input, textarea, button, h1, h2, h3, h4, h5, h6 {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    -webkit-font-smoothing: antialiased;
}
[data-testid="stIconMaterial"], .material-symbols-rounded, .material-icons {
    font-family: "Material Symbols Rounded", "Material Icons" !important;
}

.stApp {
    background-color: var(--bg) !important;
    background-image:
        radial-gradient(560px 280px at 82% 8%, rgba(245, 158, 11, 0.06), transparent 72%),
        radial-gradient(480px 260px at 14% 0%, rgba(244, 243, 239, 0.03), transparent 70%);
}

/* Hide Deploy / Menu noise while KEEPING the sidebar expand/collapse button visible & clickable */
#MainMenu, footer,
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stAppDeployButton"],
[data-testid="stDeployButton"],
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"] {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    pointer-events: none !important;
}
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"] {
    pointer-events: auto !important;
    visibility: visible !important;
    display: flex !important;
}
[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button {
    background: #18181d !important;
    border: 1px solid rgba(244, 243, 239, 0.2) !important;
    border-radius: 8px !important;
    color: #f4f3ef !important;
}
[data-testid="stExpandSidebarButton"] button:hover,
[data-testid="collapsedControl"] button:hover {
    background: #23232b !important;
    border-color: rgba(245, 158, 11, 0.55) !important;
}

.block-container {
    padding: 2.1rem 2.2rem 2.5rem 2.2rem !important;
    max-width: 1320px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.1rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.42rem !important;
}

.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.sb-brand-name {
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--text) !important;
}
.sb-tagline {
    font-size: 0.75rem;
    color: var(--text-muted) !important;
    margin: 0.15rem 0 0.7rem 0;
}
.sb-section {
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--text-muted) !important;
    margin: 0.55rem 0 0.35rem 0;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.sb-count {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: var(--text-secondary) !important;
    background: var(--surface-2);
    border: 1px solid var(--border);
    padding: 0.06rem 0.44rem;
    border-radius: 999px;
    line-height: 1.3;
}

/* Topbar */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 0 0 0.9rem 0;
    margin: 0 0 1.8rem 0;
    border-bottom: 1px solid var(--border);
}
.topbar-left {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.82rem;
    color: var(--text-secondary) !important;
}
.topbar-brand {
    color: var(--text) !important;
    font-weight: 600;
    letter-spacing: -0.015em;
}
.topbar-sep { color: var(--text-muted); opacity: 0.55; }
.topbar-current {
    color: var(--text-secondary) !important;
    max-width: 440px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.topbar-right {
    display: flex;
    align-items: center;
    gap: 0.45rem;
}
.chip {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    padding: 0.22rem 0.58rem;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 500;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text-secondary) !important;
    font-variant-numeric: tabular-nums;
}
.chip-live { color: var(--text) !important; border-color: var(--border-strong); }
.chip-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--ok); }

/* ── Editorial Split Hero (Left: Typography + Actions | Right: Timeline Schematic) ── */
.hero-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--amber) !important;
    margin-bottom: 0.9rem;
    display: flex;
    align-items: center;
    gap: 0.55rem;
}
.hero-kicker-bar {
    width: 18px;
    height: 1px;
    background: var(--amber);
    display: inline-block;
}
.hero-headline {
    font-family: 'Inter', sans-serif !important;
    font-size: clamp(2.35rem, 4vw, 3.45rem) !important;
    font-weight: 600 !important;
    letter-spacing: -0.038em !important;
    line-height: 1.04 !important;
    color: #f4f3ef !important;
    margin: 0 0 1.05rem 0 !important;
    text-align: left !important;
}
.hero-serif {
    font-family: 'Instrument Serif', Georgia, serif !important;
    font-style: italic !important;
    font-weight: 400 !important;
    font-size: 1.12em !important;
    color: #f4f3ef !important;
    letter-spacing: -0.01em !important;
}
.hero-copy {
    font-size: 0.96rem !important;
    line-height: 1.65 !important;
    color: #a3a3ab !important;
    max-width: 470px;
    margin: 0 0 1.5rem 0 !important;
    text-align: left !important;
}
.hero-meta {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    flex-wrap: wrap;
    padding-top: 1.15rem;
    border-top: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: var(--text-muted) !important;
    font-variant-numeric: tabular-nums;
}
.hero-meta strong {
    color: var(--text) !important;
    font-weight: 500;
}

/* Right-side Cinema Desk Schematic Card */
.desk-card {
    background: linear-gradient(180deg, #131317 0%, #0f0f12 100%);
    border: 1px solid var(--border-strong);
    border-radius: 14px;
    padding: 1.25rem;
    margin-top: 0.35rem;
}
.desk-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    color: var(--text-muted) !important;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid var(--border);
}
.desk-live {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    color: var(--amber) !important;
}
.desk-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--amber);
}
.wave-wrap {
    margin: 1rem 0 0.85rem 0;
    padding: 0.8rem 0.9rem;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 9px;
}
.wave-bars {
    display: flex;
    align-items: flex-end;
    gap: 3px;
    height: 44px;
}
.wb {
    flex: 1;
    border-radius: 2px;
    background: rgba(244, 243, 239, 0.16);
}
.wb-hi {
    background: var(--amber);
}
.wave-axis {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.64rem;
    color: var(--text-muted) !important;
    margin-top: 0.55rem;
    font-variant-numeric: tabular-nums;
}
.desk-row {
    display: flex;
    gap: 0.65rem;
    padding: 0.65rem 0.7rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid var(--border);
    margin-bottom: 0.55rem;
    align-items: flex-start;
}
.desk-row:last-child { margin-bottom: 0; }
.desk-tc {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--amber) !important;
    background: var(--amber-soft);
    border-radius: 5px;
    padding: 0.14rem 0.4rem;
    white-space: nowrap;
    flex-shrink: 0;
}
.desk-txt {
    font-size: 0.78rem;
    line-height: 1.48;
    color: #d4d4d8 !important;
}
.desk-txt b {
    color: var(--text) !important;
    font-weight: 600;
}

/* Recent sessions shelf on landing page */
.shelf-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin: 2.2rem 0 0.85rem 0;
    padding-top: 1.35rem;
    border-top: 1px solid var(--border);
}
.shelf-title {
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text) !important;
}
.shelf-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--text-muted) !important;
}
.session-thumb {
    width: 100% !important;
    max-width: 100% !important;
    height: 190px;
    object-fit: cover;
    border-radius: 8px;
    border: 1px solid var(--border);
    display: block;
    margin-bottom: 0.55rem;
    background: var(--surface-2);
}
.session-thumb-empty {
    width: 100%;
    aspect-ratio: 16 / 9;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-muted) !important;
    margin-bottom: 0.55rem;
}
.session-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    color: var(--text-muted) !important;
    margin-bottom: 0.35rem;
}

/* Workspace Video Brief Card */
.video-header {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    padding: 1rem 1.2rem;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 13px;
    margin-bottom: 0.95rem;
}
.video-thumb {
    width: 172px;
    aspect-ratio: 16 / 9;
    object-fit: cover;
    border-radius: 8px;
    border: 1px solid var(--border);
    flex-shrink: 0;
    background: var(--surface-2);
}
.video-thumb-placeholder {
    width: 172px;
    aspect-ratio: 16 / 9;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: var(--surface-2);
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--text-muted) !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    flex-shrink: 0;
}
.video-meta-wrap { min-width: 0; flex: 1; }
.video-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.67rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--amber) !important;
    margin-bottom: 0.25rem;
}
.video-title {
    font-size: clamp(1.22rem, 2.2vw, 1.6rem) !important;
    font-weight: 650 !important;
    letter-spacing: -0.028em !important;
    color: var(--text) !important;
    line-height: 1.2 !important;
    margin: 0 0 0.5rem 0 !important;
}
.stats-strip {
    display: flex;
    align-items: center;
    gap: 1.05rem;
    flex-wrap: wrap;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-secondary) !important;
    font-variant-numeric: tabular-nums;
}
.stats-strip strong { color: var(--text) !important; font-weight: 600; }
.stats-strip a { color: var(--amber) !important; text-decoration: none !important; }
.stats-strip a:hover { text-decoration: underline !important; }

/* Panes */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] {
    border: none !important;
    background: transparent !important;
}
.pane-title {
    font-size: 0.88rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text) !important;
}
.pane-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--text-muted) !important;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    border: 1px solid var(--border) !important;
    background: var(--surface-2) !important;
    color: var(--text) !important;
    padding: 0.42rem 0.78rem !important;
    box-shadow: none !important;
    transition: background 0.14s ease, border-color 0.14s ease !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--surface-hover) !important;
    border-color: var(--border-strong) !important;
}
.stButton > button[kind="primary"] {
    background: #f4f3ef !important;
    color: #0a0a0b !important;
    border: 1px solid #f4f3ef !important;
    font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover {
    background: #ffffff !important;
    border-color: #ffffff !important;
}

/* Sidebar Library buttons — clean, flat, uniform rows */
[data-testid="stSidebar"] .stButton > button {
    text-align: left !important;
    justify-content: flex-start !important;
    background: transparent !important;
    border: none !important;
    font-size: 0.78rem !important;
    padding: 0.36rem 0.48rem !important;
    min-height: 2rem !important;
    color: var(--text-secondary) !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--surface-2) !important;
    color: var(--text) !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #f4f3ef !important;
    color: #0a0a0b !important;
    justify-content: center !important;
    text-align: center !important;
    min-height: 2.35rem !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] button[kind="tertiary"] {
    color: var(--text-muted) !important;
    background: transparent !important;
    border: none !important;
    justify-content: center !important;
    text-align: center !important;
    padding: 0.25rem !important;
    min-height: 2rem !important;
}
[data-testid="stSidebar"] button[kind="tertiary"]:hover {
    color: var(--danger) !important;
    background: rgba(248, 113, 113, 0.12) !important;
}

/* Inputs */
.stTextInput input {
    background: var(--bg) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-size: 0.84rem !important;
    padding: 0.46rem 0.72rem !important;
}
.stTextInput input:focus {
    border-color: var(--amber) !important;
    box-shadow: 0 0 0 3px var(--amber-soft) !important;
}
[data-testid="stFileUploader"] section {
    background: var(--bg) !important;
    border: 1px dashed var(--border-strong) !important;
    border-radius: 10px !important;
}

/* Underline tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.15rem;
    border-bottom: 1px solid var(--border);
    padding: 0 0.2rem;
}
.stTabs [data-baseweb="tab"] {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--text-muted);
    padding: 0.5rem 0.1rem 0.6rem 0.1rem;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--text) !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--amber) !important;
    height: 2px !important;
}

.note-body p, .note-body li {
    font-size: 0.88rem !important;
    line-height: 1.65 !important;
    color: #d4d4d8 !important;
}

/* Timestamped transcript rows */
.ts-list {
    max-height: 410px;
    overflow-y: auto;
    padding-right: 0.35rem;
}
.ts-row {
    display: grid;
    grid-template-columns: 58px 1fr;
    gap: 0.75rem;
    padding: 0.52rem 0.55rem;
    border-radius: 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.04);
    transition: background 0.12s ease;
}
.ts-row:hover { background: var(--surface-2); }
a.ts-badge, .ts-badge, a.ts-badge:link, a.ts-badge:visited {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-variant-numeric: tabular-nums;
    color: var(--amber) !important;
    background: var(--amber-soft);
    border: 1px solid rgba(245, 158, 11, 0.22);
    border-radius: 5px;
    padding: 0.15rem 0.35rem;
    height: fit-content;
    text-align: center;
    text-decoration: none !important;
}
a.ts-badge:hover {
    background: rgba(245, 158, 11, 0.22);
    text-decoration: none !important;
}
.ts-text { font-size: 0.84rem; line-height: 1.55; color: #d4d4d8 !important; }

/* Flat distraction-free chat */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 0 !important;
    padding: 0.75rem 0.2rem !important;
    margin-bottom: 0.15rem !important;
}
[data-testid="stChatMessage"] p {
    font-size: 0.85rem !important;
    line-height: 1.58 !important;
}
[data-testid="stExpander"] details {
    border: none !important;
    background: rgba(255, 255, 255, 0.025) !important;
    border-radius: 8px !important;
}
[data-testid="stChatInput"] {
    background: var(--bg) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 10px !important;
}

.source-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.38rem;
    margin: 0.42rem 0 0.28rem 0;
}
a.source-chip, .source-chip, a.source-chip:link, a.source-chip:visited {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    color: var(--amber) !important;
    background: var(--amber-soft);
    border: 1px solid rgba(245, 158, 11, 0.24);
    border-radius: 5px;
    padding: 0.14rem 0.45rem;
    text-decoration: none !important;
}
a.source-chip:hover {
    background: rgba(245, 158, 11, 0.22);
    text-decoration: none !important;
}

/* Pipeline status */
.pipe-box {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.42rem 0.68rem;
}
.pipe-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.74rem;
    padding: 0.2rem 0;
    color: var(--text-secondary) !important;
}
.pipe-left { display: flex; align-items: center; gap: 0.5rem; }
.pipe-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }
.p-done { background: var(--ok); }
.p-active {
    background: var(--amber);
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.85);
    animation: pulse 1.3s ease-in-out infinite;
}
.p-pending { background: #3f3f46; }
.pipe-tag { font-family: 'JetBrains Mono', monospace; font-size: 0.63rem; color: var(--text-muted) !important; }
@keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.35; } }

/* Session quota bar */
.quota-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.7rem;
    color: var(--text-muted) !important;
    margin: 0.55rem 0 0.25rem 0;
    font-variant-numeric: tabular-nums;
}
.quota-track { height: 3px; border-radius: 999px; background: var(--surface-2); overflow: hidden; }
.quota-fill { height: 100%; border-radius: 999px; background: var(--amber); opacity: 0.85; }

hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 0.8rem 0 !important; }

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #27272a; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #3f3f46; }

@media (max-width: 900px) {
    .block-container { padding: 1.25rem 0.9rem 2rem 0.9rem !important; }
    .video-header { flex-direction: column; align-items: flex-start; }
    .video-thumb, .video-thumb-placeholder { width: 100%; max-width: 320px; }
    .topbar { flex-direction: column; align-items: flex-start; }
    .topbar-current { max-width: 240px; }
}
</style>
""",
    unsafe_allow_html=True,
)

PIPELINE_STEPS = [
    ("audio", "Audio prep"),
    ("transcript", "Transcription"),
    ("title", "Title"),
    ("summary", "Summary"),
    ("extract", "Notes"),
    ("rag", "Vector index"),
]

STARTER_QUESTIONS = [
    "Summarize the core argument in 3 bullets",
    "What decisions or takeaways stood out?",
    "Any open questions or unresolved points?",
]

WAVE_HEIGHTS = [
    18, 28, 42, 34, 62, 50, 74, 44, 28, 56, 86, 94, 70, 48, 36, 66,
    80, 52, 38, 60, 46, 30, 58, 76, 64, 40, 26, 48, 70, 54, 34, 22,
]

for key, default in {
    "result": None,
    "chat_history": [],
    "chat_count": 0,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _esc(text: str) -> str:
    return html.escape(str(text or ""))


def _remaining_questions() -> int:
    return max(get_max_chat_questions_per_session() - st.session_state.chat_count, 0)


def _render_status(steps: dict[str, str]) -> None:
    rows = []
    for step_key, label in PIPELINE_STEPS:
        state = steps.get(step_key, "pending")
        css = state if state in {"done", "active"} else "pending"
        tag = {"done": "done", "active": "active", "pending": ""}[css]
        rows.append(
            f'<div class="pipe-row">'
            f'<span class="pipe-left"><span class="pipe-dot p-{css}"></span><span>{label}</span></span>'
            f'<span class="pipe-tag">{tag}</span>'
            f'</div>'
        )
    st.markdown(f'<div class="pipe-box">{"".join(rows)}</div>', unsafe_allow_html=True)


def _render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    chips = []
    for src in sources:
        label = _esc(src.get("label", "Source"))
        url = src.get("url")
        if url:
            chips.append(
                f'<a class="source-chip" href="{_esc(url)}" target="_blank" rel="noopener noreferrer">{label}</a>'
            )
        else:
            chips.append(f'<span class="source-chip">{label}</span>')
    st.markdown(f'<div class="source-chips">{"".join(chips)}</div>', unsafe_allow_html=True)
    with st.expander("View cited excerpts", expanded=False):
        for src in sources:
            label = src.get("label", "Source")
            url = src.get("url")
            excerpt = src.get("excerpt", "")
            head = f"[{label}]({url})" if url else f"**{label}**"
            st.markdown(f"- {head} — {excerpt}")


def _render_transcript_rows(result: dict, query: str) -> None:
    source_url = result.get("source") if result.get("source_type") == "youtube" else None
    segments = result.get("segments") or []
    q = query.strip().lower()

    rows_html: list[str] = []
    if segments:
        for seg in segments:
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start = float(seg.get("start", 0.0))
            label = format_timestamp(start)
            if q and q not in text.lower() and q not in label.lower():
                continue
            url = build_youtube_timestamp_url(source_url, start)
            if url:
                badge = f'<a class="ts-badge" href="{_esc(url)}" target="_blank" rel="noopener noreferrer">{label}</a>'
            else:
                badge = f'<span class="ts-badge">{label}</span>'
            rows_html.append(f'<div class="ts-row">{badge}<div class="ts-text">{_esc(text)}</div></div>')
    else:
        for line in str(result.get("transcript", "")).splitlines():
            cleaned = line.strip()
            if not cleaned or (q and q not in cleaned.lower()):
                continue
            if cleaned.startswith("[") and "]" in cleaned:
                ts_part, rest = cleaned[1:].split("]", 1)
                rows_html.append(
                    f'<div class="ts-row"><span class="ts-badge">{_esc(ts_part)}</span>'
                    f'<div class="ts-text">{_esc(rest.strip())}</div></div>'
                )
            else:
                rows_html.append(f'<div class="ts-row"><span class="ts-badge">--</span><div class="ts-text">{_esc(cleaned)}</div></div>')

    if q:
        st.caption(f"{len(rows_html)} matching segment(s)")
    if not rows_html:
        st.caption("No matching transcript lines.")
        return
    st.markdown(f'<div class="ts-list">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def _open_saved(item_id: str) -> None:
    try:
        with st.spinner("Loading saved video..."):
            loaded = open_analysis(item_id)
        st.session_state.result = loaded
        st.session_state.chat_history = loaded.get("chat_history", [])
        st.session_state.pipeline_steps = {key: "done" for key, _ in PIPELINE_STEPS}
        st.rerun()
    except ClipMindError as exc:
        st.error(str(exc))
    except Exception:
        logger.exception("Unexpected error while reopening analysis")
        st.error("Could not open this entry.")


def _handle_question(result: dict, question: str) -> None:
    st.session_state.chat_history.append({"role": "user", "content": question, "sources": []})
    if result.get("id"):
        record_chat_message(result["id"], "user", question)

    sources: list[dict] = []
    with st.spinner("Searching transcript..."):
        try:
            if _remaining_questions() == 0:
                raise MediaLimitError("Session chat question limit reached.")
            source_url = result.get("source") if result.get("source_type") == "youtube" else None
            response = ask_question_with_sources(
                result["rag_chain"],
                question,
                source_url=source_url,
            )
            answer = response["answer"]
            sources = response["sources"]
            st.session_state.chat_count += 1
        except ClipMindError as exc:
            answer = str(exc)
        except Exception:
            logger.exception("Unexpected error during RAG chat")
            answer = "An unexpected error occurred while answering. Check the terminal logs."

    st.session_state.chat_history.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    if result.get("id"):
        record_chat_message(result["id"], "assistant", answer, sources=sources)


def _compute_media_stats(result: dict) -> dict:
    transcript = str(result.get("transcript", ""))
    words = len(transcript.split())
    read_mins = max(1, round(words / 200)) if words else 0
    segments = result.get("segments") or []
    duration_sec = float(segments[-1].get("end", 0.0)) if segments else 0.0
    return {
        "words": words,
        "read_mins": read_mins,
        "segments": len(segments),
        "duration": format_timestamp(duration_sec) if duration_sec > 0 else None,
    }


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f'<div class="sb-brand">{BRAND_LOGO_MD}<span class="sb-brand-name">ClipMind</span></div>'
        '<div class="sb-tagline">Ask your videos anything</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section"><span>New analysis</span></div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Source type",
        options=["YouTube URL", "Upload file"],
        horizontal=True,
        label_visibility="collapsed",
    )

    youtube_url = ""
    uploaded_file = None
    if input_mode == "YouTube URL":
        youtube_url = st.text_input(
            "YouTube video URL",
            placeholder="Paste YouTube link...",
            label_visibility="collapsed",
        )
    else:
        upload_types = sorted(ext.lstrip(".") for ext in ALLOWED_MEDIA_EXTENSIONS)
        uploaded_file = st.file_uploader(
            "Upload media",
            type=upload_types,
            label_visibility="collapsed",
            help=f"Up to {get_max_file_size_mb()} MB / {get_max_media_minutes()} min",
        )

    language = "english"
    run_btn = st.button("Analyze video", type="primary", use_container_width=True)

    if not has_llm_api_key():
        needed = "GEMINI_API_KEY" if get_llm_provider() == "gemini" else "MISTRAL_API_KEY"
        st.warning(f"Add `{needed}` to `.env` to start.")

    max_q = get_max_chat_questions_per_session()
    rem_q = _remaining_questions()
    pct_left = int((rem_q / max(1, max_q)) * 100)
    st.markdown(
        f'<div class="quota-row"><span>Session chats</span><span>{rem_q} / {max_q} left</span></div>'
        f'<div class="quota-track"><div class="quota-fill" style="width:{pct_left}%"></div></div>',
        unsafe_allow_html=True,
    )

    st.divider()
    history_items = list_history()
    st.markdown(
        f'<div class="sb-section"><span>Library</span><span class="sb-count">{len(history_items)}</span></div>',
        unsafe_allow_html=True,
    )
    if history_items:
        active_id = st.session_state.result.get("id") if st.session_state.result else None
        for item in history_items[:8]:
            item_id = item["id"]
            title_short = item["title"] if len(item["title"]) <= 27 else item["title"][:25] + "..."
            prefix = "• " if item_id == active_id else ""
            c_open, c_del = st.columns([5.2, 0.9], gap="small", vertical_alignment="center")
            with c_open:
                if st.button(f"{prefix}{title_short}", key=f"hist_open_{item_id}", use_container_width=True):
                    _open_saved(item_id)
            with c_del:
                if st.button("x", key=f"hist_del_{item_id}", type="tertiary", help="Delete", use_container_width=True):
                    try:
                        delete_analysis(item_id)
                        if active_id == item_id:
                            st.session_state.result = None
                            st.session_state.chat_history = []
                            st.session_state.pipeline_steps = {}
                        st.rerun()
                    except Exception:
                        logger.exception("Unexpected error while deleting analysis")
                        st.error("Delete failed.")
    else:
        st.caption("Your analyzed videos will appear here.")

    st.divider()
    st.markdown('<div class="sb-section"><span>Pipeline</span></div>', unsafe_allow_html=True)
    status_box = st.empty()
    with status_box.container():
        _render_status(st.session_state.pipeline_steps)

# ── Top Bar ────────────────────────────────────────────────────────────────────
active_title = st.session_state.result["title"] if st.session_state.result else "Research desk"
llm_chip = (
    f'<span class="chip chip-live"><span class="chip-dot"></span>{get_llm_provider_label()}</span>'
    if has_llm_api_key()
    else '<span class="chip">No LLM key</span>'
)
st.markdown(
    f'<div class="topbar">'
    f'<div class="topbar-left">{BRAND_LOGO_SM}<span class="topbar-brand">ClipMind</span><span class="topbar-sep">/</span><span class="topbar-current">{_esc(active_title)}</span></div>'
    f'<div class="topbar-right">{llm_chip}<span class="chip">{get_max_media_minutes()}m max</span><span class="chip">{get_max_file_size_mb()}MB max</span></div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:
    if input_mode == "YouTube URL" and not youtube_url.strip():
        st.error("Please paste a YouTube video URL.")
    elif input_mode == "Upload file" and uploaded_file is None:
        st.error("Please upload an audio or video file.")
    else:
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {key: "pending" for key, _ in PIPELINE_STEPS}

        def on_step(step: str, state: str) -> None:
            st.session_state.pipeline_steps[step] = state
            with status_box.container():
                _render_status(st.session_state.pipeline_steps)

        try:
            with st.spinner("Processing media, transcribing speech, and building vector index..."):
                if input_mode == "YouTube URL":
                    st.session_state.result = analyze_media(
                        source=youtube_url.strip(),
                        language=language,
                        on_step=on_step,
                    )
                else:
                    with save_uploaded_media(uploaded_file.name, uploaded_file.getvalue()) as temp_path:
                        st.session_state.result = analyze_media(
                            source=temp_path,
                            language=language,
                            on_step=on_step,
                            display_source=uploaded_file.name,
                        )
            st.rerun()
        except ClipMindError as exc:
            for key, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(key) == "active":
                    st.session_state.pipeline_steps[key] = "pending"
            with status_box.container():
                _render_status(st.session_state.pipeline_steps)
            st.error(str(exc))
        except Exception:
            for key, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(key) == "active":
                    st.session_state.pipeline_steps[key] = "pending"
            with status_box.container():
                _render_status(st.session_state.pipeline_steps)
            logger.exception("Unexpected error during analysis pipeline")
            st.error("An unexpected error occurred. Check the terminal logs for details.")

# ── Main Workspace ─────────────────────────────────────────────────────────────
if st.session_state.result:
    result = st.session_state.result
    stats = _compute_media_stats(result)
    source_url = result.get("source") if result.get("source_type") == "youtube" else None
    vid = extract_youtube_video_id(source_url) if source_url else None
    saved_label = str(result.get("created_at", ""))[:10]

    thumb_html = (
        f'<img class="video-thumb" src="https://img.youtube.com/vi/{_esc(vid)}/mqdefault.jpg" alt="Video thumbnail" />'
        if vid
        else '<div class="video-thumb-placeholder">MEDIA FILE</div>'
    )

    meta_items = [
        f'<span><strong>{stats["words"]:,}</strong> words</span>',
        f'<span><strong>{stats["read_mins"]}m</strong> read</span>',
    ]
    if stats["duration"]:
        meta_items.append(f'<span><strong>{stats["duration"]}</strong> length</span>')
    if stats["segments"]:
        meta_items.append(f'<span><strong>{stats["segments"]}</strong> segments</span>')
    if saved_label:
        meta_items.append(f'<span>Saved {saved_label}</span>')
    if source_url:
        meta_items.append(f'<a href="{_esc(source_url)}" target="_blank" rel="noopener noreferrer">Open source</a>')

    st.markdown(
        '<div class="video-header">'
        + thumb_html
        + '<div class="video-meta-wrap">'
        + f'<div class="video-kicker">{"YouTube" if source_url else "Uploaded media"} &middot; Video brief</div>'
        + f'<h1 class="video-title">{_esc(result["title"])}</h1>'
        + f'<div class="stats-strip">{"".join(meta_items)}</div>'
        + '</div></div>',
        unsafe_allow_html=True,
    )

    t_left, t_mid, t_md, t_pdf = st.columns([4.6, 2.0, 1.2, 1.2], gap="small", vertical_alignment="center")
    with t_left:
        st.caption("Notes & transcript on the left · cited RAG chat on the right.")
    with t_mid:
        include_transcript = st.checkbox("Include transcript", value=True)
    with t_md:
        st.download_button(
            "Markdown",
            data=export_markdown(result, include_transcript=include_transcript),
            file_name=make_export_filename(result["title"], "md"),
            mime="text/markdown",
            use_container_width=True,
        )
    with t_pdf:
        st.download_button(
            "PDF",
            data=export_pdf(result, include_transcript=include_transcript),
            file_name=make_export_filename(result["title"], "pdf"),
            mime="application/pdf",
            use_container_width=True,
        )

    st.write("")

    left_pane, right_pane = st.columns([1.32, 1], gap="large")
    with left_pane:
        with st.container(border=True):
            tab_sum, tab_act, tab_dec, tab_q, tab_tr = st.tabs(
                ["Summary", "Actions", "Decisions", "Questions", "Transcript"]
            )
            with tab_sum:
                with st.container(height=450, border=False):
                    st.markdown('<div class="note-body">', unsafe_allow_html=True)
                    st.markdown(result["summary"])
                    st.markdown("</div>", unsafe_allow_html=True)
            with tab_act:
                with st.container(height=450, border=False):
                    st.markdown('<div class="note-body">', unsafe_allow_html=True)
                    st.markdown(result["action_items"])
                    st.markdown("</div>", unsafe_allow_html=True)
            with tab_dec:
                with st.container(height=450, border=False):
                    st.markdown('<div class="note-body">', unsafe_allow_html=True)
                    st.markdown(result["key_decisions"])
                    st.markdown("</div>", unsafe_allow_html=True)
            with tab_q:
                with st.container(height=450, border=False):
                    st.markdown('<div class="note-body">', unsafe_allow_html=True)
                    st.markdown(result["open_questions"])
                    st.markdown("</div>", unsafe_allow_html=True)
            with tab_tr:
                search_q = st.text_input(
                    "Search transcript",
                    placeholder="Filter by keyword or timestamp (e.g. 02:15)...",
                    label_visibility="collapsed",
                )
                _render_transcript_rows(result, search_q)

    with right_pane:
        with st.container(border=True):
            p_head_l, p_head_r = st.columns([3, 1.2], vertical_alignment="center")
            with p_head_l:
                st.markdown(
                    '<div class="pane-title">Ask ClipMind</div>'
                    '<div class="pane-sub">Answers grounded in transcript</div>',
                    unsafe_allow_html=True,
                )
            with p_head_r:
                if st.session_state.chat_history:
                    if st.button("Clear", key="clear_chat_btn", use_container_width=True):
                        st.session_state.chat_history = []
                        if result.get("id"):
                            clear_analysis_chat(result["id"])
                        st.rerun()

            st.divider()

            chat_scroll = st.container(height=365, border=False)
            with chat_scroll:
                if not st.session_state.chat_history:
                    st.caption("Ask anything about this video, or start with a prompt:")
                    for s in STARTER_QUESTIONS:
                        if st.button(s, key=f"starter_{s}", use_container_width=True, disabled=_remaining_questions() == 0):
                            _handle_question(result, s)
                            st.rerun()
                else:
                    for message in st.session_state.chat_history:
                        with st.chat_message(message["role"]):
                            st.markdown(message["content"])
                            if message["role"] == "assistant":
                                _render_sources(message.get("sources", []))

            max_chars = get_max_chat_question_chars()
            question = st.chat_input(
                "Ask a question...",
                max_chars=max_chars,
                disabled=_remaining_questions() == 0,
            )
            if _remaining_questions() == 0:
                st.caption("Session chat limit reached. Refresh to reset.")
            if question:
                _handle_question(result, question)
                st.rerun()

else:
    # ── Distinct Asymmetric Editorial Split Landing (Cinema Research Desk) ────
    hero_left, hero_right = st.columns([1.22, 1], gap="large", vertical_alignment="center")

    with hero_left:
        saved_count = len(history_items)
        st.markdown(
            '<div class="hero-kicker"><span class="hero-kicker-bar"></span>Transcript &middot; Notes &middot; Deep-linked citations</div>'
            '<h1 class="hero-headline">Stop <span class="hero-serif">scrubbing</span> through hours of video.</h1>'
            '<p class="hero-copy">Drop a YouTube link or recording on the left. ClipMind pulls out the signal &mdash; summary, decisions, action items, and a chat where every answer jumps straight to the exact second it was said.</p>'
            f'<div class="hero-meta"><span><strong>{saved_count}</strong> saved session{"s" if saved_count != 1 else ""}</span><span><strong>Whisper</strong> local STT</span><span><strong>Chroma</strong> per-video index</span></div>',
            unsafe_allow_html=True,
        )

    with hero_right:
        bars_html = "".join(
            f'<span class="wb{" wb-hi" if 10 <= i <= 16 else ""}" style="height:{h}%"></span>'
            for i, h in enumerate(WAVE_HEIGHTS)
        )
        st.markdown(
            '<div class="desk-card">'
            '<div class="desk-top"><span>INDEX / PLAYHEAD PREVIEW</span><span class="desk-live"><span class="desk-dot"></span>CITED</span></div>'
            f'<div class="wave-wrap"><div class="wave-bars">{bars_html}</div><div class="wave-axis"><span>00:00</span><span>11:20</span><span>22:55</span><span>34:00</span></div></div>'
            '<div class="desk-row"><span class="desk-tc">Q</span><div class="desk-txt"><b>What did they decide to ship first?</b></div></div>'
            '<div class="desk-row"><span class="desk-tc">11:20</span><div class="desk-txt">Matched segment retrieved from Chroma and linked directly to the timestamped YouTube moment.</div></div>'
            '<div class="desk-row"><span class="desk-tc">OUT</span><div class="desk-txt">Brief exports cleanly as <b>Markdown</b> or <b>PDF</b> &mdash; saved locally in SQLite so you never reprocess twice.</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Real interactive Recent Sessions shelf (zero fake data!)
    if history_items:
        st.markdown(
            f'<div class="shelf-head"><span class="shelf-title">Recent sessions</span><span class="shelf-sub">{len(history_items)} stored locally &middot; reopen without reprocessing</span></div>',
            unsafe_allow_html=True,
        )
        recent = history_items[:3]
        cols = st.columns(len(recent), gap="medium")
        for col, item in zip(cols, recent):
            with col:
                with st.container(border=True):
                    vid = extract_youtube_video_id(item.get("source")) if item.get("source_type") == "youtube" else None
                    if vid:
                        st.markdown(
                            f'<img class="session-thumb" src="https://img.youtube.com/vi/{_esc(vid)}/hqdefault.jpg" alt="Thumbnail" style="width:100%;max-width:100%;object-fit:cover;" />',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown('<div class="session-thumb-empty">AUDIO / VIDEO</div>', unsafe_allow_html=True)
                    src_tag = "YouTube" if item.get("source_type") == "youtube" else "Upload"
                    date_str = str(item.get("created_at", ""))[:10]
                    st.markdown(f'<div class="session-meta">{src_tag} &middot; {date_str}</div>', unsafe_allow_html=True)
                    title_label = item["title"] if len(item["title"]) <= 34 else item["title"][:32] + "..."
                    if st.button(title_label, key=f"shelf_{item['id']}", use_container_width=True):
                        _open_saved(item["id"])
