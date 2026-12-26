# ClipMind

**Ask your videos anything.**

ClipMind is an end-to-end RAG video intelligence app. Paste a YouTube link or upload an audio/video file to get a **title**, **summary**, **action items**, **key decisions**, **open questions**, a **timestamped transcript**, **Markdown/PDF export**, **saved SQLite + Chroma history**, and a **cited RAG chat** that links straight to YouTube moments.

![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue)
![Python](https://img.shields.io/badge/Python-3.12-3776AB)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)

**Live Demo:** [clipmind-ai.streamlit.app](https://clipmind-ai.streamlit.app/)

---

## Architecture

```mermaid
flowchart LR
    U["User (YouTube URL or Media File)"] --> V["Validation & Limits<br/>(URL, size, duration, temp dir)"]
    V --> A["Audio Processor<br/>(yt-dlp + FFmpeg + pydub 16kHz WAV)"]
    A --> T{"Language"}
    T -- "English" --> W["Local OpenAI Whisper<br/>(segment timestamps)"]
    T -- "Hindi / Hinglish" --> S["Sarvam AI saaras:v4<br/>(25s slices, mode=translate)"]
    W --> TS["Timestamped Transcript & Segments"]
    S --> TS
    TS --> LLM["Mistral (mistral-small-latest)<br/>Title · Summary · Action Items · Decisions · Questions"]
    TS --> CH["Segment-Aware Chunker<br/>(all-MiniLM-L6-v2)"]
    CH --> DB["Per-Video Chroma Collection<br/>(clipmind_&lt;id&gt;)"]
    LLM --> SQL["SQLite History<br/>(notes, segments, chat logs)"]
    DB --> RAG["LCEL RAG Chat<br/>(single retrieval + cited sources)"]
    SQL --> UI["Streamlit UI<br/>History · Chat · YouTube Links · MD/PDF Export"]
    RAG --> UI
```

---

## Features

- **3-tier YouTube ingestion (works on cloud & mobile):** Tries local `yt-dlp` + Whisper first; if cloud IPs hit YouTube `HTTP 403`, automatically falls back to **official Google Gemini native YouTube URL video understanding** (no captions or audio download needed), then `youtube-transcript-api` captions (any language/auto-generated).
- **Multilingual transcription:** Local **OpenAI Whisper** for English; **Sarvam AI** (`POST https://api.sarvam.ai/speech-to-text`, `model="saaras:v4"`, `mode="translate"`) for Hindi/Hinglish.
- **Structured notes:** Title, map-reduce summary, action items (owner + deadline), key decisions, and open questions via **LangChain (LCEL)** with a pluggable LLM (**Google Gemini free tier** `gemini-3.5-flash-lite` or **Mistral** `mistral-small-latest`).
- **Timestamped RAG chat:** Segment-aware chunking preserves exact start/end times in Chroma metadata. Every answer cites retrieved excerpts and generates clickable `t=...s` links for YouTube videos.
- **Persistent history:** SQLite metadata + isolated per-video Chroma collections (`clipmind_<id>`). Reopen saved videos and past chats without reprocessing, or delete them cleanly (dropping Chroma collections without loading the embedding model).
- **Export:** Download notes (with or without timestamped transcript) as **Markdown** or **PDF** (`fpdf2`, generated in memory).
- **Reliability & cost controls:** Input validation, pre-download duration checks, file size/length limits, session chat limits, retries with exponential backoff + jitter (`tenacity`) on transient `429`/`5xx`/timeout errors, structured logging, and guaranteed temp-file cleanup.

---

## Screenshots

> Add real screenshots captured from your live run with API keys in `docs/screenshots/` (see [docs/screenshots/README.md](docs/screenshots/README.md)). No mock/fabricated screenshots are committed.

- `docs/screenshots/home.png` — Input sidebar, limits, and History
- `docs/screenshots/analysis.png` — Notes dashboard and Markdown/PDF export buttons
- `docs/screenshots/chat-sources.png` — RAG chat with cited YouTube timestamp sources

---

## Quick Start

### Option 1: Docker Compose (recommended)

```bash
cp .env.example .env
# Add MISTRAL_API_KEY (and SARVAM_API_KEY for Hindi/Hinglish) to .env
docker compose up --build
```

Open `http://localhost:8501`. For public hosting and cost-protection steps, see [DEPLOYMENT.md](DEPLOYMENT.md).

### Option 2: Local Python 3.12

1. Install **FFmpeg** and confirm it is on your `PATH`:
   ```bash
   ffmpeg -version
   ```
   *(On Windows: `winget install Gyan.FFmpeg`)*

2. Create a **Python 3.12** virtual environment and install dependencies:
   ```bash
   uv venv --python 3.12 .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   uv pip install -r requirements-dev.txt
   ```

3. Configure environment variables:
   ```bash
   copy .env.example .env   # macOS/Linux: cp .env.example .env
   ```

4. Run the Streamlit app (or CLI):
   ```bash
   python -m streamlit run app.py
   # Or CLI:
   python main.py
   ```
   *(Using `python -m streamlit` works even on Windows machines where Application Control blocks generated `.exe` wrappers.)*

---

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | `auto` | `gemini`, `mistral`, or `auto` (prefers Gemini if key is set) |
| `GEMINI_API_KEY` | *(recommended free)* | Google AI Studio API key (`GOOGLE_API_KEY` also accepted) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `MISTRAL_API_KEY` | *(optional)* | Mistral API key (requires paid API budget) |
| `SARVAM_API_KEY` | *(optional)* | Required only for Hindi / Hinglish transcription |
| `WHISPER_MODEL` | `small` | Local Whisper model size (`tiny`, `base`, `small`, etc.) |
| `SARVAM_STT_MODEL` | `saaras:v4` | Sarvam AI speech-to-text model |
| `MISTRAL_MODEL` | `mistral-small-latest` | Mistral chat model alias |
| `MAX_MEDIA_MINUTES` | `60` | Maximum video/audio duration allowed |
| `MAX_FILE_SIZE_MB` | `200` | Maximum local/uploaded file size |
| `MAX_CHAT_QUESTION_CHARS` | `500` | Max characters per chat question |
| `MAX_CHAT_QUESTIONS_PER_SESSION` | `30` | Max chat questions per browser session |
| `API_MAX_RETRIES` | `3` | Retry attempts for transient API failures |
| `API_TIMEOUT_SECONDS` | `60` | Mistral request timeout |
| `DB_PATH` | `data/clipmind.db` | SQLite history database path |
| `CHROMA_DIR` | `vector_db` | Persistent Chroma storage directory |
| `LOG_LEVEL` | `INFO` | Application log level |

---

## Testing & RAG Evaluation

```bash
# Run unit tests (all external APIs mocked — zero API credits spent)
python -m pytest

# Validate retrieval eval dataset offline
python eval/eval_retrieval.py --check-dataset

# Measure real Hit@1, Hit@3, Hit@4, and MRR (runs automatically in GitHub Actions CI)
python eval/eval_retrieval.py
```

*Note:* `eval/retrieval_eval_set.json` is a small synthetic 5-minute engineering sync (6 segments → 5 chunks, 6 factual questions). Verified inside the Linux Docker image (`clipmind:local`) with `sentence-transformers/all-MiniLM-L6-v2` + Chroma:

- **Hit@1:** `6/6 (1.000)` · **Hit@3:** `6/6 (1.000)` · **Hit@4:** `6/6 (1.000)` · **MRR:** `1.000`

Because this is a small synthetic 5-chunk smoke evaluation, it confirms the retrieval pipeline works end-to-end — it is **not** a benchmark for long, noisy real-world videos.

---

## Project Structure

```text
app.py                  # Streamlit UI (inputs, history, notes, export, cited chat)
engine.py               # Pipeline facade (analyze, reopen, delete, chat helpers)
main.py                 # CLI runner
core/
  config.py             # Lazy env-based limits & retry config
  errors.py             # ClipMindError hierarchy
  logging_config.py     # Idempotent structured logging (never logs secrets)
  timestamps.py         # Formatting, YouTube deep links, segment-aware chunking
  transcriber.py        # Whisper & Sarvam AI saaras:v4 (retries + timestamps)
  summarizer.py         # Mistral LCEL title, map-reduce summary, invoke_llm helper
  extractor.py          # Action items, key decisions, open questions
  vector_store.py       # Isolated per-video Chroma collections + all-MiniLM-L6-v2
  rag_engine.py         # Single-retrieval LCEL RAG chain returning sources
  history_store.py      # SQLite persistence + Phase 3->4 migration + chat logs
  exporter.py           # In-memory Markdown and PDF (fpdf2) export
utils/
  audio_processor.py    # Validation, yt-dlp probe/download, FFmpeg WAV, temp cleanup
tests/                  # Pytest suite (48 mocked unit tests)
eval/                   # Synthetic RAG retrieval eval set & Hit@k/MRR script
.github/workflows/ci.yml # GitHub Actions CI (Python 3.12, FFmpeg, pytest, eval)
Dockerfile              # Python 3.12-slim + FFmpeg non-root container
docker-compose.yml      # Local persistent deployment
DEPLOYMENT.md           # Hosting & API credit-protection guide
```

---

## Key Design Choices

1. **SQLite + isolated per-video Chroma collections:** SQLite stores structured metadata, notes, segments, and chat logs; Chroma stores embeddings in `clipmind_<id>` collections so videos never bleed into one another. Deleting a video drops its Chroma collection via `chromadb.PersistentClient` without loading the embedding model.
2. **Whisper + Sarvam AI (`saaras:v4`, `mode="translate"`):** Keeps English transcription free and local via Whisper while using Sarvam's current unified endpoint (25s slicing) to handle Hindi/Hinglish code-mixing directly into English for downstream RAG and summarization.
3. **Segment-aware chunking:** Grouping Whisper/Sarvam segments *before* indexing preserves exact start/end timestamps in Chroma metadata, avoiding brittle regex matching later.
4. **Single-retrieval RAG citations:** `ClipMindRAGChain.invoke_with_sources()` retrieves top-`k` chunks once, passes `[MM:SS]`-prefixed excerpts to Mistral, and returns deduplicated, chronologically sorted source links.
5. **In-memory `fpdf2` export:** Pure Python, zero temporary files on disk, with Latin-1 sanitization so emojis or smart quotes never crash PDF generation.
6. **Fail-fast + targeted retries:** Missing API keys, invalid URLs, livestreams, and over-limit videos fail *before* downloading or transcribing. Transient `429`/`5xx`/timeouts retry with exponential backoff + jitter; `401`/`403` auth errors fail immediately without leaking keys.

---

## Known Limitations

- **CPU transcription speed:** Local Whisper `small` runs slowly on CPU-only machines; consider `WHISPER_MODEL=base` or `tiny` on small servers.
- **Sarvam synchronous endpoint limit:** Audio is sliced into 25-second pieces (under the 30s REST limit), so cross-boundary sentences can split slightly and diarization is not enabled.
- **PDF font coverage:** Built-in `Helvetica` only supports Latin-1; non-Latin scripts (e.g., Devanagari) and emojis are replaced with `?`. Full Unicode rendering requires bundling a TTF font.
- **Demo credit protection:** Streamlit session limits reset on browser refresh — public deployments must add edge auth/rate limiting and provider spend caps (see [DEPLOYMENT.md](DEPLOYMENT.md)).
- **YouTube availability:** Age-restricted, private, live, or bot-challenged videos may fail during `yt-dlp` extraction.
- **Windows Smart App Control:** Some strict Windows Application Control policies block compiled `.pyd`/`.exe` files such as `streamlit.exe` or `scikit-learn`'s `_vector_sentinel` (used by `sentence-transformers`). Use `python -m streamlit run app.py` or run inside Docker / Linux.

---

## Development Roadmap

- [x] Phase 1: Virtual environment, runnable app, and baseline error fixes
- [x] Phase 2: Reliability (validation, limits, retries, logging, temp cleanup)
- [x] Phase 3: History (SQLite + isolated per-video Chroma collections)
- [x] Phase 4: Timestamps & clickable YouTube source links
- [x] Phase 5: Markdown & PDF export
- [x] Phase 6: Automated tests, RAG retrieval evaluation & GitHub Actions CI
- [x] Phase 7: Dockerfile, deployment guide & portfolio README
