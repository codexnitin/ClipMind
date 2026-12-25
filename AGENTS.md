# ClipSage — Project Instructions (AGENTS.md)

## Overview
- **Project Name:** ClipSage
- **Tagline:** Ask your videos anything
- **Goal:** A user adds a YouTube link or media file and gets a title, summary, action items, key decisions, open questions, a transcript, and a RAG chat about the video.

## Fixed Stack
- Python (3.12 recommended for `pydub`, `torch`, `chromadb`, and `openai-whisper` compatibility)
- Streamlit
- `yt-dlp`, FFmpeg, `pydub`
- OpenAI Whisper (local) for English transcription
- Sarvam AI (`POST https://api.sarvam.ai/speech-to-text`, `model="saaras:v4"`, `mode="translate"`) for Hindi/Hinglish
- LangChain (LCEL) + pluggable LLM: Google Gemini free tier (`gemini-3.5-flash-lite`) or Mistral (`mistral-small-latest`)
- HuggingFace `all-MiniLM-L6-v2` embeddings via `langchain-huggingface`
- Chroma via `langchain-chroma`

## Conventions & Rules
- Keep API keys strictly in `.env`; never print, hardcode, or commit them.
- Check current official documentation before using or changing a library/API.
- Keep code simple, modular, and easy to explain in an interview.
- Protect public deployments against unbounded API credit usage.
- Finish and test one phase at a time, then wait for user approval before starting the next.
- Report honestly what was tested and what could not be verified live.
- Sole contributor on this repository: the repository owner. Do not add external git histories or co-author trailers.

## Phase Roadmap
1. Virtual environment, run app, fix baseline errors.
2. Reliability: validation, size/length limits, clear errors, retries, logging, temp cleanup.
3. History: SQLite metadata + per-video Chroma collections to reopen/delete without reprocessing.
4. Timestamps: preserve segment start times, cite them in chat answers, link YouTube moments.
5. Export: download notes as Markdown and PDF.
6. Quality: pytest suite with mocked APIs, small RAG retrieval eval set, GitHub Actions CI.
7. Release: Dockerfile with FFmpeg, deployment guide, polished README with diagram & screenshots.
