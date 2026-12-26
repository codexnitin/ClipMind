# ClipMind — Deployment Guide

This guide covers running **ClipMind** in Docker locally and deploying it safely to a public host.

---

## 1. Local Docker (Recommended)

1. Copy `.env.example` to `.env` and add your keys:
   ```bash
   cp .env.example .env
   ```
2. Build and start the container:
   ```bash
   docker compose up --build
   ```
3. Open `http://localhost:8501`.
   - SQLite history persists in `./data/clipmind.db`.
   - Chroma vector collections persist in `./vector_db/`.
   - Temporary audio files are created inside `/tmp` and deleted after each run.

To run tests or the live RAG retrieval evaluation **inside** the container (especially useful on Windows machines where Smart App Control blocks `scikit-learn` DLLs):

```bash
docker compose run --rm clipmind sh -c "pip install --no-cache-dir pytest && python -m pytest && python eval/eval_retrieval.py"
```

---

## 2. Hosting Options

### Option A: Hugging Face Spaces (Docker)
1. Create a new Space and choose **Docker** as the SDK.
2. Push this repository (making sure `.env` is **not** committed).
3. In **Settings → Variables and secrets**, add:
   - Secrets: `MISTRAL_API_KEY`, `SARVAM_API_KEY`
   - Variables (tight demo limits): `MAX_MEDIA_MINUTES=15`, `MAX_FILE_SIZE_MB=50`, `MAX_CHAT_QUESTIONS_PER_SESSION=15`
4. Set `app_port: 8501` in the Space `README.md` YAML frontmatter (Hugging Face Spaces also accepts `PORT=8501` / port `7860` depending on your Space template).
5. Note: Free Spaces use ephemeral disks unless persistent storage is enabled, so History resets on container restarts.

### Option B: Render / Railway / Fly.io (Docker)
1. Connect your GitHub repository and select the root `Dockerfile`.
2. Add the same environment variables (`MISTRAL_API_KEY`, `SARVAM_API_KEY`, and tight `MAX_*` limits).
3. Mount a persistent disk at `/app/data` and `/app/vector_db` if you want History to survive redeploys.
4. Set the health check path to `/_stcore/health` on port `8501`.
5. Choose a plan with at least **2 GB RAM** (Whisper `small` + `all-MiniLM-L6-v2` + PyTorch CPU need headroom). Use `WHISPER_MODEL=base` or `tiny` on memory-constrained instances.

---

## 3. Protecting Public Demos From Unbounded API Credit Usage

Before sharing a public URL:

1. **Set hard monthly spend caps** directly in your **Mistral** and **Sarvam AI** dashboards.
2. **Lower app-level limits** in environment variables:
   ```env
   MAX_MEDIA_MINUTES=15
   MAX_FILE_SIZE_MB=50
   MAX_CHAT_QUESTION_CHARS=400
   MAX_CHAT_QUESTIONS_PER_SESSION=15
   API_MAX_RETRIES=2
   ```
3. **Add access control** at the edge (e.g., Cloudflare Access, basic auth, or a reverse proxy) — Streamlit session-state limits alone reset when a user refreshes the browser.
4. **Add IP-based rate limiting** in front of the app (Nginx `limit_req`, Cloudflare rate limits, or platform WAF).
5. **Prefer BYOK (Bring Your Own Key)** for public demos if you do not want visitors spending your personal credits.
6. **Never commit `.env`** — verify with `git status` before pushing.
