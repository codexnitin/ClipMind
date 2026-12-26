FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANONYMIZED_TELEMETRY=False \
    HF_HOME=/home/clipmind/.cache/huggingface \
    DB_PATH=/app/data/clipmind.db \
    CHROMA_DIR=/app/vector_db

# System dependencies: FFmpeg (for yt-dlp, pydub, Whisper), curl (healthcheck), and Deno (yt-dlp YouTube JS runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    unzip \
    ca-certificates \
    && curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh \
    && rm -rf /var/lib/apt/lists/*

# Run as a non-root user
RUN useradd --create-home --shell /bin/bash clipmind

WORKDIR /app

# Install CPU-only PyTorch first so Linux images skip multi-GB CUDA wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=clipmind:clipmind . .

# Create persistent storage directories owned by the app user
RUN mkdir -p /app/data /app/vector_db /home/clipmind/.cache/huggingface /home/clipmind/.cache/whisper && \
    chown -R clipmind:clipmind /app/data /app/vector_db /home/clipmind/.cache

USER clipmind

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
