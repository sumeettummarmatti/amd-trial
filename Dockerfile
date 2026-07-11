# AMD Hackathon — Track 2: Video Captioning Agent
# Target platform: linux/amd64 (required by judging VM)
FROM --platform=linux/amd64 python:3.11-slim

# ── System dependencies ────────────────────────────────────────────────────────
# ffmpeg  : frame extraction + duration probe via ffprobe
# libgl1  : needed by some opencv builds (headless avoids this, but be safe)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ── Working directory ──────────────────────────────────────────────────────────
WORKDIR /app

# ── Python dependencies ────────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY agent.py .

# NOTE: .env is intentionally NOT copied here.
# Pass credentials at runtime via:  docker run -e VLM_API_KEY=fw_... ...
# For local dev convenience you can still bind-mount it:
#   docker run -v $(pwd)/.env:/app/.env ...

# ── I/O mount-points expected by the evaluation harness ───────────────────────
RUN mkdir -p /input /output

# ── Credentials (baked in per hackathon requirement) ───────────────────────────
# Judges run the container with no -e flags; credentials must live inside.
# Can still be overridden at runtime: docker run -e VLM_API_KEY=other_key ...
ENV VLM_API_KEY=fw_4PNz49oP4VXuBE7LWzETu9
ENV GROQ_API_KEY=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

# ── Entrypoint ─────────────────────────────────────────────────────────────────
ENTRYPOINT ["python3", "/app/agent.py"]
