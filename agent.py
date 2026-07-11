#!/usr/bin/env python3
# AMD Hackathon — Track 2: Video Captioning Agent
# Reads  /input/tasks.json   (or ./input/tasks.json for local dev)
# Writes /output/results.json

MAX_WORKERS = 3  # parallel tasks

import os
import sys
import json
import time
import io
import base64
import tempfile
import requests
import re
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import imagehash

# ── Model defaults ─────────────────────────────────────────────────────────────
DEFAULT_VLM_MODEL      = "accounts/fireworks/models/minimax-m3"          # VLM: grounding + captioning
DEFAULT_FALLBACK_MODEL = "accounts/fireworks/models/qwen3p7-plus"         # fallback
GROQ_WHISPER_MODEL     = "whisper-large-v3"
GROQ_BASE_URL          = "https://api.groq.com/openai/v1"
FIREWORKS_BASE_URL     = "https://api.fireworks.ai/inference/v1/chat/completions"

IMAGE_MAX_SIDE     = 512
JPEG_QUALITY       = 85
REQUEST_TIMEOUT_S  = 90
SCORE_THRESHOLD    = 0.6

# ── Prompts ────────────────────────────────────────────────────────────────────

GROUNDING_PROMPT = """\
You are a factual visual grounding system. You will be shown a sequence of keyframes \
sampled from a short video clip, in chronological order.

Describe ONLY what is visually observable. Do not speculate, do not add humor, \
do not add opinion, do not infer anything not directly visible in the frames.

Respond with ONLY a single valid JSON object, no markdown fences, no extra text, \
matching exactly this schema:

{
  "setting": "<string: where this takes place>",
  "subjects": ["<string: each distinct subject/person/animal/object of note>"],
  "key_actions": ["<string: each distinct observable action>"],
  "on_screen_text": ["<string: any visible text, or empty list if none>"],
  "mood_cues": ["<string: observable visual mood cues, e.g. lighting, color, pace>"],
  "jokeability": "<one of exactly: low, medium, high>",
  "timeline": [{"t": <float seconds, use frame index as proxy>, "event": "<string>"}]
}

For "jokeability": rate how appropriate lighthearted humor would be:
- "low": genuinely emotional, serious, or high-stakes content (grief, danger, hardship). \
Do NOT default to "low" just because a scene is quiet or calm.
- "medium": ordinary, functional, observational content with no strong emotion \
(routine commuting, working, walking, typical weather).
- "high": visible physical comedy, unexpected mishap, absurd contrast, or inherently \
silly framing — e.g. an animal stumbling, someone tripping, a comedic near-miss, \
an odd visual juxtaposition.

Respond with the JSON object only.
"""

def build_caption_prompt(description: str, transcript: str, jokeability: str,
                          focus_styles: list = None) -> str:
    transcript_section = ""
    if transcript and transcript.strip():
        transcript_section = f"""
Audio transcript from the clip (may include dialogue, ambient sounds):
\"{transcript.strip()}\"
"""

    focus_note = ""
    if focus_styles:
        focus_note = f"\nNote: Pay EXTRA attention to getting these styles right: {', '.join(focus_styles)}.\n"

    jokeability_note = ""
    if jokeability == "high":
        jokeability_note = "\nNote: This clip has HIGH jokeability — lean into the humor for sarcastic and humorous styles.\n"
    elif jokeability == "low":
        jokeability_note = "\nNote: This clip has LOW jokeability — keep sarcasm subtle, don't trivialize serious content.\n"

    return f"""You are writing video captions for a short clip. You have been given:
1. A structured scene description (from a visual analysis of keyframes).
2. Audio transcript (if available).

Scene description:
{description}
{transcript_section}{jokeability_note}{focus_note}
Generate ONE caption for EACH of these 4 styles, grounded in the SPECIFIC scene above:

1. formal — {CAPTION_STYLE_RULES['formal']['goal']}
    Constraints:
    - {CAPTION_STYLE_RULES['formal']['constraints'][0]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][1]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][2]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][3]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][4]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][5]}
    - {CAPTION_STYLE_RULES['formal']['constraints'][6]}

2. sarcastic — {CAPTION_STYLE_RULES['sarcastic']['goal']}
    Constraints:
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][0]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][1]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][2]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][3]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][4]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][5]}
    - {CAPTION_STYLE_RULES['sarcastic']['constraints'][6]}

3. humorous_tech — {CAPTION_STYLE_RULES['humorous_tech']['goal']}
    Constraints:
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][0]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][1]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][2]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][3]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][4]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][5]}
    - {CAPTION_STYLE_RULES['humorous_tech']['constraints'][6]}

4. humorous_non_tech — {CAPTION_STYLE_RULES['humorous_non_tech']['goal']}
    Constraints:
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][0]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][1]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][2]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][3]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][4]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][5]}
    - {CAPTION_STYLE_RULES['humorous_non_tech']['constraints'][6]}

STRICT RULES:
- The formal caption is the only style allowed to describe the complete visible scene.
- The other three styles must select one real detail from the scene descriptor and turn it into one concise observation or joke.
- Formal should aim for about 25 words and may be a little longer if needed for factual completeness.
- Sarcastic, humorous_tech, and humorous_non_tech must stay at or below 18 words.
- One sentence per caption.
- Each caption must reference the specific content of THIS clip. Do NOT restate the example text above.
- Never mention computer vision, AI, models, detection, or uncertainty.
- Output ONLY valid JSON, nothing else. No markdown fences, no explanation, no reasoning.
- JSON must exactly match this structure:
{{"formal": "...", "sarcastic": "...", "humorous_tech": "...", "humorous_non_tech": "..."}}
"""

EVAL_PROMPT_TEMPLATE = """\
You are an evaluator judging video captions against the video content shown in keyframes.

For EACH of the 4 captions below, score it on two dimensions (0.0 to 1.0):
1. accuracy: how faithfully the caption reflects what is actually shown in the video frames.
2. style_match: how well the caption matches its intended tone.
   - formal: professional, objective, factual (no jokes)
   - sarcastic: dry, ironic, lightly mocking
   - humorous_tech: funny with technology/programming references
   - humorous_non_tech: funny everyday humour, NO technical jargon

Captions to evaluate:
formal: "{formal}"
sarcastic: "{sarcastic}"
humorous_tech: "{humorous_tech}"
humorous_non_tech: "{humorous_non_tech}"

STRICT RULES:
- Output ONLY valid JSON, nothing else. No explanation, no preamble.
- JSON must exactly match this structure:
{{"formal": {{"accuracy": 0.0, "style_match": 0.0}}, "sarcastic": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_tech": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_non_tech": {{"accuracy": 0.0, "style_match": 0.0}}}}
- Scores must be floats between 0.0 and 1.0.
"""

REQUIRED_FIELDS = ["setting", "subjects", "key_actions", "on_screen_text", "mood_cues", "jokeability", "timeline"]

CAPTION_STYLE_RULES = {
    "formal": {
        "goal": "Use the scene descriptor as the factual source and rewrite it into a clear, professional, objective caption.",
        "constraints": [
            "Accurately describe the visible scene.",
            "Preserve important subjects, actions, objects, and setting from the scene descriptor.",
            "Professional and objective tone.",
            "No humor or sarcasm.",
            "Do not hallucinate details that are not supported by the scene descriptor.",
            "Target approximately 25 words.",
            "It can slightly exceed 25 words when necessary to preserve important scene details. Do not aggressively truncate the caption and lose factual information.",
        ],
    },
    "sarcastic": {
        "goal": "Select one clearly supported subject, action, object, or situation from the scene descriptor and make one concise sarcastic observation about it.",
        "constraints": [
            "Maximum 18 words.",
            "One short, sharp sarcastic observation.",
            "Must remain grounded in the actual scene descriptor.",
            "Do not invent people, objects, actions, locations, or events.",
            "Do not restate the full scene.",
            "Avoid long setups or explanations.",
            "Sarcasm should feel natural and human, not overly dramatic or demeaning.",
        ],
    },
    "humorous_tech": {
        "goal": "Select one clearly supported subject, action, object, or situation from the scene descriptor and make one concise technology, programming, software, AI, debugging, deployment, networking, or computing joke about it.",
        "constraints": [
            "Maximum 18 words.",
            "One concise tech joke or analogy.",
            "Tie the joke to a subject, action, object, or situation actually present in the scene descriptor.",
            "Do not summarize the entire scene.",
            "Do not invent unsupported visual details.",
            "Avoid long technical explanations.",
            "The caption should feel like a short human-written tech joke.",
        ],
    },
    "humorous_non_tech": {
        "goal": "Select one clearly supported subject, action, object, or situation from the scene descriptor and make one concise everyday humorous observation about it.",
        "constraints": [
            "Maximum 18 words.",
            "One short humorous observation or punchline.",
            "Must be grounded in the actual scene.",
            "Do not summarize the entire scene.",
            "Do not use programming, AI, software, debugging, deployment, or other technical humor.",
            "Do not invent unsupported details.",
            "Humor should feel natural, relatable, and human-written.",
        ],
    },
}

SHORT_CAPTION_STYLES = {"sarcastic", "humorous_tech", "humorous_non_tech"}
SHORT_CAPTION_MAX_WORDS = 18


# ── Utilities ──────────────────────────────────────────────────────────────────

def load_env():
    for env_candidate in [Path("/app/.env"), Path(".env")]:
        if env_candidate.exists():
            print(f"Loading env from {env_candidate}...")
            for line in env_candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
            break


def get_video_duration(video_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(result.stdout.strip())
    except Exception as e:
        print(f"[Warning] ffprobe failed: {e}. Defaulting to 60.0s.")
        return 60.0


def download_clip(video_url: str, dest: Path) -> Path:
    print(f"  Downloading {video_url}...")
    with requests.get(video_url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    return dest


def extract_keyframes(video_path: str, out_dir: Path, num_frames: int = 6) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = get_video_duration(video_path)
    frame_paths = []

    # Evenly spaced with 5% buffer at start/end (avoids black frames)
    buffer = duration * 0.05
    usable = duration - (2 * buffer)

    for i in range(num_frames):
        ts = buffer + (usable * i / max(num_frames - 1, 1))
        out_path = out_dir / f"frame_{i:02d}.jpg"
        cmd = [
            "ffmpeg", "-y", "-ss", str(ts), "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2", "-vf", f"scale={IMAGE_MAX_SIDE}:-1",
            str(out_path)
        ]
        subprocess.run(cmd, capture_output=True)
        if out_path.exists():
            frame_paths.append(str(out_path))

    return frame_paths


def extract_audio(video_path: str, out_dir: Path) -> str:
    """Extract audio as 16kHz mono WAV for Whisper transcription."""
    audio_path = out_dir / "audio.wav"
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(audio_path)
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not audio_path.exists():
        return ""
    return str(audio_path)


def transcribe_audio(audio_path: str, groq_key: str) -> str:
    """Transcribe audio using Groq Whisper. Returns empty string on failure."""
    if not audio_path or not os.path.exists(audio_path) or not groq_key:
        return ""
    try:
        with open(audio_path, "rb") as f:
            resp = requests.post(
                f"{GROQ_BASE_URL}/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                files={"file": ("audio.wav", f, "audio/wav")},
                data={"model": GROQ_WHISPER_MODEL},
                timeout=60,
            )
        if resp.status_code != 200:
            print(f"  [Warning] Groq transcription failed: {resp.status_code}")
            return ""
        text = resp.json().get("text", "").strip()
        # Ignore suspiciously short transcripts (Whisper hallucinations)
        if len(text.split()) < 3:
            return ""
        print(f"  Transcript: {text[:100]}...")
        return text
    except Exception as e:
        print(f"  [Warning] Transcription failed (non-fatal): {e}")
        return ""


def load_image_b64(path: str) -> str:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = IMAGE_MAX_SIDE / max(w, h)
    if scale < 1:
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def build_image_content(frame_paths: list) -> list:
    content = []
    for p in frame_paths:
        b64 = load_image_b64(p)
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
        })
    return content


def try_parse_json(raw: str) -> dict | None:
    if not raw:
        return None
    text = raw.strip()
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\{.*\})", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    return None


def call_fireworks(api_key: str, model: str, messages: list,
                   max_tokens: int = 2048, temperature: float = 0.7,
                   json_mode: bool = False) -> str | None:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(
        FIREWORKS_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def normalize_caption_text(text: str | None) -> str:
    if not text:
        return ""
    return text.strip().strip('"\'').strip()


def count_words(text: str) -> int:
    return len(re.findall(r"\S+", text.strip())) if text else 0


def caption_exceeds_limit(style: str, caption: str) -> bool:
    return style in SHORT_CAPTION_STYLES and count_words(caption) > SHORT_CAPTION_MAX_WORDS


def build_caption_rewrite_prompt(style: str, description: str, original_caption: str) -> str:
    rules = CAPTION_STYLE_RULES[style]
    constraints = "\n".join(f"- {line}" for line in rules["constraints"])
    return f"""You are revising a generated video caption.

Scene descriptor:
{description}

Original {style} caption:
"{original_caption}"

Rewrite it so it follows these rules:
{rules['goal']}
{constraints}

Return only the revised caption. No commentary, no labels, no quotation marks unless they are part of the caption itself.
"""


def rewrite_caption_with_limit(api_key: str, vlm_model: str, fallback_model: str,
                               style: str, description: str, original_caption: str) -> str:
    rewrite_prompt = build_caption_rewrite_prompt(style, description, original_caption)
    messages = [{"role": "user", "content": rewrite_prompt}]

    for attempt, model in enumerate([vlm_model, vlm_model, fallback_model]):
        try:
            print(f"  Caption rewrite ({style}, attempt {attempt + 1}, model={model.split('/')[-1]})...")
            raw = call_fireworks(api_key, model, messages, max_tokens=128, temperature=0.2)
            candidate = normalize_caption_text(raw)
            if candidate and not caption_exceeds_limit(style, candidate):
                return candidate
            print(f"  [Warning] Rewrite still too long for {style}: {candidate[:160]}")
        except Exception as e:
            print(f"  [Warning] Rewrite attempt {attempt + 1} for {style} failed: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    return original_caption


def enforce_caption_constraints(api_key: str, vlm_model: str, fallback_model: str,
                                description: str, captions: dict) -> dict:
    adjusted = dict(captions)
    for style in SHORT_CAPTION_STYLES:
        caption = normalize_caption_text(adjusted.get(style, ""))
        if caption_exceeds_limit(style, caption):
            print(f"  [Warning] {style} caption is {count_words(caption)} words; rewriting to fit 18-word limit.")
            adjusted[style] = rewrite_caption_with_limit(
                api_key, vlm_model, fallback_model, style, description, caption
            )
        else:
            adjusted[style] = caption

    if "formal" in adjusted:
        adjusted["formal"] = normalize_caption_text(adjusted["formal"])

    return adjusted


# ── Stage 1: VLM Grounding ────────────────────────────────────────────────────

def build_scene_brief(api_key: str, frame_paths: list, vlm_model: str, fallback_model: str) -> dict:
    """Send keyframes to VLM and return structured scene brief. Retries with fallback."""
    content = [{"type": "text", "text": GROUNDING_PROMPT}] + build_image_content(frame_paths)
    messages = [{"role": "user", "content": content}]

    for attempt, model in enumerate([vlm_model, vlm_model, fallback_model]):
        try:
            print(f"  VLM grounding (attempt {attempt + 1}, model={model.split('/')[-1]})...")
            raw = call_fireworks(api_key, model, messages, max_tokens=1024, temperature=0)
            parsed = try_parse_json(raw)
            if parsed and parsed.get("setting"):
                return parsed
            print(f"  [Warning] Grounding incomplete: {str(raw)[:200]}")
        except Exception as e:
            print(f"  [Warning] Grounding attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    raise ValueError("VLM grounding failed after all retries.")


# ── Stage 2: Multi-style caption generation ────────────────────────────────────

def generate_captions_batch(api_key: str, vlm_model: str, fallback_model: str,
                             frame_paths: list, description: str, transcript: str,
                             jokeability: str, focus_styles: list = None) -> dict:
    """Generate all 4 captions in a single call using the VLM with visual context."""
    prompt = build_caption_prompt(description, transcript, jokeability, focus_styles)
    content = [{"type": "text", "text": prompt}] + build_image_content(frame_paths)
    messages = [{"role": "user", "content": content}]

    for attempt, model in enumerate([vlm_model, vlm_model, fallback_model]):
        try:
            print(f"  Caption generation (attempt {attempt + 1}, model={model.split('/')[-1]})...")
            raw = call_fireworks(api_key, model, messages, max_tokens=2048, temperature=0.7)
            parsed = try_parse_json(raw)
            if parsed:
                # Normalize keys
                parsed = {k.lower(): v for k, v in parsed.items()}
                styles_needed = {"formal", "sarcastic", "humorous_tech", "humorous_non_tech"}
                if styles_needed.issubset(parsed.keys()):
                    # Clean up each caption value
                    for s in styles_needed:
                        parsed[s] = normalize_caption_text(parsed[s])
                    return enforce_caption_constraints(
                        api_key, vlm_model, fallback_model, description, parsed
                    )
            print(f"  [Warning] Caption parse incomplete: {str(raw)[:300]}")
        except Exception as e:
            print(f"  [Warning] Caption attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)

    raise ValueError("Caption generation failed after all retries.")


# ── Stage 3: Self-evaluation & Regeneration ────────────────────────────────────

def evaluate_captions(api_key: str, vlm_model: str, frame_paths: list, captions: dict) -> dict | None:
    """Score captions on accuracy + style_match using the VLM with visual context."""
    prompt = EVAL_PROMPT_TEMPLATE.format(
        formal=captions.get("formal", ""),
        sarcastic=captions.get("sarcastic", ""),
        humorous_tech=captions.get("humorous_tech", ""),
        humorous_non_tech=captions.get("humorous_non_tech", ""),
    )
    content = [{"type": "text", "text": prompt}] + build_image_content(frame_paths)
    messages = [{"role": "user", "content": content}]

    try:
        raw = call_fireworks(api_key, vlm_model, messages,
                             max_tokens=500, temperature=0.1, json_mode=True)
        if not raw:
            return None
        parsed = try_parse_json(raw)
        if parsed:
            # Normalize all keys to lowercase
            normalized = {}
            for k, v in parsed.items():
                if isinstance(v, dict):
                    normalized[k.lower()] = {sk.lower(): float(sv) for sk, sv in v.items()}
                else:
                    normalized[k.lower()] = v
            return normalized
    except Exception as e:
        print(f"  [Warning] Self-eval failed (non-fatal): {e}")
    return None


# ── Task orchestration ─────────────────────────────────────────────────────────

def empty_captions(reason: str) -> dict:
    msg = f"Unable to process this video clip ({reason})."
    return {"formal": msg, "sarcastic": msg, "humorous_tech": msg, "humorous_non_tech": msg}


def process_task(task: dict, vlm_model: str, fallback_model: str,
                 api_key: str, groq_key: str) -> dict:
    task_id   = task.get("task_id")
    video_url = task.get("video_url")

    print(f"\n{'='*50}\nTask: {task_id}\n{'='*50}")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)

        # ── Download / resolve video ──
        if video_url.startswith(("http://", "https://")):
            video_path = temp_path / f"video_{task_id}.mp4"
            download_clip(video_url, video_path)
        else:
            video_path = Path(video_url)
            if not video_path.exists() and video_url.startswith("/input/"):
                video_path = Path("." + video_url)
            if not video_path.exists():
                raise FileNotFoundError(f"Local video not found: {video_path}")

        # ── Extract keyframes ──
        duration   = get_video_duration(str(video_path))
        num_frames = min(6, max(4, int(round(duration / 20))))
        frame_dir  = temp_path / "frames"
        frames     = extract_keyframes(str(video_path), frame_dir, num_frames)

        if not frames:
            raise ValueError(f"No keyframes extracted for {task_id}")

        print(f"  [{task_id}] {len(frames)} keyframes | duration={duration:.1f}s")

        # ── Extract & transcribe audio ──
        audio_path = extract_audio(str(video_path), temp_path)
        transcript = transcribe_audio(audio_path, groq_key)

        # ── Stage 1: VLM Grounding ──
        brief       = build_scene_brief(api_key, frames, vlm_model, fallback_model)
        jokeability = brief.get("jokeability", "medium")
        print(f"  [{task_id}] Setting: {brief.get('setting')} | jokeability={jokeability}")

        # Build rich description for captioning
        on_screen = brief.get("on_screen_text", [])
        text_note = f"\nVisible text on screen: {', '.join(on_screen)}" if on_screen else ""
        description = (
            f"Setting: {brief.get('setting', 'Unknown')}\n"
            f"Subjects: {', '.join(brief.get('subjects', []))}\n"
            f"Key actions: {'; '.join(brief.get('key_actions', []))}\n"
            f"Mood/Atmosphere: {', '.join(brief.get('mood_cues', []))}"
            f"{text_note}"
        )

        # ── Stage 2: Generate all 4 captions in one call ──
        captions = generate_captions_batch(
            api_key, vlm_model, fallback_model,
            frames, description, transcript, jokeability
        )
        print(f"  [{task_id}] Captions generated.")

        # ── Stage 3: Self-eval & Regenerate weak styles ──
        print(f"  [{task_id}] Evaluating...")
        scores = evaluate_captions(api_key, vlm_model, frames, captions)

        if scores:
            weak_styles = []
            for style in ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]:
                s = scores.get(style, {})
                acc   = s.get("accuracy", 1.0)
                style_m = s.get("style_match", 1.0)
                combined = (acc + style_m) / 2
                if combined < SCORE_THRESHOLD:
                    print(f"  [{task_id}] Weak: '{style}' score={combined:.2f} — regenerating...")
                    weak_styles.append(style)

            if weak_styles:
                try:
                    improved = generate_captions_batch(
                        api_key, vlm_model, fallback_model,
                        frames, description, transcript, jokeability,
                        focus_styles=weak_styles
                    )
                    for style in weak_styles:
                        if improved.get(style):
                            captions[style] = improved[style]
                    print(f"  [{task_id}] Regeneration done.")
                except Exception as e:
                    print(f"  [{task_id}] Regeneration failed (keeping originals): {e}")
            else:
                print(f"  [{task_id}] All styles passed eval threshold ✅")
        else:
            print(f"  [{task_id}] Eval skipped (non-fatal) — keeping original captions.")

    return {"task_id": task_id, "captions": captions}


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("AMD Hackathon — Track 2: Video Captioning Agent")
    print("=" * 60)

    load_env()

    # Resolve I/O paths
    input_file  = Path("/input/tasks.json")
    output_file = Path("/output/results.json")
    if not input_file.exists():
        print("[Info] /input/tasks.json not found — trying ./input/tasks.json (dev mode).")
        input_file  = Path("./input/tasks.json")
        output_file = Path("./output/results.json")

    if not input_file.exists():
        print("[Fatal] tasks.json not found at /input/tasks.json or ./input/tasks.json", file=sys.stderr)
        sys.exit(1)

    with open(input_file) as f:
        tasks = json.load(f)

    api_key = os.environ.get("VLM_API_KEY")
    if not api_key:
        print("[Fatal] VLM_API_KEY is not set!", file=sys.stderr)
        sys.exit(1)

    groq_key      = os.environ.get("GROQ_API_KEY", "")
    vlm_model     = os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)
    fallback_model = os.environ.get("FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)

    print(f"VLM model      : {vlm_model}")
    print(f"Fallback model : {fallback_model}")
    print(f"Groq Whisper   : {'enabled' if groq_key else 'disabled (no GROQ_API_KEY)'}")
    print(f"Tasks          : {len(tasks)}")

    results_map: dict = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_task, task, vlm_model, fallback_model, api_key, groq_key): task
            for task in tasks
        }
        for future in as_completed(future_to_task):
            orig_task = future_to_task[future]
            task_id   = orig_task.get("task_id")
            try:
                result = future.result()
                results_map[task_id] = result
                print(f"\n[{task_id}] ✅ Done.")
            except Exception as e:
                import traceback
                print(f"\n[{task_id}] ❌ Failed: {e}", file=sys.stderr)
                traceback.print_exc()
                results_map[task_id] = {
                    "task_id": task_id,
                    "captions": empty_captions(str(e)[:120]),
                }

    # Write in original task order
    results = [results_map[t["task_id"]] for t in tasks if t["task_id"] in results_map]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Wrote {len(results)} result(s) to {output_file}")
    print("Agent finished successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"\n[Fatal] Agent crashed: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
