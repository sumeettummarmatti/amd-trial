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
DEFAULT_VLM_MODEL       = "accounts/fireworks/models/minimax-m3"                           # VLM: grounding (vision)
DEFAULT_CAPTION_DEPLOY  = "accounts/sumeettummarmatti-uj/deployments/jhq9urao"             # Base Gemma deployment (addons enabled)
DEFAULT_CAPTION_LORA    = "accounts/sumeettummarmatti-uj/models/ft-hh10pbhjkyluk"          # Fine-tuned LoRA adapter
GROQ_WHISPER_MODEL      = "whisper-large-v3"
GROQ_BASE_URL           = "https://api.groq.com/openai/v1"
FIREWORKS_BASE_URL      = "https://api.fireworks.ai/inference/v1/chat/completions"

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

Be MAXIMALLY SPECIFIC. Use exact, concrete nouns and adjectives:
- For people: describe clothing colors, items worn, hair color, body position.
- For animals: describe species, coat color, size, posture.
- For objects: describe exact brand names if visible, colors, sizes, positions.
- For settings: describe specific architectural features, signage, vegetation types, lighting quality.
- Avoid vague words like 'person', 'vehicle', 'building' — always add a specific qualifier.

Respond with ONLY a single valid JSON object, no markdown fences, no extra text, \
matching exactly this schema:

{
  "setting": "<string: highly specific location with concrete visual details>",
  "subjects": ["<string: each subject with specific color/clothing/species/size detail>"],
  "key_actions": ["<string: each distinct observable action with specific detail>"],
  "on_screen_text": ["<string: any visible text, logos, signs — exact text if readable, or empty list>"],
  "mood_cues": ["<string: observable visual mood cues, e.g. lighting, color palette, pace>"],
  "jokeability": "<one of exactly: low, medium, high>",
  "timeline": [{"t": <float seconds, use frame index as proxy>, "event": "<string: specific event>"}]
}

For "jokeability": rate how appropriate lighthearted humor would be:
- "low": ONLY use this for content depicting genuine tragedy, physical danger, death, grief, or serious human suffering. Do NOT use "low" for ordinary calm, quiet, or routine scenes.
- "medium": any ordinary scene — traffic, commuting, walking, working, animals behaving normally, weather, food, everyday activities. This is the DEFAULT for most clips.
- "high": visible physical comedy, unexpected mishap, absurd contrast, or inherently \
silly framing — e.g. an animal stumbling, someone tripping, a comedic near-miss, \
an odd visual juxtaposition.

Respond with the JSON object only.
"""

STYLE_PROMPTS = {
    "formal": (
        "Write a formal, professional, objective caption — the tone of a nature "
        "documentary narrator or a news report, not a dry list of facts. Reference at "
        "least one specific subject or action from the scene directly. Use precise, "
        "elevated vocabulary. Avoid filler phrases like 'in this video' or 'we can "
        "see'. Vary sentence structure across captions rather than always starting "
        "with the subject. Example of this WRITING STYLE only (unrelated content — do "
        "not reuse or reference this sentence, it exists only to show you the tone): "
        "'The subject proceeds through the marked route without deviation, indifferent "
        "to the activity unfolding around it.'"
    ),
    "sarcastic": (
        "Write a genuinely sarcastic caption. Be opinionated, witty, and creatively "
        "mock or praise what is happening in the scene with clear ironic intent. Feel "
        "free to exaggerate, overreact, invent humorous motivations, make playful "
        "assumptions, or add ironic commentary AS LONG AS it remains consistent with "
        "what is visibly happening. Use dry wit, unexpected comparisons, or deadpan "
        "observations instead of generic sarcasm. The joke should feel original and "
        "have personality rather than following a predictable template. Do not mention "
        "that you are describing a video or narrating what you watched. Avoid "
        "explaining the joke. Every caption should sound like it was written by a "
        "different comedian. Example of this WRITING STYLE only (unrelated content — "
        "do not reuse or reference this sentence, it exists only to show you the "
        "tone): 'Ah yes, exactly the level of decision-making history will remember.'"
    ),
    "humorous_tech": (
        "Write a funny caption using technology, programming, AI, gaming, networking, "
        "cybersecurity, cloud computing, DevOps, or computer science references as "
        "the MAIN source of humor. Turn the scene into a software bug, Git commit, "
        "API failure, compiler error, kernel panic, cache miss, AI "
        "hallucination, SQL query, Docker container, Kubernetes pod, memory "
        "leak, segmentation fault, DNS issue, CI/CD pipeline failure, GPU OOM error, Linux "
        "command, git commit, or another clever tech metaphor whenever it fits naturally. "
        "BANNED — never use these overused generic tech words: 'race condition', 'blocking', "
        "'latency', 'packets', 'state machine', 'minimal latency', 'protocol', 'throughput'. "
        "The technology reference should be INVENTIVE and scene-specific, not a stock "
        "tech phrase. IMPORTANT: if the scene has no natural tech angle "
        "(e.g. nature, weather, food, a quiet outdoor moment), do not force a "
        "computing metaphor onto it — instead find humor in the scene through the lens "
        "of an engineer's mindset: obsessive precision, debugging logic, systems "
        "thinking, or treating the natural world like it's misbehaving software. This "
        "should feel clever, not shoehorned. Do not mention that you are describing a "
        "video or narrating what you watched. Every caption should feel unique and "
        "written for people who enjoy technology humor. Example of this WRITING STYLE "
        "only (unrelated content — do not reuse or reference this sentence, it exists "
        "only to show you the tone): 'Merge request denied: gravity found unresolved "
        "conflicts.'"
    ),
    "humorous_non_tech": (
        "Write a funny, everyday-humor caption — no technical jargon, relatable and "
        "light-hearted, grounded in the SPECIFIC action described. Find humor in "
        "relatable human (or animal) behavior, exaggerated inner monologue, or an "
        "absurd comparison to everyday life — not just a generic pun. The joke should "
        "feel like something a witty friend would say while watching, not a "
        "stand-up one-liner bolted onto the scene. Do not open with 'I watched' or "
        "similar framing — describe the scene directly. Vary the comedic angle across "
        "captions: sometimes exaggerated inner monologue, sometimes a wry observation, "
        "sometimes an absurd comparison. Example of this WRITING STYLE only (unrelated "
        "content — do not reuse or reference this sentence, it exists only to show "
        "you the tone): 'This dog treats every leaf like a personal betrayal.'"
    ),
}


def build_caption_prompt(description: str, transcript: str, jokeability: str,
                          focus_styles: list = None) -> str:
    transcript_section = ""
    if transcript and transcript.strip():
        transcript_section = (
            f"\nAudio transcript from the clip (may include dialogue, ambient sounds):"
            f"\n\"{transcript.strip()}\"\n"
        )

    focus_note = ""
    if focus_styles:
        focus_note = f"\nNote: Pay EXTRA attention to getting these styles right: {', '.join(focus_styles)}.\n"

    jokeability_note = ""
    if jokeability == "high":
        jokeability_note = "\nNote: This clip has HIGH jokeability — lean into the humor for sarcastic and humorous styles.\n"
    # Note: no suppression for 'low' — all scenes support sarcasm and humor; style prompts handle tone.

    style_instructions = "\n".join(
        f"{i+1}. {style}\n   {STYLE_PROMPTS[style]}"
        for i, style in enumerate(["formal", "sarcastic", "humorous_tech", "humorous_non_tech"])
    )

    return f"""You are writing video captions for a short clip. You have been given:
1. A structured scene description (from a visual analysis of keyframes).
2. Audio transcript (if available).

Scene description:
{description}
{transcript_section}{jokeability_note}{focus_note}
Generate ONE caption for EACH of these 4 styles, grounded in the SPECIFIC scene above.
Write 2-3 sentences per caption.
IMPORTANT: Name the specific subjects, objects, and locations from the scene description by their exact details (e.g. "the person in the dark hooded jacket", "the yellow compact car", "the McDonald's sign", "the orange tabby kitten"). Do NOT use generic terms like "a person", "a car", or "the animal".

{style_instructions}

STRICT RULES:
- Each caption MUST use at least 2–3 SPECIFIC concrete nouns or details from the scene description above (e.g. exact animal species + color, visible brand name, clothing color, specific action). Generic phrases like "urban landscape," "commuters," or "city lights" are NOT acceptable alone — anchor them with a specific detail from the brief.
- Never mention computer vision, AI, models, detection, or uncertainty.
- Output ONLY valid JSON, nothing else. No markdown fences, no explanation, no reasoning text.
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
                   json_mode: bool = False, lora_path: str = None) -> str | None:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if lora_path:
        payload["lora_path"] = lora_path

    resp = requests.post(
        FIREWORKS_BASE_URL,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    # Thinking models: content may be null; real output is in reasoning_content.
    # Extract whichever field has the JSON we need.
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    # Prefer content if non-empty, otherwise fall back to reasoning_content
    return content if content.strip() else reasoning


# ── Stage 1: VLM Grounding ────────────────────────────────────────────────────

def build_scene_brief(api_key: str, frame_paths: list, vlm_model: str) -> dict:
    """Send keyframes to VLM and return structured scene brief."""
    content = [{"type": "text", "text": GROUNDING_PROMPT}] + build_image_content(frame_paths)
    messages = [{"role": "user", "content": content}]

    for attempt, model in enumerate([vlm_model, vlm_model, vlm_model]):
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

def generate_captions_batch(api_key: str, caption_deploy: str, caption_lora: str,
                             frame_paths: list, description: str, transcript: str,
                             jokeability: str, focus_styles: list = None) -> dict:
    """Generate all 4 captions using fine-tuned Gemma LoRA addon."""
    prompt = build_caption_prompt(description, transcript, jokeability, focus_styles)
    # System message: enforce JSON-only output (prevents markdown bullet fallback)
    messages = [
        {"role": "system", "content": "You are a video caption writer. Output ONLY a raw JSON object. Start your response with { and end with }. Do not write any analysis, bullet points, planning steps, or explanation before or after the JSON. The very first character of your response must be {."},
        {"role": "user", "content": prompt}
    ]

    for attempt in range(3):
        try:
            print(f"  Caption generation (attempt {attempt + 1}, lora={caption_lora.split('/')[-1]})...")
            raw = call_fireworks(
                api_key, caption_deploy, messages,
                max_tokens=8192, temperature=0.7,
                lora_path=caption_lora
            )
            parsed = try_parse_json(raw)
            if parsed:
                parsed = {k.lower(): v for k, v in parsed.items()}
                styles_needed = {"formal", "sarcastic", "humorous_tech", "humorous_non_tech"}
                if styles_needed.issubset(parsed.keys()):
                    # Reject placeholders: captions must be real sentences (>30 chars, not just '...')
                    if all(isinstance(parsed[s], str) and len(parsed[s].strip('.').strip()) > 30
                           for s in styles_needed):
                        STRIP_CHARS = '"' + "'"
                        for s in styles_needed:
                            parsed[s] = parsed[s].strip().strip(STRIP_CHARS)
                        return parsed
                    print(f"  [Warning] Placeholder captions detected — retrying...")
                    continue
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


def process_task(task: dict, vlm_model: str, caption_deploy: str, caption_lora: str,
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
        brief       = build_scene_brief(api_key, frames, vlm_model)
        jokeability = brief.get("jokeability", "medium")
        print(f"  [{task_id}] Setting: {brief.get('setting', '')[:80]} | jokeability={jokeability}")

        # Build rich description — include ALL brief fields including timeline
        on_screen = brief.get("on_screen_text", [])
        timeline  = brief.get("timeline", [])
        text_note = f"\nVisible text/signage on screen: {', '.join(on_screen)}" if on_screen else ""
        timeline_note = ""
        if timeline:
            events = "; ".join(f"t={e.get('t', '?')}s: {e.get('event', '')}" for e in timeline)
            timeline_note = f"\nTimeline of events: {events}"
        description = (
            f"Setting: {brief.get('setting', 'Unknown')}\n"
            f"Subjects: {', '.join(brief.get('subjects', []))}\n"
            f"Key actions: {'; '.join(brief.get('key_actions', []))}\n"
            f"Mood/Atmosphere: {', '.join(brief.get('mood_cues', []))}"
            f"{text_note}"
            f"{timeline_note}"
        )

        # ── Stage 2: Generate all 4 captions using fine-tuned Gemma LoRA ──
        captions = generate_captions_batch(
            api_key, caption_deploy, caption_lora,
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
                acc     = s.get("accuracy", 1.0)
                style_m = s.get("style_match", 1.0)
                combined = (acc + style_m) / 2
                if combined < SCORE_THRESHOLD:
                    print(f"  [{task_id}] Weak: '{style}' score={combined:.2f} — regenerating...")
                    weak_styles.append(style)

            if weak_styles:
                try:
                    improved = generate_captions_batch(
                        api_key, caption_deploy, caption_lora,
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

    groq_key       = os.environ.get("GROQ_API_KEY", "")
    vlm_model      = os.environ.get("VLM_MODEL", DEFAULT_VLM_MODEL)
    caption_deploy = os.environ.get("CAPTION_DEPLOY", DEFAULT_CAPTION_DEPLOY)
    caption_lora   = os.environ.get("CAPTION_LORA", DEFAULT_CAPTION_LORA)

    print(f"VLM model      : {vlm_model}")
    print(f"Caption deploy : {caption_deploy.split('/')[-1]}")
    print(f"Caption LoRA   : {caption_lora.split('/')[-1]}")
    print(f"Groq Whisper   : {'enabled' if groq_key else 'disabled (no GROQ_API_KEY)'}")
    print(f"Tasks          : {len(tasks)}")

    results_map: dict = {}

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_task = {
            executor.submit(process_task, task, vlm_model, caption_deploy, caption_lora, api_key, groq_key): task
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
