
"""
AMD Hackathon — Track 2: Video Captioning Agent (v7)
Architecture unchanged from v5 (the 90% baseline):
  - Qwen3.7-plus (via OpenAI SDK + Fireworks) handles everything
  - Receives raw video frames directly (no intermediate grounding step)
  - extra_body={"reasoning_effort":"none"} disables thinking mode for speed
  - Self-eval + regen loop on top

v7 changes on top of v6 (two targeted bug-fixes only):
  1. trim_caption() fixed: no longer applies hard word-count cut mid-clause.
     Only trims at clean sentence boundaries (3+ sentences → keep first two).
     A long grammatical sentence is always better than a truncated broken one.
  2. Anti-repetition constraints added to humorous_tech and humorous_non_tech
     prompts: bans the formulaic 'executes/latency/compiled/deployed/production'
     skeleton in humorous_tech, and bans 'proving that...' opener in
     humorous_non_tech — the two most visible template-repetition failures.

Reads  /input/tasks.json   (or ./input/tasks.json for local dev)
Writes /output/results.json
"""

import os
import sys
import json
import re
import base64
import time
import subprocess
import tempfile
import requests as http_requests
from pathlib import Path
from openai import OpenAI

# ── Model config ─────────────────────────────────────────────────────────────────
CAPTION_MODEL   = "accounts/fireworks/models/qwen3p7-plus"
FIREWORKS_BASE  = "https://api.fireworks.ai/inference/v1"

IMAGE_MAX_SIDE  = 1024
REQUEST_TIMEOUT = 90
SCORE_THRESHOLD = 0.72   # was 0.60 — catches more weak captions for regen
MAX_CAPTION_WORDS = 40   # safety trim if model overruns the sentence limit

STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]


# ── Style prompts ─────────────────────────────────────────────────────────────────

def get_style_prompt(style: str) -> str:
    """
    Grounding-anchored style prompts, calibrated against the official Evaluation
    Manual reference examples: short (usually one sentence), anchored to concrete
    visible nouns, not generic filler.
    """
    guard = (
        "\n\n### CRITICAL INSTRUCTIONS ###\n"
        "1. You MUST wrap your final caption inside exact <caption_output> and </caption_output> tags.\n"
        "2. Do NOT put anything else inside the tags.\n"
        "3. Do NOT explain your thinking or write a checklist.\n"
        "4. Never mention AI, models, frames, detection, or uncertainty."
    )

    grounding = (
        "Base the caption ONLY on what is actually visible in the video: the "
        "setting, subjects, objects, actions, and colors present. Name at least "
        "one SPECIFIC concrete detail you can see (a color, an object, a type of "
        "location) rather than a generic description. Do not invent details, "
        "backstory, or events that aren't shown. Write exactly ONE sentence. Do "
        "not write two sentences unless the second is absolutely necessary."
    )

    prompts = {
        "formal": (
            f"{grounding} Describe the visual in a clear, neutral, professional, "
            "documentary tone, as a factual caption would read in a stock footage "
            "catalog. Third-person, objective, no jokes, no persona, no opinions — "
            "just precise description of who/what is in frame and what is "
            "happening.\n"
            "Tone reference (unrelated content, calibrate length and register "
            "only, do not reuse): 'A wide urban boulevard lined with golden "
            "ginkgo trees in full autumn foliage, with multiple lanes of traffic "
            "flowing through the city below high-rise residential buildings.'"
        ),
        "sarcastic": (
            f"{grounding} Deliver ONE short, dry, deadpan, ironic remark about "
            "the scene — the joke IS the sentence, not a description plus a joke "
            "tacked on. Keep the sarcasm pointed at the content on screen, not at "
            "the viewer or at humanity in general. It must still be recognizably "
            "about what's actually shown.\n"
            "Tone reference (unrelated content, calibrate length and register "
            "only, do not reuse): 'A kitten outdoors, clearly plotting something "
            "elaborate and fully confident it will succeed.'"
        ),
        "humorous_tech": (
            f"{grounding} Recast the specific visible elements of the scene using "
            "a software/tech metaphor so the joke is a direct 1:1 mapping onto "
            "what's in the frame — the tech metaphor should BE the description, "
            "not decorate a separate description. "
            "BANNED WORDS/PHRASES: do not use 'executes', 'latency', 'compiled', "
            "'deployed', 'production environment', 'agent executes', or any "
            "variation of the same skeleton every time. Pick a fresh metaphor "
            "(git commit, merge conflict, race condition, memory leak, kernel "
            "panic, garbage collection, etc.) that actually fits THIS scene.\n"
            "Tone reference (unrelated content, calibrate length and register "
            "only, do not reuse): 'Nature's annual deployment: all leaf nodes "
            "updated to yellow simultaneously, no breaking changes reported.'"
        ),
        "humorous_non_tech": (
            f"{grounding} Give a funny, warm, broadly relatable take on the scene "
            "using plain everyday language — no technical jargon, no niche "
            "references, no fictional persona. The humor should come from an "
            "ordinary, universally recognizable observation about the scene. "
            "BANNED OPENERS: do not start with or use the phrase 'proving that' "
            "anywhere in the caption.\n"
            "Tone reference (unrelated content, calibrate length and register "
            "only, do not reuse): 'A tiny cat has gone outside and is now judging "
            "everything it sees with great authority.'"
        ),
    }

    return prompts.get(style, f"Caption this in a {style} tone.") + guard


# ── Self-eval prompt ──────────────────────────────────────────────────────────────

EVAL_PROMPT = """\
You are an evaluator judging video captions against the video content shown in keyframes.

For EACH of the 4 captions below, score it on two dimensions (0.0 to 1.0):
1. accuracy: how faithfully the caption reflects what is actually shown in the video frames,
   including whether it references at least one specific, concrete visual detail (not generic).
2. style_match: how well the caption matches its intended tone AND length (should generally
   be ONE sentence, matching a terse, punchy register — not a paragraph).
   - formal: professional, objective, factual (no jokes)
   - sarcastic: dry, ironic, lightly mocking, the irony IS the sentence
   - humorous_tech: funny with technology/programming references, metaphor replaces description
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

SYSTEM_MSG = (
    "You are a strict data-formatting pipeline. You will receive a persona and an image. "
    "You MUST wrap your final caption inside exact <caption_output> and </caption_output> tags. "
    "Do NOT output any thinking process. Do NOT output any conversational text. "
    "Do NOT use Markdown formatting (no asterisks, no headers). Plain text only. Respond ONLY IN ENGLISH."
)


# ── Utilities ─────────────────────────────────────────────────────────────────────

def load_env():
    for candidate in [Path("/app/.env"), Path(".env")]:
        if candidate.exists():
            print(f"Loading env from {candidate}...")
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
            break


def download_clip(url: str, dest: Path) -> bool:
    print(f"  Downloading {url}...")
    try:
        with http_requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"  Download complete ({dest.stat().st_size // 1024} KB).")
        return True
    except Exception as e:
        print(f"  [Error] Download failed: {e}")
        return False


def get_duration(video_path: str) -> float:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration",
           "-of", "default=noprint_wrappers=1:nokey=1", video_path]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(r.stdout.strip())
    except Exception:
        return 60.0


def extract_frames(video_path: str, out_dir: Path, num_frames: int) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = get_duration(video_path)
    buffer = duration * 0.05
    usable = max(duration - 2 * buffer, 0.1)
    frame_paths = []
    for i in range(num_frames):
        ts = buffer + (usable * i / max(num_frames - 1, 1))
        out = out_dir / f"frame_{i:02d}.jpg"
        cmd = ["ffmpeg", "-y", "-ss", str(ts), "-i", video_path,
               "-frames:v", "1", "-q:v", "3",
               "-vf", f"scale={IMAGE_MAX_SIDE}:-1", str(out)]
        subprocess.run(cmd, capture_output=True)
        if out.exists():
            frame_paths.append(str(out))
    print(f"  Extracted {len(frame_paths)}/{num_frames} frames from {duration:.1f}s clip.")
    return frame_paths


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_image_content(frame_paths: list) -> list:
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(p)}"}}
        for p in frame_paths
    ]


def try_parse_json(raw: str):
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


def trim_caption(caption: str) -> str:
    """
    Safety net only — does not change generation behavior. If the model produces
    3+ sentences, keep only the first two. NEVER applies a hard word-count cut
    mid-clause — a slightly long but grammatically complete sentence is always
    better than a truncated broken one. Well-behaved single-sentence output
    passes through completely untouched.
    """
    caption = caption.strip()
    sentences = re.split(r'(?<=[.!?])\s+', caption)
    if len(sentences) > 2:
        caption = " ".join(sentences[:2]).strip()
    return caption


# ── Caption generation ────────────────────────────────────────────────────────────

def generate_caption(client: OpenAI, frame_paths: list, style: str) -> str:
    """
    Generate one caption — Qwen sees raw frames + style prompt.
    Uses OpenAI SDK with extra_body={"reasoning_effort":"none"} exactly like reference.
    """
    content = build_image_content(frame_paths)
    content.append({"type": "text", "text": get_style_prompt(style)})
    messages = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user",   "content": content},
    ]

    for attempt in range(3):
        try:
            print(f"  Generating '{style}' (attempt {attempt + 1})...")
            resp = client.chat.completions.create(
                model=CAPTION_MODEL,
                messages=messages,
                max_tokens=400,
                temperature=0.7,
                extra_body={"reasoning_effort": "none"},
            )
            raw = (resp.choices[0].message.content or "").strip()
            if not raw:
                print(f"  [Warning] Empty response for '{style}'")
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
                continue
            m = re.search(r"<caption_output>(.*?)</caption_output>", raw, re.DOTALL)
            if m:
                caption = m.group(1).strip()
                if caption:
                    return trim_caption(caption)
            print(f"  [Warning] XML tag missing for '{style}'. Raw: {raw[:200]}")
        except Exception as e:
            print(f"  [Warning] Attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(3 * (attempt + 1))

    return f"[CAPTION_FAILED: '{style}' - malformed output after retries]"


# ── Self-evaluation ───────────────────────────────────────────────────────────────

def evaluate_captions(client: OpenAI, frame_paths: list, captions: dict) -> dict | None:
    """Score all 4 captions — Qwen sees frames + captions and returns JSON scores."""
    eval_caps = {s: captions.get(s, "") for s in STYLES}
    prompt = EVAL_PROMPT.format(**eval_caps)
    content = [{"type": "text", "text": prompt}] + build_image_content(frame_paths)
    messages = [{"role": "user", "content": content}]

    try:
        resp = client.chat.completions.create(
            model=CAPTION_MODEL,
            messages=messages,
            max_tokens=500,
            temperature=0.1,
            extra_body={"reasoning_effort": "none"},
        )
        raw = (resp.choices[0].message.content or "").strip()
        if not raw:
            return None
        parsed = try_parse_json(raw)
        if parsed:
            return {
                k.lower(): {sk.lower(): float(sv) for sk, sv in v.items()}
                for k, v in parsed.items()
                if isinstance(v, dict)
            }
    except Exception as e:
        print(f"  [Warning] Self-eval failed (non-fatal): {e}")
    return None


# ── Task orchestration ────────────────────────────────────────────────────────────

def fallback_captions(styles: list, reason: str) -> dict:
    return {s: f"Unable to process this video clip ({reason})." for s in styles}


def process_task(task: dict, client: OpenAI) -> dict:
    task_id   = task.get("task_id")
    video_url = task.get("video_url")
    styles    = task.get("styles", STYLES)

    print(f"\n{'=' * 50}\nTask: {task_id}\n{'=' * 50}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path   = Path(tmp)
        video_path = tmp_path / f"{task_id}.mp4"

        if not download_clip(video_url, video_path):
            return {"task_id": task_id, "captions": fallback_captions(styles, "video download failed")}

        duration   = get_duration(str(video_path))
        num_frames = min(6, max(4, int(round(duration / 20))))
        frames     = extract_frames(str(video_path), tmp_path / "frames", num_frames)

        if not frames:
            return {"task_id": task_id, "captions": fallback_captions(styles, "no frames extracted")}

        print(f"  [{task_id}] {len(frames)} frames | duration={duration:.1f}s")

        # Generate captions — Qwen sees frames directly
        captions = {}
        for style in styles:
            captions[style] = generate_caption(client, frames, style)

        # Self-eval + regen weak styles
        print(f"  [{task_id}] Running self-evaluation...")
        scores = evaluate_captions(client, frames, captions)

        if scores:
            weak = []
            for style in styles:
                s        = scores.get(style, {})
                combined = (s.get("accuracy", 1.0) + s.get("style_match", 1.0)) / 2
                if combined < SCORE_THRESHOLD:
                    print(f"  [{task_id}] Weak '{style}' (score={combined:.2f}) — regenerating...")
                    weak.append(style)
            for style in weak:
                regen = generate_caption(client, frames, style)
                if regen and not regen.startswith("[CAPTION_FAILED"):
                    captions[style] = regen
            if weak:
                print(f"  [{task_id}] Regenerated {len(weak)} style(s).")
            else:
                print(f"  [{task_id}] All styles passed eval ✅")
        else:
            print(f"  [{task_id}] Eval skipped (non-fatal).")

    return {"task_id": task_id, "captions": captions}


# ── Entry point ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("AMD Hackathon — Track 2: Video Captioning Agent (v7)")
    print(f"Model: {CAPTION_MODEL.split('/')[-1]}")
    print("=" * 60)

    load_env()

    input_file  = Path("/input/tasks.json")
    output_file = Path("/output/results.json")
    if not input_file.exists():
        print("[Info] /input/tasks.json not found — trying ./input/tasks.json")
        input_file  = Path("./input/tasks.json")
        output_file = Path("./output/results.json")

    if not input_file.exists():
        print("[Fatal] tasks.json not found.", file=sys.stderr)
        sys.exit(1)

    with open(input_file, encoding="utf-8") as f:
        tasks = json.load(f)

    api_key = os.environ.get("VLM_API_KEY")
    if not api_key:
        print("[Fatal] VLM_API_KEY is not set!", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(
        base_url=FIREWORKS_BASE,
        api_key=api_key,
    )

    print(f"Tasks: {len(tasks)}")

    results = []
    for task in tasks:
        task_id = task.get("task_id")
        try:
            result = process_task(task, client)
            results.append(result)
            print(f"\n[{task_id}] ✅ Done.")
        except Exception as e:
            import traceback
            print(f"\n[{task_id}] ❌ Failed: {e}", file=sys.stderr)
            traceback.print_exc()
            results.append({
                "task_id": task_id,
                "captions": fallback_captions(task.get("styles", STYLES), str(e)[:120]),
            })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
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