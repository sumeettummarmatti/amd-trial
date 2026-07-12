#!/usr/bin/env python3
"""
score_captions.py — Local LLM-judge for AMD Hackathon Track 2 captions.

WARNING: This is our own approximation of the scoring rubric based on
the public Evaluation Manual. It is NOT the actual hidden judge. Results should
be treated as directional signal only — they do not guarantee a final leaderboard
score, and the real judge may weight criteria differently.

What this does:
  - Loads results.json (agent output) and tasks.json (video URLs)
  - Downloads each clip and extracts the same keyframes as agent.py
  - Sends frames + all 4 captions to a DIFFERENT, stronger vision model
    (not qwen3p7-plus, to avoid self-grading bias)
  - Scores accuracy + style_match (0.0-1.0) per style per clip
  - Flags structural defects: truncated sentences, missing punctuation,
    generic/boilerplate captions
  - Reports cross-clip phrase repetition per style (catches templating)
  - Prints per-clip, per-style, and composite aggregate scores

Usage:
    python score_captions.py
    python score_captions.py --results output/results.json --tasks input/tasks.json
    python score_captions.py --results output/results.json --tasks input/tasks.json --frames-dir /tmp/judge_frames

Requirements: openai, requests (already in requirements.txt)
Credentials: VLM_API_KEY in .env or environment
"""

import os
import sys
import json
import re
import time
import base64
import argparse
import tempfile
import subprocess
import collections
from pathlib import Path
from typing import Optional

try:
    import requests as http_requests
    from openai import OpenAI
except ImportError:
    print("[Fatal] Missing dependencies. Run: pip install openai requests")
    sys.exit(1)

# Judge model — deliberately different from generation model (qwen3p7-plus)
# to reduce self-grading bias. Use strongest available vision model on Fireworks.
JUDGE_MODEL    = "accounts/fireworks/models/kimi-k2p6"
FIREWORKS_BASE = "https://api.fireworks.ai/inference/v1"

IMAGE_MAX_SIDE  = 1024
SCORE_THRESHOLD = 0.72
STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
MIN_WORDS_FLAG  = 5
NGRAM_SIZE      = 4
REPETITION_THRESHOLD = 2

# Calibration anchors paraphrased from the public Evaluation Manual
CALIBRATION_ANCHORS = """
## Style calibration anchors (retired public examples, paraphrased for tone reference)

formal:
  - GOOD: "A wide urban boulevard lined with golden ginkgo trees in autumn foliage, with multiple lanes of traffic beneath high-rise residential buildings." — specific, professional, one sentence.
  - GOOD: "A young professional woman is seated at a computer workstation in a bright, modern open-plan office, focused intently on her screen." — factual, third-person, no humor.
  - BAD: generic ("a person in an office"), contains jokes or irony, vague paragraph.

sarcastic:
  - GOOD: "A city that decided trees were a good idea, which is more than most cities can say." — the irony IS the sentence, tied to the visual.
  - GOOD: "A kitten outdoors, clearly plotting something elaborate and fully confident it will succeed." — dry one-liner, recognizably about what's shown.
  - BAD: neutral description followed by a joke tacked on separately; sarcasm not tied to anything visible.

humorous_tech:
  - GOOD: "Nature's annual deployment: all leaf nodes updated to yellow simultaneously, no breaking changes reported." — tech metaphor replaces the description, maps to the scene.
  - GOOD: "A small autonomous agent has entered the garden environment and is scanning for input. Next action: unknown. Rollback plan: none." — whole sentence is the metaphor.
  - BAD: generic tech vocab as decoration on a separate description; same 'executes/latency/compiled' skeleton repeated across unrelated scenes.

humorous_non_tech:
  - GOOD: "The trees got together and decided to put on a show, and honestly, they are the only ones putting in any effort." — warm, relatable, everyday language, tied to what's visible.
  - GOOD: "A tiny cat has gone outside and is now judging everything it sees with great authority." — punchy, no tech jargon.
  - BAD: uses technical jargon; not grounded in the actual scene; same stock opening phrase across multiple clips.
"""

JUDGE_SYSTEM = (
    "You are a strict, impartial caption judge. You will receive video keyframes "
    "and four captions in different styles. Score each caption on two dimensions: "
    "accuracy (0.0-1.0) and style_match (0.0-1.0). Output ONLY valid JSON. "
    "Do not explain your reasoning. Do not add any text outside the JSON object."
)

JUDGE_PROMPT_TEMPLATE = """\
You are evaluating video captions against the video content shown in the keyframes above.

{calibration}

## Scoring criteria

Score each caption on TWO dimensions, each 0.0 to 1.0:

1. accuracy: How faithfully does the caption reflect what is ACTUALLY visible?
   - 1.0 = references specific, concrete visual details (objects, colors, actions, setting)
   - 0.7 = generally accurate but vague or missing key specific details
   - 0.4 = partially accurate but contains invented or unverifiable details
   - 0.0 = hallucinates content not shown, or generic filler ("Unable to generate a caption")

2. style_match: How well does the caption match its intended tone AND format?
   - formal: professional, objective, factual, third-person, no humor
   - sarcastic: dry, ironic, the wit IS the sentence (not description plus a separate joke)
   - humorous_tech: tech/programming metaphor replaces (not decorates) the description; references real video details
   - humorous_non_tech: warm, everyday relatable humor; NO technical jargon; tied to actual scene
   - Score 0.0 if the caption is an "Unable to generate" placeholder or structural failure.

## Captions to score

formal: "{formal}"
sarcastic: "{sarcastic}"
humorous_tech: "{humorous_tech}"
humorous_non_tech: "{humorous_non_tech}"

## Required output format

IMPORTANT: Respond with ONLY a JSON object and nothing else. No prose, no analysis, no preamble.
If you think through your analysis internally, do not output those thoughts.
Your entire response must be exactly this JSON structure with real float scores filled in:
{{"formal": {{"accuracy": 0.0, "style_match": 0.0}}, "sarcastic": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_tech": {{"accuracy": 0.0, "style_match": 0.0}}, "humorous_non_tech": {{"accuracy": 0.0, "style_match": 0.0}}}}
"""


def load_env():
    for candidate in [Path("/app/.env"), Path(".env")]:
        if candidate.exists():
            for line in candidate.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip().strip("'\""))
            break


def download_clip(url: str, dest: Path) -> bool:
    print(f"    Downloading {url} ...")
    try:
        with http_requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        print(f"    Download complete ({dest.stat().st_size // 1024} KB).")
        return True
    except Exception as e:
        print(f"    [Error] Download failed: {e}")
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
    """Mirror of agent.py extract_frames() — judge sees same visual evidence as agent."""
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
    print(f"    Extracted {len(frame_paths)}/{num_frames} frames from {duration:.1f}s clip.")
    return frame_paths


def encode_image(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def build_image_content(frame_paths: list) -> list:
    return [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encode_image(p)}"}}
        for p in frame_paths
    ]


def try_parse_json(raw: str) -> Optional[dict]:
    """Parse JSON from model output. Kimi K2 reasons first then outputs JSON,
    so we search from the END of the text to find the last JSON object."""
    if not raw:
        return None
    text = raw.strip()
    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Try direct parse first (clean models)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Find the LAST { in the text — chain-of-thought models put JSON at end
    last_brace = text.rfind('{')
    if last_brace != -1:
        candidate = text[last_brace:]
        # Try to find its matching closing brace
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    # Fallback: find any complete JSON object via regex (greedy, catches middle)
    for m in reversed(list(re.finditer(r"(\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, re.DOTALL))):
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    return None


def detect_defects(task_id: str, captions: dict) -> list:
    defects = []
    weak_endings = {"a", "an", "the", "and", "or", "but", "of", "in",
                    "on", "at", "to", "for", "with", "by", "from", "metal",
                    "green", "large", "small", "its", "their"}
    generic_phrases = [
        "unable to generate", "this clip", "this video", "the video shows",
        "in this scene", "we can see", "we see", "you can see",
        "caption for this", "a person does", "someone is doing",
    ]

    for style in STYLES:
        cap = captions.get(style, "")
        if not cap:
            defects.append(f"[{style}] MISSING")
            continue
        if "unable to generate" in cap.lower() or "caption_failed" in cap.lower():
            defects.append(f"[{style}] PLACEHOLDER: {cap[:80]!r}")
            continue

        words = cap.split()
        if len(words) < MIN_WORDS_FLAG:
            defects.append(f"[{style}] TOO SHORT ({len(words)} words): {cap!r}")

        stripped = cap.rstrip()
        if stripped and stripped[-1] not in ".!?":
            defects.append(f"[{style}] MISSING PUNCTUATION (ends with {stripped[-1]!r}): {cap[-60:]!r}")

        last_word = words[-1].lower().rstrip(".,!?;:")
        if last_word in weak_endings:
            defects.append(f"[{style}] TRUNCATED MID-CLAUSE (ends on '{last_word}'): {cap[-60:]!r}")

        for phrase in generic_phrases:
            if phrase in cap.lower():
                defects.append(f"[{style}] GENERIC PHRASE (contains {phrase!r})")
                break

    return defects


def detect_repetition(all_results: list) -> dict:
    style_captions = {style: [] for style in STYLES}
    for result in all_results:
        task_id = result.get("task_id", "?")
        caps = result.get("captions", {})
        for style in STYLES:
            cap = caps.get(style, "")
            if cap and "unable to generate" not in cap.lower():
                style_captions[style].append((task_id, cap.lower()))

    flagged = {}
    filler = {"the", "a", "an", "is", "are", "was", "in", "of", "and",
               "to", "on", "at", "for", "with", "that", "this", "it", "its"}

    for style, entries in style_captions.items():
        ngram_map = collections.defaultdict(list)
        for task_id, cap in entries:
            words = re.findall(r"\b[a-z]+\b", cap)
            for i in range(len(words) - NGRAM_SIZE + 1):
                ngram = " ".join(words[i:i + NGRAM_SIZE])
                if all(w in filler for w in ngram.split()):
                    continue
                if task_id not in ngram_map[ngram]:
                    ngram_map[ngram].append(task_id)

        style_flags = {ng: tids for ng, tids in ngram_map.items()
                       if len(tids) > REPETITION_THRESHOLD}

        pruned = {}
        for phrase in sorted(style_flags, key=len, reverse=True):
            if not any(phrase in longer for longer in pruned):
                pruned[phrase] = style_flags[phrase]

        if pruned:
            flagged[style] = pruned

    return flagged


def score_captions_llm(client: OpenAI, frame_paths: list, captions: dict, task_id: str) -> Optional[dict]:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        calibration=CALIBRATION_ANCHORS,
        formal=captions.get("formal", "[MISSING]"),
        sarcastic=captions.get("sarcastic", "[MISSING]"),
        humorous_tech=captions.get("humorous_tech", "[MISSING]"),
        humorous_non_tech=captions.get("humorous_non_tech", "[MISSING]"),
    )
    image_content = build_image_content(frame_paths)
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user",   "content": image_content + [{"type": "text", "text": prompt}]},
    ]

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=messages,
                max_tokens=4096,
                temperature=0.1,
            )
            raw = (resp.choices[0].message.content or "").strip()
            parsed = try_parse_json(raw)
            if parsed:
                result = {}
                for style in STYLES:
                    entry = parsed.get(style, {})
                    result[style] = {
                        "accuracy":    max(0.0, min(1.0, float(entry.get("accuracy",    0.0)))),
                        "style_match": max(0.0, min(1.0, float(entry.get("style_match", 0.0)))),
                    }
                return result
            print(f"    [Warning] Unparseable judge output (attempt {attempt+1}): {raw[:200]}")
        except Exception as e:
            print(f"    [Warning] Judge call failed (attempt {attempt+1}): {e}")
        if attempt < 2:
            time.sleep(3 * (attempt + 1))

    print(f"    [Error] Judge failed for {task_id} after 3 attempts.")
    return None


def fmt_bar(v: float) -> str:
    bar_len = 20
    filled = int(round(v * bar_len))
    return f"{v:.3f} [{'█' * filled}{'░' * (bar_len - filled)}]"


def sep(char="─", width=72):
    print(char * width)


def main():
    parser = argparse.ArgumentParser(description="Local LLM-judge scorer for Track 2 captions")
    parser.add_argument("--results",      default="output/results.json")
    parser.add_argument("--tasks",        default="input/tasks.json")
    parser.add_argument("--frames-dir",   default=None)
    parser.add_argument("--skip-download", action="store_true",
                        help="Reuse frames already in --frames-dir")
    args = parser.parse_args()

    print()
    sep("═")
    print("  AMD Track 2 — Local Caption Judge  (score_captions.py)")
    print(f"  Judge model : {JUDGE_MODEL.split('/')[-1]}")
    print(f"  Results     : {args.results}")
    print(f"  Tasks       : {args.tasks}")
    print()
    print("  WARNING: This is an approximation of the scoring rubric.")
    print("  WARNING: Treat results as directional signal, NOT a guaranteed leaderboard score.")
    sep("═")
    print()

    load_env()
    api_key = os.environ.get("VLM_API_KEY")
    if not api_key:
        print("[Fatal] VLM_API_KEY not set.", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(base_url=FIREWORKS_BASE, api_key=api_key)

    results_path = Path(args.results)
    if not results_path.exists():
        print(f"[Fatal] Results file not found: {results_path}", file=sys.stderr)
        sys.exit(1)
    with open(results_path, encoding="utf-8") as f:
        all_results = json.load(f)
    print(f"Loaded {len(all_results)} result(s) from {results_path}\n")

    tasks_path = Path(args.tasks)
    if not tasks_path.exists():
        print(f"[Fatal] Tasks file not found: {tasks_path}", file=sys.stderr)
        sys.exit(1)
    with open(tasks_path, encoding="utf-8") as f:
        tasks = json.load(f)
    task_url_map = {t["task_id"]: t.get("video_url", "") for t in tasks}

    tmp_ctx = None
    if args.frames_dir:
        frames_root = Path(args.frames_dir)
        frames_root.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory()
        frames_root = Path(tmp_ctx.name)

    clip_scores  = {}
    clip_defects = {}
    all_defects_found = False

    try:
        for result in all_results:
            task_id   = result.get("task_id")
            captions  = result.get("captions", {})
            video_url = task_url_map.get(task_id, "")

            sep()
            print(f"  Task: {task_id}")
            sep()

            defects = detect_defects(task_id, captions)
            clip_defects[task_id] = defects
            if defects:
                all_defects_found = True

            clip_frames_dir = frames_root / task_id
            frame_paths = []

            if args.skip_download and clip_frames_dir.exists():
                frame_paths = sorted(str(p) for p in clip_frames_dir.glob("frame_*.jpg"))
                print(f"  Using {len(frame_paths)} cached frame(s).")
            elif video_url:
                clip_frames_dir.mkdir(parents=True, exist_ok=True)
                video_path = frames_root / f"{task_id}.mp4"
                if download_clip(video_url, video_path):
                    dur = get_duration(str(video_path))
                    nf  = min(6, max(4, int(round(dur / 20))))
                    frame_paths = extract_frames(str(video_path), clip_frames_dir, nf)
                    video_path.unlink(missing_ok=True)
            else:
                print(f"  [Warning] No video URL for {task_id} — scoring without frames.")

            print()
            for style in STYLES:
                cap = captions.get(style, "[MISSING]")
                snippet = cap[:88] + ("..." if len(cap) > 88 else "")
                print(f"  {style:<22} {snippet!r}")
            print()

            scores = score_captions_llm(client, frame_paths, captions, task_id)
            if scores:
                clip_scores[task_id] = scores
                print(f"  {'Style':<22} {'Accuracy':>10}   {'Style Match':>11}   {'Combined':>9}")
                print(f"  {'─'*22} {'─'*10}   {'─'*11}   {'─'*9}")
                for style in STYLES:
                    s    = scores[style]
                    acc  = s["accuracy"]
                    sm   = s["style_match"]
                    comb = (acc + sm) / 2
                    flag = " ⚠" if comb < SCORE_THRESHOLD else ""
                    print(f"  {style:<22} {acc:>10.3f}   {sm:>11.3f}   {comb:>9.3f}{flag}")
            else:
                print(f"  [Error] No scores for {task_id}.")
            print()

        # Repetition report
        sep("═")
        print("  CROSS-CLIP REPETITION REPORT")
        sep("═")
        repetition = detect_repetition(all_results)
        if repetition:
            for style, phrases in repetition.items():
                print(f"\n  [{style}] repeated phrases:")
                for phrase, tids in sorted(phrases.items(), key=lambda x: -len(x[1])):
                    print(f"    • \"{phrase}\"  →  {len(tids)} clips: {tids}")
        else:
            print("\n  No cross-clip repetition detected above threshold.")
        print()

        # Defect report
        sep("═")
        print("  STRUCTURAL DEFECT REPORT")
        sep("═")
        if all_defects_found:
            for task_id, defects in clip_defects.items():
                if defects:
                    print(f"\n  [{task_id}]")
                    for d in defects:
                        print(f"    ⚠  {d}")
        else:
            print("\n  No structural defects detected.")
        print()

        # Aggregate
        sep("═")
        print("  AGGREGATE SCORES")
        sep("═")
        print()

        if not clip_scores:
            print("  No scores collected.")
            return

        style_acc = {s: [] for s in STYLES}
        style_sm  = {s: [] for s in STYLES}
        all_vals  = []

        for scores in clip_scores.values():
            for style in STYLES:
                s = scores.get(style, {})
                style_acc[style].append(s.get("accuracy",    0.0))
                style_sm[style].append( s.get("style_match", 0.0))
                all_vals.append(s.get("accuracy",    0.0))
                all_vals.append(s.get("style_match", 0.0))

        print(f"  {'Style':<22} {'Avg Accuracy':>13} {'Avg StyleMatch':>15} {'Avg Combined':>13}")
        print(f"  {'─'*22} {'─'*13} {'─'*15} {'─'*13}")
        for style in STYLES:
            avg_acc = sum(style_acc[style]) / max(len(style_acc[style]), 1)
            avg_sm  = sum(style_sm[style])  / max(len(style_sm[style]),  1)
            avg_c   = (avg_acc + avg_sm) / 2
            print(f"  {style:<22} {avg_acc:>13.3f} {avg_sm:>15.3f} {avg_c:>13.3f}")

        composite = sum(all_vals) / max(len(all_vals), 1)
        print()
        sep()
        print(f"  COMPOSITE SCORE  (all clips x all styles x both dimensions)")
        print(f"  {fmt_bar(composite)}")
        sep()
        print()
        print("  WARNING: This score is a local approximation. The real leaderboard")
        print("  WARNING: uses a hidden test set and a different judge.")
        print("  WARNING: Use this as directional signal only.")
        print()

    finally:
        if tmp_ctx:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
