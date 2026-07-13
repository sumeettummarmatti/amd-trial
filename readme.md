# 🎬 Video Captioning Agent — Backend

![Architecture Diagram](assets/architecture.jpeg)

The backend engine behind the video captioning app. The frontend gives the user a simple choice — **paste a video URL or upload a local file**, drop in an **API key**, hit **Generate** — and this is everything that happens between that click and four finished captions landing back on screen.

```
video (url or upload) ─▶ keyframe extraction ─▶ VLM scene grounding ─▶ styled caption generation ─▶ Devil's Advocate QA ─▶ final captions
```

---

## ✨ What it does

Given a single video, the backend produces **four differently-styled captions** — formal, sarcastic, humorous-tech, and humorous-non-tech — and independently quality-checks every one of them before they're returned:

1. **Loads the video** — a remote URL is downloaded, a local upload is read directly from disk.
2. **Extracts keyframes** evenly spaced across the clip's full duration (not just the start), then deduplicates visually near-identical frames with perceptual hashing.
3. **Grounds the scene** by sending those keyframes to a vision-language model (VLM), which returns a strict JSON scene brief: setting, subjects, key actions, on-screen text, mood cues, and a `jokeability` rating (`low` / `medium` / `high`) that calibrates how far the humor styles are allowed to push it.
4. **Writes four captions** — one per style — grounded in that scene brief, always in third person, always emoji-free.
5. **Runs a Devil's Advocate QA pass**: a *second, independent* model critiques each caption against the scene brief, scores it for tone and factual accuracy, and rewrites it if it fails (wrong subject, first-person leakage, or a joke built around something that only flickered on screen for a moment).
6. **Returns the final four captions** for that video.

Multiple videos are processed concurrently (`MAX_WORKERS = 4` by default), so a batch stays well inside a 10-minute budget.

---

## 🖥️ How this connects to the frontend

The frontend is intentionally minimal — three inputs, one button:

| Frontend control | What it feeds into the backend |
|---|---|
| **Video URL** field | A remote `http(s)://` link — the backend downloads it directly |
| **Upload file** option | A local video file — the backend reads it straight from disk, no download step |
| **API key** field | The user's own key, used to authenticate every model call made on their behalf for that request |
| **Generate** button | Triggers the full pipeline above and returns the four styled captions once ready |

Whichever way the video is provided, it's normalized into the same internal task representation before entering the pipeline — the rest of the process (keyframing, grounding, captioning, QA) runs identically either way.

---

## 🧠 Pipeline stages in detail

### Stage 0 — Keyframe extraction
Rather than grabbing frames from the start of the clip, keyframe extraction samples timestamps evenly spaced across the clip's **entire usable duration** (trimming a small buffer off each end), so long clips get coverage throughout, not just at the beginning. Frames are then deduplicated with perceptual hashing — visually near-identical frames are collapsed to one, so the scene brief isn't skewed by redundant near-duplicate frames.

The number of frames sampled scales with clip length, capped between 4 and 6.

### Stage 1 — Scene grounding (VLM)
All keyframes are sent in one call to a vision-language model with a strict grounding prompt that demands:
- Pure observation, no speculation or humor
- A fixed JSON schema (`setting`, `subjects`, `key_actions`, `on_screen_text`, `mood_cues`, `jokeability`, `timeline`)
- A calibrated `jokeability` rating so downstream captions know how far they can push comedy

This scene brief is the shared source of truth every caption — and later, the QA pass — is checked against.

### Stage 2 — Styled captioning
Each style (`formal`, `sarcastic`, `humorous_tech`, `humorous_non_tech`) gets its own prompt built from the scene brief, with hard constraints:
- Third-person only — never "I", "me", "my", "we", "you"
- No emojis
- No mention of computer vision / models / detection / uncertainty
- Must center on the **dominant** subject or action, not something that only appears briefly

### Stage 3 — Devil's Advocate QA
A **different model** than the one that wrote the captions reviews each one against the scene brief, applying per-style strictness:

| Style | Strictness |
|---|---|
| `formal` | **Strict** — every claim must map directly to the scene brief |
| `sarcastic` | **Moderate** — exaggeration/irony allowed, but setting & action must stay recognizable |
| `humorous_tech` / `humorous_non_tech` | **Lenient** — flag only if the scene is completely misrepresented |

It also explicitly checks for:
- **First-person violations** (auto-fails and forces a rewrite)
- **Fleeting-subject violations** (jokes built around something that flickered on screen rather than what's actually dominant)

Captions that fail QA get replaced with the reviewer model's rewrite; everything else passes through untouched.

#### Dual-provider QA
The QA pass can run on either of two independent model providers — deliberately a different model family than whatever wrote the captions, so it isn't grading its own homework. Which provider runs first (and which is the fallback if the first is unavailable) is configurable, so the two can be swapped for testing or reliability without any code changes.

---

## ⚙️ Configuration

| Setting | Purpose |
|---|---|
| API key (from frontend) | Authenticates the model calls made for that generation request |
| Vision model | Powers keyframe grounding |
| Caption model | Powers styled caption generation |
| QA provider order | Which model reviews captions first, and which is the fallback |

---

## 🧠 Pipeline stages in detail

### Stage 0 — Keyframe extraction
Rather than grabbing frames from the start of the clip, `extract_keyframes` samples `max_frames` timestamps evenly spaced across the clip's **entire usable duration** (trimming a 5% buffer off each end), so long clips (30s–2min) get coverage throughout, not just at the beginning. Frames are then deduplicated with perceptual hashing (`imagehash.phash`) — visually near-identical frames within a Hamming distance of 4 are collapsed to one.

`max_frames` scales with clip length: `min(6, max(4, round(duration / 20)))`.

### Stage 1 — Scene grounding (VLM)
All keyframes are sent in one call to the VLM with a strict grounding prompt that demands:
- Pure observation, no speculation or humor
- A fixed JSON schema (`setting`, `subjects`, `key_actions`, `on_screen_text`, `mood_cues`, `jokeability`, `timeline`)
- A calibrated `jokeability` rating so downstream captions know how far they can push comedy

Responses are parsed defensively — `try_parse_json` handles raw JSON, fenced JSON, and JSON embedded in extra text, and `deep_extract_fields` recursively hunts for the required fields even if the model nests them oddly.

### Stage 2 — Styled captioning
Each style (`formal`, `sarcastic`, `humorous_tech`, `humorous_non_tech`) gets its own prompt built from the scene brief, with hard constraints:
- Third-person only — never "I", "me", "my", "we", "you"
- No emojis
- No mention of computer vision / models / detection / uncertainty
- Must center on the **dominant** subject/action, not something that only appears briefly

`strip_thinking` cleans up any reasoning/preamble a model might emit before the actual caption, and `strip_emojis` removes any that slip through.

### Stage 3 — Devil's Advocate QA
A **different model** than the one that wrote the captions reviews each one against the scene brief, applying per-style strictness:

| Style | Strictness |
|---|---|
| `formal` | **Strict** — every claim must map directly to the scene brief |
| `sarcastic` | **Moderate** — exaggeration/irony allowed, but setting & action must stay recognizable |
| `humorous_tech` / `humorous_non_tech` | **Lenient** — flag only if the scene is completely misrepresented |

It also explicitly checks for:
- **First-person violations** (auto-fails to `tone_score=1`, forces a rewrite)
- **Fleeting-subject violations** (jokes built around something that flickered on screen rather than what's actually dominant)

Captions scoring `tone_score < 4` or flagged as factually wrong get replaced with the QA model's rewrite; everything else passes through untouched.

#### Dual-provider QA with automatic fallback
QA can run on **Fireworks** (`qwen3p7-plus`) or **Gemma 4** (`gemma-4-26b-a4b-it`, via Google's OpenAI-compatible endpoint) — deliberately a different model family than whatever wrote the captions, so it isn't grading its own homework.

Provider order is controlled entirely by an env var, no code changes needed:

```properties
DA_PROVIDER_ORDER=fireworks,gemma   # Fireworks primary, Gemma fallback
DA_PROVIDER_ORDER=gemma,fireworks   # Gemma primary, Fireworks fallback
```

If a provider errors (or Gemma is requested but `GOOGLE_API_KEY` isn't set), the pipeline automatically falls through to the next one in the list. If every listed provider fails, the task keeps its **original, uncorrected** captions rather than crashing.

> **Note on Gemma 4:** it wraps reasoning in `<thought>...</thought>` tags before its actual answer, and reliably disabling this via the API isn't currently well-supported upstream. The QA JSON parser strips these tags before parsing, so this is handled transparently — just expect Gemma calls to run a bit slower and use more tokens than a "silent" model would.

---

## 🔩 Reliability

- **Per-stage retries**: model calls retry automatically with backoff before giving up.
- **Graceful QA fallback**: if the primary QA provider is unavailable, the pipeline falls through to the secondary automatically; if QA can't complete at all, the original captions are still returned rather than the request failing outright.
- **Per-video isolation**: when generating for multiple videos at once, one clip having trouble doesn't take down the rest of the batch.
- **Defensive parsing**: every model response — scene brief and QA verdict alike — is parsed to tolerate minor formatting variation, so a slightly-off response doesn't break the pipeline.

---

## 📄 Context

This is the backend for **AMD Hackathon — Track 2: Video Captioning Agent**, designed to sit behind a lightweight frontend where a user supplies a video (URL or upload) and their API key, and gets back four ready-to-use, style-varied, QA-checked captions.
