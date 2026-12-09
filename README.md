# mock_interview_ai_agent — AI & API Summary

This document lists exactly which AI models / APIs power each part of the interview agent, based on what's actually wired up in `app.py` and `utils/llm_utils.py` — not a wishlist, this is what's running.

---

## 1. Question evaluation & scoring (the "brain")

**Provider: Groq API** (`https://api.groq.com/openai/v1/chat/completions`)
**Model: `llama-3.1-8b-instant`**

Used for:
- Scoring Voice-round answers (`evaluate_voice_answer` in `utils/llm_utils.py`) — the LLM is prompted to return `Score: X/10`, `Result: PASS/FAIL`, `Feedback: ...` in a strict format that gets parsed with regex.
- Scoring Coding-round answers (`evaluate_code`) — same format, judging the submitted code.
- Generating follow-up questions and simplifying questions on request.
- Auto-generating questions when a schedule doesn't have an uploaded question bank.

**Not used for MCQ scoring** — MCQ is scored instantly and locally (`score_mcq` in `llm_utils.py`), just a string comparison against `correct_option`. No API call, no cost, no latency.

**Auth:** `GROQ_API_KEY` environment variable, read via `python-dotenv`.

---

## 2. Voice answers → text (speech-to-text)

**Provider: Groq API** (`https://api.groq.com/openai/v1/audio/transcriptions`)
**Model: `whisper-large-v3`**

The `/transcribe_audio` endpoint sends the recorded answer (webm/mp4) straight to Groq's hosted Whisper endpoint with `language=en`, `temperature=0.0`, and returns the transcript. This is the same Groq account/API key as the scoring above — one provider covers both text generation and speech-to-text.

---

## 3. Questions read aloud → speech (text-to-speech)

**Provider: `edge-tts`** (Python package — uses Microsoft Edge's online neural TTS service)
**Voice: `en-US-JennyNeural`**
**No API key required** — this is a free, unauthenticated service that the `edge-tts` package talks to directly.

The `/speak` endpoint takes question text and returns an MP3 via `edge_tts.Communicate(...)`.

> Note: an `ELEVENLABS_API_KEY` environment variable is declared in `app.py` but **is not actually used anywhere in the code**. It's a leftover — there's a `test_elevenlabs.py` file in the project root suggesting ElevenLabs TTS was evaluated at some point, but the shipped `/speak` route runs on edge-tts, not ElevenLabs. Safe to remove that env var, or wire it up properly if you want to switch providers later.

---

## 4. Face check (camera proctoring)

**Not an external API — runs 100% locally on the server.**

**Library: OpenCV (`opencv-python-headless`)**
**Method: Haar Cascade classifier** (`haarcascade_frontalface_default.xml`, bundled with the OpenCV package itself — no download, no internet call)

The `/check_face` endpoint:
1. Receives a single JPEG frame (base64) from the browser.
2. Decodes it and runs `cv2.CascadeClassifier(...).detectMultiScale(...)` — a classic, fast, CPU-only face detector.
3. Returns how many faces it found: `0` → "no face", `1` → "ok", `2+` → "multiple faces" (flagged as a possible second person in frame).

This is a **presence/count check only** — it answers "is a face visible, and how many," not "whose face is it." There's no identity verification, no comparison against a stored photo, and no face data is ever stored or sent anywhere external. It's inherently less accurate than a modern deep-learning face detector (struggles more with side angles, poor lighting, partial occlusion), but it's fast, free, needs no API key, and works fully offline.

---

## Quick reference table

| Feature | Provider | Model / Method | API key needed? |
|---|---|---|---|
| MCQ scoring | — (local logic) | Simple string match | No |
| Voice/Coding scoring | Groq | `llama-3.1-8b-instant` | Yes — `GROQ_API_KEY` |
| Speech-to-text (voice answers) | Groq | `whisper-large-v3` | Yes — `GROQ_API_KEY` |
| Text-to-speech (questions read aloud) | edge-tts (Microsoft Edge) | `en-US-JennyNeural` | No |
| Face check | OpenCV (local) | Haar Cascade | No |

**Environment variables actually in use:** `GROQ_API_KEY`, `FASTAPI_URL`, `FRONTEND_ORIGIN`, `FLASK_ENV`
**Declared but unused:** `ELEVENLABS_API_KEY`
