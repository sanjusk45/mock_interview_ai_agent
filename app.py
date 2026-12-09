# app.py — Full updated version with 3-round structure
from flask import Flask, render_template, request, jsonify, session, send_file, redirect
from flask_cors import CORS
import os
import threading
import time
import requests
import re
import asyncio
import edge_tts
import tempfile
import base64
try:
    import cv2
    import numpy as np
except ImportError as e:
    cv2 = None
    np = None
    print(f"[face-check] Disabled — OpenCV/numpy not installed: {e}")
    print("[face-check] Fix: pip install opencv-python-headless numpy")
from dotenv import load_dotenv
from utils.llm_utils import smart_evaluate, simplify_question, generate_followup, generate_questions
from utils.rounds_manager import (
    split_questions_into_rounds,
    get_active_rounds,
    calculate_round_scores,
    types_needed_for_interview,
    should_speak,
    normalize_interview_type,
    normalize_question_type,
    ROUND_CONFIG,
    ROUND_DURATIONS_SEC,
)
from utils.question_store import (
    parse_questions_file,
    save_questions,
    load_uploaded_questions,
    ALLOWED_ROUNDS,
)
from utils.file_reader import UnsupportedFileType

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Reference answers (sample code / model answers) can be long, and Flask's
# default session is a 4KB signed cookie that already holds every round's
# questions + options. Keep the reference answers server-side, keyed by
# question id, so they never bloat (and silently break) the cookie.
REFERENCE_ANSWERS = {}
app.config['SESSION_PERMANENT'] = True
# Browsers REJECT any cookie marked SameSite=None unless it's also Secure —
# there's no dev exception. Hardcoding SameSite=None with Secure=False (as
# this used to do outside of FLASK_ENV=production) meant the session cookie
# silently never got stored by the browser at all: /start_interview looked
# fine (its response comes back directly as JSON), but the very next
# request had no session, so 'current_round' was missing and the API
# returned {"status": "expired"} — which the frontend then had no
# graceful way to recover from.
#
# In production (HTTPS, frontend/agent on different domains) we still need
# SameSite=None + Secure=True for the cross-site cookie to be sent at all.
# In local dev (plain HTTP, same "site" — just different ports) SameSite=Lax
# is both sufficient and actually gets stored by the browser.
IS_PRODUCTION = os.getenv("FLASK_ENV") == "production"
app.config['SESSION_COOKIE_SAMESITE'] = 'None' if IS_PRODUCTION else 'Lax'
app.config['SESSION_COOKIE_SECURE'] = IS_PRODUCTION

FRONTEND_ORIGINS = os.getenv(
    "FRONTEND_ORIGIN",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
).split(",")
CORS(app, supports_credentials=True, origins=FRONTEND_ORIGINS)

# The React app (student/interview.tsx) is now the only interview panel —
# this Flask app is API-only for /start_interview, /submit_answer, etc.
# The old HTML routes below just redirect into the React app instead of
# rendering their own templates, so nobody accidentally ends up on the
# deprecated Flask-rendered interview page.
REACT_APP_ORIGIN = FRONTEND_ORIGINS[0].strip()

EVAL_CACHE = {}
FASTAPI_URL = os.getenv("FASTAPI_URL", "http://localhost:8000")

# Loaded once at process start — this is a bundled data file inside the
# opencv-python-headless package, not a network fetch, so it's cheap and
# doesn't need to happen per-request.
#
# Face-check is a nice-to-have proctoring signal, not core to running an
# interview — if OpenCV isn't usable in this environment (broken/conflicting
# install, missing native deps, etc.) we don't want that to take down
# /start_interview and every other route with it. So this is wrapped: on
# failure, _FACE_CASCADE stays None and /check_face just reports itself as
# unavailable instead of crashing the process at import time.
_FACE_CASCADE = None
if cv2 is not None:
    try:
        _cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _candidate = cv2.CascadeClassifier(_cascade_path)
        if _candidate.empty():
            raise RuntimeError(f"Cascade file failed to load from {_cascade_path}")
        _FACE_CASCADE = _candidate
    except Exception as e:
        print(f"[face-check] Disabled — OpenCV cascade could not be loaded: {e}")
        print("[face-check] Fix: pip uninstall opencv-python opencv-contrib-python opencv-python-headless -y "
              "&& pip install opencv-python-headless numpy")


def _detect_faces(image_bytes: bytes) -> int:
    """Returns how many faces were found in the given JPEG/PNG bytes."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return len(faces)
TTS_VOICE = "en-US-JennyNeural"

# ── Edge TTS ──────────────────────────────────────────────────────
async def text_to_speech_async(text: str) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tmp.close()
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    await communicate.save(tmp.name)
    return tmp.name

def text_to_speech(text: str) -> str:
    return asyncio.run(text_to_speech_async(text))

# ── Groq API ──────────────────────────────────────────────────────
def call_groq_api(prompt: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "llama-3.1-8b-instant", "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}
    try:
        res = requests.post(url, json=payload, headers=headers, timeout=15)
        if res.status_code == 200:
            return res.json()['choices'][0]['message']['content'].strip()
        return f"Error: {res.status_code}"
    except Exception as e:
        return f"Error: {str(e)}"

# ── Fetch questions from FastAPI ──────────────────────────────────
def fetch_questions_from_api(schedule_id: str, jwt_token: str) -> tuple:
    try:
        headers = {"Authorization": f"Bearer {jwt_token}"}
        res = requests.get(f"{FASTAPI_URL}/api/schedules/{schedule_id}/interview-content", headers=headers, timeout=10)

        if res.status_code == 403:
            return [], None, None, None, "You are not enrolled in this interview, or your session has expired. Please log in again."
        if res.status_code == 404:
            return [], None, None, None, "This interview schedule could not be found."
        if res.status_code == 409:
            return [], None, None, None, "You have already completed this interview. It can't be retaken."
        if res.status_code != 200:
            return [], None, None, None, f"Could not load interview content (server returned {res.status_code})."

        payload = res.json()
        schedule = payload.get("schedule", {})
        interview_type = normalize_interview_type(schedule.get("type", "Technical"))
        difficulty = schedule.get("difficulty", "Medium")
        domain_id = schedule.get("domain_id")

        all_questions = [
            {
                "id": q["id"],
                "text": q["text"],
                "type": normalize_question_type(q["type"]),
                "difficulty": q["difficulty"],
                "topic": q.get("topic", "General"),
                "options": q.get("options") or [],
                "correct_option": q.get("correct_option"),
                "answer": q.get("answer"),
            }
            for q in payload.get("questions", [])
        ]

        needed_types = types_needed_for_interview(interview_type)
        for q_type in needed_types:
            have = sum(1 for q in all_questions if q["type"] == q_type)
            target = ROUND_CONFIG[{"MCQ": 1, "Voice": 2, "Coding": 3}[q_type]]["max"]
            if have >= min(target, 3):
                continue
            topic_name = schedule.get("domain_name") or "General"
            generated = generate_questions(topic_name, difficulty, count=target - have, q_type=q_type)
            all_questions.extend(generated)

        if not all_questions:
            return get_default_questions(), interview_type, difficulty, domain_id, None

        return all_questions, interview_type, difficulty, domain_id, None

    except requests.exceptions.RequestException as e:
        return [], None, None, None, f"Could not reach the question service: {e}"
    except Exception as e:
        print(f"API fetch error: {e}")
        return [], None, None, None, f"Unexpected error loading interview content: {e}"

def get_default_questions() -> list:
    defaults = [
        {"text": "Tell me about yourself.", "type": "Voice"},
        {"text": "What is Python?", "type": "Voice"},
        {"text": "Explain Object Oriented Programming.", "type": "Voice"},
        {"text": "Which data structure uses LIFO order?", "type": "MCQ",
         "options": [{"id": "a", "label": "Queue"}, {"id": "b", "label": "Stack"},
                     {"id": "c", "label": "Linked List"}, {"id": "d", "label": "Tree"}],
         "correct_option": "b"},
        {"text": "Write a function to reverse a string.", "type": "Coding"},
    ]
    return [{"id": str(i), "difficulty": "Medium", "topic": "General", "correct_option": None, **q}
            for i, q in enumerate(defaults)]

# ── Async evaluation ──────────────────────────────────────────────
def async_evaluate(session_id, question, answer, round_num, q_type="Voice", topic="General",
                    correct_option=None, question_number=None, options=None, reference_answer=None):
    result = smart_evaluate(question=question, answer=answer, q_type=q_type, topic=topic, correct_option=correct_option, reference_answer=reference_answer)
    score = result.get("score", 5)

    round_scores = EVAL_CACHE.get(f"{session_id}_round_scores", {1: [], 2: [], 3: []})
    round_scores[round_num].append(score)
    EVAL_CACHE[f"{session_id}_round_scores"] = round_scores

    # Per-question log (round, question #, type, PASS/FAIL) — used to put a
    # ✅/❌ mark against each individual MCQ/Coding question in the final
    # summary, not just a single averaged score for the whole round. This
    # log is also the source for the full Q&A answer log sent to FastAPI
    # (submit_results_to_fastapi), so it carries the student's raw answer
    # and the question's options/correct-option too, not just the score.
    correct_label = None
    if options and correct_option:
        for opt in options:
            if str(opt.get("id", "")).strip().lower() == str(correct_option).strip().lower():
                correct_label = opt.get("label")
                break
        if correct_label is None:
            correct_label = correct_option

    question_log = EVAL_CACHE.get(f"{session_id}_question_log", [])
    question_log.append({
        "round": round_num,
        "question_number": question_number,
        "type": q_type,
        "question": question,
        "answer": answer,
        "options": options,
        "correct_answer": correct_label,
        "score": score,
        "result": result.get("result", "PASS" if score >= 6 else "FAIL"),
    })
    EVAL_CACHE[f"{session_id}_question_log"] = question_log

    feedback_text = f"Score: {score}/10\nResult: {result.get('result', 'PASS')}\nFeedback: {result.get('feedback', '')}"
    EVAL_CACHE[session_id] = {"feedback": feedback_text, "score": score}

def async_generate_followup(session_id, asked_q, answer):
    EVAL_CACHE[f"{session_id}_next_q"] = generate_followup(asked_q, answer)

# ── Routes ────────────────────────────────────────────────────────

@app.route('/')
def home():
    return redirect(f"{REACT_APP_ORIGIN}/student/interview")

@app.route('/interview')
def interview_room():
    # Deprecated: the interview panel now lives at student/interview.tsx
    # in the React app, which talks to this Flask app purely as a JSON
    # API (/start_interview, /submit_answer, etc.). This route no longer
    # renders interview.html — it just sends anyone who lands here
    # straight to the real React panel.
    return redirect(f"{REACT_APP_ORIGIN}/student/interview")

@app.route('/speak', methods=['POST'])
def speak():
    data = request.get_json() or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text"}), 400

    try:
        audio = text_to_speech(text)
        return send_file(audio, mimetype="audio/mpeg")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print("Speak Error:", e)
        return jsonify({"error": str(e)}), 500
    
@app.route('/upload_questions', methods=['POST'])
def upload_questions():
    round_key = (request.form.get("round_key") or "").strip().lower()
    mode = (request.form.get("mode") or "replace").strip().lower()

    if round_key not in ALLOWED_ROUNDS:
        return jsonify({"error": f"round_key must be one of {list(ALLOWED_ROUNDS)}"}), 400

    if "questions_file" not in request.files:
        return jsonify({"error": "No file uploaded (expected field 'questions_file')."}), 400

    file = request.files["questions_file"]
    if not file or not file.filename:
        return jsonify({"error": "No file selected."}), 400

    file_bytes = file.read()
    if not file_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    try:
        questions = parse_questions_file(file.filename, file_bytes, round_key)
    except UnsupportedFileType as e:
        return jsonify({"error": str(e)}), 400
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        print("upload_questions error:", e)
        return jsonify({"error": "Could not process this file."}), 500

    if not questions:
        return jsonify({"error": "No usable questions could be extracted from this file."}), 400

    total = save_questions(round_key, questions, mode=mode)

    return jsonify({
        "questions_added": len(questions),
        "total_for_round": total,
        "round_key": round_key,
        "preview": [q["text"] for q in questions[:3]],
    })


@app.route('/start_interview', methods=['GET', 'POST'])
def start_interview():
    data = request.get_json(silent=True) or {}
    schedule_id = data.get("schedule_id", "")
    jwt_token = data.get("jwt_token", "")
    # One snapshot from the face-check gate, taken right before the
    # interview begins — forwarded to FastAPI with the final result so the
    # college can see who actually sat the interview. Optional: an older
    # client that doesn't send it just means no photo on this result.
    start_photo = data.get("start_photo", "")

    if 'user_token' not in session:
        session['user_token'] = os.urandom(8).hex()

    # Fetch questions
    if schedule_id and jwt_token:
        all_questions, interview_type, difficulty, domain_id, fetch_error = fetch_questions_from_api(schedule_id, jwt_token)
        if fetch_error:
            return jsonify({
                "next_question": "Could not start the interview.",
                "status": "error",
                "error": fetch_error,
            }), 400
    else:
        all_questions, interview_type, difficulty, domain_id = get_default_questions(), "Voice", "Medium", None

    uploaded = load_uploaded_questions()
    round_type_key = {"MCQ": "mcq", "Voice": "voice", "Coding": "coding"}
    for q_type, key in round_type_key.items():
        if uploaded.get(key):
            all_questions = [q for q in all_questions if q.get("type") != q_type] + uploaded[key]
            interview_type = "Full"

    # Normalize interview type and question types
    interview_type = normalize_interview_type(interview_type)

    for q in all_questions:
        q["type"] = normalize_question_type(q.get("type", ""))

    print("=" * 60)
    print("Interview Type:", interview_type)
    print("Total Questions:", len(all_questions))

    for q in all_questions:
        print(f"{q['type']} -> {q['text']}")

    # Split questions into rounds
    rounds = split_questions_into_rounds(all_questions, interview_type)
    active_rounds = get_active_rounds(rounds)

    print("Rounds:", rounds)
    print("Active Rounds:", active_rounds)
    print("=" * 60)

    # If no rounds were created
    if not active_rounds:
        return jsonify({
            "status": "error",
            "error": "No interview rounds were created.",
            "interview_type": interview_type,
            "total_questions": len(all_questions),
            "question_types": list(set(q["type"] for q in all_questions)),
            "rounds": rounds,
        }), 400

    # Save session
    for _qs in rounds.values():
        for _q in _qs:
            if _q.get("answer"):
                REFERENCE_ANSWERS[str(_q["id"])] = _q["answer"]
            _q.pop("answer", None)
    session['rounds'] = {str(k): v for k, v in rounds.items()}
    session['active_rounds'] = active_rounds
    session['current_round'] = active_rounds[0]
    session['current_q_idx'] = 0
    session['round_scores'] = {1: [], 2: [], 3: []}
    session['schedule_id'] = schedule_id
    session['jwt_token'] = jwt_token
    session['domain_id'] = domain_id
    session['interview_type'] = interview_type
    session['user_token'] = session.get('user_token', os.urandom(8).hex())
    # Round timer: deadline is an absolute epoch timestamp so the client can
    # compute its own countdown (immune to request latency) and submit_answer
    # can force-complete a round server-side if the deadline has passed.
    session['round_deadline'] = time.time() + ROUND_DURATIONS_SEC[active_rounds[0]]
    session['interview_started_at'] = time.time()
    session.modified = True

    EVAL_CACHE[f"{session['user_token']}_round_scores"] = {
        1: [],
        2: [],
        3: [],
    }
    EVAL_CACHE[f"{session['user_token']}_question_log"] = []
    EVAL_CACHE[f"{session['user_token']}_face_violations"] = 0
    EVAL_CACHE[f"{session['user_token']}_extra_person_violations"] = 0
    EVAL_CACHE[f"{session['user_token']}_noise_violations"] = 0
    EVAL_CACHE[f"{session['user_token']}_start_photo"] = start_photo

    # First intro
    first_round = active_rounds[0]
    first_q = rounds[first_round][0] if rounds[first_round] else None
    first_q_text = first_q["text"] if first_q else "No questions found."
    first_q_type = first_q["type"] if first_q else "Voice"

    return jsonify({
        "question": first_q_text,
        "question_type": first_q_type,
        "options": first_q.get("options", []) if first_q else [],
        "round_label": ROUND_CONFIG[first_round]["label"],
        "question_number": 1,
        "total_questions": len(rounds[first_round]),
        "speak": should_speak(first_q_type),
        "round_deadline": session['round_deadline'],
        "round_duration_sec": ROUND_DURATIONS_SEC[first_round],
    })

@app.route('/transcribe_audio', methods=['POST'])
def transcribe_audio():
    if 'audio_file' not in request.files:
        return jsonify({"error": "No audio file"}), 400

    audio_file = request.files['audio_file']
    ext = 'mp4' if 'mp4' in (audio_file.mimetype or '') else 'webm'
    mimetype = f'audio/{ext}'
    audio_bytes = audio_file.read()

    if not audio_bytes:
        return jsonify({"error": "Empty audio"}), 400

    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    files = {
        "file": (f"recording.{ext}", audio_bytes, mimetype),
        "model": (None, "whisper-large-v3"),
        "language": (None, "en"),
        "temperature": (None, "0.0")
    }
    try:
        res = requests.post(url, headers=headers, files=files, timeout=15)
        if res.status_code == 200:
            return jsonify({"transcript": res.json().get("text", "").strip()})
        return jsonify({"error": f"Groq Error {res.status_code}"}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def _advance_past_round(active_rounds, current_round, rounds):
    """
    Move the session on from `current_round` to whatever comes next — the
    next round's intro (with a fresh deadline), or "done" if that was the
    last one. Shared by: submit_answer's natural end-of-round case,
    submit_answer's server-side deadline check, and /timeout_round.
    """
    current_round_idx = active_rounds.index(current_round)
    if current_round_idx + 1 < len(active_rounds):
        next_round = active_rounds[current_round_idx + 1]
        session['current_round'] = next_round
        session['current_q_idx'] = 0
        session['round_deadline'] = time.time() + ROUND_DURATIONS_SEC[next_round]
        session.modified = True

        next_qs = rounds[next_round]
        first_q = next_qs[0] if next_qs else None
        next_q_type = first_q.get("type", "Voice") if first_q else "Voice"

        return jsonify({
            "next_question": first_q["text"] if first_q else "No questions found.",
            "question_type": next_q_type,
            "options": first_q.get("options", []) if first_q else [],
            "round_label": ROUND_CONFIG[next_round]["label"],
            "question_number": 1,
            "total_questions": len(next_qs),
            "status": "round_complete",
            "speak": should_speak(next_q_type),
            "round_deadline": session['round_deadline'],
            "round_duration_sec": ROUND_DURATIONS_SEC[next_round],
        })

    # All rounds done
    session.pop('round_deadline', None)
    session.modified = True
    return jsonify({"next_question": "Interview Completed.", "status": "done", "speak": True})


@app.route('/log_noise_violation', methods=['POST'])
def log_noise_violation():
    """
    Background noise level is measured entirely client-side (Web Audio API
    on the mic stream) — there's no audio data to analyze here, no upload,
    nothing to process server-side. The client just calls this once each
    time its noise warning turns on (not per-sample), so the count shows up
    in the final proctoring summary alongside the face-check violations.
    """
    if 'current_round' not in session:
        return jsonify({"error": "No active interview session."}), 400

    user_token = session.get('user_token', '')
    count = EVAL_CACHE.get(f"{user_token}_noise_violations", 0) + 1
    EVAL_CACHE[f"{user_token}_noise_violations"] = count
    return jsonify({"noise_violation_count": count})


@app.route('/check_face', methods=['POST'])
def check_face():
    """
    Basic presence check, called repeatedly (client-driven, roughly every
    few seconds) throughout the interview: is a face visible in the current
    camera frame? Not identity verification — just "is someone there /
    are they alone" for a lightweight anti-cheating signal.
    """

    if _FACE_CASCADE is None:
        # Face-check couldn't initialize in this environment (see server
        # startup log for why). Report it explicitly rather than pretending
        # everything's fine — the frontend just won't show the warning
        # banner, the interview itself is unaffected.
        return jsonify({"error": "Face check unavailable on this server.", "face_check_disabled": True}), 503

    data = request.get_json() or {}
    image_data = data.get("image", "")
    if not image_data:
        return jsonify({"error": "No image provided."}), 400

    try:
        # Strip a data URL prefix like "data:image/jpeg;base64,..." if present.
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        image_bytes = base64.b64decode(image_data)
        face_count = _detect_faces(image_bytes)
    except Exception as e:
        print("Face check error:", e)
        return jsonify({"error": "Could not process image."}), 400

    user_token = session.get('user_token', '')
    no_face_violations = EVAL_CACHE.get(f"{user_token}_face_violations", 0)
    extra_person_violations = EVAL_CACHE.get(f"{user_token}_extra_person_violations", 0)

    if face_count == 0:
        no_face_violations += 1
        EVAL_CACHE[f"{user_token}_face_violations"] = no_face_violations
        status = "no_face"
    elif face_count > 1:
        extra_person_violations += 1
        EVAL_CACHE[f"{user_token}_extra_person_violations"] = extra_person_violations
        status = "multiple_faces"
    else:
        status = "ok"

    return jsonify({
        "face_detected": face_count >= 1,
        "face_count": face_count,
        "status": status,  # "ok" | "no_face" | "multiple_faces"
        "violation_count": no_face_violations,
        "extra_person_count": extra_person_violations,
    })


@app.route('/timeout_round', methods=['POST'])
def timeout_round():
    """
    Called by the client the moment its local round countdown hits zero.
    Force-ends the current round (whatever question the student is on)
    and moves straight to the next round's intro, or to "done".
    """
    if 'current_round' not in session:
        return jsonify({"next_question": "Interview Stopped", "status": "expired"})

    try:
        current_round = session['current_round']
        rounds = {int(k): v for k, v in session['rounds'].items()}
        active_rounds = session['active_rounds']
        return _advance_past_round(active_rounds, current_round, rounds)
    except Exception as e:
        print("Timeout error:", e)
        return jsonify({"next_question": "Error occurred.", "status": "error"})


@app.route('/submit_answer', methods=['POST'])
def submit_answer():
    if 'current_round' not in session:
        return jsonify({"next_question": "Interview Stopped", "status": "expired"})

    try:
        data = request.get_json() or {}
        answer = data.get("answer", "").strip()
        user_token = session['user_token']

        current_round = session['current_round']
        idx = session['current_q_idx']
        rounds = {int(k): v for k, v in session['rounds'].items()}
        active_rounds = session['active_rounds']
        current_qs = rounds[current_round]

        # Defense in depth: even if the client's own countdown is somehow
        # bypassed or stale, never let a round run past its time limit.
        if time.time() > session.get('round_deadline', float('inf')):
            return _advance_past_round(active_rounds, current_round, rounds)

        if idx >= len(current_qs):
            return jsonify({"next_question": "Round complete.", "status": "round_complete"})

        current_q = current_qs[idx]
        asked_q = current_q["text"]
        q_type = current_q.get("type", "Voice")

        if not answer:
            return jsonify({
                "next_question": asked_q,
                "question_type": q_type,
                "options": current_q.get("options", []),
                "round_label": ROUND_CONFIG[current_round]["label"],
                "question_number": idx + 1,
                "total_questions": len(current_qs),
                "status": "invalid_answer",
                "error": "Please select an option before continuing." if q_type == "MCQ"
                         else "Please provide an answer before continuing.",
                "speak": False
            })

        if q_type == "MCQ":
            valid_option_ids = {
                str(opt.get("id", "")).strip().lower()
                for opt in (current_q.get("options") or [])
            }
            if answer.strip().lower() not in valid_option_ids:
                return jsonify({
                    "next_question": asked_q,
                    "question_type": q_type,
                    "options": current_q.get("options", []),
                    "round_label": ROUND_CONFIG[current_round]["label"],
                    "question_number": idx + 1,
                    "total_questions": len(current_qs),
                    "status": "invalid_answer",
                    "error": "Please select a valid option before continuing.",
                    "speak": False
                })

        # Confusion detection
        confusion_patterns = [r"don'?t\s+understand", r"not\s+understand", r"clarify", r"i'm\s+confused", r"too\s+hard"]
        if any(re.search(p, answer.lower()) for p in confusion_patterns):
            simplified = simplify_question(asked_q)
            return jsonify({"next_question": simplified, "status": "processing", "speak": should_speak(q_type),
                            "question_type": q_type, "options": current_q.get("options", [])})

        # Evaluate in background
        threading.Thread(
            target=async_evaluate,
            args=(user_token, asked_q, answer, current_round, q_type,
                  current_q.get("topic", "General"), current_q.get("correct_option"), idx + 1,
                  current_q.get("options"), REFERENCE_ANSWERS.get(str(current_q.get("id"))))
        ).start()
        session['answered_total'] = session.get('answered_total', 0) + 1

        # Move to next question
        next_idx = idx + 1
        session['current_q_idx'] = next_idx
        session.modified = True

        if next_idx < len(current_qs):
            next_q = current_qs[next_idx]
            return jsonify({
                "next_question": next_q["text"],
                "question_type": next_q.get("type", "Voice"),
                "options": next_q.get("options", []),
                "round_label": ROUND_CONFIG[current_round]["label"],
                "question_number": next_idx + 1,
                "total_questions": len(current_qs),
                "status": "processing",
                "speak": should_speak(next_q.get("type", "Voice")),
                "round_deadline": session.get('round_deadline'),
                "round_duration_sec": ROUND_DURATIONS_SEC[current_round],
            })

        # Round complete — move to next round (or "done" if that was the last one)
        return _advance_past_round(active_rounds, current_round, rounds)

    except Exception as e:
        print("Submit error:", e)
        return jsonify({"next_question": "Error occurred.", "status": "error"})

@app.route('/get_async_update')
def get_async_update():
    user_token = session.get('user_token', '')
    cached = EVAL_CACHE.pop(user_token, None)
    feedback = cached.get("feedback") if cached else None

    if cached:
        round_scores = EVAL_CACHE.get(f"{user_token}_round_scores", {1: [], 2: [], 3: []})
        session['round_scores'] = round_scores
        session.modified = True

    next_q = EVAL_CACHE.pop(f"{user_token}_next_q", None)
    return jsonify({"feedback": feedback, "next_question": next_q, "speak": bool(next_q)})

@app.route('/get_final_summary')
def get_final_summary():
    user_token = session.get('user_token', '')

    # The last answer's evaluation runs in a background thread and may
    # still be in flight the instant the round finishes and this endpoint
    # is hit. Wait briefly (bounded, so we never hang the response) for the
    # question log to catch up so the last question's mark isn't missing.
    expected_total = session.get('answered_total', 0)
    for _ in range(15):
        question_log = EVAL_CACHE.get(f"{user_token}_question_log", [])
        if len(question_log) >= expected_total:
            break
        time.sleep(0.2)
    question_log = EVAL_CACHE.get(f"{user_token}_question_log", [])

    round_scores_raw = EVAL_CACHE.get(f"{user_token}_round_scores", session.get('round_scores', {1: [], 2: [], 3: []}))
    round_scores = {int(k): v for k, v in round_scores_raw.items()}

    scores_summary = calculate_round_scores(round_scores)
    overall = scores_summary.get("overall", 0)
    verdict = "Excellent" if overall >= 8.5 else "Strong" if overall >= 7.0 else "Average" if overall >= 5.0 else "Poor"
    status_color = "green" if overall >= 6.0 else "red"

    round_rows = ""
    for r in [1, 2, 3]:
        if round_scores.get(r):
            label = ROUND_CONFIG[r]["label"]
            score = scores_summary.get(r, 0)
            round_rows += f"<p><strong>{label}:</strong> {score:.1f}/10</p>"

            # Per-question ✅/❌ marks — MCQ and Coding only (both have a
            # clear right/wrong verdict; Voice/Conceptual answers are more
            # subjective, so they stay summarized by score alone).
            if ROUND_CONFIG[r]["type"] in ("MCQ", "Coding"):
                q_entries = sorted(
                    [q for q in question_log if q["round"] == r],
                    key=lambda q: q.get("question_number") or 0,
                )
                if q_entries:
                    marks = ""
                    for q in q_entries:
                        ok = q.get("result", "PASS").upper() == "PASS"
                        icon = "✅" if ok else "❌"
                        qnum = q.get("question_number") or "?"
                        marks += (
                            f'<span title="Question {qnum}: {q.get("result", "")}" '
                            f'style="display:inline-block; margin:2px 4px 2px 0; font-size:14px;">'
                            f'{icon} Q{qnum}</span>'
                        )
                    round_rows += f'<p style="margin-top:-6px;">{marks}</p>'

    start_photo = EVAL_CACHE.pop(f"{user_token}_start_photo", "")
    submit_status = submit_results_to_fastapi(round_scores, overall, verdict, question_log, start_photo)

    face_violations = EVAL_CACHE.pop(f"{user_token}_face_violations", 0)
    extra_person_violations = EVAL_CACHE.pop(f"{user_token}_extra_person_violations", 0)
    noise_violations = EVAL_CACHE.pop(f"{user_token}_noise_violations", 0)
    proctoring_lines = []
    if face_violations > 0:
        proctoring_lines.append(f"⚠️ Face not detected in frame {face_violations} time(s) during the interview.")
    if extra_person_violations > 0:
        proctoring_lines.append(f"⚠️ More than one person detected in frame {extra_person_violations} time(s) during the interview.")
    if noise_violations > 0:
        proctoring_lines.append(f"⚠️ Background noise detected {noise_violations} time(s) during the interview.")
    proctoring_note = "".join(
        f'<p style="font-size:12px; color:#b45309;">{line}</p>' for line in proctoring_lines
    )

    html = f"""
    <hr style="border:1px solid #ccc; margin:20px 0;">
    <div style="padding:15px; border-radius:8px; background:#f9f9f9; border-left:5px solid {status_color};">
        <h2 style="margin-top:0;">Final Result Summary</h2>
        {round_rows}
        <p><strong>Overall Score:</strong> {overall:.1f}/10</p>
        <p><strong>Verdict:</strong> {verdict}</p>
        <p><strong>Status:</strong> <span style="color:{status_color}; font-weight:bold;">{"PASS" if overall >= 6.0 else "FAIL"}</span></p>
        {proctoring_note}
        <p style="font-size:12px; color:#999;">{"✅ Result saved." if submit_status else "⚠️ Could not save result."}</p>
    </div>
    """
    return jsonify({
        "final_output": html,
        "verdict": verdict,
        "score": overall,
        "question_results": question_log,
        "face_violations": face_violations,
        "extra_person_violations": extra_person_violations,
        "noise_violations": noise_violations,
    })

def format_duration(total_seconds: float) -> str:
    """e.g. 47 -> '47 sec', 125 -> '2 min', 3900 -> '1h 5min'."""
    total_seconds = max(0, int(total_seconds))
    if total_seconds < 60:
        return f"{total_seconds} sec"
    minutes = total_seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    hours = minutes // 60
    rem_minutes = minutes % 60
    return f"{hours}h {rem_minutes}min" if rem_minutes else f"{hours}h"


def submit_results_to_fastapi(round_scores: dict, avg_score: float, verdict: str,
                               question_log: list | None = None, start_photo: str = "") -> bool:
    try:
        schedule_id = session.get('schedule_id', '')
        jwt_token = session.get('jwt_token', '')
        domain_id = session.get('domain_id', '')
        if not schedule_id or not jwt_token:
            print("Result submit skipped: missing schedule_id/jwt_token in session.")
            return False
        if not domain_id:
            print("Result submit skipped: missing domain_id in session (should have been set at /start_interview).")
            return False

        headers = {"Authorization": f"Bearer {jwt_token}"}

        profile_res = requests.get(f"{FASTAPI_URL}/api/students/me", headers=headers, timeout=10)
        if profile_res.status_code != 200:
            print(f"Result submit failed: GET /api/students/me -> {profile_res.status_code} {profile_res.text}")
            return False
        student_id = profile_res.json().get("id", "")

        rounds = []
        round_type_map = {1: "MCQ", 2: "Voice", 3: "Coding"}
        for r, scores in round_scores.items():
            if scores:
                rounds.append({
                    "round": r,
                    "round_type": round_type_map[r],
                    "score": round(sum(scores) / len(scores) * 10, 2)
                })

        # Real elapsed wall-clock time for the whole interview, from
        # /start_interview to right now — not an estimate based on question
        # count. Falls back to the old estimate only if, for some reason,
        # the start timestamp never got recorded on this session.
        started_at = session.get('interview_started_at')
        if started_at:
            duration_str = format_duration(time.time() - started_at)
        else:
            duration_str = f"{sum(len(v) for v in round_scores.values()) * 2} min"

        # Per-question Q&A log — this is what the college-admin "view
        # answers" modal reads. Without this, submit still succeeds (the
        # FastAPI schema defaults `answers` to []) but the college sees
        # "No per-question answer log was submitted for this interview."
        # for every result, since nothing was ever populating this field.
        answers = []
        for q in (question_log or []):
            q_type = q.get("type", "Voice")
            is_correct = None
            if q_type in ("MCQ", "Coding"):
                is_correct = str(q.get("result", "PASS")).upper() == "PASS"
            options = q.get("options")
            answers.append({
                "round": q.get("round"),
                "question_number": q.get("question_number") or 0,
                "question_type": q_type,
                "question_text": q.get("question", ""),
                "options": {"choices": options} if options else None,
                "answer_text": q.get("answer", ""),
                "correct_answer": q.get("correct_answer"),
                "is_correct": is_correct,
            })

        from datetime import date
        payload = {
            "schedule_id": schedule_id,
            "student_id": student_id,
            "domain_id": domain_id,
            "score": round(avg_score * 10, 2),
            "duration": duration_str,
            "verdict": verdict,
            "interviewed_at": date.today().isoformat(),
            "rounds": rounds,
            "answers": answers,
            "start_photo_base64": start_photo or None,
        }

        res = requests.post(f"{FASTAPI_URL}/api/results", json=payload,
                            headers={**headers, "Content-Type": "application/json"}, timeout=10)
        if res.status_code != 201:
            print(f"Result submit failed: POST /api/results -> {res.status_code} {res.text}")
        return res.status_code == 201

    except Exception as e:
        print(f"Result submit error: {e}")
        return False

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)