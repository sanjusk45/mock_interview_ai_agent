# utils/question_store.py
"""
Handles question files uploaded from the UI, for all three rounds:
Round 1 (MCQ), Round 2 (Voice), and Round 3 (Coding).

Design goal: each round's questions live in their own file/JSON key so a
Voice-round upload can never leak into the Coding round (or vice versa) —
that mix-up was the root cause of the wrong questions showing up in front
of students.

File reading (.txt/.pdf/.docx -> plain text) and question extraction
(plain text -> structured questions, via the LLM) live in
utils/file_reader.py and utils/question_ai.py respectively — this module
is just the persistence layer on top of them.
"""

import json
import os

from utils.file_reader import extract_text
from utils.question_ai import extract_questions_with_ai

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "uploads")
STORE_PATH = os.path.join(DATA_DIR, "uploaded_questions.json")

# All three rounds can now be populated from an uploaded file. Round 1
# (MCQ) still falls back to the FastAPI question bank when nothing has
# been uploaded — see app.py's start_interview().
ALLOWED_ROUNDS = {"mcq": "MCQ", "voice": "Voice", "coding": "Coding"}


def _ensure_store():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(STORE_PATH):
        with open(STORE_PATH, "w") as f:
            json.dump({"mcq": [], "voice": [], "coding": []}, f)


def parse_questions_file(filename: str, file_bytes: bytes, round_key: str) -> list:
    """
    Read an uploaded file (.txt, .pdf, or .docx) and use the AI agent to
    extract structured interview questions from it for the given round
    ('mcq', 'voice', or 'coding').
    """
    if round_key not in ALLOWED_ROUNDS:
        raise ValueError(f"Unknown round '{round_key}', expected one of {list(ALLOWED_ROUNDS)}")

    raw_text = extract_text(filename, file_bytes)
    return extract_questions_with_ai(raw_text, round_key)


def save_questions(round_key: str, questions: list, mode: str = "replace"):
    """Persist parsed questions for a round. mode='replace' clears any
    previous upload for that round so old and new sets never mix."""
    if round_key not in ALLOWED_ROUNDS:
        raise ValueError(f"Unknown round '{round_key}'")

    _ensure_store()
    with open(STORE_PATH, "r") as f:
        store = json.load(f)

    if mode == "append":
        store[round_key] = store.get(round_key, []) + questions
    else:
        store[round_key] = questions

    with open(STORE_PATH, "w") as f:
        json.dump(store, f, indent=2)

    return len(store[round_key])


def load_uploaded_questions() -> dict:
    """Returns {'voice': [...], 'coding': [...]} — empty lists if nothing
    has been uploaded yet."""
    _ensure_store()
    with open(STORE_PATH, "r") as f:
        return json.load(f)


def clear_round(round_key: str):
    save_questions(round_key, [], mode="replace")