# utils/question_ai.py
"""
"AI agent" half of the upload pipeline.

Takes the plain text pulled from an uploaded file (by utils.file_reader)
and figures out what interview questions are actually in it — regardless
of how it's formatted — and returns them in the same structured shape
the rest of the app already expects.

Two MCQ input shapes are both handled:
1. "Answer-key" style — the very common case where the file has the
   question and ONLY the correct answer (e.g. "Answer: C) head()"), with
   no other options listed at all. This is parsed deterministically with
   regex (so the correct answer is never hallucinated), then a single
   batched LLM call invents plausible wrong-answer distractors for all
   questions at once.
2. "Full options" style — the file already lists all the answer choices
   inline. Handled by asking the LLM to extract question+options+correct
   answer directly.

Voice/Coding rounds go through their own, simpler extraction prompt.
"""

import json
import re

from utils.llm_utils import call_groq

MAX_INPUT_CHARS = 12000  # keep prompts within a safe token budget
ROUND_TYPE = {"mcq": "MCQ", "voice": "Voice", "coding": "Coding"}
OPTION_LETTERS = ["a", "b", "c", "d"]

# Matches lines like "Q1. What is Pandas?", "1) What is Pandas?", "Q1 What is Pandas?"
_Q_LINE_RE = re.compile(r'^\s*(?:Q\.?\s*)?(\d{1,3})[\.\)]\s*(.+\S)\s*$')
# Matches lines like "Answer: C) Data Analysis Library", "Ans: Rows", "Answer - B. import pandas as pd"
_ANSWER_LINE_RE = re.compile(
    r'^\s*(?:Answer|Ans)\s*[:\-]\s*(?:([A-Da-d])\s*[\.\)]\s*)?(.+\S)\s*$',
    re.IGNORECASE,
)
# Matches a single MCQ option line, e.g. "A. x", "B) 2x"
_OPTION_LINE_RE = re.compile(r'^\s*([A-Da-d])[\.\)]\s*(.+\S)\s*$')
# Matches "Correct Answer: B", "Answer: B", "Ans - B" where the file already
# lists full options and this line is just naming which letter is right —
# no answer text needed here, unlike _ANSWER_LINE_RE above.
_CORRECT_LETTER_LINE_RE = re.compile(
    r'^\s*(?:Correct\s+)?(?:Answer|Ans)\s*[:\-]\s*([A-Da-d])\b',
    re.IGNORECASE,
)


def _normalize_glued_pdf_lines(text: str) -> str:
    """
    pypdf's page.extract_text() (used for .pdf uploads) sometimes drops the
    line break right after a short answer-key line, gluing it onto
    whatever comes next — e.g. "Correct Answer: C7. Which measure..." or
    "D. -1Correct Answer: B" instead of each being its own line. That
    breaks the line-by-line parsers below, so split those specific joins
    back apart before parsing. Cheap, targeted, and only touches the
    patterns known to get glued — it does not attempt general PDF
    reflow/layout correction.
    """
    # "...Correct Answer: C7. Next question" -> break before "7."
    text = re.sub(r'([A-Da-d])(?=\d{1,3}[\.\)]\s)', r'\1\n', text)
    # "D. -1Correct Answer: B" -> break before "Correct"/"Answer"
    text = re.sub(r'(?<=\S)((?:Correct\s+)?(?:Answer|Ans)\s*[:\-])', r'\n\1', text)
    return text


def _clean_json_block(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned


def _fallback_line_split(text: str, round_key: str) -> list:
    """
    Last-resort parser used only if the LLM is unavailable/unparsable —
    keeps the upload working (in a degraded, line-per-question way)
    instead of failing outright. For MCQ this cannot know real distractors,
    so it fills in clearly-labeled placeholders rather than guessing.

    Documents are commonly a title line (e.g. "Spring Boot Microservices -
    10 Two-Mark Questions") followed by explicitly numbered questions
    ("1. What is...?"). If the file has numbered lines like that, treat
    ONLY those numbered lines as questions and ignore everything else —
    otherwise the title/header lines get counted as extra "questions"
    (e.g. a 10-question file coming out as 12). Only fall back to the
    old "every non-empty line" heuristic when the file has no numbering
    at all.
    """
    q_type = ROUND_TYPE[round_key]
    raw_lines = text.splitlines()

    numbered_lines = [ln for ln in raw_lines if _Q_LINE_RE.match(ln.strip())]
    source_lines = numbered_lines if len(numbered_lines) >= 2 else raw_lines

    questions = []
    for i, raw_line in enumerate(source_lines):
        line = raw_line.strip().lstrip("-*• ").strip()
        line = re.sub(r"^(?:Q\.?\s*)?\d+[\.\)]\s*", "", line, flags=re.IGNORECASE)
        if not line or line.startswith("#") or len(line) < 8:
            continue
        if line.lower().startswith(("answer", "ans:", "ans-")):
            continue
        title = None
        if round_key == "coding" and " :: " in line:
            title, line = [part.strip() for part in line.split(" :: ", 1)]

        entry = {
            "id": f"upload-{round_key}-{i}",
            "text": line,
            "title": title,
            "type": q_type,
            "difficulty": "Medium",
            "topic": "Uploaded",
            "options": [],
            "correct_option": None,
        }
        if round_key == "mcq":
            entry["options"] = [
                {"id": "a", "label": "(distractor options unavailable — AI extraction failed)"},
                {"id": "b", "label": "Option B"},
                {"id": "c", "label": "Option C"},
                {"id": "d", "label": "Option D"},
            ]
            entry["correct_option"] = "a"
        questions.append(entry)
    return questions


# ── Path 0: deterministic "full options already given" style (MCQ only) ──

def _regex_parse_full_options(text: str) -> list:
    """
    Parses files where each question is already followed by its own real
    A–D options and then a line naming which one is correct, e.g.:
        1. What is the derivative of x²?
        A. x
        B. 2x
        C. x²
        D. 2
        Correct Answer: B
    Question text, every option's label, and the correct letter all come
    straight from the file — nothing is invented and no LLM call is
    needed, so this works even if the AI extraction call is unavailable.
    Returns [{"question": ..., "options": {"a": ..., ...}, "correct_option": "b"}]
    """
    text = _normalize_glued_pdf_lines(text)
    items = []
    pending_question = None
    pending_options = {}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        correct_match = _CORRECT_LETTER_LINE_RE.match(line)
        if correct_match and pending_question and len(pending_options) >= 2:
            letter = correct_match.group(1).lower()
            if letter in pending_options:
                items.append({
                    "question": pending_question,
                    "options": dict(pending_options),
                    "correct_option": letter,
                })
            pending_question, pending_options = None, {}
            continue

        opt_match = _OPTION_LINE_RE.match(line)
        if opt_match and pending_question:
            letter = opt_match.group(1).lower()
            pending_options[letter] = opt_match.group(2).strip()
            continue

        q_match = _Q_LINE_RE.match(line)
        if q_match:
            # A fresh numbered line starts — if the previous one never got
            # a correct-answer line, drop it rather than ship a broken
            # question with an unknown correct option.
            pending_question = q_match.group(2).strip()
            pending_options = {}
            continue

    return items


def _build_mcq_from_full_options(items: list) -> list:
    questions = []
    for i, item in enumerate(items):
        options = [
            {"id": letter, "label": item["options"][letter]}
            for letter in OPTION_LETTERS if letter in item["options"]
        ]
        questions.append({
            "id": f"upload-mcq-{i}",
            "text": item["question"],
            "title": None,
            "type": "MCQ",
            "difficulty": "Medium",
            "topic": "Uploaded",
            "options": options,
            "correct_option": item["correct_option"],
        })
    return questions


# ── Path 1: deterministic "answer-key" style parsing (MCQ only) ─────────

def _regex_parse_answer_key(text: str) -> list:
    """
    Parses files where each question is immediately followed by a line
    giving ONLY the correct answer, e.g.:
        Q1. What is Pandas?
        Answer: C) Data Analysis Library
    Returns [{"question": "...", "correct_letter": "c" or None, "correct_text": "..."}]
    The correct answer text/letter here comes straight from the file —
    never invented — so it can be trusted as ground truth.
    """
    items = []
    pending_question = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        ans_match = _ANSWER_LINE_RE.match(line)
        if ans_match and pending_question is not None:
            letter = ans_match.group(1)
            items.append({
                "question": pending_question,
                "correct_letter": letter.lower() if letter else None,
                "correct_text": ans_match.group(2).strip(),
            })
            pending_question = None
            continue

        q_match = _Q_LINE_RE.match(line)
        if q_match:
            pending_question = q_match.group(2).strip()

    return items


def _generate_distractors_batch(items: list) -> list:
    """
    One batched LLM call: given N (question, correct answer) pairs,
    invents 3 plausible-but-wrong distractor options for each — so we're
    not making N separate API calls for an N-question file.
    Returns a list parallel to `items`, each a list of up to 3 strings
    (empty list if generation failed for that item).
    """
    numbered = "\n".join(
        f'{i + 1}. Question: {it["question"]} | Correct answer: {it["correct_text"]}'
        for i, it in enumerate(items)
    )
    prompt = f"""
You are building a multiple-choice quiz. For each numbered item below you
are given a question and its correct answer. For EACH item, invent
exactly 3 other answer options that are plausible but WRONG — similar in
style/length to the correct answer, on the same topic, but incorrect.

Respond with ONLY a JSON array (no markdown fences, no commentary), with
one entry per numbered item IN THE SAME ORDER, each shaped exactly like:
{{"distractors": ["wrong option 1", "wrong option 2", "wrong option 3"]}}

ITEMS:
{numbered}
"""
    response = call_groq(prompt, temperature=0.5)
    try:
        cleaned = _clean_json_block(response)
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list):
            raise ValueError("expected list")
    except Exception:
        return [[] for _ in items]

    result = []
    for i in range(len(items)):
        try:
            distractors = parsed[i].get("distractors") or []
        except Exception:
            distractors = []
        result.append([str(d).strip() for d in distractors if str(d).strip()][:3])
    return result


def _assemble_mcq_options(correct_letter, correct_text, distractors):
    """Places the (real, file-given) correct answer at its original
    letter slot when known, fills the rest with generated distractors."""
    # Pad distractors up to 3 with generic placeholders as a last resort.
    while len(distractors) < 3:
        distractors.append(f"None of the other options")

    slots = {}
    if correct_letter in OPTION_LETTERS:
        slots[correct_letter] = correct_text
        remaining_letters = [l for l in OPTION_LETTERS if l != correct_letter]
    else:
        slots["a"] = correct_text
        remaining_letters = OPTION_LETTERS[1:]

    for letter, distractor in zip(remaining_letters, distractors):
        slots[letter] = distractor

    correct_option = correct_letter if correct_letter in OPTION_LETTERS else "a"
    options = [{"id": letter, "label": slots[letter]} for letter in OPTION_LETTERS if letter in slots]
    return options, correct_option


def _build_mcq_from_answer_key(items: list) -> list:
    distractor_sets = _generate_distractors_batch(items)
    questions = []
    for i, (item, distractors) in enumerate(zip(items, distractor_sets)):
        options, correct_option = _assemble_mcq_options(
            item["correct_letter"], item["correct_text"], distractors
        )
        questions.append({
            "id": f"upload-mcq-{i}",
            "text": item["question"],
            "title": None,
            "type": "MCQ",
            "difficulty": "Medium",
            "topic": "Uploaded",
            "options": options,
            "correct_option": correct_option,
        })
    return questions


# ── Path 2: "full options already in the file" style (fallback) ─────────

def _build_prompt(text: str, round_key: str) -> str:
    if round_key == "mcq":
        return f"""
You are helping build a mock interview app. Below is raw text extracted
from a document a user uploaded, which is supposed to contain multiple
choice interview questions, WITH all their answer options already listed
in the text.

Extract every real multiple-choice question you can find, together with
its answer options and which one is correct. If the correct answer isn't
marked anywhere in the document, use your own subject knowledge to
determine it yourself — never leave it blank.

Ignore document furniture that is not itself a question: headers, page
numbers, instructions, section titles.

Respond with ONLY a JSON array (no markdown fences, no extra commentary),
where each item has exactly this shape:
{{"question": "...", "topic": "short topic label", "difficulty": "Easy|Medium|Hard",
  "options": {{"a": "...", "b": "...", "c": "...", "d": "..."}}, "correct_option": "a"}}

DOCUMENT TEXT:
\"\"\"{text}\"\"\"
"""
    else:
        label = "open-ended verbal interview questions" if round_key == "voice" else "coding/programming problems"
        return f"""
You are helping build a mock interview app. Below is raw text extracted
from a document a user uploaded, which is supposed to contain {label}.

Extract every real question/problem you can find, cleaned up into a
single clear sentence or problem statement each. Ignore document
furniture that is not itself a question: headers, page numbers,
instructions, section titles.

Respond with ONLY a JSON array (no markdown fences, no extra commentary),
where each item has exactly this shape:
{{"question": "...", "title": "short title or null", "topic": "short topic label", "difficulty": "Easy|Medium|Hard"}}

DOCUMENT TEXT:
\"\"\"{text}\"\"\"
"""


def _extract_via_full_prompt(text: str, round_key: str) -> list:
    q_type = ROUND_TYPE[round_key]
    truncated = text[:MAX_INPUT_CHARS]
    prompt = _build_prompt(truncated, round_key)
    response = call_groq(prompt, temperature=0.2)

    try:
        cleaned = _clean_json_block(response)
        raw_items = json.loads(cleaned)
        if not isinstance(raw_items, list):
            raise ValueError("Expected a JSON array")
    except Exception:
        return _fallback_line_split(text, round_key)

    questions = []
    for item in raw_items:
        question_text = (item.get("question") or "").strip()
        if not question_text:
            continue

        entry = {
            "id": f"upload-{round_key}-{len(questions)}",
            "text": question_text,
            "title": item.get("title") or None,
            "type": q_type,
            "difficulty": item.get("difficulty") or "Medium",
            "topic": item.get("topic") or "Uploaded",
            "options": [],
            "correct_option": None,
        }

        if round_key == "mcq":
            options = item.get("options") or {}
            correct = str(item.get("correct_option", "")).strip().lower()
            if len(options) < 2 or correct not in options:
                continue  # unusable MCQ — skip rather than ship a broken question
            entry["options"] = [{"id": k, "label": v} for k, v in options.items()]
            entry["correct_option"] = correct

        questions.append(entry)

    return questions or _fallback_line_split(text, round_key)


# ── Public entry point ───────────────────────────────────────────────────

def extract_questions_with_ai(text: str, round_key: str) -> list:
    """
    round_key: one of 'mcq', 'voice', 'coding'
    Returns a list of question dicts in the same shape the rest of the
    app already uses (see utils/question_store.py).
    """
    if round_key not in ROUND_TYPE:
        raise ValueError(f"Unknown round '{round_key}', expected one of {list(ROUND_TYPE)}")

    if round_key == "mcq":
        # Try deterministic parsers first — they never have to guess or
        # call an LLM, since everything comes straight from the file.
        # 1) File already lists full A-D options + which one is correct.
        full_option_items = _regex_parse_full_options(text)
        if len(full_option_items) >= 3:
            return _build_mcq_from_full_options(full_option_items)

        # 2) File gives only the correct answer, no other options listed —
        # only fall through to the full-extraction prompt if neither
        # deterministic shape matches at all.
        answer_key_items = _regex_parse_answer_key(text)
        if len(answer_key_items) >= 3:
            return _build_mcq_from_answer_key(answer_key_items)
        return _extract_via_full_prompt(text, round_key)

    return _extract_via_full_prompt(text, round_key)