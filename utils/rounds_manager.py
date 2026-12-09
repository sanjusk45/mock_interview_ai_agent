# utils/rounds_manager.py
"""
Manages 3-round interview structure:
Round 1 → MCQ (up to 30 questions)
Round 2 → Voice (up to 10 questions)
Round 3 → Coding (up to 5 questions)
"""

import random

ROUND_CONFIG = {
    1: {"type": "MCQ",    "label": "Round 1 — MCQ",    "max": 30},
    2: {"type": "Voice",  "label": "Round 2 — Voice",  "max": 10},
    3: {"type": "Coding", "label": "Round 3 — Coding", "max": 5},
}

# Per-round time limit, in seconds. Enforced both server-side (submit_answer
# force-completes a round once its deadline has passed) and client-side (the
# React panel shows a live countdown and calls /timeout_round at zero) so a
# slow/idle student can’t sit in a round indefinitely.
ROUND_DURATIONS_SEC = {
    1: 30 * 60,  # MCQ — 30 minutes
    2: 20 * 60,  # Voice — 20 minutes
    3: 60 * 60,  # Coding — 1 hour
}

_CANONICAL_INTERVIEW_TYPES = ["MCQ", "Voice", "Coding", "Technical", "Conceptual", "Full"]
_CANONICAL_QUESTION_TYPES = ["MCQ", "Voice", "Coding"]

def normalize_interview_type(value: str) -> str:
    """
    Case-insensitively map a raw interview-type string ("mcq", "MCQ", "Mcq",
    "voice", etc.) to its canonical form. Plain `.title()` looks like it'd
    do this, but `"MCQ".title()` produces `"Mcq"` — which then fails every
    downstream `== "MCQ"` check in split_questions_into_rounds() and
    types_needed_for_interview(), silently emptying every round. Always
    normalize through this function instead of calling .title() directly.
    """
    value = (value or "").strip()
    for canonical in _CANONICAL_INTERVIEW_TYPES:
        if value.lower() == canonical.lower():
            return canonical
    return value.title()  # unknown value — best-effort fallback, not relied on for matching

def normalize_question_type(value: str) -> str:
    """Same normalization, for a single question's `type` field."""
    value = (value or "").strip()
    for canonical in _CANONICAL_QUESTION_TYPES:
        if value.lower() == canonical.lower():
            return canonical
    return value.title()

def _mix_across_topics(questions: list, limit: int, rng: random.Random) -> list:
    """
    Picks up to `limit` questions out of `questions`, round-robining one
    question at a time across every distinct `topic` present in the list
    (each topic's own questions pre-shuffled, and the topic turn-order
    shuffled too), instead of just taking the first `limit` in whatever
    order they arrived in.

    Why this exists: a domain like "Python" can have several topics under
    it — e.g. Topic 1 with 30 MCQs, Topic 2 with 50 MCQs, Topic 3, 4, 5...
    The old code did `[q for q in questions if q["type"] == "MCQ"][:30]`,
    which — since questions come back from the API grouped topic-by-topic —
    meant Round 1 silently ended up being nothing but Topic 1's 30
    questions; Topics 2-5 never got a chance to appear no matter how many
    questions they had. Round-robining across topics first means every
    topic under the domain gets a fair, interleaved shot at the round, and
    the student sees a genuinely mixed set instead of one topic's block.

    `rng` is a *per-call* random.Random instance (see split_questions_into_
    rounds) rather than the shared `random` module-level functions. That
    matters once several students start the interview at the same moment:
    Flask handles those /start_interview requests concurrently, and every
    one of them calls this function. If they all drew from the one global
    random generator, their shuffles would be interleaving draws from the
    same shared, mutating sequence — still "random" but with the students'
    outcomes entangled with each other's timing, not independent. A fresh
    Random() per student, seeded from OS entropy, means each student's mix
    is generated independently of what any other student's request is
    doing at that same instant, and never blocks on / races with theirs.
    """
    if limit <= 0 or not questions:
        return []

    by_topic = {}
    for q in questions:
        by_topic.setdefault(q.get("topic", "General"), []).append(q)

    topic_names = list(by_topic.keys())
    rng.shuffle(topic_names)  # which topic "goes first" varies each time too
    queues = {name: rng.sample(by_topic[name], len(by_topic[name])) for name in topic_names}

    mixed = []
    while len(mixed) < limit and any(queues.values()):
        for name in topic_names:
            if not queues[name]:
                continue
            mixed.append(queues[name].pop(0))
            if len(mixed) == limit:
                break

    return mixed


def split_questions_into_rounds(questions: list, interview_type: str) -> dict:
    """
    Split fetched questions into rounds based on interview type. Each
    round's questions are mixed across topics first (see
    _mix_across_topics) so a multi-topic domain doesn't just hand the
    round one topic's questions.

    A brand-new random.Random() is created *here*, once per call — i.e.
    once per student per interview start — and handed down to every
    _mix_across_topics() call below. That keeps this student's three
    rounds internally consistent while staying completely independent of
    any other student's simultaneous /start_interview call (see the
    docstring on _mix_across_topics for why that matters when 10 students
    all start at once).
    Returns: { 1: [...], 2: [...], 3: [...] }
    """
    rounds = {1: [], 2: [], 3: []}
    rng = random.Random()  # fresh, OS-seeded generator for this one student/session

    mcq_pool = [q for q in questions if q["type"] == "MCQ"]
    voice_pool = [q for q in questions if q["type"] == "Voice"]
    coding_pool = [q for q in questions if q["type"] == "Coding"]

    if interview_type == "MCQ":
        rounds[1] = _mix_across_topics(mcq_pool, ROUND_CONFIG[1]["max"], rng)

    elif interview_type == "Voice":
        rounds[2] = _mix_across_topics(voice_pool, ROUND_CONFIG[2]["max"], rng)

    elif interview_type == "Coding":
        rounds[3] = _mix_across_topics(coding_pool, ROUND_CONFIG[3]["max"], rng)

    elif interview_type == "Technical":
        rounds[1] = _mix_across_topics(mcq_pool, ROUND_CONFIG[1]["max"], rng)
        rounds[3] = _mix_across_topics(coding_pool, ROUND_CONFIG[3]["max"], rng)

    elif interview_type == "Conceptual":
        rounds[1] = _mix_across_topics(mcq_pool, ROUND_CONFIG[1]["max"], rng)
        rounds[2] = _mix_across_topics(voice_pool, ROUND_CONFIG[2]["max"], rng)

    else:
        # Full interview — all 3 rounds
        rounds[1] = _mix_across_topics(mcq_pool, ROUND_CONFIG[1]["max"], rng)
        rounds[2] = _mix_across_topics(voice_pool, ROUND_CONFIG[2]["max"], rng)
        rounds[3] = _mix_across_topics(coding_pool, ROUND_CONFIG[3]["max"], rng)

    return rounds


def get_active_rounds(rounds: dict) -> list:
    """Returns list of round numbers that have questions."""
    return [r for r in [1, 2, 3] if rounds.get(r)]


def should_speak(question_type: str) -> bool:
    """
    MCQ is a click-to-select round, not a spoken one — the student reads
    the question and options and clicks an answer, so there's nothing to
    narrate aloud. Voice and Coding rounds are genuinely spoken/verbal, so
    those still get TTS.
    """
    return question_type != "MCQ"


def types_needed_for_interview(interview_type: str) -> list:
    """
    Which question types a given schedule type actually needs — mirrors the
    branching in split_questions_into_rounds(). Used by the fallback
    generator so an "MCQ" interview with an empty question bank generates
    MCQ questions (not a hardcoded "Voice" set unrelated to what was asked
    for).
    """
    mapping = {
        "MCQ": ["MCQ"],
        "Voice": ["Voice"],
        "Coding": ["Coding"],
        "Technical": ["MCQ", "Coding"],
        "Conceptual": ["MCQ", "Voice"],
    }
    return mapping.get(interview_type, ["MCQ", "Voice", "Coding"])


def get_round_intro_text(round_num: int) -> str:
    """Returns intro text AI speaks before each round (Voice/Coding only — MCQ is click-based, see should_speak())."""
    intros = {
        1: "Round 1 begins now. Read each question and click the option you think is correct.",
        2: "Round 2 begins now. You will answer spoken questions. Take your time and explain your answers clearly.",
        3: "Round 3 begins now. You will solve coding problems. Think out loud as you write your solution.",
    }
    return intros.get(round_num, f"Round {round_num} begins now.")


def calculate_round_scores(all_scores: dict) -> dict:
    """
    Calculate average score per round.
    all_scores: { 1: [8,7,9,...], 2: [6,7,...], 3: [8,9,...] }
    Returns: { 1: 8.0, 2: 6.5, 3: 8.5, "overall": 7.67 }
    """
    result = {}
    all_values = []

    for round_num, scores in all_scores.items():
        if scores:
            avg = sum(scores) / len(scores)
            result[round_num] = round(avg, 2)
            all_values.extend(scores)
        else:
            result[round_num] = 0

    result["overall"] = round(sum(all_values) / len(all_values), 2) if all_values else 0
    return result