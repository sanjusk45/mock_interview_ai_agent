# app/utils/llm_utils.py
import os
import requests
import re
from dotenv import load_dotenv

load_dotenv()

# SECURITY FIX: this key used to be hardcoded directly in source (and was
# therefore exposed to anyone with repo access / in git history). It now
# reads from the environment, same as app.py already does elsewhere.
# ⚠️ Rotate/revoke the old hardcoded key in your Groq dashboard — treat it
# as compromised since it was committed to source.
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

# ── Base Groq call ────────────────────────────────────────────────
def call_groq(prompt: str, temperature: float = 0.2) -> str:
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature
    }
    try:
        res = requests.post(GROQ_URL, json=payload, headers=headers, timeout=15)
        if res.status_code == 200:
            return res.json()['choices'][0]['message']['content'].strip()
        return f"Error: {res.status_code}"
    except requests.exceptions.Timeout:
        return "Timeout. Please try again."
    except Exception as e:
        return f"Error: {str(e)}"


# ── 1. MCQ Auto-Scoring (no LLM needed) ──────────────────────────
def score_mcq(selected_option: str, correct_option: str) -> dict:
    """
    Score MCQ answer by comparing selected vs correct option.
    No LLM call needed — instant scoring.
    """
    is_correct = selected_option.strip().lower() == correct_option.strip().lower()
    score = 10 if is_correct else 0
    return {
        "score": score,
        "result": "PASS" if is_correct else "FAIL",
        "feedback": "Correct answer!" if is_correct else f"Wrong. Correct answer was: {correct_option}",
        "type": "mcq"
    }


# ── 2. Voice/Text Answer Evaluation ──────────────────────────────
def evaluate_voice_answer(question: str, answer: str, topic: str = "General", reference_answer: str = None) -> dict:
    """
    Evaluate a voice/text answer using Groq LLM.
    Returns score, result, feedback.
    """
    reference_block = (
        f'\n    Model Answer (for your reference — use it to judge correctness, don\'t require an exact match): "{reference_answer}"\n'
        if reference_answer else ""
    )
    prompt = f"""
    You are an expert technical interviewer evaluating a candidate's answer.
    
    Topic: {topic}
    Question: "{question}"
    Candidate's Answer: "{answer}"
    {reference_block}
    Evaluate the response carefully. Strictly follow this exact format:
    
    Score: X/10
    Result: PASS or FAIL
    Feedback: [One concise constructive sentence]
    
    Rules:
    - X is a number from 1 to 10
    - PASS if score >= 6, FAIL if score < 6
    - Feedback must be one sentence only
    """
    response = call_groq(prompt)

    try:
        score_match = re.search(r"Score:\s*(\d+)\s*/10", response, re.IGNORECASE)
        result_match = re.search(r"Result:\s*(PASS|FAIL)", response, re.IGNORECASE)
        feedback_match = re.search(r"Feedback:\s*(.+)", response, re.IGNORECASE)

        score = int(score_match.group(1)) if score_match else 5
        result = result_match.group(1).upper() if result_match else ("PASS" if score >= 6 else "FAIL")
        feedback = feedback_match.group(1).strip() if feedback_match else response

        return {
            "score": score,
            "result": result,
            "feedback": feedback,
            "raw": response,
            "type": "voice"
        }
    except Exception as e:
        return {"score": 5, "result": "PASS", "feedback": response, "type": "voice"}


# ── 3. Coding Answer Evaluation ───────────────────────────────────
def evaluate_code(question: str, code: str, language: str = "python", reference_answer: str = None) -> dict:
    """
    Evaluate a coding answer using Groq LLM.
    Checks correctness, efficiency, and code quality.
    """
    if not code.strip():
        return {
            "score": 0,
            "result": "FAIL",
            "feedback": "No code was submitted.",
            "type": "coding"
        }

    reference_block = (
        f'\n    Reference Solution (for your reference — the candidate\'s code doesn\'t need to match it exactly, just be correct):\n    ```{language}\n    {reference_answer}\n    ```\n'
        if reference_answer else ""
    )
    prompt = f"""
    You are an expert software engineer evaluating a coding interview answer.
    
    Question: "{question}"
    Language: {language}
    Candidate's Code:
    ```{language}
    {code}
    ```
    {reference_block}
    Evaluate based on:
    1. Correctness — does the code solve the problem?
    2. Efficiency — is the time/space complexity reasonable?
    3. Code quality — is it clean and readable?
    
    Strictly follow this exact format:
    
    Score: X/10
    Result: PASS or FAIL
    Correctness: [one sentence]
    Efficiency: [one sentence]
    Feedback: [one overall sentence]
    
    Rules:
    - X is a number from 1 to 10
    - PASS if score >= 6, FAIL if score < 6
    """
    response = call_groq(prompt, temperature=0.1)

    try:
        score_match = re.search(r"Score:\s*(\d+)\s*/10", response, re.IGNORECASE)
        result_match = re.search(r"Result:\s*(PASS|FAIL)", response, re.IGNORECASE)
        feedback_match = re.search(r"Feedback:\s*(.+)", response, re.IGNORECASE)

        score = int(score_match.group(1)) if score_match else 5
        result = result_match.group(1).upper() if result_match else ("PASS" if score >= 6 else "FAIL")
        feedback = feedback_match.group(1).strip() if feedback_match else response

        return {
            "score": score,
            "result": result,
            "feedback": feedback,
            "raw": response,
            "type": "coding"
        }
    except Exception as e:
        return {"score": 5, "result": "PASS", "feedback": response, "type": "coding"}


# ── 4. Dynamic Question Generation ───────────────────────────────
def generate_questions(topic: str, difficulty: str = "Medium", count: int = 5, q_type: str = "Voice") -> list:
    """
    Generate interview questions dynamically from topic name.
    Used as fallback when DB has no questions.
    """
    # Plain text generation has no way to carry MCQ options/correct_option,
    # which made generated MCQ fallback questions unanswerable (no options
    # to select from). Route MCQ generation through its own JSON-structured
    # generator instead.
    if q_type == "MCQ":
        return generate_mcq_questions(topic, difficulty, count)

    prompt = f"""
    You are an expert technical interviewer.
    Generate exactly {count} interview questions for the topic: "{topic}"
    Difficulty: {difficulty}
    Question Type: {q_type}
    
    Rules:
    - Return ONLY the questions, one per line
    - No numbering, no bullets, no extra text
    - Each question must be clear and specific
    - Questions should match {difficulty} difficulty level
    """
    response = call_groq(prompt, temperature=0.7)

    questions = []
    for line in response.strip().split('\n'):
        line = line.strip()
        # Remove numbering like "1." or "1)"
        line = re.sub(r'^\d+[\.\)]\s*', '', line)
        if line and len(line) > 10:
            questions.append({
                "id": f"gen-{len(questions)}",
                "text": line,
                "type": q_type,
                "difficulty": difficulty,
                "topic": topic,
                "generated": True
            })
    return questions[:count]


def generate_mcq_questions(topic: str, difficulty: str = "Medium", count: int = 5) -> list:
    """
    Generate MCQ fallback questions WITH real options and a correct_option —
    used when the DB has no MCQ questions for a topic.
    """
    import json

    prompt = f"""
    You are an expert technical interviewer. Generate exactly {count} multiple
    choice questions for the topic: "{topic}" at {difficulty} difficulty.

    Respond with ONLY a JSON array (no markdown, no extra text), where each
    item has this exact shape:
    {{"question": "...", "options": {{"a": "...", "b": "...", "c": "...", "d": "..."}}, "correct_option": "a"}}
    """
    response = call_groq(prompt, temperature=0.5)

    try:
        cleaned = response.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(json)?", "", cleaned).rstrip("`").strip()
        raw_items = json.loads(cleaned)
    except Exception:
        return []

    questions = []
    for item in raw_items[:count]:
        options = item.get("options") or {}
        correct = str(item.get("correct_option", "")).strip().lower()
        if not item.get("question") or len(options) < 2 or correct not in options:
            continue
        questions.append({
            "id": f"gen-mcq-{len(questions)}",
            "text": item["question"],
            "type": "MCQ",
            "difficulty": difficulty,
            "topic": topic,
            "options": [{"id": k, "label": v} for k, v in options.items()],
            "correct_option": correct,
            "generated": True,
        })
    return questions


# ── 5. Simplify Question ──────────────────────────────────────────
def simplify_question(question: str) -> str:
    """
    Rephrase a confusing question in simpler terms.
    """
    prompt = f"""
    The candidate did not understand this interview question: "{question}"
    Rephrase it in extremely simple, beginner-friendly English.
    Keep to 2 sentences max and ask them to try answering again.
    Return ONLY the rephrased question, no extra text.
    """
    return call_groq(prompt)


# ── 6. Generate Follow-up Question ───────────────────────────────
def generate_followup(question: str, answer: str) -> str:
    """
    Generate a follow-up question based on candidate's answer.
    """
    prompt = f"""
    The candidate was asked: "{question}"
    They answered: "{answer}"
    Generate ONE sharp technical follow-up question based on their answer.
    Return ONLY the question text, no extra text.
    """
    return call_groq(prompt, temperature=0.5)


# ── 7. Smart Evaluate (auto-detect question type) ─────────────────
def smart_evaluate(
    question: str,
    answer: str,
    q_type: str = "Voice",
    topic: str = "General",
    correct_option: str = None,
    language: str = "python",
    reference_answer: str = None
) -> dict:
    """
    Auto-detects question type and uses the right evaluation method.
    """
    q_type = q_type.upper()

    if q_type == "MCQ":
        if correct_option:
            return score_mcq(answer, correct_option)
        else:
            # No correct answer stored — use LLM to evaluate MCQ
            return evaluate_voice_answer(question, answer, topic)

    elif q_type == "CODING":
        return evaluate_code(question, answer, language, reference_answer)

    else:
        # Voice, Technical, Conceptual, Behavioral, Design
        return evaluate_voice_answer(question, answer, topic, reference_answer)