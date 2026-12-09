// ── Speak question using Edge TTS ─────────────────────────────────
async function speakText(text) {
    try {
        const response = await fetch('/speak', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        if (!response.ok) return startRecordingIfVoice();
        const blob = await response.blob();
        const audioUrl = URL.createObjectURL(blob);
        const audio = new Audio(audioUrl);
        audio.onended = () => startRecordingIfVoice();
        audio.play();
    } catch (err) {
        console.error("TTS Error:", err);
        startRecordingIfVoice();
    }
}

// ── Only auto-start mic for Voice questions ───────────────────────
function startRecordingIfVoice() {
    const voiceSection = document.getElementById('voice-section');
    if (voiceSection && voiceSection.style.display !== 'none') {
        startRecording();
    }
}

// ── Display + speak question ──────────────────────────────────────
function displayQuestion(data, shouldSpeak = true) {
    const text = typeof data === 'string' ? data : data.next_question || data.question || '';
    const qType = typeof data === 'object' ? (data.question_type || 'Voice') : 'Voice';
    const options = typeof data === 'object' ? (data.options || []) : [];
    const roundLabel = typeof data === 'object' ? data.round_label : null;
    const qNum = typeof data === 'object' ? data.question_number : null;
    const total = typeof data === 'object' ? data.total_questions : null;

    // Update question text
    const questionBox = document.getElementById('question-text');
    if (questionBox) questionBox.innerText = text;

    // Show correct input section
    if (typeof showQuestionSection === 'function') {
        showQuestionSection(qType, options);
    }

    // Update progress
    if (typeof updateProgress === 'function' && roundLabel) {
        updateProgress(roundLabel, qNum, total);
    }

    // Speak
    if (shouldSpeak && text && text !== "GENERATING_ASYNC_PROJECT_Q") {
        speakText(text);
    }
}

// ── Recording ─────────────────────────────────────────────────────
let mediaRecorder = null;
let audioChunks = [];
let recordingStream = null;

async function startRecording() {
    try {
        recordingStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(recordingStream);
        audioChunks = [];

        mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) audioChunks.push(e.data); };
        mediaRecorder.onstop = async () => {
            const blob = new Blob(audioChunks, { type: 'audio/webm' });
            await transcribeAndSubmit(blob);
        };

        mediaRecorder.start();

        const statusEl = document.getElementById('recording-status');
        if (statusEl) statusEl.innerText = "🎙️ Recording... Click Stop when done.";

        document.getElementById('stop-btn').style.display = 'inline-block';
        document.getElementById('start-btn').style.display = 'none';

    } catch (err) {
        console.error("Mic error:", err);
        alert("Microphone access denied. Please allow mic access.");
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
        recordingStream.getTracks().forEach(t => t.stop());
        const statusEl = document.getElementById('recording-status');
        if (statusEl) statusEl.innerText = "⏳ Processing your answer...";
        document.getElementById('stop-btn').style.display = 'none';
    }
}

// ── Transcribe → Submit ───────────────────────────────────────────
async function transcribeAndSubmit(audioBlob) {
    try {
        const formData = new FormData();
        formData.append('audio_file', audioBlob, 'recording.webm');

        const transcribeRes = await fetch('/transcribe_audio', { method: 'POST', body: formData });
        const transcribeData = await transcribeRes.json();

        if (transcribeData.error) { showError("Transcription failed: " + transcribeData.error); return; }

        const transcript = transcribeData.transcript;
        const transcriptEl = document.getElementById('transcript-text');
        if (transcriptEl) transcriptEl.innerText = `You said: "${transcript}"`;

        await submitAnswer(transcript);

    } catch (err) {
        showError("Error: " + err.message);
    }
}

// ── Submit answer (MCQ option, voice transcript, or code) ─────────
async function submitAnswer(answer) {
    try {
        const res = await fetch('/submit_answer', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ answer })
        });
        const data = await res.json();

        // Server rejected an empty/invalid answer (e.g. no MCQ option
        // picked) — re-show the same question with an error instead of
        // advancing or polling for feedback that was never generated.
        if (data.status === 'invalid_answer') {
            showError(data.error || "Please answer the question before continuing.");
            displayQuestion(data, false);
            return;
        }

        if (data.status === 'done' || data.status === 'round_complete') {
            if (data.status === 'round_complete') {
                // Speak round intro then continue
                await speakTextAndWait(data.next_question);
                return;
            }
            await getFinalSummary();
            return;
        }

        if (data.next_question === "GENERATING_ASYNC_PROJECT_Q") {
            pollForUpdate();
            return;
        }

        displayQuestion(data, data.speak);
        setTimeout(pollForFeedback, 2000);

    } catch (err) {
        showError("Submit error: " + err.message);
    }
}

// ── Speak and wait for completion ────────────────────────────────
function speakTextAndWait(text) {
    return new Promise(async (resolve) => {
        try {
            const res = await fetch('/speak', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text })
            });
            const blob = await res.blob();
            const audio = new Audio(URL.createObjectURL(blob));
            audio.onended = resolve;
            audio.play();
        } catch {
            resolve();
        }
    });
}

// ── Poll for async feedback ───────────────────────────────────────
async function pollForFeedback() {
    try {
        const res = await fetch('/get_async_update');
        const data = await res.json();

        if (data.feedback) {
            const feedbackEl = document.getElementById('feedback-text');
            const feedbackBox = document.getElementById('feedback-box');
            if (feedbackEl) feedbackEl.innerText = data.feedback;
            if (feedbackBox) feedbackBox.style.display = 'block';
        }

        if (data.next_question) displayQuestion(data, data.speak);
    } catch (err) {
        console.error("Poll error:", err);
    }
}

// ── Poll for async project question ──────────────────────────────
function pollForUpdate() {
    const interval = setInterval(async () => {
        try {
            const res = await fetch('/get_async_update');
            const data = await res.json();
            if (data.next_question) {
                clearInterval(interval);
                displayQuestion(data, data.speak);
            }
        } catch { clearInterval(interval); }
    }, 1500);
}

// ── Final summary ─────────────────────────────────────────────────
async function getFinalSummary() {
    document.getElementById('interview-section').style.display = 'none';
    try {
        const res = await fetch('/get_final_summary');
        const data = await res.json();
        document.getElementById('summary-section').innerHTML = data.final_output;
        speakText("Interview complete. Thank you for participating. Here is your result.");
    } catch (err) {
        console.error("Summary error:", err);
    }
}

// ── Show error ────────────────────────────────────────────────────
function showError(msg) {
    const el = document.getElementById('recording-status');
    if (el) el.innerText = "❌ " + msg;
    console.error(msg);
}

// ── Start interview ───────────────────────────────────────────────
async function startInterview() {
    try {
        const jwt_token = localStorage.getItem("token") || "";
        const schedule_id = localStorage.getItem("schedule_id") || "";

        const res = await fetch('/start_interview', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ schedule_id, jwt_token })
        });
        const data = await res.json();

        document.getElementById('start-section').style.display = 'none';
        document.getElementById('interview-section').style.display = 'block';

        displayQuestion(data, data.speak);

    } catch (err) {
        showError("Failed to start interview.");
    }
}

// ── Event listeners ───────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('start-interview-btn')?.addEventListener('click', startInterview);
    document.getElementById('start-btn')?.addEventListener('click', startRecording);
    document.getElementById('stop-btn')?.addEventListener('click', stopRecording);
});