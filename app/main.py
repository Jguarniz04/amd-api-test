from fastapi import FastAPI, UploadFile, File, Request
import io
import json
import re
import wave
import subprocess
import tempfile
import time
import logging
import unicodedata

from vosk import Model, KaldiRecognizer
import webrtcvad

# =====================================================
# CONFIG
# =====================================================

MAX_ANALYSIS_SECONDS = 3
VAD_MODE = 1
VOSK_MODEL_PATH = "/opt/amd-api/models/vosk-es"

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("amd-api")

# =====================================================
# APP
# =====================================================

app = FastAPI(title="AMD AI - STT + VAD")
model = Model(VOSK_MODEL_PATH)

# =====================================================
# BUZON PATTERNS
# =====================================================

BUZON_KEYWORDS = [
    r"deje su mensaje",
    r"despues del tono",
    r"gracias por llamar",
    r"no se encuentra disponible",
    r"lo sentimos",
    r"mensaje sera guardado",
    r"buzon"
]

# =====================================================
# TEXT
# =====================================================

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text

def is_voicemail_text(text: str) -> bool:
    for pattern in BUZON_KEYWORDS:
        if re.search(pattern, text):
            return True
    return False

# =====================================================
# AUDIO
# =====================================================

def convert_to_pcm16(audio_bytes: bytes) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".in") as f_in, \
         tempfile.NamedTemporaryFile(suffix=".wav") as f_out:

        f_in.write(audio_bytes)
        f_in.flush()

        subprocess.run([
            "ffmpeg", "-y",
            "-i", f_in.name,
            "-ar", "16000",
            "-ac", "1",
            "-f", "wav",
            f_out.name
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        with open(f_out.name, "rb") as f:
            return f.read()

def trim_audio_seconds(audio_bytes: bytes, seconds: float) -> bytes:
    with wave.open(io.BytesIO(audio_bytes), 'rb') as wf:
        rate = wf.getframerate()
        frames = wf.readframes(int(rate * seconds))

    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(frames)

    return buffer.getvalue()

# =====================================================
# VAD
# =====================================================

def analyze_vad(audio_bytes: bytes):
    wf = wave.open(io.BytesIO(audio_bytes), 'rb')
    sample_rate = wf.getframerate()
    n_frames = wf.getnframes()
    audio = wf.readframes(n_frames)

    vad = webrtcvad.Vad(VAD_MODE)

    frame_ms = 30
    frame_size = int(sample_rate * frame_ms / 1000) * 2

    voice_frames = 0
    total_frames = 0

    for i in range(0, len(audio), frame_size):
        frame = audio[i:i+frame_size]
        if len(frame) < frame_size:
            break
        total_frames += 1
        if vad.is_speech(frame, sample_rate):
            voice_frames += 1

    total_seconds = n_frames / sample_rate
    voice_ratio = voice_frames / total_frames if total_frames else 0
    voice_seconds = voice_ratio * total_seconds
    silence_seconds = total_seconds - voice_seconds

    return {
        "total_seconds": round(total_seconds, 2),
        "voice_seconds": round(voice_seconds, 2),
        "silence_seconds": round(silence_seconds, 2),
        "voice_ratio": round(voice_ratio, 3)
    }

# =====================================================
# STT
# =====================================================

def transcribe_vosk(audio_bytes: bytes):
    wf = wave.open(io.BytesIO(audio_bytes), 'rb')
    rec = KaldiRecognizer(model, wf.getframerate())

    text = ""

    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            res = json.loads(rec.Result())
            text += " " + res.get("text", "")

    final = json.loads(rec.FinalResult())
    text += " " + final.get("text", "")

    return text.strip()

# =====================================================
# SCORING (motor principal)
# =====================================================

def compute_scores(vad_result: dict, transcription: str):

    text = normalize_text(transcription)
    words = text.split()
    word_count = len(words)

    voice_ratio = vad_result.get("voice_ratio", 0)
    voice_seconds = vad_result.get("voice_seconds", 0)

    words_per_second = word_count / voice_seconds if voice_seconds > 0 else 0

    machine = 0
    if voice_ratio < 0.2: machine += 0.5
    if voice_seconds < 0.8: machine += 0.3
    if word_count == 0: machine += 0.2

    voicemail = 0
    if voice_ratio > 0.7: voicemail += 0.3
    if word_count > 6: voicemail += 0.3
    if words_per_second > 2: voicemail += 0.2
    if is_voicemail_text(text): voicemail += 0.4

    human = 0
    if 0.3 <= voice_ratio <= 0.7: human += 0.3
    if 1 <= word_count <= 5: human += 0.3
    if words_per_second < 2: human += 0.2

    return {
        "machine": round(machine, 3),
        "voicemail": round(voicemail, 3),
        "human": round(human, 3),
        "words_per_second": round(words_per_second, 2),
        "word_count": word_count
    }

def classify_by_score(scores: dict):
    core = {k: v for k, v in scores.items() if k in ["machine","voicemail","human"]}
    return max(core, key=core.get).upper()

def final_classification(scores, transcription, vad_result):

    text = normalize_text(transcription)
    word_count = len(text.split())
    voice_ratio = vad_result["voice_ratio"]

    # --- Regla fuerte de voicemail ---
    if is_voicemail_text(text):
        return "VOICEMAIL"

    if word_count >= 6 and voice_ratio > 0.8:
        return "VOICEMAIL"

    # --- Machine (silencio / ruido) ---
    if scores["machine"] > 0.6:
        return "MACHINE"

    # --- Caso humano ---
    if word_count <= 4:
        return "HUMAN"

    # fallback
    if scores["human"] >= scores["voicemail"]:
        return "HUMAN"

    return "NOT-SURE"

# =====================================================
# ENDPOINT
# =====================================================

@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze(request: Request, file: UploadFile = File(...)):

    start_total = time.perf_counter()

    audio_bytes = await file.read()
    audio_bytes = convert_to_pcm16(audio_bytes)
    audio_bytes = trim_audio_seconds(audio_bytes, MAX_ANALYSIS_SECONDS)

    # ---- VAD
    t0 = time.perf_counter()
    vad_result = analyze_vad(audio_bytes)
    vad_time = time.perf_counter() - t0

    # ---- STT
    t1 = time.perf_counter()
    transcription = transcribe_vosk(audio_bytes)
    stt_time = time.perf_counter() - t1

    # ---- SCORE
    scores = compute_scores(vad_result, transcription)
    ###classification = classify_by_score(scores)
    classification = final_classification(scores, transcription, vad_result)

    total_time = time.perf_counter() - start_total

    logger.info(
        f"IP={request.client.host} | "
        f"class={classification} | "
        f"time={total_time:.3f}s | "
        f"VAD={vad_time:.3f}s | STT={stt_time:.3f}s | "
        f"ratio={vad_result['voice_ratio']} | "
        f"wps={scores['words_per_second']}"
    )

    return {
        "status": "ok",
        "classification": classification,
        "transcription": transcription,
        "vad": vad_result,
        "scores": scores,
        "metrics": {
            "vad_time_sec": round(vad_time, 4),
            "stt_time_sec": round(stt_time, 4),
            "total_time_sec": round(total_time, 4),
            "analysis_window_sec": MAX_ANALYSIS_SECONDS
        },
        "filename": file.filename
    }