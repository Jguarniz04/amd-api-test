#!/usr/bin/env python3
"""
AMD API Stream v8
Base: v7 (ARI-compatible)

Fixes vs v5:

  FIX 9 - SILENCE classification broken with ARI audio
           With EAGI/FD3, silent calls had voice_ratio=0.0 exactly.
           With ARI snoop+bridge, the first ~6 frames of every call have
           VAD=1 due to connection establishment noise, giving voice_ratio>0
           even on completely silent calls. The old check (voice_ratio==0.0)
           never triggered → silent calls fell through to MACHINE.
           Fix: use avg_voice_rms < MIN_VOICE_RMS as the silence guard instead
           of voice_ratio==0.0. Also lowered the elapsed threshold from 2.5s
           to 1.5s so silence is detected faster.

  FIX 10 - AUDIO_GAIN recalibrated for ARI
           With EAGI/FD3, audio arrived at low volume (carrier voicemails
           ~rms 200-800 on raw PCM) so gain x3 was necessary.
           With ARI snoop, audio arrives already at full ulaw-decoded level
           (rms 500-17000+ as seen in MAR033 logs). Gain x3 clips the signal
           and distorts Vosk input — explains words=0 throughout all ARI tests.
           Fix: AUDIO_GAIN = 1 (no amplification) for ARI mode.
           If needed for quiet voicemails, can be raised to 1.5 max.
           The resampler (8k→16k for Vosk) is retained — only gain changes.

Fixes vs v6:

  FIX 11 - should_decide gate: block HUMAN when voice_ratio >= 0.85
           The scorer can reach score_human >= 0.30 with vr=1.0 if
           word_count is in range 1-6 and wps is near 2.0 — both conditions
           that apply equally to the opening of a voicemail greeting.
           Fix: require voice_ratio < 0.85 for HUMAN in should_decide.
           voice_seconds > 2.0 (existing) remains the safety net for any
           genuinely talkative human with sustained voice.

  FIX 12 - Scorer: add voicemail weight for high-vr + short text (1-4 words)
           With vr >= 0.85 and only 1-4 words transcribed, the audio pattern
           is consistent with a voicemail still in its opening sentence.
           Human greetings at this vr level are rare — they would need to
           speak continuously without any pause (pvsil=0ms throughout).
           Fix: scores["voicemail"] += 0.25 when vr >= 0.85 and 1 <= wc <= 4
           and voice_seconds >= 0.5. wc=0 excluded: no-text cases are handled
           by the existing high_vr_no_text path.
           Combined with vm += 0.25 from vr > 0.70, this gives vm=0.50 which
           exceeds the 0.45 threshold and beats human=0.45, routing correctly
           to VOICEMAIL.

  FIX 13 - Score logging added to decision line
           scores dict is now logged at the moment of each decision so
           the vm/human/machine breakdown is visible in the log for auditing.
"""

from fastapi import FastAPI, WebSocket, Query
from starlette.websockets import WebSocketDisconnect
import json
import time
import logging
import re
import unicodedata
import audioop
import threading
from typing import Optional
from collections import defaultdict, deque

from vosk import Model, KaldiRecognizer
import webrtcvad

# =====================================================
# CONFIG
# =====================================================

SAMPLE_RATE     = 8000
FRAME_MS        = 20
FRAME_BYTES     = 320

MAX_SECONDS          = 6.0   # Hard timeout
MIN_DECISION_SECONDS = 1.5   # Do not decide before this (active time)
VOSK_WARMUP_SECONDS  = 1.2   # Do not decide HUMAN on empty text before this

# Skip: 0ms - Playback(Alo) is sent TX only, FD3 receives RX (destination audio) only
# No skip needed - VAD handles initial silence naturally
SKIP_INITIAL_MS     = 0
SKIP_INITIAL_FRAMES = SKIP_INITIAL_MS // FRAME_MS   # 0 frames

# FIX 10: Audio gain recalibrated for ARI.
# EAGI/FD3: carrier voicemails arrive at rms~200-800 → needed x3 boost.
# ARI snoop: audio arrives at full ulaw-decoded level (rms~500-17000+).
# Gain x3 on ARI clips PCM16 and distorts Vosk input → words=0.
# Set to 1 (no amplification). Raise to max 1.5 only if quiet voicemails appear.
AUDIO_GAIN = 1
VAD_MODE   = 2   # more aggressive: filters background noise (was 1 — caused ruido ambiente FP)

# FIX 8: After-greeting silence threshold (mirrors Asterisk AMD afterGreetingSilence)
# If silence >= this after first voice detected -> HUMAN
# Asterisk default is 800ms, we use 600ms to be slightly faster
AFTER_GREETING_SILENCE_MS = 400  # lowered from 600: human pauses are ~200-400ms

# RMS energy guard for after_greeting_silence
# Minimum peak RMS (on amplified audio) required to consider voice real
# Calibrated with AUDIO_GAIN=3:
#   mic contact noise (MAR029): peak_rms ~ 250-400  → below threshold → blocked
#   real human voice:           peak_rms ~ 1500-9000 → passes
#   low-volume voicemail:       peak_rms ~ 600-3000  → passes
# Set conservatively at 500 to avoid blocking quiet voices
MIN_VOICE_RMS = 500

VOSK_MODEL_PATH = "/opt/amd-api/models/vosk-es"
#VOSK_MODEL_PATH = "/opt/amd-api/models/vosk-model-es-0.42"

# =====================================================
# LOG
# =====================================================

_log_handler = logging.StreamHandler()
_log_handler.setFormatter(logging.Formatter(
    "%(asctime)s.%(msecs)03d | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
))
logging.basicConfig(level=logging.DEBUG, handlers=[_log_handler])
log = logging.getLogger("amd_api")

# =====================================================
# INIT
# =====================================================

app   = FastAPI()
model = Model(VOSK_MODEL_PATH)
vad   = webrtcvad.Vad(VAD_MODE)

# =====================================================
# METRICS STATE
# =====================================================

_metrics_lock          = threading.Lock()
_metrics_start_time    = time.time()
_active_connections    = 0
_total_calls           = 0
_results_count         = defaultdict(int)   # classification -> count
_decision_times        = deque(maxlen=100)  # last 100 decision times (seconds)
_errors                = 0

# =====================================================
# KEYWORDS
# =====================================================

BUZON_KEYWORDS_STRONG = [
    r"deje su mensaje",
    r"deje un mensaje",
    r"despues del tono",
    r"deje sus datos",
    r"no (se encuentra|esta) disponible",
    r"buzon de voz",
    r"casilla",                              # "su casilla alcanzo la capacidad maxima"
    r"mensaje de voz",
    r"mensaje sera (grabado|guardado)",
    r"al escuchar (el|la) (tono|senal)",
    r"en este momento no",
    r"fuera de (servicio|cobertura)",
    r"numero (marcado|llamado) no",
    r"lo sentimos",
    r"puede dejar",
    r"deje su",
    r"tono de (grabacion|espera)",
    r"(buzon|casilla).{0,20}(lleno|llena|completo|completa|capacidad)",  # "buzon lleno"
    r"capacidad maxima",                     # "alcanzo la capacidad maxima"
    r"borre (algunos|sus) mensajes",         # "por favor borre algunos mensajes"
    r"graba.{0,10}(nombre|motivo|mensaje)",  # "graba tu nombre y el motivo"
    r"no esta disponible",                   # "buzon de voz...no esta disponible"
    r"(te|se ha|has|han) comunicado",        # "te has comunicado con el buzon" / "se ha comunicado" / "te han comunicado con"
    # --- Vosk mishears of "despues del tono grabe su mensaje" ---
    # Vosk consistently transcribes "grabe" as "grave"/"grande" on low-quality audio
    r"comunicado con",                     # fragmento temprano de "se ha comunicado con el buzon"
    r"tono grav",                            # "tono grave" / "tono graven"
    r"el tono grav",                         # "el tono grave"
    r"en tono grav",                         # "en tono grave"
    r"desde el tono grav",                   # "desde el tono grave"
    r"gran(de)?.{0,5}(mensaje|tu)",          # "grande tu mensaje" / "gran y tu mensaje"
    r"bueno grande",                         # Vosk mishear of "tono grabe"
    r"de entono",                            # "de entonó" — mishear of "despues del tono"
    # --- English VM keywords (bot PBX / Asterisk VM in English) ---
    r"please leave (a|your) message",
    r"after the (tone|beep)",
    r"leave (a|your) message",
    r"not available",                        # "is not available, please leave..."
]

BUZON_KEYWORDS_WEAK = [
    r"gracias por llamar",
    r"por favor",
    r"comuniquese",
    r"intente (mas tarde|nuevamente|de nuevo)",
    r"dejar(le)? un mensaje",
    r"habla(r)? despues",
    r"en breve",
    r"a la brevedad",
]

# =====================================================
# TEXT UTILS
# =====================================================

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


def keyword_score(text: str):
    """Returns (is_strong_voicemail, weak_score_float)"""
    text = normalize_text(text)
    for pattern in BUZON_KEYWORDS_STRONG:
        if re.search(pattern, text):
            return True, 1.0
    weak = 0.0
    for pattern in BUZON_KEYWORDS_WEAK:
        if re.search(pattern, text):
            weak += 0.25
    return False, min(weak, 0.75)


# =====================================================
# FIX 3: Stateful resampler
# =====================================================

class Resampler8kTo16k:
    def __init__(self):
        self._state = None

    def convert(self, frame: bytes) -> bytes:
        converted, self._state = audioop.ratecv(
            frame, 2, 1, 8000, 16000, self._state
        )
        return converted


# =====================================================
# CLASSIFIER (same as v3)
# =====================================================

def classify(voice_ratio, voice_seconds, transcription, elapsed, avg_voice_rms=0):
    """
    Returns (classification, reason, scores_dict)

    Decision layers:
      1. Strong keyword  -> VOICEMAIL immediately
      2. Total silence   -> MACHINE
      3. Long continuous voice with words -> VOICEMAIL
      4. Combined scoring
      5. Word count fallback
    """
    text_norm  = normalize_text(transcription)
    words      = [w for w in text_norm.split() if len(w) > 1]
    word_count = len(words)
    wps        = word_count / voice_seconds if voice_seconds > 0.1 else 0

    is_vm_kw, weak_kw = keyword_score(transcription)
    if is_vm_kw:
        return "VOICEMAIL", "keyword_strong", {"keyword": 1.0}

    if elapsed > 1.5 and voice_seconds < 0.2:
        if avg_voice_rms < MIN_VOICE_RMS:
            return "SILENCE", "total_silence", {"voice_seconds": voice_seconds, "avg_rms": avg_voice_rms}
        else:
            return "MACHINE", "total_silence", {"voice_seconds": voice_seconds, "avg_rms": avg_voice_rms}

    if voice_seconds > 2.0 and voice_ratio > 0.75 and word_count > 3:
        return "VOICEMAIL", "long_continuous_voice", {
            "voice_seconds": voice_seconds,
            "voice_ratio": voice_ratio,
            "word_count": word_count,
        }

    scores = {"voicemail": 0.0, "human": 0.0, "machine": 0.0}

    if weak_kw > 0:
        scores["voicemail"] += weak_kw
    if voice_ratio > 0.70:
        scores["voicemail"] += 0.25
    if wps > 2.5:
        scores["voicemail"] += 0.20
    if word_count > 7:
        scores["voicemail"] += 0.20
    if voice_seconds > 1.5 and word_count > 4:
        scores["voicemail"] += 0.15
    # FIX 12: sustained voice (vr >= 0.85) with short text (1-4 words) = VM opening sentence.
    # wc=0 excluded: handled by high_vr_no_text path. Requires vs >= 0.5 to avoid
    # triggering on connection-establishment noise in the first few frames.
    if voice_ratio >= 0.85 and 1 <= word_count <= 4 and voice_seconds >= 0.5:
        scores["voicemail"] += 0.25

    if 0.25 <= voice_ratio <= 0.70:
        scores["human"] += 0.30
    if 1 <= word_count <= 6:
        scores["human"] += 0.25
    if wps < 2.0 and word_count >= 1:
        scores["human"] += 0.20

    if voice_ratio < 0.15:
        scores["machine"] += 0.50
    if voice_seconds < 0.5 and elapsed > 1.5:
        scores["machine"] += 0.30

    scores = {k: round(v, 3) for k, v in scores.items()}
    scores.update({"word_count": word_count, "wps": round(wps, 2)})

    if scores["machine"] >= 0.50:
        return "MACHINE", "score_machine", scores
    if scores["voicemail"] >= 0.45 and scores["voicemail"] > scores["human"]:
        return "VOICEMAIL", "score_voicemail", scores
    if scores["human"] >= 0.30:
        return "HUMAN", "score_human", scores
    if word_count == 0:
        # High voice ratio with no transcription = likely voicemail with FD3 frame jitter
        # Vosk can't transcribe when frames arrive in bursts instead of continuous 20ms stream
        # vs >= 2.0s rules out humans saying "Alo" (~0.3-0.5s voice) — raised from 1.5s
        # MAR028 validation: 7 FP were humans with vr>=0.90 but vs<2.0s (short "Alo" greetings)
        if voice_ratio >= 0.90 and voice_seconds >= 2.0:
            return "VOICEMAIL", "high_vr_no_text", {
                "voice_ratio": voice_ratio,
                "voice_seconds": voice_seconds,
            }
        return "NOT-SURE", "no_text", scores
    if word_count <= 4:
        # vr=1.0 with short text = voicemail still speaking, not a human greeting
        # Human greetings have natural pauses -> vr < 0.85 typically
        if voice_ratio >= 0.85:
            return "NOT-SURE", "short_text_high_vr", scores
        return "HUMAN", "fallback_short_text", scores

    return "NOT-SURE", "uncertain", scores


# =====================================================
# WEBSOCKET STREAM
# =====================================================

@app.get("/ping")
def ping():
    return {"status": "ok", "message": "AMD API alive"}


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        uptime_s      = round(time.time() - _metrics_start_time)
        avg_decision  = round(sum(_decision_times) / len(_decision_times), 3) if _decision_times else 0
        min_decision  = round(min(_decision_times), 3) if _decision_times else 0
        max_decision  = round(max(_decision_times), 3) if _decision_times else 0
        results       = dict(_results_count)
        active        = _active_connections
        total         = _total_calls
        errors        = _errors

    hours, rem = divmod(uptime_s, 3600)
    mins, secs = divmod(rem, 60)

    return {
        "uptime":            f"{hours}h {mins}m {secs}s",
        "active_calls":      active,
        "total_calls":       total,
        "errors":            errors,
        "results": {
            "HUMAN":         results.get("HUMAN", 0),
            "VOICEMAIL":     results.get("VOICEMAIL", 0),
            "MACHINE":       results.get("MACHINE", 0),
            "SILENCE":       results.get("SILENCE", 0),
            "NOT-SURE":      sum(v for k, v in results.items() if k.startswith("NOT-SURE")),
            "detail":        results,
        },
        "decision_time_sec": {
            "avg":           avg_decision,
            "min":           min_decision,
            "max":           max_decision,
            "samples":       len(_decision_times),
        },
    }


@app.websocket("/stream")
async def stream(
    ws: WebSocket,
    skip_ms: Optional[int] = Query(default=None),
    call_id: Optional[str] = Query(default=None),
):
    """
    Query params:
      skip_ms : optional ms to skip at start of audio (default: 0)
                Not needed - Playback TX is not captured by EAGI FD3
      call_id : Asterisk UNIQUEID for log correlation
    """
    await ws.accept()

    # Track active connections
    global _active_connections, _total_calls, _errors
    with _metrics_lock:
        _active_connections += 1
        _total_calls += 1
    _call_start = time.time()

    # Build call label for log correlation
    client_ip  = ws.client.host if ws.client else "unknown"
    cid        = call_id if call_id else "no-id"
    call_label = "[" + cid + "][" + client_ip + "]"

    effective_skip_ms     = skip_ms if skip_ms is not None else SKIP_INITIAL_MS
    effective_skip_frames = effective_skip_ms // FRAME_MS

    log.info(
        call_label + " Connection accepted | skip=" + str(effective_skip_ms) + "ms"
        + " (" + str(effective_skip_frames) + " frames)"
        + " | gain=x" + str(AUDIO_GAIN)
        + " | ags=" + str(AFTER_GREETING_SILENCE_MS) + "ms"
    )

    start_time    = time.time()
    total_frames  = 0
    active_frames = 0   # FIX 4: use frame count for active_elapsed
    voice_frames  = 0

    transcription = ""
    last_partial  = ""

    consecutive_silence_frames = 0
    max_silence_seconds        = 0.0
    current_silence_start      = None

    # FIX 8: after-greeting-silence tracking
    first_voice_frame    = None   # active_frames index when first voice seen
    post_voice_sil_ms    = 0.0   # silence accumulated after first voice

    # RMS energy tracking — peak and avg RMS of voice frames (amplified audio)
    # Distinguishes real voice (peak_voice_rms > MIN_VOICE_RMS)
    # from mic contact noise (peak_voice_rms < MIN_VOICE_RMS)
    peak_voice_rms       = 0     # peak RMS seen across all voice frames
    avg_voice_rms_sum    = 0     # accumulator for average
    avg_voice_rms_n      = 0     # frame count for average

    resampler = Resampler8kTo16k()
    rec       = KaldiRecognizer(model, 16000)
    rec.SetWords(True)

    try:
        while True:
            frame = await ws.receive_bytes()

            if len(frame) != FRAME_BYTES:
                continue

            total_frames += 1
            elapsed = time.time() - start_time

            # ------------------------------------------
            # FIX 1: Skip initial frames (Playback echo)
            # ------------------------------------------
            if total_frames <= effective_skip_frames:
                resampler.convert(frame)
                continue

            active_frames += 1
            # FIX 4: active_elapsed from frame count, never negative
            active_elapsed = active_frames * FRAME_MS / 1000

            # ------------------------------------------
            # FIX 2: Amplify for low-volume carrier voicemails
            # ------------------------------------------
            try:
                frame_amplified = audioop.mul(frame, 2, AUDIO_GAIN)
            except audioop.error:
                frame_amplified = frame

            # ------------------------------------------
            # VAD + RMS energy
            # ------------------------------------------
            is_voice = vad.is_speech(frame_amplified, SAMPLE_RATE)

            # RMS of amplified frame — used for voice quality guard
            try:
                frame_rms = audioop.rms(frame_amplified, 2)
            except audioop.error:
                frame_rms = 0

            if is_voice:
                voice_frames += 1
                consecutive_silence_frames = 0
                post_voice_sil_ms = 0.0   # reset on new voice
                if current_silence_start is not None:
                    silence_dur = elapsed - current_silence_start
                    max_silence_seconds = max(max_silence_seconds, silence_dur)
                    current_silence_start = None
                if first_voice_frame is None:
                    first_voice_frame = active_frames
                # Track RMS on voice frames only
                peak_voice_rms = max(peak_voice_rms, frame_rms)
                avg_voice_rms_sum += frame_rms
                avg_voice_rms_n   += 1
            else:
                consecutive_silence_frames += 1
                if current_silence_start is None:
                    current_silence_start = elapsed
                # FIX 8: accumulate silence after first voice was seen
                if first_voice_frame is not None:
                    post_voice_sil_ms += FRAME_MS

            # ------------------------------------------
            # STT (FIX 3: stateful resampler)
            # ------------------------------------------
            frame16 = resampler.convert(frame_amplified)

            if rec.AcceptWaveform(frame16):
                res  = json.loads(rec.Result())
                text = res.get("text", "").strip()
                if text:
                    transcription += " " + text
                    last_partial = ""
                else:
                    # Vosk emitió resultado pero sin texto — log diagnóstico
                    # Causas frecuentes: audio muy bajo, clipeado, frames irregulares,
                    # o fonemas fuera del vocabulario del modelo español.
                    _diag_rms = avg_voice_rms_sum // avg_voice_rms_n if avg_voice_rms_n > 0 else 0
                    log.debug(
                        call_label + " [VOSK] result=empty"
                        + " vs=" + str(round(voice_frames * FRAME_MS / 1000, 2)) + "s"
                        + " avg_rms=" + str(_diag_rms)
                        + " peak_rms=" + str(peak_voice_rms)
                        + " gain=x" + str(AUDIO_GAIN)
                        + " t=" + str(round(elapsed, 2)) + "s"
                    )
            else:
                partial      = json.loads(rec.PartialResult())
                last_partial = partial.get("partial", "").strip()

            effective_text = transcription.strip()
            if last_partial and last_partial not in transcription:
                effective_text = (transcription + " " + last_partial).strip()

            # ------------------------------------------
            # Metrics
            # ------------------------------------------
            voice_ratio   = voice_frames / active_frames if active_frames > 0 else 0
            voice_seconds = voice_frames * FRAME_MS / 1000

            log.info(
                call_label + " [AMD] t=" + str(round(elapsed, 2)) + "s"
                + " act=" + str(round(active_elapsed, 2)) + "s"
                + " vr=" + str(round(voice_ratio, 2))
                + " vs=" + str(round(voice_seconds, 2)) + "s"
                + " pvsil=" + str(round(post_voice_sil_ms)) + "ms"
                + " rms=" + str(frame_rms)
                + " prms=" + str(peak_voice_rms)
                + " words=" + str(len(effective_text.split()))
                + " text='" + effective_text[:60] + "'"
            )

            # ------------------------------------------
            # FIX 8: After-greeting silence -> HUMAN
            # Fires before normal scoring so comfort noise (vr=1.0)
            # does not force VOICEMAIL when human said "Hola" and paused
            # RMS guard: peak_voice_rms must exceed MIN_VOICE_RMS to
            # rule out mic contact noise at channel answer (MAR029)
            # ------------------------------------------
            avg_voice_rms = avg_voice_rms_sum // avg_voice_rms_n if avg_voice_rms_n > 0 else 0
            if (
                first_voice_frame is not None
                and post_voice_sil_ms >= AFTER_GREETING_SILENCE_MS
                and active_elapsed > VOSK_WARMUP_SECONDS
                and peak_voice_rms >= MIN_VOICE_RMS
            ):
                response = {
                    "classification": "HUMAN",
                    "reason": "after_greeting_silence",
                    "transcription": effective_text,
                    "vad": {
                        "voice_ratio": round(voice_ratio, 3),
                        "voice_seconds": round(voice_seconds, 3),
                        "max_silence_gap": round(max_silence_seconds, 3),
                        "post_voice_silence_ms": round(post_voice_sil_ms),
                        "peak_voice_rms": peak_voice_rms,
                        "avg_voice_rms": avg_voice_rms,
                    },
                    "metrics": {
                        "total_time_sec": round(elapsed, 3),
                        "active_time_sec": round(active_elapsed, 3),
                        "skip_ms": effective_skip_ms,
                    },
                }
                await ws.send_json(response)
                log.info(
                    call_label + " AMD HUMAN (after_greeting_silence)"
                    + " pvsil=" + str(round(post_voice_sil_ms)) + "ms"
                    + " prms=" + str(peak_voice_rms)
                    + " avg_rms=" + str(avg_voice_rms)
                    + " t=" + str(round(elapsed, 2)) + "s"
                )
                break

            # ------------------------------------------
            # Urgent keyword: immediate VOICEMAIL
            # ------------------------------------------
            is_vm_kw, _ = keyword_score(effective_text)
            if is_vm_kw and active_elapsed > 0.5:
                response = {
                    "classification": "VOICEMAIL",
                    "reason": "keyword_urgent",
                    "transcription": effective_text,
                    "vad": {
                        "voice_ratio": round(voice_ratio, 3),
                        "voice_seconds": round(voice_seconds, 3),
                        "max_silence_gap": round(max_silence_seconds, 3),
                    },
                    "metrics": {
                        "total_time_sec": round(elapsed, 3),
                        "active_time_sec": round(active_elapsed, 3),
                        "skip_ms": effective_skip_ms,
                    },
                }
                await ws.send_json(response)
                log.info(call_label + " AMD VOICEMAIL keyword_urgent t=" + str(round(elapsed, 2)) + "s")
                break

            # ------------------------------------------
            # Silence detection — independent of voice_seconds gate
            # FIX 9: must run even when voice_seconds=0.0, so it cannot
            # live inside the "voice_seconds >= 0.3" block below.
            # ------------------------------------------
            if active_elapsed >= MIN_DECISION_SECONDS and voice_seconds < 0.2:
                avg_rms_now = avg_voice_rms_sum // avg_voice_rms_n if avg_voice_rms_n > 0 else 0
                if avg_rms_now < MIN_VOICE_RMS:
                    silence_response = {
                        "classification": "SILENCE",
                        "reason": "total_silence",
                        "transcription": "",
                        "vad": {
                            "voice_ratio": round(voice_ratio, 3),
                            "voice_seconds": round(voice_seconds, 3),
                            "avg_rms": avg_rms_now,
                        },
                        "metrics": {
                            "total_time_sec": round(elapsed, 3),
                            "active_time_sec": round(active_elapsed, 3),
                            "skip_ms": effective_skip_ms,
                        },
                    }
                    await ws.send_json(silence_response)
                    log.info(
                        call_label + " AMD SILENCE (total_silence)"
                        + " t=" + str(round(elapsed, 2)) + "s"
                        + " avg_rms=" + str(avg_rms_now)
                    )
                    with _metrics_lock:
                        _results_count["SILENCE"] += 1
                        _decision_times.append(round(elapsed, 3))
                    break

            # ------------------------------------------
            # Normal decision window (v3 scoring)
            # ------------------------------------------
            if active_elapsed >= MIN_DECISION_SECONDS and voice_seconds >= 0.3:

                classification, reason, scores = classify(
                    voice_ratio=voice_ratio,
                    voice_seconds=voice_seconds,
                    transcription=effective_text,
                    elapsed=active_elapsed,
                    avg_voice_rms=avg_voice_rms_sum // avg_voice_rms_n if avg_voice_rms_n > 0 else 0,
                )

                # Guard: dont decide HUMAN on empty text before Vosk warmed up
                if (
                    classification == "HUMAN"
                    and effective_text.strip() == ""
                    and active_elapsed < VOSK_WARMUP_SECONDS
                ):
                    continue

                # FIX 11: require vr < 0.85 for early HUMAN decision.
                # Voicemails have sustained voice (vr >= 0.85); human greetings
                # have natural pauses. voice_seconds > 2.0 (existing) is the
                # safety net for any talkative human with genuinely high vr.
                should_decide = (
                    classification in ("VOICEMAIL", "MACHINE")
                    or (classification == "HUMAN" and voice_seconds > 0.7 and voice_ratio < 0.85)
                    or voice_seconds > 2.0
                )

                if should_decide:
                    response = {
                        "classification": classification,
                        "reason": reason,
                        "transcription": effective_text,
                        "vad": {
                            "voice_ratio": round(voice_ratio, 3),
                            "voice_seconds": round(voice_seconds, 3),
                            "max_silence_gap": round(max_silence_seconds, 3),
                        },
                        "scores": scores,
                        "metrics": {
                            "total_time_sec": round(elapsed, 3),
                            "active_time_sec": round(active_elapsed, 3),
                            "skip_ms": effective_skip_ms,
                        },
                    }
                    # For NOT-SURE: append reason as suffix for log analysis
                    # Dialplan treats any non-VOICEMAIL/MACHINE value as HUMAN
                    effective_classification = (
                        classification + ":" + reason
                        if classification == "NOT-SURE"
                        else classification
                    )
                    response["classification"] = effective_classification
                    await ws.send_json(response)
                    # Diagnóstico: Vosk no transcribió nada pese a haber voz
                    if voice_seconds >= 0.3 and not effective_text.strip():
                        _diag_rms = avg_voice_rms_sum // avg_voice_rms_n if avg_voice_rms_n > 0 else 0
                        _clipping = peak_voice_rms > 30000
                        _too_low  = _diag_rms < 200
                        _cause    = "clipping" if _clipping else ("too_quiet" if _too_low else "unknown/vocab")
                        log.warning(
                            call_label + " [VOSK] no_transcription"
                            + " cause=" + _cause
                            + " avg_rms=" + str(_diag_rms)
                            + " peak_rms=" + str(peak_voice_rms)
                            + " vs=" + str(round(voice_seconds, 2)) + "s"
                            + " vr=" + str(round(voice_ratio, 2))
                            + " gain=x" + str(AUDIO_GAIN)
                        )

                    # FIX 13: log scores at decision point for audit
                    _sc = scores if isinstance(scores, dict) else {}
                    log.info(
                        call_label + " AMD " + effective_classification + " (" + reason + ")"
                        + " t=" + str(round(elapsed, 2)) + "s"
                        + " act=" + str(round(active_elapsed, 2)) + "s"
                        + " VR=" + str(round(voice_ratio, 2))
                        + " vm=" + str(_sc.get("voicemail", "-"))
                        + " h=" + str(_sc.get("human", "-"))
                        + " m=" + str(_sc.get("machine", "-"))
                        + " wc=" + str(_sc.get("word_count", len(effective_text.split())))
                    )
                    with _metrics_lock:
                        _results_count[effective_classification] += 1
                        _decision_times.append(round(elapsed, 3))
                    break

            # ------------------------------------------
            # Hard timeout
            # FIX 7: use voice_ratio to distinguish VOICEMAIL from HUMAN
            # FIX MAR028: if no text and no keywords at timeout, prefer HUMAN
            # (case: person says "Alo" then long silence — vr=1.0 but no VM content)
            # ------------------------------------------
            if elapsed > MAX_SECONDS:
                _timeout_words = len(effective_text.split())
                if voice_ratio >= 0.85 and voice_seconds > 0.5 and _timeout_words > 0:
                    # Sustained voice AND Vosk captured something — likely VM
                    fallback = "VOICEMAIL"
                elif voice_ratio >= 0.85 and voice_seconds > 2.0 and _timeout_words == 0:
                    # Long sustained voice, nothing transcribed — still likely VM (FD3 jitter)
                    fallback = "VOICEMAIL"
                elif voice_seconds > 0.3:
                    # Voice present but short or no transcription — safer to send to agent
                    fallback = "HUMAN"
                else:
                    fallback = "MACHINE"

                await ws.send_json({
                    "classification": fallback,
                    "reason": "timeout",
                    "transcription": effective_text,
                    "vad": {
                        "voice_ratio": round(voice_ratio, 3),
                        "voice_seconds": round(voice_seconds, 3),
                    },
                    "metrics": {
                        "total_time_sec": round(elapsed, 3),
                        "active_time_sec": round(active_elapsed, 3),
                        "skip_ms": effective_skip_ms,
                    },
                })
                log.info(
                    call_label + " AMD " + fallback + " (timeout)"
                    + " t=" + str(round(elapsed, 2)) + "s"
                    + " VR=" + str(round(voice_ratio, 2))
                )
                break

    except WebSocketDisconnect as e:
        if e.code != 1000:
            # 1000 = normal close (client got result and disconnected)
            log.warning(call_label + " Client disconnected: code=" + str(e.code))
            with _metrics_lock:
                _errors += 1
        else:
            log.warning(call_label + " Client disconnected: code=" + str(e.code))
    except Exception as e:
        log.error(call_label + " Stream error: " + str(e), exc_info=True)
        with _metrics_lock:
            _errors += 1
    finally:
        with _metrics_lock:
            _active_connections = max(0, _active_connections - 1)
        try:
            await ws.close()
        except Exception:
            pass
            
