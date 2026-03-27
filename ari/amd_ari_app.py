#!/usr/bin/env python3
"""
AMD ARI Application  —  v5
Replaces agi/amd_stream.py (EAGI/FD3) with ARI-based audio capture.

Architecture:
  Asterisk ARI (events WS) ─StasisStart─► ExternalMedia (RTP) ─► AMD FastAPI WS
  Asterisk ARI (REST API)  ◄─ set vars + continueInDialplan ─── AMD result

Benefits over EAGI/FD3:
  - Eliminates FD3 frame jitter (~25% zero-frame calls → near zero)
  - Continuous 20ms RTP frames (no burst delivery)
  - Bidirectional control: can redirect/hangup via REST without AGI
  - No per-call Python subprocess launch overhead

Fixes vs v1:
  FIX-ARI-1  StasisStart cascade — ExternalMedia channels re-enter Stasis(amd-app)
             causing infinite chain of processors + KaldiRecognizers.
             Solution: filter StasisStart events from non-PJSIP/SIP/DAHDI channels
             (ExternalMedia names always contain "UnicastRTP").

  FIX-ARI-2  set_channel_var HTTP 404 crash — if the original channel hangs up
             before AMD result arrives, Asterisk returns 404 on variable set.
             Was raising RuntimeError and triggering the error path unnecessarily.
             Solution: catch 404 gracefully and log as warning (channel gone).

  FIX-ARI-3  continue_dialplan 404 — same channel-gone race on continueInDialplan.
             Now handled silently (channel already gone = dialplan already ended).

Fixes vs v2:
  FIX-ARI-4  answer() before ExternalMedia — without explicitly answering the channel
             in Stasis, Asterisk may not send RTP until the call is fully bridged,
             causing gaps of 1-2s at the start of audio capture.
             Solution: POST /channels/{id}/answer before creating ExternalMedia.

  FIX-ARI-5  UDP socket pre-created before ExternalMedia — previously the socket was
             bound after create_external_media was called, creating a window where
             Asterisk could send RTP before the socket was ready (lost packets).
             Solution: bind the socket first, then create ExternalMedia pointing to it.

  FIX-ARI-6  RTP padding bit handled in parse_rtp_payload — RFC 3550 padding bytes
             at end of packet were included in the payload passed to Vosk, causing
             corrupt frames. Now stripped correctly.

Fixes vs v3:
  FIX-ARI-7  Replace mixing bridge with snoopChannel — the mixing bridge implements
             internal VAD/comfort-noise suppression: it stops sending RTP to the
             ExternalMedia during silence, so Vosk only receives voice bursts and
             never completes a transcription. snoopChannel copies the raw audio
             stream without any suppression or mixing, delivering continuous 20ms
             frames regardless of silence.

Fixes vs v4:
  FIX-ARI-8  Codec-aware RTP receiver — Asterisk delivers ExternalMedia audio in
             the codec negotiated for the call leg, which is typically PCMU (ulaw,
             PT=0) or PCMA (alaw, PT=8) even when format=slin is requested.
             parse_rtp_packet() now returns (payload_type, payload) so
             _RTPProtocol can convert ulaw/alaw → slin16 via audioop before
             enqueuing. AMD API (Vosk) always receives slin regardless of what
             Asterisk sends. PT=11 (slin) is passed through unchanged.

Requirements:
  pip install aiohttp websockets   (rest of deps from requirements.txt)

Asterisk config:
  /etc/asterisk/http.conf   → enabled = yes, bindaddr = 0.0.0.0, bindport = 8088
  /etc/asterisk/ari.conf    → [general] enabled=yes  [asterisk] type=user password=...
  /etc/asterisk/modules.conf → load = res_ari.so, res_ari_channels.so, etc.

Dialplan (extensions.conf):
  same => n,Stasis(amd-app,${UNIQUEID})
  same => n,NoOp(AMD RESULT: ${STT_RESULT} | TEXT: ${STT_TEXT})
  same => n,GotoIf($["${STT_RESULT}"="VOICEMAIL"]?maquina,s,1)
  same => n,GotoIf($["${STT_RESULT}"="MACHINE"]?maquina,s,1)
  same => n,GotoIf($["${STT_RESULT}"="SILENCE"]?maquina,s,1)
  same => n,Goto(humano,s,1)

Run:
  python3 ari/amd_ari_app.py
"""

import asyncio
import audioop
import json
import logging
import struct
import time
from typing import Optional, Tuple

import aiohttp
import websockets

# =====================================================
# CONFIG
# =====================================================

import os
from pathlib import Path

# Load .env if present
_env_file = Path("/opt/amd-api/ari/.env")
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())
    print(f"Loaded .env from {_env_file}")
else:
    print("No .env file found — using environment variables only")

# Asterisk ARI
# ARI_HOST: IP of Asterisk server (reachable from this machine)
ARI_HOST = os.getenv("ARI_HOST", "182.160.27.164")
ARI_PORT = int(os.getenv("ARI_PORT", "8088"))
ARI_USER = os.getenv("ARI_USERNAME", "amd_user")
ARI_PASS = os.getenv("ARI_PASSWORD", "AmdA.p12026!")
ARI_APP  = os.getenv("ARI_APP", "amd-app")

# AMD API server (same machine — localhost)
AMD_API_WS = os.getenv("AMD_WS_URL", "ws://localhost:5000/stream")

# RTP — this machine receives RTP from Asterisk
# RTP_BIND_HOST:   local bind address (0.0.0.0 = all interfaces)
# RTP_EXTERN_HOST: THIS machine's IP as seen FROM Asterisk
#                  If AMD server and Asterisk are different hosts, use AMD server LAN IP
#                  If same host, use 127.0.0.1
RTP_BIND_HOST   = os.getenv("RTP_BIND_HOST",   "0.0.0.0")
RTP_EXTERN_HOST = os.getenv("RTP_EXTERN_HOST", "110.238.64.151")
RTP_PORT_MIN    = int(os.getenv("RTP_PORT_MIN", "20000"))
RTP_PORT_MAX    = int(os.getenv("RTP_PORT_MAX", "20999"))

# Audio (must match AMD API: 8kHz 16-bit mono = slin)
AUDIO_FORMAT = "slin"
FRAME_BYTES  = 320    # 20ms × 8000 Hz × 2 bytes = 320 bytes

# Timeouts
AMD_RESULT_TIMEOUT = 8.0   # max seconds to wait for AMD classification
ARI_RECONNECT_WAIT = 5.0   # seconds between ARI WebSocket reconnect attempts

# =====================================================
# LOG
# =====================================================

# Log file path — override via ARI_LOG_FILE env var if needed
_LOG_FILE = os.getenv("ARI_LOG_FILE", "/var/log/amd-ari.log")
_LOG_FORMAT = "%(asctime)s.%(msecs)03d | %(levelname)s | amd_ari | %(message)s"
_LOG_DATE   = "%Y-%m-%d %H:%M:%S"

from logging.handlers import RotatingFileHandler as _RotatingFileHandler

_stream_handler = logging.StreamHandler()
_stream_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE))

_file_handler = _RotatingFileHandler(
    _LOG_FILE,
    maxBytes=10 * 1024 * 1024,   # 10 MB per file
    backupCount=5,                # keep 5 rotated files
    encoding="utf-8",
)
_file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE))

logging.basicConfig(
    level=logging.INFO,
    handlers=[_stream_handler, _file_handler],
)
log = logging.getLogger("amd_ari")

# =====================================================
# RTP PACKET PARSER
# =====================================================

RTP_HEADER_MIN = 12


# RTP Payload Types we handle
PT_PCMU = 0    # G.711 ulaw  — 160 bytes/frame @ 8kHz
PT_PCMA = 8    # G.711 alaw  — 160 bytes/frame @ 8kHz
PT_SLIN = 11   # L16 mono    — 320 bytes/frame @ 8kHz (slin)


def parse_rtp_packet(packet: bytes) -> Optional[Tuple[int, bytes]]:
    """
    Parse RTP packet and return (payload_type, payload).
    Returns None if packet is invalid.

    FIX-ARI-8: returns PT so caller can convert codec to slin if needed.
    """
    if len(packet) < RTP_HEADER_MIN:
        return None
    version = (packet[0] >> 6) & 0x03
    if version != 2:
        return None
    has_padding = (packet[0] >> 5) & 0x01
    csrc_count  = packet[0] & 0x0F
    has_ext     = (packet[0] >> 4) & 0x01
    pt          = packet[1] & 0x7F          # payload type (strip marker bit)
    header_len  = RTP_HEADER_MIN + csrc_count * 4
    if has_ext:
        if len(packet) < header_len + 4:
            return None
        ext_words  = struct.unpack(">H", packet[header_len + 2: header_len + 4])[0]
        header_len += 4 + ext_words * 4
    if len(packet) <= header_len:
        return None
    payload = packet[header_len:]
    if has_padding and payload:
        pad_len = payload[-1]
        if pad_len < len(payload):
            payload = payload[:-pad_len]
    if not payload:
        return None
    return pt, payload


def to_slin(pt: int, payload: bytes) -> Optional[bytes]:
    """
    Convert RTP payload to slin (PCM16 signed linear, 8kHz, mono).

    FIX-ARI-8: AMD API (Vosk) always expects slin regardless of what
    Asterisk negotiated for the call. Conversion map:
      PT=0  (PCMU/ulaw) → audioop.ulaw2lin(payload, 2)
      PT=8  (PCMA/alaw) → audioop.alaw2lin(payload, 2)
      PT=11 (slin/L16)  → pass through unchanged
      other             → None (discard — unknown codec)
    """
    if pt == PT_PCMU:
        return audioop.ulaw2lin(payload, 2)
    if pt == PT_PCMA:
        return audioop.alaw2lin(payload, 2)
    if pt == PT_SLIN:
        return payload
    return None   # unknown PT — discard


# =====================================================
# RTP PORT POOL
# =====================================================

_used_ports: set = set()
_port_lock: Optional[asyncio.Lock] = None   # initialized in async context


def _get_port_lock() -> asyncio.Lock:
    global _port_lock
    if _port_lock is None:
        _port_lock = asyncio.Lock()
    return _port_lock


async def allocate_rtp_port() -> int:
    async with _get_port_lock():
        for port in range(RTP_PORT_MIN, RTP_PORT_MAX + 1, 2):  # even = RTP
            if port not in _used_ports:
                _used_ports.add(port)
                return port
    raise RuntimeError("RTP port pool exhausted")


async def release_rtp_port(port: int) -> None:
    async with _get_port_lock():
        _used_ports.discard(port)


# =====================================================
# RTP DATAGRAM RECEIVER
# =====================================================

class _RTPProtocol(asyncio.DatagramProtocol):
    """
    asyncio DatagramProtocol that receives RTP, converts to slin if needed,
    and queues 320-byte PCM16 frames for the AMD API.

    FIX-ARI-8: handles PCMU (ulaw), PCMA (alaw) and slin transparently.
    First packet logs the detected codec so it's visible in logs.
    """

    def __init__(self, frame_queue: asyncio.Queue, label: str):
        self._queue     = frame_queue
        self._buf       = b""
        self._label     = label
        self._codec_log = False   # log codec once on first valid packet
        self.transport: Optional[asyncio.DatagramTransport] = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data: bytes, addr):
        result = parse_rtp_packet(data)
        if result is None:
            return
        pt, raw_payload = result

        # Log codec on first packet (once per call)
        if not self._codec_log:
            codec_name = {PT_PCMU: "PCMU/ulaw", PT_PCMA: "PCMA/alaw", PT_SLIN: "slin"}.get(pt, f"PT={pt}/unknown")
            log.info(self._label + f" RTP codec detected: {codec_name}")
            self._codec_log = True

        # FIX-ARI-8: convert to slin (PCM16) — Vosk always needs slin
        slin_payload = to_slin(pt, raw_payload)
        if slin_payload is None:
            return   # unknown codec — discard packet

        self._buf += slin_payload
        while len(self._buf) >= FRAME_BYTES:
            frame     = self._buf[:FRAME_BYTES]
            self._buf = self._buf[FRAME_BYTES:]
            try:
                self._queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass   # drop frame — AMD server has its own timeout

    def error_received(self, exc: Exception):
        log.warning(self._label + f" RTP protocol error: {exc}")

    def connection_lost(self, exc: Optional[Exception]):
        if exc:
            log.warning(self._label + f" RTP connection lost: {exc}")

    def close(self):
        if self.transport:
            self.transport.close()


# =====================================================
# ARI REST CLIENT
# =====================================================

class ARIClient:
    """Thin async wrapper around Asterisk ARI REST API."""

    def __init__(self, session: aiohttp.ClientSession):
        self._session = session
        self._base    = f"http://{ARI_HOST}:{ARI_PORT}/ari"
        self._auth    = aiohttp.BasicAuth(ARI_USER, ARI_PASS)

    async def _post(self, path: str, body: dict = None) -> Optional[dict]:
        url = self._base + path
        async with self._session.post(url, auth=self._auth, json=body or {}) as r:
            if r.status not in (200, 201, 204):
                text = await r.text()
                raise RuntimeError(f"POST {path} → HTTP {r.status}: {text}")
            if r.content_length and r.content_type == "application/json":
                return await r.json()
            try:
                return await r.json()
            except Exception:
                return None

    async def _delete(self, path: str, params: dict = None) -> None:
        url = self._base + path
        try:
            async with self._session.delete(
                url, auth=self._auth, params=params or {}
            ) as r:
                pass   # ignore response on cleanup
        except Exception:
            pass

    async def set_channel_var(self, channel_id: str, var: str, value: str) -> None:
        """Set a channel variable. Silently ignores 404 (channel already gone)."""
        try:
            await self._post(
                f"/channels/{channel_id}/variable",
                {"variable": var, "value": str(value)},
            )
        except RuntimeError as e:
            if "HTTP 404" in str(e):
                # FIX-ARI-2: channel hung up before we could set vars — not an error
                log.warning(f"set_channel_var {var}={value} skipped — channel {channel_id} already gone")
                return
            raise

    async def create_external_media(self, rtp_host: str, rtp_port: int) -> dict:
        """Create an ExternalMedia channel that sends RTP audio to rtp_host:rtp_port.

        Asterisk ARI requires all externalMedia params as query string (not body).
        Only 'variables' goes in the body. Sending params in body causes:
        HTTP 400 "app cannot be empty" on Asterisk certified/16.8.
        """
        params = {
            "app":           ARI_APP,
            "external_host": f"{rtp_host}:{rtp_port}",
            "format":        AUDIO_FORMAT,
            "encapsulation": "rtp",
            "transport":     "udp",
            "direction":     "both",
        }
        url = self._base + "/channels/externalMedia"
        async with self._session.post(
            url, auth=self._auth, params=params, json={}
        ) as r:
            if r.status not in (200, 201, 204):
                text = await r.text()
                raise RuntimeError(f"POST /channels/externalMedia → HTTP {r.status}: {text}")
            return await r.json()

    async def snoop_channel(self, channel_id: str) -> dict:
        """
        Create a snoop channel on the original channel (spy=in).

        The snoop channel captures raw audio from the remote party WITHOUT
        the VAD/comfort-noise suppression that a mixing bridge applies to the
        original channel. It enters Stasis(amd-app) and is filtered by
        _is_external_media() so it does not spawn a recursive processor.

        The snoop channel must then be bridged with an ExternalMedia channel
        to deliver audio to the UDP socket. See CallProcessor.run() step 4-5.
        """
        params = {
            "app":     ARI_APP,
            "spy":     "in",
            "whisper": "none",
        }
        url = self._base + f"/channels/{channel_id}/snoop"
        async with self._session.post(
            url, auth=self._auth, params=params, json={}
        ) as r:
            if r.status not in (200, 201, 204):
                text = await r.text()
                raise RuntimeError(f"POST /channels/{channel_id}/snoop → HTTP {r.status}: {text}")
            return await r.json()

    async def create_bridge(self) -> dict:
        """Create a mixing bridge to connect snoop channel with ExternalMedia."""
        return await self._post("/bridges", {"type": "mixing"})

    async def add_to_bridge(self, bridge_id: str, channel_id: str) -> None:
        await self._post(
            f"/bridges/{bridge_id}/addChannel",
            {"channel": channel_id},
        )

    async def destroy_bridge(self, bridge_id: str) -> None:
        await self._delete(f"/bridges/{bridge_id}")

    async def continue_dialplan(self, channel_id: str) -> None:
        """Resume channel from the next step after Stasis() in the dialplan."""
        try:
            await self._post(f"/channels/{channel_id}/continue", {})
        except RuntimeError as e:
            if "HTTP 404" in str(e):
                # FIX-ARI-3: channel already gone — dialplan already ended, no action needed
                log.warning(f"continue_dialplan skipped — channel {channel_id} already gone")
                return
            raise

    async def answer(self, channel_id: str) -> None:
        """Answer the channel (required before ExternalMedia sends RTP). FIX-ARI-4"""
        try:
            await self._post(f"/channels/{channel_id}/answer", {})
        except RuntimeError as e:
            if "HTTP 404" in str(e):
                log.warning(f"answer() skipped — channel {channel_id} already gone")
                return
            raise

    async def hangup(self, channel_id: str) -> None:
        await self._delete(f"/channels/{channel_id}", {"reason": "normal"})


# =====================================================
# CALL PROCESSOR
# =====================================================

class CallProcessor:
    """
    Handles a single inbound call.

    Audio capture flow (FIX-ARI-7):
      canal original
          └── snoop(spy=in) ──► snoop_channel
                                     └── bridge(mixing) ──► ExternalMedia
                                                                  │
                                                            UDP :20000
                                                          (AMD server)

    The bridge connects the SNOOP channel (not the original) to ExternalMedia.
    This avoids the VAD suppression that mixing applies to a real call leg —
    the snoop stream is already a copy, so mixing just passes frames through.

    Steps:
      1. answer()          — start RTP from Asterisk
      2. bind UDP socket   — before ExternalMedia (FIX-ARI-5)
      3. ExternalMedia     — UDP endpoint on AMD server
      4. snoop(spy=in)     — copy remote-party audio from original channel
      5. bridge(mixing)    — connect snoop ↔ ExternalMedia
      6. stream → AMD API
      7. set vars + continue dialplan
    """

    def __init__(self, ari: ARIClient, channel_id: str, call_id: str):
        self.ari        = ari
        self.channel_id = channel_id
        self.call_id    = call_id
        self.label      = f"[{call_id}]"

    async def run(self) -> None:
        rtp_port    = None
        rtp_proto   = None
        ext_chan_id = None
        snoop_id    = None
        bridge_id   = None
        t_start     = time.time()

        try:
            # ── 1. Answer channel ────────────────────────────────────────────
            # Required before Asterisk starts sending RTP (FIX-ARI-4).
            await self.ari.answer(self.channel_id)
            log.info(self.label + " Channel answered")

            # ── 2. Bind UDP socket ───────────────────────────────────────────
            # Socket must exist before ExternalMedia is created (FIX-ARI-5).
            rtp_port = await allocate_rtp_port()
            log.info(self.label + f" RTP port allocated: {rtp_port}")

            frame_queue = asyncio.Queue(maxsize=300)
            loop        = asyncio.get_running_loop()
            transport, rtp_proto = await loop.create_datagram_endpoint(
                lambda: _RTPProtocol(frame_queue, self.label),
                local_addr=(RTP_BIND_HOST, rtp_port),
            )

            # ── 3. Create ExternalMedia channel ──────────────────────────────
            # Points to UDP socket on AMD server (RTP_EXTERN_HOST:rtp_port).
            ext_chan    = await self.ari.create_external_media(RTP_EXTERN_HOST, rtp_port)
            ext_chan_id = ext_chan["id"]
            log.info(self.label + f" ExternalMedia channel: {ext_chan_id}")

            # ── 4. Snoop on original channel (spy=in) ────────────────────────
            # Creates a copy of the inbound audio stream (what remote party says).
            # This channel is NOT the original — the mixing bridge in step 5 will
            # not apply VAD suppression to the real call leg.
            snoop_chan = await self.ari.snoop_channel(self.channel_id)
            snoop_id   = snoop_chan["id"]
            log.info(self.label + f" Snoop channel: {snoop_id}")

            # ── 5. Bridge snoop ↔ ExternalMedia ─────────────────────────────
            # The bridge delivers snoop audio to ExternalMedia → UDP → AMD.
            # Using snoop as input means mixing bridge passes frames through
            # without the silence suppression it would apply to a real call leg.
            bridge    = await self.ari.create_bridge()
            bridge_id = bridge["id"]
            await self.ari.add_to_bridge(bridge_id, snoop_id)
            await self.ari.add_to_bridge(bridge_id, ext_chan_id)
            log.info(self.label + f" Bridge ready: {bridge_id} (snoop ↔ ExternalMedia)")

            # ── 6. Stream RTP → AMD API → result ─────────────────────────────
            result = await self._stream_to_amd(frame_queue)
            elapsed = round(time.time() - t_start, 3)
            log.info(
                self.label
                + f" AMD result: {result.get('classification','?')}"
                + f" | {elapsed}s total"
            )

            # ── 7. Set Asterisk channel variables ────────────────────────────
            classification = result.get("classification", "UNKNOWN")
            transcription  = result.get("transcription", "")
            vad            = result.get("vad", {})
            scores         = result.get("scores", {})
            metrics        = result.get("metrics", {})

            await self.ari.set_channel_var(self.channel_id, "STT_RESULT",        classification)
            await self.ari.set_channel_var(self.channel_id, "STT_TEXT",           transcription[:200])
            await self.ari.set_channel_var(self.channel_id, "STT_VOICE_RATIO",   str(vad.get("voice_ratio", 0)))
            await self.ari.set_channel_var(self.channel_id, "STT_VOICE_SEC",     str(vad.get("voice_seconds", 0)))
            await self.ari.set_channel_var(self.channel_id, "STT_SCORE_MACHINE", str(scores.get("machine", 0)))
            await self.ari.set_channel_var(self.channel_id, "STT_SCORE_VM",      str(scores.get("voicemail", 0)))
            await self.ari.set_channel_var(self.channel_id, "STT_SCORE_HUMAN",   str(scores.get("human", 0)))
            await self.ari.set_channel_var(self.channel_id, "STT_TOTAL_TIME",    str(metrics.get("total_time_sec", 0)))

            # ── 8. Resume dialplan ───────────────────────────────────────────
            await self.ari.continue_dialplan(self.channel_id)

        except Exception as e:
            log.error(self.label + f" Call processing failed: {e}", exc_info=True)
            try:
                await self.ari.set_channel_var(self.channel_id, "STT_RESULT", "ERROR")
                await self.ari.continue_dialplan(self.channel_id)
            except Exception:
                pass

        finally:
            if rtp_proto:
                rtp_proto.close()
            if bridge_id:
                await self.ari.destroy_bridge(bridge_id)
            if snoop_id:
                await self.ari.hangup(snoop_id)
            if ext_chan_id:
                await self.ari.hangup(ext_chan_id)
            if rtp_port:
                await release_rtp_port(rtp_port)

    async def _stream_to_amd(self, frame_queue: asyncio.Queue) -> dict:
        """
        Forward queued RTP frames to AMD FastAPI WebSocket.
        Returns classification result dict (or UNKNOWN on timeout/error).
        """
        ws_url = f"{AMD_API_WS}?call_id={self.call_id}"
        result = {"classification": "UNKNOWN"}

        try:
            async with websockets.connect(ws_url, ping_interval=None) as ws:
                log.info(self.label + " Connected to AMD API")

                async def forward_frames():
                    """Drain RTP frame queue → WebSocket binary messages."""
                    while True:
                        try:
                            frame = await asyncio.wait_for(frame_queue.get(), timeout=2.0)
                            await ws.send(frame)
                        except asyncio.TimeoutError:
                            # No audio for 2s — channel probably dead
                            log.warning(self.label + " RTP silent for 2s, stopping forward")
                            break
                        except websockets.ConnectionClosed:
                            break

                forwarder = asyncio.create_task(forward_frames())
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=AMD_RESULT_TIMEOUT)
                    result = json.loads(raw)
                except asyncio.TimeoutError:
                    log.warning(self.label + " AMD API timeout — returning UNKNOWN")
                finally:
                    forwarder.cancel()
                    try:
                        await forwarder
                    except asyncio.CancelledError:
                        pass

        except Exception as e:
            log.error(self.label + f" AMD WebSocket error: {e}")

        return result


# =====================================================
# MAIN ARI APP LOOP
# =====================================================

# FIX-ARI-1 (extended): Channel name prefixes that must be ignored in StasisStart.
# Both ExternalMedia and snoopChannel re-enter Stasis because they are created
# with app=ARI_APP. Processing them causes an infinite cascade.
#   UnicastRTP/... → ExternalMedia channels
#   Snoop/...      → snoopChannel channels
_EXTERNAL_MEDIA_PREFIXES = ("UnicastRTP", "Snoop")


def _is_external_media(channel: dict) -> bool:
    """Return True if this StasisStart channel is an ARI-created ExternalMedia channel.

    These re-enter Stasis because create_external_media uses app=ARI_APP.
    Processing them would cause an infinite cascade of processors.
    """
    name = channel.get("name", "")
    return any(name.startswith(prefix) for prefix in _EXTERNAL_MEDIA_PREFIXES)


async def run_app() -> None:
    """
    Connect to Asterisk ARI WebSocket, listen for StasisStart events,
    spawn a CallProcessor task for each incoming call.
    Reconnects automatically on disconnect.
    """
    ari_ws_url = (
        f"ws://{ARI_HOST}:{ARI_PORT}/ari/events"
        f"?api_key={ARI_USER}:{ARI_PASS}"
        f"&app={ARI_APP}"
        f"&subscribeAll=false"
    )

    log.info(f"AMD ARI app v2 starting | app={ARI_APP} | asterisk={ARI_HOST}:{ARI_PORT}")
    log.info(f"AMD API WebSocket: {AMD_API_WS}")
    log.info(f"RTP port range: {RTP_PORT_MIN}-{RTP_PORT_MAX} (bind: {RTP_BIND_HOST}, extern: {RTP_EXTERN_HOST})")

    async with aiohttp.ClientSession() as http_session:
        ari = ARIClient(http_session)

        while True:
            try:
                async with websockets.connect(
                    ari_ws_url,
                    ping_interval=20,
                    ping_timeout=10,
                ) as ws:
                    log.info("ARI WebSocket connected — waiting for calls")
                    async for message in ws:
                        try:
                            event      = json.loads(message)
                            event_type = event.get("type", "")

                            if event_type == "StasisStart":
                                channel    = event["channel"]
                                channel_id = channel["id"]

                                # FIX-ARI-1: Ignore ExternalMedia channels that
                                # re-enter Stasis after being created by this app.
                                # Without this filter, each ExternalMedia channel
                                # triggers another processor which creates another
                                # ExternalMedia, causing an infinite cascade.
                                if _is_external_media(channel):
                                    log.debug(
                                        f"Ignoring ExternalMedia StasisStart: "
                                        f"{channel_id} (name={channel.get('name','')})"
                                    )
                                    continue

                                args    = event.get("args", [])
                                # args[0] = UNIQUEID passed from dialplan: Stasis(amd-app,${UNIQUEID})
                                call_id = args[0] if args else channel_id

                                log.info(f"StasisStart → channel={channel_id} call_id={call_id}")
                                processor = CallProcessor(ari, channel_id, call_id)
                                asyncio.create_task(
                                    processor.run(),
                                    name=f"amd-{call_id}",
                                )

                            elif event_type == "StasisEnd":
                                log.info(f"StasisEnd → channel={event['channel']['id']}")

                        except Exception as e:
                            log.error(f"Event handling error: {e}", exc_info=True)

            except (websockets.ConnectionClosed, OSError, ConnectionRefusedError) as e:
                log.warning(f"ARI WebSocket disconnected: {e} — retrying in {ARI_RECONNECT_WAIT}s")
                await asyncio.sleep(ARI_RECONNECT_WAIT)


if __name__ == "__main__":
    asyncio.run(run_app())
