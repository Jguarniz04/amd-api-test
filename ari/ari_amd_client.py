#!/usr/bin/env python3
"""
ARI AMD Client — Asterisk → RTP/UDP → WebSocket → AMD-API

Replaces amd_stream.py (EAGI/FD3) with ARI ExternalMedia transport.

Flow:
  1. Call enters Stasis(amd_app) in dialplan
  2. Client answers and creates ExternalMedia → local UDP port
  3. RTP payloads are forwarded as binary frames over WebSocket to AMD-API
  4. AMD-API returns JSON classification (HUMAN/VOICEMAIL/MACHINE/SILENCE/NOT-SURE)
  5. Channel vars are set and call continues in dialplan

Requirements:
  pip install aioari websockets python-dotenv
  Asterisk 16+ with res_ari, res_ari_channels, res_ari_bridges enabled
  ari.conf and http.conf configured (see README)

Configuration:
  Copy .env.example to /opt/amd-ari/.env and edit values.
  Environment variables always override .env file.

Usage:
  python3 ari_amd_client.py
"""

import asyncio
import contextlib
import json
import logging
import os
import socket
import struct
from pathlib import Path
from typing import Optional

import websockets
import aioari

# ---------------------------------------------------------------------------
# Load .env — looks for /opt/amd-ari/.env then falls back to .env in cwd
# Environment variables set before launch always take precedence.
# ---------------------------------------------------------------------------

try:
    from dotenv import load_dotenv
    _env_path = Path("/opt/amd-ari/.env")
    if not _env_path.exists():
        _env_path = Path(".env")
    if _env_path.exists():
        load_dotenv(dotenv_path=_env_path, override=False)  # override=False: env vars win
        print(f"Loaded config from {_env_path}")
    else:
        print("No .env file found — using environment variables only")
except ImportError:
    print("python-dotenv not installed — using environment variables only")

# ---------------------------------------------------------------------------
# Configuration — all overridable via .env or environment variables
# ---------------------------------------------------------------------------

ARI_URL      = os.getenv("ARI_URL",      "http://182.160.27.164:8088")
ARI_USER     = os.getenv("ARI_USERNAME", "amd_user")
ARI_PASS     = os.getenv("ARI_PASSWORD", "AmdA.p12026!")
ARI_APP      = os.getenv("ARI_APP",      "amd-app")

##AMD_API_WS   = os.getenv("AMD_API_WS",   "ws://110.238.64.151:5000/stream")
AMD_API_WS   = os.getenv("AMD_API_WS",   "ws://localhost:5000/stream")

# Asterisk must be able to reach this host to send RTP
##RTP_BIND_HOST = os.getenv("RTP_BIND_HOST", "127.0.0.1")
RTP_BIND_HOST = os.getenv("RTP_BIND_HOST", "182.160.27.164")

# Audio settings — must match AMD-API server config
SAMPLE_RATE     = int(os.getenv("AMD_SAMPLE_RATE",    "8000"))
CHUNK_MS        = int(os.getenv("AMD_CHUNK_MS",        "20"))
MAX_STREAM_MS   = int(os.getenv("AMD_MAX_STREAM_MS",   "6000"))
CHUNK_BYTES     = SAMPLE_RATE * CHUNK_MS // 1000 * 2   # PCM16 mono = 320 bytes

# Dialplan routing after AMD decision
DP_CTX_HUMAN    = os.getenv("AMD_CTX_HUMAN",   "amd-human")
DP_CTX_MACHINE  = os.getenv("AMD_CTX_MACHINE", "amd-machine")
DP_CTX_NOTSURE  = os.getenv("AMD_CTX_NOTSURE", "amd-human")   # conservative fallback

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ari_amd")

# ---------------------------------------------------------------------------
# RTP Receiver
# ---------------------------------------------------------------------------

def _extract_rtp_payload(packet: bytes) -> bytes:
    """
    Strip RTP header and return raw PCM payload.
    Returns b"" for invalid or non-RTP packets.
    """
    if len(packet) < 12:
        return b""

    v_p_x_cc = packet[0]
    if (v_p_x_cc >> 6) & 0x03 != 2:     # version must be 2
        return b""

    padding   = (v_p_x_cc >> 5) & 0x01
    extension = (v_p_x_cc >> 4) & 0x01
    csrc_count = v_p_x_cc & 0x0F

    header_len = 12 + (4 * csrc_count)
    if len(packet) < header_len:
        return b""

    if extension:
        if len(packet) < header_len + 4:
            return b""
        ext_words = struct.unpack_from(">H", packet, header_len + 2)[0]
        header_len += 4 + ext_words * 4
        if len(packet) < header_len:
            return b""

    payload = packet[header_len:]
    if not payload:
        return b""

    if padding:
        pad_len = payload[-1]
        if pad_len < len(payload):
            payload = payload[:-pad_len]

    return payload


class RTPReceiver(asyncio.DatagramProtocol):
    """
    Listens on a local UDP port for RTP from Asterisk ExternalMedia.
    Strips RTP headers and queues raw PCM payloads.
    """

    def __init__(self):
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2000)

    def datagram_received(self, data: bytes, addr):
        payload = _extract_rtp_payload(data)
        if not payload:
            return
        try:
            self.queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass   # drop oldest — acceptable for realtime

    def error_received(self, exc):
        log.warning("RTP UDP error: %s", exc)

    async def read(self, timeout_s: float = 1.0) -> Optional[bytes]:
        try:
            return await asyncio.wait_for(self.queue.get(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return None


# ---------------------------------------------------------------------------
# AMD Handler
# ---------------------------------------------------------------------------

class AMDHandler:
    """
    Handles Stasis calls: answers, creates ExternalMedia, streams audio
    to AMD-API over WebSocket, sets channel vars and routes the call.
    """

    def __init__(self, ari_client):
        self.ari = ari_client
        self._active: set = set()

    async def handle_call(self, channel, event):
        channel_id = channel.get('id') if isinstance(channel, dict) else channel.id
        if channel_id in self._active:
            return
        self._active.add(channel_id)

        ch_json = channel if isinstance(channel, dict) else channel.json
        caller = ch_json.get("caller", {}).get("number", "unknown")
        call_label = f"[{channel_id}][{caller}]"
        log.info("%s Stasis start", call_label)

        bridge = None
        ext_media = None
        udp_transport = None

        try:
            await self.ari.channels.answer(channelId=channel_id)
            log.info("%s Answered", call_label)

            # --- Create local UDP socket for RTP ---
            loop = asyncio.get_running_loop()
            udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            udp_sock.bind((RTP_BIND_HOST, 0))
            udp_sock.setblocking(False)
            local_port = udp_sock.getsockname()[1]
            log.info("%s RTP receiver on %s:%d", call_label, RTP_BIND_HOST, local_port)

            receiver = RTPReceiver()
            udp_transport, _ = await loop.create_datagram_endpoint(
                lambda: receiver, sock=udp_sock
            )

            # --- Connect to AMD-API WebSocket ---
            ws_url = f"{AMD_API_WS}?call_id={channel_id}"
            log.info("%s Connecting to AMD-API: %s", call_label, ws_url)

            async with websockets.connect(ws_url, ping_interval=10) as ws:

                # --- Create ExternalMedia channel in Asterisk ---
                external_host = f"{RTP_BIND_HOST}:{local_port}"
                ext_media = await self.ari.channels.externalMedia(
                    app=ARI_APP,
                    external_host=external_host,
                    format="slin",          # PCM16 8kHz mono — matches AMD-API
                )
                log.info(
                    "%s ExternalMedia created id=%s → %s",
                    call_label, ext_media_id, external_host
                )

                # --- Bridge call channel with ExternalMedia channel ---
                bridge = await self.ari.bridges.create(type="mixing")
                bridge_id = bridge.get('id') if isinstance(bridge, dict) else bridge.id
                ext_media_id = ext_media.get('id') if isinstance(ext_media, dict) else ext_media.id
                await self.ari.bridges.addChannel(bridgeId=bridge_id, channel=channel_id)
                await self.ari.bridges.addChannel(bridgeId=bridge_id, channel=ext_media_id)
                log.info("%s Bridge created id=%s", call_label, bridge_id)

                # --- Run audio stream + decision wait concurrently ---
                stream_task   = asyncio.create_task(
                    self._stream_audio(ws, receiver, call_label)
                )
                decision_task = asyncio.create_task(
                    self._wait_decision(ws, call_label)
                )

                done, pending = await asyncio.wait(
                    {stream_task, decision_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if decision_task in done:
                    # Got classification early — cancel audio stream
                    result = decision_task.result()
                    stream_task.cancel()
                else:
                    # Audio timeout reached — request final decision
                    log.info("%s Stream timeout — waiting for final decision", call_label)
                    with contextlib.suppress(Exception):
                        await ws.close()
                    result = await asyncio.wait_for(decision_task, timeout=3.0)

                for t in pending:
                    t.cancel()
                    with contextlib.suppress(Exception):
                        await t

            log.info("%s AMD result: %s", call_label, result.get("classification"))
            await self._route_call(channel, result, call_label, channel_id)

        except Exception as e:
            log.error("%s Unhandled exception: %s", call_label, e, exc_info=True)
            with contextlib.suppress(Exception):
                await self.ari.channels.hangup(channelId=channel_id)
        finally:
            with contextlib.suppress(Exception):
                if bridge is not None:
                    brid = bridge.get('id') if isinstance(bridge, dict) else bridge.id
                    await self.ari.bridges.destroy(bridgeId=brid)
            with contextlib.suppress(Exception):
                if ext_media is not None:
                    em_id = ext_media.get('id') if isinstance(ext_media, dict) else ext_media.id
                    await self.ari.channels.hangup(channelId=em_id)
            if udp_transport is not None:
                udp_transport.close()
            self._active.discard(channel_id)
            log.info("%s Cleanup complete", call_label)

    # -----------------------------------------------------------------------

    async def _stream_audio(self, ws, receiver: RTPReceiver, label: str):
        """
        Read RTP payloads from UDP queue, assemble 20ms frames,
        and send as raw binary over WebSocket — same format as amd_stream.py.
        """
        buffer    = bytearray()
        elapsed   = 0
        frames_sent = 0

        while elapsed < MAX_STREAM_MS:
            payload = await receiver.read(timeout_s=1.0)
            if payload is None:
                continue

            buffer.extend(payload)

            while len(buffer) >= CHUNK_BYTES and elapsed < MAX_STREAM_MS:
                chunk = bytes(buffer[:CHUNK_BYTES])
                del buffer[:CHUNK_BYTES]

                # Send raw binary — AMD-API receives_bytes() handles it
                await ws.send(chunk)
                frames_sent += 1
                elapsed     += CHUNK_MS

        log.info("%s Stream done — %d frames sent (%dms)", label, frames_sent, elapsed)

    # -----------------------------------------------------------------------

    async def _wait_decision(self, ws, label: str) -> dict:
        """
        Wait for classification JSON from AMD-API.
        Expected format: {"classification": "HUMAN", "transcription": "...", "vad": {...}}
        """
        async for raw in ws:
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if "classification" in data:
                log.info(
                    "%s Classification received: %s | text='%s' | vr=%.2f",
                    label,
                    data.get("classification"),
                    data.get("transcription", ""),
                    data.get("vad", {}).get("voice_ratio", 0),
                )
                return data

        log.warning("%s WebSocket closed without classification", label)
        return {"classification": "UNKNOWN"}

    # -----------------------------------------------------------------------

    async def _route_call(self, channel, result: dict, label: str, channel_id: str = ""):
        """
        Set Asterisk channel variables (mirrors amd_stream.py) and
        route the call back into the dialplan.
        """
        classification = result.get("classification", "UNKNOWN")
        transcription  = result.get("transcription", "")
        vad            = result.get("vad", {})
        scores         = result.get("scores", {})
        metrics        = result.get("metrics", {})

        # Map NOT-SURE:* variants to NOT-SURE for dialplan simplicity
        dialplan_result = classification
        if classification.startswith("NOT-SURE"):
            dialplan_result = "NOT-SURE"

        vars_to_set = {
            "STT_RESULT":        dialplan_result,
            "STT_RESULT_FULL":   classification,        # includes :reason suffix
            "STT_TEXT":          transcription,
            "STT_VOICE_RATIO":   str(vad.get("voice_ratio", 0)),
            "STT_VOICE_SEC":     str(vad.get("voice_seconds", 0)),
            "STT_SCORE_MACHINE": str(scores.get("machine", 0)),
            "STT_SCORE_VM":      str(scores.get("voicemail", 0)),
            "STT_SCORE_HUMAN":   str(scores.get("human", 0)),
            "STT_TOTAL_TIME":    str(metrics.get("total_time_sec", 0)),
        }

        for var, val in vars_to_set.items():
            with contextlib.suppress(Exception):
                await self.ari.channels.setChannelVar(channelId=channel_id, variable=var, value=val)

        log.info(
            "%s Vars set — STT_RESULT=%s STT_TEXT='%s' VR=%s",
            label, dialplan_result, transcription,
            vad.get("voice_ratio", 0)
        )

        # Route call back into dialplan
        if dialplan_result in ("VOICEMAIL", "MACHINE", "SILENCE"):
            ctx = DP_CTX_MACHINE
        elif dialplan_result == "HUMAN":
            ctx = DP_CTX_HUMAN
        else:
            ctx = DP_CTX_NOTSURE   # NOT-SURE, UNKNOWN → conservative → agent

        with contextlib.suppress(Exception):
            await self.ari.channels.continueInDialplan(channelId=channel_id, context=ctx, extension="s", priority=1)
            log.info("%s Routed to context: %s", label, ctx)
            return

        log.warning("%s continueInDialplan failed — hanging up", label)
        with contextlib.suppress(Exception):
            await self.ari.channels.hangup(channelId=channel_id)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main():
    log.info("Starting ARI AMD Client")
    log.info("ARI:     %s  app=%s", ARI_URL, ARI_APP)
    log.info("AMD-API: %s", AMD_API_WS)
    log.info("Audio:   %dHz  %dms chunks  max %dms", SAMPLE_RATE, CHUNK_MS, MAX_STREAM_MS)

    ari = await aioari.connect(ARI_URL, ARI_USER, ARI_PASS)
    handler = AMDHandler(ari)
    ari.on_channel_event("StasisStart", handler.handle_call)
    log.info("Listening for Stasis events on app '%s'...", ARI_APP)
    await ari.run(apps=ARI_APP)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Shutdown requested")
