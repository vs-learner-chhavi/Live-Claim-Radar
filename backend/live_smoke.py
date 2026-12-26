"""Optional live smoke test: Mac speech -> local server -> Deepgram -> You.com.

Run from repository root with the combined server already running:
    python backend/live_smoke.py

This consumes real team API credits. No secrets are read or printed by the
client; the running backend uses its own .env. Uses macOS say/afconvert by
default, or --wav with 16 kHz mono PCM WAV audio. Research is conditional.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import websockets


def with_trailing_silence(path: Path) -> bytes:
    """Return a valid 16k mono WAV with two seconds of silence for utterance end."""
    with wave.open(str(path), "rb") as src:
        if (src.getnchannels(), src.getsampwidth(), src.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected uncompressed 16-bit mono WAV at 16000 Hz.")
        frames = src.readframes(src.getnframes())
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        dst.writeframes(frames + bytes(2 * 16000 * 2))
    return out.getvalue()


def generate_mac_audio(text: str, target: Path) -> None:
    if not shutil.which("say") or not shutil.which("afconvert"):
        raise RuntimeError("macOS say/afconvert unavailable. Use --wav with a 16k mono PCM WAV.")
    aiff = target.with_suffix(".aiff")
    subprocess.run(["say", "-r", "150", "-o", str(aiff), text], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1",
                    str(aiff), str(target)], check=True)


def _print_result(kind: str, result: dict, output) -> None:
    output(json.dumps({
        "event": kind,
        "claim": result.get("claim"),
        "claim_id": result.get("claim_id"),
        "verdict": result.get("verdict"),
        "suggested_verdict": result.get("suggested_verdict"),
        "citation_count": result.get("citation_count"),
        "source_count": len({s.get("url") for s in result.get("sources", []) if isinstance(s, dict)}),
        "needs_research": result.get("needs_research"),
        "research_status": result.get("research_status"),
    }, indent=2))


async def run_audio(audio: bytes, url: str, *, output=print, chunk_delay=0.1,
                    quick_timeout=75, research_timeout=200) -> bool:
    """Return True if quick check and any requested Research complete usefully."""
    async with websockets.connect(url, origin="http://localhost:5173", max_size=16 * 1024 * 1024) as ws:
        first = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
        if first.get("type") != "ready":
            output(f"Backend did not accept the audio session: {first.get('message', first.get('type'))}")
            return False
        output("CONNECTED: backend and Deepgram reported ready.")
        for i in range(0, len(audio), 3200):
            await ws.send(audio[i:i + 3200])
            await asyncio.sleep(chunk_delay)
        # This is a finite WAV, not an ongoing microphone. Signal EOF now,
        # so Deepgram flushes before its own connection closes.
        await ws.send(json.dumps({"type": "stop"}))
        output("Audio sent and stop requested. Waiting for a finalized utterance and fact-check...")

        seen_claim = False
        seen_quick = False
        needs_research = False
        success = False
        loop = asyncio.get_running_loop()
        deadline = loop.time() + quick_timeout
        while True:
            try:
                message = json.loads(await asyncio.wait_for(ws.recv(), timeout=max(0.05, deadline - loop.time())))
            except asyncio.TimeoutError:
                output("Timed out waiting for a completed result.")
                return False
            kind = message.get("type")
            if kind == "utterance":
                output(f"TRANSCRIPT: {message.get('text', '')}")
            elif kind == "claim_detected":
                seen_claim = True
                output(f"CLAIM DETECTED: {message.get('claim', {}).get('claim', '')}")
            elif kind == "quick_result":
                seen_quick = True
                result = message.get("result", {})
                _print_result(kind, result, output)
                needs_research = result.get("needs_research") and result.get("research_status") == "pending"
                if needs_research:
                    deadline = loop.time() + research_timeout
                else:
                    success = result.get("research_status") != "quick_check_failed" and not result.get("needs_research")
                    break
            elif kind == "research_started":
                output("Research started. It may take a minute or more.")
            elif kind == "research_result":
                result = message.get("result", {})
                _print_result(kind, result, output)
                success = seen_quick and result.get("research_status") == "complete"
                break
            elif kind == "warning":
                output(f"Audio warning: {message.get('message', 'Unknown warning')}")
            elif kind == "error":
                output(f"Backend reported an error: {message.get('message', 'Unknown error')}")
                if not seen_claim:
                    return False
                output("A claim was already accepted; waiting for its fact-check result.")
            elif kind == "done":
                output("Session ended before a complete fact-check result.")
                return False

        output("LIVE SMOKE TEST PASSED" if success else "LIVE SMOKE TEST INCOMPLETE — inspect the status above.")
        return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claim", default="The Earth orbits the Sun.")
    parser.add_argument("--wav", type=Path, help="Use a 16k mono PCM WAV instead of macOS speech.")
    parser.add_argument("--url", default="ws://localhost:8000/ws/transcribe")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="claim-radar-smoke-") as temp:
        path = args.wav or Path(temp) / "speech.wav"
        try:
            if args.wav is None:
                generate_mac_audio(args.claim, path)
            audio = with_trailing_silence(path)
            passed = asyncio.run(run_audio(audio, args.url))
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, websockets.exceptions.WebSocketException) as exc:
            print(f"Live smoke test failed: {exc}")
            passed = False
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
