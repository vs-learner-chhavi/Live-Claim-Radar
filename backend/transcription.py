"""Live Claim Radar: speech-to-text relay (Member 2).

Browser audio -> this WebSocket -> Deepgram -> transcripts back to the browser.
The Deepgram key stays on the server.

Setup:
    pip install fastapi "uvicorn[standard]" "websockets>=14"
    export DEEPGRAM_API_KEY="..."
    uvicorn transcription:app --reload --port 8000     (run inside backend/)

Messages sent to the browser:
    {"type": "ready"}
    {"type": "interim",   "text", "speaker", "start", "end", "timestamp"}
    {"type": "final",     ...same fields}   a segment that will not change
    {"type": "utterance", ...same fields}   a whole statement, ready to fact-check
    {"type": "error", "message"}
    {"type": "warning", "message"}
    {"type": "done"}
"""
import asyncio
import json
import logging
import os
import ssl
from datetime import datetime, timedelta, timezone
from itertools import groupby
from urllib.parse import urlencode

import certifi
import websockets
from websockets.exceptions import ConnectionClosed
from fastapi import APIRouter, FastAPI, WebSocket

log = logging.getLogger("transcription")

DEEPGRAM_URL = "wss://api.deepgram.com/v1/listen"
DEEPGRAM_PARAMS = {
    "model": "nova-3",
    "language": "en",
    "smart_format": "true",
    "interim_results": "true",
    "endpointing": "300",
    "utterance_end_ms": "1000",
    "diarize_model": "v1",
}
ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
).split(",")

# Quick API timeout (35s) + Research timeout (180s) + breathing room.
# Keep the browser connected after the audio ends while legitimate results drain.
FACT_CHECK_DRAIN_SECONDS = float(os.getenv("FACT_CHECK_DRAIN_SECONDS", "240"))


def deepgram_ssl_context():
    # Preserve system/custom SSL trust, and add the bundled public CA store.
    # Never disable certificate verification.
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


router = APIRouter()

# Claim-checking teammate: set this to an async function(utterance, send).
# `utterance` is the dict described above; `await send(dict)` reaches the browser.
on_utterance = None


class Session:
    def __init__(self, browser: WebSocket):
        self.browser = browser
        self.started_at = None  # wall-clock time of the first audio chunk
        self.pending = []  # final segments of the statement in progress
        self.tasks = set()
        self.audio_stopped = False
        self.disconnected = False
        self.had_utterance = False

    async def send(self, message: dict):
        try:
            await self.browser.send_json(message)
        except Exception:
            self.disconnected = True  # the browser has already gone

    def segments(self, alternative: dict, kind: str):
        """Split one Deepgram result into one segment per speaker."""
        base = self.started_at or datetime.now(timezone.utc)
        words = alternative.get("words", [])
        for speaker, run in groupby(words, key=lambda w: w.get("speaker")):
            run = list(run)
            yield {
                "type": kind,
                "text": " ".join(w.get("punctuated_word", w["word"]) for w in run),
                "speaker": speaker,
                "start": run[0]["start"],
                "end": run[-1]["end"],
                "timestamp": (base + timedelta(seconds=run[0]["start"])).isoformat(),
            }

    async def flush(self):
        """Join the pending segments into one utterance."""
        if not self.pending:
            return
        utterance = {
            **self.pending[0],
            "type": "utterance",
            "text": " ".join(s["text"] for s in self.pending),
            "end": self.pending[-1]["end"],
        }
        self.pending = []
        self.had_utterance = True
        await self.send(utterance)
        if on_utterance:
            # Run in the background so a slow fact-check never stalls transcription.
            task = asyncio.create_task(on_utterance(utterance, self.send))
            self.tasks.add(task)
            task.add_done_callback(self._task_done)

    def _task_done(self, task):
        self.tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("on_utterance failed", exc_info=task.exception())

    async def handle(self, message: dict):
        if message.get("type") == "UtteranceEnd":
            await self.flush()
            return
        if message.get("type") != "Results":
            return
        alternative = message["channel"]["alternatives"][0]
        is_final = message.get("is_final", False)
        for segment in self.segments(alternative, "final" if is_final else "interim"):
            if is_final:
                if self.pending and self.pending[-1]["speaker"] != segment["speaker"]:
                    await self.flush()
                self.pending.append(segment)
            await self.send(segment)
        # A short pause can fall mid-sentence, so wait for the sentence to end.
        # UtteranceEnd (above) still flushes speech that trails off.
        if message.get("speech_final") and self.pending and self.pending[-1]["text"].endswith((".", "?", "!")):
            await self.flush()


async def browser_to_deepgram(browser: WebSocket, deepgram, session: Session):
    while True:
        message = await browser.receive()
        if message["type"] == "websocket.disconnect":
            session.disconnected = True
            session.audio_stopped = True
            break
        if message.get("bytes"):
            if session.started_at is None:
                session.started_at = datetime.now(timezone.utc)
            await deepgram.send(message["bytes"])
        elif message.get("text") and json.loads(message["text"]).get("type") == "stop":
            session.audio_stopped = True
            break
    # Deepgram may already have finished a finite WAV when stop arrives.
    try:
        await deepgram.send(json.dumps({"type": "CloseStream"}))
    except ConnectionClosed:
        if not session.audio_stopped:
            raise


async def deepgram_to_browser(deepgram, session: Session):
    try:
        async for raw in deepgram:
            await session.handle(json.loads(raw))
    finally:
        # Keep finalized audio even if the provider closes before UtteranceEnd.
        await session.flush()


async def keep_alive(deepgram):
    while True:
        await asyncio.sleep(4)
        await deepgram.send(json.dumps({"type": "KeepAlive"}))


@router.websocket("/ws/transcribe")
async def transcribe(browser: WebSocket):
    # Stops other websites from using your Deepgram credits.
    if browser.headers.get("origin") not in ALLOWED_ORIGINS:
        await browser.close(code=1008)
        return
    await browser.accept()
    session = Session(browser)
    key = os.getenv("DEEPGRAM_API_KEY")
    if not key:
        await session.send({"type": "error", "message": "DEEPGRAM_API_KEY is not set"})
        await browser.close()
        return

    try:
        url = f"{DEEPGRAM_URL}?{urlencode(DEEPGRAM_PARAMS)}"
        async with websockets.connect(
            url, additional_headers={"Authorization": f"Token {key}"}, ssl=deepgram_ssl_context()
        ) as deepgram:
            await session.send({"type": "ready"})
            upload = asyncio.create_task(browser_to_deepgram(browser, deepgram, session))
            download = asyncio.create_task(deepgram_to_browser(deepgram, session))
            ping = asyncio.create_task(keep_alive(deepgram))
            try:
                done, _ = await asyncio.wait(
                    {upload, download}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    task.result()  # surface errors
                if upload in done:
                    await asyncio.wait_for(download, timeout=10)
                elif not session.audio_stopped:
                    # Finite audio providers can finish before the downstream
                    # quick/research tasks. Do not invalidate accepted claims.
                    await session.send({
                        "type": "warning" if session.had_utterance else "error",
                        "message": "Deepgram closed the connection; waiting for pending fact-checks."
                                   if session.had_utterance else "Deepgram closed the connection",
                    })
            finally:
                for task in (upload, download, ping):
                    task.cancel()
                await asyncio.gather(upload, download, ping, return_exceptions=True)
    except Exception as exc:
        log.exception("transcription failed")
        await session.send({
            "type": "warning" if session.had_utterance else "error",
            "message": f"Transcription ended: {exc}" if session.had_utterance else f"Transcription failed: {exc}",
        })

    # Deepgram's socket and the browser socket have separate lifetimes.
    # Drain already accepted utterances, even if Deepgram ended unexpectedly.
    if session.tasks:
        pending = set(session.tasks)
        if not session.disconnected:
            _, pending = await asyncio.wait(pending, timeout=FACT_CHECK_DRAIN_SECONDS)
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            if not session.disconnected:
                await session.send({"type": "warning", "message": "Some fact-checks timed out before completion."})
    await session.send({"type": "done"})
    try:
        await browser.close()
    except Exception:
        pass


app = FastAPI()
app.include_router(router)

