"""Offline tests of the optional live client against a fake local WebSocket."""
import asyncio
import io
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import websockets

from backend.live_smoke import run_audio, with_trailing_silence


class SmokeClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_prints_transcript_claim_and_quick_result(self):
        messages = []
        async def handler(ws):
            await ws.send(json.dumps({"type": "ready"}))
            self.assertIsInstance(await ws.recv(), bytes)
            self.assertEqual(json.loads(await ws.recv())["type"], "stop")
            for event in [
                {"type": "utterance", "text": "The Earth orbits the Sun."},
                {"type": "claim_detected", "claim": {"claim": "The Earth orbits the Sun."}},
                {"type": "warning", "message": "Deepgram closed the connection; waiting for pending fact-checks."},
                {"type": "quick_result", "result": {"verdict": "supported", "suggested_verdict": "supported",
                                                     "research_status": "not_needed", "needs_research": False}},
            ]:
                await ws.send(json.dumps(event))
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            self.assertTrue(await run_audio(b"audio", f"ws://127.0.0.1:{port}", output=messages.append, chunk_delay=0))
        self.assertTrue(any("TRANSCRIPT:" in m for m in messages))
        self.assertTrue(any("Audio warning:" in m for m in messages))
        self.assertIn("LIVE SMOKE TEST PASSED", messages)

    async def test_client_waits_for_research_result(self):
        async def handler(ws):
            await ws.send(json.dumps({"type": "ready"}))
            await ws.recv()
            await ws.send(json.dumps({"type": "quick_result", "result": {"verdict": "unverified",
                                                   "research_status": "pending", "needs_research": True}}))
            await ws.send(json.dumps({"type": "research_started"}))
            await ws.send(json.dumps({"type": "research_result", "result": {"verdict": "partially_supported",
                                                      "research_status": "complete", "needs_research": False}}))
            self.assertEqual(json.loads(await ws.recv())["type"], "stop")
        async with websockets.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            self.assertTrue(await run_audio(b"audio", f"ws://127.0.0.1:{port}", output=lambda _: None, chunk_delay=0))

    def test_trailing_silence_wav(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.wav"
            with wave.open(str(path), "wb") as dest:
                dest.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                dest.writeframes(b"\0" * 320)
            result = with_trailing_silence(path)
            with wave.open(io.BytesIO(result), "rb") as src:
                self.assertEqual(src.getnframes(), 160 + 32000)


if __name__ == "__main__":
    unittest.main()
