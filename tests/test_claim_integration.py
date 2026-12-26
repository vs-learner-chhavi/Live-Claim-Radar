"""Integration of the real transcript relay with our claim pipeline.

All Deepgram messages and You.com responses are synthetic. No API keys or
network calls are used, including when testing the actual WebSocket route.
"""
import asyncio
import json
import os
import ssl
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from backend.claim_integration import make_utterance_handler, install_transcription_hook

try:
    from backend import transcription
    from fastapi.testclient import TestClient
except ImportError:
    transcription = None
    TestClient = None


def quick_fixture(label="Supported"):
    return {
        "quick_check": {
            "text": f"Verdict: {label}\nFixture explanation.",
            "citations": [{"url": "https://example.org/report", "excerpts": ["Fixture data."]}],
            "web_results": [],
        },
        "search_evidence": [], "research": None,
        "status": "pending_verdict", "errors": {"search": None, "answer": None},
    }


def deepgram_message(text="GDP increased by 7%.", *, final=True, speech_final=True, start=3.25, speaker=0):
    words = [
        {"word": word.strip(".").lower(), "punctuated_word": word,
         "start": start + i * 0.2, "end": start + (i + 1) * 0.2, "speaker": speaker}
        for i, word in enumerate(text.split())
    ]
    return {"type": "Results", "is_final": final, "speech_final": speech_final,
            "channel": {"alternatives": [{"words": words}]}}


class RecordingBrowser:
    def __init__(self):
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)


@unittest.skipIf(transcription is None, "Install backend/requirements-integration.txt")
class TranscriptIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def run_session(self, handler, messages):
        browser = RecordingBrowser()
        session = transcription.Session(browser)
        session.started_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
        with patch.object(transcription, "on_utterance", handler):
            for message in messages:
                await session.handle(message)
            await asyncio.gather(*list(session.tasks))
        return browser, session

    async def test_utterance_to_claim_and_quick_result_with_audio_metadata(self):
        calls = []
        async def quick(text):
            calls.append(text)
            return quick_fixture()
        browser, _ = await self.run_session(make_utterance_handler(quick), [
            deepgram_message(final=False, speech_final=False), deepgram_message(),
        ])
        self.assertEqual([m["type"] for m in browser.messages],
                         ["interim", "final", "utterance", "claim_detected", "quick_result"])
        claim = browser.messages[3]["claim"]
        result = browser.messages[4]["result"]
        self.assertEqual(calls, ["GDP increased by 7%."])
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(claim["claim_id"], result["claim_id"])
        self.assertEqual(claim["timestamp"], 3.25)
        self.assertEqual(result["timestamp"], 3.25)
        self.assertEqual(result["speaker"], 0)
        self.assertEqual(result["timestamp_iso"], "2025-01-01T00:00:03.250000+00:00")
        self.assertGreater(result["end_timestamp"], 3.25)

    async def test_interim_and_final_segment_without_utterance_never_trigger(self):
        calls = []
        async def quick(text):
            calls.append(text)
            return quick_fixture()
        browser, _ = await self.run_session(make_utterance_handler(quick), [
            deepgram_message(final=False, speech_final=False),
            deepgram_message(final=True, speech_final=False),
        ])
        self.assertEqual(calls, [])
        self.assertEqual([m["type"] for m in browser.messages], ["interim", "final"])

    async def test_utterance_end_flushes_pending_segments(self):
        calls = []
        async def quick(text):
            calls.append(text)
            return quick_fixture()
        browser, _ = await self.run_session(make_utterance_handler(quick), [
            deepgram_message(final=True, speech_final=False), {"type": "UtteranceEnd"},
        ])
        self.assertEqual(calls, ["GDP increased by 7%."])
        self.assertEqual([m["type"] for m in browser.messages],
                         ["final", "utterance", "claim_detected", "quick_result"])

    async def test_duplicate_history_is_session_scoped_even_with_concurrent_tasks(self):
        calls = []
        async def quick(text):
            calls.append(text)
            await asyncio.sleep(0.01)
            return quick_fixture()
        handler = make_utterance_handler(quick)
        first, session1 = await self.run_session(handler, [
            deepgram_message(), deepgram_message(start=8),
        ])
        self.assertEqual(len(calls), 1)
        self.assertEqual(sum(m["type"] == "quick_result" for m in first.messages), 1)
        second, session2 = await self.run_session(handler, [deepgram_message()])
        self.assertEqual(len(calls), 2)
        self.assertIsNot(session1, session2)
        self.assertEqual(sum(m["type"] == "quick_result" for m in second.messages), 1)

    async def test_research_uses_same_claim_id_and_updates_verdict(self):
        async def quick(text):
            return quick_fixture("Insufficient Evidence")
        async def deep(text):
            return {"research": {
                "summary": "Verdict: Unsupported",
                "citations": [{"url": "https://example.org/official", "excerpt": "Fixture."}],
                "status": "completed",
            }}
        browser, _ = await self.run_session(make_utterance_handler(quick, deep), [
            deepgram_message(speaker=2),
        ])
        self.assertEqual([m["type"] for m in browser.messages],
                         ["final", "utterance", "claim_detected", "quick_result", "research_started", "research_result"])
        initial, final = browser.messages[3]["result"], browser.messages[5]["result"]
        self.assertEqual(initial["verdict"], "unverified")
        self.assertEqual(final["verdict"], "contradicted")
        self.assertEqual(final["claim_id"], initial["claim_id"])
        self.assertEqual(browser.messages[4]["claim_id"], final["claim_id"])
        self.assertEqual(final["speaker"], 2)


class FakeDeepgram:
    """Scripted async WebSocket substitute. No network traffic."""
    def __init__(self):
        self.queue = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.queue.get()
        if item is None:
            raise StopAsyncIteration
        return json.dumps(item)

    async def send(self, payload):
        if isinstance(payload, bytes):
            await self.queue.put(deepgram_message())
        elif json.loads(payload).get("type") == "CloseStream":
            await self.queue.put(None)


@unittest.skipIf(transcription is None or TestClient is None, "Install backend/requirements-integration.txt")
class WebSocketIntegrationTests(unittest.TestCase):
    def test_real_transcription_websocket_with_simulated_upstream(self):
        calls = []
        async def quick(text):
            calls.append(text)
            return quick_fixture()
        with patch.object(transcription, "on_utterance", None), patch.dict(os.environ, {"DEEPGRAM_API_KEY": "fixture-token"}):
            handler = install_transcription_hook(transcription, quick)
            self.assertIs(transcription.on_utterance, handler)
            with self.assertRaises(RuntimeError):
                install_transcription_hook(transcription, quick)
            with patch.object(transcription.websockets, "connect", return_value=FakeDeepgram()) as connect:
                with TestClient(transcription.app) as client:
                    with client.websocket_connect("/ws/transcribe", headers={"origin": "http://localhost:5173"}) as ws:
                        self.assertEqual(ws.receive_json()["type"], "ready")
                        ws.send_bytes(b"synthetic-audio")
                        events = [ws.receive_json() for _ in range(4)]
                        self.assertEqual([event["type"] for event in events],
                                         ["final", "utterance", "claim_detected", "quick_result"])
                        self.assertEqual(events[-1]["result"]["verdict"], "supported")
                        ws.send_json({"type": "stop"})
                        self.assertEqual(ws.receive_json()["type"], "done")
                connect.assert_called_once()
            self.assertEqual(calls, ["GDP increased by 7%."])


    def test_upstream_closes_while_fact_check_is_still_running(self):
        class FiniteDeepgram(FakeDeepgram):
            async def send(self, payload):
                if isinstance(payload, bytes):
                    await self.queue.put(deepgram_message())
                    await self.queue.put(None)
                else:
                    await super().send(payload)

        async def quick(text):
            await asyncio.sleep(0.08)
            return quick_fixture()

        with patch.object(transcription, "on_utterance", None), patch.dict(os.environ, {"DEEPGRAM_API_KEY": "fixture-token"}):
            install_transcription_hook(transcription, quick)
            with patch.object(transcription.websockets, "connect", return_value=FiniteDeepgram()):
                with TestClient(transcription.app) as client:
                    with client.websocket_connect("/ws/transcribe", headers={"origin": "http://localhost:5173"}) as ws:
                        self.assertEqual(ws.receive_json()["type"], "ready")
                        ws.send_bytes(b"finite-audio")
                        events = [ws.receive_json() for _ in range(6)]
        types = [event["type"] for event in events]
        self.assertIn("warning", types)
        self.assertNotIn("error", types)
        self.assertIn("quick_result", types)
        self.assertEqual(types[-1], "done")
        self.assertEqual(next(e["result"]["verdict"] for e in events if e["type"] == "quick_result"), "supported")

    def test_tls_verification_is_enabled(self):
        context = transcription.deepgram_ssl_context()
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)


if __name__ == "__main__":
    unittest.main()
