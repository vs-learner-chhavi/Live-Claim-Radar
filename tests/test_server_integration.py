"""Combined server integration using actual teammate API-client/formatter code.

All upstream HTTP/WebSocket responses are controlled fixtures. No keys, API
credits or network access are used.
"""
import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from fastapi.testclient import TestClient
import server
import config
from cache import clear_cache
from test_claim_integration import FakeDeepgram


REAL_ASYNC_CLIENT = httpx.AsyncClient
CLAIM = "GDP increased by 7%."


class FakeYouAPI:
    def __init__(self, *, answer="Verdict: Supported. Fixture explanation.",
                 citations=True, research_failed=False, incomplete=False):
        self.answer = answer
        self.citations = citations
        self.research_failed = research_failed
        self.incomplete = incomplete
        self.calls = []

    def handle(self, request):
        payload = json.loads(request.content)
        path = request.url.path
        self.calls.append((path, payload))
        if path.endswith("/search"):
            return httpx.Response(200, json={"results": {"web": [{
                "title": "Fixture statistics", "url": "https://example.org/stats",
                "contents": {"highlights": ["The sample period grew by 7%."]},
            }]}})
        if path.endswith("/answer"):
            return httpx.Response(200, json={
                "answer": self.answer,
                "citations": [{"source": "https://example.org/stats", "excerpts": ["Fixture 7%."]}] if self.citations else [],
                "results": {"web": []},
            })
        if path.endswith("/research"):
            if self.research_failed:
                return httpx.Response(503, json={"error": "fixture failure"})
            return httpx.Response(200, json={
                "status": "in_progress" if self.incomplete else "completed",
                "output": {"content": "Verdict: Partially Supported. The period needs context.",
                           "sources": [{"title": "Fixture official report", "url": "https://example.org/official",
                                        "snippets": ["Quarter only."]}]},
            })
        raise AssertionError(f"Unexpected upstream endpoint: {path}")

    def client(self, *args, **kwargs):
        return REAL_ASYNC_CLIENT(*args, transport=httpx.MockTransport(self.handle), **kwargs)


class CombinedBackendTests(unittest.TestCase):
    def setUp(self):
        clear_cache()
        self.addCleanup(clear_cache)

    def test_rest_quick_uses_real_http_clients_formatter_and_verdict(self):
        api = FakeYouAPI()
        with patch.object(config, "YDC_API_KEY", "fixture"), patch.object(httpx, "AsyncClient", side_effect=api.client):
            with TestClient(server.app) as client:
                response = client.post("/api/check", json={"claim": CLAIM})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["verdict_result"]["verdict"], "supported")
                self.assertEqual(result["verdict_result"]["citation_count"], 1)
                self.assertEqual(result["quick_check"]["citations_source"], "answer_api")
                self.assertEqual(client.get("/api/health").status_code, 200)
                # A duplicate manual request should use Member 2's cache.
                self.assertTrue(client.post("/api/check", json={"claim": CLAIM}).json()["cached"])
        self.assertCountEqual([path for path, _ in api.calls], ["/v1/search", "/v1/answer"])
        answer_query = next(payload["query"] for path, payload in api.calls if path.endswith("/answer"))
        self.assertIn("Conflicting Evidence", answer_query)
        self.assertIn(CLAIM, answer_query)
        self.assertLessEqual(len(answer_query), 400)

    def test_search_fallback_is_not_an_explicit_answer_citation(self):
        api = FakeYouAPI(answer="Verdict: Supported. Fixture explanation.", citations=False)
        with patch.object(config, "YDC_API_KEY", "fixture"), patch.object(httpx, "AsyncClient", side_effect=api.client):
            with TestClient(server.app) as client:
                result = client.post("/api/check", json={"claim": CLAIM}).json()
        self.assertEqual(result["quick_check"]["citations_source"], "search_fallback")
        self.assertGreater(len(result["quick_check"]["citations"]), 0)
        verdict = result["verdict_result"]
        self.assertEqual(verdict["suggested_verdict"], "supported")
        self.assertEqual(verdict["verdict"], "unverified")
        self.assertEqual(verdict["citation_count"], 0)
        self.assertTrue(verdict["needs_research"])
        self.assertGreater(len(verdict["sources"]), 0)

    def test_rest_research_preserves_provider_references_and_verdict(self):
        api = FakeYouAPI(answer="Verdict: Insufficient Evidence.", citations=False)
        with patch.object(config, "YDC_API_KEY", "fixture"), patch.object(httpx, "AsyncClient", side_effect=api.client):
            with TestClient(server.app) as client:
                result = client.post("/api/research", json={"claim": CLAIM}).json()
        self.assertEqual(result["research"]["sources_origin"], "research_api")
        self.assertEqual(result["verdict_result"]["verdict"], "partially_supported")
        self.assertEqual(result["verdict_result"]["research_status"], "complete")
        self.assertEqual(result["verdict_result"]["citation_count"], 1)
        self.assertCountEqual([path for path, _ in api.calls], ["/v1/search", "/v1/answer", "/v1/research"])

    def _websocket_run(self, api):
        with patch.dict(os.environ, {"DEEPGRAM_API_KEY": "fixture"}), patch.object(config, "YDC_API_KEY", "fixture"), patch.object(httpx, "AsyncClient", side_effect=api.client), patch.object(server.transcription.websockets, "connect", return_value=FakeDeepgram()):
            with TestClient(server.app) as client:
                with client.websocket_connect("/ws/transcribe", headers={"origin": "http://localhost:5173"}) as ws:
                    self.assertEqual(ws.receive_json()["type"], "ready")
                    ws.send_bytes(b"fixture-audio")
                    events = [ws.receive_json() for _ in range(6)]
                    self.assertEqual([event["type"] for event in events],
                                     ["final", "utterance", "claim_detected", "quick_result", "research_started", "research_result"])
                    ws.send_json({"type": "stop"})
                    self.assertEqual(ws.receive_json()["type"], "done")
        return events

    def test_combined_websocket_actual_fact_checker_and_research_only(self):
        api = FakeYouAPI(answer="Verdict: Partially Supported. Fixture explanation.", citations=False)
        events = self._websocket_run(api)
        detected, quick, research = events[2]["claim"], events[3]["result"], events[5]["result"]
        self.assertEqual(quick["verdict"], "unverified")
        self.assertEqual(research["verdict"], "partially_supported")
        self.assertEqual(research["research_status"], "complete")
        self.assertEqual(detected["claim_id"], research["claim_id"])
        self.assertEqual(detected["timestamp"], 3.25)
        # No repeated Search/Answer request when the pipeline triggers Research.
        self.assertCountEqual([path for path, _ in api.calls], ["/v1/search", "/v1/answer", "/v1/research"])

    def test_combined_websocket_http_failure_preserves_quick_verdict(self):
        api = FakeYouAPI(answer="Verdict: Partially Supported. Fixture.", research_failed=True)
        events = self._websocket_run(api)
        self.assertEqual(events[3]["result"]["verdict"], "partially_supported")
        self.assertEqual(events[5]["result"]["verdict"], "partially_supported")
        self.assertEqual(events[5]["result"]["research_status"], "failed")

    def test_combined_websocket_incomplete_provider_research_not_success(self):
        api = FakeYouAPI(answer="Verdict: Insufficient Evidence.", incomplete=True)
        events = self._websocket_run(api)
        self.assertEqual(events[5]["result"]["research_status"], "incomplete")
        self.assertEqual(events[5]["result"]["verdict"], "unverified")

    def test_long_claim_never_silently_truncated_into_different_answer(self):
        claim = "GDP increased " + "by a documented amount " * 20
        api = FakeYouAPI()
        with patch.object(config, "YDC_API_KEY", "fixture"), patch.object(httpx, "AsyncClient", side_effect=api.client):
            with TestClient(server.app) as client:
                result = client.post("/api/check", json={"claim": claim}).json()
        self.assertEqual([path for path, _ in api.calls], ["/v1/search"])
        self.assertIsNotNone(result["errors"]["answer"])
        self.assertEqual(result["verdict_result"]["verdict"], "unverified")
        self.assertTrue(result["verdict_result"]["needs_research"])


if __name__ == "__main__":
    unittest.main()
