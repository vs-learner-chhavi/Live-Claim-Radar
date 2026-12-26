"""Bridge Member 1's transcription hook to our claim intelligence pipeline.

No API calls are implemented here. The server supplies Member 2's functions:

    from backend import transcription
    from backend.claim_integration import install_transcription_hook
    from backend.fact_checker import check_claim, deep_research

    install_transcription_hook(transcription, check_claim, deep_research)

Mount transcription.router from the SAME module object on the FastAPI app.
One FactCheckPipeline per WebSocket session (deduplication and research budget
never leak across users). The hook receives finalized "utterance" messages.
"""
from __future__ import annotations

import math
from weakref import WeakKeyDictionary

try:
    from .verdict_engine import FactCheckPipeline
    from .claim_nlp import get_nlp, get_embedder
except ImportError:  # running uvicorn from backend/
    from verdict_engine import FactCheckPipeline
    from claim_nlp import get_nlp, get_embedder


def warmup_claim_models() -> dict:
    """Optional startup step, before accepting audio; no model downloads."""
    nlp = get_nlp()
    embedder = get_embedder()
    return {"nlp": nlp is not None, "semantic": embedder is not None}


def _seconds(value):
    return (float(value) if isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 else None)


def make_utterance_handler(check_claim, deep_research=None, *, max_research_calls=5):
    """Create the async callback required by transcription.on_utterance.

    The callback's send argument is the actual Session.send bound method.
    Weak session keys release the pipeline when the connection goes away.
    """
    sessions = WeakKeyDictionary()

    async def on_utterance(utterance, send):
        if not isinstance(utterance, dict) or utterance.get("type") != "utterance":
            return
        text = utterance.get("text")
        if not isinstance(text, str) or not text.strip():
            return
        # Each call creates a fresh bound method but __self__ is the same session.
        session = getattr(send, "__self__", None)
        if session is None:
            session = send  # also supports a stable async callback in tests
        pipeline = sessions.get(session)
        if pipeline is None:
            pipeline = FactCheckPipeline(check_claim, deep_research, max_research_calls=max_research_calls)
            sessions[session] = pipeline

        # Transcription's "timestamp" is ISO wall-clock time, not the seconds
        # expected by our existing frontend contract. Prefer audio "start".
        start = _seconds(utterance.get("start"))
        if start is None:
            start = _seconds(utterance.get("timestamp"))
        end = _seconds(utterance.get("end"))
        wall_time = utterance.get("timestamp")
        metadata = {
            "speaker": utterance.get("speaker"),
            "end_timestamp": end if start is None or end is None or end >= start else None,
            "timestamp_iso": wall_time if isinstance(wall_time, str) else None,
        }

        async for event in pipeline.process(text, timestamp=start, is_final=True):
            # Keep the existing four event types, adding speaker/wall time only.
            # Do not forward a second "utterance" event: transcription already did.
            if event["type"] == "claim_detected":
                event = {**event, "claim": {**event["claim"], **metadata}}
            elif event["type"] in {"quick_result", "research_result"}:
                event = {**event, "result": {**event["result"], **metadata}}
            await send(event)

    return on_utterance


def install_transcription_hook(transcription_module, check_claim, deep_research=None, *, max_research_calls=5):
    """Attach the handler to the provided module rather than importing it twice."""
    if not hasattr(transcription_module, "on_utterance"):
        raise ValueError("The transcription module must expose on_utterance.")
    if transcription_module.on_utterance is not None:
        raise RuntimeError("An utterance callback is already installed; avoid duplicate fact-checks.")
    handler = make_utterance_handler(check_claim, deep_research, max_research_calls=max_research_calls)
    transcription_module.on_utterance = handler
    return handler
