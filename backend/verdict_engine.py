"""Evidence normalization, conservative verdicts and async pipeline orchestration.

Integration contract (all dicts are JSON serializable):
* Quick checker: async check_claim(claim_text) -> {"quick_check": {
  "text": ..., "citations": [...], "web_results": [...]}, "search_evidence": [...]}
  Legacy {"search": {...}, "answer": {...}} also works.
* Deep researcher: async deep_research(claim_text) -> {"research": {
  "summary": ..., "findings": [...], "sources": [...], "citations": [...],
  "status": "completed"}} (or direct normalized research object).
  Raw {"output": {...}} also works.
* Compact normalized evidence: {"url", "title", "excerpt", "stance",
  "date" (optional), "relevant" (optional), "source_type" (optional)}
  stance: supports | contradicts | partial | neutral.
* Optional explicit Answer labels: "Verdict: supported" etc. at start of a line.
  A standalone leading verdict ("Partially supported. ...") is also accepted.
  Only promote explicit labels with actual citations to a verdict. Uncited
  model labels are retained as suggested_verdict, not proof.

FactCheckPipeline takes injected functions so no keys/network are necessary for
unit tests; the server owns API calls, transport, and per-session concurrency.
"""
from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from urllib.parse import urlsplit, urlunsplit

try:
    from .claim_extractor import ClaimExtractor
except ImportError:  # support running from backend/ with uvicorn server:app
    from claim_extractor import ClaimExtractor


VERDICTS = {
    "supported", "contradicted", "partially_supported", "conflicting", "unverified"
}
_STANCES = {"supports", "contradicts", "partial", "neutral"}
# "Unsupported" is the teammate's refutation label, distinct from
# "Insufficient Evidence"; it is still subject to the citation/evidence guard.
_LABEL_ALIASES = {
    "supported": "supported",
    "partially_supported": "partially_supported",
    "unsupported": "contradicted",
    "contradicted": "contradicted",
    "conflicting_evidence": "conflicting",
    "conflicting": "conflicting",
    "insufficient_evidence": "unverified",
    "unverified": "unverified",
}
_LABEL_PATTERN = (
    r"(partially[ _-]supported|conflicting[ _-]evidence|insufficient[ _-]evidence|"
    r"unsupported|supported|contradicted|conflicting|unverified)"
)
_LABEL = re.compile(
    r"^\s*(?:[-*]\s*)?\*{0,2}verdict\*{0,2}\s*:\s*\*{0,2}"
    + _LABEL_PATTERN + r"\*{0,2}(?:\s*[.!]?\s*)$", re.I | re.M,
)
_LEADING_LABEL = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\*{0,2}verdict\*{0,2}\s*:\s*)?\*{0,2}"
    + _LABEL_PATTERN + r"\*{0,2}\s*(?:[.!:]|$)", re.I,
)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(x.strip() for x in value if isinstance(x, str) and x.strip())
    return ""


def _url(value) -> str:
    if not isinstance(value, str):
        return ""
    try:
        parts = urlsplit(value.strip())
        if parts.scheme.lower() not in {"https", "http"} or not parts.hostname:
            return ""
        if parts.username or parts.password:
            return ""
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(),
                           parts.path or "/", parts.query, ""))
    except ValueError:
        return ""


def _source(item: dict, *, allow_stance: bool = False) -> dict | None:
    """Normalize one citation, search hit or explicitly assessed evidence item."""
    item = _dict(item)
    raw_source = item.get("source")
    nested = _dict(raw_source)
    url = _url(item.get("url") or item.get("source_url") or nested.get("url") or raw_source)
    if not url:
        return None
    excerpt = (
        _text(item.get("excerpt")) or _text(item.get("excerpts"))
        or _text(item.get("highlights"))
        or _text(_dict(item.get("contents")).get("highlights"))
        or _text(item.get("snippets")) or _text(item.get("description"))
        or _text(nested.get("excerpt"))
    )
    stance = item.get("stance", "neutral") if allow_stance else "neutral"
    if not isinstance(stance, str) or stance not in _STANCES or item.get("relevant") is False or not excerpt:
        stance = "neutral"
    return {
        "url": url,
        "title": _text(item.get("title")) or _text(item.get("name")) or _text(nested.get("title")) or urlsplit(url).hostname,
        "excerpt": excerpt,
        "stance": stance,
        "date": item.get("date") or item.get("publication_date") or item.get("page_age") or nested.get("date"),
        "source_type": item.get("source_type", "unknown"),
    }


def _dedupe(items: list[dict]) -> list[dict]:
    """Deduplicate exact source/stance pairs, preserving conflicting excerpts."""
    seen = set()
    output = []
    for item in items:
        key = (item["url"], item["stance"], item["excerpt"])
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output


def _canonical_label(label) -> str | None:
    if not isinstance(label, str):
        return None
    return _LABEL_ALIASES.get(re.sub(r"[ _-]+", "_", label.strip().lower()))


def _verdict_label(content, explicit=None) -> str | None:
    label = _canonical_label(explicit)
    if label:
        return label
    if isinstance(content, str):
        match = _LABEL.search(content) or _LEADING_LABEL.match(content)
        if match:
            return _canonical_label(match.group(1))
    return None


def _research_state(result: dict) -> str | None:
    """Return failed/incomplete for explicit non-success; absence is legacy."""
    nested = _dict(result.get("research"))
    research = nested if "research" in result else result
    if (_dict(result.get("errors")).get("research") or research.get("error")
            or _dict(research.get("errors")).get("research")
            or result.get("error")):
        return "failed"
    status = research.get("status") or research.get("research_status")
    if "research" in result:
        # An explicit outer failure must not be overridden by stale nested data.
        outer = result.get("status")
        if isinstance(outer, str) and outer.strip().lower() in {"failed", "error", "timeout", "cancelled", "canceled"}:
            return "failed"
        if not status and not nested and result.get("research_triggered"):
            return "incomplete"
    if isinstance(status, str) and status.strip():
        key = re.sub(r"[ -]+", "_", status.strip().lower())
        if key in {"failed", "error", "timeout", "timed_out", "cancelled", "canceled", "failure"}:
            return "failed"
        if key not in {"complete", "completed", "success", "successful", "succeeded", "done", "finished"}:
            return "incomplete"
    return None


def _reference_ids(item: dict) -> list[str]:
    return [str(item[key]) for key in ("id", "source_id", "citation_number", "source_number")
            if isinstance(item.get(key), (str, int)) and not isinstance(item.get(key), bool)]


def _resolve_references(items: list, sources: list) -> list[dict]:
    """Resolve only explicit references to actual provided sources, never guess URLs."""
    known = {}
    for raw in sources:
        source = _dict(raw)
        if _source(source):
            for identifier in _reference_ids(source):
                known[identifier] = source
    resolved = []
    for raw in items:
        if isinstance(raw, str) and _url(raw):
            resolved.append({"url": raw})
            continue
        item = _dict(raw)
        refs = _reference_ids(item)
        if isinstance(raw, (str, int)) and not isinstance(raw, bool):
            refs = [str(raw)]
        linked = next((known[ref] for ref in refs if ref in known), {})
        if linked:
            item = {**linked, **item}
        if _source(item):
            resolved.append(item)
    return resolved


def _collect(result: dict, researched: bool) -> tuple[list[dict], list[dict], str, str | None]:
    """Read documented You.com shapes; never assign a stance to raw search hits."""
    if researched:
        research = _dict(result.get("research")) if "research" in result else result
        output = _dict(research.get("output"))
        content = output.get("content", research.get("content", research.get("summary", research.get("text", ""))))
        structured = _dict(content)
        answer_text = _text(content) or _text(structured.get("summary"))
        explicit = structured.get("verdict") or research.get("verdict")
        if "output" in research or research.get("sources_origin") == "research_api":
            # Native API source references (or the teammate's lossless formatted
            # version). These support a provisional model assessment, not proof
            # that each source independently entails the claim.
            citations = _list(output.get("sources")) or _list(research.get("sources")) or _list(research.get("citations"))
            search_items = []
        else:
            # Normalized teammate response. Sources are distinct from actual
            # citations; a URL in a source list alone cannot verify the summary.
            search_items = _list(research.get("sources"))
            citations = _resolve_references(_list(research.get("citations")), search_items)
        findings = _list(research.get("findings")) + _list(structured.get("findings"))
        assessments = (_list(research.get("evidence")) + _list(structured.get("evidence"))
                       + _resolve_references(findings, search_items + citations))
    elif isinstance(result.get("quick_check"), dict):
        quick = result["quick_check"]
        errors = _dict(result.get("errors"))
        answer_text = _text(quick.get("text")) if not errors.get("answer") else ""
        explicit = (quick.get("verdict") or result.get("verdict")) if not errors.get("answer") else None
        returned_citations = _list(quick.get("citations"))
        if "answer_api_citations" in quick:
            # The actual adapter preserves the native citations separately, and
            # populates citations with Search fallback if there are none.
            native = _list(quick.get("answer_api_citations"))
        elif quick.get("citations_source") in {"search_fallback", "none"}:
            native = []
        else:
            native = returned_citations
        citations = [item for item in native
                     if _dict(item).get("citation_type") != "search_fallback"] if not errors.get("answer") else []
        fallback = [item for item in returned_citations
                    if (_dict(item).get("citation_type") == "search_fallback"
                        or quick.get("citations_source") == "search_fallback"
                        or ("answer_api_citations" in quick and not native))]
        search_items = (_list(quick.get("web_results")) + _list(result.get("search_evidence")) + fallback)
        # Search snippets/highlights are retrieved text, not assessed stances.
        assessments = _list(result.get("evidence")) + _list(quick.get("evidence"))
    else:
        answer = _dict(result.get("answer"))
        answer_text = _text(answer.get("answer")) or _text(result.get("answer"))
        explicit = result.get("verdict") or answer.get("verdict")
        citations = _list(answer.get("citations")) or _list(result.get("citations"))
        search_items = _list(_dict(_dict(result.get("search")).get("results")).get("web"))
        assessments = _list(result.get("evidence"))

    # Cite actual URLs only; normalized judgments must refer to provided sources.
    # Explicit evidence supplied by the integration adapter may itself be a source.
    sources = []
    cited_sources = []
    for citation in citations:
        if isinstance(citation, str):
            citation = {"url": citation}
        item = _source(citation)
        if item:
            item["source_type"] = "answer_citation" if not researched else "research_source"
            cited_sources.append(item)
            sources.append(item)
    for raw in search_items:
        item = _source(raw)
        if item:
            item["source_type"] = "research_source" if researched else "search_result"
            sources.append(item)

    available = {s["url"] for s in sources}
    for raw in assessments:
        item = _source(raw, allow_stance=True)
        if item and (item["url"] in available or not researched):
            sources.append(item)
    return _dedupe(sources), _dedupe(cited_sources), answer_text, _verdict_label(answer_text, explicit)


def assess_verdict(claim: dict | str, result: dict, *, researched: bool = False,
                   earlier_sources: list[dict] | None = None) -> dict:
    """Classify a quick or researched result; preserve evidence and uncertainty.

    A source stance is provided by an assessment adapter (or structured research),
    not guessed from source snippets. An Answer verdict is an initial cited
    model judgment and is clearly marked provisional.
    """
    result = _dict(result)
    claim_obj = claim if isinstance(claim, dict) else {"claim": str(claim)}
    research_state = _research_state(result) if researched else None
    if research_state:
        sources, cited, summary, label = [], [], "", None
    else:
        sources, cited, summary, label = _collect(result, researched)
    sources = _dedupe((earlier_sources or []) + sources)
    supporting = [s for s in sources if s["stance"] == "supports"]
    contradicting = [s for s in sources if s["stance"] == "contradicts"]
    partial = [s for s in sources if s["stance"] == "partial"]
    basis = "insufficient_evidence"
    if supporting and contradicting:
        verdict, basis = "conflicting", "compared_evidence"
    elif partial or (label == "partially_supported" and cited):
        verdict, basis = "partially_supported", "compared_evidence" if partial else "cited_answer"
    elif supporting:
        verdict, basis = "supported", "compared_evidence"
    elif contradicting:
        verdict, basis = "contradicted", "compared_evidence"
    elif label in VERDICTS and cited:
        verdict, basis = label, "cited_answer"
    else:
        verdict = "unverified"

    # Explicit model verdict and assessed evidence disagreement merits research.
    if (basis == "compared_evidence" and label in {"supported", "contradicted"}
            and verdict in {"supported", "contradicted"} and label != verdict):
        verdict = "conflicting"

    needs_research = not researched and verdict in {"conflicting", "partially_supported", "unverified"}
    explanation = {
        "supported": "Available evidence supports the claim.",
        "contradicted": "Available evidence contradicts the claim.",
        "partially_supported": "Only parts of the claim are supported or important context is missing.",
        "conflicting": "Available evidence or assessments disagree.",
        "unverified": "Insufficient verifiable evidence to reach a conclusion.",
    }[verdict]
    if research_state:
        explanation = ("Research failed; the claim could not be verified." if research_state == "failed"
                       else "Research has not returned a completed result.")
    elif verdict == "unverified" and label and not cited:
        explanation = ("The API suggested a verdict but did not provide explicit "
                       "citations or assessed evidence. Further verification is needed.")
    return {
        "claim_id": claim_obj.get("claim_id"),
        "claim": claim_obj.get("claim", ""),
        "category": claim_obj.get("category", "general"),
        "timestamp": claim_obj.get("timestamp"),
        "verdict": verdict,
        "provisional": bool(research_state) or not researched or basis != "compared_evidence" or verdict in {"unverified", "conflicting", "partially_supported"},
        "basis": basis,
        "suggested_verdict": label,
        "citation_count": len({s["url"] for s in cited}),
        "explanation": explanation,
        "summary": summary,
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "sources": sources,
        "needs_research": needs_research,
        "research_status": (research_state or ("pending" if needs_research else
                            ("inconclusive" if verdict == "unverified" else "complete")
                            if researched else "not_needed")),
    }


class FactCheckPipeline:
    """One instance per session. Inject teammates' async API functions.

    Usage (from a server async handler):
        pipeline = FactCheckPipeline(check_claim, deep_research)
        async for event in pipeline.process(text, timestamp=12.4, is_final=True):
            await websocket.send_json(event)

    Yields a claim_detected event and quick_result before starting research;
    caller should forward each event immediately. The server can schedule
    process calls without blocking its audio receive loop. A session cap avoids
    spending unlimited Research credits; server can choose a different cap.
    """

    def __init__(self, check_claim: Callable[[str], Awaitable[dict]],
                 deep_research: Callable[[str], Awaitable[dict]] | None = None,
                 *, max_research_calls: int = 5):
        self.extractor = ClaimExtractor()
        # The transcript relay can schedule several utterances concurrently.
        # NLP inference is CPU-bound; serialize access to this session's history
        # and move it off the audio/WebSocket event loop.
        self._extract_lock = threading.Lock()
        self.check_claim = check_claim
        self.deep_research = deep_research
        self.max_research_calls = max(0, max_research_calls)
        self.research_calls = 0

    def _extract(self, text, timestamp, is_final):
        with self._extract_lock:
            return self.extractor.extract(text, timestamp, is_final)

    async def process(
        self, text: str, timestamp: float | None = None, is_final: bool = True
    ) -> AsyncIterator[dict]:
        pending = []
        claims = await asyncio.to_thread(self._extract, text, timestamp, is_final)
        for claim in claims:
            yield {"type": "claim_detected", "claim": claim}
        for claim in claims:
            try:
                raw = await self.check_claim(claim["claim"])
                quick = assess_verdict(claim, raw)
            except Exception:
                # No raw exception details/API keys in user-visible output.
                quick = assess_verdict(claim, {})
                quick["research_status"] = "quick_check_failed"
                quick["needs_research"] = False
                yield {"type": "quick_result", "result": quick}
                continue

            if quick["needs_research"]:
                if self.deep_research is None:
                    quick["research_status"] = "not_available"
                elif self.research_calls >= self.max_research_calls:
                    quick["research_status"] = "budget_exhausted"
                else:
                    # Reserve the slot before yielding, even with concurrent
                    # utterance handlers. Research never exceeds the session cap.
                    self.research_calls += 1
                    pending.append((claim, quick))
            yield {"type": "quick_result", "result": quick}

        # Let all quick checks in this utterance reach the UI before deeper work.
        for claim, quick in pending:
            yield {"type": "research_started", "claim_id": claim["claim_id"]}
            try:
                raw = await self.deep_research(claim["claim"])
                deep = assess_verdict(claim, raw, researched=True)
                if deep["research_status"] in {"failed", "incomplete", "inconclusive"}:
                    # Preserve the quick result if deeper research failed, isn't
                    # complete, or couldn't establish a verdict. Retain any new
                    # sources from an otherwise completed but inconclusive check.
                    deep = dict(quick, research_status=deep["research_status"], needs_research=False,
                                sources=_dedupe(quick["sources"] + deep["sources"]),
                                research_summary=deep["summary"])
                else:
                    # Retain earlier assessed evidence: unresolved contradictions
                    # cannot simply disappear when a new source is retrieved.
                    deep = assess_verdict(claim, raw, researched=True,
                                          earlier_sources=quick["sources"])
                yield {"type": "research_result", "result": deep}
            except Exception:
                yield {"type": "research_result", "result": dict(
                    quick, research_status="failed", needs_research=False
                )}
