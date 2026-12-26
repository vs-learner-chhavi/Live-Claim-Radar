"""Offline tests of the Member 4 intelligence pipeline. No keys or internet."""
import unittest

from backend.claim_extractor import ClaimExtractor, extract_claims, categorize_claim
from backend.verdict_engine import FactCheckPipeline, assess_verdict


def evidence(stance, url="https://example.org/report", excerpt="The report states the measured figure."):
    return {"url": url, "title": "Fixture report", "excerpt": excerpt, "stance": stance}


def cited_answer(verdict):
    return {
        "answer": {
            "answer": f"**Verdict: {verdict}**\nExplanation based on the report.",
            "citations": [{"url": "https://example.org/report", "excerpts": ["Fixture text."]}],
        }
    }


class ExtractorTests(unittest.TestCase):
    def test_filters_questions_opinions_fragments_and_filler(self):
        text = "Hello! I love this. This is wonderful. Is this true? The report was. GDP increased by 6%."
        claims = extract_claims(text, 10.25)
        self.assertEqual([c["claim"] for c in claims], ["GDP increased by 6%."])
        self.assertEqual(claims[0]["timestamp"], 10.25)
        self.assertEqual(claims[0]["category"], "economic")

    def test_hedged_factual_statement(self):
        claims = extract_claims("I think GDP increased by 6%.")
        self.assertEqual(claims[0]["claim"], "GDP increased by 6%.")
        self.assertEqual(claims[0]["original_text"], "I think GDP increased by 6%.")

    def test_interim_transcript_ignored(self):
        extractor = ClaimExtractor()
        self.assertEqual(extractor.extract("GDP increased by 6%.", is_final=False), [])
        self.assertEqual(len(extractor.extract("GDP increased by 6%.")), 1)

    def test_session_deduplication(self):
        extractor = ClaimExtractor()
        self.assertEqual(len(extractor.extract("The population is 10 million.")), 1)
        self.assertEqual(extractor.extract("Population is 10 million!"), [])
        extractor.reset()
        self.assertEqual(len(extractor.extract("Population is 10 million!")), 1)

    def test_percentage_normalization(self):
        extractor = ClaimExtractor()
        extractor.extract("Inflation is 2.5 percent.")
        self.assertEqual(extractor.extract("Inflation is 2.5%."), [])

    def test_distinct_claims_not_deduplicated(self):
        claims = extract_claims(
            "GDP increased by 5%. GDP decreased by 5%. GDP increased by 6%. "
            "GDP did not increase by 5%. Inflation increased by 5%. "
            "Asha defeated Mina. Mina defeated Asha."
        )
        self.assertEqual(len(claims), 7)
        self.assertEqual(len({c["claim_id"] for c in claims}), 7)

    def test_decimal_and_abbreviation(self):
        claims = extract_claims("Dr. Rao reported 3.14 units. Water boils at 100 degrees.")
        self.assertEqual(len(claims), 2)
        self.assertIn("3.14", claims[0]["claim"])

    def test_categories(self):
        for claim, expected in (
            ("GDP increased.", "economic"), ("A law was passed.", "policy"),
            ("Water boils at 100 degrees.", "scientific"),
            ("The station opened today.", "current_events"),
            ("The city was founded in 1850.", "historical"),
            ("The city has 30 parks.", "numerical"), ("The city has parks.", "general"),
        ):
            with self.subTest(claim=claim):
                self.assertEqual(categorize_claim(claim), expected)

    def test_short_fact(self):
        self.assertEqual(len(extract_claims("Earth is round.")), 1)

    def test_empty_or_speculative(self):
        for text in ("", "If GDP increased by 6%.", "GDP might increase by 6%.", "The population of"):
            self.assertEqual(extract_claims(text), [])


class VerdictTests(unittest.TestCase):
    def test_all_verdicts(self):
        cases = (
            ([evidence("supports")], "supported"),
            ([evidence("contradicts")], "contradicted"),
            ([evidence("partial")], "partially_supported"),
            ([evidence("supports"), evidence("contradicts", "https://example.net/report")], "conflicting"),
            ([], "unverified"),
        )
        for items, expected in cases:
            with self.subTest(expected=expected):
                result = assess_verdict("Fixture claim", {"evidence": items})
                self.assertEqual(result["verdict"], expected)
                self.assertEqual(result["needs_research"], expected in {"unverified", "conflicting", "partially_supported"})

    def test_raw_search_is_not_proof(self):
        result = assess_verdict("Fixture claim", {"search": {"results": {"web": [
            {"url": "https://example.org", "title": "Related result", "snippets": ["Related text"]}
        ]}}})
        self.assertEqual(result["verdict"], "unverified")
        self.assertEqual(result["sources"][0]["stance"], "neutral")

    def test_cited_answer_is_provisional(self):
        result = assess_verdict("Fixture claim", cited_answer("supported"))
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["basis"], "cited_answer")
        self.assertTrue(result["provisional"])

    def test_uncited_answer_unverified(self):
        self.assertEqual(assess_verdict("Fixture", {"answer": "Verdict: supported"})["verdict"], "unverified")

    def test_disagreeing_assessment(self):
        raw = cited_answer("supported")
        raw["evidence"] = [evidence("contradicts")]
        self.assertEqual(assess_verdict("Fixture", raw)["verdict"], "conflicting")

    def test_bad_or_irrelevant_evidence(self):
        raw = {"evidence": [evidence("supports", "javascript:alert(1)"),
                            evidence("supports", excerpt=""),
                            dict(evidence("supports"), relevant=False),
                            evidence(["bad"])]}
        self.assertEqual(assess_verdict("Fixture", raw)["verdict"], "unverified")

    def test_duplicate_sources(self):
        raw = {"evidence": [evidence("supports"), evidence("supports")]}
        self.assertEqual(len(assess_verdict("Fixture", raw)["supporting_evidence"]), 1)

    def test_research_structured_citation_validation(self):
        raw = {"output": {"content": {"summary": "Fixture", "evidence": [evidence("supports")]}, "sources": []}}
        self.assertEqual(assess_verdict("Fixture", raw, researched=True)["verdict"], "unverified")
        raw["output"]["sources"] = [{"url": "https://example.org/report"}]
        result = assess_verdict("Fixture", raw, researched=True)
        self.assertEqual(result["verdict"], "supported")
        self.assertFalse(result["needs_research"])


async def collect(pipeline, text):
    return [event async for event in pipeline.process(text, timestamp=3.0)]


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_supported_claim_needs_no_research_and_skips_duplicates(self):
        calls = []
        async def quick(claim):
            calls.append(claim)
            return cited_answer("supported")
        async def deep(claim):
            self.fail("Research must not run for supported claim")
        pipeline = FactCheckPipeline(quick, deep)
        events = await collect(pipeline, "GDP increased by 5%.")
        self.assertEqual([e["type"] for e in events], ["claim_detected", "quick_result"])
        self.assertEqual(events[-1]["result"]["verdict"], "supported")
        self.assertEqual(await collect(pipeline, "GDP increased by 5%!"), [])
        self.assertEqual(len(calls), 1)

    async def test_quick_then_research(self):
        async def quick(claim):
            return {}
        async def deep(claim):
            return {"output": {"content": "Verdict: contradicted", "sources": [{"url": "https://example.org"}]}}
        pipeline = FactCheckPipeline(quick, deep)
        events = await collect(pipeline, "The station opened today.")
        self.assertEqual([e["type"] for e in events], ["claim_detected", "quick_result", "research_started", "research_result"])
        self.assertEqual(events[1]["result"]["verdict"], "unverified")
        self.assertEqual(events[-1]["result"]["verdict"], "contradicted")
        self.assertTrue(events[-1]["result"]["provisional"])
        self.assertEqual(events[-1]["result"]["timestamp"], 3.0)

    async def test_research_budget_and_quick_first(self):
        async def quick(claim):
            return {}
        async def deep(claim):
            return {}
        pipeline = FactCheckPipeline(quick, deep, max_research_calls=1)
        events = await collect(pipeline, "GDP increased by 5%. Inflation was 3%.")
        types = [event["type"] for event in events]
        self.assertEqual(types, ["claim_detected", "claim_detected", "quick_result", "quick_result", "research_started", "research_result"])
        self.assertEqual(events[3]["result"]["research_status"], "budget_exhausted")
        self.assertEqual(events[-1]["result"]["research_status"], "inconclusive")
        self.assertEqual(pipeline.research_calls, 1)

    async def test_quick_failure(self):
        async def quick(claim):
            raise RuntimeError("private error")
        pipeline = FactCheckPipeline(quick)
        events = await collect(pipeline, "GDP increased by 5%.")
        self.assertEqual(events[-1]["result"]["research_status"], "quick_check_failed")
        self.assertEqual(events[-1]["result"]["verdict"], "unverified")
        self.assertNotIn("private error", str(events))

    async def test_research_failure_preserves_quick_verdict(self):
        async def quick(claim):
            return {"evidence": [evidence("partial")]}
        async def deep(claim):
            raise RuntimeError("private error")
        events = await collect(FactCheckPipeline(quick, deep), "GDP increased by 5%.")
        self.assertEqual(events[-1]["result"]["verdict"], "partially_supported")
        self.assertEqual(events[-1]["result"]["research_status"], "failed")

    async def test_research_does_not_erase_contradictory_evidence(self):
        async def quick(claim):
            return {"evidence": [evidence("supports"), evidence("contradicts", "https://example.net/report")]}
        async def deep(claim):
            return {"output": {"content": "Verdict: supported", "sources": [{"url": "https://example.org"}]}}
        events = await collect(FactCheckPipeline(quick, deep), "GDP increased by 5%.")
        self.assertEqual(events[-1]["result"]["verdict"], "conflicting")
        self.assertEqual(len(events[-1]["result"]["contradicting_evidence"]), 1)

    async def test_no_research_function(self):
        async def quick(claim):
            return {}
        events = await collect(FactCheckPipeline(quick), "GDP increased by 5%.")
        self.assertEqual(events[-1]["result"]["research_status"], "not_available")


if __name__ == "__main__":
    unittest.main()
