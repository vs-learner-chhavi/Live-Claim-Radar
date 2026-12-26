"""Offline tests of the Member 4 intelligence pipeline. No keys or internet."""
import unittest
from unittest.mock import patch

from backend.claim_nlp import get_nlp, get_embedder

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


def wrapped_answer(text="Partially supported. Only the quarter is documented.", citations=None, errors=None):
    """Synthetic minimal fixture matching the real teammate JSON structure."""
    return {
        "claim": "The growth rate was 8.2% in the full year.",
        "quick_check": {
            "text": text,
            "citations": citations or [],
            "web_results": [{"url": "https://example.org/news", "title": "Quarterly report",
                             "snippets": ["The second quarter grew by 8.2%."]}],
        },
        "search_evidence": [{"url": "https://example.org/statistics",
                             "title": "Official fixture", "highlights": ["Q2: 8.2%."],
                             "publication_date": "2025-11-28"}],
        "research": None, "research_triggered": False,
        "status": "pending_verdict", "errors": errors or {"search": None, "answer": None},
        "cached": False,
    }


class WrappedResponseTests(unittest.TestCase):
    def test_uncited_suggestion_and_search_sources_retained(self):
        result = assess_verdict("Fixture claim", wrapped_answer())
        self.assertEqual(result["suggested_verdict"], "partially_supported")
        self.assertEqual(result["verdict"], "unverified")
        self.assertEqual(result["citation_count"], 0)
        self.assertEqual(len(result["sources"]), 2)
        self.assertTrue(result["needs_research"])
        self.assertTrue(result["provisional"])
        self.assertIn("Only the quarter", result["summary"])
        self.assertEqual(result["sources"][1]["excerpt"], "Q2: 8.2%.")
        self.assertEqual(result["sources"][1]["date"], "2025-11-28")
        self.assertTrue(all(source["stance"] == "neutral" for source in result["sources"]))

    def test_cited_wrapped_answer(self):
        result = assess_verdict("Fixture claim", wrapped_answer(
            citations=[{"citation_number": 1, "url": "https://example.org/statistics",
                        "excerpts": ["Q2: 8.2%."]}]
        ))
        self.assertEqual(result["verdict"], "partially_supported")
        self.assertEqual(result["citation_count"], 1)
        self.assertEqual(result["basis"], "cited_answer")
        self.assertTrue(result["needs_research"])

    def test_uncited_supported_never_becomes_proof(self):
        result = assess_verdict("Fixture", wrapped_answer(text="Supported. All the figures match."))
        self.assertEqual(result["suggested_verdict"], "supported")
        self.assertEqual(result["verdict"], "unverified")

    def test_arbitrary_text_not_treated_as_verdict(self):
        result = assess_verdict("Fixture", wrapped_answer(text="The claim is discussed in evidence."))
        self.assertIsNone(result["suggested_verdict"])
        self.assertEqual(result["verdict"], "unverified")

    def test_answer_error_still_retains_search_evidence(self):
        result = assess_verdict("Fixture", wrapped_answer(errors={"answer": "timeout", "search": None}))
        self.assertEqual(result["verdict"], "unverified")
        self.assertIsNone(result["suggested_verdict"])
        self.assertEqual(len(result["sources"]), 2)

    def test_nested_research_output(self):
        result = assess_verdict("Fixture", {"research": {"output": {
            "content": "Verdict: supported",
            "sources": [{"url": "https://example.org/report"}],
        }}}, researched=True)
        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["citation_count"], 1)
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

    async def test_wrapped_quick_response_triggers_research(self):
        async def quick(claim):
            return wrapped_answer()
        async def deep(claim):
            return {}
        events = await collect(FactCheckPipeline(quick, deep), "GDP increased by 5%.")
        self.assertEqual([e["type"] for e in events],
                         ["claim_detected", "quick_result", "research_started", "research_result"])
        self.assertEqual(events[1]["result"]["suggested_verdict"], "partially_supported")
        self.assertEqual(events[1]["result"]["verdict"], "unverified")
        self.assertEqual(events[-1]["result"]["research_status"], "inconclusive")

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


class FallbackTests(unittest.TestCase):
    def test_model_free_fallback(self):
        extractor = ClaimExtractor(use_nlp=False, use_semantic=False)
        self.assertEqual(len(extractor.extract("GDP increased by 5%.")), 1)
        self.assertEqual(extractor.extract("GDP increased by 5%!"), [])

    def test_missing_spacy_does_not_break_extraction(self):
        with patch("backend.claim_extractor.get_nlp", return_value=None):
            self.assertEqual(len(ClaimExtractor().extract("Earth is round.")), 1)


class LocalNLPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if get_nlp() is None:
            raise unittest.SkipTest("Install en_core_web_sm to run the local parser tests")

    def test_mixed_conversational_utterance(self):
        text = "India's GDP grew by 7%, inflation fell to 4%, and I think the government is doing a fantastic job."
        claims = ClaimExtractor(use_semantic=False).extract(text, 14.0)
        self.assertEqual([c["claim"] for c in claims],
                         ["India's GDP grew by 7%.", "Inflation fell to 4%."])
        self.assertTrue(all(c["timestamp"] == 14.0 and c["original_text"] == text for c in claims))

    def test_coordinated_clause_split(self):
        text = "The factory opened in 2010 and the station closed in 2020."
        self.assertEqual(len(extract_claims(text)), 2)

    def test_unlisted_factual_verb(self):
        self.assertEqual(len(extract_claims("Birds migrate south in winter.")), 1)

    def test_no_subject_fragment(self):
        self.assertEqual(extract_claims("Increased by 7%."), [])

    def test_questions_not_split_into_claims(self):
        self.assertEqual(extract_claims("Did GDP rise and did inflation fall?"), [])

    def test_conditional_is_not_split(self):
        self.assertEqual(extract_claims("If the factory opens and the station closes."), [])

    def test_context_preserved(self):
        text = "In 2025, GDP grew by 7% and inflation fell to 4%."
        claims = extract_claims(text)
        self.assertEqual(len(claims), 1)
        self.assertIn("2025", claims[0]["claim"])

    def test_missing_embedding_model_keeps_distinct_claim(self):
        extractor = ClaimExtractor()
        with patch("backend.claim_extractor.get_embedder", return_value=None):
            self.assertEqual(len(extractor.extract("GDP grew by 7%.")), 1)
            self.assertEqual(len(extractor.extract("GDP increased by 7%.")), 1)


class SemanticModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if get_nlp() is None or get_embedder() is None:
            raise unittest.SkipTest("Download the local parser and embedding model to run semantic tests")

    def test_real_model_growth_paraphrase(self):
        extractor = ClaimExtractor()
        self.assertEqual(len(extractor.extract("India's GDP grew by 7%.")), 1)
        self.assertEqual(extractor.extract("GDP in India increased by 7%."), [])

    def test_real_model_population_paraphrase(self):
        extractor = ClaimExtractor()
        self.assertEqual(len(extractor.extract("India has a population of 1.4 billion.")), 1)
        self.assertEqual(extractor.extract("Approximately 1.4 billion people live in India."), [])

    def test_real_model_distinct_claims_not_dropped(self):
        examples = [
            ("GDP rose by 7%.", "GDP fell by 7%."),
            ("GDP rose by 7%.", "GDP rose to 7%."),
            ("GDP rose by 7%.", "GDP rose by 8%."),
            ("GDP increased by 7%.", "GDP did not increase by 7%."),
            ("India's GDP increased by 7%.", "China's GDP increased by 7%."),
            ("India's GDP increased by 7%.", "India's inflation increased by 7%."),
            ("GDP increased in 2024.", "GDP increased in 2025."),
            ("Asha defeated Mina.", "Mina defeated Asha."),
            ("Asha defeated Mina.", "Asha was defeated by Mina."),
            ("The box is inside the house.", "The box is outside the house."),
            ("The red car costs 5 dollars.", "The blue car costs 5 dollars."),
        ]
        for a, b in examples:
            with self.subTest(a=a, b=b):
                ex = ClaimExtractor()
                self.assertEqual(len(ex.extract(a)), 1)
                self.assertEqual(len(ex.extract(b)), 1)

    def test_reset_semantic_history(self):
        ex = ClaimExtractor()
        ex.extract("GDP rose by 7%.")
        self.assertEqual(ex.extract("GDP grew by 7%."), [])
        ex.reset()
        self.assertEqual(len(ex.extract("GDP grew by 7%.")), 1)

    def test_semantic_models_used_by_pipeline(self):
        async def run_pipeline():
            calls = []
            async def quick(claim):
                calls.append(claim)
                return cited_answer("supported")
            pipeline = FactCheckPipeline(quick)
            await collect(pipeline, "India's GDP grew by 7%.")
            events = await collect(pipeline, "GDP in India increased by 7%.")
            return calls, events
        import asyncio
        calls, events = asyncio.run(run_pipeline())
        self.assertEqual(len(calls), 1)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
