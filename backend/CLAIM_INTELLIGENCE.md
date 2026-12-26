# Member 4: local claim intelligence

Run these from the repository root (use the same virtual environment as the
backend; Python 3.12 was used for testing).

## Setup on Intel Mac (x86_64)

The requirements skip FastEmbed on Intel macOS because recent ONNX Runtime
wheels require newer macOS versions. Use spaCy's medium English model for both
dependency parsing and semantic word-vector pooling:

```bash
python -m pip install -r backend/requirements-claims.txt
python -m spacy download en_core_web_md
python -m backend.claim_nlp
python -m unittest discover -s tests -v
```

No FastEmbed or ONNX Runtime install is required. If both model types are
available, set `CLAIM_EMBEDDING_BACKEND=spacy` to explicitly select this path.

## Setup on other supported systems

```bash
python -m pip install -r backend/requirements-claims.txt
python -m spacy download en_core_web_sm
python -m backend.claim_nlp --download
python -m backend.claim_nlp
python -m unittest discover -s tests -v
```

The download step is a one-time setup (internet access, no API key). On
supported systems the embedding model is Sentence Transformers all-MiniLM-L6-v2
using FastEmbed's CPU ONNX runtime instead of PyTorch. The downloaded cache defaults to
`~/.cache/live-claim-radar`; override it with `CLAIM_MODEL_CACHE` if needed.
Do not commit the model files or your virtual environment.

At runtime, both models are loaded locally and reused across sessions; if
unavailable the extractor falls back rather than crashing. Run
`python -m backend.claim_nlp` to verify both models are ready. Run the unit
tests after installing both models to exercise all 59 core tests. Without models,
the original rules still work and the model-specific test classes are skipped.
If installing models while the server is already running, restart it.

## Integration

The previously shared interfaces are unchanged. Use one
`FactCheckPipeline(check_claim, deep_research)` per session, feeding finalized
transcription text and timestamp into its async `process` method. Each claim
dictionary retains its ID, text, original utterance, category, timestamp and
search query. The pipeline keeps the same four event types and verdict fields.

The verdict engine accepts both the original raw Search/Answer wrapper and
Member 2's actual `quick_check.text`, `quick_check.citations`,
`quick_check.web_results`, `search_evidence` response. Leading verdict labels
are retained as `suggested_verdict`; a model label without explicit citations
and without assessed source stances remains `unverified` and triggers research.
`citation_count` counts distinct cited URLs, not retrieved search-result URLs.
The existing result fields and four event types are unchanged.

### Agreed verdict labels

Member 2 can return `Verdict: Supported`, `Verdict: Partially Supported`,
`Verdict: Unsupported`, `Verdict: Conflicting Evidence`, or
`Verdict: Insufficient Evidence`. These map to `supported`,
`partially_supported`, `contradicted`, `conflicting`, and `unverified`
respectively. This assumes "Unsupported" means affirmatively contradicted;
missing evidence should be labeled "Insufficient Evidence."

### Proposed normalized Research result

The engine accepts either a raw Research `output` object or a normalized
`research` wrapper/direct object. For example (synthetic fixture):

```json
{
  "research": {
    "verdict": "Unsupported",
    "summary": "Evidence refutes the claim.",
    "findings": [
      {
        "source_id": "s1",
        "stance": "contradicts",
        "excerpt": "Example excerpt with contrary data."
      }
    ],
    "sources": [
      {"id": "s1", "name": "Example report", "url": "https://example.org/report"}
    ],
    "citations": [{"source_id": "s1"}],
    "status": "completed"
  }
}
```

An explicit `verdict` field or a verdict label at the start of `summary`
helps classify the conclusion. Plain-text findings can be included but aren't
assumed to have an evidence stance. For evidence comparison use findings with
explicit `stance`, `excerpt`, and a known `source_id` or `url`.
Failed or incomplete Research keeps the quick verdict and reports
`research_status: "failed"` or `"incomplete"`; a completed but insufficient
result is `"inconclusive"`. No raw API error text is exposed. The actual
Research API response has not yet been tested against this proposed wrapper.

The upgraded extractor uses spaCy POS/dependency parsing to identify factual
statement candidates and split clearly independent clauses. The semantic
duplicate detector uses cosine similarity on sentence embeddings (default
threshold 0.83 for MiniLM or 0.80 for the pooled spaCy vectors) *only* after conservative checks for matching quantities, names,
topics, direction, polarity, tense and other qualifiers. Exact/lexical matches
are checked before inference; history is limited to the last 500 accepted
claims per session. No user transcript is sent to an extra service by these
models. The fact-check callback still sends the extracted claim to You.com.

For a live demo, optionally warm the models once on server startup via
`get_nlp()` and `get_embedder()` in `backend.claim_nlp` (or `claim_nlp` if
running from the backend directory). The first load is slower than later
inferences. Keep network/API work outside the audio receive loop.

The local parser and guards are English-first heuristics, not a perfect
fact/entailment classifier. They may miss implicit facts, shared-subject clauses,
complex conditional speech, and paraphrases with different entities or units.
The threshold is a starting heuristic checked on fixture cases, not calibrated
on a large labeled dataset. Both MiniLM and spaCy medium configurations pass the test suite in our Linux test environment; the Intel Mac installation needs local verification. The tests use real local NLP models but simulated
You.com responses; a live audio-to-API integration test is still needed.

## Transcription integration (Member 1)

The transcription module on main exposes `on_utterance(utterance, send)`.
The bridge in `claim_integration.py` installs a handler without editing the
teammate's transcription file. It uses one pipeline per WebSocket Session
and passes only finalized `utterance` messages (not interim or final segments).
It maps the transcript's numeric `start` to the agreed claim `timestamp` in
seconds, preserves the original ISO timestamp as `timestamp_iso`, and includes
`speaker` and `end_timestamp` in claim/results. CPU-bound extraction runs in
a worker thread and each session's duplicate history is protected by a lock.

The combined teammate server now installs the bridge using the actual
`check_claim` and `research_only` functions, mounts the transcription router,
and warms the models at startup. Start only one API server (not a second
transcription app). Existing REST routes remain available and gain an additive
`verdict_result` field; WebSocket events retain their existing schema.
`research_only` avoids repeating Search and Answer when the pipeline triggers
deep research. Answer/Search fallback sources stay visible but never count as
native Answer citations. Research API source references are preserved as
provisional references, not independently validated source stances.

Install integration test dependencies and run all tests:

```bash
python -m pip install -r backend/requirements-integration.txt
python -m unittest discover -s tests -v
```

The six transcription integration tests exercise Member 1's actual Session and FastAPI
`/ws/transcribe` route using synthetic Deepgram messages, simulated You.com
responses, and a fake upstream WebSocket. They require no keys. A real
microphone/Deepgram/You.com/browser test still needs the completed server,
frontend, and configured keys. The transcript relay keeps the browser connection open for accepted claims
after Deepgram audio ends, up to 240 seconds by default (configurable with
FACT_CHECK_DRAIN_SECONDS). Keep the browser open to receive Research results.
An upstream closure after a finalized utterance is a warning, not a reason
to discard the pending verdict. The client sends a stop at the end of finite
WAV audio to flush the provider. TLS verification remains enabled with both
the platform trust store and certifi's CA bundle.

## Combined backend smoke test

From the repository root, with the project virtual environment active:

```bash
python -m pip install -r backend/requirements-integration.txt
python -m unittest discover -s tests -v
cd backend
python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Both the transcript and fact-checking API are on port 8000. Configure the
team's authorized `YDC_API_KEY` and `DEEPGRAM_API_KEY` in `backend/.env`;
never commit those secrets. The backend works from its own directory because
the teammate modules use top-level imports. Existing frontend WebSocket URL:
`ws://localhost:8000/ws/transcribe` (origin http://localhost:5173 or :3000).
Existing REST health URL: `http://localhost:8000/api/health`.

A manual POST to `/api/check` with {"claim": "The Earth orbits the Sun."}
will use real You.com credits once keys are configured. The raw API result
and nested `verdict_result` are returned. POST `/api/research` with the same
claim to manually trigger deeper research; this also consumes credits.
For live streaming, the server automatically triggers Research according to
the pipeline verdict, so do not additionally trigger /api/research from the
frontend for those same events.

The full test suite now contains 77 tests, including the smoke-client and audio drain tests. The seven combined-server tests
exercise the actual API-client code, caching, formatting, REST and WebSocket
routes with controlled HTTP and Deepgram fixtures. No actual API request
has been made during these tests. The team must still run a live
smoke test with its own keys and finish browser/frontend integration.

### Real audio smoke test without the frontend (macOS)

With the backend running, execute the following in a second activated
terminal at the repository root:

```bash
python backend/live_smoke.py
```

It uses macOS say/afconvert to create a short original spoken claim, sends
the WAV to the real /ws/transcribe endpoint, and displays the finalized
transcript, extracted claim, quick verdict and any automatically triggered
research result. The server's own .env supplies the keys. This consumes
real Deepgram and You.com credits; run once per smoke test. It has no
frontend dependency. Optionally use --wav for an existing 16 kHz mono PCM
WAV or --claim to speak a different short sentence. The client tests use
a fake local WebSocket, not the real APIs.
