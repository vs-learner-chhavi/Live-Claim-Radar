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

When Member 2's API functions are ready, the server can attach the bridge:

```python
from backend import transcription
from backend.claim_integration import install_transcription_hook, warmup_claim_models
from backend.fact_checker import check_claim, deep_research

# Use the SAME transcription module whose router your app mounts.
install_transcription_hook(transcription, check_claim, deep_research)
app.include_router(transcription.router)
# Optionally call warmup_claim_models() during startup to avoid a first-claim delay.
```

If running uvicorn from backend/, import `transcription`, `claim_integration`,
and `fact_checker` as top-level modules consistently. Do not mount a second
transcription router or set a second callback. These example function names
are the agreed contract, not verified actual exports from fact_checker.py.

Install integration test dependencies and run all tests:

```bash
python -m pip install -r backend/requirements-integration.txt
python -m unittest discover -s tests -v
```

The six new integration tests exercise Member 1's actual Session and FastAPI
`/ws/transcribe` route using synthetic Deepgram messages, simulated You.com
responses, and a fake upstream WebSocket. They require no keys. A real
microphone/Deepgram/You.com/browser test still needs the completed server,
frontend, and configured keys. The current transcript relay waits up to 30
seconds for background fact-checks after the audio stops; a slower research
response might not reach a closed browser connection, so check that behavior
with the actual API before the demo.
