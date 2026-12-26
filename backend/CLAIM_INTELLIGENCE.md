# Member 4: local claim intelligence

Run these from the repository root (use the same virtual environment as the
backend; Python 3.12 was used for testing):

```bash
python -m pip install -r backend/requirements-claims.txt
python -m spacy download en_core_web_sm
python -m backend.claim_nlp --download
python -m backend.claim_nlp
python -m unittest discover -s tests -v
```

The download step is a one-time setup (internet access, no API key). The
embedding model is Sentence Transformers all-MiniLM-L6-v2, using FastEmbed's
CPU ONNX runtime instead of PyTorch. The downloaded cache defaults to
`~/.cache/live-claim-radar`; override it with `CLAIM_MODEL_CACHE` if needed.
Do not commit the model files or your virtual environment.

At runtime, both models are loaded locally and reused across sessions; if
unavailable the extractor falls back rather than crashing. Run
`python -m backend.claim_nlp` to verify both models are ready. Run the unit
tests after installing both models to exercise all 40 tests. Without models,
the original rules still work and the model-specific test classes are skipped.
If installing models while the server is already running, restart it.

## Integration

The previously shared interfaces are unchanged. Use one
`FactCheckPipeline(check_claim, deep_research)` per session, feeding finalized
transcription text and timestamp into its async `process` method. Each claim
dictionary retains its ID, text, original utterance, category, timestamp and
search query. The pipeline keeps the same four event types and verdict fields.

The upgraded extractor uses spaCy POS/dependency parsing to identify factual
statement candidates and split clearly independent clauses. The semantic
duplicate detector uses cosine similarity on sentence embeddings (default
threshold 0.83) *only* after conservative checks for matching quantities, names,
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
on a large labeled dataset. The tests use real local NLP models but simulated
You.com responses; a live audio-to-API integration test is still needed.
