"""Optional local NLP models for claim extraction; no inference API or keys.

Install backend/requirements-claims.txt. On Intel macOS, download en_core_web_md.
Else download en_core_web_sm and run python -m backend.claim_nlp --download.
Models are shared by all sessions.
At runtime only local files are used; missing models degrade gracefully.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)
SPACY_MODEL = "en_core_web_sm"
SPACY_VECTOR_MODEL = "en_core_web_md"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(os.environ.get("CLAIM_MODEL_CACHE", Path.home() / ".cache" / "live-claim-radar"))
SUBJECTS = {"nsubj", "nsubjpass", "csubj", "csubjpass"}
NAME_LABELS = {"PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE"}


@lru_cache(maxsize=2)
def _load_spacy(model: str):
    try:
        import spacy
        return spacy.load(model)
    except (ImportError, OSError, ValueError):
        return None


def _prefer_spacy_vectors() -> bool:
    return os.environ.get("CLAIM_EMBEDDING_BACKEND", "auto").lower() == "spacy"


@lru_cache(maxsize=1)
def get_nlp():
    # The medium model also contains a full parser and can replace the small
    # parser on platforms where ONNX Runtime wheels are unavailable.
    order = (SPACY_VECTOR_MODEL, SPACY_MODEL) if _prefer_spacy_vectors() else (SPACY_MODEL, SPACY_VECTOR_MODEL)
    for model in order:
        nlp = _load_spacy(model)
        if nlp is not None:
            return nlp
    log.info("spaCy model unavailable; using rule-based claim extraction.")
    return None


def _new_embedder(download: bool):
    from fastembed import TextEmbedding
    return TextEmbedding(
        model_name=EMBED_MODEL, cache_dir=str(CACHE_DIR), threads=2,
        local_files_only=not download,
    )


class SpacyVectorEmbedder:
    """Portable CPU alternative using pretrained word vectors pooled per claim.

    Not a transformer. The stricter fact-signature guard still runs first.
    """
    name = SPACY_VECTOR_MODEL
    default_threshold = 0.80

    def __init__(self, nlp):
        self.nlp = nlp

    def embed(self, texts):
        for text in texts:
            yield self.nlp.make_doc(text).vector


@lru_cache(maxsize=1)
def get_embedder():
    if not _prefer_spacy_vectors():
        try:
            return _new_embedder(download=False)
        except Exception as exc:
            log.info("Local MiniLM unavailable (%s); trying spaCy medium vectors.", type(exc).__name__)
    nlp = _load_spacy(SPACY_VECTOR_MODEL)
    if nlp is not None and nlp.vocab.vectors_length:
        return SpacyVectorEmbedder(nlp)
    log.info("Local semantic model unavailable; using guarded lexical deduplication.")
    return None


def cosine(a, b) -> float:
    if len(a) != len(b):
        return 0.0
    norm = math.sqrt(sum(float(x) ** 2 for x in a) * sum(float(y) ** 2 for y in b))
    if not norm:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b)) / norm


def _subject(verb):
    return next((token for token in verb.children if token.dep_ in SUBJECTS), None)


def has_statement_grammar(doc) -> bool:
    """Require a subject and a verbal predicate; not a truth classifier."""
    return any(
        token.pos_ in {"VERB", "AUX"} and _subject(token) is not None
        and (token.tag_ not in {"VBG", "VBN"}
             or any(child.dep_ in {"aux", "auxpass"} for child in token.children))
        for token in doc
    )


def independent_clauses(doc) -> list[str]:
    """Split only clear coordinated statements with their own subjects.

    Avoid inventing missing subjects, distributing negation, or pulling facts
    out of subordinate/conditional clauses. The original utterance remains
    available on each resulting claim.
    """
    text = doc.text.strip()
    if not text or text.endswith("?") or any(t.dep_ == "mark" and t.lower_ in {"if", "unless", "whether"} for t in doc):
        return [text]
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None or root.pos_ not in {"VERB", "AUX"} or _subject(root) is None:
        return [text]
    # Do not detach a proposition from the scope of a negated or modal root.
    if any(t.dep_ == "neg" or t.tag_ == "MD" for t in root.children):
        return [text]
    heads = [root]
    for token in doc:
        if token.dep_ != "conj" or token.pos_ not in {"VERB", "AUX"} or _subject(token) is None:
            continue
        # Only coordinate with the main predicate, never a reported/subordinate one.
        parent = token.head
        while parent.dep_ == "conj" and parent.head != parent:
            parent = parent.head
        if parent != root:
            continue
        heads.append(token)
    if len(heads) == 1:
        return [text]
    head_ids = {head.i for head in heads}
    clauses = []
    for head in heads:
        indexes = []
        stack = [head]
        while stack:
            token = stack.pop()
            if token != head and token.i in head_ids:
                continue
            if token.dep_ == "cc" and token.head.i in head_ids:
                continue
            indexes.append(token.i)
            stack.extend(token.children)
        if not indexes:
            return [text]
        start, end = min(indexes), max(indexes)
        # Non-contiguous clauses can share modifiers/arguments; don't guess.
        if any(i not in indexes and not doc[i].is_punct for i in range(start, end + 1)):
            return [text]
        chunk = doc[start:end + 1].text.strip(" ,;:.!?")
        if chunk:
            clauses.append(chunk[0].upper() + chunk[1:] + ".")
    return clauses if len(clauses) == len(heads) else [text]


def named_entities(doc) -> tuple[str, ...]:
    """Ordered names preserve who did what to whom. Quantities handled separately."""
    names = []
    covered = set()
    for ent in doc.ents:
        if ent.label_ in NAME_LABELS:
            names.append((ent.start, ent.text.casefold().replace("’", "'").removesuffix("'s")))
            covered.update(range(ent.start, ent.end))
    for token in doc:
        if token.pos_ == "PROPN" and token.i not in covered:
            names.append((token.i, token.lemma_.casefold()))
    return tuple(name for _, name in sorted(names))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download MiniLM when FastEmbed is installed")
    args = parser.parse_args()
    if args.download and not _prefer_spacy_vectors():
        try:
            model = _new_embedder(download=True)
            vector = next(iter(model.embed(["Model setup check."])))
            print(f"MiniLM ready ({len(vector)} dimensions); cache: {CACHE_DIR}")
        except ImportError:
            print("FastEmbed not installed; using spaCy medium if available.")
        except Exception as exc:
            print(f"MiniLM download unavailable ({type(exc).__name__}); trying local spaCy medium.")
    nlp = get_nlp()
    if nlp is None:
        print("spaCy not ready: install requirements and run python -m spacy download en_core_web_md")
    else:
        print(f"spaCy ready: {nlp.meta.get('lang', 'en')}_{nlp.meta.get('name', 'model')}")
    embedder = get_embedder()
    if embedder is not None:
        provider = SPACY_VECTOR_MODEL if isinstance(embedder, SpacyVectorEmbedder) else EMBED_MODEL
        print(f"Semantic model ready: {provider}")
    else:
        print("Semantic model unavailable: download MiniLM with --download or install en_core_web_md.")
    if nlp is None or embedder is None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
