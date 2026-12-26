"""Session-scoped, English-first claim filtering for finalized transcripts.

Public interface:
    extract_claims(text, timestamp=None, is_final=True) -> list[dict]
    ClaimExtractor().extract(text, timestamp=None, is_final=True) -> list[dict]

Each returned dictionary has claim_id, claim, category, timestamp and search_query.
Pass complete utterances (not interim speech fragments). timestamp is seconds
from the start of the audio session, supplied by transcription; it is not an
estimate of each sentence's exact start time.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
import re
import unicodedata

try:
    from .claim_nlp import cosine, get_embedder, get_nlp, has_statement_grammar, independent_clauses, named_entities
except ImportError:  # backend/ is the working directory
    from claim_nlp import cosine, get_embedder, get_nlp, has_statement_grammar, independent_clauses, named_entities

log = logging.getLogger(__name__)

# A heuristic, not an ML classifier. Keep factual statements even when
# prefaced with "I think"; only discard an actual subjective statement.
_OPINION_PREFIX = re.compile(
    r"^(?:well,?\s+|honestly,?\s+|personally,?\s+)*"
    r"(?:i (?:think|believe|feel|guess|suppose|would say|personally think)|"
    r"in my opinion|in my view)\s*(?:that\s+|,\s*)?",
    re.I,
)
_QUESTION = re.compile(
    r"^(?:what|why|how|when|where|who|which|whose|do|does|did|can|could|"
    r"would|should|will|is|are|was|were|has|have|had)\b", re.I
)
_SUBJECTIVE = re.compile(
    r"\b(?:amazing|awful|terrible|wonderful|fantastic|boring|beautiful|"
    r"disgusting|excellent|ridiculous|outrageous|overrated|"
    r"best|worst)\b|\b(?:i|we)\s+(?:love|hate|like|prefer|wish|hope|feel)\b",
    re.I,
)
# Examples: percentages, monetary amounts, years, date-like values.
_NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:\s*%)?")
_FACT_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|began|ended|started|"
    r"increase[ds]?|decrease[ds]?|rise[sn]?|rose|fall[s]?|fell|grew|declined|reached|caused|reported|"
    r"published|announced|introduced|approved|passed|banned|required|"
    r"recorded|measured|won|lost|launched|opened|closed|contains?|"
    r"costs?|produces?|allows?|requires?|consists?|became|holds?|"
    r"elected|founded|signed|released|discovered|invented|"
    r"arrived|died|occurred|happened|crossed|passed|exceeds?|defeated|discovered|votes?|voted|"
    r"remains?|includes?|lives?|works?|exists?|orbits?|"
    r"boils?|freezes?|equals?|weighs?|covers?|operates?|located)\b",
    re.I,
)
_FILLER = re.compile(
    r"^(?:hi|hello|hey|good (?:morning|afternoon|evening)|thank(?:s| you)|"
    r"okay|ok|right|yes|no|um|uh|so|well|let(?:'|’)s|welcome|"
    r"you know|that's all|that is all)(?:[.!?,\s]*)$", re.I
)
_FRAGMENT_END = re.compile(
    r"\b(?:and|or|but|because|the|a|an|of|to|in|for|with|by|"
    r"from|that|which|is|are|was|were|has|have|at)\s*[.!?]*$", re.I
)
_SPECULATION = re.compile(
    r"^(?:if|suppose|imagine|what if)\b|\b(?:might|(?-i:may)|could|"
    r"will probably|will likely|i predict|i expect|i hope)\b", re.I,
)
_CATEGORIES = (
    ("economic", r"\b(?:gdp|inflation|unemployment|economy|economic|"
     r"revenue|budget|income|exports?|imports?|interest rates?|tax(?:es)?|"
     r"prices?|wages?|fiscal|debt|stocks?)\b"),
    ("policy", r"\b(?:law|policy|policies|legislation|regulation|"
     r"act|government scheme|court ruling|constitution|ban|mandate)\b"),
    ("scientific", r"\b(?:study|researchers?|scientists?|clinical|"
     r"experiment|temperature|scientific|climate|vaccine|emissions?|"
     r"astronomy|planet|energy|species|molecules?|boils?|freezes?)\b"),
    ("current_events", r"\b(?:today|yesterday|this (?:week|month|year)|"
     r"currently|latest|breaking|just announced|recently)\b"),
    ("historical", r"\b(?:founded|independence|century|historical|"
     r"in (?:1[0-9]{3}|20[0-1][0-9]))\b"),
)
# Do not collapse different polarity, threshold or direction.
_SENSITIVE_WORDS = re.compile(
    r"\b(?:no|not|never|none|without|neither|nor|only|all|every|some|"
    r"most|least|more|less|fewer|above|below|higher|lower|before|after|"
    r"increase[ds]?|decrease[ds]?|rose|fell|grew|declined|"
    r"first|last|highest|lowest|million|billion|crore|lakh|"
    r"percent|percentage|rupees?|dollars?|kilograms?|kilometers?|"
    r"today|yesterday|this|next|previous)\b"
)


def split_sentences(text: str) -> list[str]:
    """Keep decimal numbers and common abbreviations intact."""
    # Replace periods in common abbreviations temporarily; no split inside decimals.
    abbrev = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|e\.g|i\.e|U\.S|U\.K)\.", re.I)
    marker = "\uFFF0"
    protected = abbrev.sub(lambda m: m.group().replace(".", marker), text.strip())
    return [
        s.replace(marker, ".").strip()
        for s in re.split(r"(?<=[.!?])\s+|\r?\n+", protected)
        if s.strip()
    ]


def normalize_claim(text: str) -> str:
    """Canonical form, preserving decimals, separators, polarity and negation."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"\b(is|are|was|were|has|have|had|do|does|did|could|would|should)n['’]t\b", r"\1 not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)\s*(?:per cent|percent)\b", "%", text)
    text = re.sub(r"(?<=\d)\s+%", "%", text)
    text = re.sub(r"(?<=\d)\s*(?:rupees|inr)\b", " inr", text)
    text = re.sub(r"₹\s*(\d+(?:\.\d+)?)", r"\1 inr", text)
    text = re.sub(r"[.!?,;:]+$", "", text.strip())
    return re.sub(r"\s+", " ", text).strip()


def categorize_claim(text: str) -> str:
    for name, pattern in _CATEGORIES:
        if re.search(pattern, text, re.I):
            return name
    return "numerical" if _NUMBER.search(text) else "general"


def _fact_candidate(sentence: str, nlp=None) -> str | None:
    sentence = sentence.strip()
    if not sentence or _FILLER.fullmatch(sentence) or sentence.endswith("?"):
        return None
    cleaned = _OPINION_PREFIX.sub("", sentence).strip(" ,")
    # "When we came to power, ..." is a statement if it ends like one.
    question = _QUESTION.match(cleaned) and not cleaned.endswith((".", "!"))
    if not cleaned or question or _SPECULATION.search(cleaned):
        return None
    if _FILLER.fullmatch(cleaned) or _FRAGMENT_END.search(cleaned):
        return None
    if len(re.findall(r"\b\w+\b", cleaned)) < 3:
        return None
    # A superlative with a measurable basis can be fact-checkable.
    if _SUBJECTIVE.search(cleaned) and not _NUMBER.search(cleaned):
        return None
    if nlp is not None:
        if not has_statement_grammar(nlp(cleaned)):
            return None
    elif not _FACT_VERB.search(cleaned):
        # Fallback when the optional dependency or model is missing.
        return None
    return cleaned


def _similar(a: str, b: str) -> bool:
    if a == b:
        return True
    # Conservative lexical deduplication: same numeric values, sensitive terms,
    # and same substantive tokens. Avoid fuzzy matching claims about different
    # people, locations, periods, units or amounts.
    if _NUMBER.findall(a) != _NUMBER.findall(b):
        return False
    if _SENSITIVE_WORDS.findall(a) != _SENSITIVE_WORDS.findall(b):
        return False
    # Normalize ONLY grammatical filler. Keep order: "A defeated B" vs
    # "B defeated A" must never be treated as the same claim.
    def tokens(s: str) -> list[str]:
        return [w for w in re.findall(r"[+-]?\d+(?:\.\d+)?%?|[\w]+(?:'\w+)?", s)
                if w not in {"the", "a", "an"}]
    return tokens(a) == tokens(b)


# The embedding score is only a final check. These signatures guard against
# semantically close but factually different statements (e.g. rising vs falling).
_PREDICATES = {
    "grow": "increase", "rise": "increase", "increase": "increase", "climb": "increase",
    "surge": "increase", "expand": "increase",
    "fall": "decrease", "decrease": "decrease", "decline": "decrease", "drop": "decrease",
    "shrink": "decrease", "reduce": "decrease",
    "launch": "launch", "introduce": "launch",
}
# Conservative, limited aliases; not a general entailment system.
_NOUN_ALIASES = {"person": "population", "people": "population", "resident": "population",
                 "inhabitant": "population", "population": "population"}
_QUANTITY = re.compile(
    r"(?<!\w)[+-]?\d+(?:\.\d+)*(?:\s*(?:%|million\b|billion\b|trillion\b|"
    r"crore\b|lakh\b|thousand\b|inr\b|usd\b|dollars?\b|"
    r"years?\b|months?\b|days?\b|hours?\b|kg\b|km\b|degrees?\b))?"
)
_GUARD = re.compile(
    r"\b(?:no|not|never|none|without|neither|nor|only|all|every|some|most|least|"
    r"more|less|fewer|above|below|over|under|higher|lower|before|after|first|last|"
    r"highest|lowest|today|yesterday|tomorrow|currently|this|next|previous|"
    r"annual|monthly|weekly|daily|per|each|between|until|since|than|exactly|inside|outside|against|except)\b"
)
_QUANTITY_WORDS = {"%", "million", "billion", "trillion", "crore", "lakh", "thousand",
                   "inr", "usd", "dollar", "percent", "percentage", "rupee"}
# Approximation by itself is not a separate entity or topic.


@dataclass(frozen=True)
class SemanticSignature:
    quantities: tuple[str, ...]
    guard_words: tuple[str, ...]
    entities: tuple[str, ...]
    topics: tuple[str, ...]
    predicate: str
    tense: str
    passive: bool
    quantity_relation: tuple[str, ...]
    modifiers: tuple[str, ...]


def _signature(text: str, doc) -> SemanticSignature:
    normalized = normalize_claim(text)
    metric_words = {"gdp", "cpi", "gni", "ppi"}
    entities = tuple(name for name in named_entities(doc) if name not in metric_words)
    entity_words = {word for name in entities for word in name.split()}
    quantity = tuple(re.sub(r"\s+", "", m.group()) for m in _QUANTITY.finditer(normalized))
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    lemma = root.lemma_.casefold() if root is not None else ""
    predicate = _PREDICATES.get(lemma, lemma)
    topics = tuple(sorted({
        _NOUN_ALIASES.get(t.lemma_.casefold(), t.lemma_.casefold())
        for t in doc if t.pos_ in {"NOUN", "PROPN"} and
        t.lemma_.casefold() not in entity_words | _QUANTITY_WORDS
    }))
    if "population" in topics and lemma in {"be", "have", "live", "reside"}:
        predicate = "population"
    # Amount of change vs final level must remain distinct. Implicit amount of
    # change ("rose 7%") and explicit "rose by 7%" are equivalent.
    relation = tuple(re.findall(r"\b(from|to|by|at)\s+(?=[+-]?\d)", normalized))
    if not relation and quantity and predicate in {"increase", "decrease"}:
        relation = ("by",)
    if root is None:
        tense = ""
    elif root.tag_ in {"VBD", "VBN"} or any(t.tag_ == "VBD" for t in root.children if t.dep_ in {"aux", "auxpass"}):
        tense = "past"
    else:
        tense = "present"
    return SemanticSignature(
        quantity, tuple(sorted(_GUARD.findall(normalized))), entities,
        topics, predicate, tense,
        any(t.dep_ in {"nsubjpass", "auxpass"} for t in doc), relation,
        tuple(sorted(t.lemma_.casefold() for t in doc if t.pos_ == "ADJ")),
    )


def _guarded_match(a: SemanticSignature, b: SemanticSignature) -> bool:
    return bool(a.predicate and (a.entities or a.topics)) and a == b


def _local_clauses(sentence: str, nlp) -> list[str]:
    if nlp is None:
        return [sentence]
    if sentence.endswith("?") or _SPECULATION.search(sentence) or re.match(
        r"^(?:in|during|last|this|according to|because|when|after|before|since)\b", sentence, re.I
    ):
        return [sentence]
    # In speech, a comma can be the only boundary between two independent
    # clauses. Only use it when every chunk is a full statement in its own right.
    if not re.search(r'["“”]|\b(?:said|claims?|told|reported|according to|not that|unless|although|while)\b', sentence, re.I):
        pieces = [re.sub(r"^(?:and|but)\s+", "", x.strip(), flags=re.I)
                  for x in re.split(r"[,;]\s+", sentence)]
        if len(pieces) > 1 and all(
            piece and not re.match(r"^(?:which|who|that|because|if|when|as|so)\b", piece, re.I)
            and not piece.endswith("?") and has_statement_grammar(nlp(piece))
            for piece in pieces
        ):
            return [piece[0].upper() + piece[1:].rstrip(" .!?") + "." for piece in pieces]
    return independent_clauses(nlp(sentence))


@dataclass
class _Seen:
    text: str
    signature: SemanticSignature | None
    vector: object = None


class ClaimExtractor:
    """One instance per audio session; NLP/embedding models are shared locally.

    Default automatically uses installed models. Missing models retain the
    dependency-free fallback. Disabling them is useful for deterministic tests.
    """

    def __init__(self, *, use_nlp: bool = True, use_semantic: bool = True,
                 similarity_threshold: float | None = None, max_history: int = 500) -> None:
        if similarity_threshold is not None and not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if max_history < 1:
            raise ValueError("max_history must be positive")
        self._seen: list[_Seen] = []
        self._use_nlp = use_nlp
        self._use_semantic = use_semantic
        self.similarity_threshold = similarity_threshold
        self.max_history = max_history

    def reset(self) -> None:
        self._seen.clear()

    def _is_duplicate(self, candidate: _Seen) -> bool:
        if any(_similar(candidate.text, seen.text) for seen in self._seen):
            return True
        if not self._use_semantic or candidate.signature is None:
            return False
        possible = [seen for seen in self._seen if seen.signature is not None
                    and _guarded_match(candidate.signature, seen.signature)]
        if not possible:
            return False
        model = get_embedder()
        if model is None:
            return False
        try:
            # Batch new vectors and cache older ones. The normalized text preserves
            # facts; only semantically eligible comparisons require inference.
            missing = [item for item in [candidate, *possible] if item.vector is None]
            for item, vector in zip(missing, model.embed([item.text for item in missing]), strict=True):
                item.vector = vector
            threshold = (self.similarity_threshold if self.similarity_threshold is not None
                         else getattr(model, "default_threshold", 0.83))
            return any(cosine(candidate.vector, seen.vector) >= threshold
                       for seen in possible)
        except Exception as exc:
            # Fail open: repeat a search rather than drop an uncertain claim.
            log.warning("Semantic comparison failed (%s); using lexical deduplication.", type(exc).__name__)
            return False

    def extract(
        self, text: str, timestamp: float | None = None, is_final: bool = True
    ) -> list[dict]:
        if not is_final or not isinstance(text, str):
            return []
        nlp = get_nlp() if self._use_nlp else None
        claims = []
        for sentence in split_sentences(text):
            for clause in _local_clauses(sentence, nlp):
                candidate = _fact_candidate(clause, nlp)
                if candidate is None:
                    continue
                normalized = normalize_claim(candidate)
                signature = _signature(candidate, nlp(candidate)) if nlp is not None and self._use_semantic else None
                item = _Seen(normalized, signature)
                if self._is_duplicate(item):
                    continue
                self._seen.append(item)
                if len(self._seen) > self.max_history:
                    del self._seen[0]
                claims.append({
                    "claim_id": hashlib.sha256(normalized.encode()).hexdigest()[:16],
                    "claim": candidate,
                    "category": categorize_claim(candidate),
                    "timestamp": timestamp,
                    "search_query": f"Fact check: {candidate}",
                    "original_text": sentence,
                })
        return claims


def extract_claims(
    text: str, timestamp: float | None = None, is_final: bool = True
) -> list[dict]:
    """Extract claims from one complete transcript; use ClaimExtractor for streaming."""
    return ClaimExtractor().extract(text, timestamp, is_final)
