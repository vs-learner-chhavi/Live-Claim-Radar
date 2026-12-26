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
import re
import unicodedata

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
    r"^(?:if|suppose|imagine|what if)\b|\b(?:might|may|could|"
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


def _fact_candidate(sentence: str) -> str | None:
    sentence = sentence.strip()
    if not sentence or _FILLER.fullmatch(sentence) or sentence.endswith("?"):
        return None
    cleaned = _OPINION_PREFIX.sub("", sentence).strip(" ,")
    if not cleaned or _QUESTION.match(cleaned) or _SPECULATION.search(cleaned):
        return None
    if _FILLER.fullmatch(cleaned) or _FRAGMENT_END.search(cleaned):
        return None
    if len(re.findall(r"\b\w+\b", cleaned)) < 3:
        return None
    # A superlative with a measurable basis can be fact-checkable.
    if _SUBJECTIVE.search(cleaned) and not _NUMBER.search(cleaned):
        return None
    if not (_FACT_VERB.search(cleaned) or _NUMBER.search(cleaned)):
        return None
    # Incomplete number-only fragments are not claims.
    if not _FACT_VERB.search(cleaned):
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


class ClaimExtractor:
    """Instantiate once per live audio session to avoid repeated API calls."""

    def __init__(self) -> None:
        self._seen: list[str] = []

    def reset(self) -> None:
        """Clear session-local duplicate history."""
        self._seen.clear()

    def extract(
        self, text: str, timestamp: float | None = None, is_final: bool = True
    ) -> list[dict]:
        if not is_final or not isinstance(text, str):
            return []
        claims = []
        for sentence in split_sentences(text):
            candidate = _fact_candidate(sentence)
            if candidate is None:
                continue
            normalized = normalize_claim(candidate)
            if any(_similar(normalized, seen) for seen in self._seen):
                continue
            self._seen.append(normalized)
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
