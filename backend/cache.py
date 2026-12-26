
import time
import hashlib
import json

from config import CACHE_TTL_SECONDS


_cache = {}


def normalize_claim(claim: str):
    return " ".join(claim.lower().split())


def generate_key(claim: str):
    normalized = normalize_claim(claim)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def get_cached_result(claim: str):

    key = generate_key(claim)

    entry = _cache.get(key)

    if not entry:
        return None

    if time.time() - entry["timestamp"] > CACHE_TTL_SECONDS:
        _cache.pop(key, None)
        return None

    return json.loads(
        json.dumps(entry["data"])
    )


def save_cached_result(claim: str, data):

    key = generate_key(claim)

    _cache[key] = {
        "timestamp": time.time(),
        "data": data
    }


def clear_cache():

    _cache.clear()
