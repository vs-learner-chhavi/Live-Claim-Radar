import os
import asyncio
import hashlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from fact_checker import (
    check_claim,
    deep_check_claim,
    research_only
)
from claim_integration import install_transcription_hook, warmup_claim_models
from claim_extractor import categorize_claim, normalize_claim
from verdict_engine import assess_verdict
import transcription


@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(warmup_claim_models)
    yield


app = FastAPI(
    title="Live Claim Radar - Intelligence API",
    description="You.com powered real-time fact checking",
    version="1.0.0",
    lifespan=lifespan
)

# One combined server: transcript, claim events, and existing REST endpoints.
install_transcription_hook(transcription, check_claim, research_only)
app.include_router(transcription.router)


# Frontend development server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(","),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


def _claim_metadata(text):
    return {
        "claim_id": hashlib.sha256(normalize_claim(text).encode()).hexdigest()[:16],
        "claim": text,
        "category": categorize_claim(text),
        "timestamp": None,
    }


class ClaimRequest(BaseModel):

    claim: str = Field(
        min_length=5,
        max_length=1000
    )


class ResearchRequest(BaseModel):

    claim: str = Field(
        min_length=5,
        max_length=1000
    )

    research_effort: str = "lite"


@app.get("/")
async def home():

    return {
        "application": "Live Claim Radar",
        "module": "You.com Intelligence Engine",
        "status": "running"
    }


@app.get("/api/health")
async def health():

    return {
        "status": "healthy",
        "service": "fact-checking backend"
    }


@app.post("/api/check")
async def check(request: ClaimRequest):

    try:

        result = await check_claim(
            request.claim.strip()
        )

        result["verdict_result"] = assess_verdict(_claim_metadata(request.claim.strip()), result)
        return result

    except Exception:

        raise HTTPException(
            status_code=502,
            detail="Fact-checking request failed. Check backend logs."
        )


@app.post("/api/research")
async def research(request: ResearchRequest):

    try:

        result = await deep_check_claim(
            request.claim.strip(),
            request.research_effort
        )

        claim = _claim_metadata(request.claim.strip())
        quick = assess_verdict(claim, result)
        deep = assess_verdict(claim, result, researched=True)
        if deep["research_status"] in {"failed", "incomplete", "inconclusive"}:
            # Keep the quick verdict instead of dropping it on a failed/inconclusive research.
            deep = dict(quick, research_status=deep["research_status"],
                        needs_research=False, research_summary=deep["summary"])
        else:
            deep = assess_verdict(claim, result, researched=True, earlier_sources=quick["sources"])
        result["verdict_result"] = deep
        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=502,
            detail="Research request failed. Check backend logs."
        )
