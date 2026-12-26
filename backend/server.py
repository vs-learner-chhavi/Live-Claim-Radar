
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from fact_checker import (
    check_claim,
    deep_check_claim
)


app = FastAPI(
    title="Live Claim Radar - Intelligence API",
    description="You.com powered real-time fact checking",
    version="1.0.0"
)


# Frontend development server.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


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
