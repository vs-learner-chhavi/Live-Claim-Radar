# Live Claim Radar

**Don't just hear a claim. See the evidence behind it.**

Real-time AI-powered claim detection and evidence verification, built by **Team NeuroForge** for **Hack The Flame 2.0** (Track 2: You.com).

Live Claim Radar listens to a speech or debate and shows evidence on screen a few seconds later. Deepgram turns the audio into text, and the You.com APIs check the factual claims.

## Live Demo

**[Try Live Claim Radar](https://live-claim-radar.vercel.app)**

Open it in Chrome or Edge. Wait unitl the backend is connected, the first load may take about a minute while the backend wakes up.

## The problem

News broadcasts, debates, podcasts and online videos deliver claims faster than anyone can check them. Finding reliable sources takes several searches, and numbers are often quoted without dates or context. Live Claim Radar narrows the gap between hearing a claim and seeing the evidence.

## Features

- Live transcript from a shared browser tab
- Automatic detection of factual claims
- Quick verdicts with source links
- Deeper research for disputed or unclear claims
- Manual claim entry
- Claim board with filters and a Markdown report export
- Demo mode that shows the layout without calling the backend

## How it works

```mermaid
flowchart TD
    A["Shared browser tab audio"] -->|WebSocket| B["FastAPI backend"]
    B --> C["Deepgram speech-to-text"]
    C --> D["Live transcript on dashboard"]
    C --> E{"New factual claim?"}
    E -->|No| F["Skip"]
    E -->|Yes| G["You.com Search and Answer"]
    T["Typed claim"] --> G
    G --> H["Verdict and sources on dashboard"]
    H --> I{"Needs deeper research?"}
    I -->|No| J["Done"]
    I -->|Yes| K["You.com Research"]
    K --> L["Updated claim card"]
```


Live sessions start research automatically, up to 5 times per session. For typed claims, or on any card, click **Investigate deeper**.

## How we use You.com

| API | Role | When it runs |
|---|---|---|
| Search | Retrieves web pages, links and snippets | Every claim |
| Answer | Gives a quick answer, with citations when provided | Every claim |
| Research | Investigates further | Unclear, disputed or partly supported claims, or on request |

- **Concurrent requests:** Search and Answer run together with `asyncio.gather()`.
- **Citation fallback:** if Answer returns no citations, Search results are shown and labelled as fallback sources. They do not count as proof of a verdict.
- **Conditional research:** quick checks don't wait for deeper research.
- **Reliability:** timeouts, error handling and caching.

## Tech stack

- **Frontend:** React, Vite
- **Backend:** Python, FastAPI, Uvicorn, HTTPX, asyncio
- **Speech to text:** Deepgram (`nova-3`, English)
- **Fact-checking:** You.com APIs
- **NLP:** spaCy

## Requirements

- Python 3.10 or newer
- Node.js 20.19+ or 22.12+
- Chrome or Edge (for sharing tab audio)
- A [Deepgram](https://deepgram.com) API key
- A [You.com](https://you.com) API key

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/vs-learner-chhavi/Live-Claim-Radar.git
cd Live-Claim-Radar
```

### 2. Add your API keys

Create `backend/.env`:

```
YDC_API_KEY=your_you_com_key
DEEPGRAM_API_KEY=your_deepgram_key
```

Never commit this file.

### 3. Start the backend

```bash
cd backend
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements-integration.txt
python -m spacy download en_core_web_sm
uvicorn server:app --reload --port 8000
```

The spaCy model is important. Without it, many factual sentences are not detected.

On an Intel Mac, download `en_core_web_md` instead.

### 4. Start the frontend

In a second terminal, from the project folder:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Usage

1. Check that the page shows **Backend connected**.
2. Click **Show broadcast**, choose a browser tab and turn on **Share tab audio**.
3. Play the speech. The transcript and claim cards appear as people talk.
4. Click a card to see its verdict and sources.
5. Click **Investigate deeper** for more research.
6. Click **Stop** to end the session, or **Export** to save a report.

You can also type a claim and press Enter.

## Which sentences get checked

Live speech is filtered so that only factual statements become cards. Questions, most opinions, predictions and words like "might" or "could" are skipped. Repeated claims get one card. Claims you type are always sent for checking.

## Verdicts

| Verdict | Meaning |
|---|---|
| Supported | Evidence backs the claim |
| Contradicted | Evidence goes against the claim |
| Partially supported | Only part is correct, or context is missing |
| Conflicting | Sources or assessments disagree |
| Unverified | Not enough evidence |

Verdicts are automated and can be wrong. Check the sources before relying on them.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Server status |
| GET | `/api/health` | Health check |
| POST | `/api/check` | Quick check: `{"claim": "..."}` |
| POST | `/api/research` | Deeper check: `{"claim": "...", "research_effort": "lite"}` |
| WebSocket | `/ws/transcribe` | Live audio in, transcript and claim events out |

Interactive API docs are at http://localhost:8000/docs.

## Optional settings

Add these to `backend/.env` if needed.

| Variable | Default | Purpose |
|---|---|---|
| `CACHE_TTL_SECONDS` | `600` | How long quick results are cached |
| `REQUEST_TIMEOUT_SECONDS` | `35` | You.com request timeout |
| `FACT_CHECK_DRAIN_SECONDS` | `240` | How long to wait for results after audio stops |
| `ALLOWED_ORIGINS` | local addresses | Origins allowed to use the WebSocket |

## Tests

From the project folder, with the virtual environment active:

```bash
pip install pytest
python -m pytest -q tests
```

## Project structure

```
backend/
  server.py             FastAPI app and REST routes
  transcription.py      WebSocket and Deepgram relay
  claim_extractor.py    Picks factual claims
  claim_nlp.py          spaCy and similarity models
  claim_integration.py  Connects transcription to fact-checking
  fact_checker.py       Runs You.com checks
  verdict_engine.py     Decides verdicts
frontend/
  src/App.jsx           Dashboard
tests/                  Backend tests
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Backend not connected | Make sure the backend is running on port 8000 |
| No transcript | Check `DEEPGRAM_API_KEY` and turn on **Share tab audio** |
| Cards show Error | Check `YDC_API_KEY` and the backend terminal |
| Claims are missed | Install the spaCy model and restart the backend |
| Port 5173 is in use | Close the other Vite terminal |

## Use cases

- **Journalism:** investigate statements and statistics during broadcasts.
- **Public debates:** surface evidence for factual statements.
- **Education:** inspect claims made in lectures and presentations.
- **Podcasts and interviews:** check statements without searching for each one.

## Current limitations

- Audio comes from a shared browser tab. Direct microphone input is not supported.
- Speech recognition is set to English.
- Sources are not ranked by credibility.
- Claim history is lost when the page is reloaded. Export a report to keep it.

## Future scope

- Microphone input
- Multi-language speech recognition and verification
- Speaker names and labels on the dashboard
- A browser extension and video platform integration
- Better source credibility and evidence ranking
- Claim tracking and verification history

## Team NeuroForge

| Member | Role |
|---|---|
| Chhavi Antil | Backend and You.com API integration |
| Asmi Khatter | Audio processing and speech transcription |
| Bhavdeep Sangwan | Frontend and dashboard |
| Amber Yadav | Claim extraction and verification logic |
