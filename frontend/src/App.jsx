import { useEffect, useRef, useState } from "react";
import "./App.css";

const API = "http://localhost:8000";

const STATUS = {
  checking: "Checking",
  supported: "Supported",
  contradicted: "Contradicted",
  partial: "Partially supported",
  conflicting: "Conflicting",
  unverified: "Unverified",
  review: "Needs review",
  error: "Error",
};

// Made-up data for rehearsing the screen. It never calls the backend.
const DEMO = [
  ["Demo City planted 5,000 trees last year.", "supported"],
  ["Demo City's bus fleet is fully electric.", "contradicted"],
  ["Demo City halved its water use in one year.", "conflicting"],
  ["Demo City opened twenty new public libraries.", "unverified"],
];

const now = () => new Date().toLocaleTimeString();
const normalise = (t) => t.toLowerCase().replace(/[^\p{L}\p{M}\p{N}%. ]/gu, "").replace(/\.+$/, "").trim();

function toStatus(value) {
  const v = String(value ?? "").toLowerCase().replace(/[ -]/g, "_");
  if (v === "partially_supported") return "partial";
  return ["supported", "contradicted", "conflicting", "unverified"].includes(v) ? v : "review";
}

// Collects sources from the reply and removes duplicates.
function getSources(...lists) {
  const seen = new Map();
  for (const s of lists.flatMap((l) => (Array.isArray(l) ? l : []))) {
    if (!s?.url || !/^https?:\/\//.test(s.url)) continue;
    const snippet = [s.snippet, s.snippets?.[0], s.highlights?.[0], s.contents?.highlights?.[0], s.description]
      .find((x) => typeof x === "string" && x) ?? "";
    const old = seen.get(s.url);
    seen.set(s.url, {
      url: s.url,
      title: old?.title || s.title || s.url,
      snippet: old?.snippet || snippet,
      date: old?.date || s.page_age || "",
    });
  }
  return [...seen.values()];
}

const host = (url) => new URL(url, window.location.href).hostname.replace(/^www\./, "");

async function post(path, claim) {
  const res = await fetch(API + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ claim }),
  });
  if (!res.ok) throw new Error(`Server returned ${res.status}`);
  return res.json();
}

export default function App() {
  const [mode, setMode] = useState("off");
  const [transcript, setTranscript] = useState([]);
  const [claims, setClaims] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [filter, setFilter] = useState("all");
  const [input, setInput] = useState("");
  const seen = useRef(new Map());
  const timers = useRef([]);
  const modeRef = useRef(mode);
  modeRef.current = mode;

  const update = (id, changes) =>
    setClaims((list) => list.map((c) => (c.id === id ? { ...c, ...changes } : c)));

  const addTranscript = (text) =>
    setTranscript((t) => [...t, { id: crypto.randomUUID(), time: now(), text }]);

  async function runCheck(id, text) {
    update(id, { status: "checking", answer: "" });
    try {
      const data = await post("/api/check", text);
      const answer = typeof data.answer?.answer === "string" ? data.answer.answer : "";
      const sources = getSources(data.answer?.citations, data.answer?.results, data.search?.results?.web);
      const failure = data.answer?.error || data.search?.error;
      if (!answer && !sources.length && failure) throw new Error(failure);
      update(id, {
        status: answer ? toStatus(data.status ?? data.verdict) : "unverified",
        answer: answer || "No answer returned.",
        sources,
      });
    } catch (err) {
      update(id, { status: "error", answer: err.message });
    }
  }

  function addClaim(text, demoStatus) {
    const key = normalise(text);
    if (seen.current.has(key)) return setSelectedId(seen.current.get(key));
    const id = crypto.randomUUID();
    seen.current.set(key, id);
    const demo = Boolean(demoStatus);
    setClaims((list) => [{ id, demo, time: now(), claim: text, status: "checking", sources: [] }, ...list]);
    setSelectedId(id);
    if (!demo) return runCheck(id, text);
    timers.current.push(setTimeout(() => update(id, {
      status: demoStatus,
      answer: "DEMO: sample result to show the layout. This is not a real fact-check.",
      sources: [{ url: "https://example.com", title: "Sample source", snippet: "Sample excerpt.", date: "" }],
    }), 1500));
  }

  function playDemo() {
    DEMO.forEach(([text, status], i) => {
      timers.current.push(setTimeout(() => {
        addTranscript(text);
        addClaim(text, status);
      }, i * 2500));
    });
  }

  async function research(c) {
    update(c.id, { researching: true, researchText: "" });
    try {
      const data = await post("/api/research", c.claim);
      const content = data.output?.content;
      update(c.id, {
        researching: false,
        researchText: typeof content === "string" ? content : "No research text returned.",
        sources: getSources(c.sources, data.output?.sources),
      });
    } catch (err) {
      update(c.id, { researching: false, researchText: `Research failed: ${err.message}` });
    }
  }

  function clearSession() {
    if (!window.confirm("Clear the transcript and all claims?")) return;
    timers.current.forEach(clearTimeout);
    timers.current = [];
    seen.current.clear();
    setTranscript([]);
    setClaims([]);
    setSelectedId(null);
    setFilter("all");
  }

  function exportReport() {
    const text = claims.map((c) =>
      `## ${c.demo ? "[DEMO] " : ""}${c.claim}\n\n${c.time} | ${STATUS[c.status]}\n\n${c.answer ?? ""}\n\n` +
      (c.researchText ? `${c.researchText}\n\n` : "") +
      c.sources.map((s) => `- ${s.title}: ${s.url}`).join("\n")
    ).join("\n\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([`# Live Claim Radar report\n\n${text}`], { type: "text/markdown" }));
    a.download = "claim-report.md";
    a.click();
    URL.revokeObjectURL(a.href);
  }

  // Hook for teammates: audio calls addTranscript, claim detection calls addClaim.
  useEffect(() => {
    window.claimRadar = {
      addTranscript: (t) => modeRef.current !== "paused" && addTranscript(t),
      addClaim: (t) => modeRef.current !== "paused" && addClaim(t),
    };
    return () => delete window.claimRadar;
  });

  function submit(e) {
    e.preventDefault();
    const text = input.trim();
    if (!text) return;
    addTranscript(text);
    addClaim(text);
    setInput("");
  }

  const count = (s) => claims.filter((c) => c.status === s).length;
  const shown = claims.filter((c) => filter === "all" || c.status === filter);
  const selected = claims.find((c) => c.id === selectedId);

  return (
    <div className="dashboard">
      <header>
        <div className="brand">
          <div className={`radar ${mode}`} />
          <div>
            <h1>Live Claim Radar</h1>
            <p>Claims checked against sources, as they are spoken</p>
          </div>
        </div>
        <div className="controls">
          <span className={`pill ${mode}`}>{{ off: "Offline", live: "Listening", paused: "Paused" }[mode]}</span>
          <button className="primary" onClick={() => setMode(mode === "live" ? "paused" : "live")}>
            {{ off: "Start", live: "Pause", paused: "Resume" }[mode]}
          </button>
          <button disabled={mode === "off"} onClick={() => setMode("off")}>Stop</button>
          <button onClick={playDemo}>Play demo</button>
          <button disabled={!claims.length} onClick={exportReport}>Export</button>
          <button onClick={clearSession}>Clear</button>
        </div>
      </header>

      <div className="stats">
        {["all", "supported", "contradicted", "partial", "conflicting", "unverified", "review", "error"].map((s) => (
          <button key={s} className={`stat ${s} ${filter === s ? "active" : ""}`} onClick={() => setFilter(s)}>
            <strong>{s === "all" ? claims.length : count(s)}</strong>
            <span>{s === "all" ? "All claims" : STATUS[s]}</span>
          </button>
        ))}
      </div>

      <form onSubmit={submit}>
        <input aria-label="Claim to check" value={input} onChange={(e) => setInput(e.target.value)} placeholder="Type a claim and press Enter" />
        <button className="primary">Check claim</button>
      </form>

      <main>
        <section>
          <h2>Live transcript</h2>
          <div className="scroll">
            {!transcript.length && <p className="empty">Nothing yet. Play the demo or type a claim.</p>}
            {[...transcript].reverse().map((t) => (
              <p className="line" key={t.id}><time>{t.time}</time>{t.text}</p>
            ))}
          </div>
        </section>

        <section>
          <h2>Claim timeline</h2>
          <div className="scroll">
            {!shown.length && <p className="empty">No claims here.</p>}
            {shown.map((c) => (
              <button key={c.id} className={`card ${c.status} ${c.id === selectedId ? "active" : ""}`} onClick={() => setSelectedId(c.id)}>
                <span className="meta">
                  <time>{c.time}</time>
                  <span className="badge">{c.demo ? "Demo: " : ""}{STATUS[c.status]}</span>
                </span>
                {c.claim}
              </button>
            ))}
          </div>
        </section>

        <section>
          <h2>Evidence</h2>
          <div className="scroll">
            {!selected ? (
              <p className="empty">Select a claim to see its evidence.</p>
            ) : (
              <>
                <h3>{selected.claim}</h3>
                {selected.status === "checking" ? (
                  <div className="loading" role="status" aria-label="Checking"><i /><i /><i /></div>
                ) : (
                  <p className={`answer ${selected.status}`}>{selected.answer}</p>
                )}
                {!selected.demo && selected.status === "error" && (
                  <button onClick={() => runCheck(selected.id, selected.claim)}>Retry</button>
                )}
                {!selected.demo && !["checking", "error"].includes(selected.status) && (
                  <button disabled={selected.researching} onClick={() => research(selected)}>
                    {selected.researching ? "Researching..." : "Investigate deeper"}
                  </button>
                )}
                {selected.researchText && <p className="answer">{selected.researchText}</p>}
                {selected.sources.length > 0 && <h2>Sources ({selected.sources.length})</h2>}
                {selected.sources.map((s) => (
                  <article key={s.url}>
                    <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>
                    <small>{host(s.url)}{s.date && ` | ${s.date.slice(0, 10)}`}</small>
                    <p>{s.snippet}</p>
                  </article>
                ))}
              </>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

