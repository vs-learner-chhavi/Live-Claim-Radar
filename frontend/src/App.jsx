import { useEffect, useRef, useState } from "react";
import "./App.css";

const API = (import.meta.env.VITE_API_URL || `http://${window.location.hostname}:8000`).replace(/\/$/, "");
const WS = API.replace(/^http/, "ws") + "/ws/transcribe";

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
    const snippet = [s.excerpt, s.snippet, s.snippets?.[0], s.highlights?.[0], s.contents?.highlights?.[0], s.description]
      .find((x) => typeof x === "string" && x) ?? "";
    const old = seen.get(s.url);
    seen.set(s.url, {
      url: s.url,
      title: old?.title || s.title || s.url,
      snippet: old?.snippet || snippet,
      date: String(old?.date || s.date || s.page_age || ""),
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
  const [online, setOnline] = useState(false);
  const [sharing, setSharing] = useState(false);
  const [notice, setNotice] = useState("");
  const video = useRef(null);
  const socket = useRef(null);
  const recorder = useRef(null);
  const liveIds = useRef(new Map()); // backend claim_id -> card id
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
      const v = data.verdict_result;
      if (!v) throw new Error("The server reply had no verdict.");
      const sources = getSources(v.sources);
      const failed = Object.values(data.errors ?? {}).some(Boolean);
      if (failed && !v.summary && !sources.length) throw new Error("The search failed. Check the backend terminal.");
      update(id, {
        status: toStatus(v.verdict),
        answer: [v.explanation, v.summary].filter(Boolean).join("\n\n"),
        sources,
      });
    } catch (err) {
      const answer = err instanceof TypeError ? "Could not reach the backend on port 8000." : err.message;
      update(id, { status: "error", answer });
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

  // A card for a claim the backend is already checking, so no REST call here.
  function addLiveClaim({ claim_id, claim }) {
    const key = normalise(claim);
    let id = seen.current.get(key);
    if (!id) {
      id = crypto.randomUUID();
      seen.current.set(key, id);
      setClaims((list) => [{ id, time: now(), claim, status: "checking", sources: [] }, ...list]);
    }
    liveIds.current.set(claim_id, id);
    setSelectedId(id);
  }

  function applyResult(v, isResearch) {
    const id = liveIds.current.get(v.claim_id);
    if (!id) return;
    const failed = v.research_status === "quick_check_failed";
    const done = v.research_status === "complete";
    setClaims((list) => list.map((c) => {
      if (c.id !== id) return c;
      const sources = getSources(c.sources, v.sources);
      if (!isResearch) {
        return {
          ...c, sources,
          status: failed ? "error" : toStatus(v.verdict),
          answer: [v.explanation, v.summary].filter(Boolean).join("\n\n"),
        };
      }
      return {
        ...c, sources, researching: false,
        ...(done && { status: toStatus(v.verdict) }),
        researchText: done
          ? v.summary || v.explanation
          : ["Research could not settle this, so the earlier verdict stands.", v.research_summary].filter(Boolean).join("\n\n"),
      };
    }));
  }

  // Streams the tab's audio to the backend and listens for transcript and claim events.
  function startListening(stream) {
    const tracks = stream.getAudioTracks();
    if (!tracks.length) {
      setNotice("No tab audio. Share again, pick a browser tab and turn on \u201cShare tab audio\u201d.");
      return false;
    }
    setNotice("");
    const ws = new WebSocket(WS);
    socket.current = ws;
    let finished = false;

    ws.onmessage = ({ data }) => {
      const m = JSON.parse(data);
      if (m.type === "ready") {
        const rec = new MediaRecorder(new MediaStream(tracks));
        recorder.current = rec;
        rec.ondataavailable = (e) => e.data.size && ws.readyState === WebSocket.OPEN && ws.send(e.data);
        // The last audio chunk arrives before onstop, so "stop" is sent after it.
        rec.onstop = () => ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify({ type: "stop" }));
        rec.start(250);
      } else if (m.type === "utterance") addTranscript(m.text);
      else if (m.type === "claim_detected") addLiveClaim(m.claim);
      else if (m.type === "quick_result") applyResult(m.result, false);
      else if (m.type === "research_started") {
        const id = liveIds.current.get(m.claim_id);
        if (id) update(id, { researching: true });
      } else if (m.type === "research_result") applyResult(m.result, true);
      else if (m.type === "error" || m.type === "warning") setNotice(m.message);
      else if (m.type === "done") finished = true;
    };

    ws.onclose = () => {
      if (socket.current === ws) {
        socket.current = null;
        stopCapture();
        if (!finished) setNotice((n) => n || "Lost the live connection to the backend. Check its terminal.");
      }
      const ids = new Set(liveIds.current.values());
      setClaims((list) => list.map((c) => {
        if (!ids.has(c.id)) return c;
        if (c.status === "checking") return { ...c, status: "error", answer: "The connection closed before a result arrived." };
        return c.researching ? { ...c, researching: false } : c;
      }));
    };
    return true;
  }

  // Stops the audio but leaves the socket open so pending fact-checks can arrive.
  function stopCapture() {
    if (recorder.current && recorder.current.state !== "inactive") recorder.current.stop();
    else if (!recorder.current) socket.current?.close();
    recorder.current = null;
    video.current?.srcObject?.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
    setSharing(false);
    setMode("off");
  }

  function closeSocket() {
    const ws = socket.current;
    socket.current = null;
    ws?.close();
  }

  async function research(c) {
    update(c.id, { researching: true, researchText: "" });
    try {
      const data = await post("/api/research", c.claim);
      const v = data.verdict_result;
      if (!v) throw new Error("The server reply had no verdict.");
      const done = v.research_status === "complete";
      update(c.id, {
        researching: false,
        ...(done && { status: toStatus(v.verdict) }),
        researchText: done
          ? v.summary || v.explanation
          : ["Research could not settle this, so the earlier verdict stands.", v.research_summary].filter(Boolean).join("\n\n"),
        sources: getSources(c.sources, v.sources),
      });
    } catch (err) {
      update(c.id, { researching: false, researchText: `Research failed: ${err.message}` });
    }
  }

  function clearSession() {
    if (!window.confirm("Clear the transcript and all claims?")) return;
    timers.current.forEach(clearTimeout);
    timers.current = [];
    closeSocket();
    stopCapture();
    liveIds.current.clear();
    setNotice("");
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
      stream: video.current?.srcObject ?? null,
      addTranscript: (t) => modeRef.current !== "paused" && addTranscript(t),
      addClaim: (t) => modeRef.current !== "paused" && addClaim(t),
    };
    return () => delete window.claimRadar;
  });

  // Checks every 5 seconds whether the backend is running.
  useEffect(() => {
    const ping = () => fetch(API + "/").then((r) => setOnline(r.ok)).catch(() => setOnline(false));
    ping();
    const timer = setInterval(ping, 5000);
    return () => clearInterval(timer);
  }, []);

  // Shows the chosen browser tab inside the TV and sends its audio to the backend.
  async function showBroadcast() {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
      closeSocket();
      stopCapture();
      video.current.srcObject = stream;
      window.claimRadar.stream = stream;
      stream.getVideoTracks()[0].onended = stopCapture;
      setSharing(true);
      setMode(startListening(stream) ? "live" : "off");
    } catch {
      setNotice("Screen sharing was cancelled or blocked.");
    }
  }

  function toggle() {
    if (mode === "off") return showBroadcast();
    const rec = recorder.current;
    if (mode === "live") {
      if (rec?.state === "recording") rec.pause();
      setMode("paused");
    } else {
      if (rec?.state === "paused") rec.resume();
      setMode("live");
    }
  }

  // Release the microphone stream and socket if the page component goes away.
  useEffect(() => () => {
    socket.current?.close();
    recorder.current?.stream.getTracks().forEach((t) => t.stop());
  }, []);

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

  const latest = transcript[transcript.length - 1];
  const stampText = (c) => (c.status === "partial" ? "Partly true" : STATUS[c.status]);

  return (
    <div className="desk">
      <header>
        <h1>Claim Radar</h1>
        <span className={online ? "server up" : "server"}>{online ? "Backend connected" : "Backend not connected"}</span>
      </header>
      {notice && <p role="alert">{notice}</p>}

      <div className="top">
        <div className="tv">
          <div className="screen">
            <video ref={video} autoPlay muted playsInline hidden={!sharing} />
            {!sharing && <p className="nosignal">No broadcast yet.<br />Press &ldquo;Show broadcast&rdquo; and pick the debate tab.</p>}
            <span className={`lamp ${mode}`}>{{ off: "Off air", live: "On air", paused: "Paused" }[mode]}</span>
            {mode === "live" && <span className="wave" aria-hidden="true"><i /><i /><i /><i /><i /></span>}
            {selected && (
              <span key={selected.id + selected.status} className={`stamp big ${selected.status}`} role="status">
                {selected.demo && <small>Demo</small>}{stampText(selected)}
              </span>
            )}
            {(selected || latest) && <div className="caption"><b>{selected ? "Claim" : "Just said"}</b>{selected ? selected.claim : latest.text}</div>}
          </div>
          <div className="knobs">
            <button onClick={showBroadcast}>Show broadcast</button>
            <button onClick={toggle}>{{ off: "Start", live: "Pause", paused: "Resume" }[mode]}</button>
            <button disabled={mode === "off" && !sharing} onClick={stopCapture}>Stop</button>
            <button onClick={playDemo}>Play demo</button>
            <button disabled={!claims.length} onClick={exportReport}>Export</button>
            <button onClick={clearSession}>Clear</button>
          </div>
        </div>

        <aside className="tape">
          <h2>Transcript</h2>
          <div className="roll">
            {!transcript.length && <p>Waiting for the first words...</p>}
            {[...transcript].reverse().map((t) => (
              <p key={t.id}><time>{t.time}</time>{t.text}</p>
            ))}
          </div>
        </aside>
      </div>

      <form onSubmit={submit}>
        <input aria-label="Claim to check" value={input} onChange={(e) => setInput(e.target.value)} placeholder="Write down a claim and press Enter" />
        <button>Check it</button>
      </form>

      <main>
        <section className="board">
          <div className="boardhead">
            <h2>Claim board</h2>
            <select aria-label="Filter claims" value={filter} onChange={(e) => setFilter(e.target.value)}>
              <option value="all">All ({claims.length})</option>
              {Object.keys(STATUS).filter((s) => s !== "checking").map((s) => (
                <option key={s} value={s}>{STATUS[s]} ({count(s)})</option>
              ))}
            </select>
          </div>
          <div className="pins">
            {!shown.length && <p className="hint">Claims get pinned here.</p>}
            {shown.map((c) => (
              <button key={c.id} className={`card ${c.id === selectedId ? "active" : ""}`} onClick={() => setSelectedId(c.id)}>
                <time>{c.time}</time>
                {c.claim}
                <span className={`stamp ${c.status}`}>{c.demo ? "Demo: " : ""}{stampText(c)}</span>
              </button>
            ))}
          </div>
        </section>

        <section className="folder">
          <h2>Case file</h2>
          <div className="sheet">
            {!selected ? (
              <p>Pick a card from the board to open its file.</p>
            ) : (
              <>
                <h3>{selected.claim}</h3>
                <p className="answer">{selected.status === "checking" ? "Searching the sources..." : selected.answer}</p>
                {!selected.demo && selected.status === "error" && (
                  <button onClick={() => runCheck(selected.id, selected.claim)}>Retry</button>
                )}
                {!selected.demo && !["checking", "error"].includes(selected.status) && (
                  <button disabled={selected.researching} onClick={() => research(selected)}>
                    {selected.researching ? "Researching..." : "Investigate deeper"}
                  </button>
                )}
                {selected.researchText && <p className="answer">{selected.researchText}</p>}
                {selected.sources.map((s) => (
                  <article key={s.url}>
                    <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>
                    <small>{host(s.url)}{s.date && `, ${s.date.slice(0, 10)}`}</small>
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
