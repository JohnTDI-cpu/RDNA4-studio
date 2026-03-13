/* rdna4-studio — frontend app.js */

// ──────────────────────────────────────────────────────────────────────────────
// Config — loaded from server on startup
// ──────────────────────────────────────────────────────────────────────────────

let serverConfig = null;

async function loadConfig() {
  try {
    const r = await fetch("/api/config");
    serverConfig = await r.json();
  } catch {
    serverConfig = {
      sampling: { temperature: 0.7, top_p: 0.9, top_k: 0, max_tokens: 512, repetition_penalty: 1.0 },
      model: { max_context: 4096, system_prompt: "" },
      benchmark: { ctx_lengths: [128, 512, 1024, 2048], tokens: 50 },
    };
  }
  updateConfigDisplay();
}

function updateConfigDisplay() {
  if (!serverConfig) return;
  const s = serverConfig.sampling;
  const m = serverConfig.model;
  const el = document.getElementById("cfgSummary");
  if (el) {
    el.textContent = `ctx=${m.max_context}  temp=${s.temperature}  top_p=${s.top_p}  `
      + `top_k=${s.top_k}  rep=${s.repetition_penalty}  max_tok=${s.max_tokens}`;
  }
}

loadConfig();


// ──────────────────────────────────────────────────────────────────────────────
// Tab navigation
// ──────────────────────────────────────────────────────────────────────────────

document.querySelectorAll("nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`view-${tab}`).classList.add("active");
    if (tab === "server") refreshServer();
    if (tab === "bench")  refreshBench();
  });
});


// ──────────────────────────────────────────────────────────────────────────────
// GPU badge (header)
// ──────────────────────────────────────────────────────────────────────────────

async function loadGpuBadge() {
  try {
    const r = await fetch("/api/gpu");
    const d = await r.json();
    const archEl = document.getElementById("gpuArch");
    if (d.arch && d.arch !== "unknown") {
      archEl.textContent = `${d.arch} · ${Math.round(d.vram_total_mb / 1024)}GB`;
    } else {
      archEl.textContent = d.gpu_name || "unknown";
    }
  } catch {
    document.getElementById("gpuArch").textContent = "error";
  }
}
loadGpuBadge();


// ──────────────────────────────────────────────────────────────────────────────
// Chat
// ──────────────────────────────────────────────────────────────────────────────

const messagesEl = document.getElementById("messages");
const promptEl   = document.getElementById("prompt");
const btnSend    = document.getElementById("btnSend");

let conversation = [];
let isGenerating = false;

function appendMsg(role, text, tps) {
  const div = document.createElement("div");
  div.className = `msg ${role === "user" ? "user" : "bot"}`;
  div.textContent = text;
  if (role === "assistant" && tps) {
    const tag = document.createElement("div");
    tag.className = "tps-tag";
    tag.textContent = `${tps} t/s`;
    div.appendChild(tag);
  }
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function appendThinking() {
  const div = document.createElement("div");
  div.className = "msg-thinking";
  div.textContent = "Generating…";
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

async function sendMessage() {
  const text = promptEl.value.trim();
  if (!text || isGenerating) return;

  isGenerating = true;
  btnSend.disabled = true;
  promptEl.value = "";

  conversation.push({ role: "user", content: text });
  appendMsg("user", text);

  const thinking = appendThinking();

  // Use config defaults for sampling parameters
  const s = serverConfig ? serverConfig.sampling : {};

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: conversation,
        max_tokens: s.max_tokens || 512,
        temperature: s.temperature || 0.7,
        top_p: s.top_p || 0.9,
        top_k: s.top_k || 0,
        repetition_penalty: s.repetition_penalty || 1.0,
        stream: false,
      }),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      thinking.remove();
      appendMsg("bot", `Error: ${err?.error?.message || resp.statusText}`);
      return;
    }

    const data = await resp.json();
    const reply = data.choices?.[0]?.message?.content || "";
    const tps   = data.timings?.decode_tps
                    ? Math.round(data.timings.decode_tps * 10) / 10
                    : (resp.headers.get("X-Decode-TPS") || null);

    thinking.remove();
    appendMsg("assistant", reply, tps);
    conversation.push({ role: "assistant", content: reply });

    // Update server tab live tps
    if (tps) updateLiveTps(tps);

  } catch (e) {
    thinking.remove();
    appendMsg("bot", `Network error: ${e.message}`);
  } finally {
    isGenerating = false;
    btnSend.disabled = false;
    promptEl.focus();
  }
}

btnSend.addEventListener("click", sendMessage);
promptEl.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});


// ──────────────────────────────────────────────────────────────────────────────
// Server tab
// ──────────────────────────────────────────────────────────────────────────────

const btnLoad = document.getElementById("btnLoad");

async function refreshServer() {
  try {
    const [gpuRes, engRes] = await Promise.all([
      fetch("/api/gpu").then(r => r.json()),
      fetch("/api/engine/status").then(r => r.json()),
    ]);

    document.getElementById("srvArch").textContent    = gpuRes.arch || "—";
    document.getElementById("srvGpuName").textContent = gpuRes.gpu_name || "—";
    document.getElementById("srvRocm").textContent    = gpuRes.rocm_version || "—";

    const used  = Math.round(gpuRes.vram_used_mb || 0);
    const total = Math.round(gpuRes.vram_total_mb || 0);
    document.getElementById("srvVramUsed").textContent  = used;
    document.getElementById("srvVramTotal").textContent = total;
    const pct = total > 0 ? Math.min(100, (used / total) * 100) : 0;
    document.getElementById("srvVramBar").style.width = pct + "%";

    const loaded = engRes.loaded;
    const dot    = document.getElementById("srvDot");
    const txt    = document.getElementById("srvStatusText");
    dot.className = "status-dot " + (loaded ? "dot-green" : "dot-gray");
    txt.textContent = loaded ? "Loaded" : "Not loaded";
    btnLoad.textContent = loaded ? "Reload Engine" : "Load Engine";

    const tps = engRes.last_tps || 0;
    updateLiveTps(tps);

  } catch (e) {
    document.getElementById("srvStatusText").textContent = "error";
  }
}

function updateLiveTps(tps) {
  const v = parseFloat(tps) || 0;
  document.getElementById("srvTps").textContent    = v > 0 ? `${v.toFixed(1)} t/s` : "—";
  document.getElementById("srvTpsBig").textContent = v > 0 ? v.toFixed(1) : "—";
}

btnLoad.addEventListener("click", async () => {
  btnLoad.disabled = true;
  btnLoad.textContent = "Loading…";
  try {
    const r = await fetch("/api/engine/load", { method: "POST" });
    const d = await r.json();
    if (d.status === "error") alert(`Load failed: ${d.message}`);
  } catch (e) {
    alert(`Error: ${e.message}`);
  } finally {
    btnLoad.disabled = false;
    await refreshServer();
  }
});

// Auto-refresh server tab every 5s when it's active
setInterval(() => {
  if (document.getElementById("view-server").classList.contains("active")) {
    refreshServer();
  }
}, 5000);


// ──────────────────────────────────────────────────────────────────────────────
// Benchmark tab
// ──────────────────────────────────────────────────────────────────────────────

const btnBench    = document.getElementById("btnBench");
const benchStatus = document.getElementById("benchStatus");
const benchTable  = document.getElementById("benchTable");
const benchBody   = document.getElementById("benchBody");
const benchGpuNote = document.getElementById("benchGpuNote");

let benchPollTimer = null;

async function refreshBench() {
  const r = await fetch("/api/bench/results").catch(() => null);
  if (!r || !r.ok) return;
  const d = await r.json();
  renderBenchResults(d);
}

function renderBenchResults(d) {
  if (d.status === "running") {
    benchStatus.innerHTML = '<span class="spinner"></span>Running benchmark…';
    benchTable.style.display = "none";
    return;
  }
  benchStatus.textContent = "";
  stopBenchPoll();

  if (d.status === "no_results") return;
  if (d.status === "error") {
    benchStatus.textContent = `Error: ${d.message}`;
    return;
  }
  if (d.results && d.results.length) {
    benchBody.innerHTML = "";
    d.results.forEach(row => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td>${row.ctx} tokens</td><td class="tps-cell">${row.decode_tps} t/s</td>`;
      benchBody.appendChild(tr);
    });
    benchTable.style.display = "table";
    const ts = d.timestamp ? new Date(d.timestamp * 1000).toLocaleTimeString() : "";
    benchGpuNote.textContent = ts ? `Last run: ${ts}` : "";
  }
}

function startBenchPoll() {
  stopBenchPoll();
  benchPollTimer = setInterval(async () => {
    const r = await fetch("/api/bench/results").catch(() => null);
    if (!r || !r.ok) return;
    const d = await r.json();
    renderBenchResults(d);
    if (d.status !== "running") stopBenchPoll();
  }, 1500);
}

function stopBenchPoll() {
  if (benchPollTimer) { clearInterval(benchPollTimer); benchPollTimer = null; }
}

btnBench.addEventListener("click", async () => {
  btnBench.disabled = true;
  benchStatus.innerHTML = '<span class="spinner"></span>Starting…';
  benchTable.style.display = "none";

  const b = serverConfig ? serverConfig.benchmark : {};
  const ctx_lengths = b.ctx_lengths || [128, 512, 1024, 2048];
  const n_tokens = b.tokens || 50;

  try {
    const r = await fetch("/api/bench/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ctx_lengths, n_tokens }),
    });
    const d = await r.json();
    if (d.error) {
      benchStatus.textContent = `Error: ${d.error}`;
      btnBench.disabled = false;
      return;
    }
    startBenchPoll();
  } catch (e) {
    benchStatus.textContent = `Error: ${e.message}`;
  } finally {
    btnBench.disabled = false;
  }
});
