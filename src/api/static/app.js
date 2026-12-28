"use strict";

const labels = { math_bm25: "Math BM25", symbolic: "Symbolic retrieval", e5: "Frozen E5", hybrid: "Hybrid + CatBoost" };
const $ = (id) => document.getElementById(id);
let availableMethods = [];

function renderMath(container, value) {
  container.replaceChildren();
  const parts = value.split(/(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|\\\([\s\S]+?\\\)|\\\[[\s\S]+?\\\])/g);
  for (const part of parts) {
    const inline = part.startsWith("$") && part.endsWith("$") && part.length > 2;
    const parens = part.startsWith("\\(") && part.endsWith("\\)");
    const brackets = part.startsWith("\\[") && part.endsWith("\\]");
    if ((inline || parens || brackets) && window.katex) {
      const span = document.createElement("span");
      const math = part.startsWith("$$") ? part.slice(2, -2) : part.slice(part.startsWith("$") ? 1 : 2, part.startsWith("$") ? -1 : -2);
      try { window.katex.render(math, span, { throwOnError: false, trust: false, strict: "ignore", maxExpand: 100 }); }
      catch { span.textContent = part; }
      container.append(span);
    } else {
      container.append(document.createTextNode(part));
    }
  }
}

function setStatus(message, state) {
  $("status").textContent = message;
  $("status-chip").textContent = state === "ready" ? "Ready" : state === "error" ? "Unavailable" : "Searching";
  $("status-chip").className = "status-chip " + (state || "");
}

function emptyResults() {
  const box = document.createElement("div");
  box.className = "empty";
  const icon = document.createElement("span"); icon.className = "empty-icon"; icon.textContent = "∑";
  const title = document.createElement("strong"); title.textContent = "Your results will appear here";
  const hint = document.createElement("p"); hint.textContent = "Enter a problem or try a sample query to explore the corpus.";
  box.append(icon, title, hint);
  $("results").replaceChildren(box);
}

function showResponse(method, response) {
  const group = document.createElement("section"); group.className = "method-group";
  const head = document.createElement("div"); head.className = "method-header";
  const title = document.createElement("span"); title.className = "method-title"; title.textContent = labels[method] || method;
  const meta = document.createElement("span"); meta.className = "method-meta"; meta.textContent = `${response.results.length} results · ${Number(response.duration_ms).toFixed(1)} ms`;
  head.append(title, meta); group.append(head);
  if (!response.results.length) {
    const noHits = document.createElement("p"); noHits.className = "result-status"; noHits.textContent = "No matching documents returned."; group.append(noHits);
  }
  for (const hit of response.results) {
    const card = document.createElement("article"); card.className = "result-card";
    const top = document.createElement("div"); top.className = "result-top";
    const rank = document.createElement("span"); rank.className = "rank"; rank.textContent = `#${hit.rank}`;
    const id = document.createElement("span"); id.className = "doc-id"; id.textContent = hit.document_id;
    const score = document.createElement("span"); score.className = "score"; score.textContent = `score ${Number(hit.score).toFixed(3)}`;
    top.append(rank, id, score);
    const problem = document.createElement("p"); problem.className = "result-text"; renderMath(problem, hit.text);
    const source = document.createElement("span"); source.className = "result-source"; source.textContent = `${hit.source} · ${hit.license}`;
    card.append(top, problem, source); group.append(card);
  }
  $("results").append(group);
}

function showMethodError(method, message) {
  const box = document.createElement("div"); box.className = "method-error";
  box.textContent = `${labels[method] || method}: ${message}`;
  $("results").append(box);
}

async function loadMethods() {
  try {
    const [modelResponse, versionResponse] = await Promise.all([fetch("/models"), fetch("/version")]);
    if (!modelResponse.ok) throw new Error("Could not load method status");
    const models = (await modelResponse.json()).methods;
    availableMethods = models.filter((row) => row.available).map((row) => row.method);
    const selector = $("method"); selector.replaceChildren();
    for (const row of models) {
      const option = document.createElement("option"); option.value = row.method;
      option.textContent = `${labels[row.method] || row.method}${row.available ? "" : " (unavailable)"}`;
      option.disabled = !row.available; option.selected = !!row.default && row.available;
      selector.append(option);
    }
    if (versionResponse.ok) {
      const version = `v${(await versionResponse.json()).application}`;
      $("version").textContent = version;
      $("footer-version").textContent = version;
    }
    $("search-button").disabled = availableMethods.length === 0;
    if (!availableMethods.length) setStatus("No indexes are available. Build an index and restart the service.", "error");
    else setStatus(`${availableMethods.length} method${availableMethods.length === 1 ? "" : "s"} available. Enter a problem to search.`, "ready");
  } catch {
    $("search-button").disabled = true;
    setStatus("The search service is unavailable. Try again after it starts.", "error");
  }
}

async function search(event) {
  event.preventDefault();
  const text = $("problem").value.trim();
  const latex = $("latex").value.trim();
  if (!text && !latex) { setStatus("Enter a problem statement or LaTeX expression.", "error"); return; }
  const methods = $("compare").checked ? availableMethods : [$("method").value];
  if (!methods.length) return;
  const top_k = Number($("top-k").value);
  $("search-button").disabled = true;
  $("results").replaceChildren();
  setStatus(`Searching ${methods.length} method${methods.length === 1 ? "" : "s"}…`, "");
  const outcomes = await Promise.all(methods.map(async (method) => {
    try {
      const response = await fetch("/search", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, latex, method, top_k }), signal: AbortSignal.timeout(15000) });
      if (!response.ok) {
        const detail = await response.json().catch(() => ({}));
        throw new Error(typeof detail.detail === "string" ? detail.detail : `Search failed (HTTP ${response.status})`);
      }
      return { method, data: await response.json() };
    } catch (error) { return { method, error: error.message || "Search failed" }; }
  }));
  let success = 0;
  for (const outcome of outcomes) {
    if (outcome.data) { showResponse(outcome.method, outcome.data); success += 1; }
    else showMethodError(outcome.method, outcome.error);
  }
  setStatus(`${success} of ${methods.length} method${methods.length === 1 ? "" : "s"} returned results. Scores are ranking values, not probabilities.`, success ? "ready" : "error");
  $("search-button").disabled = false;
}

function updatePreview() {
  const latex = $("latex").value.trim();
  $("latex-count").textContent = `${$("latex").value.length} / 512`;
  const preview = $("math-preview");
  if (latex) { renderMath(preview, `$$${latex}$$`); return; }
  const statement = $("problem").value.trim();
  if (!statement) { preview.textContent = "Your expression will appear here."; return; }
  renderMath(preview, statement);
}

document.addEventListener("DOMContentLoaded", () => {
  emptyResults(); loadMethods();
  $("search-form").addEventListener("submit", search);
  $("latex").addEventListener("input", updatePreview);
  $("problem").addEventListener("input", updatePreview);
  for (const sample of document.querySelectorAll(".sample")) sample.addEventListener("click", () => {
    $("problem").value = sample.dataset.query;
    $("latex").value = sample.dataset.latex;
    updatePreview();
    $("problem").focus();
  });
});
