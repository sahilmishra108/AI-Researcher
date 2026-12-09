// DocuPilot web app: plain ES modules, no build step.

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const EXAMPLES = [
  "Retrieval-augmented generation for question answering",
  "Diffusion models for medical image segmentation",
  "Graph neural networks for drug discovery",
  "Parameter-efficient fine-tuning of large language models",
];
const SUGGESTED_QUESTIONS = [
  "Which approach performs best, and on what benchmarks?",
  "What datasets and evaluation metrics do these papers use?",
  "What are the main limitations the authors report?",
  "How do the methods differ from each other?",
];
// Any bracketed text; it becomes a citation if it mentions a known key, e.g. [smith2020deep, p. 4; Table 1].
const BRACKET_RE = /\[([^\[\]]{1,160})\]/g;
const KEY_RE = /[A-Za-z][A-Za-z0-9_:\-]*\d{4}[A-Za-z0-9_:\-]*|local-[\w-]+/g;
const ICON_CHECK = '<svg viewBox="0 0 24 24"><path d="M5 12l5 5 9-10"/></svg>';
const ICON_X = '<svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg>';

const state = {
  config: null,
  papers: 4,
  job: null,          // full job JSON once loaded
  events: null,       // EventSource for a running job
  timer: null,
  chat: [],
  asking: false,
};

// ---------------------------------------------------------------- helpers

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: options.body && !(options.body instanceof FormData)
      ? { "Content-Type": "application/json", ...(options.headers || {}) }
      : options.headers,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const detail = data && data.detail;
    const message = typeof detail === "string" ? detail
      : Array.isArray(detail) ? "Please check your input." : `Request failed (${res.status}).`;
    throw new Error(message);
  }
  return data;
}

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function toast(message, kind = "") {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.hidden = false;
  clearTimeout(toast.t);
  toast.t = setTimeout(() => { el.hidden = true; }, 3800);
}

function timeAgo(seconds) {
  const s = Math.max(0, Date.now() / 1000 - seconds);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return new Date(seconds * 1000).toLocaleDateString();
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function authorsShort(authors) {
  if (!authors || !authors.length) return "";
  if (authors.length <= 3) return authors.join(", ");
  return `${authors.slice(0, 3).join(", ")} et al.`;
}

// Citation numbers follow the order of papers in the review.
function citationIndex(job) {
  const map = new Map();
  (job.papers || []).forEach((p) => map.set(p.cite_key, p));
  (job.documents || []).forEach((p) => map.set(p.cite_key, p));
  return map;
}

/** Inline formatting: escape, then citations, **bold**, *italic*, `code`. */
function renderInline(text, cites) {
  let html = escapeHtml(text);
  html = html.replace(BRACKET_RE, (match, inner) => {
    const papers = [];
    const label = inner.replace(KEY_RE, (key) => {
      const p = cites.get(key);
      if (!p) return key;
      papers.push(p);
      return p.number ?? "PDF";
    });
    if (!papers.length) return match;
    const first = papers[0];
    const href = first.number ? `#ref-${first.number}` : (first.url || "#");
    const title = escapeHtml(papers.map((p) => p.title).join(" · "));
    return `<a class="cite" href="${href}" title="${title}">[${label}]</a>`;
  });
  html = html
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*(?!\s)(.+?)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
  return html;
}

/** A Markdown pipe table; the second row may be the |---|---| separator. */
function renderTable(lines, cites) {
  const cells = (line) => line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  const isSeparator = (line) => /^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/.test(line.trim());
  const rows = lines.filter((l) => !isSeparator(l)).map(cells);
  const hasHeader = lines.length > 1 && isSeparator(lines[1]);
  const head = hasHeader ? rows.shift() : null;
  const tr = (row, tag) => `<tr>${row.map((c) => `<${tag}>${renderInline(c, cites)}</${tag}>`).join("")}</tr>`;
  return `<div class="table-wrap"><table>${head ? `<thead>${tr(head, "th")}</thead>` : ""}
    <tbody>${rows.map((r) => tr(r, "td")).join("")}</tbody></table></div>`;
}

/** Block formatting: paragraphs, tables, bullet/numbered lists and small headings. */
function renderBlocks(text, cites) {
  const out = [];
  for (const block of String(text || "").split(/\n\s*\n/)) {
    const lines = block.split("\n").map((l) => l.trimEnd()).filter((l) => l.trim());
    if (!lines.length) continue;
    if (lines.length >= 2 && lines.every((l) => l.trim().startsWith("|"))) {
      out.push(renderTable(lines, cites));
    } else if (lines.every((l) => /^\s*[-*•]\s+/.test(l))) {
      out.push(`<ul>${lines.map((l) => `<li>${renderInline(l.replace(/^\s*[-*•]\s+/, ""), cites)}</li>`).join("")}</ul>`);
    } else if (lines.every((l) => /^\s*\d+[.)]\s+/.test(l))) {
      out.push(`<ol>${lines.map((l) => `<li>${renderInline(l.replace(/^\s*\d+[.)]\s+/, ""), cites)}</li>`).join("")}</ol>`);
    } else if (lines.length === 1 && /^#{1,4}\s+/.test(lines[0])) {
      out.push(`<p><strong>${renderInline(lines[0].replace(/^#{1,4}\s+/, ""), cites)}</strong></p>`);
    } else {
      out.push(`<p>${lines.map((l) => renderInline(l, cites)).join("<br>")}</p>`);
    }
  }
  return out.join("");
}

// ---------------------------------------------------------------- views & routing

function show(view) {
  for (const id of ["home", "run", "error", "result"]) $(`#view-${id}`).hidden = id !== view;
  $("#newBtn").hidden = view === "home";
  window.scrollTo({ top: 0 });
}

function currentJobId() {
  return new URLSearchParams(location.search).get("review");
}

function navigate(jobId, { replace = false } = {}) {
  const url = jobId ? `/?review=${encodeURIComponent(jobId)}` : "/";
  history[replace ? "replaceState" : "pushState"]({}, "", url);
  route();
}

function stopLive() {
  if (state.events) { state.events.close(); state.events = null; }
  clearInterval(state.timer);
  state.timer = null;
}

async function route() {
  stopLive();
  const id = currentJobId();
  if (!id) {
    state.job = null;
    document.title = "DocuPilot · Literature Review Assistant";
    show("home");
    $("#topic").focus();
    return;
  }
  try {
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    openJob(job);
  } catch (err) {
    showError(err.message, null);
  }
}

function openJob(job) {
  state.job = job;
  document.title = `${job.topic} · DocuPilot`;
  if (job.status === "done") renderResult(job);
  else if (job.status === "error") showError(job.error, job);
  else renderRun(job);
}

// ---------------------------------------------------------------- home

function initHome() {
  const { min, max, default: def } = state.config.papers;
  state.papers = def;
  const updateStepper = () => {
    $("#paperCount").textContent = state.papers;
    $('[data-step="-1"]').disabled = state.papers <= min;
    $('[data-step="1"]').disabled = state.papers >= max;
  };
  $$(".stepper-btn").forEach((b) => b.addEventListener("click", () => {
    state.papers = Math.min(max, Math.max(min, state.papers + Number(b.dataset.step)));
    updateStepper();
  }));
  updateStepper();

  $("#examples").innerHTML = `<span class="suggest-label">Examples</span>` +
    EXAMPLES.map((e) => `<button type="button" class="suggest">${escapeHtml(e)}</button>`).join("");
  $$("#examples .suggest").forEach((chip) => chip.addEventListener("click", () => {
    $("#topic").value = chip.textContent;
    $("#topic").focus();
  }));

  const topic = $("#topic");
  topic.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#researchForm").requestSubmit(); }
  });
  $("#researchForm").addEventListener("submit", (e) => {
    e.preventDefault();
    startResearch(topic.value.trim(), state.papers);
  });

  if (!state.config.ready) {
    $("#notReady").hidden = false;
    $("#startBtn").disabled = true;
  }
  if (state.config.public && state.config.limits) {
    const n = state.config.limits.reviews_per_hour;
    $("#demoNote").textContent = `Public demonstration: up to ${n} review${n === 1 ? "" : "s"} per visitor per hour. ` +
      "Reviews are not stored permanently; download the PDF to keep a copy.";
    $("#demoNote").hidden = false;
  }
}

async function startResearch(topic, papers) {
  if (topic.length < 3) { toast("Please describe a research topic.", "error"); return; }
  const btn = $("#startBtn");
  btn.disabled = true;
  try {
    const job = await api("/api/jobs", { method: "POST", body: JSON.stringify({ topic, max_papers: papers }) });
    $("#topic").value = "";
    navigate(job.id);
  } catch (err) {
    toast(err.message, "error");
  } finally {
    btn.disabled = !state.config.ready;
  }
}

// ---------------------------------------------------------------- running

function renderRun(job) {
  show("run");
  $("#runTopic").textContent = job.topic;
  $("#runPapers").hidden = true;
  const steps = state.config.steps;
  $("#timeline").innerHTML = steps.map((s) => `
    <li data-step="${s.id}">
      <span class="step-icon"></span>
      <div><div class="step-label">${escapeHtml(s.label)}</div><div class="step-detail"></div></div>
    </li>`).join("");
  markActive();

  const tick = () => { $("#runTimer").textContent = formatDuration(Date.now() / 1000 - job.created); };
  tick();
  state.timer = setInterval(tick, 1000);

  const source = new EventSource(`/api/jobs/${job.id}/events`);
  state.events = source;
  source.onmessage = async (msg) => {
    const event = JSON.parse(msg.data);
    if (event.type === "step") {
      const li = $(`#timeline li[data-step="${event.step}"]`);
      if (li) {
        li.className = "done";
        $(".step-icon", li).innerHTML = ICON_CHECK;
        $(".step-detail", li).textContent = event.detail || "";
      }
      markActive();
      if (event.step === "search") loadPapersFound(job.id);
    } else if (event.type === "done") {
      stopLive();
      openJob(await api(`/api/jobs/${job.id}`));
    } else if (event.type === "error") {
      stopLive();
      const active = $("#timeline li.active");
      if (active) { active.className = "failed"; $(".step-icon", active).innerHTML = ICON_X; }
      setTimeout(async () => openJob(await api(`/api/jobs/${job.id}`)), 900);
    }
  };
  source.onerror = () => {
    // The browser reconnects automatically; if the server restarted, the review is gone.
    if (source.readyState === EventSource.CLOSED) { stopLive(); route(); }
  };
}

function markActive() {
  const items = $$("#timeline li");
  items.forEach((li) => li.classList.remove("active"));
  const next = items.find((li) => !li.classList.contains("done"));
  if (next) next.classList.add("active");
}

async function loadPapersFound(id) {
  try {
    const job = await api(`/api/jobs/${id}`);
    if (!job.papers.length) return;
    $("#runPapers ul").innerHTML = job.papers.map((p) =>
      `<li>${escapeHtml(p.title)} <span class="muted">(${p.year || "n.d."})</span></li>`).join("");
    $("#runPapers").hidden = false;
  } catch { /* non-critical */ }
}

// ---------------------------------------------------------------- error

function showError(message, job) {
  show("error");
  $("#errorMessage").textContent = message || "Something went wrong.";
  $("#retryBtn").hidden = !job;
  $("#retryBtn").onclick = () => job && startResearch(job.topic, job.max_papers);
}

// ---------------------------------------------------------------- result

function renderResult(job) {
  show("result");
  const report = job.report;
  const cites = citationIndex(job);
  $("#resultTitle").textContent = report.title;
  const minutes = job.finished ? ` · generated in ${formatDuration(job.finished - job.created)}` : "";
  $("#resultMeta").textContent =
    `“${job.topic}” · ${job.papers.length} papers · ${job.chunks} passages indexed${minutes}`;
  $("#pdfLink").href = `/api/jobs/${job.id}/report.pdf`;
  $("#texLink").href = `/api/jobs/${job.id}/report.tex`;
  $("#paperTabCount").textContent = job.papers.length;

  const notes = [...job.warnings];
  $("#warnings").innerHTML = notes.length
    ? `<div class="notice">${notes.map(escapeHtml).join("<br>")}</div>` : "";

  // Report
  let n = 1;
  const sections = [
    `<h2><span class="num">${n++}</span>Introduction</h2>${renderBlocks(report.introduction, cites)}`,
    ...report.sections.map((s) => `<h2><span class="num">${n++}</span>${renderInline(s.heading, cites)}</h2>${renderBlocks(s.body, cites)}`),
    `<h2><span class="num">${n++}</span>Research gaps and future directions</h2>
     <ul>${report.research_gaps.map((g) => `<li>${renderInline(g, cites)}</li>`).join("")}</ul>`,
    `<h2><span class="num">${n++}</span>Conclusion</h2>${renderBlocks(report.conclusion, cites)}`,
  ];
  const refs = job.papers.map((p) => `
    <li id="ref-${p.number}">
      <span class="ref-num">[${p.number}]</span>
      <span>${escapeHtml(authorsShort(p.authors))}. <em>${escapeHtml(p.title)}</em>.
        arXiv:${escapeHtml(p.id)}${p.year ? `, ${p.year}` : ""}.
        ${p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noopener">${escapeHtml(p.url)}</a>` : ""}</span>
    </li>`).join("");
  $("#reportArticle").innerHTML = `
    <h1>${escapeHtml(report.title)}</h1>
    <p class="byline">DocuPilot literature review · ${new Date(job.created * 1000).toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" })}</p>
    <section class="abstract"><h2>Abstract</h2>${renderBlocks(report.abstract, cites)}</section>
    ${sections.join("")}
    <h2>References</h2>
    <ol class="refs">${refs}</ol>`;

  // Papers
  $("#paperList").innerHTML = job.papers.map((p) => paperCard(p)).join("") +
    (job.documents || []).map((d) => paperCard(d, true)).join("");

  // Chat
  loadChat(job.id);
  renderChat();
  selectTab(new URLSearchParams(location.search).get("tab") || "report", { push: false });
}

function paperCard(p, uploaded = false) {
  const a = p.analysis;
  const analysis = a ? `
    <div class="analysis">
      <div><h4>Problem</h4><p>${escapeHtml(a.problem)}</p></div>
      <div><h4>Method</h4><p>${escapeHtml(a.method)}</p></div>
      ${a.key_findings && a.key_findings.length ? `<div class="full"><h4>Key findings</h4><ul>${a.key_findings.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}</ul></div>` : ""}
      <div><h4>Limitations</h4><p>${escapeHtml(a.limitations)}</p></div>
      ${a.relevance ? `<div><h4>Relevance</h4><p>${escapeHtml(a.relevance)}</p></div>` : ""}
    </div>` : "";
  return `
    <article class="paper-card">
      <header>
        <span class="paper-num">${uploaded ? "PDF" : `[${p.number}]`}</span>
        <div>
          <h3>${p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noopener">${escapeHtml(p.title)}</a>` : escapeHtml(p.title)}
            ${uploaded ? '<span class="tag">Your upload</span>' : ""}</h3>
          ${uploaded ? "" : `<p class="authors">${escapeHtml(authorsShort(p.authors))}${p.year ? ` · ${p.year}` : ""} · arXiv:${escapeHtml(p.id)}</p>`}
          ${p.pdf_url || p.url ? `<div class="links">
            ${p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noopener">arXiv page</a>` : ""}
            ${p.pdf_url ? `<a href="${escapeHtml(p.pdf_url)}" target="_blank" rel="noopener">PDF</a>` : ""}
          </div>` : ""}
        </div>
      </header>
      ${analysis}
      ${p.abstract && !uploaded ? `<details class="abstract-toggle"><summary>Abstract</summary><p>${escapeHtml(p.abstract)}</p></details>` : ""}
    </article>`;
}

function selectTab(name, { push = true } = {}) {
  if (!["report", "papers", "ask"].includes(name)) name = "report";
  $$(".tab").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.tab === name)));
  for (const id of ["report", "papers", "ask"]) $(`#tab-${id}`).hidden = id !== name;
  if (push && state.job) {
    const url = `/?review=${encodeURIComponent(state.job.id)}${name === "report" ? "" : `&tab=${name}`}`;
    history.replaceState({}, "", url);
  }
  if (name === "ask") $("#question").focus();
}

// ---------------------------------------------------------------- chat

function chatKey(id) { return `docupilot.chat.${id}`; }

function loadChat(id) {
  try { state.chat = JSON.parse(localStorage.getItem(chatKey(id))) || []; } catch { state.chat = []; }
}

function saveChat() {
  if (!state.job) return;
  try { localStorage.setItem(chatKey(state.job.id), JSON.stringify(state.chat.slice(-60))); } catch { /* full */ }
}

function renderChat() {
  const log = $("#chatLog");
  const cites = state.job ? citationIndex(state.job) : new Map();
  if (!state.chat.length && !state.asking) {
    log.innerHTML = `<div class="chat-empty"><h3>Consult the papers</h3>
      <p>Questions are answered from the full text of the papers in this review, with page-level citations.
      Follow-up questions keep the context of the conversation.</p></div>`;
  } else {
    let n = 0;
    log.innerHTML = state.chat.map((m) => {
      if (m.role === "user") {
        n += 1;
        return `<div class="qa-q"><span class="qa-label">Q${n}</span><p>${escapeHtml(m.text)}</p></div>`;
      }
      if (m.role === "system") return `<div class="qa-note">${escapeHtml(m.text)}</div>`;
      if (m.role === "error") return `<div class="qa-note error">${escapeHtml(m.text)}</div>`;
      const sources = (m.sources || []).map((s) => {
        const p = cites.get(s.cite_key);
        const label = p && p.number ? `[${p.number}]` : "[PDF]";
        const title = s.url
          ? `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(s.title)}</a>`
          : escapeHtml(s.title);
        return `<li title="${escapeHtml(s.snippet)}"><span class="src-num">${label}</span>
          <span>${title}${s.page ? `, p. ${s.page}` : ""}</span></li>`;
      }).join("");
      const scope = m.grounded === false
        ? `<p class="qa-scope">Not answered from the papers in this review.</p>` : "";
      return `<div class="qa-a"><span class="qa-label">Answer</span><div class="qa-body">
        ${scope}${renderBlocks(m.text, cites)}
        ${sources ? `<div class="qa-sources"><h4>Sources consulted</h4><ol>${sources}</ol></div>` : ""}</div></div>`;
    }).join("");
    if (state.asking) {
      log.insertAdjacentHTML("beforeend",
        `<div class="qa-a"><span class="qa-label">Answer</span><div class="qa-body"><span class="typing">Consulting the papers<i></i><i></i><i></i></span></div></div>`);
    }
  }
  const asked = new Set(state.chat.filter((m) => m.role === "user").map((m) => m.text));
  const suggestions = SUGGESTED_QUESTIONS.filter((q) => !asked.has(q)).slice(0, state.chat.length ? 2 : 4);
  $("#suggestions").innerHTML = suggestions.length
    ? `<span class="suggest-label">Suggested</span>` +
      suggestions.map((q) => `<button type="button" class="suggest">${escapeHtml(q)}</button>`).join("")
    : "";
  $$("#suggestions .suggest").forEach((c) => c.addEventListener("click", () => ask(c.textContent)));
  $("#askBtn").disabled = state.asking;
}

async function ask(question) {
  question = question.trim();
  if (!question || state.asking || !state.job) return;
  const history = state.chat
    .filter((m) => m.role === "user" || m.role === "bot")
    .slice(-6)
    .map((m) => ({ role: m.role === "bot" ? "assistant" : "user", text: m.text.slice(0, 4000) }));
  state.chat.push({ role: "user", text: question });
  state.asking = true;
  $("#question").value = "";
  autosize($("#question"));
  renderChat();
  scrollChat();
  try {
    const res = await api(`/api/jobs/${state.job.id}/ask`, { method: "POST", body: JSON.stringify({ question, history }) });
    state.chat.push({ role: "bot", text: res.answer, sources: res.sources, grounded: res.grounded });
  } catch (err) {
    state.chat.push({ role: "error", text: err.message });
  } finally {
    state.asking = false;
    saveChat();
    renderChat();
    scrollChat();
  }
}

function scrollChat() {
  const last = $("#chatLog").lastElementChild;
  if (last) last.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function uploadPdf(file) {
  if (!file || !state.job) return;
  if (file.size > 25 * 1024 * 1024) { toast("PDFs up to 25 MB are supported.", "error"); return; }
  const form = new FormData();
  form.append("file", file);
  toast(`Reading ${file.name}…`);
  try {
    const res = await api(`/api/jobs/${state.job.id}/documents`, { method: "POST", body: form });
    state.chat.push({ role: "system", text: `Added “${res.document.title}” (${res.chunks} passages) to the knowledge base` });
    saveChat();
    state.job = await api(`/api/jobs/${state.job.id}`);
    $("#paperList").innerHTML = state.job.papers.map((p) => paperCard(p)).join("") +
      state.job.documents.map((d) => paperCard(d, true)).join("");
    renderChat();
    toast("PDF added. You can ask about it now.");
  } catch (err) {
    toast(err.message, "error");
  }
}

function autosize(el) {
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

function initResult() {
  $$(".tab").forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
  const q = $("#question");
  q.addEventListener("input", () => autosize(q));
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(q.value); }
  });
  $("#askForm").addEventListener("submit", (e) => { e.preventDefault(); ask(q.value); });
  $("#uploadInput").addEventListener("change", (e) => { uploadPdf(e.target.files[0]); e.target.value = ""; });
  // Citation links inside the report jump to the reference; elsewhere, open the Report tab first.
  document.addEventListener("click", (e) => {
    const cite = e.target.closest("a.cite");
    if (cite && cite.getAttribute("href").startsWith("#ref-") && $("#tab-report").hidden) {
      selectTab("report");
    }
  });
}

// ---------------------------------------------------------------- history menu

function initHistory() {
  const btn = $("#historyBtn");
  const menu = $("#historyMenu");
  const close = () => { menu.hidden = true; btn.setAttribute("aria-expanded", "false"); };
  btn.addEventListener("click", async (e) => {
    e.stopPropagation();
    if (!menu.hidden) { close(); return; }
    menu.hidden = false;
    btn.setAttribute("aria-expanded", "true");
    menu.innerHTML = '<div class="empty">Loading…</div>';
    try {
      const jobs = await api("/api/jobs");
      menu.innerHTML = jobs.length ? jobs.map((j) => `
        <a class="item" href="/?review=${j.id}" data-review="${j.id}">
          <span>${escapeHtml(j.topic)}</span>
          <small><span class="status-dot ${j.status}"></span>${{ done: "Ready", error: "Failed", running: "In progress", queued: "Starting" }[j.status] || j.status}
            · ${timeAgo(j.created)}${j.papers ? ` · ${j.papers} papers` : ""}</small>
        </a>`).join("") : '<div class="empty">No reviews yet. Start one above.</div>';
    } catch {
      menu.innerHTML = '<div class="empty">Couldn\'t load recent reviews.</div>';
    }
  });
  menu.addEventListener("click", (e) => {
    const item = e.target.closest("[data-review]");
    if (item) { e.preventDefault(); close(); navigate(item.dataset.review); }
  });
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) close(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
}

// ---------------------------------------------------------------- boot

async function boot() {
  try {
    state.config = await api("/api/config");
  } catch {
    document.body.innerHTML = '<p style="padding:40px;text-align:center">DocuPilot server is not reachable.</p>';
    return;
  }
  initHome();
  initResult();
  initHistory();
  $$("[data-home]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); navigate(null); }));
  window.addEventListener("popstate", route);
  route();
}

boot();
