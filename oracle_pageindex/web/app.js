import { el, icon, plural } from "./dom.js";
import { renderAnswer } from "./markdown.js";
import { evidenceMap } from "./map.js";
import { relationLabel } from "./relations.js";
import { reader } from "./reader.js";

const $ = (id) => document.getElementById(id);

const state = { documents: [], sessionId: null, running: null }; // running: aborts the question being answered
const overlay = matchMedia("(max-width: 1180px)"); // the page viewer covers the conversation

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail ?? response.statusText);
  return response.json();
}

let failed = null;

/** Wrap an action so that a failure is shown, with a way to try again, instead of leaving a blank. */
const attempt = (action) => async (...args) => {
  try {
    await action(...args);
    if (failed === action) $("problem").hidden = true;
  } catch (e) {
    failed = action;
    $("problem").replaceChildren(`${e.message}. `, el("button", { onclick: () => attempt(action)(...args) }, "Try again"));
    $("problem").hidden = false;
  }
};

function remember(sessionId) {
  state.sessionId = sessionId;
  $("new-conversation").hidden = !sessionId;
  history.replaceState(null, "", `${location.pathname}${sessionId ? `?conversation=${sessionId}` : ""}${location.hash}`);
}

// -- library ------------------------------------------------------------------------------------

async function loadLibrary() {
  const { documents, stats, model } = await get("/api/library");
  state.documents = documents;
  document.body.classList.toggle("empty", !documents.length);
  reader.documents = documents;
  $("documents").replaceChildren(
    ...documents.map((d) =>
      el("button", { dataset: { doc: d.doc_id }, title: d.description, onclick: () => reader.open(d.doc_id, 1) },
        d.title, el("small", {}, String(d.page_count)))),
  );
  $("stats").textContent =
    `${plural(stats.passages, "passage")}, ${plural(stats.entities, "entity", "entities")}, ` +
    `${plural(stats.relations, "relation")}. Answers by ${model}.`;
}

let outlineOf = null;

async function showOutline(docId) {
  if (outlineOf === docId) return;
  outlineOf = docId;
  const sections = await get(`/api/documents/${docId}/outline`);
  if (outlineOf !== docId) return;

  const children = new Map();
  for (const s of sections) children.set(s.parent_id, [...(children.get(s.parent_id) ?? []), s]);
  const rows = new Map();
  const isOpen = new Set(sections.filter((s) => s.depth < 1).map((s) => s.section_id));

  function row(s) {
    const kids = children.get(s.section_id) ?? [];
    const fold = kids.length
      ? el("button", { className: "fold", ariaLabel: `Show parts of ${s.title}`, onclick: () => toggle(s.section_id) }, icon("M6 3.5 10.5 8 6 12.5"))
      : el("span", { className: "fold" });
    const open = el("button", { className: "open", title: s.title, onclick: () => reader.open(docId, s.start_page, { section: s.section_id }) },
      el("span", {}, s.title), el("small", {}, String(s.start_page)));
    const node = el("div", {}, fold, open);
    fold.style.setProperty("--depth", Math.min(s.depth, 5));
    rows.set(s.section_id, { node, fold, section: s });
    return node;
  }
  function refresh() {
    const visible = new Set();
    for (const s of sections) {
      const shown = s.parent_id === null || (visible.has(s.parent_id) && isOpen.has(s.parent_id));
      if (shown) visible.add(s.section_id);
      const { node, fold } = rows.get(s.section_id);
      node.hidden = !shown;
      if (fold.tagName === "BUTTON") fold.setAttribute("aria-expanded", isOpen.has(s.section_id));
    }
  }
  function toggle(id) {
    isOpen.has(id) ? isOpen.delete(id) : isOpen.add(id);
    refresh();
  }
  const unread = state.documents.find((d) => d.doc_id === docId).unread_pages;
  $("outline").replaceChildren(...sections.map(row), unread.length ? el("p", {},
    `No text could be read on ${unread.length > 1 ? "pages" : "page"} ${unread.slice(0, 12).join(", ")}${unread.length > 12 ? " and others" : ""}.`) : "");
  $("outline").locate = (page, section) => {
    // Without a passage to go by, show the first section that starts on the page, or the one that runs across it.
    const here = rows.get(section)?.section ?? sections.find((s) => s.start_page === page) ??
      sections.filter((s) => s.start_page < page && s.end_page >= page).at(-1);
    for (const { node } of rows.values()) node.classList.remove("here");
    if (!here) return;
    for (let id = here.parent_id; id !== null; id = rows.get(id).section.parent_id) isOpen.add(id);
    refresh();
    const { node } = rows.get(here.section_id);
    node.classList.add("here");
    node.scrollIntoView({ block: "nearest" });
  };
  refresh();
}

reader.onchange = attempt(async (docId, page, section) => {
  for (const b of $("documents").children) b.ariaCurrent = String(Number(b.dataset.doc) === docId);
  await showOutline(docId);
  $("outline").locate?.(page, section);
});

// -- asking -------------------------------------------------------------------------------------

function welcome() {
  const box = el("div", { className: "welcome" });
  if (!state.documents.length) {
    box.append(
      el("h2", {}, "The library is empty"),
      el("p", {}, "Add a PDF from the command line, then reload this page:"),
      el("p", {}, el("code", {}, "oracle-pageindex index report.pdf")),
    );
  } else {
    const pages = state.documents.reduce((n, d) => n + d.page_count, 0);
    const questions = suggestions();
    box.append(
      el("h2", {}, `Ask ${plural(state.documents.length, "document")}, ${pages.toLocaleString("en")} pages`),
      el("p", {}, "The numbers in an answer are its sources. Select one to see the passage highlighted on the original page."),
      el("ul", {}, ...questions.map((q) => el("li", {}, el("button", { onclick: () => ask(q) }, q)))),
    );
  }
  $("conversation").replaceChildren(box);
}

function suggestions() {
  const documents = state.documents.filter((d) => d.questions.length);
  // One document: its three questions. Several: one from each, newest first.
  const questions = documents.length > 1 ? documents.reverse().map((d, n) => d.questions[n % d.questions.length]) : documents[0]?.questions ?? [];
  const [older, newer] = state.documents.filter((d) => d.doc_group).slice(-2);
  if (newer && older.doc_group === newer.doc_group) questions.unshift(`What changed between ${older.title} and ${newer.title}?`);
  return questions.slice(0, 4);
}

async function ask(question) {
  if (state.running || !question.trim()) return;
  const running = (state.running = new AbortController());
  $("send").textContent = "Stop";
  if (!state.sessionId) $("conversation").replaceChildren();
  $("new-conversation").hidden = false;

  const status = el("p", { className: "status" }, "Planning the search");
  const answer = el("div", { className: "answer" });
  const turn = el("article", { className: "turn" }, el("h2", {}, question), status, answer);
  $("conversation").append(turn);
  turn.scrollIntoView({ block: "start" });

  let evidence = null;
  let text = "";
  let cited = []; // cited[0] is the rank of the passage that the answer calls [1]
  const cite = (marker) => {
    const passage = evidence?.passages[cited[marker - 1] - 1];
    return passage && (() => openPassage(passage, marker));
  };
  try {
    for await (const event of post("/api/ask", { question, session_id: state.sessionId }, running.signal)) {
      if (event.kind === "plan") {
        status.textContent = `Looking for ${event.searches.map((s) => s.query).join("; ")}`;
      } else if (event.kind === "evidence") {
        evidence = event;
        status.textContent = `Reading ${plural(event.passages.length, "passage")}`;
      } else if (event.kind === "token") {
        text += event.text;
        cited = event.cited;
        status.hidden = true;
        renderAnswer(answer, text, cite);
      } else if (event.kind === "answer") {
        remember(event.session_id);
        status.hidden = true;
        $("announce").textContent = `Answer ready, ${plural(event.citations.length, "source")}`;
        renderAnswer(answer, event.text, cite);
        finish(turn, event, evidence);
      } else if (event.kind === "error") {
        throw new Error(event.message);
      }
    }
  } catch (e) {
    if (!turn.isConnected) return; // a new conversation was started meanwhile
    const again = el("button", { onclick: () => { turn.remove(); ask(question); } }, "Ask again");
    status.hidden = false;
    status.classList.toggle("failed", !running.signal.aborted);
    status.replaceChildren(running.signal.aborted ? "Stopped. " : `${e.message}. `, again);
  } finally {
    if (state.running === running) {
      state.running = null;
      $("send").textContent = "Ask";
    }
  }
}

/** Show a conversation that is stored in the database. */
async function resume(sessionId) {
  const turns = await get(`/api/conversations/${encodeURIComponent(sessionId)}`);
  $("conversation").replaceChildren(...turns.map((t) => {
    const answer = el("div", { className: "answer" });
    const cited = new Map(t.citations.map((c) => [c.marker, c]));
    renderAnswer(answer, t.text, (n) => cited.has(n) && (() => openPassage(cited.get(n), n)));
    const turn = el("article", { className: "turn" }, el("h2", {}, t.question), answer);
    finish(turn, t, null);
    return turn;
  }));
  remember(sessionId);
}

function finish(turn, answer, evidence) {
  turn.cited = new Map(answer.citations.map((c) => [c.marker, c.passage_id]));
  if (answer.uncited?.length) {
    turn.append(el("p", { className: "unverified" }, `Stated without a source: “${answer.uncited.join("” “")}”`));
  }
  if (answer.unverified?.length) {
    turn.append(el("p", { className: "unverified" },
      `Not printed in the cited passages: ${answer.unverified.join(", ")}. The model may have calculated ` +
      `${answer.unverified.length > 1 ? "them" : "it"}, so check before use.`));
  }
  if (answer.citations.length) {
    turn.append(el("ul", { className: "sources" }, ...answer.citations.map((c) =>
      el("li", {}, el("button", { onclick: () => openPassage(c, c.marker) },
        el("span", { className: "cite", dataset: { marker: c.marker } }, String(c.marker)),
        el("div", {}, el("span", { className: "where" }, `${c.doc_title}, ${reader.pageName(c.doc_id, c.page)}`),
          el("div", { className: "path" }, c.heading.split(" > ").slice(-2).join(" › "))))))));
    openPassage(answer.citations[0], answer.citations[0].marker, false);
  }
  if (evidence?.passages.length) {
    const cited = new Map(answer.citations.map((c) => [c.passage_id, c.marker]));
    const map = el("details", { className: "working", open: true }, el("summary", {}, "How the evidence was found"));
    turn.append(map);
    map.append(evidenceMap(evidence, cited, openPassage, showEntity));
    turn.append(el("details", { className: "working" },
      el("summary", {}, `${plural(evidence.queries.length, "query", "queries")} ran in Oracle, ` +
        `${Math.round(evidence.queries.reduce((ms, q) => ms + q.ms, 0))} ms`),
      ...evidence.queries.map(queryView)));
  }
}

function queryView(q) {
  const pre = el("pre");
  const words = /\b(SELECT|FROM|WHERE|MATCH|GRAPH_TABLE|COLUMNS|GROUP BY|ORDER BY|FETCH FIRST|ROWS ONLY|PARTITION BY|LEFT JOIN|JOIN|CONTAINS|SCORE|JSON_TABLE|IS SOURCE OF|IS|IN|AND|OR|ON|AS|CASE|WHEN|THEN|ELSE|END|SUM|LN|COUNT|MIN|OVER|DESC|NULLS LAST)\b/g;
  let at = 0;
  for (const m of q.sql.matchAll(words)) {
    pre.append(q.sql.slice(at, m.index), el("b", {}, m[0]));
    at = m.index + m[0].length;
  }
  pre.append(q.sql.slice(at));
  const binds = Object.entries(q.binds).map(([k, v]) => `:${k} = ${typeof v === "string" ? `'${v}'` : v}`).join("  ");
  return el("div", { className: "query" },
    el("header", {}, q.purpose, el("span", {}, `${plural(q.rows, "row")}, ${q.ms} ms`)),
    pre, binds ? el("p", { className: "binds" }, binds) : "");
}

async function* post(path, body, signal) {
  const response = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  }).catch(() => { throw new Error("The server cannot be reached. Check that oracle-pageindex serve is still running"); });
  if (!response.ok) throw new Error(`The server answered ${response.status}`);
  const lines = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { done, value } = await lines.read();
    if (done) return;
    buffer += value;
    const parts = buffer.split("\n");
    buffer = parts.pop();
    for (const line of parts) if (line) yield JSON.parse(line);
  }
}

function openPassage(passage, marker = null, reveal = true) {
  reader.open(passage.doc_id, passage.page, { boxes: passage.boxes, marker, section: passage.section_id, passage: passage.passage_id });
  if (reveal && overlay.matches && !document.body.classList.contains("reading")) {
    if (reader.zoom === 1 && innerWidth <= 720) reader.setZoom(2); // a whole page is too small to read on a phone
    beforeReading = document.activeElement;
    document.body.classList.add("reading");
    $("close-reader").focus();
  }
}

let beforeReading = null;

function closeReader() {
  document.body.classList.remove("reading");
  beforeReading?.focus();
  beforeReading = null;
}

// -- entities -----------------------------------------------------------------------------------

let entitySearch = 0;

const listEntities = attempt(async () => {
  const turn = ++entitySearch;
  const type = $("entity-type").value;
  const found = await get(`/api/entities?q=${encodeURIComponent($("entity-search").value)}${type && `&type=${type}`}`);
  if (turn !== entitySearch) return; // a newer keystroke is on its way
  $("entity").hidden = true;
  $("entity-list").hidden = false;
  const total = found[0]?.total ?? 0;
  $("entity-list").replaceChildren(
    found.length
      ? el("div", { className: "entity-row head" }, el("span", {}, found.length < total ? `${found.length} of ${total}, best connected first` : plural(total, "name")),
        el("span", {}, "Type"), el("span", { className: "count" }, "Relations"), el("span", { className: "count" }, "Mentions"))
      : el("p", { className: "status" }, "Nothing matches"),
    ...found.map((e) => el("button", { className: "entity-row", onclick: () => showEntity(e.entity_id) },
      el("span", {}, e.name), el("span", { className: "kind" }, e.type.toLowerCase()),
      el("span", { className: "count" }, e.relations.toLocaleString("en")),
      el("span", { className: "count" }, e.mentions.toLocaleString("en")))),
  );
});

const showEntity = attempt(async (id) => {
  selectTab("entities");
  const e = await get(`/api/entities/${id}`);
  const byDoc = Map.groupBy(e.pages, (p) => p.doc_id);
  const most = Math.max(...e.pages.map((p) => p.hits));
  const aliases = e.aliases.filter((a) => a !== e.name);

  // Every document gets a ribbon, so an edition that never mentions the name shows as an empty line.
  const ribbons = state.documents.map((d) => {
    const pages = byDoc.get(d.doc_id) ?? [];
    const ribbon = el("div", { className: "ribbon" }, ...pages.map((p) => {
      const tick = el("button", {
        title: `Page ${p.page}, ${plural(p.hits, "mention")}`, ariaLabel: `Page ${p.page}`,
        onclick: () => openEvidence(p.passage_id),
      });
      tick.style.left = `${((p.page - 1) / d.page_count) * 100}%`;
      tick.style.width = `${100 / d.page_count}%`;
      tick.style.height = `${20 + 80 * Math.sqrt(p.hits / most)}%`;
      return tick;
    }));
    return el("div", { className: "edition" }, el("span", { title: d.title }, d.title), ribbon,
      el("span", {}, String(pages.reduce((n, p) => n + p.hits, 0))));
  });

  const groups = Map.groupBy(e.relations, (r) => `${r.outgoing}${r.relation}`);
  const facts = [...groups.values()].flatMap((rows) => [
    el("dt", {}, relationLabel(rows[0].relation, rows[0].outgoing)),
    el("dd", {}, ...rows.slice(0, 24).map((r) =>
      el("button", { title: "Open the passage that says so", onclick: () => openEvidence(r.evidence_id) }, r.other_name))),
  ]);

  $("entity").replaceChildren(
    el("button", { className: "quiet", onclick: listEntities }, "All entities"),
    el("h2", {}, e.name),
    el("p", { className: "aliases" }, e.type.toLowerCase() + (aliases.length ? `, also written ${aliases.join(", ")}` : "")),
    el("h3", {}, "Where it is mentioned"), ...ribbons,
    ...(facts.length ? [el("h3", {}, "What the documents say about it"), el("dl", { className: "facts" }, ...facts)] : []),
  );
  $("entity-list").hidden = true;
  $("entity").hidden = false;
  $("entities").scrollTop = 0;
});

const openEvidence = attempt(async (passageId) => openPassage(await get(`/api/passages/${passageId}`)));

// -- wiring -------------------------------------------------------------------------------------

function selectTab(name) {
  for (const tab of ["ask", "entities"]) {
    $(tab).hidden = tab !== name;
    $(`tab-${tab}`).ariaSelected = String(tab === name);
    $(`tab-${tab}`).tabIndex = tab === name ? 0 : -1;
  }
  $("new-conversation").hidden = name !== "ask" || !state.sessionId;
}

$("tab-ask").onclick = () => selectTab("ask");
$("tab-entities").onclick = () => { selectTab("entities"); listEntities(); };
document.querySelector(".tabs").onkeydown = (e) => {
  if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
  const other = $("ask").hidden ? $("tab-ask") : $("tab-entities");
  other.click();
  other.focus();
};
$("entity-search").oninput = listEntities;
$("entity-type").onchange = listEntities;
$("new-conversation").onclick = () => {
  state.running?.abort();
  welcome();
  remember(null);
  $("question").focus();
};
$("close-reader").onclick = closeReader;
$("skip").onclick = () => { selectTab("ask"); $("question").focus(); };

const question = $("question");
const grow = () => { question.style.height = "auto"; question.style.height = `${question.scrollHeight}px`; };
question.oninput = grow;
question.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!state.running) $("composer").requestSubmit();
  }
};
$("composer").onsubmit = (e) => {
  e.preventDefault();
  if (state.running) return state.running.abort();
  const text = question.value;
  question.value = "";
  grow();
  ask(text);
};
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("reading")) closeReader();
  if (e.key === "/" && !e.target.closest("input, textarea")) {
    e.preventDefault();
    selectTab("ask");
    question.focus();
  }
});

try {
  await loadLibrary();
  welcome();
  reader.setZoom(1);
  const earlier = new URLSearchParams(location.search).get("conversation");
  if (earlier) await attempt(resume)(earlier);
  if (!reader.openFromAddress() && state.documents.length) reader.open(state.documents[0].doc_id, 1);
} catch (e) {
  $("conversation").replaceChildren(el("div", { className: "welcome" },
    el("h2", {}, "The library cannot be read"), el("p", {}, `${e.message}. Run oracle-pageindex doctor to find out why.`)));
}
