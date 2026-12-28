import { el, plural, svg } from "./dom.js";
import { relationLabel } from "./relations.js";

const FOUND_BY = { text: "by its words", vector: "by its meaning", graph: "through the graph", tree: "from the contents" };

/**
 * The route from the question to the pages, in three columns: names in the question, facts the graph
 * holds about them, passages that were read. Lines are real edges of the property graph.
 */
export function evidenceMap(evidence, cited, openPassage, showEntity) {
  const nodes = new Map(); // key -> element
  const edges = []; // [from key, to key, "mention" for a direct mention]

  const passages = [...evidence.passages].sort((a, b) =>
    (cited.get(a.passage_id) ?? 99) - (cited.get(b.passage_id) ?? 99));
  const shown = new Set(passages.map((p) => p.passage_id));

  // Facts that lead to a cited passage come first; one line per fact, however often it is stated.
  const facts = [...Map.groupBy(evidence.relations, (r) => `${r.source_id} ${r.relation} ${r.target_id}`).values()]
    .sort((a, b) => citedFirst(a) - citedFirst(b))
    .filter((group, n) => n < (citedFirst(group) < 99 ? 7 : 4));
  const seeds = new Set(evidence.entities.map((e) => e.entity_id));

  for (const e of evidence.entities) {
    add(`e${e.entity_id}`, el("button", { className: "node", title: "Show everything about it", onclick: () => showEntity(e.entity_id) },
      el("span", {}, e.name), el("small", {}, `in ${plural(e.mentions, "passage")}`)));
  }
  facts.forEach((group, n) => {
    const [r] = group;
    add(`f${n}`, el("button", {
      className: "node", title: "Open the passage that says so",
      onclick: () => openPassage(passages.find((p) => p.passage_id === r.evidence_id), cited.get(r.evidence_id) ?? null),
    }, el("small", { className: "relation" }, relationLabel(r.relation, seeds.has(r.source_id)).toLowerCase()),
      el("span", {}, seeds.has(r.source_id) ? r.target_name : r.source_name)));
    for (const id of [r.source_id, r.target_id]) if (seeds.has(id)) edges.push([`e${id}`, `f${n}`]);
    for (const { evidence_id } of group) if (shown.has(evidence_id)) edges.push([`f${n}`, `p${evidence_id}`]);
  });
  for (const p of passages) {
    const marker = cited.get(p.passage_id) ?? null;
    add(`p${p.passage_id}`, el("button", {
      className: marker === null ? "node passage minor" : "node passage", title: `Found ${p.found_by.map((c) => FOUND_BY[c]).join(" and ") || "by fusion"}`,
      onclick: () => openPassage(p, marker),
    }, el("span", {}, `Page ${p.page}`), el("small", {}, p.heading.split(" > ").at(-1)),
      marker === null ? "" : el("span", { className: "cite" }, String(marker))));
  }
  const viaFact = new Set(edges.map(([a, b]) => `${a} ${b}`));
  for (const m of evidence.mentions) {
    const reachable = edges.some(([a, f]) => a === `e${m.entity_id}` && viaFact.has(`${f} p${m.passage_id}`));
    if (!reachable) edges.push([`e${m.entity_id}`, `p${m.passage_id}`, "mention"]);
  }

  const lines = svg("svg", { "aria-hidden": "true" });
  const column = (title, prefix) =>
    el("div", { className: "column" }, el("h3", {}, title), ...[...nodes].filter(([k]) => k.startsWith(prefix)).map(([, n]) => n));
  const map = el("div", { className: "map" }, lines,
    column(seeds.size ? "Named in the question" : "No known names in the question", "e"),
    column(facts.length ? "Facts in the graph" : "", "f"), column("Passages read", "p"));

  const paths = edges.map(([from, to, kind = ""]) => {
    const isCited = to.startsWith("p") && cited.has(Number(to.slice(1)));
    const path = svg("path", { class: isCited ? `${kind} cited` : kind });
    lines.append(path);
    return { from, to, path };
  });
  new ResizeObserver(draw).observe(map);

  for (const [key, node] of nodes) {
    node.onmouseenter = node.onfocus = () => trace(key);
    node.onmouseleave = node.onblur = () => trace(null);
  }
  return map;

  function add(key, node) { nodes.set(key, node); }
  function citedFirst(group) { return Math.min(...group.map((r) => cited.get(r.evidence_id) ?? 99)); }

  function draw() {
    const origin = map.getBoundingClientRect();
    if (!origin.width) return;
    for (const { from, to, path } of paths) {
      const a = nodes.get(from).getBoundingClientRect();
      const b = nodes.get(to).getBoundingClientRect();
      const [x0, y0] = [a.right - origin.left, a.top + a.height / 2 - origin.top];
      const [x1, y1] = [b.left - origin.left, b.top + b.height / 2 - origin.top];
      const bend = Math.min(48, (x1 - x0) / 2);
      path.setAttribute("d", `M${x0} ${y0}C${x0 + bend} ${y0} ${x1 - bend} ${y1} ${x1} ${y1}`);
    }
  }

  /** Light up everything upstream and downstream of one node. */
  function trace(key) {
    map.classList.toggle("tracing", key !== null);
    const on = new Set(key === null ? [] : [key]);
    for (const [near, far] of [["from", "to"], ["to", "from"]]) {
      const front = [key];
      while (front.length) {
        const at = front.pop();
        for (const edge of paths) if (edge[near] === at && !on.has(edge)) { on.add(edge); on.add(edge[far]); front.push(edge[far]); }
      }
    }
    for (const edge of paths) edge.path.classList.toggle("on", on.has(edge));
    for (const [k, node] of nodes) node.classList.toggle("on", on.has(k));
  }
}
