import { el } from "./dom.js";

/**
 * Render the small part of Markdown that models use in short answers: paragraphs, lists, tables, bold.
 * `cite(n)` returns a click handler for citation [n], or nothing if there is no such passage.
 */
export function renderAnswer(target, text, cite) {
  const blocks = [];
  let list = null;
  let table = null;
  for (const line of text.split("\n")) {
    if (/^\s*\|/.test(line)) {
      list = null;
      if (/^[\s|:-]+$/.test(line)) continue; // the rule under the header
      const cells = line.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      if (!table) blocks.push(el("div", { className: "table" }, (table = el("table"))));
      table.append(el("tr", {}, ...cells.map((c) =>
        el(table.rows.length ? "td" : "th", { className: /^[$€£(–—-]*\d/.test(c) ? "number" : "" }, ...inline(c, cite)))));
      continue;
    }
    table = null;
    const item = line.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)/);
    if (item) {
      const tag = item[1] ? "ol" : "ul";
      if (list?.localName !== tag) blocks.push((list = el(tag)));
      list.append(el("li", {}, ...inline(item[2], cite)));
    } else if (line.trim()) {
      list = null;
      blocks.push(el("p", {}, ...inline(line.replace(/^#+\s*/, ""), cite)));
    }
  }
  target.replaceChildren(...blocks);
}

const CITED = /(\S*\s*)\[(\d+(?:, \d+)*)\]([.,;:)]*)/; // the word before, the numbers, the punctuation after

function inline(text, cite) {
  const nodes = [];
  // "[1], [2]" and "[1][2]" are one group.
  text = text.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, n) => `[${n.replace(/\s*,\s*/g, ", ")}]`).replace(/(\d)\]\s*,?\s*\[(?=\d)/g, "$1, ");
  for (const [n, part] of text.split(/\*\*([^*]+)\*\*/).entries()) {
    if (n % 2) {
      nodes.push(el("strong", {}, ...inline(part, cite)));
      continue;
    }
    let rest = part;
    for (let m; (m = rest.match(CITED)); rest = rest.slice(m.index + m[0].length)) {
      const chips = m[2].split(", ").flatMap((marker) => {
        const onclick = cite(Number(marker));
        return onclick ? [el("button", { className: "cite", dataset: { marker }, ariaLabel: `Source ${marker}`, onclick }, marker)] : [];
      });
      // The number stays on the line of the word it supports.
      nodes.push(rest.slice(0, m.index), el("span", { className: chips.length < 5 ? "cited short" : "cited" }, m[1].trimEnd(), ...chips, m[3]));
    }
    nodes.push(rest);
  }
  return nodes;
}
