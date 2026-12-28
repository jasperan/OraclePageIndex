import { el } from "./dom.js";

const $ = (id) => document.getElementById(id);
const image = $("sheet-image");

/** The page viewer. Boxes are fractions of the page, so they fit whatever size the image has. */
export const reader = {
  documents: [],
  doc: null,
  page: 1,
  zoom: 1,
  onchange: () => {},

  /** "page 43 (printed 40)": the page of the file, and the number on the paper where the two differ. */
  pageName(docId, page) {
    const printed = this.documents.find((d) => d.doc_id === docId)?.page_labels[page - 1];
    return `page ${page}` + (printed && printed !== String(page) ? ` (printed ${printed})` : "");
  },

  open(docId, page, { boxes = [], marker = null, section = null, passage = null } = {}) {
    this.doc = this.documents.find((d) => d.doc_id === docId);
    if (!this.doc) return;
    this.page = Math.min(Math.max(1, page), this.doc.page_count);

    // Images are cached; ids start over after a reset, the time of indexing does not.
    const src = `/api/documents/${docId}/pages/${this.page}.png?width=${this.zoom > 1 ? 2400 : 1400}&indexed=${encodeURIComponent(this.doc.created_at)}`;
    this.shown = { boxes, marker, section, passage };
    const show = () => mark(boxes, marker);
    $("marks").replaceChildren();
    if (image.getAttribute("src") === src && image.complete) show();
    else {
      image.onload = show;
      image.src = src;
      image.alt = `Page ${this.page} of ${this.doc.title}`;
      $("sheet-scroll").scrollTop = 0;
    }

    $("reader-title").textContent = this.doc.title;
    $("page").value = this.page;
    const printed = this.doc.page_labels[this.page - 1];
    $("page-count").textContent = `of ${this.doc.page_count}` + (printed && printed !== String(this.page) ? `, printed ${printed}` : "");
    $("previous").disabled = this.page === 1;
    $("next").disabled = this.page === this.doc.page_count;
    history.replaceState(null, "", `#${docId}/${this.page}`);
    // Every answer has its own [1], so the number alone does not say which citation is open.
    for (const c of document.querySelectorAll(".turn .cite")) {
      c.classList.toggle("on", passage !== null && c.closest(".turn").cited?.get(Number(c.dataset.marker)) === passage);
    }
    this.onchange(docId, this.page, section);
  },

  setZoom(zoom) {
    this.zoom = Math.min(3, Math.max(1, zoom));
    $("sheet").style.setProperty("--zoom", this.zoom);
    $("zoom-out").disabled = this.zoom === 1;
    $("zoom-in").disabled = this.zoom === 3;
  },

  turn(by) {
    const page = this.page + by;
    if (this.doc && page >= 1 && page <= this.doc.page_count) this.open(this.doc.doc_id, page);
  },

  openFromAddress() {
    const m = location.hash.match(/^#(\d+)\/(\d+)$/);
    if (!m || !this.documents.some((d) => d.doc_id === Number(m[1]))) return false;
    this.open(Number(m[1]), Number(m[2]));
    return true;
  },
};

function mark(boxes, marker) {
  const marks = boxes.map(([x0, y0, x1, y1]) => {
    const box = el("div", { className: "mark" });
    Object.assign(box.style, { left: pct(x0 - 0.006), top: pct(y0 - 0.003), width: pct(x1 - x0 + 0.012), height: pct(y1 - y0 + 0.006) });
    return box;
  });
  if (marks.length && marker !== null) {
    const number = el("span", { className: "cite mark-number" }, String(marker));
    Object.assign(number.style, { left: pct(boxes[0][0] - 0.006), top: pct(boxes[0][1]) });
    marks.push(number);
  }
  $("marks").replaceChildren(...marks);
  if (marks.length) {
    const scroll = $("sheet-scroll");
    const top = boxes[0][1] * image.clientHeight;
    const away = top < scroll.scrollTop || top > scroll.scrollTop + scroll.clientHeight * 0.7;
    if (away || reader.zoom > 1) {
      scroll.scrollTo({
        top: Math.max(0, top - scroll.clientHeight * 0.25), left: Math.max(0, boxes[0][0] * image.clientWidth - 16), behavior: "smooth",
      });
    }
  }
}

const pct = (v) => `${v * 100}%`;

$("previous").onclick = () => reader.turn(-1);
$("next").onclick = () => reader.turn(1);
for (const [id, by] of [["zoom-out", -0.5], ["zoom-in", 0.5]]) {
  $(id).onclick = () => {
    reader.setZoom(reader.zoom + by);
    if (reader.doc) reader.open(reader.doc.doc_id, reader.page, reader.shown);
  };
}
$("page").onchange = (e) => reader.doc && reader.open(reader.doc.doc_id, Number.parseInt(e.target.value, 10) || reader.page);
$("page").onfocus = (e) => e.target.select();
$("sheet-scroll").onkeydown = (e) => {
  if (e.key === "ArrowLeft") reader.turn(-1);
  if (e.key === "ArrowRight") reader.turn(1);
};
