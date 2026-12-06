import { MULTI_COPY, Model, Vocab } from "./cladeformer.js";
import { BASE, showVersion } from "./version.js";
const EXAMPLE = `DYS393 13
DYS390 24
DYS19 14
DYS391 11
DYS385 11-14
DYS426 12
DYS388 12
DYS439 12
DYS389i 13
DYS392 13
DYS389ii 29
DYS458 17`;

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (p) => (p >= 0.9995 ? "100" : (p * 100).toFixed(1)) + " %";

let manifest = null;
let vocab = null;
let model = null;
let loading = null;
const fields = new Map(); // vocab name -> input or select
let tableResults = [];

// ---------------------------------------------------------------- model loading

function setStatus(text, kind = "") {
  const el = $("#status");
  el.textContent = text;
  el.className = "status " + kind;
  el.hidden = !text;
}

function clearEmpty() {
  $("#empty").hidden = true;
  // on narrow screens the prediction panel sits below the form
  if (matchMedia("(max-width: 960px)").matches) $(".output").scrollIntoView({ behavior: "smooth" });
}

async function ensureModel() {
  if (model) return model;
  if (!loading) {
    clearEmpty();
    $("#progress").hidden = false;
    loading = Model.load(BASE, manifest, (done, total) => {
      const f = Math.min(1, done / total);
      $("#progress-bar").style.width = (f * 100).toFixed(1) + "%";
      setStatus(`Downloading the model: ${(done / 1e6).toFixed(0)} of about ${(total / 1e6).toFixed(0)} MB`);
    }).then(
      (m) => {
        model = m;
        $("#progress").hidden = true;
        setStatus("");
        return m;
      },
      (err) => {
        loading = null;
        $("#progress").hidden = true;
        setStatus(`Could not load the model: ${err.message}`, "error");
        throw err;
      },
    );
  }
  return loading;
}

// ---------------------------------------------------------------- reading pasted text

const isValue = (t) => /^(\d+(\.\d+)?)([-/]\d+(\.\d+)?)*$/.test(t) || /^(null|n)$/i.test(t);
const splitRow = (line) => (line.includes("\t") ? line.split("\t").map((s) => s.trim()) : line.split(/[\s,;]+/).filter(Boolean));

// Accepts "NAME VALUE" or "NAME=VALUE" entries, a row of names over a row of values (as copied from
// FamilyTreeDNA), or values alone in FamilyTreeDNA order. Returns [[name, value], ...].
export function parseText(text) {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (!lines.length) return [];
  if (lines.length >= 2) {
    const head = splitRow(lines[0]);
    const vals = splitRow(lines[1]);
    const known = head.filter((h) => vocab.id(h) !== undefined).length;
    if (known >= 3 && known >= 0.6 * head.length && vals.filter(isValue).length >= 0.6 * head.length) {
      return head.map((h, i) => [h, vals[i] ?? ""]);
    }
  }
  const entries = /[=:]/.test(text) ? text.split(/[;\n]|,(?=\s*[A-Za-z])/) : lines;
  const pairs = [];
  for (const entry of entries) {
    const m = entry.match(/^\s*(.+?)\s*[=:\t]\s*(.+?)\s*$/) || entry.match(/^\s*(.*?[A-Za-z].*?)\s+(\d+(?:\.\d+)?(?:\s*[-/,]\s*\d+(?:\.\d+)?)*|null|n)\s*$/i);
    if (m) pairs.push([m[1], m[2].replace(/\s*,\s*/g, "-").replace(/\s+/g, "")]);
  }
  if (pairs.some(([n]) => vocab.id(n) !== undefined)) return pairs;
  const tokens = lines.flatMap((l) => l.split(/[\s,;]+/)).filter(Boolean);
  if (tokens.length >= 10 && tokens.every(isValue)) {
    const order = manifest.panels["Y-111"];
    return tokens.slice(0, order.length).map((t, i) => [order[i], t]);
  }
  return pairs;
}

// ---------------------------------------------------------------- marker form

function markerGroups() {
  const groups = [];
  const seen = new Set();
  let prev = [];
  for (const [panel, names] of Object.entries(manifest.panels)) {
    const fresh = names.filter((n) => !prev.includes(n));
    groups.push([panel, fresh]);
    fresh.forEach((n) => seen.add(n));
    prev = names;
  }
  const lab = [...new Set(Object.values(manifest.lab_panels).flat())].filter((n) => !seen.has(n));
  lab.forEach((n) => seen.add(n));
  if (lab.length) groups.push(["Yfiler and PowerPlex Y23", lab]);
  const rest = manifest.vocab.names.filter((n) => !seen.has(n));
  if (rest.length) groups.push(["Other markers", rest]);
  return groups;
}

function options(name) {
  const [lo, hi] = manifest.vocab.stats[name] || [5, 40];
  const out = ['<option value="">–</option>', '<option value="0">null</option>'];
  for (let a = Math.max(1, Math.floor(lo)); a <= Math.ceil(hi); a++) out.push(`<option>${a}</option>`);
  return out.join("");
}

function buildForm() {
  const host = $("#markers");
  host.innerHTML = "";
  markerGroups().forEach(([title, names], g) => {
    const det = document.createElement("details");
    det.open = g < 3;
    det.innerHTML = `<summary>${esc(title)} <span class="count" data-group="${g}"></span></summary><div class="grid"></div>`;
    const grid = det.querySelector(".grid");
    for (const name of names) {
      const label = document.createElement("label");
      const copies = MULTI_COPY[name];
      label.innerHTML = copies
        ? `<span>${esc(name)}</span><input type="text" inputmode="decimal" placeholder="${Array(copies).fill("…").join("-")}" autocomplete="off">`
        : `<span>${esc(name)}</span><select>${options(name)}</select>`;
      const input = label.lastElementChild;
      input.dataset.group = g;
      input.addEventListener("change", updateCounts);
      fields.set(name, input);
      grid.append(label);
    }
    host.append(det);
  });
  updateCounts();
}

function setField(input, value) {
  if (input.tagName === "SELECT" && value && ![...input.options].some((o) => o.value === value)) {
    input.add(new Option(value, value));
  }
  input.value = value;
}

function updateCounts() {
  const counts = new Map();
  let total = 0;
  for (const input of fields.values()) {
    if (input.value) {
      counts.set(input.dataset.group, (counts.get(input.dataset.group) || 0) + 1);
      total++;
    }
  }
  document.querySelectorAll(".count").forEach((el) => {
    const n = counts.get(el.dataset.group) || 0;
    el.textContent = n ? `${n} filled` : "";
    if (n) el.closest("details").open = true;
  });
  $("#filled").textContent = total ? `${total} markers filled` : "No markers yet";
}

function fillFromText() {
  const pairs = parseText($("#paste").value);
  const byName = new Map();
  const unknown = [];
  for (const [name, value] of pairs) {
    const id = vocab.id(name);
    if (id === undefined) {
      unknown.push(name);
      continue;
    }
    const key = vocab.name(id);
    const v = String(value).trim();
    if (!v) continue;
    byName.set(key, byName.has(key) && MULTI_COPY[key] ? `${byName.get(key)}-${v}` : v);
  }
  for (const input of fields.values()) input.value = "";
  for (const [name, v] of byName) setField(fields.get(name), v);
  updateCounts();
  $("#paste-note").textContent = unknown.length ? `Not recognised: ${unknown.join(", ")}` : "";
  return byName.size;
}

function formMarkers() {
  return [...fields].filter(([, input]) => input.value).map(([name, input]) => [name, input.value]);
}

// ---------------------------------------------------------------- results

function summaryHTML(r) {
  const path = r.path.slice(-8);
  const more = r.path.length > path.length;
  return `
    <div class="call">
      <div class="hg">${esc(r.haplogroup)}</div>
      <div class="meta">probability ${pct(r.probability)} · threshold ${r.threshold} · ${esc(r.panel)} · ${r.n_loci} markers</div>
    </div>
    ${r.alerts.map((a) => `<p class="alert">${esc(a)}</p>`).join("")}
    <dl class="facts">
      <dt>Path</dt>
      <dd>${more ? '<button class="link" data-full>…</button> › ' : ""}${path.map((s) => `${esc(s.clade)} <small>${pct(s.p)}</small>`).join(" › ")}</dd>
      ${r.children.length ? `<dt>Next branches</dt><dd>${r.children.map((c) => `${esc(c.clade)} <small>${pct(c.p_given_call)}</small>`).join(", ")}</dd>` : ""}
      ${r.ignored_loci.length ? `<dt>Ignored</dt><dd>${r.ignored_loci.map(esc).join(", ")}</dd>` : ""}
    </dl>`;
}

function showDetail(host, r) {
  host.innerHTML =
    summaryHTML(r) +
    `<h3>Probable branches</h3>
    <p class="note">Branches with at least 2 % probability, starting from the deepest ancestor above 99.5 %. The blue
    line is the path to the call, circle size shows probability, and +n counts levels in between that are not drawn.</p>
    <div class="tree-wrap">${treeSVG(r)}</div>`;
  const full = host.querySelector("[data-full]");
  if (full) {
    full.addEventListener("click", () => {
      full.parentElement.innerHTML = r.path.map((s) => `${esc(s.clade)} <small>${pct(s.p)}</small>`).join(" › ");
    });
  }
}

// Tree of the probable branches below the last near-certain ancestor of the call. Chains with a single
// visible child are drawn as one node.
function treeSVG(r, minP = 0.02) {
  const m = model, probs = r.probs, v = r.node;
  const path = m.path(v);
  let a = 0;
  for (let i = 0; i < path.length - 1; i++) if (probs.get(path[i]) >= 0.995) a = i;
  const anchor = path[a];
  const onPath = new Set(path);
  const under = (u) => {
    for (let x = u; x >= 0; x = m.parent[x]) if (x === anchor) return true;
    return false;
  };
  const visible = new Set([...probs].filter(([u, p]) => p >= minP && under(u)).map(([u]) => u));
  path.slice(a).forEach((u) => visible.add(u));
  const kids = (u) => [...m.children(u)].filter((c) => visible.has(c)).sort((x, y) => probs.get(y) - probs.get(x));

  const build = (u) => {
    let node = u, hidden = 0;
    while (node !== v && node !== anchor && kids(node).length === 1) {
      node = kids(node)[0];
      hidden++;
    }
    return { u: node, hidden, children: kids(node).map(build) };
  };
  const root = { u: anchor, hidden: 0, children: kids(anchor).map(build) };

  const rowH = 34, colW = 220;
  let row = 0, maxDepth = 0;
  const place = (n, d) => {
    n.d = d;
    maxDepth = Math.max(maxDepth, d);
    if (!n.children.length) n.y = row++ * rowH;
    else {
      n.children.forEach((c) => place(c, d + 1));
      n.y = (n.children[0].y + n.children[n.children.length - 1].y) / 2;
    }
  };
  place(root, 0);
  const W = (maxDepth + 1) * colW + 140, H = Math.max(row, 1) * rowH + 30;
  const X = (n) => 90 + n.d * colW, Y = (n) => 30 + n.y;
  const links = [], nodes = [];
  const walk = (n) => {
    for (const c of n.children) {
      const strong = onPath.has(c.u);
      const mx = (X(n) + X(c)) / 2;
      links.push(`<path d="M${X(n)},${Y(n)} C${mx},${Y(n)} ${mx},${Y(c)} ${X(c)},${Y(c)}" class="${strong ? "lk on" : "lk"}"/>`);
      walk(c);
    }
    const p = probs.get(n.u) ?? 0;
    const cls = n.u === v ? "nd call" : onPath.has(n.u) ? "nd on" : m.depth[n.u] > m.depth[v] ? "nd below" : "nd";
    const rad = 3.5 + 6 * Math.sqrt(p);
    const extra = n.hidden ? ` <tspan class="hid">+${n.hidden}</tspan>` : "";
    const label = n.children.length
      ? `<text x="${X(n)}" y="${Y(n) - rad - 6}" text-anchor="middle" class="above">`
      : `<text x="${X(n) + rad + 5}" y="${Y(n) + 4}">`;
    nodes.push(
      `<g class="${cls}"><title>${esc(m.names[n.u])}: ${pct(p)}</title><circle cx="${X(n)}" cy="${Y(n)}" r="${rad.toFixed(1)}"/>` +
        `${label}${esc(m.names[n.u])}${extra} <tspan class="p">${pct(p)}</tspan></text></g>`,
    );
  };
  walk(root);
  return `<svg class="tree" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Probable branches">${links.join("")}${nodes.join("")}</svg>`;
}

// ---------------------------------------------------------------- one kit

async function predictOne() {
  if (!fields.size) return;
  if ($("#paste").value.trim() && !formMarkers().length) fillFromText();
  const markers = formMarkers();
  const out = $("#single-result");
  clearEmpty();
  if (!markers.length) {
    out.innerHTML = '<p class="note">Paste markers or fill the form first.</p>';
    return;
  }
  out.innerHTML = '<p class="note">Predicting…</p>';
  try {
    const m = await ensureModel();
    const r = await m.predict(markers);
    showDetail(out, r);
  } catch (err) {
    out.innerHTML = `<p class="alert">${esc(err.message)}</p>`;
  }
}

// ---------------------------------------------------------------- tables

function parseDelimited(text, delim) {
  const rows = [];
  let row = [], cell = "", quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === delim) {
      row.push(cell);
      cell = "";
    } else if (c === "\n" || c === "\r") {
      if (c === "\r" && text[i + 1] === "\n") i++;
      row.push(cell);
      if (row.some((x) => x.trim())) rows.push(row);
      row = [];
      cell = "";
    } else cell += c;
  }
  row.push(cell);
  if (row.some((x) => x.trim())) rows.push(row);
  return rows;
}

async function predictTable(file) {
  const text = await file.text();
  const first = text.split(/\r?\n/, 1)[0];
  const delim = /\.(tsv|tab)$/i.test(file.name) || first.includes("\t") ? "\t" : (first.split(";").length > first.split(",").length ? ";" : ",");
  const rows = parseDelimited(text, delim);
  const out = $("#table-body");
  clearEmpty();
  $("#table-detail").innerHTML = "";
  $("#download").hidden = true;
  if (rows.length < 2) {
    out.innerHTML = '<p class="alert">The file needs a header row and at least one kit.</p>';
    return;
  }
  const head = rows[0].map((h) => h.trim());
  const markerCols = head.map((h, i) => [h, i]).filter(([h, i]) => i > 0 && vocab.id(h) !== undefined);
  const ignored = head.filter((h, i) => i > 0 && vocab.id(h) === undefined);
  $("#table-note").textContent =
    `${rows.length - 1} kits, ${markerCols.length} marker columns; kit id: “${head[0]}”.` +
    (ignored.length ? ` Ignored columns: ${ignored.join(", ")}.` : "");
  const m = await ensureModel();
  tableResults = [];
  out.innerHTML = "";
  for (let k = 1; k < rows.length; k++) {
    const row = rows[k];
    const markers = markerCols.map(([h, i]) => [h, (row[i] || "").trim()]).filter(([, x]) => x);
    let r;
    try {
      r = await m.predict(markers);
    } catch (err) {
      r = { error: err.message };
    }
    r.id = (row[0] || "").trim() || `row ${k}`;
    tableResults.push(r);
    if (k % 10 === 0 || k === rows.length - 1) {
      setStatus(`Predicted ${k} of ${rows.length - 1} kits`, "");
      renderTable();
      await new Promise((res) => setTimeout(res, 0));
    }
  }
  setStatus(`${tableResults.length} kits predicted.`, "ok");
  $("#download").hidden = false;
}

const shortAlert = (a) => (a.startsWith("atypical") ? "atypical haplotype" : a.includes("unsampled") ? "possible unsampled branch" : a);

function renderTable() {
  const body = tableResults
    .map(
      (r, i) => `<tr data-i="${i}">
        <td>${esc(r.id)}</td>
        <td class="hg-cell">${esc(r.haplogroup ?? "")}</td>
        <td class="num">${r.probability !== undefined ? pct(r.probability) : ""}</td>
        <td>${esc(r.panel ?? "")}</td>
        <td class="num">${r.n_loci ?? ""}</td>
        <td>${r.children ? r.children.slice(0, 3).map((c) => `${esc(c.clade)} <small>${pct(c.p_given_call)}</small>`).join(", ") : ""}</td>
        <td class="warn" title="${esc(r.error ?? (r.alerts || []).join("; "))}">${esc(r.error ?? (r.alerts || []).map(shortAlert).join(", "))}</td>
      </tr>`,
    )
    .join("");
  $("#table-body").innerHTML = `<div class="table-wrap"><table>
    <thead><tr><th>Kit</th><th>Haplogroup</th><th>Probability</th><th>Panel</th><th>Markers</th><th>Next branches</th><th>Alerts</th></tr></thead>
    <tbody>${body}</tbody></table></div>`;
  $("#table-body tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr");
    if (!tr) return;
    const r = tableResults[+tr.dataset.i];
    document.querySelectorAll("#table-body tr.sel").forEach((x) => x.classList.remove("sel"));
    tr.classList.add("sel");
    if (r.haplogroup) showDetail($("#table-detail"), r);
  });
}

function downloadCSV() {
  const cols = ["id", "haplogroup", "probability", "panel", "n_loci", "next", "path", "alerts", "error"];
  const q = (x) => (/[",\n]/.test(String(x)) ? `"${String(x).replace(/"/g, '""')}"` : String(x));
  const lines = [cols.join(",")];
  for (const r of tableResults) {
    const rec = {
      id: r.id,
      haplogroup: r.haplogroup ?? "",
      probability: r.probability ?? "",
      panel: r.panel ?? "",
      n_loci: r.n_loci ?? "",
      next: r.children ? r.children.slice(0, 3).map((c) => `${c.clade} ${c.p_given_call.toFixed(2)}`).join(", ") : "",
      path: r.path ? r.path.map((s) => s.clade).join(" > ") : "",
      alerts: (r.alerts || []).join("; "),
      error: r.error ?? "",
    };
    lines.push(cols.map((c) => q(rec[c])).join(","));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/csv" }));
  a.download = "cladeformer_predictions.csv";
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------------------------------------------------------------- page

function showTab(name) {
  document.querySelectorAll("[role=tab]").forEach((t) => t.setAttribute("aria-selected", t.dataset.tab === name));
  document.querySelectorAll("[role=tabpanel]").forEach((p) => (p.hidden = p.id !== name));
  $("#single-result").hidden = name !== "one";
  $("#table-result").hidden = name !== "many";
}

async function main() {
  document.querySelectorAll("[role=tab]").forEach((t) => t.addEventListener("click", () => showTab(t.dataset.tab)));
  try {
    manifest = await showVersion();
  } catch (err) {
    clearEmpty();
    setStatus(`Could not reach the model files: ${err.message}`, "error");
    return;
  }
  vocab = new Vocab(manifest.vocab);
  buildForm();
  let timer = null;
  $("#paste").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(fillFromText, 300);
  });
  $("#example").addEventListener("click", () => {
    $("#paste").value = EXAMPLE;
    fillFromText();
  });
  $("#clear").addEventListener("click", () => {
    $("#paste").value = "";
    $("#paste-note").textContent = "";
    for (const input of fields.values()) input.value = "";
    updateCounts();
    $("#single-result").innerHTML = "";
    $("#empty").hidden = false;
  });
  $("#predict").addEventListener("click", predictOne);
  const file = $("#file");
  file.addEventListener("change", () => file.files[0] && predictTable(file.files[0]));
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) predictTable(e.dataTransfer.files[0]);
  });
  $("#download").addEventListener("click", downloadCSV);
}

main();

// for tests in the browser console
window.cladeformer = { ensureModel, parseText, get model() { return model; } };
