// CladeFormer in the browser. Mirrors src/cladeformer/inference/predictor.py: tokens, panel detection,
// the encoder (ONNX Runtime Web), the beam search down the tree and the calibrated call.
// Node vectors are stored in float16; everything else is computed as in Python.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1;

const PANEL_COVERAGE = 0.9;
const LAB_SHARE = 0.8;
const CACHE_PREFIX = "cladeformer-";

// Markers usually reported with several copies (DYS464 = 15-15-17-17); they get a text field in the form.
export const MULTI_COPY = {
  DYS385: 2, DYS459: 2, DYS464: 4, YCAII: 2, CDY: 2, DYF395S1: 2, DYS413: 2,
  DYF387S1: 2, DYF399S1: 3, DYF404S1: 2, DYF403S1a: 3,
};

export function canonical(name) {
  return String(name).replace(/[^0-9A-Za-z]/g, "").toUpperCase();
}

// "13" -> [[13, false]]; "11-14" -> two copies; "0" or "null" -> null allele; anything else -> null (untested).
export function parseAlleles(value) {
  if (value === null || value === undefined) return null;
  const text = String(value).trim();
  if (!text) return null;
  const out = [];
  for (const part of text.split(/\s*[-,/]\s*/)) {
    if (!part) continue;
    const low = part.toLowerCase();
    if (low === "null" || low === "n") {
      out.push([0, true]);
      continue;
    }
    if (!/^\d+(\.\d+)?$/.test(part)) return null;
    const a = parseFloat(part);
    out.push(a === 0 ? [0, true] : [a, false]);
  }
  return out.length ? out : null;
}

export class Vocab {
  constructor(v) {
    this.names = v.names;
    this.stats = v.stats;
    this.aliases = v.aliases || {};
    this.first = v.first_locus_id;
    this.index = new Map(v.names.map((n, i) => [canonical(n), this.first + i]));
  }

  id(name) {
    const key = canonical(name);
    const i = this.index.get(key);
    return i !== undefined ? i : this.index.get(this.alias(key));
  }

  // DYS394 = DYS19, GATA-H4 without the Y, copies in separate columns (DYS385a, DYS385b).
  alias(key) {
    if (key in this.aliases) return this.aliases[key];
    if (this.index.has("Y" + key)) return "Y" + key;
    const base = key.replace(/[A-D]+$/, "");
    return base !== key && this.index.has(base) ? base : key;
  }

  name(id) {
    return this.names[id - this.first];
  }
}

export function tokenize(markers, vocab) {
  const loci = [], alleles = [], states = [];
  for (const [name, value] of markers) {
    const parsed = parseAlleles(value);
    if (!parsed) continue;
    const id = vocab.id(name);
    if (id === undefined) continue;
    for (const [a, isNull] of parsed) {
      loci.push(id);
      alleles.push(a);
      states.push(isNull ? 1 : 0);
    }
  }
  return { loci, alleles, states };
}

function share(ids, present) {
  let n = 0;
  for (const i of ids) if (present.has(i)) n++;
  return ids.length ? n / ids.length : 0;
}

function f16Table() {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const e = (h >> 10) & 31, f = h & 1023;
    const v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
    t[h] = h & 0x8000 ? -v : v;
  }
  return t;
}

async function fetchBytes(url, cache, onBytes) {
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      const buf = await hit.arrayBuffer();
      onBytes(buf.byteLength);
      return buf;
    }
  }
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    onBytes(value.length);
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const c of chunks) {
    buf.set(c, o);
    o += c.length;
  }
  if (cache) await cache.put(url, new Response(buf)).catch(() => {});
  return buf.buffer;
}

export async function loadManifest(base) {
  const res = await fetch(base + "manifest.json", { cache: "no-cache" });
  if (!res.ok) throw new Error(`manifest.json: HTTP ${res.status}`);
  return res.json();
}

export class Model {
  // manifest: from loadManifest; onProgress(bytesDone, bytesTotal)
  static async load(base, manifest, onProgress = () => {}) {
    const m = new Model();
    m.manifest = manifest;
    m.name = manifest.name;
    m.vocab = new Vocab(manifest.vocab);
    m.cal = manifest.calibration || {};
    m.d = manifest.d_query;
    m.nNodes = manifest.n_nodes;
    if (manifest.geometry !== "euclidean") throw new Error("only the Euclidean tree head is supported in the browser");

    const sizes = {
      "encoder.onnx": manifest.files["encoder.onnx"],
      "node_embeddings.f16.bin": m.nNodes * m.d * 2,
      "node_bias.f32.bin": m.nNodes * 4,
      "tree.json": 3.2e6,
    };
    const total = Object.values(sizes).reduce((a, b) => a + b, 0);
    let done = 0;
    const tick = (n) => onProgress((done += n), total);

    let cache = null;
    if ("caches" in self) {
      const key = CACHE_PREFIX + m.name;
      for (const k of await caches.keys()) if (k.startsWith(CACHE_PREFIX) && k !== key) await caches.delete(k);
      cache = await caches.open(key);
    }
    const [enc, emb, bias, tree] = await Promise.all([
      fetchBytes(base + "encoder.onnx", cache, tick),
      fetchBytes(base + "node_embeddings.f16.bin", cache, tick),
      fetchBytes(base + "node_bias.f32.bin", cache, tick),
      fetchBytes(base + "tree.json", cache, tick),
    ]);
    m.session = await ort.InferenceSession.create(new Uint8Array(enc), { executionProviders: ["wasm"] });
    m.emb = new Uint16Array(emb);
    m.bias = new Float32Array(bias);
    m.f16 = f16Table();
    m.buildTree(JSON.parse(new TextDecoder().decode(tree)));
    m.panels = new Map(
      Object.entries(manifest.panels).map(([p, names]) => [p, names.map((n) => m.vocab.id(n)).filter((i) => i !== undefined)]),
    );
    const byPanel = m.cal.lambda_by_panel || {};
    m.lab = "Yfiler" in byPanel || "Y23" in byPanel
      ? new Map(Object.entries(manifest.lab_panels).map(([p, names]) => [p, names.map((n) => m.vocab.id(n)).filter((i) => i !== undefined)]))
      : null;
    return m;
  }

  buildTree(t) {
    const n = t.names.length;
    this.names = t.names;
    this.parent = Int32Array.from(t.parent);
    this.isBasal = Uint8Array.from(t.is_basal);
    this.depth = new Int32Array(n);
    for (let v = 1; v < n; v++) this.depth[v] = this.depth[this.parent[v]] + 1; // parents precede children
    const count = new Int32Array(n + 1);
    for (let v = 1; v < n; v++) count[this.parent[v] + 1]++;
    for (let v = 0; v < n; v++) count[v + 1] += count[v];
    this.childPtr = count;
    this.childIdx = new Int32Array(Math.max(1, n - 1));
    const fill = count.slice(0, n);
    for (let v = 1; v < n; v++) this.childIdx[fill[this.parent[v]]++] = v;
    this.basalOf = new Int32Array(n).fill(-1);
    for (let v = 1; v < n; v++) if (this.isBasal[v]) this.basalOf[this.parent[v]] = v;
    this.byName = new Map(t.names.map((name, i) => [name, i]));
  }

  children(v) {
    return this.childIdx.subarray(this.childPtr[v], this.childPtr[v + 1]);
  }

  path(v) {
    const out = [];
    for (let u = v; u >= 0; u = this.parent[u]) out.push(u);
    return out.reverse();
  }

  score(q, c) {
    const e = this.emb, t = this.f16, o = c * this.d;
    let s = 0;
    for (let k = 0; k < this.d; k++) s += q[k] * t[e[o + k]];
    return s / Math.sqrt(this.d) + this.bias[c];
  }

  detectPanel(loci) {
    const present = new Set(loci);
    let best = "partial";
    for (const [name, ids] of this.panels) if (share(ids, present) >= PANEL_COVERAGE) best = name;
    if (this.lab && (best === "partial" || best === "Y-12" || best === "Y-25")) {
      for (const name of ["Y23", "Yfiler"]) {
        const ids = this.lab.get(name);
        if (ids && share(ids, present) >= PANEL_COVERAGE && share([...present], new Set(ids)) >= LAB_SHARE) return name;
      }
    }
    return best;
  }

  async encode({ loci, alleles, states }) {
    const T = loci.length + 1;
    const lo = new BigInt64Array(T), st = new BigInt64Array(T), al = new Float32Array(T);
    lo[0] = BigInt(this.manifest.vocab.special.CLS);
    for (let i = 0; i < loci.length; i++) {
      lo[i + 1] = BigInt(loci[i]);
      al[i + 1] = alleles[i];
      st[i + 1] = BigInt(states[i]);
    }
    const feeds = {
      loci: new ort.Tensor("int64", lo, [1, T]),
      alleles: new ort.Tensor("float32", al, [1, T]),
      states: new ort.Tensor("int64", st, [1, T]),
      padding: new ort.Tensor("bool", new Uint8Array(T), [1, T]),
    };
    const out = await this.session.run(feeds);
    return Float64Array.from(out.query.data);
  }

  // Top-down beam search; returns node id -> P(node | x) for every node kept.
  beamSearch(q, width, minProb) {
    const probs = new Map([[0, 1]]);
    const floor = minProb > 0 ? Math.log(minProb) : -Infinity;
    let nodes = [0], logp = [0];
    for (;;) {
      const cand = [];
      for (let i = 0; i < nodes.length; i++) {
        const kids = this.children(nodes[i]);
        if (!kids.length) continue;
        const s = new Float64Array(kids.length);
        let mx = -Infinity;
        for (let j = 0; j < kids.length; j++) {
          s[j] = this.score(q, kids[j]);
          if (s[j] > mx) mx = s[j];
        }
        let sum = 0;
        for (let j = 0; j < kids.length; j++) sum += Math.exp(s[j] - mx);
        const lse = mx + Math.log(sum);
        for (let j = 0; j < kids.length; j++) cand.push([logp[i] + s[j] - lse, kids[j]]);
      }
      if (!cand.length) break;
      cand.sort((a, b) => b[0] - a[0]);
      const top = cand.slice(0, width).filter(([lp]) => lp >= floor && Number.isFinite(lp));
      if (!top.length) break;
      for (const [lp, v] of top) probs.set(v, Math.exp(lp));
      nodes = top.map((x) => x[1]);
      logp = top.map((x) => x[0]);
    }
    return probs;
  }

  deepest(probs, threshold) {
    let best = 0, bd = -1, bp = -1;
    for (const [v, p] of probs) {
      const d = this.depth[v];
      if (p >= threshold && (d > bd || (d === bd && p > bp))) [best, bd, bp] = [v, d, p];
    }
    return [best, probs.get(best) ?? 1];
  }

  minNodeDistance(q) {
    const e = this.emb, t = this.f16, d = this.d;
    let best = Infinity;
    for (let c = 0, o = 0; c < this.nNodes; c++, o += d) {
      let s = 0;
      for (let k = 0; k < d && s < best; k++) {
        const x = q[k] - t[e[o + k]];
        s += x * x;
      }
      if (s < best) best = s;
    }
    return Math.sqrt(best);
  }

  threshold(panel) {
    const byPanel = this.cal.lambda_by_panel || {};
    return panel in byPanel ? byPanel[panel] : this.cal.lambda ?? 0.9;
  }

  // markers: array of [name, value]; same fields as Predictor.predict, plus `probs` and `node` for drawing.
  async predict(markers, topChildren = 5) {
    const tokens = tokenize(markers, this.vocab);
    if (!tokens.loci.length) throw new Error("no known loci in the input");
    const ignored = markers.filter(([name]) => this.vocab.id(name) === undefined).map(([name]) => name);
    const panel = this.detectPanel(tokens.loci);
    const q = await this.encode(tokens);
    const probs = this.beamSearch(q, this.cal.beam_width ?? 16, this.cal.min_prob ?? 1e-3);
    const lam = this.threshold(panel);
    const [v, p] = this.deepest(probs, lam);
    const kids = [...this.children(v)]
      .filter((c) => probs.has(c))
      .map((c) => [this.names[c], probs.get(c)])
      .sort((a, b) => b[1] - a[1])
      .slice(0, topChildren);
    const alerts = [];
    if ("ood_distance_p99" in this.cal && this.minNodeDistance(q) > this.cal.ood_distance_p99) {
      alerts.push("atypical haplotype (far from every known clade)");
    }
    const basal = this.basalOf[v];
    const basalShare = basal >= 0 && p > 0 ? (probs.get(basal) ?? 0) / p : 0;
    if (basalShare >= (this.cal.basal_alert ?? 0.5)) {
      alerts.push(`probability concentrated in ${this.names[basal]}: possible unsampled branch`);
    }
    const round = (x) => Math.round(x * 1e4) / 1e4;
    return {
      haplogroup: this.names[v],
      probability: round(p),
      threshold: lam,
      panel,
      n_loci: new Set(tokens.loci).size,
      path: this.path(v).map((u) => ({ clade: this.names[u], p: round(probs.get(u) ?? NaN) })),
      children: kids.map(([clade, pc]) => ({ clade, p_given_call: round(pc / p) })),
      alerts,
      ignored_loci: ignored,
      model: this.name,
      node: v,
      probs,
    };
  }
}
