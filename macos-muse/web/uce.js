"use strict";
// 表示するのはサービスが返した実測値だけ。DOM を組み立て、innerHTML は使わない。
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const svg = (tag, attrs, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

async function api(path, body) {
  const res = await fetch(`/api/uce/${path}`, body === undefined ? undefined
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const inputs = []; // このページで解析した入力 {text, concepts}
let current = null; // 書き出し用 {view, graph, trace}
let seq = 0;

function showConcepts(view) {
  const prev = inputs.length ? new Map(inputs[inputs.length - 1].concepts.map((c) => [c.id, c.activation])) : null;
  $("concepts").replaceChildren(...view.concepts.map((c) => {
    const tr = el("tr", c.active ? "" : "inactive");
    const diff = !prev ? "" : !prev.has(c.id) ? "新規" : (c.activation - prev.get(c.id)).toFixed(3);
    for (const v of [c.rank, c.id, c.label, c.activation.toFixed(3), diff]) tr.append(el("td", "", String(v)));
    return tr;
  }));
  const now = new Set(view.concepts.filter((c) => c.active).map((c) => c.id));
  const gone = prev ? inputs[inputs.length - 1].concepts.filter((c) => c.active && !now.has(c.id)).map((c) => c.label) : [];
  $("change").textContent = `閾値を超えた概念 ${now.size} 個 (薄い行は閾値未満)` + (gone.length ? ` / 前回から消えた: ${gone.slice(0, 5).join("、")}` : "");
  $("past").replaceChildren(...inputs.slice(-6).reverse().map((p) => {
    const shared = p.concepts.filter((c) => c.active && now.has(c.id));
    return el("li", "", `「${p.text.slice(0, 30)}」: ${shared.length} 個 ${shared.slice(0, 4).map((c) => c.label).join("、")}`);
  }));
}

async function showContext(id) {
  const c = await api(`context?id=${id}`);
  $("ctx-title").textContent = `記録 #${c.id} (${c.kind}, ${c.source})`;
  $("ctx").textContent = c.text;
}

const state = (c) => (c.adopted ? "adopted" : c.opened ? "opened" : c.searched ? "searched" : "ctx");

function showGraph(g) {
  const root = $("graph");
  const width = Math.max(root.clientWidth, 320);
  const rows = Math.max(g.concepts.length, g.contexts.length, 1);
  const height = rows * 26 + 10;
  root.setAttribute("viewBox", `0 0 ${width} ${height}`);
  root.style.height = `${height}px`;
  const lx = Math.round(width * 0.42), rx = Math.round(width * 0.62);
  const y = (i, n) => 18 + (i + (rows - n) / 2) * 26;
  const at = new Map(g.concepts.map((c, i) => [c.id, y(i, g.concepts.length)]));
  const edges = [], nodes = [];
  const focus = (match) => {
    root.classList.toggle("focus", !!match);
    for (const e of edges) e.node.classList.toggle("on", !!match && match(e));
  };
  const clip = (s, px) => (s.length > px / 7 ? `${s.slice(0, Math.floor(px / 7))}…` : s);
  g.contexts.forEach((c, i) => {
    const cy = y(i, g.contexts.length);
    for (const e of c.edges) {
      const line = svg("line", { x1: lx, y1: at.get(e.concept), x2: rx, y2: cy, "stroke-width": (0.5 + 5 * e.activation).toFixed(2) });
      edges.push({ node: line, concept: e.concept, ctx: c.id });
    }
    const n = svg("g", { class: "node" });
    n.append(svg("circle", { cx: rx, cy, r: c.indexed ? 7 : 5, class: state(c) }),
      svg("text", { x: rx + 12, y: cy + 4 }, clip(`#${c.id} ${c.preview}`, width - rx - 14)),
      svg("title", {}, `score ${c.score}\n${c.preview}`));
    n.addEventListener("mouseenter", () => focus((e) => e.ctx === c.id));
    n.addEventListener("mouseleave", () => focus(null));
    n.addEventListener("click", () => showContext(c.id));
    nodes.push(n);
  });
  g.concepts.forEach((c) => {
    const cy = at.get(c.id);
    const n = svg("g", { class: "node" });
    n.append(svg("circle", { cx: lx, cy, r: 4 + 4 * c.activation, class: "concept" }),
      svg("text", { x: lx - 12, y: cy + 4, "text-anchor": "end" }, clip(c.label, lx - 14)),
      svg("title", {}, `#${c.id} ${c.label} (${c.activation})`));
    n.addEventListener("mouseenter", () => focus((e) => e.concept === c.id));
    n.addEventListener("mouseleave", () => focus(null));
    nodes.push(n);
  });
  root.replaceChildren(...edges.map((e) => e.node), ...nodes);
}

async function analyze(traceIndex) {
  const mine = ++seq;
  const text = $("text").value.trim();
  if (!text) return;
  $("status").textContent = "解析中…";
  try {
    const view = await api("encode", { text });
    const g = await api("graph", traceIndex === undefined ? { text } : { trace: traceIndex });
    if (mine !== seq) return; // 新しい入力が先に進んでいる
    showConcepts(view);
    showGraph(g);
    current = { input: text, view, graph: g };
    if (!inputs.length || inputs[inputs.length - 1].text !== text) inputs.push({ text, concepts: view.concepts });
    $("status").textContent = `符号化 ${view.encode_ms} ms · 索引検索 ${g.search_ms} ms · 記録 ${g.corpus} 件`;
  } catch (e) {
    $("status").textContent = `エラー: ${e.message}`;
  }
}

let timer;
$("text").addEventListener("input", () => {
  $("trace").value = "";
  clearTimeout(timer);
  timer = setTimeout(() => analyze(), 500);
});

let traces = [];
$("trace").addEventListener("change", () => {
  const i = $("trace").value;
  if (i === "") return;
  $("text").value = traces[i].question;
  analyze(Number(i));
});

$("export").addEventListener("click", () => {
  const data = { exported: new Date().toISOString(), current, inputs, trace: traces[$("trace").value] || null };
  const a = el("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  a.download = "uce-view.json";
  a.click();
  URL.revokeObjectURL(a.href);
});

(async () => {
  for (let i = 0; i < 90; i++) { // サービスは起動時の索引化が終わるまで応じない
    try {
      traces = (await api("traces")).traces;
      break;
    } catch (e) {
      $("status").textContent = "概念サービスの起動を待っています…";
      await new Promise((r) => setTimeout(r, 2000));
    }
  }
  traces.forEach((t, i) => {
    const o = el("option", "", `${t.mode} #${t.task} ${t.success ? "成功" : "失敗"} ${t.question.slice(0, 40)}`);
    o.value = i;
    $("trace").append(o);
  });
  $("status").textContent = "入力してください";
})();
