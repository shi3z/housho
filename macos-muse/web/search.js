"use strict";
// uce/bench2.py が記録した実行を、そのまま時系列で表示する。innerHTML は使わない。
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const api = async (query) => {
  const res = await fetch(`/api/search${query}`);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
};
const SETS = { web: "Web UI の履歴", indep: "独立した履歴" };
let runs = [];
let selected = null;

function options(select, values, all, label) {
  select.replaceChildren(new Option(all, ""), ...values.map((v) => new Option(label(v), v)));
}

function record(data, addr, note) {
  const gold = data.gold.includes(addr);
  const d = el("details", gold ? "gold" : "");
  d.append(el("summary", "", `#${addr}${gold ? " ★正解の記録" : ""}${note || ""}  ${(data.records[addr] || "").slice(0, 70)}`));
  d.append(el("pre", "", data.records[addr] || "(記録がありません)"));
  return d;
}

async function show(id) {
  const data = await api(`?id=${id}`);
  selected = id;
  history.replaceState(null, "", `#${id}`);
  list();
  const box = $("detail");
  box.replaceChildren();
  box.append(el("h3", "", data.question));
  const verdict = el("p", data.success ? "ok" : "ng", `${data.success ? "成功" : "失敗"} (判定: ${data.graded_by})`);
  box.append(verdict, el("p", "", `正解: ${data.expected}`), el("p", "", `回答: ${data.answer || "(なし)"}`));
  box.append(el("p", "dim", `${data.mode} / seed ${data.seed} / LLM ${data.llm_calls} 回 / ${data.latency.toFixed(1)} 秒 / prefill ${data.prefill} / decode ${data.decode}`));
  const ol = el("ol");
  let searches = 0;
  let reached = false;
  for (const s of data.steps) {
    const li = el("li");
    li.append(el("time", "", `${s.t.toFixed(1)}s`));
    const found = s.type === "search" ? s.hits.some((a) => data.gold.includes(a)) : data.gold.includes(s.addr);
    if (s.type === "search") {
      searches += 1;
      li.append(el("strong", "", searches === 1 ? "初回の検索" : "検索語を変更"), " ", el("code", "", s.query));
      li.append(el("div", "dim", s.hits.length ? `${s.hits.length} 件` : "該当なし"));
      s.hits.forEach((a, i) => li.append(record(data, a, ` (${i + 1}位)`)));
    } else if (s.type === "read") {
      li.append(el("strong", "", { mem_read: "記録を読む", mem_prev: "直前を読む", mem_next: "直後を読む" }[s.tool]));
      li.append(record(data, s.addr));
    } else {
      li.append(el("strong", "", "回答"), " ", el("span", "", s.text));
      if (s.source) {
        li.append(el("div", "dim", data.gold.includes(s.source) ? "根拠: 正解の記録を採用" : "根拠: 正解でない記録を採用"));
        li.append(record(data, s.source));
      } else li.append(el("div", "dim", "根拠の記録なし"));
    }
    if (found && !reached) {
      reached = true;
      li.className = "reached";
      li.append(el("div", "", "▲ ここで正解の記録に初めて到達"));
    }
    ol.append(li);
  }
  box.append(ol);
  if (!reached) box.append(el("p", "ng", "正解の記録には一度も到達していません。"));
}

function list() {
  const set = $("set").value, mode = $("mode").value, result = $("result").value;
  const shown = runs.filter((r) => (!set || r.set === set) && (!mode || r.mode === mode) && (!result || String(r.success) === result));
  $("status").textContent = `${shown.length} / ${runs.length} 件`;
  $("runs").replaceChildren(...shown.map((r) => {
    const li = el("li");
    const b = el("button", r.id === selected ? "sel" : "");
    b.append(el("span", r.success ? "ok" : "ng", r.success ? "○ " : "× "), `${r.mode} s${r.seed} ${r.set}#${r.task} ${r.question}`);
    b.addEventListener("click", () => show(r.id).catch(fail));
    li.append(b);
    return li;
  }));
}

const fail = (e) => { $("status").textContent = `エラー: ${e.message}`; };

api("").then((data) => {
  runs = data.runs;
  options($("set"), [...new Set(runs.map((r) => r.set))], "全セット", (v) => SETS[v] || v);
  options($("mode"), [...new Set(runs.map((r) => r.mode))], "全方式", (v) => v);
  for (const id of ["set", "mode", "result"]) $(id).addEventListener("change", list);
  list();
  if (location.hash) show(Number(location.hash.slice(1))).catch(fail);
}).catch(fail);
