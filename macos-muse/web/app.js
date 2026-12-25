"use strict";
// モデルやコマンドの出力はすべて textContent で入れる (HTML として解釈させない)
const $ = (id) => document.getElementById(id);
const STATUS = { idle: "待機", queued: "順番待ち", running: "実行中", waiting: "確認待ち", done: "完了", error: "未完了", stopped: "停止" };
const BUSY = ["queued", "running", "waiting"];

let tasks = [];
let current = null; // 表示中タスクの id
let stream = null;
let live = null;    // ストリーミング中の吹き出し
let tools = {};     // tool_call_id -> 要素
let pending = null;
let usage = null;   // 対応する応答の下に出すまで保持
let ui = null;      // 読み込み時点の画面のバージョン

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, body) {
  const res = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

const fail = (e) => { $("error").textContent = e ? e.message : ""; };

// ---- 一覧とヘッダー

async function refresh() {
  try {
    const state = await api("/api/state");
    ui ??= state.ui;
    // 入力中の文章を失わないよう、入力欄が空のときだけ読み直す
    if (state.ui !== ui && !$("prompt").value && !$("prompt-dialog").open) location.reload();
    $("settings").hidden = state.ui === undefined; // 古いサーバーには設定APIが無い
    tasks = state.tasks;
    $("machine").textContent = state.machine;
    $("model").textContent = `${state.model} · ${Math.round(state.context / 1024)}K`;
    if (!$("cwd").value) $("cwd").value = state.cwd;
    renderList();
    renderHeader();
  } catch (e) { fail(e); }
}

function taskItem(t) {
  const item = el("li", t.id === current ? "active" : "");
  item.append(el("span", `dot ${t.status}`), el("span", "name", t.title), el("small", "", STATUS[t.status]));
  item.title = t.cwd;
  item.onclick = () => select(t.id);
  return item;
}

function renderList() {
  const items = tasks.filter((t) => t.source !== "claude").map(taskItem);
  const claude = tasks.filter((t) => t.source === "claude");
  if (claude.length) items.push(el("li", "group", "Claude Code (閲覧のみ)"), ...claude.map(taskItem));
  $("tasks").replaceChildren(...items);
}

function renderHeader() {
  const task = tasks.find((t) => t.id === current);
  const readonly = task?.source === "claude" || current?.startsWith("cc-");
  $("title").textContent = task ? task.title : "新しいタスク";
  $("composer").hidden = !!readonly;
  $("meta").textContent = readonly ? `${task ? STATUS[task.status] : ""} · Claude Code (閲覧のみ) · ${task?.cwd ?? ""}` : task ? `${STATUS[task.status]} · ${task.cwd} · ${task.effort} · ${task.mode === "auto" ? "自動で許可" : "毎回確認"}` : "";
  $("stop").hidden = readonly || !task || !BUSY.includes(task.status);
  $("delete").hidden = readonly || !task;
  $("options").hidden = !!task;
  $("prompt").placeholder = !task ? "やってほしいことを入力 (⌘/Ctrl+Enter で送信)"
    : BUSY.includes(task.status) ? "途中指示を追加" : "続きの指示";
}

// ---- 会話

function scrolled(update) {
  const log = $("log");
  const stick = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
  update();
  if (stick) log.scrollTop = log.scrollHeight;
}

function thinking(text, open) {
  const box = el("details", "thinking");
  box.open = open;
  box.append(el("summary", "", "思考"), el("div", "", text));
  return box;
}

// Markdown のうちモデルがよく使う記法だけを DOM にする (innerHTML は使わない)
const URL_RE = /https?:\/\/[A-Za-z0-9\-._~:\/?#\[\]@!$&'()*+,;=%]+/;
const INLINE_RE = new RegExp(`\`([^\`]+)\`|\\*\\*(.+?)\\*\\*|\\[([^\\]]+)\\]\\((https?:\\/\\/[^\\s)]+)\\)|!\\[([^\\]]*)\\]\\(([^\\s)]+)\\)|(${URL_RE.source})`, "g");

function link(url, label = url) {
  const a = el("a", "", label);
  a.href = url;
  a.target = "_blank";
  a.rel = "noopener noreferrer";
  return a;
}

// 作業ディレクトリの図を表示する。外部の画像は勝手に読み込まず、リンクにする
function figure(alt, src) {
  if (/^https?:/.test(src)) return link(src, alt || src);
  const url = `/api/tasks/${current}/image?path=${encodeURIComponent(src)}`;
  const a = link(url, "");
  const img = el("img", "figure");
  img.src = url;
  img.alt = alt;
  img.onerror = () => a.replaceWith(`[図を表示できません: ${src}]`);
  a.append(img);
  return a;
}

// text を解釈して node の子にする
function inline(node, text) {
  let last = 0;
  for (const m of text.matchAll(INLINE_RE)) {
    let [all, code, bold, label, href, alt, src, url] = m;
    node.append(text.slice(last, m.index));
    if (code !== undefined) node.append(inline(el("code"), code));
    else if (bold !== undefined) node.append(inline(el("strong"), bold));
    else if (href) node.append(link(href, label));
    else if (src !== undefined) node.append(figure(alt, src));
    else {
      url = url.replace(/[.,:;!?'\]]+$/, "");
      // 「(詳細は http://…)」の閉じ括弧は URL に含めない
      while (url.endsWith(")") && url.split("(").length < url.split(")").length) url = url.slice(0, -1);
      all = url;
      node.append(link(url));
    }
    last = m.index + all.length;
  }
  node.append(text.slice(last));
  return node;
}

function prose(text) {
  const box = el("div", "prose");
  let para = null, list = null, table = null, pre = null;
  for (const line of text.split("\n")) {
    if (/^\s*```/.test(line)) {
      if (pre) pre = null;
      else box.append(pre = el("pre"));
      para = list = table = null;
      continue;
    }
    if (pre) { pre.append(line + "\n"); continue; }
    let m;
    if (!line.trim()) {
      para = list = table = null;
    } else if ((m = line.match(/^#{1,6}\s+(.*)/))) {
      box.append(inline(el("h3"), m[1]));
      para = list = table = null;
    } else if ((m = line.match(/^(\s*)([-*]|(\d+)\.)\s+(.*)/))) {
      const tag = m[3] ? "OL" : "UL";
      if (!list || list.tagName !== tag) {
        box.append(list = el(tag.toLowerCase()));
        if (m[3]) list.start = Number(m[3]);
      }
      const item = inline(el("li"), m[4]);
      if (m[1].length >= 2) item.className = "nested";
      list.append(item);
      para = table = null;
    } else if (/^\s*\|.*\|\s*$/.test(line)) {
      if (/^[\s|:-]+$/.test(line)) continue;
      if (!table) box.append(table = el("table"));
      const row = el("tr");
      for (const cell of line.trim().slice(1, -1).split("|")) row.append(inline(el("td"), cell.trim()));
      table.append(row);
      para = list = null;
    } else {
      if (para) para.append("\n");
      else box.append(para = el("p"));
      inline(para, line);
      list = table = null;
    }
  }
  return box;
}

function appendDelta(key, text) {
  if (!live) {
    live = { box: el("div", "msg assistant") };
    $("log").append(live.box);
  }
  if (!live[key]) {
    const node = key === "content" ? el("div", "prose live") : thinking("", true);
    live[key] = key === "content" ? node : node.lastChild;
    live.box.append(node);
  }
  live[key].textContent += text;
}

function toolCard(event) {
  const box = el("details", "tool");
  const head = el("summary");
  const { path, file_path, command, pattern, query, url, description } = event.args;
  head.append(el("b", "", event.name), el("code", "", String(command ?? path ?? file_path ?? pattern ?? query ?? url ?? description ?? "")));
  box.append(head);
  if (path !== undefined && ["read_file", "write_file", "edit_file"].includes(event.name)) {
    const open = el("button", "link", "ファイルを開く");
    open.onclick = () => showFile(String(path));
    box.append(open);
  }
  box.append(el("pre", "", JSON.stringify(event.args, null, 2)));
  tools[event.id] = box;
  return box;
}

const stamp = (at) => new Date(at * 1000).toLocaleString("ja-JP",
  { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
let issued = null; // 直近のプロンプトの発行日時

function render(event) {
  const log = $("log");
  if (event.type === "delta") return appendDelta(event.key, event.text);
  if (event.type === "user" || event.type === "note") {
    const box = inline(el("div", "msg user"), event.text);
    if (event.type === "user") issued = event.at; // 記録前の会話には日時がない
    if (event.at) box.append(el("time", "stamp", `発行 ${stamp(event.at)}`));
    log.append(box);
  } else if (event.type === "assistant") {
    const box = el("div", "msg assistant");
    if (event.reasoning) box.append(thinking(event.reasoning, false));
    if (event.content) box.append(prose(event.content));
    if (!box.hasChildNodes()) live?.box.remove();
    else if (live) live.box.replaceWith(box);
    else log.append(box);
    live = null;
    if (usage) log.append(usage);
    usage = null;
  } else if (event.type === "tool") {
    log.append(toolCard(event));
  } else if (event.type === "tool_result") {
    const card = tools[event.id];
    if (!card) return;
    card.classList.add(/^(エラー|引数エラー)|\[exit code|\[タイムアウト/.test(event.result) ? "failed" : "ok");
    card.append(inline(el("pre", "result"), event.result));
    if (event.images?.length) log.append(seenEntry(event));
  } else if (event.type === "unseen") {
    // 画像を受け付けないモデルだった: これまでの縮小画像は「見ていない」と示す
    for (const box of log.querySelectorAll(".seen-entry:not(.unseen)")) {
      box.classList.add("unseen");
      box.firstChild.textContent = "このモデルは画像を入力できないため、見ていません";
    }
  } else if (event.type === "usage") {
    const speed = event.ttft !== null && event.sec - event.ttft > 1 ? ` · ${Math.round(event.out / (event.sec - event.ttft))} tok/s` : "";
    usage = el("div", "usage", `入力 ${event.prompt} (再利用 ${event.cached}) · 出力 ${event.out} · ${event.sec.toFixed(1)}s${speed} · コンテキスト ${Math.round(100 * event.ctx / event.context)}%`);
  } else if (event.type === "finish") {
    const box = el("div", `msg finish${event.needs_user ? " needs-user" : ""}`);
    box.append(el("strong", "", event.needs_user ? "対応が必要です" : "完了"), prose(event.report),
      el("small", "", `${Math.round(event.sec)}s · ${event.rounds} ラウンド`));
    if (event.at) box.append(el("time", "stamp", `${issued ? `発行 ${stamp(issued)} → ` : ""}完了 ${stamp(event.at)}`));
    log.append(box);
  } else if (event.type === "notice") {
    live?.box.remove();
    live = null;
    const box = el("div", "notice", event.text);
    if (event.at) box.append(el("time", "stamp", stamp(event.at)));
    log.append(box);
  }
}

function showApproval(value) {
  pending = value;
  $("approval").hidden = !value;
  if (value) {
    $("question").textContent = value.question;
    $("always").hidden = !value.allow_always;
  }
}

function setStatus(status) {
  const task = tasks.find((t) => t.id === current);
  if (task) task.status = status;
  renderList();
  renderHeader();
}

function select(id) {
  stream?.close();
  stream = null;
  current = id;
  live = null;
  tools = {};
  $("log").replaceChildren();
  showApproval(null);
  fail(null);
  document.body.classList.remove("menu-open");
  location.hash = id || "";
  renderList();
  renderHeader();
  if (!id) return $("prompt").focus();
  // 再接続のたびに snapshot から描き直すので、取りこぼしや重複が起きない
  stream = new EventSource(`/api/tasks/${id}/events`);
  stream.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    if (event.type === "snapshot") {
      live = null;
      tools = {};
      $("log").replaceChildren();
      event.events.forEach(render);
      for (const [key, text] of Object.entries(event.partial)) if (text) appendDelta(key, text);
      showApproval(event.pending);
      if (!tasks.some((t) => t.id === event.task.id)) tasks.unshift(event.task);
      setStatus(event.task.status);
      $("log").scrollTop = $("log").scrollHeight;
    } else if (event.type === "status") {
      setStatus(event.status);
    } else if (event.type === "approval") {
      showApproval(event.pending);
    } else if (event.type === "deleted") {
      select(null);
      refresh();
    } else {
      scrolled(() => render(event));
    }
  };
}

async function showFile(path) {
  try {
    const { content } = await api(`/api/tasks/${current}/file?path=${encodeURIComponent(path)}`);
    $("filename").textContent = path;
    $("filebody").textContent = content;
    $("viewer").showModal();
    fail(null);
  } catch (e) { fail(e); }
}

// ---- 右ペイン: 全タスクの動作状況

const PHASE = { queued: "順番待ち", waiting: "確認待ち", prefill: "prefill", decode: "decode", tool: "ツール実行", compact: "要約圧縮", between: "処理中", idle: "停止中" };
const panels = new Map(); // タスク id -> { root, badge, stats, out, end }

function panel(id) {
  if (panels.has(id)) return panels.get(id);
  const p = { root: el("article"), name: el("button", "link"), badge: el("span", "badge"), stats: el("div", "stats"), out: el("pre"), bar: el("progress"), eta: el("div", "stats"), seen: el("div", "seen"), seenKey: "", end: 0 };
  p.bar.max = 1;
  const head = el("div", "panel-head");
  head.append(p.badge, p.name);
  p.name.onclick = () => select(id);
  p.root.append(head, p.bar, p.eta, p.stats, p.seen, p.out);
  $("panels").append(p.root);
  panels.set(id, p);
  return p;
}

// モデルに送っている会話の中の画像 (いま見ているもの)
function showSeen(p, images) {
  const key = images.map((i) => i.name + i.label).join();
  if (key === p.seenKey) return;
  p.seenKey = key;
  p.seen.textContent = "";
  p.seen.hidden = !images.length;
  if (!images.length) return;
  p.seen.append(el("strong", "", `モデルが見ている画像 (${images.length}枚)`));
  for (const image of images) {
    const link = el("a");
    link.href = `/api/media/${image.name}`;
    link.target = "_blank";
    const img = el("img");
    img.src = link.href;
    img.alt = image.label;
    link.title = image.label;
    link.append(img, el("span", "", image.label));
    p.seen.append(link);
  }
}

// タイムラインの項目: この時点でモデルに渡した画像
function seenEntry(event) {
  const box = el("div", "seen-entry");
  box.append(el("strong", "", `モデルが見ている画像 (${event.images.length}枚)`));
  event.images.forEach((name, i) => {
    const link = el("a");
    link.href = `/api/media/${name}`;
    link.target = "_blank";
    const img = el("img");
    img.src = link.href;
    img.loading = "lazy";
    img.alt = link.title = event.labels?.[i] || "";
    link.append(img, el("span", "", img.alt));
    box.append(link);
  });
  return box;
}

function showActivity(list) {
  for (const [id, p] of panels) {
    if (!list.some((t) => t.id === id)) { p.root.remove(); panels.delete(id); }
  }
  for (const t of list) {
    const p = panel(t.id);
    const busy = BUSY.includes(t.status);
    const phase = t.status === "queued" || t.status === "waiting" ? t.status : busy ? t.phase : "idle";
    p.name.textContent = t.source === "claude" ? `Claude Code: ${t.title}` : t.title;
    p.badge.textContent = busy ? `${PHASE[phase]} ${Math.round(t.elapsed)}s` : STATUS[t.status];
    p.badge.className = `badge ${phase}`;
    // prefill の進捗はエンジンから取れないので、直近の速度からの推定
    const estimating = busy && t.expect > 0 && (phase === "prefill" || phase === "compact");
    p.bar.hidden = p.eta.hidden = !estimating;
    if (estimating) {
      const over = t.elapsed > t.expect;
      const ratio = Math.min(t.elapsed / t.expect, 0.99);
      if (over) p.bar.removeAttribute("value"); // 見込みを超えたら、割合を出さない
      else p.bar.value = ratio;
      const size = `新規 約${t.new.toLocaleString()}tok`;
      p.eta.textContent = over
        ? `prefill 見込み${Math.ceil(t.expect)}sを超過中 (他の実行と重なると遅くなります) · ${size}`
        : `prefill 推定 ${Math.floor(100 * ratio)}% · 残り約${Math.ceil(t.expect - t.elapsed)}s · ${size}`;
    }
    const parts = [];
    if (phase === "tool") parts.push(t.tool);
    if (t.prefill_sec !== undefined) parts.push(`prefill ${t.prefill_sec.toFixed(1)}s${t.prefill_tps ? ` (${t.new}tok · ${Math.round(t.prefill_tps)} tok/s)` : ""}`);
    if (t.prompt !== undefined) parts.push(`入力 ${t.prompt} (再利用 ${t.cached})`);
    if ((phase === "decode" || phase === "compact") && t.rate) parts.push(`生成中 ${t.chars}字 · ${Math.round(t.rate)}字/s`);
    if (t.out !== undefined) parts.push(`前回の出力 ${t.out}tok${t.tps ? ` · ${Math.round(t.tps)} tok/s` : ""}`);
    if (t.context) parts.push(`コンテキスト ${Math.round(100 * t.ctx / t.context)}%`);
    p.stats.textContent = parts.join(" · ");
    showSeen(p, t.images || []);
    if (t.from !== p.end) p.out.textContent = ""; // 古い分が捨てられたか、読み直し
    if (t.text) {
      const stick = p.out.scrollHeight - p.out.scrollTop - p.out.clientHeight < 40;
      p.out.append(t.text);
      if (p.out.textContent.length > 200000) p.out.textContent = p.out.textContent.slice(-100000);
      if (stick) p.out.scrollTop = p.out.scrollHeight;
    }
    p.end = t.from + t.text.length;
  }
  const running = list.filter((t) => BUSY.includes(t.status)).length;
  $("summary").textContent = running ? `${running} 件が稼働中` : "";
  $("idle").hidden = list.length > 0;
}

// CPU・メモリ・SSD の使用率 (0-100%) の履歴を折れ線グラフで描く
const SYS_COLORS = { cpu: "#2563eb", mem: "#16a34a", disk: "#d97706" };
function drawSystem(system) {
  if (!system?.latest) return;
  const latest = system.latest;
  for (const row of document.querySelectorAll("#system .sys-row")) {
    const key = row.dataset.metric;
    row.querySelector(".sys-value").textContent = `${latest[key]}%`;
    const detail = row.querySelector(".sys-detail");
    if (detail) detail.textContent = key === "mem"
      ? `使用 ${latest.mem_used_gb} / ${latest.mem_total_gb} GiB`
      : `空き ${latest.disk_free_gb} / ${latest.disk_total_gb} GiB`;
    const canvas = row.querySelector("canvas");
    const width = canvas.clientWidth;
    if (!width) continue; // 狭い画面でペインが畳まれている間は次回描く
    const dpr = devicePixelRatio || 1;
    if (canvas.width !== Math.round(width * dpr)) canvas.width = Math.round(width * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, 36);
    const values = system.history.map((s) => s[key]);
    if (!values.length) continue;
    const x = (i) => values.length === 1 ? width : (i / (values.length - 1)) * width;
    const y = (v) => 34 - (Math.min(v, 100) / 100) * 32; // 上下 2px の余白
    ctx.beginPath();
    ctx.moveTo(0, 36);
    values.forEach((v, i) => ctx.lineTo(x(i), y(v)));
    ctx.lineTo(width, 36);
    ctx.closePath();
    ctx.fillStyle = SYS_COLORS[key] + "22";
    ctx.fill();
    ctx.beginPath();
    values.forEach((v, i) => i ? ctx.lineTo(x(i), y(v)) : ctx.moveTo(x(i), y(v)));
    ctx.strokeStyle = SYS_COLORS[key];
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

async function pollActivity() {
  try {
    const query = new URLSearchParams([...panels].map(([id, p]) => [id, p.end]));
    const data = await api(`/api/activity?${query}`);
    showActivity(data.tasks);
    drawSystem(data.system);
    $("activity").classList.remove("offline");
  } catch {
    $("activity").classList.add("offline");
  }
  setTimeout(pollActivity, document.hidden ? 3000 : 300);
}

// ---- 操作

$("composer").onsubmit = async (e) => {
  e.preventDefault();
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  const button = e.target.querySelector("button");
  button.disabled = true;
  try {
    if (current) {
      await api(`/api/tasks/${current}/message`, { prompt });
    } else {
      const { id } = await api("/api/tasks", { prompt, cwd: $("cwd").value, effort: $("effort").value, mode: $("mode").value });
      await refresh();
      select(id);
    }
    $("prompt").value = "";
    fail(null);
  } catch (err) { fail(err); }
  button.disabled = false;
};
$("prompt").onkeydown = (e) => {
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.isComposing) $("composer").requestSubmit();
};
$("approval").onclick = (e) => {
  const answer = e.target.dataset.answer;
  if (answer) api(`/api/tasks/${current}/approve`, { id: pending.id, answer }).catch(fail);
};
$("new").onclick = () => select(null);
// 左ペインの畳み状態は端末に覚えておく。モバイルでは従来通りオーバーレイで開閉する
const narrow = matchMedia("(max-width:700px)");
function syncMenuButton() {
  $("menu").setAttribute("aria-expanded", String(narrow.matches
    ? document.body.classList.contains("menu-open")
    : !document.body.classList.contains("sidebar-collapsed")));
}
if (!narrow.matches && localStorage.getItem("sidebar-collapsed") === "1") document.body.classList.add("sidebar-collapsed");
syncMenuButton();
$("menu").onclick = () => {
  if (narrow.matches) document.body.classList.toggle("menu-open");
  else {
    document.body.classList.toggle("sidebar-collapsed");
    localStorage.setItem("sidebar-collapsed", document.body.classList.contains("sidebar-collapsed") ? "1" : "0");
  }
  syncMenuButton();
};
$("toggle-activity").onclick = () => document.body.classList.toggle("activity-open");
$("stop").onclick = () => api(`/api/tasks/${current}/stop`, {}).catch(fail);
$("delete").onclick = () => {
  if (confirm("このタスクの会話を削除しますか? (作業ディレクトリのファイルは残ります)")) {
    api(`/api/tasks/${current}/delete`, {}).catch(fail);
  }
};
$("close").onclick = () => $("viewer").close();
$("settings").onclick = async () => {
  try {
    const settings = await api("/api/settings");
    $("system-prompt").value = settings.system_prompt;
    $("base-prompt").textContent = settings.base;
    $("prompt-error").textContent = "";
    $("prompt-dialog").showModal();
  } catch (e) { fail(e); }
};
$("prompt-cancel").onclick = () => $("prompt-dialog").close();
$("prompt-form").onsubmit = async (e) => {
  e.preventDefault();
  try {
    await api("/api/settings", { system_prompt: $("system-prompt").value });
    $("prompt-dialog").close();
  } catch (err) { $("prompt-error").textContent = err.message; }
};

refresh().then(() => select(location.hash.slice(1) || null));
setInterval(refresh, 3000);
pollActivity();

// QR コードが作れない環境では枠ごと隠す
{
  const image = document.querySelector("#pair img");
  const hide = () => { document.getElementById("pair").hidden = true; };
  image.addEventListener("error", hide);
  if (image.complete && !image.naturalWidth) hide();
}
