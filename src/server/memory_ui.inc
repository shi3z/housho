// GET /ui/memory: HOUSHO Autonomous Memory Dashboard (zero external dependencies).
// Shows Sleep Mode state, memory counts by type/status, contradictions, hypotheses, skills,
// background inference telemetry, clickable provenance drill-down to L2 EpisodicLog events,
// note edit/pin/disable/archive/restore/delete actions, and all 12 slash commands.
static const char * kMemoryUi = R"HTML(<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>housho memory dashboard</title>
<style>
:root{--bg:#0f1318;--panel:#171d25;--line:#263040;--tx:#d9e1ec;--mut:#8896a8;--ok:#37c47a;--warn:#f0a030;--bad:#e0524f;--acc:#5b9cf6;--pur:#a779e0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:13.5px/1.45 -apple-system,"Segoe UI","Hiragino Sans","Noto Sans JP",sans-serif}
header{display:flex;gap:14px;align-items:center;padding:12px 20px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header h1{font-size:17px;margin:0}header a{color:var(--acc);text-decoration:none;font-size:13px}
main{padding:16px 20px;display:grid;gap:14px;max-width:1500px;margin:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.k{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.k b{display:block;font-size:21px;font-variant-numeric:tabular-nums}.k small{color:var(--mut)}
.grid2{display:grid;grid-template-columns:1.15fr .85fr;gap:14px}@media(max-width:960px){.grid2{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.panel h2{font-size:13px;margin:0 0 8px;color:var(--mut);font-weight:600;display:flex;justify-content:space-between;align-items:center}
button,input,select,textarea{background:#10161d;color:var(--tx);border:1px solid var(--line);border-radius:6px;padding:5px 9px;font:inherit}
button{cursor:pointer}button:hover{border-color:var(--acc)}
.btn-ok{border-color:var(--ok);color:var(--ok)}.btn-warn{border-color:var(--warn);color:var(--warn)}.btn-bad{border-color:var(--bad);color:var(--bad)}
table{width:100%;border-collapse:collapse;font-size:12.5px}th,td{text-align:left;padding:5px 7px;border-bottom:1px solid var(--line)}th{color:var(--mut)}
tr.row:hover{background:#1e2632;cursor:pointer}
.pill{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;font-weight:600}
.st-verified{background:#153d2a;color:var(--ok)}.st-observed{background:#1e2f4d;color:var(--acc)}.st-hypothesis{background:#3a2750;color:var(--pur)}
.st-disputed{background:#4d1f1e;color:var(--bad)}.st-archived,.st-obsolete{background:#2c3440;color:var(--mut)}
pre{background:#10161d;border:1px solid var(--line);border-radius:6px;padding:8px;overflow:auto;max-height:240px;white-space:pre-wrap;font:12px/1.45 ui-monospace,Menlo,monospace}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px}
</style></head><body>
<header>
  <h1>HOUSHO Memory Dashboard</h1>
  <a href="/ui">← Live Engine UI</a>
  <label style="font-size:12px;color:var(--mut)">User: <input id="uid" value="default" style="width:110px"></label>
  <button class="btn-ok" onclick="cmd('/sleep')">/sleep</button>
  <button class="btn-warn" onclick="cmd('/wake')">/wake</button>
  <button onclick="cmd('/reflect')">/reflect</button>
  <button onclick="cmd('/ruminate')">/ruminate</button>
  <button onclick="cmd('/meditate')">/meditate</button>
  <button onclick="cmd('/dream')">/dream</button>
  <button onclick="refresh()">更新</button>
  <span id="err" style="color:var(--bad);margin-left:auto;font-size:12px"></span>
</header>
<main>
  <div class="kpis" id="kpis"></div>
  <div class="panel">
    <h2>スラッシュコマンド実行（/reflect /ruminate /meditate /dream /sleep /wake /brain /memory /forget /skills /hypotheses /memory-stats）</h2>
    <div class="bar">
      <input id="cmdline" placeholder="/memory-stats または /memory search kv" style="flex:1;min-width:260px">
      <button onclick="runCmd()">実行</button>
    </div>
    <pre id="cmdout" style="max-height:140px">(コマンド出力)</pre>
  </div>
  <div class="grid2">
    <div class="panel">
      <h2>記憶一覧（クリックで本文・出典イベント詳細へ）
        <select id="sec" onchange="refresh()">
          <option value="">すべて</option><option value="principles">principles</option><option value="knowledge">knowledge</option>
          <option value="experiments">experiments</option><option value="failures">failures</option><option value="decisions">decisions</option>
          <option value="hypotheses">hypotheses</option><option value="hardware">hardware</option><option value="rules">rules</option>
          <option value="codebase">codebase</option><option value="archive">archive</option>
        </select>
      </h2>
      <div style="max-height:360px;overflow:auto">
        <table><thead><tr><th>Slug</th><th>Status</th><th>HW/Proj</th><th>Reads/OK</th></tr></thead><tbody id="notes"></tbody></table>
      </div>
    </div>
    <div class="panel">
      <h2>選択中の記憶：編集・固定・無効化・復元・出典トレース</h2>
      <div id="selTitle" style="font-weight:600;margin-bottom:6px;color:var(--acc)">(左の一覧から選択)</div>
      <div class="bar" id="selActions" style="display:none">
        <button class="btn-ok" onclick="noteAct('save')">保存</button>
        <button onclick="noteAct('pin')">固定/解除</button>
        <button class="btn-warn" onclick="noteAct('disable')">無効化/有効化</button>
        <button onclick="noteAct('archive')">アーカイブ</button>
        <button class="btn-ok" onclick="noteAct('restore')">復元</button>
        <button class="btn-bad" onclick="noteAct('delete')">削除</button>
      </div>
      <textarea id="selBody" rows="8" style="width:100%;font-family:ui-monospace,monospace;font-size:12px" placeholder="Markdown 本文"></textarea>
      <h2 style="margin-top:10px">出典・根拠イベント（クリックで L2 会話ログへ遡及）</h2>
      <div id="selSources" style="font-size:12px;margin-bottom:6px;color:var(--mut)">-</div>
      <pre id="evDetail" style="max-height:130px">(出典イベントをクリックすると原ログを表示)</pre>
    </div>
  </div>
  <div class="grid2">
    <div class="panel"><h2>発見された矛盾・仮説（Hypotheses / Conflicts）</h2><pre id="conflicts">-</pre></div>
    <div class="panel"><h2>Skill バージョン状況（active / candidates / rejected）</h2><pre id="skills">-</pre></div>
  </div>
</main>
<script>
const $=id=>document.getElementById(id);let curNote=null,dash=null;
async function api(url,opt){const r=await fetch(url,opt);const t=await r.text();try{return {st:r.status,j:JSON.parse(t)}}catch{return {st:r.status,j:{raw:t}}}}
function kpi(l,v,s){return `<div class="k"><small>${l}</small><b>${v}</b><small>${s||''}</small></div>`}
async function refresh(){
  const u=encodeURIComponent($('uid').value||'default'), sec=encodeURIComponent($('sec').value||'');
  const {st,j}=await api(`/v1/memory/dashboard?user_id=${u}&section=${sec}`);
  if(st!==200){$('err').textContent=j.error||'failed';return}
  $('err').textContent=''; dash=j;
  const b=j.brain||{}, sl=j.sleep||{};
  $('kpis').innerHTML=
    kpi('Sleep 状態', sl.state||'OFF', `idle ${(sl.idle_s||0).toFixed(0)}s / 中断 ${sl.preemptions||0}`)
   +kpi('記憶総数', b.notes||0, `verified ${b.verified_notes||0} / disputed ${b.disputed_notes||0}`)
   +kpi('原則 / 仮説 / 矛盾', `${b.principles||0} / ${b.hypotheses||0} / ${(j.conflicts||[]).length}`, `archive ${b.archive||0} / pinned ${b.pinned_notes||0}`)
   +kpi('Skills', `${(j.skills_active||[]).length} active`, `cand ${(j.skills_candidates||[]).length} / rej ${(j.skills_rejected||[]).length}`)
   +kpi('Reflect / BG トークン', `${sl.reflect_tokens||0} / ${sl.bg_tokens_total||0}`, `BG推論 ${(sl.bg_inference_s||0).toFixed(1)}s`)
   +kpi('L2 履歴 / VRAM', `${j.episodic_events||0} ev`, `${((j.gpu_mem_used||0)/2**30).toFixed(1)} GiB`);
  $('notes').innerHTML=(j.notes||[]).map(n=>`<tr class="row" onclick="openNote('${n.slug}')"><td>${n.pinned?'📌 ':''}${n.disabled?'🚫 ':''}${n.slug}</td><td><span class="pill st-${n.status}">${n.status}</span></td><td>${n.hardware||''} ${n.project||''}</td><td>${n.reads||0}/${n.success||0}</td></tr>`).join('')||'<tr><td colspan=4 style="color:var(--mut)">記憶がありません</td></tr>';
  $('conflicts').textContent=`[Conflicts (${(j.conflicts||[]).length})]\n`+(j.conflicts||[]).map(c=>`- ${c[0]} <-> ${c[1]}`).join('\n')
    +`\n\n[Hypotheses (${(j.hypotheses||[]).length})]\n`+(j.hypotheses||[]).map(h=>`- [[${h.slug}]] (${h.status}) ${h.title}`).join('\n');
  $('skills').textContent=`[Active]\n`+(j.skills_active||[]).map(s=>'- '+s).join('\n')
    +`\n\n[Candidates]\n`+(j.skills_candidates||[]).map(s=>'- '+s).join('\n')
    +`\n\n[Rejected]\n`+(j.skills_rejected||[]).map(s=>'- '+s).join('\n');
}
async function openNote(slug){
  const u=encodeURIComponent($('uid').value||'default');
  const {st,j}=await api(`/v1/brain/note?user_id=${u}&slug=${encodeURIComponent(slug)}`);
  if(st!==200)return;
  curNote=j; $('selTitle').textContent=`[[${j.slug}]] (${j.status}, scope=${j.scope}, id=${j.id||''})`;
  $('selBody').value=j.content||''; $('selActions').style.display='flex';
  const srcs=j.sources||[];
  $('selSources').innerHTML=srcs.length?srcs.map(s=>`<button style="margin:2px;font-size:11px" onclick="showEv(${s.event_id||0},'${s.session_id||''}')">sess:${s.session_id} ev#${s.event_id} (${s.kind})</button>`).join(''):'出典イベント記録なし';
}
async function showEv(evId,sess){
  const u=encodeURIComponent($('uid').value||'default');
  const url=evId?`/v1/memory/history?user_id=${u}&mode=read&event_id=${evId}`:`/v1/memory/history?user_id=${u}&mode=session&q=${encodeURIComponent(sess)}`;
  const {j}=await api(url); $('evDetail').textContent=JSON.stringify(j,null,2);
}
async function noteAct(act){
  if(!curNote)return; const u=$('uid').value||'default';
  if(act==='save'){await api('/v1/brain/note',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:u,slug:curNote.slug,content:$('selBody').value})});}
  else if(act==='delete'){await api(`/v1/brain/note?user_id=${encodeURIComponent(u)}&slug=${encodeURIComponent(curNote.slug)}`,{method:'DELETE'});curNote=null;$('selActions').style.display='none';}
  else{await api('/v1/memory/note/action',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:u,slug:curNote.slug,action:act,value:act==='pin'?!curNote.pinned:act==='disable'?!curNote.disabled:true})});}
  await refresh(); if(curNote)await openNote(curNote.slug);
}
async function cmd(c){$('cmdline').value=c;await runCmd();}
async function runCmd(){
  const u=$('uid').value||'default', c=$('cmdline').value.trim(); if(!c)return;
  const {j}=await api('/v1/memory/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user_id:u,command:c})});
  $('cmdout').textContent=typeof j.output==='string'?j.output:JSON.stringify(j,null,2);
  refresh();
}
refresh(); setInterval(refresh,5000);
</script></body></html>)HTML";
