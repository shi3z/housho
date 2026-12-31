// GET /ui: the live view of what housho is doing (one page, no dependencies). It polls /v1/live (every context with its state and
// owner) and /v1/stats (counters, GPU, memory) once a second and draws: a cell per sequence (colour = what it is doing right now),
// tokens per second for decode and prefill, the step rate, GPU and K/V memory, and a table of the busy contexts.
static const char * kLiveUi = R"HTML(<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>housho live</title>
<style>
:root{--bg:#0f1318;--panel:#171d25;--line:#263040;--tx:#d9e1ec;--mut:#8896a8;--pre:#f0a030;--dec:#37c47a;--que:#e6d35a;--wait:#e0524f;--pfx:#a779e0;--idle:#3b4a5e;--free:#1b222c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.45 -apple-system,"Segoe UI","Hiragino Sans","Noto Sans JP",sans-serif}
header{display:flex;gap:16px;align-items:baseline;padding:12px 20px;border-bottom:1px solid var(--line)}
h1{font-size:17px;margin:0}header span{color:var(--mut)}#err{color:var(--wait);margin-left:auto}
main{padding:16px 20px;display:grid;gap:16px;max-width:1500px;margin:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.k{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px}
.k b{display:block;font-size:24px;font-variant-numeric:tabular-nums;line-height:1.2}.k small{color:var(--mut)}
.k i{display:block;height:5px;background:var(--free);border-radius:3px;margin-top:6px;overflow:hidden}.k i u{display:block;height:100%;background:var(--dec)}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.panel h2{font-size:13px;margin:0 0 8px;color:var(--mut);font-weight:600}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(22px,1fr));gap:3px}
.c{aspect-ratio:1;border-radius:4px;background:var(--free);position:relative;overflow:hidden}
.c.pre{background:#4a3513}.c.dec{background:#16402b}.c.que{background:#4a4416}.c.wait{background:#4d1f1e}.c.pfx{background:#3a2a52}.c.idle{background:var(--idle)}.c.dorm{background:#2a3442}
.c u{position:absolute;left:0;bottom:0;height:100%;opacity:.95}.c.pre u{background:var(--pre)}.c.dec u{background:var(--dec);opacity:.55}.c.que u,.c.wait u,.c.pfx u{display:none}
.c.que{background:var(--que)}.c.wait{background:var(--wait)}.c.pfx{background:var(--pfx)}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin-top:10px;color:var(--mut);font-size:12px}.legend s{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px;text-decoration:none}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:900px){.two{grid-template-columns:1fr}}
canvas{width:100%;height:150px;display:block}
table{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--mut);font-weight:600}
td.n{text-align:right}.bar{display:inline-block;width:90px;height:7px;background:var(--free);border-radius:4px;vertical-align:middle;overflow:hidden}.bar u{display:block;height:100%;background:var(--pre)}
.tag{padding:1px 7px;border-radius:9px;font-size:11.5px;color:#101418}.t-pre{background:var(--pre)}.t-dec{background:var(--dec)}.t-que{background:var(--que)}.t-wait{background:var(--wait)}.t-pfx{background:var(--pfx)}.t-idle{background:#7d8da3}
.st{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:10px}.sc{background:#10161d;border:1px solid var(--line);border-radius:6px;padding:8px 10px;min-height:70px}.sc b{font-size:12px;color:var(--mut);font-weight:600;display:block;margin-bottom:4px}
.sc p{margin:0;font:12.5px/1.5 ui-monospace,Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-all;color:#cfe8d8}.sc p em{font-style:normal;color:#e6d35a}.sc p mark{background:#37c47a;color:#08140d;border-radius:2px;padding:0 1px}
</style></head><body>
<div style="background:#3a2f12;color:#f0d28a;padding:6px 20px;font-size:12.5px">注意 / Notice: this page shows the decoded text of running conversations (including site visitors' when served from the same server). Set HOUSHO_LIVE_HIDE_TEXT=1 to hide it.</div>
<header><h1>housho live</h1><a href="/ui/memory" style="color:#5b9cf6;text-decoration:none;font-size:13px">Memory Dashboard →</a><span id="sub">接続中…</span><span id="err"></span></header>
<main>
<div class="kpis" id="kpis"></div>
<div class="panel"><h2>シーケンス(1マス = 1コンテキスト)</h2><div id="grid"></div>
<div class="legend"><span><s style="background:var(--pre)"></s>プリフィル(明るさ=進み具合)</span><span><s style="background:var(--dec)"></s>デコード(生成中)</span><span><s style="background:var(--que)"></s>順番待ち</span><span><s style="background:var(--wait)"></s>メモリ待ち</span><span><s style="background:var(--pfx)"></s>共通プレフィックス待ち</span><span><s style="background:var(--idle)"></s>保持(ジョブなし)</span><span><s style="background:var(--free)"></s>空き</span></div></div>
<div class="two"><div class="panel"><h2>トークン/秒(過去2分)</h2><canvas id="cv1" width="700" height="150"></canvas></div>
<div class="panel"><h2>最初のトークンまで(TTFT)の分布</h2><canvas id="cv2" width="700" height="150"></canvas></div></div>
<div class="panel"><h2>いまデコードされているトークン(各コンテキストの直近80トークン)</h2><div id="streams"></div></div>
<div class="panel"><h2>動いているコンテキスト</h2><table><thead><tr><th>seq</th><th>状態</th><th>持ち主</th><th class=n>評価済み</th><th class=n>残り</th><th>進み</th><th class=n>生成</th><th class=n>経過</th></tr></thead><tbody id="rows"></tbody></table></div>
</main>
<script>
const $=id=>document.getElementById(id);let prev=null,hist=[],cells=[];
const fmt=n=>n>=1e6?(n/1e6).toFixed(2)+'M':n>=1e3?(n/1e3).toFixed(1)+'k':String(Math.round(n));
function cls(c){
  if(!c.job)return c.tier===3?'dorm':'idle';
  if(c.mem_wait||c.mem_deferred)return 'wait';
  if(c.prefix_wait)return 'pfx';
  if(!c.admitted)return 'que';
  return (c.decoding&&c.pending<=1)?'dec':'pre';
}
const NAME={pre:'プリフィル',dec:'デコード',que:'順番待ち',wait:'メモリ待ち',pfx:'プレフィックス待ち',idle:'保持',dorm:'保持(待機長)'};
function owner(c){const o=c.owner;if(!o)return '-';return o.kind==='chat'?'chat '+o.name.slice(0,22):'agent '+o.name.slice(0,10)+'#'+o.agent+(o.task?' '+o.task.slice(0,18):'');}
function spark(cv,series,colors,max){const g=cv.getContext('2d'),w=cv.width,h=cv.height;g.clearRect(0,0,w,h);g.strokeStyle='#263040';g.lineWidth=1;for(let i=1;i<4;i++){g.beginPath();g.moveTo(0,h*i/4);g.lineTo(w,h*i/4);g.stroke()}
 g.fillStyle='#8896a8';g.font='11px sans-serif';g.fillText(fmt(max),4,12);
 series.forEach((s,k)=>{g.strokeStyle=colors[k];g.lineWidth=2;g.beginPath();s.forEach((v,i)=>{const x=i/(120-1)*w,y=h-4-(h-8)*v/max;i?g.lineTo(x,y):g.moveTo(x,y)});g.stroke()})}
function bars(cv,counts,labels){const g=cv.getContext('2d'),w=cv.width,h=cv.height;g.clearRect(0,0,w,h);const m=Math.max(1,...counts),bw=w/counts.length;
 counts.forEach((n,i)=>{const bh=(h-30)*n/m;g.fillStyle='#37c47a';g.fillRect(i*bw+2,h-18-bh,bw-4,bh);g.fillStyle='#8896a8';g.font='10px sans-serif';if(n)g.fillText(n,i*bw+3,h-22-bh);if(i%2==0)g.fillText(labels[i],i*bw+2,h-4)})}
function kpi(id,label,val,sub,frac){return `<div class="k"><small>${label}</small><b>${val}</b><small>${sub||''}</small>${frac==null?'':`<i><u style="width:${Math.min(100,frac*100)}%"></u></i>`}</div>`}
async function tick(){
 try{
  const [L,S]=await Promise.all([fetch('/v1/live',{cache:'no-store'}).then(r=>r.json()),fetch('/v1/stats',{cache:'no-store'}).then(r=>r.json())]);
  $('err').textContent='';const now=performance.now();
  let dr=0,pr=0,sr=0;
  if(prev){const dt=(now-prev.t)/1000;dr=(S.decode_tokens-prev.d)/dt;pr=(S.prefill_tokens-prev.p)/dt;sr=(S.steps-prev.s)/dt}
  prev={t:now,d:S.decode_tokens,p:S.prefill_tokens,s:S.steps};hist.push([Math.max(0,dr),Math.max(0,pr)]);if(hist.length>120)hist.shift();
  const by={};let n={pre:0,dec:0,que:0,wait:0,pfx:0,idle:0,dorm:0};
  L.contexts.forEach(c=>{c.k=cls(c);n[c.k]++;by[c.seq]=c});
  const N=Math.max(L.n_seq,...L.contexts.map(c=>c.seq+1),1);
  if(cells.length!==N){$('grid').innerHTML='';cells=[];for(let i=0;i<N;i++){const d=document.createElement('div');d.className='c';d.innerHTML='<u></u>';$('grid').appendChild(d);cells.push(d)}}
  for(let i=0;i<N;i++){const c=by[i],d=cells[i];if(!c){d.className='c';d.title='seq '+i+': 空き';d.firstChild.style.width='0';continue}
   d.className='c '+c.k;const tot=c.evaluated+c.pending;d.firstChild.style.width=(c.k==='pre'?(tot?100*c.evaluated/tot:0):0)+'%';
   d.firstChild.style.height='100%';d.title=`seq ${i} ${NAME[c.k]}\n${owner(c)}\n評価済み ${c.evaluated} / 残り ${c.pending} / 生成 ${c.generated}`}
  const busy=n.pre+n.dec,kvu=S.kv_total_positions-S.kv_free_positions;
  $('kpis').innerHTML=kpi('','デコード',fmt(dr)+' tok/s',n.dec+' 本が生成中')+kpi('','プリフィル',fmt(pr)+' tok/s',n.pre+' 本が読み込み中')
   +kpi('','待ち',n.que+n.wait+n.pfx,`順番 ${n.que} / メモリ ${n.wait} / 共通 ${n.pfx}`)
   +kpi('','コンテキスト',L.contexts.length+' / '+N,`席 ${L.places_used}/${L.places}、保持 ${n.idle+n.dorm}`,L.contexts.length/N)
   +kpi('','KVメモリ',fmt(kvu)+' tok',`空き ${fmt(S.kv_free_positions)} / ${fmt(S.kv_total_positions)}`,kvu/S.kv_total_positions)
   +kpi('','GPU',Math.round(S.gpu_util)+'%',`${Math.round(S.gpu_power_w)} W・${Math.round(S.gpu_temp_c)}℃・${(S.gpu_mem_used/2**30).toFixed(1)} GiB`,S.gpu_util/100)
   +kpi('','ステップ',sr.toFixed(1)+' /s',sr>0?`1ステップ ≈ ${Math.round(1000/sr)} ms`:'')
   +kpi('','累計',fmt(S.decode_tokens)+' 生成',fmt(S.prefill_tokens)+' 読込・キャッシュ命中 '+fmt(S.cached_tokens));
  $('sub').textContent=`稼働 ${Math.floor(S.uptime_s/60)} 分・${S.architecture}・最大 ${N} 本並列(--seqs)`;
  const act=L.contexts.filter(c=>c.job).sort((a,b)=>b.job_age_s-a.job_age_s).slice(0,40);
  $('rows').innerHTML=act.map(c=>{const tot=c.evaluated+c.pending,p=c.k==='pre'&&tot?100*c.evaluated/tot:(c.k==='dec'?100:0);
   return `<tr><td>${c.seq}</td><td><span class="tag t-${c.k}">${NAME[c.k]}</span></td><td>${owner(c)}</td><td class=n>${fmt(c.evaluated)}</td><td class=n>${c.k==='dec'?'-':fmt(c.pending)}</td><td><span class="bar"><u style="width:${p}%"></u></span></td><td class=n>${c.generated}</td><td class=n>${c.job_age_s.toFixed(1)} s</td></tr>`}).join('')||'<tr><td colspan=8 style="color:var(--mut)">いま動いているジョブはありません</td></tr>';
  const esc=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  const dec=L.contexts.filter(c=>c.job&&c.tail).sort((a,b)=>b.generated-a.generated).slice(0,24);
  $('streams').className='st';$('streams').innerHTML=dec.map(c=>{const raw=c.tail,cut=Math.max(0,raw.length-12);
   const s=esc(raw.slice(0,cut)).replace(/(&lt;\|[^|]*?\|&gt;)/g,'<em>$1</em>')+'<mark>'+esc(raw.slice(cut))+'</mark>';
   return `<div class="sc"><b>seq ${c.seq} ・ ${owner(c)} ・ 生成 ${c.generated} トークン</b><p>${s}</p></div>`}).join('')||'<div style="color:var(--mut)">いま生成中のコンテキストはありません</div>';
  spark($('cv1'),[hist.map(h=>h[0]),hist.map(h=>h[1])],['#37c47a','#f0a030'],Math.max(100,...hist.map(h=>Math.max(h[0],h[1]))));
  const e=S.wait_hist_edges_s||[],lab=['<'+e[0].toFixed(2)].concat(e.map(x=>x<1?x.toFixed(2):x<10?x.toFixed(1):Math.round(x)+''));
  bars($('cv2'),S.ttft_hist||[],lab);
 }catch(x){$('err').textContent='取得できません: '+x}
}
tick();setInterval(tick,1000);
</script></body></html>)HTML";
