"""Make a readable page of the data: each question with its correct passages, tables drawn as tables.

    uv run python -m experiments.multihiertt.view_data data_viewer.html          dev questions, both datasets
    uv run python -m experiments.multihiertt.view_data data_viewer.html --all    also the test questions

Open the file in a browser. It works offline. Do not commit it: it contains the data.
"""
import json
import sys

from experiments.multihiertt.score import load
from experiments.multihiertt.text import aligned_to_pipes, blocks, clean

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Question and passage viewer</title><style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d2329;--soft:#5d6873;--line:#d9dde1;--pick:#e3edf7;--hit:#ffe9a3;--hitink:#1d2329}
@media(prefers-color-scheme:dark){:root{--bg:#15181b;--card:#1e2327;--ink:#e6e9ec;--soft:#9aa5af;--line:#353c43;--pick:#273a4d;--hit:#6b5614;--hitink:#fff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,sans-serif;display:grid;grid-template-columns:340px 1fr;height:100vh}
aside{border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0}.bar{padding:12px;display:grid;gap:8px;border-bottom:1px solid var(--line)}
select,input,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:7px 9px;width:100%}
#list{overflow:auto;flex:1}#list button{display:block;text-align:left;border:0;border-bottom:1px solid var(--line);border-radius:0;background:none;cursor:pointer}
#list button[aria-current=true]{background:var(--pick)}small{color:var(--soft)}main{overflow:auto;padding:24px;min-width:0}
h1{font-size:21px;line-height:1.35;margin:0 0 4px;max-width:70ch}article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:16px 18px;margin:18px 0}
h2{font-size:15px;margin:0 0 8px}p{max-width:80ch;margin:8px 0;overflow-wrap:anywhere}.wrap{overflow-x:auto;margin:12px 0}
table{border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}td{border:1px solid var(--line);padding:4px 9px;text-align:right;white-space:nowrap}
td:first-child{text-align:left;white-space:normal;min-width:180px}mark{background:var(--hit);color:var(--hitink);border-radius:2px}
@media(max-width:760px){body{display:block;height:auto}aside{border-right:0}#list{max-height:38vh}main{padding:16px}}
</style></head><body><aside><div class="bar"><select id="set" aria-label="Dataset"></select>
<input id="find" type="search" placeholder="Find in questions and passages" aria-label="Find"><small id="count"></small></div><div id="list"></div></aside><main id="main"></main>
<script id="data" type="application/json">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),$=i=>document.getElementById(i),el=(t,x)=>{const e=document.createElement(t);if(x!=null)e.textContent=x;return e};
const STOP=new Set('a an the of in on at for to from by with and or is are was were be do does did what which when where how who that this it its as if than there will would can s much many'.split(' '));
let cur=0,shown=[];
function marked(parent,text,words){const parts=text.split(/([A-Za-z0-9]+)/);let run='';
 for(const p of parts){if(words.has(p.toLowerCase())){parent.append(run);run='';parent.append(el('mark',p))}else run+=p}parent.append(run)}
function show(q){const m=$('main');m.replaceChildren(el('h1',q.q));const n=q.p.length;
 m.append(el('small',`${n} correct passage${n>1?'s':''}. Words from the question are highlighted.`));
 const words=new Set((q.q.toLowerCase().match(/[a-z0-9]+/g)||[]).filter(w=>!STOP.has(w)));
 q.p.forEach((blocks,i)=>{const a=el('article');a.append(el('h2',`Correct passage ${i+1} of ${n}`));
  for(const [kind,rows] of blocks){if(kind==='table'){const w=el('div'),t=el('table');w.className='wrap';w.tabIndex=0;
    for(const r of rows){const tr=el('tr');for(const c of r){const td=el('td');marked(td,c,words);tr.append(td)}t.append(tr)}w.append(t);a.append(w)}
   else for(const l of rows)if(l.trim()){const p=el('p');marked(p,l,words);a.append(p)}}
  m.append(a)});m.scrollTop=0}
function list(){const f=$('find').value.toLowerCase(),Q=D[$('set').value];
 shown=Q.filter(q=>!f||(q._t??=(q.q+' '+JSON.stringify(q.p)).toLowerCase()).includes(f));$('count').textContent=`${shown.length} of ${Q.length} questions`;
 $('list').replaceChildren(...shown.map((q,i)=>{const b=el('button',q.q);b.append(el('br'),el('small',`${q.p.length} correct`));b.onclick=()=>pick(i);return b}));
 if(shown.length)pick(0);else $('main').replaceChildren(el('p','No question or passage contains that text.'))}
function pick(i){cur=i;[...$('list').children].forEach((b,j)=>b.setAttribute('aria-current',j===i));show(shown[i])}
for(const k in D)$('set').append(new Option(k,k));$('set').onchange=list;$('find').oninput=list;list();
</script></body></html>"""


def build(everything=False):
    out = {}
    for title, name in (("MultiHiertt", "multiheirtt"), ("ConvFinQA", "convfinqa")):
        corpus, queries, dev, test = load(name)
        fix = lambda t: aligned_to_pipes(clean(t)) if name == "convfinqa" else clean(t)
        rel = {**dev, **test} if everything else dev
        out[title] = [{"q": queries[q], "p": [blocks(t) for t in sorted(fix(corpus[c]) for c in gold)]} for q, gold in rel.items()]
    return out


if __name__ == "__main__":
    data = json.dumps(build("--all" in sys.argv), ensure_ascii=False).replace("<", "\\u003c")
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.write(PAGE.replace("__DATA__", data))
