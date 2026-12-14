"""PLAN 8.1b.8 + 8.1a.1: blinded annotation package for the team session (devcrop env: cv2). Builds files on Torch only;
nothing is viewed by running this. Viewing needs the team-session OK (patient frames stay on Torch).
  lm    200 single frames (100 real: 25 per source; 100 generated: 20 each of zs2, k1a, c4, v4, v7 on B70), 4x upsampled 96 crops.
        Annotator clicks: left corner, right corner, inner upper lip midpoint, inner lower lip midpoint, outer upper, outer lower.
        Compared quantity = inner opening / mouth width (and outer height / width), invariant to the crop's scale.
  span  90 clips (60 real: 15 per source; 30 generated: 10 each of zs2, c4, v7, seed 1, B70): frame strip + slider; annotator marks
        first and last frame with visible articulatory movement.
Codes are random; key.json (truth: source, recipe, predicted ratio / span) stays in a32/annot/key/ and is not opened in the session.
Out: a32/annot/{index.html, items.js, img/}, a32/annot/key/key.json."""
import json, os, random, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

O = C.A32 / "annot"; IMG = O / "img"; KEY = O / "key"
for d in (IMG, KEY): d.mkdir(parents=True, exist_ok=True)
rr = random.Random(20261213)
THR = json.load(open(C.A32 / "instr/instr.json"))["thr"] if (C.A32 / "instr/instr.json").exists() else None
code = lambda: "".join(rr.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))


def loadz(p):
    with np.load(p, allow_pickle=True) as z: return {k: z[k] for k in z.files}


def u8(g): return np.clip(np.rint(g.astype(np.float32)), 0, 255).astype(np.uint8)


refs = [r for r in C.references() if os.path.exists(r["npz"])]
by_src = {s: [r for r in refs if r["src"] == s] for s in ("mac", "iph", "conv", "home")}
gen = {}
for r in C.b70_runs():
    if r["recipe"] in ("zs2", "k1a", "c4", "v4", "v7"):
        for x in C.jl(r["rows"]):
            if os.path.exists(x["npz_path"]) and x.get("valid", True):
                gen.setdefault(r["recipe"], []).append(dict(npz=x["npz_path"], seed=r["seed"], sid=x["sid"], words=x["words"]))
items, key = [], {}

# landmark frames
pick = [(s, r) for s in by_src for r in rr.sample(by_src[s], 8)] + [(g, x) for g in ("zs2", "c4", "v7") for x in rr.sample(gen[g], 10)]
for grp, r in pick:
    z = loadz(r["npz"]); S = C.series(z)
    if S is None: continue
    ok = np.nonzero(~S["miss"])[0]; t = int(rr.choice(list(ok)))
    c = code(); cv2.imwrite(str(IMG / f"{c}.png"), cv2.resize(u8(z["gray96"][t]), (384, 384), interpolation=cv2.INTER_CUBIC))
    items.append(dict(code=c, type="lm", img=f"img/{c}.png"))
    key[c] = dict(type="lm", group=grp, real=grp in by_src, frame=t, pred_inner=float(S["a"][t]), pred_outer=float(S["h"][t]),
                  stored_aperture=float(z["aperture"][t]) if "aperture" in z else None)

# span clips
pick = [(s, r) for s in by_src for r in rr.sample(by_src[s], 4)] + \
       [(g, x) for g in ("zs2", "c4", "v7") for x in rr.sample([y for y in gen[g] if y["seed"] == 1], 5)]
for grp, r in pick:
    z = loadz(r["npz"]); g = u8(z["gray96"]); c = code(); d = IMG / c; d.mkdir(exist_ok=True)
    for i, f in enumerate(g): cv2.imwrite(str(d / f"{i:04d}.png"), f)
    items.append(dict(code=c, type="span", dir=f"img/{c}", frames=len(g)))
    S = C.series(z); span = C.activity(S["a"], THR)[0] if (S is not None and THR) else None
    key[c] = dict(type="span", group=grp, real=grp in by_src, frames=len(g), pred_span=span)

rr.shuffle(items)
(O / "items.js").write_text("const ITEMS = " + json.dumps(items) + ";\n")
json.dump(key, open(KEY / "key.json", "w"), indent=1)
(O / "index.html").write_text("""<!DOCTYPE html><html><head><meta charset="utf-8"><title>a32 annotation</title>
<style>body{font:14px sans-serif;margin:16px}#c{border:1px solid #888;cursor:crosshair}img.f{width:384px;height:384px;image-rendering:auto}
button{margin:4px}</style></head><body>
<h3>a32 blinded annotation (Torch only)</h3><div id="st"></div><div id="ui"></div>
<p><button onclick="prev()">Back</button><button onclick="next()">Next</button><button onclick="dl()">Download CSV</button></p>
<script src="items.js"></script><script>
const LM=["left corner","right corner","inner upper lip (middle)","inner lower lip (middle)"];
let i=0, R=JSON.parse(localStorage.getItem("a32ann")||"{}");
function save(){localStorage.setItem("a32ann",JSON.stringify(R))}
function show(){const it=ITEMS[i], ui=document.getElementById("ui"); R[it.code]=R[it.code]||{};
 document.getElementById("st").textContent=`item ${i+1} / ${ITEMS.length} (${it.type==="lm"?"landmarks":"speech span"})`;
 if(it.type==="lm"){const pts=R[it.code].pts||[]; ui.innerHTML=`<p>Click: <b>${LM[pts.length]||"done"}</b> (${pts.length}/4). <button onclick="R[ITEMS[i].code].pts=[];save();show()">Reset</button></p><canvas id="c" width="384" height="384"></canvas>`;
  const cv=document.getElementById("c"), cx=cv.getContext("2d"), im=new Image(); im.onload=()=>{cx.drawImage(im,0,0);pts.forEach(p=>{cx.fillStyle="red";cx.fillRect(p[0]-2,p[1]-2,5,5)})}; im.src=it.img;
  cv.onclick=e=>{if(pts.length>=4)return;const b=cv.getBoundingClientRect();pts.push([e.clientX-b.left,e.clientY-b.top]);R[it.code].pts=pts;save();show()};}
 else{const s=R[it.code]; ui.innerHTML=`<p>Mark the first and last frame with visible lip movement for speech.</p><img class="f" id="im"><br>
  <input type="range" id="sl" min="0" max="${it.frames-1}" value="${s.cur||0}" style="width:384px"> frame <span id="fn"></span>
  <br><button onclick="mark('start')">Set start</button><button onclick="mark('end')">Set end</button> start: ${s.start??"-"} end: ${s.end??"-"}`;
  const sl=document.getElementById("sl"), f=()=>{const k=+sl.value;s.cur=k;document.getElementById("im").src=`${it.dir}/${String(k).padStart(4,"0")}.png`;document.getElementById("fn").textContent=k};sl.oninput=f;f();}}
function mark(w){const it=ITEMS[i];R[it.code][w]=R[it.code].cur||0;save();show()}
function next(){if(i<ITEMS.length-1){i++;show()}} function prev(){if(i>0){i--;show()}}
function dl(){const who=prompt("Annotator initials");let t="annotator,code,type,start,end,pts\\n";for(const it of ITEMS){const r=R[it.code]||{};t+=`${who},${it.code},${it.type},${r.start??""},${r.end??""},"${JSON.stringify(r.pts||[])}"\\n`}
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));a.download=`a32_annot_${who}.csv`;a.click()}
show();</script></body></html>""")
# ---------------------------------------------------------------- 2AFC + rating (8.1b.11, 8.1a.3): zs2 / c4 / v7 seed 1, 40 sentences
AF = O / "afc"; (AF / "img").mkdir(parents=True, exist_ok=True)
real = {x["sid"]: x for r in C.b70_runs() if r["recipe"] == "real" for x in C.jl(r["rows"])}
g1 = {rec: {x["sid"]: x for x in gen[rec] if x["seed"] == 1} for rec in ("c4", "v7")}
common = sorted(s for s in real if all(s in g1[k] for k in g1))
sents = rr.sample(common, min(20, len(common))); dirs = {}


def frames_dir(npz, shuffle=False):
    k = (npz, shuffle)
    if k in dirs: return dirs[k]
    g = u8(loadz(npz)["gray96"])
    if shuffle: g = g[rr.sample(range(len(g)), len(g))]
    c = code(); d = AF / "img" / c; d.mkdir(exist_ok=True)
    for i, f in enumerate(g): cv2.imwrite(str(d / f"{i:04d}.png"), cv2.resize(f, (256, 256), interpolation=cv2.INTER_CUBIC))
    dirs[k] = (f"img/{c}", len(g)); return dirs[k]


afc, afkey = [], {}
for rec in g1:
    for s in sents:
        rd, gd = frames_dir(real[s]["npz_path"]), frames_dir(g1[rec][s]["npz"]); left_real = rr.random() < 0.5
        L_, R_ = (rd, gd) if left_real else (gd, rd); c = code()
        afc.append(dict(code=c, text=real[s]["transcript"], left=L_[0], nl=L_[1], right=R_[0], nr=R_[1]))
        afkey[c] = dict(kind="pair", recipe=rec, sid=s, real_side="left" if left_real else "right")
for s in rr.sample(sents, 4):
    rd, sd = frames_dir(real[s]["npz_path"]), frames_dir(real[s]["npz_path"], shuffle=True); left_real = rr.random() < 0.5
    L_, R_ = (rd, sd) if left_real else (sd, rd); c = code()
    afc.append(dict(code=c, text=real[s]["transcript"], left=L_[0], nl=L_[1], right=R_[0], nr=R_[1]))
    afkey[c] = dict(kind="attention", sid=s, real_side="left" if left_real else "right")
rr.shuffle(afc)
(AF / "items.js").write_text("const ITEMS = " + json.dumps(afc) + ";\n")
json.dump(afkey, open(KEY / "afc_key.json", "w"), indent=1)
(AF / "index.html").write_text("""<!DOCTYPE html><html><head><meta charset="utf-8"><title>a32 2AFC</title>
<style>body{font:14px sans-serif;margin:16px}img{width:256px;height:256px;margin:4px;border:1px solid #888}td{text-align:center;vertical-align:top}</style>
</head><body><h3>Which clip is the patient's real recording? (Torch only)</h3><div id="st"></div><p id="tx"></p>
<table><tr><td><img id="L"><br>Left</td><td><img id="R"><br>Right</td></tr></table>
<p><button id="pb" onclick="play()">Play both</button> <b>Real one:</b> <button onclick="pick('left')">Left</button><button onclick="pick('right')">Right</button>
<span id="pk"></span></p><p>Do the mouth movements fit the sentence? (1 = not at all, 5 = fully)<br>
Left: <span id="rl"></span><br>Right: <span id="rrr"></span></p>
<p><button onclick="prev()">Back</button><button onclick="next()">Next</button><button onclick="dl()">Download CSV</button></p>
<script src="items.js"></script><script>
let i=0,timer=null,R=JSON.parse(localStorage.getItem("a32afc")||"{}");const save=()=>localStorage.setItem("a32afc",JSON.stringify(R));
const fr=(d,k)=>`${d}/${String(k).padStart(4,"0")}.png`;
function rating(side,el){const it=ITEMS[i];let h="";for(let v=1;v<=5;v++)h+=`<button style="font-weight:${(R[it.code]||{})[side]==v?"bold":"normal"}" onclick="rate('${side}',${v})">${v}</button>`;document.getElementById(el).innerHTML=h}
function show(){const it=ITEMS[i];R[it.code]=R[it.code]||{};document.getElementById("st").textContent=`item ${i+1} / ${ITEMS.length}`;
 document.getElementById("tx").innerHTML=`Sentence: <b>${it.text}</b>`;document.getElementById("L").src=fr(it.left,0);document.getElementById("R").src=fr(it.right,0);
 document.getElementById("pk").textContent=R[it.code].pick?` chosen: ${R[it.code].pick}`:"";rating("rl_","rl");rating("rr_","rrr");load(it);load(ITEMS[i+1])}
const C={};function load(it){if(!it)return null;if(C[it.code])return C[it.code];const mk=(d,n)=>Array.from({length:n},(_,k)=>{const im=new Image();im.src=fr(d,k);return im});
 const o={L:mk(it.left,it.nl),R:mk(it.right,it.nr)};o.ready=Promise.all([...o.L,...o.R].map(im=>im.decode().catch(()=>0)));C[it.code]=o;return o}
async function play(){const it=ITEMS[i],o=load(it);clearInterval(timer);const b=document.getElementById("pb");b.textContent="loading...";await o.ready;if(ITEMS[i]!==it)return;b.textContent="Play both";
 const cL=document.getElementById("L"),cR=document.getElementById("R");let k=0,n=Math.max(it.nl,it.nr);
 timer=setInterval(()=>{cL.src=o.L[Math.min(k,it.nl-1)].src;cR.src=o.R[Math.min(k,it.nr-1)].src;k++;if(k>=n+12)k=0},40);load(ITEMS[i+1])}
function pick(s){R[ITEMS[i].code].pick=s;save();show()} function rate(s,v){R[ITEMS[i].code][s]=v;save();show()}
function next(){clearInterval(timer);if(i<ITEMS.length-1){i++;show()}} function prev(){clearInterval(timer);if(i>0){i--;show()}}
function dl(){const who=prompt("Annotator initials");let t="annotator,code,pick,rate_left,rate_right\\n";for(const it of ITEMS){const r=R[it.code]||{};t+=`${who},${it.code},${r.pick||""},${r.rl_||""},${r.rr_||""}\\n`}
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));a.download=`a32_afc_${who}.csv`;a.click()}
show();</script></body></html>""")
print("afc items", len(afc), "sentences", len(sents))
print("items", len(items), "lm", sum(1 for x in items if x["type"] == "lm"), "span", sum(1 for x in items if x["type"] == "span"))
