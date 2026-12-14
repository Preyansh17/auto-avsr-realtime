"""Score the single-rater a32 annotation (PLAN 8.1a.3): landmark ICC, span agreement, 2AFC deception. Pure python, tiny."""
import csv, json, math, statistics as st, sys
A = "/scratch/pa2753/synvid/a32/annot"
key, ak = json.load(open(f"{A}/key/key.json")), json.load(open(f"{A}/key/afc_key.json"))
rows = list(csv.DictReader(open(f"{A}/answers/a32_annot_PA.csv"))); afc = list(csv.DictReader(open(f"{A}/answers/a32_afc_PA.csv")))
d = lambda p, q: math.dist(p, q)
def icc31(x, y):  # two-way mixed, consistency, single measure
    n = len(x); m = [(a + b) / 2 for a, b in zip(x, y)]; g = st.mean(m)
    msr = 2 * sum((v - g) ** 2 for v in m) / (n - 1)
    mx, my = st.mean(x), st.mean(y)
    mse = sum((a - v - (mx - g)) ** 2 + (b - v - (my - g)) ** 2 for a, b, v in zip(x, y, m)) / (n - 1)
    return (msr - mse) / (msr + mse)
def pear(x, y): return st.correlation(x, y)
out = {}
H, P, G = [], [], []
for r in rows:
    k = key[r["code"]]
    if k["type"] != "lm": continue
    p = json.loads(r["pts"])
    if len(p) < 4: continue
    w = d(p[0], p[1]); H.append(d(p[2], p[3]) / w if w else 0); P.append(k["pred_inner"]); G.append(k["real"])
for name, sel in (("all", lambda g: True), ("real", lambda g: g), ("gen", lambda g: not g)):
    x = [h for h, g in zip(H, G) if sel(g)]; y = [q for q, g in zip(P, G) if sel(g)]
    out[f"lm_{name}"] = dict(n=len(x), icc=round(icc31(x, y), 3), r=round(pear(x, y), 3), mean_human=round(st.mean(x), 3), mean_auto=round(st.mean(y), 3))
sp = []
for r in rows:
    k = key[r["code"]]
    if k["type"] != "span" or r["start"] == "" or r["end"] == "": continue
    s, e = int(r["start"]), int(r["end"]); ps, pe = k["pred_span"]
    sp.append(dict(real=k["real"], ds=ps - s, de=pe - e))
for name, sel in (("all", lambda g: True), ("real", lambda g: g), ("gen", lambda g: not g)):
    z = [v for v in sp if sel(v["real"])]
    if not z: continue
    out[f"span_{name}"] = dict(n=len(z), start_within3=round(sum(abs(v["ds"]) <= 3 for v in z) / len(z), 3),
        end_within3=round(sum(abs(v["de"]) <= 3 for v in z) / len(z), 3), median_start_err=st.median(v["ds"] for v in z),
        median_end_err=st.median(v["de"] for v in z), auto_before_human=round(sum(v["ds"] <= 0 for v in z) / len(z), 3))
res = {}
for r in afc:
    k = ak[r["code"]]; grp = k.get("recipe", "attention")
    if not r["pick"]: continue
    ok = r["pick"] == k["real_side"]; rs = r["rate_left"] if k["real_side"] == "left" else r["rate_right"]
    gs = r["rate_right"] if k["real_side"] == "left" else r["rate_left"]
    z = res.setdefault(grp, dict(n=0, correct=0, rate_real=[], rate_gen=[])); z["n"] += 1; z["correct"] += ok
    if rs: z["rate_real"].append(int(rs))
    if gs: z["rate_gen"].append(int(gs))
for g, z in res.items():
    n = z["n"]; acc = z["correct"] / n; lo = acc - 1.96 * math.sqrt(acc * (1 - acc) / n)
    out[f"afc_{g}"] = dict(n=n, spotted_real=round(acc, 3), fooled=round(1 - acc, 3), ci95=[round(max(0, lo), 2), round(min(1, 2 * acc - lo), 2)],
        rate_real=round(st.mean(z["rate_real"]), 2) if z["rate_real"] else None, rate_gen=round(st.mean(z["rate_gen"]), 2) if z["rate_gen"] else None)
json.dump(out, open(f"{A}/answers/score.json", "w"), indent=1); print(json.dumps(out, indent=1))
