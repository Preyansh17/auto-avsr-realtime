#!/usr/bin/env python3
"""PLAN 7.26b readout of the B-port (the 7.24 arm table re-trained on base B = T0 recipe + the 296 v3.4 trall rows, on
BigPurple). One a23_chain.py fp32 run over every soup (bport_read.sbatch), then the 7.24a rules with the B reference.
Counts only.

B reference = per-clip mean of TRall (Torch, seeds 1/3/7/42) and TRallR2 (BigPurple, seeds 2/4/5/6). Arms are B_<7.24 arm>.
Offline clause uses the 198 read clips WITHOUT test57 (a21_v34_test is the trall session; 7.26).
  screen (as 7.24a): B arm chain total <= Bref - 6 (point) -> replicate (seeds 2/4/5/6). harm: two-sided CI lower > 0.
  confirmed (when B_<arm>R2 exists): R2 <= Bref - 8 AND one-sided 95 % upper < 0; mean plain(R1, R2) <= Bref plain;
     offline-198 plain(R2) <= Bref offline-198 mean + 1.5.
  R: per LR, B_D30_lr - B_T0_lr <= -7 -> replicate both; val LR over {1e-5, 2e-5, 4e-5} with 2e-5 = Bref (T0 family) and
     B_D30_1k2 (D30 family); spread = max(val65 max-min over the B ref soups, over the four Torch T0 soups).
  S stage A (descriptive): B_T0_3k (mean of its two soups) - Bref; B_D30_1k2_3k - B_T0_3k; B_T0_2k1 - B_T0_3k.
  cross-base (descriptive, when the T0-base soup is in the same chain run): (B_x - Bref) - (x - T0ref) per clip, and B_x - x.
W3 dose is not ported (no B_D10_1k2). usage: bport_read.py --chain a23/score/<tag>.json --names a26/read/names_<tag>.json
"""
import argparse, json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a26/read"; OUT.mkdir(parents=True, exist_ok=True)
BREF = ["TRall", "TRallR2"]; T0REF = ["T0t", "T0tR2", "T0tR3", "T0tR4"]
SCREEN = ["T0_nophoto", "D30_fzE", "D30_fz", "D30_tail", "D30_1k2"]
LRS = {"1e-5": ("T0_lr1", "D30_lr1"), "4e-5": ("T0_lr4", "D30_lr4")}
OFF198 = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "t_val65"]
ap = argparse.ArgumentParser(); ap.add_argument("--chain", required=True); ap.add_argument("--names", required=True)
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
C = json.load(open(a.chain)); pc, F = C["per_clip"], C["files"]
assert all(r in pc for r in BREF), [r for r in BREF if r not in pc]
clips = sorted(pc[BREF[0]]); assert len(clips) == 193 and all(sorted(pc[r]) == clips for r in BREF)
have = lambda n: n in pc and sorted(pc[n]) == clips
vec = lambda n, j: np.array([pc[n][c][j] for c in clips], float)  # j: 0 plain, 1 chain
off198 = lambda n: int(sum(F[n]["offline"]["per_role_plain"][r] for r in OFF198))
refc = np.mean([vec(r, 1) for r in BREF], 0); refp = np.mean([vec(r, 0) for r in BREF], 0)
ref_off = float(np.mean([off198(r) for r in BREF]))
tot = {n: dict(plain=int(vec(n, 0).sum()), chain=int(vec(n, 1).sum()), off198=off198(n),
               test57_plain=int(F[n]["offline"]["per_role_plain"]["a21_v34_test"])) for n in pc if have(n)}
IDX = np.random.RandomState(0).randint(0, len(clips), (a.boot, len(clips)))
t0ok = all(have(r) for r in T0REF)
t0c = np.mean([vec(r, 1) for r in T0REF], 0) if t0ok else None


def boot(d):
    s = d[IDX].sum(1)
    return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
                upper95_one_sided=round(float(np.percentile(s, 95)), 2))


def vs_ref(n):
    return dict(chain=boot(vec(n, 1) - refc), plain=boot(vec(n, 0) - refp))


def val65(n):
    p = Path(NAMES.get(n, "")) / "a0.75/summary.json"
    return json.load(open(p))["roles"]["t_val65"]["wer"] if n in NAMES and p.exists() else None


NAMES = json.load(open(a.names))  # {name: soup dir}, written by bport_read.sbatch


def confirm(n):
    n2 = n + "R2"
    if not have(n2): return None
    b = boot(vec(n2, 1) - refc); pm = (tot[n]["plain"] + tot[n2]["plain"]) / 2
    ok = b["point"] <= -8 and b["upper95_one_sided"] < 0 and pm <= refp.sum() and tot[n2]["off198"] <= ref_off + 1.5
    return dict(r2_vs_ref=b, mean_plain_r1_r2=pm, ref_plain=round(float(refp.sum()), 2), r2_off198=tot[n2]["off198"],
                off198_bar=round(ref_off + 1.5, 2), pooled_reported_only=boot(vec(n, 1) + vec(n2, 1) - 2 * refc), confirmed=bool(ok))


def cross(x):
    if not (have("B_" + x) and have(x) and t0ok): return None
    return dict(B_minus_T0base=boot(vec("B_" + x, 1) - vec(x, 1)),
                interaction=boot((vec("B_" + x, 1) - refc) - (vec(x, 1) - t0c)))


NC = "no change at a resolution of ~-10 errors"
R = dict(chain=a.chain, reference=BREF, ref_chain=round(float(refc.sum()), 2), ref_plain=round(float(refp.sum()), 2),
         ref_off198=ref_off, totals=tot, arms={})
for x in SCREEN:
    n = "B_" + x
    if not have(n): continue
    v = vs_ref(n); d = v["chain"]["point"]
    e = dict(**v, screen_pass=bool(d <= -6), harm=bool(v["chain"]["ci"][0] > 0), off198=tot[n]["off198"], cross_base=cross(x))
    e["confirmation"] = confirm(n)
    e["verdict"] = ("confirmed help" if e["confirmation"] and e["confirmation"]["confirmed"] else "harm" if e["harm"] else
                    "screen pass: replicate" if e["screen_pass"] and not e["confirmation"] else NC)
    R["arms"][n] = e
vr = [val65(r) for r in BREF]; v4 = [val65(r) for r in T0REF]
sp = [max(v) - min(v) for v in (vr, v4) if all(x is not None for x in v)]
spread = max(sp) if sp else None; R["val65_Bref"] = vr; R["val65_spread_rule"] = spread
for lr, (t, dd) in LRS.items():
    t, dd = "B_" + t, "B_" + dd
    if not (have(t) and have(dd)): continue
    c = boot(vec(dd, 1) - vec(t, 1))
    e = dict(contrast_D_minus_T=c, contrast_plain=boot(vec(dd, 0) - vec(t, 0)), T_vs_ref_descriptive=vs_ref(t), D_vs_ref=vs_ref(dd),
             screen_pass=bool(c["point"] <= -7), val65={t: val65(t), dd: val65(dd)})
    for nm in (t, dd):
        if (nm + "_a1") in pc: e.setdefault("a1.0", {})[nm] = int(vec(nm + "_a1", 1).sum())
    if have(t + "R2") and have(dd + "R2"):
        c2 = boot(vec(dd + "R2", 1) - vec(t + "R2", 1))
        ok = (c2["point"] <= -8 and c2["upper95_one_sided"] < 0 and tot[dd + "R2"]["plain"] <= tot[t + "R2"]["plain"]
              and tot[dd + "R2"]["off198"] <= tot[t + "R2"]["off198"] + 1.5)
        e["confirmation"] = dict(r2_contrast=c2, confirmed=bool(ok))
    e["verdict"] = ("confirmed help" if e.get("confirmation", {}).get("confirmed") else "screen pass: replicate both arms"
                    if e["screen_pass"] and "confirmation" not in e else NC)
    R["arms"][f"B_R_{lr}"] = e
if spread is not None:
    vl = {}
    for fam, arms, base in (("T0", {"1e-5": "B_T0_lr1", "4e-5": "B_T0_lr4"}, float(np.mean(vr)) if all(x is not None for x in vr) else None),
                            ("D30", {"1e-5": "B_D30_lr1", "4e-5": "B_D30_lr4"}, val65("B_D30_1k2"))):
        best = ("2e-5", base)
        for lr, n in arms.items():
            w = val65(n)
            if w is not None and base is not None and w < base - spread and w < best[1]: best = (lr, w)
        vl[fam] = dict(val_lr=best[0], base_2e5=base)
    R["val_lr"] = vl
if have("B_T0_3k") and have("B_T0_3kR2"):
    t3c = (vec("B_T0_3k", 1) + vec("B_T0_3kR2", 1)) / 2; t3p = (vec("B_T0_3k", 0) + vec("B_T0_3kR2", 0)) / 2
    s = dict(T0_3k_minus_ref=dict(chain=boot(t3c - refc), plain=boot(t3p - refp)), T0_3k_chain=round(float(t3c.sum()), 2))
    if have("B_D30_1k2_3k"): s["D30_1k2_3k_minus_T0_3k"] = dict(chain=boot(vec("B_D30_1k2_3k", 1) - t3c), plain=boot(vec("B_D30_1k2_3k", 0) - t3p))
    if have("B_T0_2k1"): s["T0_2k1_minus_T0_3k"] = boot(vec("B_T0_2k1", 1) - t3c)
    R["arms"]["B_S_stageA"] = s
R["descriptive"] = {n: vs_ref(n) for n in ["stock", "TRallx4"] + T0REF if have(n)}
R["cross_base_all"] = {x: cross(x) for x in ["T0_nophoto", "T0_lr1", "T0_lr4", "D30_lr1", "D30_lr4", "D30_fzE", "D30_fz",
                                              "D30_tail", "T0_2k1", "T0_3k", "D30_1k2_3k", "D30_1k2"] if cross(x)}
tag = Path(a.chain).stem; (OUT / f"bport_{tag}.json").write_text(json.dumps(R, indent=1) + "\n")
print(f"B reference chain {R['ref_chain']} plain {R['ref_plain']} off198 {ref_off:.1f}")
for n, e in R["arms"].items():
    if isinstance(e, dict) and "verdict" in e:
        cc = e.get("chain") or e.get("contrast_D_minus_T")
        print(f"{n:14s} {e['verdict']:40s} chain d {cc['point']:+7.2f} CI {cc['ci']}")
print(json.dumps({k: R.get(k) for k in ("val_lr",)}, indent=1)); print(json.dumps(R["arms"].get("B_S_stageA", {}), indent=1)[:1500])
