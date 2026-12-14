#!/usr/bin/env python3
"""PLAN 7.29 readout. Two modes.
  --assemble : pooled in-home prediction files. For each group G in {L (leave-one-day-out), R (matched random split)} and each
               soup name present on all 7 folds (soup = seeds 1/3/7/42, soupR2 = seeds 2/4/5/6), every clip takes the row of the
               fold soup that held it out -> a29/pooled/<G>_<soup>/evaluation/a20_home.predictions.json (a20_home row order).
               Prints name=path pairs for a23_chain.py.
               7.27a.2: group LS (LODO base + 10 % C2 synthetic, runs LS0-LS6) is assembled like L (fold that held the clip out).
               7.31: groups LX (C2X, S8c LoRA) and LH (H1, C2 + real in-home camera motion), runs LX0-6 / LH0-6, assembled like L;
               primary contrasts LX - LS and LH - LS (+-8 rule as LS), secondary vs Lm.
               PLAN 8.3: LV (V5-home pool, 1,200 per fold), primary LV - LS, secondary LV - Lm. PLAN 8.3.9: LVs / LSs (the same
               400 sentences per fold, V5-home vs C2), primary LVs - LSs; secondary LVs - Lm, LVs - LS, LSs - LS (pool size).
  --tag TAG  : rules on a23/score/<TAG>.json (one fp32 a23_chain run: stock first, then T0t T0tR2 T0tR3 T0tR4, then pooled names).
Reference (7.24a) = per-clip mean of the four Torch T0 soups (chain 88.0 / plain 117.75). Paired clip bootstrap, 10k,
RandomState(0).randint(0, 193, (10000, 193)) over sorted clip ids; one-sided upper = 95th percentile.
Frozen rules (PLAN 7.29):
  LODO screen   L_soup chain <= ref - 6                          -> replication soup L_soupR2 (seeds 2/4/5/6, same folds)
  LODO harm     L_soup - ref two-sided CI lower > 0
  LODO confirm  L_soupR2 <= ref - 8 AND one-sided upper < 0 AND mean plain(L_soup, L_soupR2) <= ref plain AND
                offline (255 read clips, mean over the 7 fold soups) of R2 <= ref offline + 1.5
  same-day effect visible   R_soup - ref one-sided upper < 0
  day effect at matched quantity (descriptive)   L_soup - R_soup, two-sided CI
  Reading: LODO confirmed -> more home data from other days generalises (Preyansh's hypothesis); LODO no change and same-day
  visible -> the home gain needs the test day's own recordings; neither -> this recipe (normalised targets) cannot use home clips
  at this size, the hypothesis is not tested (write "inconclusive", not "no effect").
Descriptive: per-day rows (L vs ref, R vs ref), word-level split not here. Counts only."""
import argparse, json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); W = SV / "a29"; RUNS = W / "runs"; A = SV / "a25/runs"
REF = ["T0t", "T0tR2", "T0tR3", "T0tR4"]; REFDIR = {"T0t": A / "T0t/soup", "T0tR2": A / "T0t/soupR2", "T0tR3": A / "T0tR3/soup", "T0tR4": A / "T0tR4/soup"}
OFF = ["a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "a21_v34_test", "t_val65"]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
ap = argparse.ArgumentParser(); ap.add_argument("--assemble", action="store_true"); ap.add_argument("--tag"); a = ap.parse_args()
folds = json.load(open(W / "folds.json")); GROUPS = ("L", "R", "LS", "LX", "LH", "LP", "LV", "LSs", "LVs")


def soups_present(G):
    return [s for s in ("soup", "soupR2") if all((RUNS / f"{G}{k}/{s}/a0.75/evaluation/a20_home.predictions.json").exists() for k in range(7))]


if a.assemble:
    order = [key(json.loads(l)["rel_path"]) for l in open(W / "split/roles/a20_home.jsonl") if l.strip()]
    out = []
    for G in GROUPS:
        for s in soups_present(G):
            P = {k: {key(x["rel_path"]): x for x in json.load(open(RUNS / f"{G}{k}/{s}/a0.75/evaluation/a20_home.predictions.json"))} for k in range(7)}
            rows = [P[folds[c]["R" if G == "R" else "L"]][c] for c in order]; assert len(rows) == 193
            d = W / f"pooled/{G}_{s}/evaluation"; d.mkdir(parents=True, exist_ok=True)
            (d / "a20_home.predictions.json").write_text(json.dumps(rows, indent=1))
            out.append(f"a29_{G}_{s}={d / 'a20_home.predictions.json'}")
    print(" ".join(out)); raise SystemExit

C = json.load(open(SV / f"a23/score/{a.tag}.json")); pc = C["per_clip"]
clips = sorted(pc["T0t"]); assert len(clips) == 193 and all(sorted(pc[n]) == clips for n in REF)
IDX = np.random.RandomState(0).randint(0, 193, (10000, 193))
vec = lambda n, j: np.array([pc[n][c][j] for c in clips], float)
refc = np.mean([vec(r, 1) for r in REF], 0); refp = np.mean([vec(r, 0) for r in REF], 0)


def boot(d):
    s = d[IDX].sum(1)
    return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
                upper95_one_sided=round(float(np.percentile(s, 95)), 2))


def offline(soupdirs):
    v = []
    for sd in soupdirs:
        S = json.load(open(sd / "a0.75/summary.json")); rr = S.get("roles", S)
        v.append(sum(rr[r]["edits"] for r in OFF))
    return round(float(np.mean(v)), 2), v


ref_off, ref_off_each = offline([REFDIR[r] for r in REF])
R = dict(tag=a.tag, reference=dict(chain=round(float(refc.sum()), 2), plain=round(float(refp.sum()), 2), offline=ref_off,
                                   members_chain=[int(vec(r, 1).sum()) for r in REF], members_offline=ref_off_each,
                                   sd_chain=round(float(np.std([vec(r, 1).sum() for r in REF], ddof=1)), 2)), arms={})
for G in GROUPS:
    for s in soups_present(G):
        n = f"a29_{G}_{s}"
        if n not in pc: continue
        off, off_each = offline([RUNS / f"{G}{k}/{s}" for k in range(7)])
        R["arms"][n] = dict(chain=int(vec(n, 1).sum()), plain=int(vec(n, 0).sum()), offline_mean=off, offline_folds=off_each,
                            vs_ref_chain=boot(vec(n, 1) - refc), vs_ref_plain=boot(vec(n, 0) - refp))
days = sorted({folds[c]["day"] for c in clips})
R["per_day"] = {d: dict(clips=sum(folds[c]["day"] == d for c in clips),
                        ref_chain=round(float(sum(refc[i] for i, c in enumerate(clips) if folds[c]["day"] == d)), 2),
                        **{n: int(sum(vec(n, 1)[i] for i, c in enumerate(clips) if folds[c]["day"] == d)) for n in R["arms"]}) for d in days}
V = {}; ar = R["arms"]; ref = R["reference"]
if "a29_L_soup" in ar:
    L1 = ar["a29_L_soup"]; V["LODO_screen_pass"] = bool(L1["vs_ref_chain"]["point"] <= -6); V["LODO_harm"] = bool(L1["vs_ref_chain"]["ci"][0] > 0)
if "a29_L_soupR2" in ar:
    L2 = ar["a29_L_soupR2"]
    V["LODO_confirmed"] = bool(L2["vs_ref_chain"]["point"] <= -8 and L2["vs_ref_chain"]["upper95_one_sided"] < 0
                               and (ar["a29_L_soup"]["plain"] + L2["plain"]) / 2 <= ref["plain"] and L2["offline_mean"] <= ref["offline"] + 1.5)
if "a29_R_soup" in ar:
    V["same_day_visible"] = bool(ar["a29_R_soup"]["vs_ref_chain"]["upper95_one_sided"] < 0)
if "a29_L_soup" in ar and "a29_R_soup" in ar:
    V["L_minus_R_chain"] = boot(vec("a29_L_soup", 1) - vec("a29_R_soup", 1)); V["L_minus_R_plain"] = boot(vec("a29_L_soup", 0) - vec("a29_R_soup", 0))
if "LODO_confirmed" in V:
    V["reading"] = "more home data from other days generalises" if V["LODO_confirmed"] else (
        "same-day effect: home gain needs the test day's own recordings" if V.get("same_day_visible") else "inconclusive (recipe cannot use home clips at this size)")
elif "LODO_screen_pass" in V and not V["LODO_screen_pass"]:
    V["reading"] = ("no change at ~-10 resolution for other-day home data; same-day effect visible" if V.get("same_day_visible") else
                    "inconclusive: neither other-day nor same-day home clips move in-home errors in this recipe")
if "a29_LS_soup" in ar and "a29_L_soup" in ar and "a29_L_soupR2" in ar:  # 7.27a.2
    Lm = (vec("a29_L_soup", 1) + vec("a29_L_soupR2", 1)) / 2; Lmp = (vec("a29_L_soup", 0) + vec("a29_L_soupR2", 0)) / 2
    ls = ar["a29_LS_soup"]; d = boot(vec("a29_LS_soup", 1) - Lm)
    V["LS"] = dict(screen_pass=bool(ls["vs_ref_chain"]["point"] <= -6), harm_vs_ref=bool(ls["vs_ref_chain"]["ci"][0] > 0),
                   Lm_chain=round(float(Lm.sum()), 2), LS_minus_Lm_chain=d, LS_minus_Lm_plain=boot(vec("a29_LS_soup", 0) - Lmp),
                   label=("synthetic helps on the home base" if d["point"] <= -8 and d["upper95_one_sided"] < 0 else
                          "synthetic harms on the home base" if d["point"] >= 8 and d["ci"][0] > 0 else "not separable"))
lab = lambda d, what: (f"{what} helps" if d["point"] <= -8 and d["upper95_one_sided"] < 0 else
                       f"{what} harms" if d["point"] >= 8 and d["ci"][0] > 0 else "not separable")
for G, what in (("LX", "crop-fixed S8c LoRA (vs C2 S8b)"), ("LH", "handheld camera motion (vs C2 static)")):  # PLAN 7.31
    n = f"a29_{G}_soup"
    if n in ar and "a29_LS_soup" in ar:
        d = boot(vec(n, 1) - vec("a29_LS_soup", 1)); V[G] = dict(minus_LS_chain=d, minus_LS_plain=boot(vec(n, 0) - vec("a29_LS_soup", 0)),
                                                                 harm_vs_ref=bool(ar[n]["vs_ref_chain"]["ci"][0] > 0), label=lab(d, what))
        if "a29_L_soup" in ar and "a29_L_soupR2" in ar:
            Lm = (vec("a29_L_soup", 1) + vec("a29_L_soupR2", 1)) / 2; V[G]["minus_Lm_chain"] = boot(vec(n, 1) - Lm)
if "a29_LP_soup" in ar and "a29_L_soup" in ar and "a29_L_soupR2" in ar:  # PLAN 7.31.8: primary LP - Lm
    Lm = (vec("a29_L_soup", 1) + vec("a29_L_soupR2", 1)) / 2; Lmp = (vec("a29_L_soup", 0) + vec("a29_L_soupR2", 0)) / 2
    d = boot(vec("a29_LP_soup", 1) - Lm)
    V["LP"] = dict(minus_Lm_chain=d, minus_Lm_plain=boot(vec("a29_LP_soup", 0) - Lmp), label=lab(d, "P5 + X pool at 10 %"),
                   minus_LS_chain=boot(vec("a29_LP_soup", 1) - vec("a29_LS_soup", 1)) if "a29_LS_soup" in ar else None)
if "a29_L_soup" in ar and "a29_L_soupR2" in ar:  # PLAN 8.3.4 / 8.3.9
    Lm = (vec("a29_L_soup", 1) + vec("a29_L_soupR2", 1)) / 2
    for G, Y, what in (("LV", "LS", "V5-home pool (vs C2)"), ("LVs", "LSs", "V5-home pool, 400 per fold (vs C2 400)")):
        n, y = f"a29_{G}_soup", f"a29_{Y}_soup"
        if n in ar and y in ar:
            d = boot(vec(n, 1) - vec(y, 1))
            V[G] = {f"minus_{Y}_chain": d, f"minus_{Y}_plain": boot(vec(n, 0) - vec(y, 0)), "minus_Lm_chain": boot(vec(n, 1) - Lm),
                    "harm_vs_ref": bool(ar[n]["vs_ref_chain"]["ci"][0] > 0), "label": lab(d, what)}
            if G == "LVs" and "a29_LS_soup" in ar: V[G]["minus_LS_chain"] = boot(vec(n, 1) - vec("a29_LS_soup", 1))
    if "a29_LSs_soup" in ar:
        V["LSs"] = dict(minus_Lm_chain=boot(vec("a29_LSs_soup", 1) - Lm),
                        minus_LS_chain=boot(vec("a29_LSs_soup", 1) - vec("a29_LS_soup", 1)) if "a29_LS_soup" in ar else None)
R["verdict"] = V
(W / "read").mkdir(parents=True, exist_ok=True); (W / f"read/a29_read_{a.tag}.json").write_text(json.dumps(R, indent=1) + "\n")
print(json.dumps(dict(reference=ref, arms={n: {k: v[k] for k in ("chain", "plain", "offline_mean", "vs_ref_chain")} for n, v in ar.items()},
                      verdict=V), indent=1))
