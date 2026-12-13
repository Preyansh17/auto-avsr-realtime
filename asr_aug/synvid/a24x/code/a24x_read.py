#!/usr/bin/env python3
"""PLAN 7.24a readout (`a24x_read.py`): every 7.24 arm and the four Torch T0 soups scored in ONE a23_chain.py run (fp32), then
the frozen screen / confirm / harm rules. Counts only (no transcript text). CPU after the chain job.

Reference = per-clip mean over the four Torch T0 soups T0t (seeds 1/3/7/42), T0tR2 (2/4/5/6), T0tR3 (8-11), T0tR4 (12-15);
stock (BigPurple) is a descriptive row and the chain's validation baseline (plain 117). Four-soup SD printed with every verdict.
Paired clip bootstrap over the 193 in-home clips, 10k, seed 0: d_i = arm_i - ref_i (ref fractional).
  screen (7.24.0 / 7.24a): arm chain total <= ref - 6 (point only) -> replicate (seeds 2/4/5/6). harm: two-sided CI lower > 0.
  W1: W1 <= min(ref - 6, T0t8 - 5); confirmation vs T0t8 in place of the reference.
  R: per LR, D30_lr - T0_lr (per clip, same seeds) <= -7 -> replicate both arms of that LR. Val LR: 2e-5 kept unless another
     LR's val65 soup a0.75 WER is lower by more than the max-min of val65 WER over the four Torch T0 soups.
  S stage A (descriptive): T0_3k (per-clip mean of its two soups) - ref; D30_1k2_3k - T0_3k (harm = CI lower > 0 = reason to
     stop stage B); T0_2k1 - T0_3k (within 3?).
  W3 dose (descriptive): D30_tail vs D10_1k2 + (720 - 400) / (1200 - 400) * (D30_1k2 - D10_1k2), totals.
  confirmed (when <arm>R2 is present): R2 <= ref - 8 AND one-sided 95 % upper < 0; mean plain(R1, R2) <= ref plain;
     offline plain(R2) <= four-soup offline mean + 1.5. R: R2 contrast D30_lrR2 - T0_lrR2 <= -8 one-sided upper < 0, plain
     D30_lrR2 <= T0_lrR2, offline D30_lrR2 <= T0_lrR2 + 1.5. Anything else: "no change at a resolution of ~-10 errors".
Also writes a24x/read/refclip.json for `l1.py read`: per clip mean over the four reference soups of chain errors, words,
seen-word errors and seen words (seen = in the T training text; the chain pick re-derived from the chain's own LM cache and
checked against its per-clip counts).
usage: a24x_read.py --chain a23/score/<tag>.json --names names.json   (names.json: {name: soup dir}, written by read.sbatch)
"""
import argparse, ast, json, sys
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; OUT = SV / "a24x/read"; OUT.mkdir(parents=True, exist_ok=True)
REF = ["T0t", "T0tR2", "T0tR3", "T0tR4"]
SCREEN = ["T0_nophoto", "D30_fzE", "D30_fz", "D30_tail", "Lph"]
LRS = {"1e-5": ("T0_lr1", "D30_lr1"), "4e-5": ("T0_lr4", "D30_lr4")}
ap = argparse.ArgumentParser(); ap.add_argument("--chain", required=True); ap.add_argument("--names", required=True)
ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
C = json.load(open(a.chain)); names = json.load(open(a.names)); pc = C["per_clip"]; F = C["files"]
assert all(r in pc for r in REF), [r for r in REF if r not in pc]
clips = sorted(pc[REF[0]]); assert len(clips) == 193 and all(sorted(pc[r]) == clips for r in REF)
have = lambda n: n in pc and sorted(pc[n]) == clips
vec = lambda n, j: np.array([pc[n][c][j] for c in clips], float)  # j: 0 plain, 1 chain
refc = np.mean([vec(r, 1) for r in REF], 0); refp = np.mean([vec(r, 0) for r in REF], 0)
tot = {n: dict(plain=int(vec(n, 0).sum()), chain=int(vec(n, 1).sum()), offline_plain=F[n].get("offline", {}).get("plain", {}).get("err"))
       for n in pc}
ref_off = float(np.mean([tot[r]["offline_plain"] for r in REF]))
sd4 = dict(chain=float(np.std([tot[r]["chain"] for r in REF], ddof=1)), plain=float(np.std([tot[r]["plain"] for r in REF], ddof=1)))
IDX = np.random.RandomState(0).randint(0, len(clips), (a.boot, len(clips)))


def boot(d):
    s = d[IDX].sum(1)
    return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
                upper95_one_sided=round(float(np.percentile(s, 95)), 2))


def val65(n):
    s = Path(names[n]) / "a0.75/summary.json"
    return json.load(open(s))["roles"]["t_val65"]["wer"] if s.exists() else None


R = dict(chain=a.chain, reference=REF, ref_chain=round(float(refc.sum()), 2), ref_plain=round(float(refp.sum()), 2), ref_offline_plain=ref_off,
         four_soup_sd=sd4, totals=tot, arms={}, notes=[])
NC = "no change at a resolution of ~-10 errors"


def vs_ref(n, base_c=refc, base_p=refp):
    return dict(chain=boot(vec(n, 1) - base_c), plain=boot(vec(n, 0) - base_p))


def confirm(n, base_c, base_p, base_total, off_bar, r1=None):
    n2 = n + "R2"
    if not have(n2):
        return None
    b = boot(vec(n2, 1) - base_c); p_mean = (tot[r1 or n]["plain"] + tot[n2]["plain"]) / 2
    ok = (b["point"] <= -8 and b["upper95_one_sided"] < 0 and p_mean <= base_p.sum() and tot[n2]["offline_plain"] is not None
          and tot[n2]["offline_plain"] <= off_bar)
    pooled = boot(vec(r1 or n, 1) + vec(n2, 1) - 2 * base_c)
    return dict(r2_vs_base=b, mean_plain_r1_r2=p_mean, base_plain=round(float(base_p.sum()), 2), r2_offline_plain=tot[n2]["offline_plain"],
                offline_bar=round(off_bar, 2), pooled_r1_r2_reported_only=pooled, confirmed=bool(ok))


# generic screen arms
for n in SCREEN:
    if not have(n): continue
    v = vs_ref(n); d = v["chain"]["point"]
    e = dict(**v, screen_pass=bool(d <= -6), harm=bool(v["chain"]["ci"][0] > 0), offline_plain=tot[n]["offline_plain"])
    e["confirmation"] = confirm(n, refc, refp, refc.sum(), ref_off + 1.5)
    e["verdict"] = ("confirmed help" if e["confirmation"] and e["confirmation"]["confirmed"] else "harm" if e["harm"] else
                    "screen pass: replicate" if e["screen_pass"] and not e["confirmation"] else NC)
    R["arms"][n] = e
# W1 (weight interpolation of the T0 and D30 recipes) vs reference and T0t8
if have("W1") and have("T0t8"):
    v = vs_ref("W1"); t8 = vec("T0t8", 1); v["vs_T0t8"] = boot(vec("W1", 1) - t8)
    bar = min(refc.sum() - 6, t8.sum() - 5); v["screen_bar"] = round(float(bar), 2)
    v["screen_pass"] = bool(tot["W1"]["chain"] <= bar); v["harm"] = bool(v["chain"]["ci"][0] > 0)
    v["confirmation"] = confirm("W1", t8, vec("T0t8", 0), t8.sum(), (tot["T0t8"]["offline_plain"] or 0) + 1.5)
    if have("W1_l03"): v["lam0.3_descriptive"] = vs_ref("W1_l03")
    v["verdict"] = ("confirmed help" if v["confirmation"] and v["confirmation"]["confirmed"] else "harm" if v["harm"] else
                    "screen pass: replicate" if v["screen_pass"] and not v["confirmation"] else NC)
    R["arms"]["W1"] = v
# R: learning rate x synthetic share
vr = [val65(r) for r in REF]; R["val65_T0_soups"] = vr
spread = (max(vr) - min(vr)) if all(x is not None for x in vr) else None
for lr, (t, dd) in LRS.items():
    if not (have(t) and have(dd)): continue
    c = boot(vec(dd, 1) - vec(t, 1)); e = dict(contrast_D_minus_T=c, contrast_plain=boot(vec(dd, 0) - vec(t, 0)),
                                               T_vs_ref_descriptive=vs_ref(t), D_vs_ref=vs_ref(dd), screen_pass=bool(c["point"] <= -7),
                                               val65={t: val65(t), dd: val65(dd)})
    for nm in (t, dd):
        if (nm + "_a1") in pc: e.setdefault("a1.0", {})[nm] = tot[nm + "_a1"]
    if have(t + "R2") and have(dd + "R2"):
        c2 = boot(vec(dd + "R2", 1) - vec(t + "R2", 1))
        ok = (c2["point"] <= -8 and c2["upper95_one_sided"] < 0 and tot[dd + "R2"]["plain"] <= tot[t + "R2"]["plain"]
              and tot[dd + "R2"]["offline_plain"] <= tot[t + "R2"]["offline_plain"] + 1.5)
        e["confirmation"] = dict(r2_contrast=c2, confirmed=bool(ok), pooled_reported_only=boot(vec(dd, 1) + vec(dd + "R2", 1) - vec(t, 1) - vec(t + "R2", 1)))
    e["harm"] = bool(c["ci"][0] > 0)  # 7.24.0 harm definition applied to the D-T contrast (labelling fix, PLAN 7.24.9)
    e["verdict"] = ("confirmed help" if e.get("confirmation", {}).get("confirmed") else "harm" if e["harm"] else
                    "screen pass: replicate both arms" if e["screen_pass"] and "confirmation" not in e else NC)
    R["arms"][f"R_{lr}"] = e
if spread is not None:
    vl = {}
    for fam, arms in (("T0", {"1e-5": "T0_lr1", "4e-5": "T0_lr4"}), ("D30", {"1e-5": "D30_lr1", "4e-5": "D30_lr4"})):
        base = float(np.mean(vr)) if fam == "T0" else val65("D30_1k2")
        best = ("2e-5", base)
        for lr, n in arms.items():
            w = val65(n) if n in names else None
            if w is not None and base is not None and w < base - spread and w < best[1]: best = (lr, w)
        vl[fam] = dict(val_lr=best[0], base_2e5=base, spread_rule=round(spread, 3))
    R["val_lr"] = vl
    # 7.24a: a switched family enters 7.24.0 as an ordinary arm vs the reference (labelling fix, PLAN 7.24.9)
    for fam, pre in (("T0", "T0_lr"), ("D30", "D30_lr")):
        lr = vl[fam]["val_lr"]
        if lr == "2e-5": continue
        n = pre + ("1" if lr == "1e-5" else "4")
        if not have(n): continue
        v = vs_ref(n); d = v["chain"]["point"]
        e = dict(**v, switched_from_2e5=True, screen_pass=bool(d <= -6), harm=bool(v["chain"]["ci"][0] > 0), offline_plain=tot[n]["offline_plain"])
        e["confirmation"] = confirm(n, refc, refp, refc.sum(), ref_off + 1.5)
        e["verdict"] = ("confirmed help" if e["confirmation"] and e["confirmation"]["confirmed"] else "harm" if e["harm"] else
                        "screen pass: replicate" if e["screen_pass"] and not e["confirmation"] else NC)
        R["arms"][f"switched_{fam}_{n}"] = e
# S stage A (descriptive) and W3 dose
if have("T0_3k") and have("T0_3kR2"):
    t3c = (vec("T0_3k", 1) + vec("T0_3kR2", 1)) / 2; t3p = (vec("T0_3k", 0) + vec("T0_3kR2", 0)) / 2
    s = dict(T0_3k_minus_ref=dict(chain=boot(t3c - refc), plain=boot(t3p - refp)), T0_3k_chain=round(float(t3c.sum()), 2),
             T0_3k_offline_mean=float(np.mean([tot["T0_3k"]["offline_plain"], tot["T0_3kR2"]["offline_plain"]])))
    if have("D30_1k2_3k"):
        d = boot(vec("D30_1k2_3k", 1) - t3c); s["D30_1k2_3k_minus_T0_3k"] = dict(chain=d, plain=boot(vec("D30_1k2_3k", 0) - t3p),
                                                                              harm_stop_stage_B=bool(d["ci"][0] > 0))
    if have("D30_5k_3k"):  # PLAN 7.31.8 (stage B with the P5 text)
        d = boot(vec("D30_5k_3k", 1) - t3c)
        s["D30_5k_3k_minus_T0_3k"] = dict(chain=d, plain=boot(vec("D30_5k_3k", 0) - t3p), screen_pass=bool(d["point"] <= -6),
                                          harm=bool(d["ci"][0] > 0))
        if have("D30_1k2_3k"):
            dv = boot(vec("D30_5k_3k", 1) - vec("D30_1k2_3k", 1)); s["diversity_D30_5k_3k_minus_D30_1k2_3k"] = dict(
                chain=dv, label="diversity effect not resolved" if abs(dv["point"]) < 11 else ("more diverse pool better" if dv["point"] < 0 else "more diverse pool worse"))
    if have("T0_2k1"):
        s["T0_2k1_minus_T0_3k"] = boot(vec("T0_2k1", 1) - t3c); s["T0_2k1_within_3_of_T0_3k"] = bool(abs(s["T0_2k1_minus_T0_3k"]["point"]) <= 3)
    R["arms"]["S_stageA"] = s
if all(have(n) for n in ("D30_tail", "D10_1k2", "D30_1k2")):
    interp = tot["D10_1k2"]["chain"] + (720 - 400) / (1200 - 400) * (tot["D30_1k2"]["chain"] - tot["D10_1k2"]["chain"])
    R["arms"]["W3_dose"] = dict(D30_tail=tot["D30_tail"]["chain"], interp_D10_D30_at_720=round(interp, 2),
                                D18_needed=bool(R["arms"].get("D30_tail", {}).get("screen_pass")))
for n in ("stock", "T0t8", "D30_1k2", "D10_1k2"):
    if have(n): R["arms"].setdefault("descriptive", {})[n] = vs_ref(n)

# refclip.json for l1.py read: chain pick re-derived from the chain's LM cache (fp32), checked against per_clip
sys.path.insert(0, str(A / "code")); from s3d_lmrescore import norm  # noqa: E402
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
tw = set()
for role in ("t_s3_train", "t_s3ov_train", "t_real_all"):
    for l in open(A / f"split/roles/{role}.jsonl"):
        r = json.loads(l); tw |= set(norm(r.get("raw_sentence") or r["transcript"]).split())


def align(ref, hyp):
    n, m = len(ref), len(hyp); D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops = n, m, [None] * n
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[i - 1] = "ok" if ref[i - 1] == hyp[j - 1] else "sub"; i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops[i - 1] = "del"; i -= 1
        else:
            j -= 1
    return ops, D[n][m]


rc = {c: dict(chain_err=0.0, words=0, seen_err=0.0, seen_words=0.0) for c in clips}; mism = 0
for r in REF:
    P = json.load(open(Path(names[r]) / "a0.75/evaluation/a20_home.predictions.json"))
    cache = json.load(open(SV / f"a23/lm/{r}.a20_home.fp32.json"))
    for x in P:
        c = key(x["rel_path"]); nb, sc = x["nbest"], x["nbest_scores"]
        if isinstance(nb, str): nb, sc = ast.literal_eval(nb), ast.literal_eval(sc)
        cand = {}
        for t, s in zip(nb, sc):
            k = norm(t)
            if k and k not in cand and len(cand) < 10: cand[k] = float(s)
        if not cand: cand[norm(x["normalized_prediction"])] = 0.0
        best = max(cand, key=lambda t: cand[t] + 0.5 * cache[c][t])
        ref = x["normalized_ground_truth"].split(); ops, e = align(ref, best.split())
        mism += e != pc[r][c][1]
        sw = [o for w, o in zip(ref, ops) if w in tw]
        rc[c]["chain_err"] += e / 4; rc[c]["words"] = len(ref); rc[c]["seen_err"] += sum(o != "ok" for o in sw) / 4; rc[c]["seen_words"] += len(sw) / 4
R["refclip_pick_mismatches"] = mism
(OUT / "refclip.json").write_text(json.dumps(rc) + "\n")
tag = Path(a.chain).stem; (OUT / f"read_{tag}.json").write_text(json.dumps(R, indent=1) + "\n")
print(f"reference chain {R['ref_chain']} plain {R['ref_plain']} offline {ref_off:.1f}; four-soup SD chain {sd4['chain']:.1f} plain {sd4['plain']:.1f}; pick mismatches {mism}")
for n, e in R["arms"].items():
    if isinstance(e, dict) and "verdict" in e:
        cc = e.get("chain") or e.get("contrast_D_minus_T")
        print(f"{n:12s} {e['verdict']:40s} chain d {cc['point']:+7.2f} CI {cc['ci']}")
print(json.dumps({k: v for k, v in R.items() if k in ("val_lr",)}, indent=1))
print(json.dumps(R["arms"].get("S_stageA", {}), indent=1)[:1500])
