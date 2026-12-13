#!/usr/bin/env python3
"""PLAN 7.24a L2 readout ("test-time photometric sensitivity check"). Input: one a23_chain.py run (fp32) whose names are
<soup>__<view> for the four Torch T0 soups (T0t, T0tR2, T0tR3, T0tR4) and T0_nophoto, every view decoded by l2.sbatch.
Unit = clip; value = sum over the four T0 soups of (view errors - id errors); clip bootstrap 10k seed 0 of those sums.
Frozen readings (7.24a):
  explain   = (a) 10-29 pooled chain falls >= 25 % with CI upper < 0, (b) that fall minus the fall on the other six days
              >= 15 points, (c) the 10-29 fall under pm exceeds the fall under pmx by >= 10 points.
  insensitive = one-sided 95 % CI of the 10-29 change excludes a 25 % fall AND the all-days 95 % CI lies within +-10 % of the
              identity total AND the two L2s views in the direction pm moves the in-home median (darker: b-12, b-24; ref.json
              shift) each move pooled plain by <= 5 %.
  uninformative = pmh and every in-range L2s view move plain by <= 5 %.
  deployable help (7.24.1, scaled to four soups: -8 / +3 per soup) = pm pooled chain <= -32 with CI upper < 0 AND offline pooled
              plain under pm <= identity + 12.
  L3 trigger part = pm moves pooled plain by >= +10 % with CI lower > 0 (or "explain"; coverage (c) comes from L1).
  In-range L2s view: >= 95 % of in-home clips keep the transformed (bright, contrast) inside the augmented p1-p99 range of
  ref.json (contrast views scale contrast, brightness views shift the mean, gamma approximated on the clip mean); views out
  of range are descriptive only. T0_nophoto: mean |pooled plain change %| over the 10 L2s views vs the T0 soups' mean
  (expected larger; if not, the sweep has no power).
usage: l2_read.py --chain a23/score/<tag>.json
"""
import argparse, json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); O = SV / "a24x/l"
SOUPS = ["T0t", "T0tR2", "T0tR3", "T0tR4"]
SWEEP = ["b-24", "b-12", "b+12", "b+24", "c0.75", "c0.87", "c1.15", "c1.30", "g0.70", "g1.42"]
HOME = "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl"
ap = argparse.ArgumentParser(); ap.add_argument("--chain", required=True); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
C = json.load(open(a.chain)); pc = C["per_clip"]; F = C["files"]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
day = {key(json.loads(l)["rel_path"]): json.loads(l)["date"][5:] for l in open(HOME) if l.strip()}
clips = sorted(pc[f"{SOUPS[0]}__id"]); assert len(clips) == 193
d29 = np.array([day[c] == "10-29" for c in clips]); IDX = np.random.RandomState(0)


def v(n, j):
    return np.array([pc[n][c][j] for c in clips], float)


def boot(d, mask=None, base=None):
    d = d if mask is None else d[mask]; rs = np.random.RandomState(0); s = d[rs.randint(0, len(d), (a.boot, len(d)))].sum(1)
    out = dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
               p5=round(float(np.percentile(s, 5)), 2), p95=round(float(np.percentile(s, 95)), 2))
    if base:
        out["pct"] = round(100 * out["point"] / base, 2); out["pct_ci"] = [round(100 * x / base, 2) for x in out["ci"]]
        out["pct_p5"] = round(100 * out["p5"] / base, 2); out["pct_p95"] = round(100 * out["p95"] / base, 2)
    return out


def pooled(view, soups=SOUPS):
    if not all(f"{s}__{view}" in pc for s in soups): return None
    dc = sum(v(f"{s}__{view}", 1) - v(f"{s}__id", 1) for s in soups); dp = sum(v(f"{s}__{view}", 0) - v(f"{s}__id", 0) for s in soups)
    idc = sum(v(f"{s}__id", 1) for s in soups); idp = sum(v(f"{s}__id", 0) for s in soups)
    r = dict(chain=boot(dc, base=idc.sum()), plain=boot(dp, base=idp.sum()), id_chain=float(idc.sum()), id_plain=float(idp.sum()),
             chain_1029=boot(dc, d29, idc[d29].sum()), chain_other=boot(dc, ~d29, idc[~d29].sum()))
    off = [(F[f"{s}__{view}"].get("offline", {}).get("plain", {}).get("err"), F[f"{s}__id"].get("offline", {}).get("plain", {}).get("err")) for s in soups]
    if all(x is not None and y is not None for x, y in off):
        r["offline_plain_change"] = int(sum(x - y for x, y in off)); r["offline_plain_id"] = int(sum(y for _, y in off))
    return r


ref = json.load(open(O / "ref.json")); st = json.load(open(O / "l1_stats.json"))["per_clip"]["a20_home"]
rb, rcn = ref["aug_range_p1_p99"]["bright"], ref["aug_range_p1_p99"]["contrast"]


def in_range(view):
    ok = 0
    for c in clips:
        b, k = st[c]["bright"], st[c]["contrast"]
        if view[0] == "b": b = b + float(view[1:])
        elif view[0] == "c": k = k * float(view[1:])
        elif view[0] == "g": b = 255 * (b / 255) ** float(view[1:])
        ok += rb[0] <= b <= rb[1] and rcn[0] <= k <= rcn[1]
    return ok / len(clips)


R = dict(chain=a.chain, views={})
for vw in ["pm", "pm_all", "pmx"] + SWEEP:
    r = pooled(vw)
    if r: R["views"][vw] = r
for vw in SWEEP: R["views"].get(vw, {})["in_range_share"] = round(in_range(vw), 3)
pmh = [(F[f"{s}__pmh"]["offline"]["plain"]["err"], F[f"{s}__id"]["offline"]["plain"]["err"]) for s in SOUPS if f"{s}__pmh" in F]
if len(pmh) == 4:
    R["pmh"] = dict(change=int(sum(x - y for x, y in pmh)), id=int(sum(y for _, y in pmh)), pct=round(100 * sum(x - y for x, y in pmh) / sum(y for _, y in pmh), 2))
    R["pmh"]["reader_sensitive_home_direction"] = R["pmh"]["pct"] > 10
pm, pmx = R["views"].get("pm"), R["views"].get("pmx")
if pm and pmx:
    f29, fo, fx = -pm["chain_1029"]["pct"], -pm["chain_other"]["pct"], -pmx["chain_1029"]["pct"]
    expl = dict(a=bool(f29 >= 25 and pm["chain_1029"]["ci"][1] < 0), b=bool(f29 - fo >= 15), c=bool(f29 - fx >= 10))
    darker = [x for x in ("b-12", "b-24") if x in R["views"]]
    ins = dict(one_sided_1029=bool(pm["chain_1029"]["pct_p5"] > -25), all_days_within_10=bool(-10 <= pm["chain"]["pct_ci"][0] and pm["chain"]["pct_ci"][1] <= 10),
               darker_views_plain_le5=bool(len(darker) == 2 and all(abs(R["views"][x]["plain"]["pct"]) <= 5 for x in darker)))
    inr = [x for x in SWEEP if x in R["views"] and R["views"][x]["in_range_share"] >= 0.95]
    unin = bool(R.get("pmh") and abs(R["pmh"]["pct"]) <= 5 and all(abs(R["views"][x]["plain"]["pct"]) <= 5 for x in inr))
    dep = bool(pm["chain"]["point"] <= -32 and pm["chain"]["ci"][1] < 0 and pm.get("offline_plain_change", 99) <= 12)
    R["reading"] = dict(explain=all(expl.values()), explain_parts=expl, fall_1029_pm=f29, fall_other_pm=fo, fall_1029_pmx=fx,
                        insensitive=all(ins.values()), insensitive_parts=ins, uninformative_about_lighting=unin, in_range_views=inr,
                        deployable_help=dep, l3_trigger_pm_plain=bool(pm["plain"]["pct"] >= 10 and pm["plain"]["pct_ci"][0] > 0),
                        label=("global photometrics explain part of the 10-29 deficit" if all(expl.values()) else
                               "insensitive" if all(ins.values()) else "inconclusive"))
npv = [x for x in SWEEP if f"T0_nophoto__{x}" in pc and "T0_nophoto__id" in pc]
if npv:
    def pct1(s, x):
        return 100 * (v(f"{s}__{x}", 0).sum() - v(f"{s}__id", 0).sum()) / v(f"{s}__id", 0).sum()
    nop = float(np.mean([abs(pct1("T0_nophoto", x)) for x in npv])); t0 = float(np.mean([abs(pct1(s, x)) for s in SOUPS for x in npv if f"{s}__{x}" in pc]))
    R["nophoto_control"] = dict(mean_abs_plain_pct_nophoto=round(nop, 2), mean_abs_plain_pct_T0=round(t0, 2), sweep_has_power=bool(nop > t0),
                                per_view={x: round(pct1("T0_nophoto", x), 2) for x in npv})
(O / f"l2_{Path(a.chain).stem}.json").write_text(json.dumps(R, indent=1) + "\n")
print(json.dumps(R.get("reading"), indent=1)); print(json.dumps(R.get("pmh"))); print(json.dumps(R.get("nophoto_control")))
for vw, r in R["views"].items():
    print(f"{vw:7s} plain {r['plain']['pct']:+6.2f}% {r['plain']['pct_ci']}  chain {r['chain']['pct']:+6.2f}% {r['chain']['pct_ci']}  "
          f"10-29 {r['chain_1029']['pct']:+6.2f}%  other {r['chain_other']['pct']:+6.2f}%  in-range {r.get('in_range_share')}")
