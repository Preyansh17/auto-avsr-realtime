#!/usr/bin/env python3
"""PLAN 7.27 C2 readout (`c2_read.py`): synthetic training clips generated from in-home first frames, day-fold rule.
C2_F1 = T0 base + D30_1k2 recipe with the corpus generated from F1-day frames (F1 = 10-28, 10-29, 11-02); C2_F2 likewise
from F2-day frames (10-30, 10-31, 11-03, 11-04). No clip is scored by a model that saw a frame from its own day:
  H (primary)  per clip: C2_F2 on F1 clips, C2_F1 on F2 clips (193 clips).
Rules (7.24.0 / 7.24a, frozen, applied to H):
  reference    per-clip mean of the four Torch T0 soups T0t, T0tR2, T0tR3, T0tR4 (chain 88.0, plain 117.75, offline 77.5).
  screen       H chain total <= ref - 6 (point) -> replicate both fold models with seeds 2/4/5/6 (soupR2).
  harm         two-sided 95 % CI lower > 0.
  confirmed    (when C2_F1R2 and C2_F2R2 exist) H2 = C2_F2R2 on F1 + C2_F1R2 on F2: H2 <= ref - 8 and one-sided 95 % upper < 0;
               mean plain(H, H2) <= ref plain; offline plain(H2) <= ref offline + 1.5 (offline of a hybrid = mean of its two
               models; the offline set is not in-home, so no fold split applies).
  attribution  H - CTL, CTL = per-clip mean of D30_1k2 (seeds 1/3/7/42) and D30_1k2R2 (2/4/5/6) (same sentences, share,
               recipe; MacBook first frames): "in-home frames better" if point <= -8 AND CI upper < 0, "worse" if point >= +8
               AND CI lower > 0, else "not separable" (the clip bootstrap ignores soup-to-soup noise, single-soup SD ~6, so
               the +-8 floor is added). Reported whatever the screen says; a harm verdict of H vs T0 is read together with
               it (the control itself is +10 vs T0).
Descriptive only: per-fold contrasts (each fold model on the other fold's clips, vs ref and vs D30_1k2, bootstrap within the
fold); the leaky same-day hybrid S = C2_F1 on F1 + C2_F2 on F2 (frames from the test clips themselves: NOT a result).
Paired clip bootstrap 10k, RandomState(0).randint(0, n, (10000, n)) over sorted clip ids (same draws as a24x_read.py for n=193).
Counts only. usage: c2_read.py --chain a23/score/<tag>.json --names names.json"""
import argparse, json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a27/read"; OUT.mkdir(parents=True, exist_ok=True)
REF = ["T0t", "T0tR2", "T0tR3", "T0tR4"]
FOLD = {"2026-10-28": 1, "2026-10-29": 1, "2026-11-02": 1, "2026-10-30": 2, "2026-10-31": 2, "2026-11-03": 2, "2026-11-04": 2}
ap = argparse.ArgumentParser(); ap.add_argument("--chain", required=True); ap.add_argument("--names", required=True)
ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
C = json.load(open(a.chain)); pc = C["per_clip"]; F = C["files"]
for n in REF + ["D30_1k2", "D30_1k2R2", "C2_F1", "C2_F2"]:
    assert n in pc, n
clips = sorted(pc[REF[0]]); assert len(clips) == 193 and all(sorted(pc[n]) == clips for n in pc)
cov = json.load(open(SV / "a23/cov/covariates.json")); fold = np.array([FOLD[cov[c]["date"]] for c in clips])
assert (fold == 1).sum() == 92 and (fold == 2).sum() == 101, ((fold == 1).sum(), (fold == 2).sum())
have = lambda n: n in pc
vec = lambda n, j: np.array([pc[n][c][j] for c in clips], float)  # j: 0 plain, 1 chain
off = lambda n: F[n].get("offline", {}).get("plain", {}).get("err")
refc = np.mean([vec(r, 1) for r in REF], 0); refp = np.mean([vec(r, 0) for r in REF], 0); ref_off = float(np.mean([off(r) for r in REF]))
IDX = {}


def boot(d):
    n = len(d)
    if n not in IDX: IDX[n] = np.random.RandomState(0).randint(0, n, (a.boot, n))
    s = d[IDX[n]].sum(1)
    return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
                upper95_one_sided=round(float(np.percentile(s, 95)), 2))


def hyb(m_for_f1, m_for_f2, j):
    return np.where(fold == 1, vec(m_for_f1, j), vec(m_for_f2, j))


Hc, Hp = hyb("C2_F2", "C2_F1", 1), hyb("C2_F2", "C2_F1", 0); H_off = float(np.mean([off("C2_F1"), off("C2_F2")]))
Dc, Dp = (vec("D30_1k2", 1) + vec("D30_1k2R2", 1)) / 2, (vec("D30_1k2", 0) + vec("D30_1k2R2", 0)) / 2
MERGE = {f: json.load(open(SV / f"a27/merge_F{f}.json")) for f in (1, 2)}
R = dict(chain=a.chain, ref_chain=round(float(refc.sum()), 2), ref_plain=round(float(refp.sum()), 2), ref_offline_plain=ref_off,
         totals={n: dict(plain=int(vec(n, 0).sum()), chain=int(vec(n, 1).sum()), offline_plain=off(n)) for n in pc},
         H=dict(chain=round(float(Hc.sum()), 2), plain=round(float(Hp.sum()), 2), offline_plain_mean=H_off),
         CTL=dict(chain=round(float(Dc.sum()), 2), plain=round(float(Dp.sum()), 2),
                  offline_plain_mean=float(np.mean([off("D30_1k2"), off("D30_1k2R2")]))),
         corpora=dict(F1=MERGE[1], F2=MERGE[2]))
v = dict(chain=boot(Hc - refc), plain=boot(Hp - refp)); d = v["chain"]["point"]
v.update(screen_pass=bool(d <= -6), harm=bool(v["chain"]["ci"][0] > 0))
conf = None
if have("C2_F1R2") and have("C2_F2R2"):
    H2c, H2p = hyb("C2_F2R2", "C2_F1R2", 1), hyb("C2_F2R2", "C2_F1R2", 0); H2_off = float(np.mean([off("C2_F1R2"), off("C2_F2R2")]))
    b = boot(H2c - refc); pm = (Hp.sum() + H2p.sum()) / 2
    ok = b["point"] <= -8 and b["upper95_one_sided"] < 0 and pm <= refp.sum() and H2_off <= ref_off + 1.5
    conf = dict(H2_vs_ref=b, mean_plain_H_H2=round(float(pm), 2), ref_plain=round(float(refp.sum()), 2), H2_offline_plain=H2_off,
                offline_bar=round(ref_off + 1.5, 2), pooled_H_H2_reported_only=boot(Hc + H2c - 2 * refc), confirmed=bool(ok))
v["confirmation"] = conf
v["verdict"] = ("confirmed help" if conf and conf["confirmed"] else "harm vs T0 (read with H - CTL)" if v["harm"] else
                "screen pass: replicate C2_F1 and C2_F2 (seeds 2/4/5/6)" if v["screen_pass"] and not conf else
                "no change at a resolution of ~-10 errors")
R["H_vs_ref"] = v
att = dict(chain=boot(Hc - Dc), plain=boot(Hp - Dp)); ci = att["chain"]["ci"]; pt = att["chain"]["point"]
att["label"] = ("in-home frames better" if pt <= -8 and ci[1] < 0 else "in-home frames worse" if pt >= 8 and ci[0] > 0
                else "not separable")
att["control_soups_chain"] = [R["totals"]["D30_1k2"]["chain"], R["totals"]["D30_1k2R2"]["chain"]]
R["H_minus_CTL"] = att
R["descriptive"] = dict(CTL_vs_ref=dict(chain=boot(Dc - refc), plain=boot(Dp - refp)),
                        D30_1k2R2_minus_D30_1k2=boot(vec("D30_1k2R2", 1) - vec("D30_1k2", 1)))
for fo, m in ((1, "C2_F2"), (2, "C2_F1")):
    k = fold == fo
    R["descriptive"][f"F{fo}_clips_{m}"] = dict(n=int(k.sum()), vs_ref=boot((vec(m, 1) - refc)[k]), vs_CTL=boot((vec(m, 1) - Dc)[k]),
                                                 ref_chain=round(float(refc[k].sum()), 2), model_chain=int(vec(m, 1)[k].sum()))
Sc = hyb("C2_F1", "C2_F2", 1)
R["descriptive"]["leaky_same_day_S_NOT_A_RESULT"] = dict(chain=round(float(Sc.sum()), 2), vs_ref=boot(Sc - refc), S_minus_H=boot(Sc - Hc))
tag = Path(a.chain).stem; (OUT / f"c2_read_{tag}.json").write_text(json.dumps(R, indent=1) + "\n")
print(json.dumps(dict(H=R["H"], CTL=R["CTL"], corpora_kept={f: MERGE[f]["rows"] for f in (1, 2)},
                      H_vs_ref=dict(chain=v["chain"], plain=v["plain"], verdict=v["verdict"]), H_minus_CTL=att,
                      CTL_vs_ref=R["descriptive"]["CTL_vs_ref"]["chain"]), indent=1))
