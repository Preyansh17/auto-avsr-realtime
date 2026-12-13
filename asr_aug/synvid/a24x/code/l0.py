#!/usr/bin/env python3
"""PLAN 7.24a L0 (primary for Q1): does lighting similarity or topic similarity track the HW2 same-day training gain?
Re-scoring only, CPU job, Tianyu's HW2 / HW1 results read-only (nothing written under /scratch/th3482). Counts / statistics
only in the output (no transcript text).

g_i = errors(hw2/rc0sp)_i - errors(hw2/rh4sp)_i summed over seeds 1 + 7, WiSE 0.75 (fold k = rcv{k}_home_val; 193 clips).
Secondary: the normalised-target pair rc0 / rh4 (rh4 seed 7 lacks one fold -> clips with both seeds only).
For clip i in fold f, training home clips T_f = rcv{f}_home_train, split by date into same day / other days:
  p_L = d_other - d_same, d = Euclidean distance of clip i's (bright, contrast) (L1 masked definitions from a24x/l/l1_stats.json,
        z-scored over the 193) to the per-feature median of T_f's same-day / other-day clips (higher = more like its own day);
  p_T = maxF1_same - maxF1_other, token-F1 (multiset) of clip i's reference against each T_f reference of the same / other
        days (bigram-F1 secondary). Clips with no same-day training clip are dropped (counted).
Readout: Spearman(g, p_L), Spearman(g, p_T), and each partial Spearman on the other (rank partial correlation), clip bootstrap
10k seed 0 (percentile CI). Reading: "lighting similarity tracks the same-day gain" if rho(g, p_L) >= 0.15 with CI lower > 0
AND the partial on p_T has CI lower > 0; same rule for topic. HW1 day rows (descriptive): per test day, photometric distance of
the day median to the train-day median (10-28 + 10-30 home clips) and the HW1 gain errors(hm0) - errors(hm4) (4-seed soups).
HW2 recipe: --aug-photo (Tianyu's s3v34_ctxsmoke_bp.sbatch reuses "HW2 rh4sp data/aug" and passes --aug-photo).
usage: l0.py   (run after `l1.py stats`)
"""
import glob, json, re
from collections import Counter
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); O = SV / "a24x/l"
H = "/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1/bp"
R = Path("/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles")
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
W = lambda t: re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


def preds(arm, k, s):
    p = f"{H}/hw2/{arm}/f{k}/seed{s}/a0.75/evaluation/rcv{k}_home_val.predictions.json"
    try:
        return {key(r["rel_path"]): r["edit_distance"] for r in json.load(open(p))}
    except FileNotFoundError:
        return None


def f1(a, b):
    ca, cb = Counter(a), Counter(b); ov = sum((ca & cb).values())
    return 0.0 if ov == 0 else 2 * ov / (sum(ca.values()) + sum(cb.values()))


bigr = lambda w: [" ".join(w[i:i + 2]) for i in range(len(w) - 1)] or w


def rank(x):
    x = np.asarray(x, float); o = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x):
        m = x == v
        if m.sum() > 1: r[m] = r[m].mean()
    return r


def rs(x, y):
    a, b = rank(x), rank(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def partial(x, y, z):
    rxy, rxz, ryz = rs(x, y), rs(x, z), rs(y, z)
    d = (1 - rxz ** 2) * (1 - ryz ** 2)
    return float((rxy - rxz * ryz) / np.sqrt(d)) if d > 0 else float("nan")


def boot(fn, *cols, n=10000):
    cols = [np.asarray(c, float) for c in cols]; r = np.random.RandomState(0); out = []
    for _ in range(n):
        i = r.randint(0, len(cols[0]), len(cols[0])); out.append(fn(*[c[i] for c in cols]))
    out = np.asarray(out); out = out[np.isfinite(out)]
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


def analyse(g, pL, pT, pT2):
    res = {"n": len(g)}
    for nm, x, z in (("light", pL, pT), ("topic", pT, pL), ("topic_bigram", pT2, pL)):
        res[nm] = dict(rho=round(rs(g, x), 3), ci=boot(rs, g, x), partial=round(partial(g, x, z), 3), partial_ci=boot(partial, g, x, z))
        res[nm]["tracks"] = bool(res[nm]["rho"] >= 0.15 and res[nm]["ci"][0] > 0 and res[nm]["partial_ci"][0] > 0)
    return res


def main():
    st = json.load(open(O / "l1_stats.json"))["per_clip"]["a20_home"]
    ks = sorted(st); assert len(ks) == 193
    zb = np.array([st[k]["bright"] for k in ks]); zc = np.array([st[k]["contrast"] for k in ks])
    Z = {k: np.array([(st[k]["bright"] - zb.mean()) / zb.std(), (st[k]["contrast"] - zc.mean()) / zc.std()]) for k in ks}
    out = {"hw2_recipe_aug_photo": True, "pairs": {}}
    for pair, (ca, ha) in {"spoken_rc0sp_rh4sp": ("rc0sp", "rh4sp"), "normalised_rc0_rh4": ("rc0", "rh4")}.items():
        g, pL, pT, pT2, drop, nofile = [], [], [], [], 0, []
        for f in range(5):
            P = {(arm, s): preds(arm, f, s) for arm in (ca, ha) for s in (1, 7)}
            if any(v is None for v in P.values()):
                nofile.append(f); continue
            val = jl(R / f"rcv{f}_home_val.jsonl"); tr = jl(R / f"rcv{f}_home_train.jsonl")
            for r in val:
                k = key(r["rel_path"]); dte = r["date"]
                same = [t for t in tr if t["date"] == dte]; oth = [t for t in tr if t["date"] != dte]
                if not same or not oth or k not in Z:
                    drop += 1; continue
                ms = np.median([Z[key(t["rel_path"])] for t in same], 0); mo = np.median([Z[key(t["rel_path"])] for t in oth], 0)
                pL.append(float(np.linalg.norm(Z[k] - mo) - np.linalg.norm(Z[k] - ms)))
                w = W(r["raw_sentence"])
                pT.append(max(f1(w, W(t["raw_sentence"])) for t in same) - max(f1(w, W(t["raw_sentence"])) for t in oth))
                pT2.append(max(f1(bigr(w), bigr(W(t["raw_sentence"]))) for t in same) - max(f1(bigr(w), bigr(W(t["raw_sentence"]))) for t in oth))
                g.append(sum(P[(ca, s)][k] - P[(ha, s)][k] for s in (1, 7)))
        res = analyse(g, pL, pT, pT2); res.update(dropped_no_same_or_other_day=drop, folds_missing_a_file=nofile, total_gain=int(sum(g)))
        out["pairs"][pair] = res
    # HW1 day-level rows (descriptive): train days 10-28 + 10-30 (dc_home_all dates)
    days = {key(r["rel_path"]): r["date"][5:] for r in jl(R / "dc_home_all.jsonl")}
    e = {}
    for arm in ("hm0", "hm4"):
        e[arm] = {}  # hm4 stores only its test days (dc_home_val + dc_home_test); hm0 stores dc_home_all
        for role in ("dc_home_all", "dc_home_val", "dc_home_test"):
            for f in glob.glob(f"{H}/hw1/{arm}/main/soup71423_a0.75/*/evaluation/{role}.predictions.json"):
                e[arm].update({key(r["rel_path"]): r["edit_distance"] for r in json.load(open(f))})
    trd = [k for k in ks if days.get(k) in ("10-28", "10-30")]; mt = np.median([Z[k] for k in trd], 0)
    rows = {}
    for d in sorted(set(days[k] for k in ks) - {"10-28", "10-30"}):
        kd = [k for k in ks if days[k] == d]
        rows[d] = dict(clips=len(kd), photo_dist_to_train_days=round(float(np.linalg.norm(np.median([Z[k] for k in kd], 0) - mt)), 3),
                       hw1_gain=(sum(e["hm0"][k] - e["hm4"][k] for k in kd) if all(k in e["hm0"] and k in e["hm4"] for k in kd) else None),
                       hw1_clips_scored=sum(k in e["hm0"] and k in e["hm4"] for k in kd))
    out["hw1_day_rows"] = rows
    out["reading"] = {p: ("both" if v["light"]["tracks"] and v["topic"]["tracks"] else "lighting" if v["light"]["tracks"] else
                          "topic" if v["topic"]["tracks"] else "neither (not detected)") for p, v in out["pairs"].items()}
    (O / "l0.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
