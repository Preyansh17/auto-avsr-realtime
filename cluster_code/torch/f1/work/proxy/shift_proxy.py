"""Shift proxy: candidate-minus-baseline est-LB under the test-only affinity mix (Codex spec, trackB_log section 30).

Usage:
  python -I analysis/shift_proxy.py <base_perclip> <cand_perclip> [--oof] [--root DIR] [--anchored pass|zero]
                                    [--anchor-gain G] [--boot N] [--pool K] [--json OUT]

Per-clip inputs (CSV, or parquet; one row per clip; both files may list more clips, the intersection is used):
  * columns: clip_id (or clip_id as the index) and score (clip score 0.10 + 0.25 s_start + 0.15 s_span + 0.50 s_path);
    track is optional (taken from the base file, else train.csv). s_start, s_span, s_path are optional but needed for
    the component-wise anchored pass-through; without them the anchored rows use the overall score slope.
    If s_* are missing but e_start (m), e_span (m), e_path (RMSE/len) exist, s_* are rebuilt with the metric formulas.
  * accepted producers: analysis/addon_eval.py perclip_<arm>_{ho,oof}.csv; work/qpts/*/pc_{ho,oof}.csv;
    bundle/v3_bundle/a1_v3_refine2/eval_oof.csv; bundle/a1_oof_predictions_v2.csv (score, s_*); any
    src/metric.py score() output (index clip_id). Rows files without scores (x1..y6) are NOT accepted: score them
    first (addon_eval.py does this identically for every arm).
  Holdout deltas use the aff1 of role "ho", --oof uses role "oof".

Method. aff1 = mean over preds/align_seg{2,1,4}full of the clip's best-lap appearance affinity. Seen test clips are split
into exact (overlap_detect score >= 0.995, delta 0), anchored (v5m anchor rows; delta passes through the anchor merge:
0.25 f_start d_start + 0.15 f_span d_span + 0.50 f_path d_path, f_* the slopes anchor-vs-base of preds/anchor/
anchor_eval_val.csv (path factor 1: the merge keeps the stacker path)), train-touching (chain with an exact or anchored
clip) and test-only (the rest). Within each circuit the paired per-clip delta is averaged per aff1 band (edges frozen:
0.6/0.7/0.75/0.8/0.85/0.9/0.95), pooled by shrinkage (cell -> cross-track band mean -> grand mean; K = 10 pseudo
clips), and weighted by that circuit's own band shares of each class. circuit delta = sum over classes of
(class rows / all seen test rows of the circuit) x class delta; est-LB = mean over the 20 seen circuits x 20/23.
CI: lap bootstrap (whole laps of the holdout / OOF set resampled, shares fixed).
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EDGES = [0, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01]
NB = len(EDGES) - 1
QN = ["score", "s_start", "s_span", "s_path"]
SEEN_LB_FACTOR = 20 / 23


def _read(p):
    p = str(p)
    d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
    if "clip_id" in d.columns:
        d = d.set_index("clip_id")
    d.index.name = "clip_id"
    d = d[~d.index.duplicated()]
    if "s_start" not in d.columns and {"e_start", "e_span", "e_path"} <= set(d.columns):
        d["s_start"] = np.clip(1 - d.e_start / 100, 0, 1)
        d["s_span"] = np.clip(1 - d.e_span / 60, 0, 1)
        d["s_path"] = np.nan_to_num(np.clip(1 - d.e_path / 0.2, 0, 1))
    return d


class Ctx:
    """Everything that does not depend on the candidate: aff1 per role, test classes, laps, anchor factors."""

    def __init__(self, root="/scratch/pa2753/f1", anchor_rows=None):
        R = Path(root)
        self.R = R
        al = []
        for d in ("align_seg2full", "align_seg1full", "align_seg4full"):
            x = pd.concat([pd.read_csv(f, usecols=["clip_id", "role", "aff1"]) for f in sorted(glob.glob(str(R / "preds" / d / "align_*.csv")))])
            al.append(x.drop_duplicates(["clip_id", "role"]).set_index(["role", "clip_id"]).aff1.rename(d))
        self.aff = pd.concat(al, axis=1).mean(1)  # indexed (role, clip_id)
        ov = pd.read_csv(R / "preds/end_stack/overlap_detect.csv").set_index("clip_id")
        ar = anchor_rows or R / "repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv"
        if not Path(ar).exists():
            ar = R / "preds/a1_mlpe/../../repo_b/output/a1_mlpe/v5m_anchor_rows_v5l.csv"
        an = set(pd.read_csv(ar).clip_id)
        ex = set(ov.index[ov.score >= 0.995])
        ch = pd.read_csv(R / "preds/test_chains/chains_test.csv")
        bad = set()
        for _, g in ch.groupby("chain"):
            if set(g.clip_id) & (ex | an):
                bad |= set(g.clip_id)
        kind = np.where(ov.index.isin(ex), "exact", np.where(ov.index.isin(an), "anchored", np.where(ov.index.isin(bad), "touch", "testonly")))
        self.test = pd.DataFrame({"track": ov.track, "kind": kind}, index=ov.index)
        self.test["aff1"] = self.aff.xs("test", level="role").reindex(ov.index).to_numpy()
        self.test["band"] = pd.cut(self.test.aff1, EDGES, labels=False)
        self.tracks = sorted(set(pd.read_csv(R / "data/train.csv", usecols=["track"]).track))
        fo = pd.read_csv(R / "splits/folds.csv").set_index("clip_id")
        self.lap = fo.track + ":" + fo.lap_id.astype(str)
        a = pd.read_csv(R / "preds/anchor/anchor_eval_val.csv")
        b = a[a["var"] == "base"].set_index("clip_id")
        c = a[a["var"] == "anchor"].set_index("clip_id").loc[b.index]

        def comp(x):
            return {"s_start": np.clip(1 - x.e_start / 100, 0, 1), "s_span": np.clip(1 - x.e_span / 60, 0, 1)}
        cb, cc = comp(b), comp(c)
        self.f = {k: float(np.cov(cc[k], cb[k])[0, 1] / cb[k].var()) for k in cb}
        self.f["s_path"] = 1.0
        self.f["score"] = float(np.cov(c.score, b.score)[0, 1] / b.score.var())
        self.anchor_gain_val = float((c.score - b.score).mean())

    def summary(self):
        t = self.test
        return t.groupby("kind").size().to_dict()


def paired(base, cand, ctx, role):
    ids = base.index.intersection(cand.index)
    comps = [q for q in QN if q in base.columns and q in cand.columns]
    d = pd.DataFrame({q: (cand.loc[ids, q] - base.loc[ids, q]).astype(float) for q in comps})
    src = base if "track" in base.columns else cand
    d["track"] = src["track"].reindex(ids).to_numpy() if "track" in src.columns else np.nan
    d["aff1"] = ctx.aff.xs(role, level="role").reindex(ids).to_numpy()
    d["band"] = pd.cut(d.aff1, EDGES, labels=False)
    d["lap"] = ctx.lap.reindex(ids).to_numpy()
    d = d[d.track.isin(ctx.tracks)]
    return d


def _cell_sums(d, tracks):
    """sums[(track, band, q)], counts[(track, band)] as dense arrays (T, NB, 4) / (T, NB); NaN-aff1 rows go to band NB (extra)."""
    T = len(tracks)
    ti = pd.Series(range(T), index=tracks)
    t = d.track.map(ti).to_numpy()
    b = d.band.fillna(NB).astype(int).to_numpy()
    S = np.zeros((T, NB + 1, 4)); N = np.zeros((T, NB + 1))
    for j, q in enumerate(QN):
        v = d[q].to_numpy() if q in d.columns else np.zeros(len(d))
        np.add.at(S[:, :, j], (t, b), v)
    np.add.at(N, (t, b), 1.0)
    return S, N


def _est_from_cells(S, N, W, F, K, anchor_gain, anchored):
    """S (T,NB+1,4), N (T,NB+1); W dict class -> (T, NB+1) mass (rows of class in cell / all seen test rows of the circuit).
    Returns per-circuit delta (T,), pooled cell means mu (T,NB+1,4)."""
    Sb, Nb = S.sum(0), N.sum(0)
    G = S.sum((0, 1)) / max(N.sum(), 1)
    Mb = (Sb + K * G) / (Nb[:, None] + K)                  # band means, shrunk to the grand mean
    mu = (S + K * Mb[None]) / (N[:, :, None] + K)           # circuit-band means, shrunk to the band mean
    # NaN-aff1 bin: use the circuit's pooled mean over all bands
    tot = (S.sum(1) + K * G) / (N.sum(1)[:, None] + K)
    mu[:, NB, :] = tot
    out = np.zeros(S.shape[0])
    for kind, w in W.items():
        if kind == "exact":
            continue
        if kind == "anchored":
            if anchored == "zero":
                continue
            comp = (0.25 * F["s_start"] * mu[:, :, 1] + 0.15 * F["s_span"] * mu[:, :, 2] + 0.50 * F["s_path"] * mu[:, :, 3]) \
                if (np.abs(S[:, :, 1:]).sum() > 0) else F["score"] * mu[:, :, 0]
            out += (w * (comp + anchor_gain)).sum(1)
        else:
            out += (w * mu[:, :, 0]).sum(1)
    return out, mu


def class_mass(ctx, tracks):
    T = len(tracks)
    ti = pd.Series(range(T), index=tracks)
    t = ctx.test[ctx.test.track.isin(tracks)]
    W = {}
    ntot = t.groupby("track").size().reindex(tracks).to_numpy().astype(float)
    for kind in ("exact", "anchored", "touch", "testonly"):
        m = np.zeros((T, NB + 1))
        x = t[t.kind == kind]
        np.add.at(m, (x.track.map(ti).to_numpy(), x.band.fillna(NB).astype(int).to_numpy()), 1.0)
        W[kind] = m / ntot[:, None]
    return W


def proxy(d, ctx, K=10, anchored="pass", anchor_gain=0.0, boot=1000, seed=0):
    tracks = ctx.tracks
    S, N = _cell_sums(d, tracks)
    W = class_mass(ctx, tracks)
    ag_mass = 0.0
    # anchor_gain = per-anchored-clip extra gain (anchor stage itself); entered inside _est_from_cells per anchored mass
    per, mu = _est_from_cells(S, N, W, ctx.f, K, anchor_gain, anchored)
    est = per.mean() * SEEN_LB_FACTOR
    # coverage: test-only mass in cells with < 10 clips (circuit-band) / band with < 10 clips cross-track
    to = W["testonly"][:, :NB]
    sparse_cell = (N[:, :NB] < 10)
    sparse_band = (N.sum(0)[:NB] < 10)[None, :].repeat(len(tracks), 0)
    mass_tot = to.sum(1)
    cov = {"testonly_mass_sparse_cell": float(((to * sparse_cell).sum(1) / mass_tot).mean()),
           "testonly_mass_sparse_band": float(((to * sparse_band).sum(1) / mass_tot).mean()),
           "testonly_rows_missing_aff1": int(((ctx.test.kind == "testonly") & ctx.test.aff1.isna()).sum())}
    res = {"est_lb": float(est), "coverage": cov, "n_clips": int(len(d)), "per_circuit": dict(zip(tracks, per.tolist()))}
    plain = d.groupby("track")["score"].mean().mean() * SEEN_LB_FACTOR
    res["plain_est_lb"] = float(plain)
    if boot:
        rng = np.random.default_rng(seed)
        laps = d.lap.fillna("na").to_numpy()
        ul, inv = np.unique(laps, return_inverse=True)
        T = len(tracks)
        ti = pd.Series(range(T), index=tracks)
        t = d.track.map(ti).to_numpy(); b = d.band.fillna(NB).astype(int).to_numpy()
        # per-lap cell sums, flattened (laps, T*(NB+1)*4) and counts (laps, T*(NB+1))
        LS = np.zeros((len(ul), T, NB + 1, 4)); LN = np.zeros((len(ul), T, NB + 1))
        for j, q in enumerate(QN):
            v = d[q].to_numpy() if q in d.columns else np.zeros(len(d))
            np.add.at(LS[:, :, :, j], (inv, t, b), v)
        np.add.at(LN, (inv, t, b), 1.0)
        out, outp = [], []
        for _ in range(boot):
            w = np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)).astype(float)
            Sx = np.tensordot(w, LS, 1); Nx = np.tensordot(w, LN, 1)
            p, _m = _est_from_cells(Sx, Nx, W, ctx.f, K, anchor_gain, anchored)
            out.append(p.mean() * SEEN_LB_FACTOR)
            with np.errstate(invalid="ignore"):
                sc = Sx[:, :, 0].sum(1) / np.maximum(Nx.sum(1), 1)
            outp.append(sc.mean() * SEEN_LB_FACTOR)
        res["ci95"] = [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
        res["plain_ci95"] = [float(np.percentile(outp, 2.5)), float(np.percentile(outp, 97.5))]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("cand")
    ap.add_argument("--oof", action="store_true")
    ap.add_argument("--root", default="/scratch/pa2753/f1")
    ap.add_argument("--anchored", default="pass", choices=["pass", "zero"])
    ap.add_argument("--anchor-gain", type=float, default=0.0, help="extra per-anchored-clip gain of the anchor stage itself")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--pool", type=float, default=10.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    ctx = Ctx(a.root)
    role = "oof" if a.oof else "ho"
    base, cand = _read(a.base), _read(a.cand)
    if "track" not in base.columns and "track" not in cand.columns:
        tr = pd.read_csv(Path(a.root) / "data/train.csv").set_index("clip_id")
        base["track"] = tr.track.reindex(base.index)
    d = paired(base, cand, ctx, role)
    r = proxy(d, ctx, a.pool, a.anchored, a.anchor_gain, a.boot)
    print(f"{role}: {r['n_clips']} paired clips; test classes {ctx.summary()}; anchored pass-through "
          f"f_start {ctx.f['s_start']:.3f} f_span {ctx.f['s_span']:.3f} f_path {ctx.f['s_path']:.1f}")
    print(f"plain est-LB   {r['plain_est_lb']:+.5f}  CI {r.get('plain_ci95')}")
    print(f"proxy est-LB   {r['est_lb']:+.5f}  CI {r.get('ci95')}")
    print(f"coverage: {r['coverage']}")
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
