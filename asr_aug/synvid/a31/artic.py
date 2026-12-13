"""PLAN 7.31 item 2: does V7 match the patient's real articulation (mouth opening, movement speed, pace), or does it just make
lip reading easier? Paired real vs synthetic on B70 (heldout30 a_* + conf40 c_*, 69 sentences with a generated clip): every
synthetic clip has the patient's real recording of the same sentence (rows of a22/b/runs.tsv).
Recipes: real, V7 (seeds 1/3/5), C4 (seeds 1/3/5; the same generator without the articulation prompt = what the prompt changed).
Per clip, from the ApNet inner-lip aperture series of the 96x96 judge crop (t2m2 g4.py; 3-frame smoothing; thr_speed as g4/pace13):
  open_p95   peak mouth opening (95th pct of aperture)                         -> mouth opening size
  open_rng   aperture range, p95 - p5 (= g4 likeness "range")                  -> how far the mouth opens and closes
  open_act   mean aperture inside the active span                             -> typical opening while talking
  speed_act  95th pct |d aperture / dt| inside the active span (= pace13)       -> movement speed
  spw        active span seconds per word                                      -> speaking pace
  J / stock  per-clip WER (cap 1) under judge J (patient-tuned, never saw B70) and stock USR 2.0, from a22/b -> readability
Paired per sentence: synthetic value = mean over its seeds; diff = synthetic - real; mean diff, ratio of means, 10k bootstrap
over sentences (seed 20261209). Verdict per metric (frozen before the run, PLAN 7.31.2): "matches" if the diff CI includes 0
and |mean diff| < 10 % of the real mean; "larger" / "smaller" if the CI excludes 0 on that side; else "close, CI excludes 0"
or "unresolved". "Artificially easier" = V7 J WER below real (CI upper < 0) AND V7 opening (open_rng or open_p95) larger
than real (CI lower > 0).
Leakage check: each synthetic clip's first-frame template clip must not be the real clip of the same sentence.
Modes (no env has torch + cv2 on compute nodes):
  artic.py measure   usr2 env    -> a31/artic/artic.json (+ aperture series), summary.md
  artic.py render    devcrop env -> a31/artic/sbs/<sid>.mp4 for 8 sentences (cluster only, patient frames), index.md
Counts / metrics only leave the cluster."""
import json, os, sys, random
from pathlib import Path
import numpy as np

SV = "/scratch/pa2753/synvid"; O = Path(f"{SV}/a31/artic"); O.mkdir(parents=True, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
RECIPES = ("real", "c4", "v7"); MODE = sys.argv[1]
runs = [l.rstrip("\n").split("\t") for l in open(f"{SV}/a22/b/runs.tsv") if l.strip()]
runs = [r for r in runs if r[2] in RECIPES]  # name, set, recipe, seed, rows, judge


def items_for(rows_path):
    run = Path(rows_path).parents[2]
    st = run / "settings.json"
    it = json.load(open(st)).get("items") if st.exists() else None
    if not it and (run / "prep.json").exists():
        v = json.load(open(run / "prep.json")).get("variant")
        it = f"{SV}/a24/items/{v}" if v else None
    return {x["sid"]: x for x in jl(f"{it}/items.jsonl")} if it else {}


if MODE == "measure":
    import importlib.util, torch
    sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_)
    os.environ.setdefault("T2M2_G4", f"{SV}/a21/ltx/g5"); sp_.loader.exec_module(g4)
    st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
    MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]

    def measure(npz, words):
        ap = g4.aperture_series(M, MU, SD, g4.u8(npz), "cpu"); ap = np.convolve(ap, np.ones(3) / 3, mode="same")
        v = np.abs(np.diff(ap)) * 25; act = np.nonzero(v > THR)[0]
        d = dict(frames=len(ap), open_p95=float(np.percentile(ap, 95)), open_rng=float(np.percentile(ap, 95) - np.percentile(ap, 5)),
                 speed_all=float(np.percentile(v, 95)), ap=[round(float(x), 4) for x in ap])
        if len(act):
            a0, a1 = int(act[0]), int(act[-1])
            d.update(open_act=float(ap[a0:a1 + 2].mean()), speed_act=float(np.percentile(v[a0:a1 + 1], 95)),
                     spw=(a1 - a0 + 1) / 25 / max(words, 1), lead=a0 / 25)
        return d

    clips = {}  # recipe -> sid -> {seed: metrics}
    real_src = {}; leak = []
    for name, sset, rec, seed, rows_p, judge_p in runs:
        J = {(x.get("sid") or x["take_id"]): x["wer_cap1"] for x in jl(f"{SV}/a22/b/J/{name}.jsonl")}
        S = {(x.get("sid") or x["take_id"]): x["wer_cap1"] for x in jl(judge_p)}
        items = items_for(rows_p) if rec != "real" else {}
        for r in jl(rows_p):
            sid = r["sid"]
            if not os.path.exists(r["npz_path"]): continue
            d = measure(r["npz_path"], r["words"]); d.update(J=J.get(sid), stock=S.get(sid), valid=r.get("valid", True))
            if rec == "real":
                real_src[sid] = os.path.basename(r["npz_path"])[:-4]
            else:
                d["template"] = items.get(sid, {}).get("template")
            clips.setdefault(rec, {}).setdefault(sid, {})[int(seed)] = d
        print(name, len(clips.get(rec, {})), flush=True)
    for rec in ("c4", "v7"):
        for sid, by in clips[rec].items():
            for seed, d in by.items():
                t = d.get("template"); rs = real_src.get(sid, "")
                if t is None: leak.append((rec, sid, seed, "template unknown"))
                elif rs.endswith(t) or t.endswith(rs.split("__")[-1]): leak.append((rec, sid, seed, "SAME CLIP"))
    K = ["open_p95", "open_rng", "open_act", "speed_act", "spw", "J", "stock"]
    rng = np.random.default_rng(20261209); res = {"n_real": len(clips["real"]), "leak": leak, "metrics": {}}
    L = ["# 7.31.2 articulation: real vs synthetic, B70 paired by sentence", "",
         f"real clips {len(clips['real'])}; first-frame leakage problems: {len([x for x in leak if x[3] == 'SAME CLIP'])} same-clip, "
         f"{len([x for x in leak if x[3] != 'SAME CLIP'])} template unknown", "",
         "| contrast | metric | n sent | real mean | synth mean | ratio | mean diff [95% CI] | verdict |", "|---|---|---|---|---|---|---|---|"]
    for a, b in (("v7", "real"), ("c4", "real"), ("v7", "c4")):
        for k in K:
            sids = [s for s in clips[a] if s in clips[b]]
            pa = {s: [d[k] for d in clips[a][s].values() if d.get(k) is not None] for s in sids}
            pb = {s: [d[k] for d in clips[b][s].values() if d.get(k) is not None] for s in sids}
            sids = [s for s in sids if pa[s] and pb[s]]
            xa = np.array([np.mean(pa[s]) for s in sids]); xb = np.array([np.mean(pb[s]) for s in sids]); dd = xa - xb
            bs = dd[rng.integers(0, len(dd), (10000, len(dd)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            if lo <= 0 <= hi: verdict = "matches" if abs(dd.mean()) < 0.1 * abs(xb.mean()) else "unresolved"
            else: verdict = "larger" if lo > 0 else "smaller"
            res["metrics"][f"{a}-{b}:{k}"] = dict(n=len(sids), mean_a=float(xa.mean()), mean_b=float(xb.mean()), diff=float(dd.mean()),
                                                ci=[float(lo), float(hi)], ratio=float(xa.mean() / xb.mean()) if xb.mean() else None, verdict=verdict)
            L.append(f"| {a} - {b} | {k} | {len(sids)} | {xb.mean():.3f} | {xa.mean():.3f} | {xa.mean() / xb.mean() if xb.mean() else float('nan'):.2f} | "
                     f"{dd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {verdict} |")
    m = res["metrics"]
    easier = m["v7-real:J"]["ci"][1] < 0 and (m["v7-real:open_rng"]["ci"][0] > 0 or m["v7-real:open_p95"]["ci"][0] > 0)
    res["artificially_easier"] = easier
    L += ["", f"Artificially easier (V7 J below real AND V7 opening larger): **{easier}**"]
    json.dump(res, open(O / "artic.json", "w"), indent=1)
    json.dump(clips, open(O / "series.json", "w"))  # cluster only (aperture series per clip)
    (O / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

elif MODE == "render":  # devcrop env: cv2 + av
    import cv2
    clips = json.load(open(O / "series.json")); R = {}
    for name, sset, rec, seed, rows_p, judge_p in runs:
        for r in jl(rows_p): R[(rec, int(seed), r["sid"])] = r
    TILES = [("real", 0), ("c4", 1), ("v7", 1), ("v7", 3), ("v7", 5)]
    ok = sorted(s for s in clips["real"] if all((rec, sd, s) in R and str(sd) in clips[rec].get(s, {}) for rec, sd in TILES))
    h = [s for s in ok if s.startswith("a_")]; c = [s for s in ok if s.startswith("c_")]
    rr = random.Random(20261209); pick = sorted(rr.sample(h, 4) + rr.sample(c, 4))
    SB = O / "sbs"; SB.mkdir(exist_ok=True); T = 192; PH = 120; idx = ["| sid | words | " + " | ".join(f"{a} s{b} J WER" for a, b in TILES) + " |",
                                                                           "|---" * (len(TILES) + 2) + "|"]
    COL = [(255, 255, 255), (80, 160, 255), (80, 220, 80), (60, 180, 60), (40, 140, 40)]
    for sid in pick:
        fr, ap, lab = [], [], []
        for (rec, sd), col in zip(TILES, COL):
            with np.load(R[(rec, sd, sid)]["npz_path"]) as z: g = np.clip(np.rint(z["gray96"].astype(np.float32)), 0, 255).astype(np.uint8)
            m = clips[rec][sid][str(sd)]; fr.append(g); ap.append(np.array(m["ap"])); lab.append(f"{rec} s{sd} J {m['J'] if m['J'] is not None else -1:.2f}")
        n = max(len(f) for f in fr); allap = np.concatenate(ap); lo_, hi_ = float(allap.min()), float(allap.max()) + 1e-6
        out = cv2.VideoWriter(str(SB / f"{sid}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (T * len(TILES), T + 20 + PH))
        for t in range(n):
            canvas = np.zeros((T + 20 + PH, T * len(TILES), 3), np.uint8)
            for i, g in enumerate(fr):
                im = cv2.resize(g[min(t, len(g) - 1)], (T, T), interpolation=cv2.INTER_CUBIC)
                canvas[20:20 + T, i * T:(i + 1) * T] = im[..., None]
                cv2.putText(canvas, lab[i], (i * T + 3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL[i], 1)
                if t >= len(g): cv2.putText(canvas, "ended", (i * T + 60, 20 + T - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
            W = T * len(TILES); y0 = T + 20
            for i, a in enumerate(ap):  # aperture traces, shared y scale, shared time axis (frames)
                pts = np.array([[int(j * (W - 1) / max(n - 1, 1)), y0 + PH - 4 - int((a[j] - lo_) / (hi_ - lo_) * (PH - 8))] for j in range(len(a))], np.int32)
                cv2.polylines(canvas, [pts], False, COL[i], 1)
            x = int(t * (W - 1) / max(n - 1, 1)); cv2.line(canvas, (x, y0), (x, y0 + PH), (0, 0, 255), 1)
            out.write(canvas)
        out.release()
        idx.append(f"| {sid} | {R[('real', 0, sid)]['words']} | " + " | ".join(l.split(' J ')[1] for l in lab) + " |")
    (SB / "index.md").write_text("Tiles left to right: " + ", ".join(f"{a} seed {b}" for a, b in TILES) +
                                 ". All clips start at frame 0 (not time-aligned to speech onset). Bottom: ApNet mouth-opening trace per tile, "
                                 "same colours, shared scale; red cursor = current frame.\n\n" + "\n".join(idx) + "\n")
    print("rendered", pick)
