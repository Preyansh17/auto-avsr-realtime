"""A24 report video (2026-11-25, Preyansh: "Add a video where the mouth speed/length/start time of generated clip is close
to the real one but WER is bad"). Two tiles: real | generated, heldout30, face + mouth (colour ROI over the judge's grey
crop), as speed_pair.py. Cluster only (patient frames).
Pick rule (fixed before looking at any candidate): all valid clips of C4, V5 (auto-duration), endsil 0.6 / 1.0, seeds
1/3/5, sentence not already on the report (a_06). Timing per clip from the judge crops with ApNet (es_collect.py clip()):
speech start (lead), speech span (active), clip length (total), speed_act. Match = speed within +-10 % of the real clip's,
|lead diff| <= 0.2 s, |active diff| <= 0.3 s, |total diff| <= 0.5 s. Among matches, highest judge WER (wer_cap1); tie ->
smallest summed relative distance. If no match has WER >= 0.5, thresholds x1.5 (reported).
  timing_bad_pair.py select   usr2 env (torch) -> a24/report/timing_bad_pick.json
  timing_bad_pair.py render   devcrop env      -> a24/report/timing_bad_<sid>_<run>_s<seed>{,_mouth}.mp4"""
import json, os, sys, importlib.util
import numpy as np
MODE = sys.argv[1]
SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"; O = f"{A}/report"; os.makedirs(O, exist_ok=True); SIDE = 384
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
RUNS = {"C4": f"{A}/c/c4_s{{s}}", "V5 auto-duration": f"{A}/v/v5_s{{s}}", "endsil 0.6": f"{A}/v/es06_s{{s}}", "endsil 1.0": f"{A}/v/es10_s{{s}}"}
real_id = {r["sid"]: r["real_id"] for r in jl(f"{SV}/t2m2/g4/a/items.jsonl")}
RJ = {r["take_id"]: r for r in jl(f"{SV}/t2m2/g4/real_a/judge.jsonl")}
PICK = f"{O}/timing_bad_pick.json"; ON_PAGE = {"a_06"}
if MODE == "select":
    import torch
    sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
    st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
    MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]
    def clip(npz):  # = es_collect.clip
        fr = g4.u8(npz); ap = np.convolve(g4.aperture_series(M, MU, SD, fr, "cpu"), np.ones(3) / 3, mode="same")
        v = np.abs(np.diff(ap)) * 25; act = np.nonzero(v > THR)[0]; n = len(fr); d = dict(total=n / 25)
        if len(act):
            a0, a1 = int(act[0]), int(act[-1])
            d.update(lead=a0 / 25, active=(a1 - a0 + 1) / 25, tail=(n - 1 - a1) / 25, speed=float(np.percentile(v[a0:a1 + 1], 95)))
        return d
    real = {sid: clip(f"{SV}/t2m2/crops/npz/{rid}.npz") for sid, rid in real_id.items()}
    C = []
    for name, pat in RUNS.items():
        for s in (1, 3, 5):
            d = pat.format(s=s); J = {r["take_id"]: r for r in jl(f"{d}/g5/a/judge.jsonl")}
            for r in jl(f"{d}/g5/a/rows.jsonl"):
                sid = r["sid"]
                if sid in ON_PAGE or not r.get("valid", True) or sid not in J or not os.path.exists(r["npz_path"]):
                    continue
                g, q = clip(r["npz_path"]), real[sid]
                if "speed" not in g or "speed" not in q:
                    continue
                C.append(dict(run=name, dir=d, seed=s, sid=sid, npz=r["npz_path"], wer=J[sid]["wer_cap1"], hyp=J[sid]["hyp"], ref=J[sid]["ref"],
                              gen={k: round(v, 3) for k, v in g.items()}, real={k: round(v, 3) for k, v in q.items()},
                              ratio=g["speed"] / q["speed"], dlead=g["lead"] - q["lead"], dact=g["active"] - q["active"], dtot=g["total"] - q["total"]))
    def match(c, f):
        return abs(np.log(c["ratio"])) < np.log(1 + 0.1 * f) and abs(c["dlead"]) <= 0.2 * f and abs(c["dact"]) <= 0.3 * f and abs(c["dtot"]) <= 0.5 * f
    dist = lambda c: abs(np.log(c["ratio"])) / np.log(1.1) + abs(c["dlead"]) / 0.2 + abs(c["dact"]) / 0.3 + abs(c["dtot"]) / 0.5
    for f in (1.0, 1.5):
        m = [c for c in C if match(c, f)]
        if any(c["wer"] >= 0.5 for c in m):
            break
    m.sort(key=lambda c: (-c["wer"], dist(c)))
    print(f"candidates {len(C)}; matches at x{f}: {len(m)}; with WER>=0.5: {sum(c['wer'] >= 0.5 for c in m)}; "
          f"mean WER of matches {np.mean([c['wer'] for c in m]):.3f}", flush=True)
    for c in m[:8]:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k not in ("dir", "npz", "hyp", "ref")}), flush=True)
    best = m[0]; best["thr_factor"] = f; best["real_hyp"] = RJ.get(best["sid"], {}).get("hyp"); best["real_wer"] = RJ.get(best["sid"], {}).get("wer_cap1")  # real judge take_id = sid
    json.dump(dict(best=best, n_candidates=len(C), n_match=len(m), thr_factor=f), open(PICK, "w"), indent=1)
    print("pick", best["sid"], best["run"], best["seed"], "WER", best["wer"], "real WER", best["real_wer"], flush=True); sys.exit(0)
sys.argv = sys.argv[:1] + ["none"]
spec = importlib.util.spec_from_file_location("s3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3.py"))
S3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S3)
import av, cv2
P = json.load(open(PICK)); B = P["best"]; sid, s = B["sid"], B["seed"]
B["real_wer"] = RJ[sid]["wer_cap1"]; B["real_hyp"] = RJ[sid]["hyp"]; json.dump(P, open(PICK, "w"), indent=1)  # real judge take_id = sid
def gen_path(d, sid):
    ok = [r for r in sorted(jl(f"{d}/check.jsonl"), key=lambda r: r["seed"]) if r["ok"] and r["sid"] == sid]
    return ok[0]["path"] if ok else None
def real_face(video, npz):  # = speed_pair.real_face
    z = np.load(npz, allow_pickle=True); pts, miss, tz = z["points"], z["missing"].astype(bool), z["pts"]; fr = []
    with av.open(video) as c:
        first = None
        for n, f in enumerate(c.decode(video=0)):
            t = float(f.time if f.time is not None else n / 30.); first = t if first is None else first
            fr.append((t - first, f.to_ndarray(format="bgr24")))
    ts = np.array([t for t, _ in fr]); H, Wd = fr[0][1].shape[:2]; sd = min(H, Wd)
    c0 = np.median(pts[~miss][:, 8:28].mean(1), 0)
    x0 = int(round(min(max(c0[0] - sd / 2, 0), Wd - sd))); y0 = int(round(min(max(c0[1] - sd / 2, 0), H - sd)))
    return [cv2.resize(fr[int(np.argmin(np.abs(ts - (tz[k] - tz[0]))))][1][y0:y0 + sd, x0:x0 + sd], (SIDE, SIDE), interpolation=cv2.INTER_AREA) for k in range(len(tz))]
def frames(p):
    with av.open(p) as c:
        return [cv2.resize(f.to_ndarray(format="bgr24"), (SIDE, SIDE), interpolation=cv2.INTER_AREA) for f in c.decode(video=0)]
rid = real_id[sid]; rn = f"{SV}/t2m2/crops/npz/{rid}.npz"; gp = gen_path(B["dir"], sid)
lab = [f"real  WER {B['real_wer']:.2f}  speed {B['real']['speed']:.2f}", f"{B['run']} s{s}  WER {B['wer']:.2f}  speed {B['gen']['speed']:.2f}"]
tag = f"{O}/timing_bad_{sid}_{B['run'].replace(' ', '').replace('.', '')}_s{s}"
S3.write(S3.tile_strip([real_face(S3.pool[rid]["video"], rn), frames(gp)], lab, SIDE), f"{tag}.mp4", 16)
top = S3.tile_strip([S3.raw_roi(S3.pool[rid]["video"], rn), S3.raw_roi(gp, B["npz"])], lab, 256)
bot = S3.tile_strip([S3.u8(rn), S3.u8(B["npz"])], ["real (judge view)", f"{B['run']} (judge view)"], 256)
T = max(len(top), len(bot))
S3.write([np.concatenate([top[min(t, len(top) - 1)], bot[min(t, len(bot) - 1)]], 0) for t in range(T)], f"{tag}_mouth.mp4", 16)
print("wrote", tag, flush=True)
