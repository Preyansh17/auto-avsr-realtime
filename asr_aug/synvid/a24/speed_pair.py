"""A24 report video (2026-11-25): the generated heldout30 clip whose mouth speed is closest to the real clip's, among
clips the judge reads perfectly (WER 0), as a three-tile video: real | C4 (same sentence, same seed) | that clip.
Candidates: C4, V5 (auto-duration), endsil 0.6 / 1.0, seeds 1/3/5. Speed = speed_act (95th pct mouth-opening velocity
inside the active span, ApNet, as es_collect.py / pace13.py). Cluster only (patient
frames). Two steps (no env has both torch and a working cv2 on the compute nodes):
  speed_pair.py select   usr2 env (torch): per-clip speeds, pick -> a24/report/speed_pick.json
  speed_pair.py render   devcrop env (av, cv2): a24/report/speed_<sid>_<run>_s<seed>.mp4 (face) and ..._mouth.mp4"""
import json, os, sys
import importlib.util
import numpy as np
MODE = sys.argv[1]
SV = "/scratch/pa2753/synvid"; A = f"{SV}/a24"; O = f"{A}/report"; os.makedirs(O, exist_ok=True); SIDE = 384
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
RUNS = {"C4": f"{A}/c/c4_s{{s}}", "V5 auto-duration": f"{A}/v/v5_s{{s}}", "endsil 0.6": f"{A}/v/es06_s{{s}}", "endsil 1.0": f"{A}/v/es10_s{{s}}"}
real_id = {r["sid"]: r["real_id"] for r in jl(f"{SV}/t2m2/g4/a/items.jsonl")}
Wr = {r["take_id"]: r["wer_cap1"] for r in jl(f"{SV}/t2m2/g4/real_a/judge.jsonl")}
PICK = f"{O}/speed_pick.json"
if MODE == "select":
  import torch
  sp_ = importlib.util.spec_from_file_location("g4mod", f"{SV}/t2m2/code/g4.py"); g4 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g4)
  st = torch.load(f"{SV}/t2m2/g4/apnet.pth", map_location="cpu"); M = g4.ApNet(); M.load_state_dict(st["m"]); M.eval()
  MU, SD = st["mu"], st["sd"]; THR = json.load(open(f"{SV}/a21/ltx/g5/g4_report.json"))["thr_speed"]


  def speed_act(npz):
      fr = g4.u8(npz); ap = np.convolve(g4.aperture_series(M, MU, SD, fr, "cpu"), np.ones(3) / 3, mode="same")
      v = np.abs(np.diff(ap)) * 25; act = np.nonzero(v > THR)[0]
      return float(np.percentile(v[act[0]:act[-1] + 1], 95)) if len(act) else float("nan")


  rsp = {sid: speed_act(f"{SV}/t2m2/crops/npz/{rid}.npz") for sid, rid in real_id.items()}
  cand = []
  for name, pat in RUNS.items():
      for s in (1, 3, 5):
          d = pat.format(s=s)
          if not os.path.exists(f"{d}/g5/a/judge.jsonl"):
              continue
          W = {r["take_id"]: r["wer_cap1"] for r in jl(f"{d}/g5/a/judge.jsonl")}
          for r in jl(f"{d}/g5/a/rows.jsonl"):
              if r.get("valid", True) and W.get(r["sid"]) == 0 and os.path.exists(r["npz_path"]):
                  g = speed_act(r["npz_path"]); cand.append(dict(run=name, dir=d, seed=s, sid=r["sid"], npz=r["npz_path"], sp=g,
                                                                 real=rsp[r["sid"]], ratio=g / rsp[r["sid"]]))
  # pick (2026-11-25, 2nd version): readable clip within +-10 % of the real clip's speed, on a sentence where the
  # same-seed C4 clip is slowest relative to real (shows the gap); fallback = closest ratio
  c4c = {}
  for c in cand:
      k = (c["sid"], c["seed"]); n = f"{RUNS['C4'].format(s=c['seed'])}/npz/{c['sid']}.npz"
      if k not in c4c:
          c4c[k] = speed_act(n) / c["real"] if os.path.exists(n) else float("nan")
      c["c4_ratio"] = c4c[k]
  ok = [c for c in cand if c["run"] != "C4" and abs(np.log(c["ratio"])) < np.log(1.1) and c["c4_ratio"] == c["c4_ratio"]]
  cand.sort(key=lambda c: abs(np.log(c["ratio"])))
  if ok:
      ok.sort(key=lambda c: c["c4_ratio"]); cand = ok + [c for c in cand if c not in ok]
  for c in cand[:8]:
      print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k not in ("dir", "npz")}), flush=True)
  best = cand[0]; c4d = RUNS["C4"].format(s=best["seed"]); c4n = f"{c4d}/npz/{best['sid']}.npz"
  c4W = {r["take_id"]: r["wer_cap1"] for r in jl(f"{c4d}/g5/a/judge.jsonl")}.get(best["sid"], float("nan"))
  json.dump(dict(best=best, c4=dict(dir=c4d, npz=c4n, wer=c4W, speed=speed_act(c4n) if os.path.exists(c4n) else float("nan")),
                 n_candidates=len(cand), top8=[{k: v for k, v in c.items() if k not in ("dir", "npz")} for c in cand[:8]]), open(PICK, "w"), indent=1)
  print("pick written", PICK, flush=True); sys.exit(0)


sys.argv = sys.argv[:1] + ["none"]
spec = importlib.util.spec_from_file_location("s3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "s3.py"))
S3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S3)  # "none" mode: defs only
import av, cv2
P = json.load(open(PICK)); best = P["best"]; sid, s = best["sid"], best["seed"]


def gen_path(d, sid):
    ok = [r for r in sorted(jl(f"{d}/check.jsonl"), key=lambda r: r["seed"]) if r["ok"] and r["sid"] == sid]
    return ok[0]["path"] if ok else None


def real_face(video, npz):  # as conf_pair.py: square of side min(W, H) round the median mouth centre, devcrop timeline
    z = np.load(npz, allow_pickle=True); pts, miss, tz = z["points"], z["missing"].astype(bool), z["pts"]
    fr = []
    with av.open(video) as c:
        first = None
        for n, f in enumerate(c.decode(video=0)):
            t = float(f.time if f.time is not None else n / 30.); first = t if first is None else first
            fr.append((t - first, f.to_ndarray(format="bgr24")))
    ts = np.array([t for t, _ in fr]); H, Wd = fr[0][1].shape[:2]; sd = min(H, Wd)
    c0 = np.median(pts[~miss][:, 8:28].mean(1), 0)
    x0 = int(round(min(max(c0[0] - sd / 2, 0), Wd - sd))); y0 = int(round(min(max(c0[1] - sd / 2, 0), H - sd)))
    return [cv2.resize(fr[int(np.argmin(np.abs(ts - (tz[k] - tz[0]))))][1][y0:y0 + sd, x0:x0 + sd], (SIDE, SIDE),
                       interpolation=cv2.INTER_AREA) for k in range(len(tz))]


def frames(p):
    with av.open(p) as c:
        return [cv2.resize(f.to_ndarray(format="bgr24"), (SIDE, SIDE), interpolation=cv2.INTER_AREA) for f in c.decode(video=0)]


rid = real_id[sid]; rn = f"{SV}/t2m2/crops/npz/{rid}.npz"; c4d = P["c4"]["dir"]; c4p = gen_path(c4d, sid); bp = gen_path(best["dir"], sid)
c4W, c4sp = P["c4"]["wer"], P["c4"]["speed"]
lab = [f"real  WER {Wr.get(sid, float('nan')):.2f}  speed {best['real']:.2f}", f"C4 s{s}  WER {c4W:.2f}  speed {c4sp:.2f}",
       f"{best['run']} s{s}  WER 0.00  speed {best['sp']:.2f}"]
tag = f"{O}/speed_{sid}_{best['run'].replace(' ', '').replace('.', '')}_s{s}"
S3.write(S3.tile_strip([real_face(S3.pool[rid]["video"], rn), frames(c4p), frames(bp)], lab, SIDE), f"{tag}.mp4", 16)
top = S3.tile_strip([S3.raw_roi(S3.pool[rid]["video"], rn), S3.raw_roi(c4p, f"{c4d}/npz/{sid}.npz"), S3.raw_roi(bp, best["npz"])], lab, 256)
bot = S3.tile_strip([S3.u8(rn), S3.u8(f"{c4d}/npz/{sid}.npz"), S3.u8(best["npz"])], ["real (judge view)", "C4 (judge view)", f"{best['run']} (judge view)"], 256)
T = max(len(top), len(bot))
S3.write([np.concatenate([top[min(t, len(top) - 1)], bot[min(t, len(bot) - 1)]], 0) for t in range(T)], f"{tag}_mouth.mp4", 16)
print("wrote", tag, flush=True)
