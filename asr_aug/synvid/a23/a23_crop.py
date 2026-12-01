"""A23 test 3 (PLAN 7.23): is the in-home DECODE crop cut at the frame edge? Also covariates + length fits for tests 1 and 2.
Counts only, no transcript text. CPU, plain numpy.
Geometry (devcrop -> server OnlineMouth._emit, frontends.py l.260-268): aligned = warpAffine(rgb, M, (256,256), BORDER_CONSTANT=0);
(cx,cy) = mean of the 20 mouth points mapped by M (= npz `center`); half = 48 (crop_margin 1.0); x1 = round(cx-48), y1 = round(cy-48), box = aligned[y1:y1+96,
x1:x1+96], resize 96->96 (identity). If the box leaves the 256 frame the crop is None -> frame MISSING (zero tensor), never clamped. So the only way a
decoded pixel is invented is the warp: a 96-box pixel (x1+u, y1+v) in the 256 frame samples source at inv(M)(x,y); outside [0,W)x[0,H) it is black.
  oof_frac = share of those 96x96 pixels (all non-missing frames) with a source location outside the source image; oof_max = worst frame;
  oof88_* same for the centre 88 box (cols/rows 4..91; what the model sees). miss_box256_frac = missing frames that have a finite matrix, i.e. box left the
  256 frame (blanked, not clamped); the rest of missing_frac = no face / no fit.
Offset (PLAN 6.6 step 0 = a21/a21_cov.py `centre_off`): per clip median over non-missing frames (all frames if <3 ok) of |inv(M)(48,48) - (W/2,H/2)| / W;
tercile over the 193 in-home clips by stable argsort, N//3 lowest -> 0, N//3 highest -> 2, rest 1. offset_box = same with the real box centre (cx,cy) (descriptive).
Usage: a23_crop.py   (no args)  Output: a23/cov/{covariates,fits,crop_check}.json + stdout."""
import json, sys
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; O = SV / "a23/cov"; O.mkdir(parents=True, exist_ok=True)
ROLES = ["a20_home", "a19_s3_oov", "a19_s3_test", "a19_s3ov_test", "a21_v34_test", "t_val65", "t_real_all", "t_s3_train", "t_s3ov_train"]
HOME = Path("/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")
EV = A / "runs/T0/soup/a0.75/evaluation/a20_home.predictions.json"; CH = SV / "a22/e/chain_T0.json"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
sys.path.insert(0, str(A / "code")); from s3d_lmrescore import norm  # noqa: E402  (needs DASR_SRC; the scorer's normaliser: contractions, numbers)
nwords = lambda r: len(norm(r["raw_sentence"]).split())  # = what usr2_eval / a23_decode score against (normalize(raw_sentence)); same for every role
UV = np.arange(96, dtype=np.float64)


def geom(path):
    d = np.load(path, allow_pickle=True); miss = d["missing"].astype(bool); T = len(miss)
    M = d["matrix"].astype(np.float64); C = d["center"].astype(np.float64); W = float(d["width"]); H = float(d["height"])
    fin = np.isfinite(M).all((1, 2)) & np.isfinite(C).all(1); ok = ~miss & fin
    out = dict(frames=T, dur_s=T / 25, missing_frac=float(miss.mean()) if T else 0.0, miss_box256_frac=float((miss & fin).mean()) if T else 0.0,
               oof_frac=None, oof_max=None, oof88_frac=None, oof88_max=None, offset=None, offset_box=None)
    if not ok.any():
        return out
    m, c = M[ok], C[ok]
    x1 = np.array([int(round(v - 48)) for v in c[:, 0]]); y1 = np.array([int(round(v - 48)) for v in c[:, 1]])
    X = x1[:, None] + UV[None]; Y = y1[:, None] + UV[None]                      # (n,96) box columns / rows in the 256 frame
    inv = np.linalg.inv(m[:, :, :2]); t = m[:, :, 2]
    px = np.broadcast_to(X[:, None, :], (len(m), 96, 96)); py = np.broadcast_to(Y[:, :, None], (len(m), 96, 96))
    dx, dy = px - t[:, 0, None, None], py - t[:, 1, None, None]
    sx = inv[:, 0, 0, None, None] * dx + inv[:, 0, 1, None, None] * dy; sy = inv[:, 1, 0, None, None] * dx + inv[:, 1, 1, None, None] * dy
    oof = (sx < 0) | (sx >= W) | (sy < 0) | (sy >= H)
    f96 = oof.mean((1, 2)); f88 = oof[:, 4:92, 4:92].mean((1, 2))
    out.update(oof_frac=float(oof.mean()), oof_max=float(f96.max()), oof88_frac=float(oof[:, 4:92, 4:92].mean()), oof88_max=float(f88.max()))
    # step-0 offset (a21_cov.py): median over ok frames (all frames if <3 ok) of |inv(M)(48,48)-(W/2,H/2)|/W
    sel = ok if ok.sum() >= 3 else fin
    if sel.any():
        mm = M[sel]; s = np.stack([np.linalg.solve(a[:, :2], np.array([48.0, 48.0]) - a[:, 2]) for a in mm])
        out["offset"] = float(np.median(np.hypot(s[:, 0] - W / 2, s[:, 1] - H / 2)) / W)
    b = np.stack([np.linalg.solve(a[:, :2], cc - a[:, 2]) for a, cc in zip(m, c)])
    out["offset_box"] = float(np.median(np.hypot(b[:, 0] - W / 2, b[:, 1] - H / 2)) / W)
    return out


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
    return dict(a=round(float(a), 4), b=round(float(b), 4), sigma=round(float(res.std(ddof=2)), 4), r=round(float(np.corrcoef(x, y)[0, 1]), 4), n=int(len(x)))


rows = {r: jl(A / f"split/roles/{r}.jsonl") for r in ROLES}
home_src = {key(x["rel_path"]): x for x in jl(HOME)}
plain = {key(r["rel_path"]): (r["edit_distance"], r["reference_words"]) for r in json.loads(EV.read_text())}
chain = json.loads(CH.read_text())[str(EV)]["per_chain"]
cov, role_keys = {}, {r: [] for r in ROLES}
for r in ROLES:
    for x in rows[r]:
        k = key(x["rel_path"]); role_keys[r].append(k)
        if k in cov:
            continue
        g = geom(x["video_path"]); h = home_src.get(k) if r == "a20_home" else None; tm = (h or {}).get("timing") or {}
        press, rel, end = tm.get("press_s"), tm.get("release_s"), tm.get("recording_end_s")
        cov[k] = dict(role=r, ref_words=nwords(x), **g, date=(h or {}).get("date"),
                      hold_s=None if press is None or rel is None else round(rel - press, 4),
                      rec_s=None if press is None or end is None else round(end - press, 4), offset_tercile=None)
hk = role_keys["a20_home"]; assert len(hk) == 193 and all(cov[k]["role"] == "a20_home" for k in hk)
order = np.argsort([cov[k]["offset"] for k in hk], kind="stable"); n3 = len(hk) // 3
for j, i in enumerate(order):
    cov[hk[i]]["offset_tercile"] = 0 if j < n3 else 2 if j >= len(hk) - n3 else 1
for k in hk:
    cov[k].update(err_plain=int(plain[k][0]), err_chain=int(chain[k]), words=int(plain[k][1]))
    assert cov[k]["ref_words"] == cov[k]["words"], "ref_words (norm(raw_sentence)) != reference_words of the T0 predictions"
assert (sum(cov[k]["err_plain"] for k in hk), sum(cov[k]["err_chain"] for k in hk), sum(cov[k]["words"] for k in hk)) == (117, 93, 1116), "T0 in-home 117/93/1116 not reproduced"
for v in cov.values():
    for f in ("dur_s", "missing_frac", "miss_box256_frac", "oof_frac", "oof_max", "oof88_frac", "oof88_max", "offset", "offset_box"):
        if v.get(f) is not None: v[f] = round(v[f], 5)
(O / "covariates.json").write_text(json.dumps(cov, indent=1) + "\n")

pick = lambda rs, f="dur_s": [cov[k] for r in rs for k in role_keys[r]]
def fx(rs, xf="dur_s"):
    c = [v for v in pick(rs) if v.get(xf) is not None]; return fit([v[xf] for v in c], [v["ref_words"] for v in c])
home = [cov[k] for k in hk]; timed = [v for v in home if v["hold_s"] is not None]
fits = dict(live=fx(["t_real_all"]), read=fx(["t_s3_train", "t_s3ov_train"]), inhome_dur=fx(["a20_home"]), inhome_hold=fx(["a20_home"], "hold_s"),
            inhome_hold_dur=dict(n=len(timed), corr_hold_dur=round(float(np.corrcoef([v["hold_s"] for v in timed], [v["dur_s"] for v in timed])[0, 1]), 4),
                                 median_dur_minus_hold=round(float(np.median([v["dur_s"] - v["hold_s"] for v in timed])), 4)))
(O / "fits.json").write_text(json.dumps(fits, indent=1) + "\n")

q = lambda a: dict(median=round(float(np.median(a)), 5), mean=round(float(np.mean(a)), 5), max=round(float(np.max(a)), 5)) if len(a) else None
def dist(vs):
    o = [v["oof_frac"] for v in vs if v["oof_frac"] is not None]; o88 = [v["oof88_frac"] for v in vs if v["oof88_frac"] is not None]
    return dict(n=len(vs), n_no_ok_frames=len(vs) - len(o), share_oof_gt02=round(float(np.mean([x > 0.02 for x in o])), 4) if o else None,
                share_oof_gt05=round(float(np.mean([x > 0.05 for x in o])), 4) if o else None, n_oof_gt02=int(sum(x > 0.02 for x in o)),
                n_oof_gt05=int(sum(x > 0.05 for x in o)), n_oof_gt0=int(sum(x > 0 for x in o)), oof_frac=q(o), oof88_frac=q(o88),
                oof_max_frame=round(float(max([v["oof_max"] for v in vs if v["oof_max"] is not None] or [0])), 5),
                missing_frac=q([v["missing_frac"] for v in vs]), miss_box256_frac=q([v["miss_box256_frac"] for v in vs]))
def grp(vs):
    w = sum(v["words"] for v in vs)
    return dict(n=len(vs), words=w, plain=sum(v["err_plain"] for v in vs), chain=sum(v["err_chain"] for v in vs),
                plain_rate=round(sum(v["err_plain"] for v in vs) / max(w, 1), 4), chain_rate=round(sum(v["err_chain"] for v in vs) / max(w, 1), 4))
oofn = lambda v: v["oof_frac"] or 0.0


def rank(v):  # average ranks (many oof == 0 ties)
    v = np.asarray(v, float); o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v))
    for u in np.unique(v): r[v == u] = r[v == u].mean()
    return r


chk = dict(per_role={r: dist([cov[k] for k in role_keys[r]]) for r in ROLES}, inhome=dist(home),
           inhome_errors_by_oof=dict(le02=grp([v for v in home if oofn(v) <= 0.02]), gt02=grp([v for v in home if oofn(v) > 0.02]),
                                     le05=grp([v for v in home if oofn(v) <= 0.05]), gt05=grp([v for v in home if oofn(v) > 0.05]),
                                     oof_eq0=grp([v for v in home if oofn(v) == 0]), oof_gt0=grp([v for v in home if oofn(v) > 0])),
           inhome_errors_by_offset_tercile={str(t): grp([v for v in home if v["offset_tercile"] == t]) for t in (0, 1, 2)},
           inhome_errors_by_offset_tercile_offset_range={str(t): [round(min(v["offset"] for v in home if v["offset_tercile"] == t), 4),
                                                                   round(max(v["offset"] for v in home if v["offset_tercile"] == t), 4)] for t in (0, 1, 2)},
           inhome_oof_vs_offset_spearman=round(float(np.corrcoef(rank([oofn(v) for v in home]), rank([v["offset"] for v in home]))[0, 1]), 4),
           inhome_by_date={d: dict(n=sum(v["date"] == d for v in home), n_oof_gt02=sum(v["date"] == d and oofn(v) > 0.02 for v in home)) for d in sorted({v["date"] for v in home})},
           duplicate_keys_across_roles=sum(len(role_keys[r]) for r in ROLES) - len(cov))
(O / "crop_check.json").write_text(json.dumps(chk, indent=1) + "\n")
print(json.dumps(dict(fits=fits, inhome=chk["inhome"], by_offset=chk["inhome_errors_by_offset_tercile"], by_oof=chk["inhome_errors_by_oof"]), indent=1))
n02 = chk["inhome"]["n_oof_gt02"]
print("T3 VOID: decode crops are not cut at the frame edge" if n02 < 0.10 * len(hk) else f"T3 LIVE: {n02} clips with oof_frac > 0.02")
