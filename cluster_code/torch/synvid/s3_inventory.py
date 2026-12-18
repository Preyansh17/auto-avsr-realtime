"""Read-only count of semg3 real video sources on torch (cluster only)."""
import collections, csv, glob, json, os
B = "/scratch/th3482/Dysarthric_ASR/data/patients"; S = f"{B}/splits"


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def dur(r):
    for k in ("duration_s", "duration_seconds", "duration", "dur_s"):
        if isinstance(r.get(k), (int, float)):
            return float(r[k])
    return None


ours = {}
for f in glob.glob(f"{S}/LATEST_combined/roles/s3*.jsonl"):
    for r in jl(f):
        t = r.get("take_id") or os.path.basename(r["video_path"]).rsplit(".", 1)[0]
        ours.setdefault(t, set()).add(os.path.basename(f)[:-6])
print("our LATEST_combined s3 take_ids:", len(ours))


def report(name, rows, idf, textf, splitf=None):
    ids = [idf(r) for r in rows]
    ds = [dur(r) for r in rows]
    known = [d for d in ds if d is not None]
    txt = sum(bool(textf(r)) for r in rows)
    inours = sum(i in ours for i in ids)
    sp = collections.Counter(splitf(r) for r in rows) if splitf else {}
    mins = sum(known) / 60 if known else None
    print(f"{name}: n={len(rows)} unique_ids={len(set(ids))} with_text={txt} in_our_splits={inours} "
          f"minutes={'-' if mins is None else round(mins, 1)} (dur known {len(known)}) splits={dict(sp)}")


w = jl(f"{B}/semg3/sessions/2026-10-15_w50s350/manifest.jsonl")
report("w50s350 (2026-10-15)", w, lambda r: os.path.basename(r.get("processed_mp4", "") or "").rsplit(".", 1)[0] or r.get("take_id"),
       lambda r: r.get("text") or r.get("transcript") or r.get("sentence"), lambda r: r.get("phase"))
v33p = f"{B}/semg3/sessions/2026-10-22_openvocab-v3.3/meta/hpc_package_20261107/samples_v33.jsonl"
v33 = jl(v33p)
print("v3.3 sample keys:", sorted(v33[0].keys())[:30])
report("open-vocab v3.3 (2026-10-22)", v33, lambda r: r.get("take_id") or r.get("sample_id"), lambda r: r.get("text"), lambda r: r.get("split"))
v34 = jl(f"{B}/semg3/sessions/2026-10-28_openvocab-v3.4/manifest.jsonl")
report("open-vocab v3.4 (2026-10-28)", v34, lambda r: r["take_id"], lambda r: r.get("text"), lambda r: r.get("split"))
real = jl(f"{S}/LATEST_s3deliver/roles/dc_real_all.jsonl")
report("Convey real conversation 117 (2026-10-22)", real, lambda r: r["take_id"], lambda r: r.get("transcript"), lambda r: r.get("label_source"))
home_pkg = jl(f"{B}/semg3/packages/semg3-talk-labeled-20261107/manifest.jsonl")
report("in-home talk package (2026-10-28)", home_pkg, lambda r: r["phrase_id"], lambda r: r.get("label"), lambda r: r.get("label_status"))
home = jl(f"{S}/semg3_opt_20261108_v1/roles/dc_home_all.jsonl")
report("in-home labelled (dc_home_all)", home, lambda r: r["take_id"], lambda r: r.get("transcript"))
cv = glob.glob(f"{B}/semg3_convey_2026-10-22/raw_v1/**/*.mov", recursive=True)
print("Convey raw 2026-10-22 .mov files:", len(cv))
for d in ("2026-10-15_w50s350", "2026-10-22_openvocab-v3.3", "2026-10-28_openvocab-v3.4"):
    n = len(glob.glob(f"{B}/semg3/sessions/{d}/raw/**/*.mov", recursive=True)) + len(glob.glob(f"{B}/semg3/sessions/{d}/raw/**/*.mp4", recursive=True))
    print(f"raw video files {d}: {n}")
