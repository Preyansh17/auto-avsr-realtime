"""One-off: patch make_listening_test.py for an unpaired-synthetic mode, then report how many
stitch5 clips have a length comparable to the real patient clips."""
import csv
import glob
import shutil
import numpy as np

P = "/scratch/pa2753/tts_eval/make_listening_test.py"
shutil.copyfile(P, P + ".orig") if not glob.glob(P + ".orig") else None
s = open(P).read()

old1 = 'probe_path, probe_kind, probe_text = p["syn_path"], "synthetic", p["transcript"]'
new1 = 'probe_path, probe_kind, probe_text = p["syn_path"], "synthetic", p.get("syn_text", p["transcript"])'
if old1 in s:
    s = s.replace(old1, new1)

old2 = """        parts.append(f'<div class="muted">&ldquo;{html.escape(t["probe_text"])}&rdquo;</div>')"""
new2 = """        if t["probe_text"]:  # empty when text is withheld so the transcript cannot give the clip away
            parts.append(f'<div class="muted">&ldquo;{html.escape(t["probe_text"])}&rdquo;</div>')"""
assert old2 in s or new2 in s, "render line not found"
s = s.replace(old2, new2)
open(P, "w").write(s)
compile(s, P, "exec")
print("patched, syntax ok")

R = "/scratch/th3482/TORGO/runs/patient_higgs_whisper_paperstyle_stitch5_20260709_074502"
rows = [r for f in sorted(glob.glob(R + "/synthetic/metadata/*.csv")) for r in csv.DictReader(open(f))]
d = np.array([float(r["duration_sec"]) for r in rows])
w = np.array([len(r["transcript"].split()) for r in rows])
print("stitch5 clips", len(rows), "duration pctl 5/25/50/75/95:", np.percentile(d, [5, 25, 50, 75, 95]).round(1))
for lo, hi, mw in [(2.5, 8, 10), (2.5, 9, 12), (2.0, 9, 12)]:
    m = (d >= lo) & (d <= hi) & (w <= mw)
    print(f"  dur {lo}-{hi}s and <= {mw} words: {m.sum()} clips ({100 * m.mean():.0f}%)")
rr = [r for r in csv.DictReader(open(R + "/manifests/real_manifest.csv")) if r["speaker"] == "bingge"]
rd = np.array([float(r["duration_sec"]) for r in rr])
print("real patient clips", len(rd), "duration pctl 5/25/50/75/95:", np.percentile(rd, [5, 25, 50, 75, 95]).round(1))
