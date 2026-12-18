import csv
import numpy as np

rows = list(csv.DictReader(open("items_scored.csv")))
by_sev = {}
for r in rows:
    by_sev.setdefault(r["severity"], []).append(r)

for sev, rs in by_sev.items():
    a = np.array([float(r["artp"]) for r in rs if r["artp"]])
    d = np.array([float(r["dartp"]) for r in rs if r["dartp"]])
    print(f"{sev}: n={len(rs)} artp_valid={len(a)} dartp_valid={len(d)}")


def spear(a, b):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
                j += 1
            for q in range(i, j + 1):
                r[s[q]] = (i + j) / 2 + 1
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    ma, mb = np.mean(ra), np.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


print("\nWithin-run correlation (is a clip that scores well on ArtP also good on DArtP?):")
for sev, rs in by_sev.items():
    pairs = [(float(r["artp"]), float(r["dartp"])) for r in rs if r["artp"] and r["dartp"]]
    a = [p[0] for p in pairs]
    d = [p[1] for p in pairs]
    print(f"  {sev}: spearman={spear(a, d):.3f}  n={len(pairs)}")

print("\n--- biggest ArtP-vs-DArtP disagreements within stitch10 (z-scored gap) ---")
rs = by_sev["patient_stitch10"]
a = np.array([float(r["artp"]) for r in rs])
d = np.array([float(r["dartp"]) for r in rs])
az, dz = (a - a.mean()) / a.std(), (d - d.mean()) / d.std()
diff = dz - az
idx = np.argsort(diff)
print("DArtP relatively much LOWER than ArtP would predict:")
for i in idx[:4]:
    r = rs[i]
    print(f"  artp={a[i]:.3f} dartp={d[i]:.3f} diffz={diff[i]:+.2f} words={len(r['transcript'].split())} | {r['transcript'][:55]}")
print("DArtP relatively much HIGHER than ArtP would predict:")
for i in idx[-4:]:
    r = rs[i]
    print(f"  artp={a[i]:.3f} dartp={d[i]:.3f} diffz={diff[i]:+.2f} words={len(r['transcript'].split())} | {r['transcript'][:55]}")

print("\n--- duration relationship: does ArtP or DArtP correlate with clip length? ---")
import glob
dur = {}
for run in ["patient_higgs_whisper_paperstyle_stitch5_20260709_074502",
            "patient_higgs_whisper_paperstyle_stitch10_20260709_074502",
            "patient_higgs_whisper_paperstyle_20260702_080650"]:
    for f in glob.glob(f"/scratch/th3482/TORGO/runs/{run}/synthetic/metadata/*.csv"):
        for row in csv.DictReader(open(f)):
            dur[row["audio_path"]] = float(row["duration_sec"])

for sev, rs in by_sev.items():
    triples = [(dur.get(r["audio_path"]), float(r["artp"]), float(r["dartp"])) for r in rs if r["artp"] and r["dartp"] and r["audio_path"] in dur]
    if not triples:
        continue
    dd = np.array([t[0] for t in triples]); aa = np.array([t[1] for t in triples]); ddd = np.array([t[2] for t in triples])
    print(f"  {sev}: n={len(triples)} dur_mean={dd.mean():.1f}s | corr(dur,artp)={np.corrcoef(dd,aa)[0,1]:+.2f} corr(dur,dartp)={np.corrcoef(dd,ddd)[0,1]:+.2f}")
