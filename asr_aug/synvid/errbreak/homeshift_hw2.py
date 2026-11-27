import json, os, random
H = "/scratch/th3482/Dysarthric_ASR/runs/s3v34/home_eval_v1/bp"
def load(arm, k, s, a, role):
    p = f"{H}/{arm}/f{k}/seed{s}/a{a}/evaluation/{role}.predictions.json"
    if not os.path.exists(p): return None
    return {r["rel_path"]: (r["edit_distance"], r["reference_words"]) for r in json.load(open(p))}
ARMS = ["hw2/rc0", "hw2/rh4", "hw2/rc0sp", "hw2/rh4sp", "hx/rh4sp_homeh", "hx/rh4sp_mac2"]
for a in ("0.75", "1.0"):
    print(f"\n### WiSE a={a}  (in-home: 193 clips via 5 folds; other roles: mean over 5 fold models)")
    per = {}
    for arm in ARMS:
        row = []
        for s in (7, 1):
            clips = {}; miss = 0
            for k in range(5):
                d = load(arm, k, s, a, f"rcv{k}_home_val")
                if d is None: miss += 1; continue
                clips.update(d)
            E = sum(v[0] for v in clips.values()); W = sum(v[1] for v in clips.values())
            oth = {}
            for role in ("dc_v34_val", "dc_s3ov_val", "dc_s3_val"):
                es = [load(arm, k, s, a, role) for k in range(5)]; es = [e for e in es if e]
                if es: oth[role] = sum(sum(v[0] for v in e.values()) / max(1, sum(v[1] for v in e.values())) for e in es) / len(es) * 100
            per[(arm, s)] = clips
            row.append(f"s{s}: {E}/{W} ({100*E/max(W,1):.1f}%) n={len(clips)} miss_folds={miss} | " + " ".join(f"{r.split('_')[1]} {v:.1f}%" for r, v in oth.items()))
        print(f"{arm:18s} " + "  ||  ".join(row))
    def boot(A, B, n=10000):
        keys = sorted(set.intersection(*[set(per[(A, s)]) for s in (7, 1)], *[set(per[(B, s)]) for s in (7, 1)]))
        d = [sum(per[(A, s)][c][0] for s in (7, 1)) - sum(per[(B, s)][c][0] for s in (7, 1)) for c in keys]
        r = random.Random(0); bs = sorted(sum(d[r.randrange(len(d))] for _ in d) for _ in range(n))
        return sum(d), bs[int(.025*n)], bs[int(.975*n)], len(keys)
    for A, B in [("hw2/rh4", "hw2/rc0"), ("hw2/rh4sp", "hw2/rc0sp"), ("hx/rh4sp_homeh", "hw2/rc0sp"), ("hw2/rh4sp", "hx/rh4sp_homeh")]:
        try: t, lo, hi, n = boot(A, B); print(f"  {A} - {B}: {t:+d} [{lo:+d}, {hi:+d}] in-home errors, summed seeds 7+1, n={n} clips")
        except Exception as e: print("  boot fail", A, B, e)
