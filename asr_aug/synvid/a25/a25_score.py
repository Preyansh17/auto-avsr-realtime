"""A25 (PLAN 7.18) readout: arm - T0 on Tianyu's split, paired clip bootstrap (10k draws, seed 20261210).
  1. per seed (1, 3, 7, 42), WiSE 0.75 (a1.0 descriptive), summed over the paired seeds, every test role;
  2. soup + WiSE 0.75 (a1.0 descriptive), every test role;
  3. soup + WiSE 0.75 + v1.8 Qwen re-rank (a25_chain.py output), in-home only (primary for the deployed system).
help = CI upper < 0, harm = CI lower > 0, else no change. Reproduction gate: T0 soup a0.75 in-home 112 +- 12.
Also (descriptive) the 7.14 screen runs under the re-rank: arm - R summed over seeds 1-5 (chain_screen.json).
usage: a25_score.py ARM [ARM ...]   (arms with missing runs are skipped and reported)"""
import json, os, random, sys
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); A = SV / "a25"; DRAWS = 10000; SEEDS = ("1", "3", "7", "42")
ROLES = ("a20_home", "a19_s3_oov", "a19_s3ov_test", "a19_s3_test", "a21_v34_test", "t_val65")
BASE = os.environ.get("A25_BASE", "T0")  # 7.19: A25_BASE=PC compares the two-stage arms with their matched control
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")


def load(d, role):
    p = d / f"evaluation/{role}.predictions.json"
    return {key(r["rel_path"]): (int(r["edit_distance"]), len(r["normalized_ground_truth"].split())) for r in json.loads(p.read_text())}


def boot(diff):
    rng = random.Random(20261210); n = len(diff)
    b = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) for _ in range(DRAWS))
    lo, hi = b[int(0.025 * DRAWS)], b[int(0.975 * DRAWS) - 1]; d = sum(diff)
    return dict(diff=d, ci95=[lo, hi], reading="help" if hi < 0 else "harm" if lo > 0 else "no change")


def compare(base, arm):  # base / arm: {name: {clip: errors}}, paired by name
    names = sorted(base); clips = sorted(base[names[0]])
    assert all(sorted(v) == clips for v in list(base.values()) + list(arm.values()))
    diff = [sum(arm[n][c] - base[n][c] for n in names) for c in clips]
    return dict(base=sum(sum(v.values()) for v in base.values()), arm=sum(sum(v.values()) for v in arm.values()), **boot(diff))


R = A / "runs"; out = {}; chain = {}
for f in A.glob("chain_a25*.json"):
    chain.update(json.loads(f.read_text()))
t0soup = R / "T0/soup/a0.75"
if (t0soup / "summary.json").exists():
    e = sum(v[0] for v in load(t0soup, "a20_home").values())
    out["reproduction_gate"] = dict(T0_soup_a075_inhome=e, F1=112, passed=abs(e - 112) <= 12)
    print("reproduction gate: T0 soup in-home", e, "(F1 112)", "PASS" if abs(e - 112) <= 12 else "FAIL")
for arm in sys.argv[1:]:
    res = {}
    for alpha in ("0.75", "1.0"):
        ok = all((R / f"{a}/seed{s}/a{alpha}/summary.json").exists() for a in (BASE, arm) for s in SEEDS)
        if ok:
            res[f"per_seed_a{alpha}"] = {role: compare({s: {c: v[0] for c, v in load(R / f"{BASE}/seed{s}/a{alpha}", role).items()} for s in SEEDS},
                                                       {s: {c: v[0] for c, v in load(R / f"{arm}/seed{s}/a{alpha}", role).items()} for s in SEEDS})
                                         for role in ROLES}
        if all((R / f"{a}/soup/a{alpha}/summary.json").exists() for a in (BASE, arm)):
            res[f"soup_a{alpha}"] = {role: compare({"soup": {c: v[0] for c, v in load(R / f"{BASE}/soup/a{alpha}", role).items()}},
                                                   {"soup": {c: v[0] for c, v in load(R / f"{arm}/soup/a{alpha}", role).items()}})
                                     for role in ROLES}
    cp = {a: str(R / f"{a}/soup/a0.75/evaluation/a20_home.predictions.json") for a in (BASE, arm)}
    if all(p in chain for p in cp.values()):
        res["soup_a0.75_chain_inhome"] = compare({"soup": chain[cp[BASE]]["per_chain"]}, {"soup": chain[cp[arm]]["per_chain"]})
    out[arm] = res
    for k, v in res.items():
        h = v.get("a20_home", v); print(arm, k, "in-home", h["base"], "->", h["arm"], "diff", h["diff"], h["ci95"], h["reading"])
cs = A / "chain_screen.json"
if cs.exists():
    C = json.loads(cs.read_text()); scr = {}
    get = lambda arm: {s: C[p]["per_chain"] for p in C if f"/runs2/{arm}/seed" in p for s in [p.split("/seed")[1].split("/")[0]]}
    for arm in ("c4s100", "c4rt", "v4s100"):
        b, a_ = get("R"), get(arm)
        if b and sorted(b) == sorted(a_):
            scr[arm] = dict(chain=compare(b, a_), plain=compare({s: C[p]["per_plain"] for s, p in
                                                                 [(p.split("/seed")[1].split("/")[0], p) for p in C if "/runs2/R/seed" in p]},
                                                                {s: C[p]["per_plain"] for s, p in
                                                                 [(p.split("/seed")[1].split("/")[0], p) for p in C if f"/runs2/{arm}/seed" in p]}))
            print("screen", arm, "plain", scr[arm]["plain"]["diff"], scr[arm]["plain"]["ci95"], "chain", scr[arm]["chain"]["base"], "->",
                  scr[arm]["chain"]["arm"], scr[arm]["chain"]["diff"], scr[arm]["chain"]["ci95"], scr[arm]["chain"]["reading"])
    out["screen_chain"] = scr; out["chain_validation"] = {k: C[k] for k in ("ref_lm_absdiff",) if k in C}
    for k in ("ref_his_lm", "ref_our_lm"):
        if k in C: out["chain_validation"][k] = dict(plain=C[k]["plain"], chain=C[k]["chain"], words=C[k]["words"])
(A / ("score.json" if BASE == "T0" else f"score_{BASE}.json")).write_text(json.dumps(out, indent=1) + "\n")
