"""PLAN 7.22 E: error analysis on the T0 base (Tianyu split, soup + WiSE 0.75, plain beam and + v1.8 chain), 193 in-home
clips. CPU only; counts in the repo, transcripts only in the cluster listing.

Per reference word (Levenshtein alignment of normalized ref vs hyp; substitutions and deletions are charged to the ref
word, insertions kept apart), one exclusive class:
  N   number / percent word
  U   not in T training text (t_s3_train + t_s3ov_train + t_real_all)
  S6 / S5 / S4 / S3 / S0   seen word, general-English frequency band Zipf >= 6, 5-6, 4-5, 3-4, < 3 (or absent)
Orthogonal tags: function vs content word (fixed list below), final word of the clip.
Viseme-identical substitution: ref and hyp word have the same viseme sequence (CMUdict, stress removed, Neti et al. 2000
13-class viseme map) = an error no visual model can resolve.
Per clip: rare-word density (content words that are U or Zipf < 4) vs clip errors per word (Spearman).
Corpus rule for X (PLAN 7.22.2, frozen before this ran):
  rule_vocab  = errors on content words that are U or Zipf < 4, share of chain errors >= 40 %  -> breadth selection
  rule_visem  = viseme-identical substitutions, share of chain errors >= 30 %                 -> ask before X
  else random natural sample.
usage: e22.py --chain CHAIN_JSON --out OUT_JSON --listing LISTING_TXT [--freq wordfreq|COUNTS_JSONL] [--cmudict PATH]
"""
import argparse, json, math, re, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

A = "/scratch/pa2753/synvid/a25"
PRED = f"{A}/runs/T0/soup/a0.75/evaluation/a20_home.predictions.json"
ROLES = f"{A}/split/roles"
ap = argparse.ArgumentParser()
ap.add_argument("--chain", required=True); ap.add_argument("--out", required=True); ap.add_argument("--listing", required=True)
ap.add_argument("--freq", default="wordfreq"); ap.add_argument("--cmudict", default="")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
W = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")
NUM = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
          "eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million percent "
          "first second third fourth fifth sixth seventh eighth ninth tenth".split())
FUNC = set("""a an the and or but if so because as than then that this these those there here what which who whom whose
when where why how i me my mine myself you your yours yourself he him his himself she her hers herself it its itself we us
our ours ourselves they them their theirs themselves is am are was were be been being have has had having do does did
doing will would shall should can could may might must not no nor to of in on at by for with about from into onto over
under up down out off through during before after above below between again further once all any both each few more most
other some such only own same too very just don't can't won't i'm it's that's you're i've i'll i'd let's yes yeah oh okay
ok hi hey please""".split())
VIS = {}  # Neti et al. 2000, 13 classes (12 speech + silence)
for v, ph in {"V1": "AO AH AA ER OY AW HH", "V2": "UW UH OW", "V3": "AE EH EY AY", "V4": "IH IY AX",
              "A": "L EL R Y", "B": "S Z", "C": "T D N EN", "D": "SH ZH CH JH", "E": "P B M", "F": "TH DH",
              "G": "F V", "H": "NG K G W"}.items():
    for p in ph.split(): VIS[p] = v

# ---- frequency (Zipf = log10 per billion words)
if a.freq == "wordfreq":
    from wordfreq import zipf_frequency
    zipf = lambda w: zipf_frequency(w, "en")
    FREQ_SRC = "wordfreq en"
else:
    cnt = Counter(w for r in jl(a.freq) for w in W(r.get("text") or r.get("sentence") or r.get("transcript") or ""))
    tot = sum(cnt.values())
    zipf = lambda w: (math.log10(cnt[w] / tot * 1e9) if cnt[w] else 0.0)
    FREQ_SRC = f"counts from {a.freq} ({tot} tokens)"

# ---- pronunciations
PRON = {}
if a.cmudict:
    for l in open(a.cmudict, encoding="latin-1"):
        if l.startswith(";;;") or not l.strip(): continue
        w, *ph = l.split(); w = re.sub(r"\(\d+\)$", "", w).lower()
        PRON.setdefault(w, []).append([re.sub(r"\d", "", p) for p in ph])
else:
    try:
        from nltk.corpus import cmudict
        for w, prons in cmudict.dict().items(): PRON[w] = [[re.sub(r"\d", "", p) for p in pr] for pr in prons]
    except Exception as e:  # noqa: BLE001
        print("no CMUdict:", e, file=sys.stderr)
vseq = lambda w: {tuple(VIS.get(p, p) for p in pr) for pr in PRON.get(w, [])}


def visame(r, h):
    a_, b_ = vseq(r), vseq(h)
    return bool(a_ and b_ and a_ & b_)


def align(ref, hyp):
    """Per-ref-word op ('ok', 'sub', 'del'), the hyp word for subs, and insertion count; min-edit backtrace."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, ops, ins = n, m, [None] * n, 0
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops[i - 1] = ("ok", None) if ref[i - 1] == hyp[j - 1] else ("sub", hyp[j - 1]); i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops[i - 1] = ("del", None); i -= 1
        else:
            ins += 1; j -= 1
    assert sum(o[0] != "ok" for o in ops) + ins == D[n][m]
    return ops, ins, D[n][m]


train = set()
for role in ("t_s3_train", "t_s3ov_train", "t_real_all"):
    for r in jl(f"{ROLES}/{role}.jsonl"): train |= set(W(r.get("transcript") or r.get("norm") or ""))
home = {key(r["rel_path"]): r for r in jl(f"{ROLES}/a20_home.jsonl")}
P = json.loads(Path(PRED).read_text())
C = json.loads(Path(a.chain).read_text())[PRED]
assert C["plain"] == 117 and C["chain"] == 93, (C["plain"], C["chain"])  # 7.18 numbers


DATE = {key(r["rel_path"]): str(r.get("date", "unknown"))[-5:] for r in jl(
    "/scratch/th3482/Dysarthric_ASR/data/patients/splits/semg3_rcv_20261109_v1/roles/dc_home_all.jsonl")}


def day(rp):  # recording date from Tianyu's dc_home_all role ('date' field), as MM-DD
    return DATE.get(key(rp), "unknown")


def band(w):
    if w in NUM: return "N"
    if w not in train: return "U"
    z = zipf(w)
    return "S6" if z >= 6 else "S5" if z >= 5 else "S4" if z >= 4 else "S3" if z >= 3 else "S0"


CLS = ["N", "U", "S6", "S5", "S4", "S3", "S0"]
rows, listing = [], []
for x in P:
    rp, k = x["rel_path"], key(x["rel_path"])
    ref = x["normalized_ground_truth"].split()
    hyps = {"plain": x["normalized_prediction"].split(), "chain": C["hyp_chain"][k].split()}
    clip = dict(k=k, day=day(rp), n=len(ref), words=[])
    for i, w in enumerate(ref):
        clip["words"].append(dict(cls=band(w), func=w in FUNC, final=i == len(ref) - 1,
                                  rare=(w not in FUNC and w not in NUM and (w not in train or zipf(w) < 4))))
    for h, hy in hyps.items():
        ops, ins, ed = align(ref, hy)
        assert ed == (C["per_plain"][k] if h == "plain" else C["per_chain"][k])
        for wd, (op, hw), w in zip(clip["words"], ops, ref):
            wd[h] = op; wd[h + "_vis"] = op == "sub" and visame(w, hw)
        clip[h + "_ins"] = ins; clip[h + "_err"] = ed
    rows.append(clip)
    if clip["plain_err"] or clip["chain_err"]:
        tags = sorted({wd["cls"] for wd in clip["words"] if wd["chain"] != "ok" or wd["plain"] != "ok"})
        listing.append((",".join(tags), f"{k}\t{clip['day']}\t[{','.join(tags)}]\tREF  {' '.join(ref)}\n"
                        f"\t\t\tPLAIN {' '.join(hyps['plain'])}  ({clip['plain_err']})\n"
                        f"\t\t\tCHAIN {' '.join(hyps['chain'])}  ({clip['chain_err']})\n"))

assert sum(r["plain_err"] for r in rows) == 117 and sum(r["chain_err"] for r in rows) == 93
rng = np.random.default_rng(20261226)
B = rng.integers(0, len(rows), size=(a.boot, len(rows)))


def tab(sel, h):
    """errors (sub+del) and words per clip for ref words passing sel; returns totals + bootstrap CI of the rate."""
    e = np.array([sum(1 for wd in r["words"] if sel(wd) and wd[h] != "ok") for r in rows], float)
    n = np.array([sum(1 for wd in r["words"] if sel(wd)) for r in rows], float)
    rate = e[B].sum(1) / np.maximum(n[B].sum(1), 1)
    return dict(err=int(e.sum()), words=int(n.sum()), rate=round(e.sum() / max(n.sum(), 1), 4),
                ci=[round(float(np.percentile(rate, 2.5)), 4), round(float(np.percentile(rate, 97.5)), 4)])


out = dict(pred=PRED, freq=FREQ_SRC, pron_words=len(PRON), clips=len(rows), words=sum(r["n"] for r in rows),
           days=dict(Counter(r["day"] for r in rows)))
for h in ("plain", "chain"):
    tot = sum(r[h + "_err"] for r in rows)
    o = dict(total=tot, insertions=sum(r[h + "_ins"] for r in rows))
    o["by_class"] = {c: tab(lambda wd, c=c: wd["cls"] == c, h) for c in CLS}
    o["function"] = tab(lambda wd: wd["func"], h); o["content"] = tab(lambda wd: not wd["func"], h)
    o["final_word"] = tab(lambda wd: wd["final"], h); o["non_final"] = tab(lambda wd: not wd["final"], h)
    o["rare_content"] = tab(lambda wd: wd["rare"], h)
    o["viseme_identical_subs"] = sum(1 for r in rows for wd in r["words"] if wd[h + "_vis"])
    o["subs"] = sum(1 for r in rows for wd in r["words"] if wd[h] == "sub")
    o["dels"] = sum(1 for r in rows for wd in r["words"] if wd[h] == "del")
    o["by_day"] = {d: dict(clips=sum(1 for r in rows if r["day"] == d), words=sum(r["n"] for r in rows if r["day"] == d),
                           err=sum(r[h + "_err"] for r in rows if r["day"] == d)) for d in sorted(out["days"])}
    dens = np.array([sum(wd["rare"] for wd in r["words"]) / r["n"] for r in rows])
    epw = np.array([r[h + "_err"] / r["n"] for r in rows])
    rk = lambda v: np.argsort(np.argsort(v + 1e-9 * rng.random(len(v))))
    o["spearman_rare_density_vs_err_per_word"] = round(float(np.corrcoef(rk(dens), rk(epw))[0, 1]), 3)
    o["share_rule_vocab"] = round(o["rare_content"]["err"] / tot, 3)
    o["share_rule_visem"] = round(o["viseme_identical_subs"] / tot, 3)
    out[h] = o
c = out["chain"]
out["corpus_rule"] = ("ask: viseme-identical >= 30 %" if c["share_rule_visem"] >= 0.30 else
                      "breadth selection: rare/unseen content >= 40 %" if c["share_rule_vocab"] >= 0.40 else
                      "random natural sample")
Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
Path(a.listing).write_text("".join(t for _, t in sorted(listing)))
for h in ("plain", "chain"):
    o = out[h]
    print(f"\n== {h}: {o['total']} errors ({o['subs']} sub, {o['dels']} del, {o['insertions']} ins); "
          f"viseme-identical subs {o['viseme_identical_subs']}; rare-content share {o['share_rule_vocab']}; "
          f"spearman {o['spearman_rare_density_vs_err_per_word']}")
    for c_ in CLS + ["function", "content", "final_word", "non_final", "rare_content"]:
        t = o["by_class"][c_] if c_ in CLS else o[c_]
        print(f"  {c_:13s} err {t['err']:4d} / {t['words']:5d} words  rate {t['rate']:.3f}  CI {t['ci']}")
print("\ncorpus rule ->", out["corpus_rule"], "| freq:", FREQ_SRC, "| pron words:", len(PRON), "| days:", out["days"])
