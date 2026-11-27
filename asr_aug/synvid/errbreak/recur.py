"""0-GPU phrase-recurrence diagnostic (PLAN 5.4 item 2) on the deployed chain's 193 in-home clips (semg3_rcv_20261109_v1).

Question: how many in-home clips say a sentence, or contain a 3+-word phrase, that the patient has already recorded in
the clip's fold training text (all rcv{k}_*_train roles + rcv{k}_real_all, as errbreak.py), and how many of the chain's
81 errors sit in those clips. Decision rule fixed in PLAN 5.4 before running: if >= ~15 % of clips recur (exact
sentence), pilot a phrase-bank match on encoder embeddings for seen-word errors (errbreak buckets 4-5).

Per held-out clip (fold k), recurrence class, in precedence order:
  exact   : the normalised sentence equals a fold-training sentence
  ngram5  : not exact, shares a word 5-gram with fold training text
  ngram3  : not exact / ngram5, shares a word 3-gram
  none    : otherwise (or fewer than 3 words and not exact)
Also per class: source of the match (home_train vs other roles), share of the clip's reference 3-grams found in training,
chain errors (deployed v1.8, rebuilt as errbreak.chain), errors by errbreak bucket, and whether the exact reference is in
the chain's 20-best. Counts only (no transcripts).
usage: python3 recur.py --out /scratch/pa2753/synvid/errbreak/recur.json
"""
import argparse, collections, json, sys
from pathlib import Path
sys.path.insert(0, "/scratch/pa2753/synvid/errbreak/code")
from step0_rescore import S, SR, K, norm, jl
from errbreak import chain, ops, isnum

ng = lambda w, n: {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def bucket(op, i, hw, r, trainw):  # errbreak.py precedence, pool split dropped
    w = r[i] if op != "ins" else hw
    if isnum(w) or (op == "ins" and hw and isnum(hw)): return "1_spoken"
    if (op != "ins" and i == len(r) - 1) or (op == "ins" and i == len(r)): return "2_final"
    if op != "ins" and w not in trainw: return "3_unseen"
    return "4_seen_sub" if op == "sub" else "5_del_ins"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    G = {x["rel_path"]: norm(x["normalized_ground_truth"]) for x in json.load(open(S / "bp/decgrid_F1/c0.1_b10/evaluation/dc_home_all.predictions.json"))}
    text = lambda x: G[x["rel_path"]] if x["rel_path"] in G else norm(x.get("raw_sentence") or x.get("transcript") or "")
    fold_of, tr = {}, {}
    for k in K:
        sents = collections.defaultdict(set); grams = {3: collections.defaultdict(set), 5: collections.defaultdict(set)}; words = set()
        for f in sorted(SR.glob(f"rcv{k}_*_train.jsonl")) + [SR / f"rcv{k}_real_all.jsonl"]:
            src = "home_train" if "home_train" in f.name else "other"
            for x in jl(f):
                w = text(x); words |= set(w); sents[tuple(w)].add(src)
                for n in (3, 5):
                    for g in ng(w, n): grams[n][g].add(src)
        tr[k] = (sents, grams, words)
        for x in jl(SR / f"rcv{k}_home_val.jsonl"): fold_of[x["rel_path"]] = k
    pred = S / "bp/chain/F1_app45_q8/fus_lm0.1_lb0/evaluation/dc_home_all.predictions.json"
    lmf = S / "lm/F1_chainq8_v3/Qwen2.5-0.5B.json"
    hyp = chain(pred, lmf); L = json.load(open(lmf))
    C = ["exact", "ngram5", "ngram3", "none"]
    rep = {c: dict(clips=0, words=0, errors=0, clips_with_errors=0, ref_in_20best_clips_with_errors=0, ref3gram_in_train=[0, 0],
                   src=collections.Counter(), buckets=collections.Counter()) for c in C}
    for rp, k in fold_of.items():
        sents, grams, words = tr[k]; r = G[rp]; t = tuple(r)
        if t in sents: c, src = "exact", sents[t]
        elif ng(r, 5) & set(grams[5]): c, src = "ngram5", set().union(*(grams[5][g] for g in ng(r, 5) & set(grams[5])))
        elif ng(r, 3) & set(grams[3]): c, src = "ngram3", set().union(*(grams[3][g] for g in ng(r, 3) & set(grams[3])))
        else: c, src = "none", set()
        R = rep[c]; R["clips"] += 1; R["words"] += len(r)
        R["src"]["home_train" if "home_train" in src else ("other" if src else "-")] += 1
        g3 = ng(r, 3); R["ref3gram_in_train"][0] += len(g3 & set(grams[3])); R["ref3gram_in_train"][1] += len(g3)
        al, e = ops(r, hyp[rp]); R["errors"] += e
        if e:
            R["clips_with_errors"] += 1
            R["ref_in_20best_clips_with_errors"] += any(q.upper().split() == r for q in list(L[rp]["app45"])[:20])
            for op, i, hw in al:
                if op != "ok": R["buckets"][bucket(op, i, hw, r, words)] += 1
    n = len(fold_of); tot = sum(v["errors"] for v in rep.values())
    out = dict(n_clips=n, total_errors=tot, classes={c: dict(v, share_clips=round(v["clips"] / n, 3), src=dict(v["src"]),
               buckets=dict(sorted(v["buckets"].items())), ref3gram_in_train=f"{v['ref3gram_in_train'][0]}/{v['ref3gram_in_train'][1]}")
               for c, v in rep.items()},
               rule="exact > ngram5 > ngram3 > none vs fold training text (rcv{k}_*_train + rcv{k}_real_all); src home_train if any match is from home_train")
    a.out.write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
