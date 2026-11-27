"""PLAN 7.22 E: copy of a25_chain.py that also stores the chosen chain hypothesis per clip (hyp_chain) so
errors can be classified by word. Otherwise identical. Original header:
A25 (PLAN 7.18): Tianyu v1.8 phone chain on in-home n-best lists (decode-free re-ranking).
For each a20_home.predictions.json (usr2_eval, n-best kept 20): candidates = first 10 distinct normalised n-best entries,
score = vsr + 0.5 * Qwen2.5-0.5B lm(candidate | app45 context), mu = 0 (v1.8 RECOMMENDED; home_lm.py text format: context =
most recent App sentences <= 45 words joined by a space, candidate in sentence case with a final period). In-beam word fusion
(on the phone only when latency allows) is not used, so the reference number is F1 + this re-rank on F1's plain beam n-best,
computed here from Tianyu's own files (--ref-pred / --ref-lm), not the 81 of the fused chain.
LM text scored with home_lm.py's exact construction (copied code a1a4306d), fp32. Scores cached per (clip, candidate).
Output {pred_path: {plain, chain, words, exact_plain, exact_chain, per_plain, per_chain}}.
usage: a25_chain.py --lm DIR --manifest dc_home_all.jsonl --out OUT.json --preds P1 P2 ... [--ref-pred P --ref-lm L]"""
import argparse, ast, json, sys
from pathlib import Path

sys.path.insert(0, "/scratch/pa2753/synvid/a25/code")
from home_lm import tidy  # noqa: E402
from s3d_lmrescore import norm, edits  # noqa: E402

TOPK, LAM = 10, 0.5
ap = argparse.ArgumentParser(); ap.add_argument("--lm", required=True); ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--preds", nargs="*", default=[])
ap.add_argument("--dtype", default="fp32", choices=("fp32", "bf16"), help="bf16 = home_lm.py's GPU default")
ap.add_argument("--ref-pred", default=""); ap.add_argument("--ref-lm", default=""); a = ap.parse_args()

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.lm); lm = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32).to(dev).eval()
bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
rows = {}
for l in Path(a.manifest).read_text().splitlines():
    r = json.loads(l); rows[r["rel_path"].split("/")[-1]] = r
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")


def app45(row):
    sel, n = [], 0
    for it in reversed(row.get("context_app_original") or []):
        m = len(it["text"].split())
        if n + m > 45: break
        sel.insert(0, it); n += m
    return [it["text"] for it in sel]


cache = {}


def lm_scores(rp, cands):
    need = [c for c in cands if (rp, c) not in cache]
    if need:
        pre = "".join(tidy(norm(c)) + " " for c in app45(rows[rp]))
        pre_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
        seqs = [bos + pre_ids + tok(tidy(c), add_special_tokens=False)["input_ids"] for c in need]
        L = max(map(len, seqs))
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
        att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
        with torch.no_grad():
            lp = torch.log_softmax(lm(input_ids=ids, attention_mask=att).logits.float(), -1)
        st = 1 + len(pre_ids)
        for j, (c, s) in enumerate(zip(need, seqs)):
            cache[(rp, c)] = float(sum(lp[j, k - 1, s[k]] for k in range(st, len(s))))
    return {c: cache[(rp, c)] for c in cands}


def evaluate(path, lmfile=None):
    P = json.loads(Path(path).read_text()); L = json.loads(Path(lmfile).read_text()) if lmfile else None
    res = dict(plain=0, chain=0, words=0, exact_plain=0, exact_chain=0, per_plain={}, per_chain={})
    for x in P:
        nb, sc = x["nbest"], x["nbest_scores"]
        if isinstance(nb, str): nb, sc = ast.literal_eval(nb), ast.literal_eval(sc)
        rp = key(x["rel_path"]); c = {}
        for t, s in zip(nb, sc):
            k = norm(t)
            if k and k not in c and len(c) < TOPK: c[k] = float(s)
        lmd = L[x["rel_path"]]["app45"] if L else lm_scores(rp, list(c))
        best = max(c, key=lambda k: c[k] + LAM * lmd.get(k, -1e9))
        r = x["normalized_ground_truth"].split(); ep = edits(r, x["normalized_prediction"].split()); ec = edits(r, best.split())
        res["plain"] += ep; res["chain"] += ec; res["words"] += len(r); res["exact_plain"] += ep == 0; res["exact_chain"] += ec == 0
        res["per_plain"][rp] = ep; res["per_chain"][rp] = ec
        res.setdefault("hyp_chain", {})[rp] = best
    return res


out = {}
if a.ref_pred:  # validation on Tianyu's F1 plain n-best: his LM scores vs ours
    out["ref_his_lm"] = evaluate(a.ref_pred, a.ref_lm); out["ref_our_lm"] = evaluate(a.ref_pred)
    H = json.loads(Path(a.ref_lm).read_text()); d = [abs(H[rp]["app45"][c] - v) for (k, c), v in cache.items()
                                                    for rp in [rows[k]["rel_path"]] if c in H.get(rp, {}).get("app45", {})]
    out["ref_lm_absdiff"] = dict(n=len(d), max=max(d) if d else None, mean=sum(d) / len(d) if d else None)
    print("ref", {k: (out[k]["plain"], out[k]["chain"]) for k in ("ref_his_lm", "ref_our_lm")}, out["ref_lm_absdiff"], flush=True)
for p in a.preds:
    out[p] = evaluate(p); print(p, out[p]["plain"], out[p]["chain"], out[p]["words"], flush=True)
Path(a.out).write_text(json.dumps(out) + "\n")
