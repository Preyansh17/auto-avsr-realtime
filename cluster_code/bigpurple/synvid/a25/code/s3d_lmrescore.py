"""N-best rescoring of phone-chain predictions with a small causal LM (<= 1.5B), optionally conversation-aware.

Step 1 (GPU job): `score` -- for every prediction file, LM log-prob of each of the (up to 20) distinct candidates, as
  "<context> <Candidate.>" with the context = previous sent sentence(s) of the same real session (real roles only, --context N),
  stored next to the input as <role>.lm_<tag>.json: {rel_path: [lp_1..lp_k]} (sum of token log-probs of the candidate part).
Step 2 (CPU): `tune` -- new score = vsr_score + lam * lm + mu * n_words; (lam, mu) grid-searched to maximise exact-sentence
  rate (ties: lower WER) on TUNE roles, then applied to TEST roles; with --cv the three real folds are rotated (tune on two,
  test on the third). Writes rescored prediction files (same schema as usr2_eval) to --out-dir/evaluation.
"""
import argparse, json, math, re
from pathlib import Path

import os as _os, sys as _sys
_sys.path.insert(0, _os.environ.get("DASR_SRC", "/scratch/th3482/projects/auto-avsr/worktree_semg_pat_runs4/Dysarthric_ASR/updated/src"))
from dysarthric_asr.evaluation.metrics import normalize as _dasr_normalize  # the scorer usr2_eval uses (contractions, numbers)
norm = lambda t: " ".join(_dasr_normalize(t).split())


def pretty(t):
    t = norm(t)
    t = re.sub(r"\bi\b", "I", t); t = re.sub(r"\bi'", "I'", t)
    return (t[:1].upper() + t[1:] + ".") if t else t


def score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.lm); dev = "cuda" if torch.cuda.is_available() else "cpu"
    lm = AutoModelForCausalLM.from_pretrained(a.lm, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()
    if a.quant:  # simulate on-device weight quantization: symmetric per-group (32 inputs) int4 / int8 on every Linear weight
        bits = {"int4": 4, "int8": 8}[a.quant]; qmax = 2 ** (bits - 1) - 1
        with torch.no_grad():
            for mod in lm.modules():
                if isinstance(mod, torch.nn.Linear):
                    W = mod.weight.data.float(); o, i = W.shape; g = 32 if i % 32 == 0 else i
                    Wg = W.view(o, i // g, g); sc = Wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax
                    mod.weight.data.copy_((torch.round(Wg / sc).clamp(-qmax - 1, qmax) * sc).view(o, i).to(mod.weight.dtype))
    ctx_map = {}
    if a.ctx_json:  # explicit per-clip context text (e.g. the chain's own last sentences), keys = rel_path
        ctx_map = json.loads(Path(a.ctx_json).read_text())
    elif a.context and a.split_root:
        rows = [json.loads(l) for l in (a.split_root / "roles" / "dc_real_all.jsonl").read_text().splitlines()]
        rows.sort(key=lambda r: int(r["original_index"]))
        for i, r in enumerate(rows):
            prev = rows[max(0, i - a.context):i]
            ctx_map[r["rel_path"]] = " ".join(pretty(p["raw_sentence"]) for p in prev)
    import time
    for f in a.pred:
        P = json.loads(Path(f).read_text()); out = {}; t0 = time.time(); ncand = 0
        for x in P:
            cands = [c for c in dict.fromkeys(norm(c) for c in x["nbest"]) if c]
            ctx = ctx_map.get(x["rel_path"], "") if "real" in Path(f).name else ""
            pre = (ctx + " ") if ctx else ""
            pre_ids = tok(pre, add_special_tokens=False)["input_ids"] if pre else []
            bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]
            seqs = [bos + pre_ids + tok(pretty(c), add_special_tokens=False)["input_ids"] for c in cands]
            L = max(map(len, seqs)); pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
            with torch.no_grad():
                lp = torch.log_softmax(lm(input_ids=ids, attention_mask=att).logits.float(), -1)
            res = []
            for j, s in enumerate(seqs):
                st = 1 + len(pre_ids)
                res.append(float(sum(lp[j, k - 1, s[k]] for k in range(st, len(s)))))
            out[x["rel_path"]] = dict(zip(cands, res)); ncand += len(cands)
        dst = Path(f).with_name(Path(f).name.replace(".predictions.json", f".lm_{a.tag}.json"))
        dst.write_text(json.dumps(out)); print(dst, f"{time.time() - t0:.1f}s for {len(P)} utts / {ncand} cands", flush=True)


def edits(r, h):
    D = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        p, D[0] = D[0], i
        for j, y in enumerate(h, 1):
            p, D[j] = D[j], min(D[j] + 1, D[j - 1] + 1, p + (x != y))
    return D[-1]


TOPK = 20


def rerank(x, lmd, lam, mu):
    sc = {}
    for t, s in zip(x["nbest"], x["nbest_scores"]):
        k = norm(t)
        if k and k not in sc and len(sc) < TOPK: sc[k] = s  # only the first TOPK distinct beam candidates are LM-scored
    tot = {k: sc[k] + lam * lmd.get(k, -1e9 if lam else 0) + mu * len(k.split()) for k in sc}
    order = sorted(sc, key=lambda k: -tot[k])
    rerank.last = tot
    return order[0], order


def evalset(items, lam, mu):
    E = N = ex = 0
    for x, lmd in items:
        b, _ = rerank(x, lmd, lam, mu); r = x["normalized_ground_truth"].split(); e = edits(r, b.split())
        E += e; N += len(r); ex += e == 0
    return ex / len(items), E / max(N, 1)


def tune(a):
    fold = {}
    if a.split_root:
        for l in (a.split_root / "roles" / "dc_real_all.jsonl").read_text().splitlines():
            r = json.loads(l); fold[r["rel_path"]] = r["fold"]

    def items(role):
        f = Path(a.eval_dir) / "evaluation" / f"{role}.predictions.json"
        k = None
        if not f.exists() and role.startswith("dc_real_f"):  # a model evaluated on all 117 real clips: take fold k from them
            k = int(role[-1]); f = f.with_name("dc_real_all.predictions.json")
        lf = f.with_name(f.name.replace(".predictions.json", f".lm_{a.tag}.json"))
        if not lf.exists():  # scripted (non-session) sets have no conversation context: the context tag falls back to c0
            _t = re.sub(r"_c[0-9]+(_int[48])?$", r"_c0\1", a.tag)  # A25: py3.10 f-string fix
            lf = f.with_name(f.name.replace(".predictions.json", f".lm_{_t}.json"))
        P = json.loads(f.read_text()); L = json.loads(lf.read_text())
        return [(x, L[x["rel_path"]]) for x in P if k is None or fold[x["rel_path"]] == k]
    grid = [(l, m) for l in (0, .1, .2, .3, .5, .75, 1.0, 1.5, 2.0, 3.0) for m in (0, .5, 1, 2, 3, 4, 6, 8)]
    def pick(its):
        return max(grid, key=lambda g: (lambda r: (r[0], -r[1]))(evalset(its, *g)))
    rep = {}
    tune_items = [it for r in a.tune for it in items(r)]
    g = pick(tune_items); rep["picked_on_tune"] = g
    for r in a.test:
        its = items(r); rep[r] = dict(base=evalset(its, 0, 0), rescored=evalset(its, *g))
    if a.cv:  # real folds: tune on two folds (+ tune roles), test on the third
        for k in range(3):
            tr = tune_items + [it for j in range(3) if j != k for it in items(f"{a.cv}{j}")]
            gk = pick(tr); te = items(f"{a.cv}{k}")
            rep[f"{a.cv}{k}"] = dict(grid=gk, base=evalset(te, 0, 0), rescored=evalset(te, *gk))
    print(json.dumps(rep, indent=1)); (Path(a.eval_dir) / f"lmrescore_{a.tag}.json").write_text(json.dumps(rep, indent=1))
    if a.out_dir:  # rescored predictions in usr2_eval format: test roles with the tune pick, real clips with their own fold's CV pick
        od = Path(a.out_dir) / "evaluation"; od.mkdir(parents=True, exist_ok=True)
        def write(role, its, picks):
            out = []
            for x, lmd in its:
                lam, mu = picks(x)
                best, order = rerank(x, lmd, lam, mu)
                ref = x["normalized_ground_truth"].split(); e = edits(ref, best.split())
                out.append(dict(x, prediction=best, normalized_prediction=best, edit_distance=e, nbest=order[:20],
                                nbest_scores=[round(rerank.last[k], 4) for k in order[:20]], lm=dict(tag=a.tag, lam=lam, mu=mu)))
            (od / f"{role}.predictions.json").write_text(json.dumps(out, indent=1))
        for r in list(a.tune) + list(a.test):
            write(r, items(r), lambda x: g)
        if a.cv:
            allr = [it for k in range(3) for it in items(f"{a.cv}{k}")]
            write("dc_real_all", allr, lambda x: tuple(rep[f"{a.cv}{fold[x['rel_path']]}"]["grid"]))
        (Path(a.out_dir) / "lm_picks.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--lm", required=True); s.add_argument("--tag", required=True)
    s.add_argument("--pred", nargs="+", required=True); s.add_argument("--context", type=int, default=0)
    s.add_argument("--ctx-json", default="", help="json {rel_path: context text}; overrides --context")
    s.add_argument("--split-root", type=Path)
    s.add_argument("--quant", choices=("int4", "int8"), default=None, help="simulate weight quantization (on-device cost)")
    t = sub.add_parser("tune"); t.add_argument("--eval-dir", required=True); t.add_argument("--tag", required=True)
    t.add_argument("--tune", nargs="+", required=True); t.add_argument("--test", nargs="*", default=[]); t.add_argument("--cv", default=""); t.add_argument("--split-root", type=Path)
    t.add_argument("--out-dir", default="", help="write rescored predictions (usr2_eval format) here")
    t.add_argument("--topk", type=int, default=20, help="LM-rescore only the first K distinct beam candidates (on-device cost)")
    a = ap.parse_args()
    if a.cmd == "tune": TOPK = a.topk
    score(a) if a.cmd == "score" else tune(a)
