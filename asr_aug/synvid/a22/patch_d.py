"""PLAN 7.22 D: make usr2_ft_d.py from v1/code/usr2_ft_v1.py (md5 c70fb3216601d37ceddad201dbf6d782). Adds a controlled
synthetic share; with no --syn-jsonl the training loop is byte-for-byte the v1 behaviour (no extra RNG draws).
  --syn-jsonl M     synthetic rows (same format as --extra-train-jsonl), kept OUT of the real order
  --syn-share s     each training sample is synthetic with probability s (rng = the run's data rng)
  --syn-start N     curriculum: no synthetic sample before update N
  --syn-ramp        share ramps linearly 0 -> s between update N and the last update
  --dbn             BatchNorm momentum 0 on synthetic forwards: running statistics come from real clips only (Synt++
                    "real statistics at test"; batch statistics are per clip in both domains, batch = 1 clip)
Synthetic rows are drawn without replacement from their own shuffled order (reshuffled when exhausted). syn_seen is
logged at each evaluation; sorder / ks / n_syn are saved in resume checkpoints.
usage: patch_d.py usr2_ft_v1.py usr2_ft_d.py"""
import hashlib, sys

src = open(sys.argv[1]).read()
assert hashlib.md5(src.encode()).hexdigest() == "c70fb3216601d37ceddad201dbf6d782", "unexpected source version"
R = [
 # args
 ('    ap.add_argument("--extra-train-roles", nargs="*", default=[],',
  '    ap.add_argument("--syn-jsonl", default="", help="PLAN 7.22 D: synthetic rows sampled at --syn-share, outside the real order")\n'
  '    ap.add_argument("--syn-share", type=float, default=0.0)\n'
  '    ap.add_argument("--syn-start", type=int, default=0)\n'
  '    ap.add_argument("--syn-ramp", action="store_true")\n'
  '    ap.add_argument("--dbn", action="store_true")\n'
  '    ap.add_argument("--extra-train-roles", nargs="*", default=[],'),
 # synthetic list, built like tr
 ('    val = [r for role in a.val_role.split(",") for r in rows(a, role)]  # several roles: comma-separated\n',
  '    ts = []  # PLAN 7.22 D synthetic pool\n'
  '    if a.syn_jsonl:\n'
  '        for r in (json.loads(l) for l in Path(a.syn_jsonl).read_text().splitlines() if l.strip()):\n'
  '            ids_ = seg(text_of(r), a.seg)\n'
  '            if ids_: ts.append((remap(r["video_path"]), ids_, None))\n'
  '        print(f"synthetic pool {a.syn_jsonl}: {len(ts)} rows, share {a.syn_share}, start {a.syn_start}, ramp {a.syn_ramp}, dbn {a.dbn}", flush=True)\n'
  '    bns = [m_ for m_ in model.modules() if isinstance(m_, torch.nn.modules.batchnorm._BatchNorm)]\n'
  '    if a.dbn: print(f"dbn: {len(bns)} BatchNorm modules", flush=True); assert bns, "--dbn but no BatchNorm"\n'
  '    sorder, ks, n_syn = [], 0, 0\n'
  '    val = [r for role in a.val_role.split(",") for r in rows(a, role)]  # several roles: comma-separated\n'),
 # resume load
 ('        step, k, order, best = st["step"], st["k"], st["order"], st["best"]\n',
  '        step, k, order, best = st["step"], st["k"], st["order"], st["best"]\n'
  '        sorder, ks, n_syn = st.get("sorder", []), st.get("ks", 0), st.get("n_syn", 0)\n'),
 # resume save
 ('"best": best, "best_step": best_step, "rng": rng.getstate(),',
  '"best": best, "best_step": best_step, "sorder": sorder, "ks": ks, "n_syn": n_syn, "rng": rng.getstate(),'),
 # sampling
 ('        for _ in range(a.accum):\n'
  '            if k >= len(order):\n'
  '                order = list(range(len(tr))); rng.shuffle(order); k = 0\n'
  '            p, ids, ap = tr[order[k]]; k += 1\n',
  '        for _ in range(a.accum):\n'
  '            use_syn = False\n'
  '            if ts and step >= a.syn_start:\n'
  '                sh = a.syn_share * ((step - a.syn_start) / max(1, a.updates - a.syn_start) if a.syn_ramp else 1.0)\n'
  '                use_syn = rng.random() < sh\n'
  '            if use_syn:\n'
  '                if ks >= len(sorder):\n'
  '                    sorder = list(range(len(ts))); rng.shuffle(sorder); ks = 0\n'
  '                p, ids, ap = ts[sorder[ks]]; ks += 1; n_syn += 1\n'
  '            else:\n'
  '                if k >= len(order):\n'
  '                    order = list(range(len(tr))); rng.shuffle(order); k = 0\n'
  '                p, ids, ap = tr[order[k]]; k += 1\n'
  '            mom = [m_.momentum for m_ in bns] if (a.dbn and use_syn) else None\n'
  '            if mom is not None:\n'
  '                for m_ in bns: m_.momentum = 0.0\n'),
 ('                loss = (a.ctc_weight * ctc + (1 - a.ctc_weight) * ce) / a.accum\n'
  '            loss.backward(); tot += float(loss)\n',
  '                loss = (a.ctc_weight * ctc + (1 - a.ctc_weight) * ce) / a.accum\n'
  '            if mom is not None:\n'
  '                for m_, mo in zip(bns, mom): m_.momentum = mo\n'
  '            loss.backward(); tot += float(loss)\n'),
 # log
 ('            if best is None or (vw, vl) < best:\n',
  '            rec["syn_seen"] = n_syn\n'
  '            if best is None or (vw, vl) < best:\n'),
]
for old, new in R:
    assert src.count(old) == 1, old[:90]
    src = src.replace(old, new)
open(sys.argv[2], "w").write(src)
print("patched ok")
