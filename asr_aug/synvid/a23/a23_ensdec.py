#!/usr/bin/env python3
"""PLAN 7.23.8 T7: output-level ensemble decode of several USR2 checkpoints (no training).
Per clip (id view only, stock BatchNorm): each member runs the a23_decode / usr2_eval beam search (same LADDER, same
n-best dedup) and keeps its top --nbest-keep distinct candidates (text, normalised text, h.score, token ids). The union of
all members' candidates is keyed by normalised text (token ids from the first member that produced it, members in the
order given). Every union candidate is force-scored by every member with a23_decode.forced_scores (the h.score quantity).
--check-forced N validates forced == h.score on each member's own candidates for the first N clips (exit 3 if > 0.05,
length-capped / CTC-infeasible hypotheses skipped, as a23_decode).
Writes RUN/raw/<role>.json: one row per clip with the reference fields, per-member decode level and, per union candidate,
text, norm, src (indices of members that produced it), own ({member index: that member's h.score}) and scores (forced
score under each member, member order). a23_ens.py turns this into usr2_eval-format predictions per ensemble.
usage: a23_ensdec.py --models stock=A.pth T0t=B.pth ... --split-root SR --roles r1 r2 --run-dir OUT --check-forced 5"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a23_decode import USR2, SRC, remap, ckey, view_gray, forced_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint, in member order")
    ap.add_argument("--backbone", default="resnet_transformer_huge")
    ap.add_argument("--split-root", type=Path, required=True)
    ap.add_argument("--roles", nargs="+", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--ctc-weight", type=float, default=0.1)
    ap.add_argument("--nbest-keep", type=int, default=20)
    ap.add_argument("--check-forced", type=int, default=5)
    a = ap.parse_args()
    names = [m.split("=", 1)[0] for m in a.models]; paths = [m.split("=", 1)[1] for m in a.models]
    assert len(set(names)) == len(names), names
    sys.path.insert(0, str(USR2)); sys.path.insert(1, str(SRC))
    sys.path.insert(2, os.environ.get("V1_CODE", "/scratch/pa2753/synvid/v1/code"))
    import s3d_video
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from espnet.asr.asr_utils import parse_hypothesis
    from espnet.nets.batch_beam_search import BatchBeamSearch
    from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
    from espnet.nets.scorers.length_bonus import LengthBonus
    from utils.utils import UNIGRAM1000_LIST
    from dysarthric_asr.evaluation.metrics import normalize

    OmegaConf.register_new_resolver("len", len, replace=True)
    with initialize_config_dir(config_dir=str(USR2 / "conf"), version_base="1.3"):
        cfg = compose(config_name="config", overrides=[f"model/backbone={a.backbone}"])
    dev = torch.device("cuda")
    NV = len(UNIGRAM1000_LIST); SOS = EOS = NV - 1

    def load(path):  # as a23_decode.main
        model = E2E(NV, cfg.model.backbone)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if any(k.startswith("_orig_mod.") for k in ck):
            ck = {k.replace("_orig_mod.", "", 1): v for k, v in ck.items()}
        if any(k.startswith("model.backbone.") for k in ck):
            ck = {k.replace("model.backbone.", "", 1): v for k, v in ck.items() if k.startswith("model.backbone.")}
        rep = model.load_state_dict(ck, strict=True); del ck
        model.eval().to(dev)
        sc = model.scorers(); sc["length_bonus"] = LengthBonus(NV)
        return model, sc, rep

    members = []
    for n, p in zip(names, paths):
        model, sc, rep = load(p); members.append(dict(name=n, model=model, scorers=sc, bs={}))
        print(f"loaded {n} <- {p} missing {len(rep.missing_keys)} unexpected {len(rep.unexpected_keys)}", flush=True)
    K = len(members)
    LADDER = [(a.beam, 1.0), (a.beam, 0.4), (min(a.beam, 20), 0.4), (min(a.beam, 10), 0.4)]

    def make_bs(m, beam):
        if beam not in m["bs"]:
            m["bs"][beam] = BatchBeamSearch(beam_size=beam, vocab_size=NV,
                                            weights=dict(decoder=1.0 - a.ctc_weight, ctc=a.ctc_weight, length_bonus=0.0),
                                            scorers=m["scorers"], sos=SOS, eos=EOS, token_list=UNIGRAM1000_LIST,
                                            pre_beam_score_key=None if a.ctc_weight == 1.0 else "decoder").to(dev)
        return m["bs"][beam]

    def beam_search(m, feat):
        for level, (beam, mlr) in enumerate(LADDER):
            try:
                return make_bs(m, beam)(x=feat, modality="v", maxlenratio=mlr, minlenratio=0.0), level
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if level == len(LADDER) - 1:
                    raise

    def cands_of(hyps):  # as a23_decode.cands_of
        cands, seen = [], set()
        for h in hyps:
            t, _, _, _ = parse_hypothesis(h.asdict(), UNIGRAM1000_LIST)
            t = t.replace("<eos>", "").replace("▁", " ").strip()
            nt = " ".join(normalize(t).split())
            if nt in seen:
                continue
            seen.add(nt); cands.append((t, nt, float(h.score), h.yseq.tolist()[1:-1]))
            if len(cands) == a.nbest_keep:
                break
        return cands

    (a.run_dir / "raw").mkdir(parents=True, exist_ok=True)
    chk = {"clips": 0, "cands": 0, "max_abs": 0.0, "skipped_degenerate": 0}
    summ = {"members": names, "ckpts": paths, "beam": a.beam, "ctc_weight": a.ctc_weight, "nbest_keep": a.nbest_keep, "roles": {}}
    t0 = time.time()
    for role in a.roles:
        done = a.run_dir / "raw" / f"{role}.json"
        if done.exists():
            print(role, "existing raw", flush=True); continue
        rows = [json.loads(l) for l in (a.split_root / "roles" / f"{role}.jsonl").read_text().splitlines()]
        out = []
        for r in rows:
            g = s3d_video.load_gray(remap(r["video_path"]))
            x = s3d_video.normalise(view_gray(g, "id")).unsqueeze(0).to(dev)
            feats, mc, lev = [], [], []
            with torch.no_grad():
                for m in members:
                    feat = m["model"].encoder(xs_v=x, masks=None).squeeze(0)
                    hyps, level = beam_search(m, feat)
                    feats.append(feat); mc.append(cands_of(hyps)); lev.append(level)
                if chk["clips"] < a.check_forced:
                    chk["clips"] += 1
                    for k, m in enumerate(members):
                        fs = forced_scores(m["model"], feats[k], [c[3] for c in mc[k]], a.ctc_weight, SOS, EOS, subsequent_mask, dev)
                        maxlen = max(1, int(LADDER[lev[k]][1] * feats[k].shape[0]))
                        for c, f in zip(mc[k], fs):
                            if abs(c[2]) > 1e6 or abs(f) > 1e6 or len(c[3]) >= maxlen - 1:
                                chk["skipped_degenerate"] += 1; continue
                            chk["cands"] += 1; chk["max_abs"] = max(chk["max_abs"], abs(c[2] - f))
                    print(f"forced-vs-h.score check: clips {chk['clips']} cands {chk['cands']} max abs diff {chk['max_abs']:.4g}", flush=True)
                    if chk["max_abs"] > 0.05:
                        print("FAIL: forced score does not match h.score", flush=True); sys.exit(3)
                uni = {}
                for k in range(K):
                    for c in mc[k]:
                        e = uni.setdefault(c[1], dict(text=c[0], norm=c[1], ids=c[3], src=[], own={}))
                        e["src"].append(k); e["own"][str(k)] = round(c[2], 5)
                cs = list(uni.values())
                S = np.array([forced_scores(m["model"], feats[k], [e["ids"] for e in cs], a.ctc_weight, SOS, EOS, subsequent_mask, dev)
                              for k, m in enumerate(members)])  # (K, U)
            del feats
            torch.cuda.empty_cache()
            for j, e in enumerate(cs):
                e["scores"] = [round(float(v), 5) for v in S[:, j]]; del e["ids"]
            out.append(dict(rel_path=r["rel_path"], position=r.get("position"), ground_truth=r["raw_sentence"],
                            normalized_ground_truth=" ".join(normalize(r["raw_sentence"]).split()), frames=int(g.shape[0]),
                            levels=lev, cands=cs))
        tmp = done.with_suffix(".json.tmp"); tmp.write_text(json.dumps(out)); tmp.replace(done)  # atomic: restart-safe
        summ["roles"][role] = {"clips": len(out), "mean_union": round(float(np.mean([len(x["cands"]) for x in out])), 2)}
        print(role, summ["roles"][role], f"{time.time() - t0:.0f}s", flush=True)
    summ["forced_check"] = chk
    (a.run_dir / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print("ENSDEC DONE", flush=True)


if __name__ == "__main__":
    main()
