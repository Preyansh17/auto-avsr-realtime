#!/usr/bin/env python3
"""PLAN 7.28 readout: Tianyu's v1.8 decode (in-beam delayed Qwen2.5-0.5B word fusion 0.1, int8+fp16 phone simulation) replicated
on his F1 and on our four 7.24a T0 soups; split of the T0-vs-81 gap into model and decode. Counts only.
Inputs: a23/score/<tag>_bf16.json and <tag>_fp32.json (one a23_chain run each over the same n-bests), names json (name -> file).
Gates (bf16 run; frozen before any decode):
  A port parity   our F1_fp32 (his usr2_eval copy, fp32, no fusion) vs his_plain (his decgrid_F1/c0.1_b10; his env: BigPurple L40S,
                  other python / numpy / torch). pass = top-1 equal >= 190 / 193 AND plain 112 +- 2; 181-189 or plain 112 +- 6 =
                  "env-level near-tie differences" (split given, labelled); top-1 <= 180 or plain outside 112 +- 6 = port bug -> STOP
  B chain parity  his saved n-bests through our chain: his_q8fus chain 81 +- 2 AND his_plain chain 85 +- 2.  fail -> STOP
  C replication   our F1_q8fus chain within 81 +- 4 (77-85). Pass/fail reported; on fail the split is still printed, labelled
                  "own replica of his decode; 81 not reproduced".
  rebuild check   each T0 soup's fp32 decode (rebuilt WiSE 0.75, his code) top-1 equal to its stored a0.75 decode on >= 190 / 193
                  (flag only; a soup that fails is listed and the split is also given without it).
Split (T0m = per-clip mean over T0t, T0tR2, T0tR3, T0tR4; conditions fp32, fp32fus, q8, q8fus; paired clip bootstrap 10k,
RandomState(0).randint(0, 193, (10000, 193)) over sorted clip ids):
  decode effect   D_T0 = T0m[q8fus] - T0m[fp32]; D_F1 = F1[q8fus] - F1[fp32]
  model gap       M_his = T0m[q8fus] - F1[q8fus] (under his decode); M_ours = T0m[fp32] - F1[fp32] (under our decode)
  components      int8/fp16 = [q8] - [fp32]; fusion = [q8fus] - [q8]; fusion at fp32 = [fp32fus] - [fp32]   (T0m and F1)
  gap             T0m[fp32] - F1[q8fus] = (T0m[fp32] - T0m[q8fus]) + M_his = -D_T0 + M_his (decode part, model part)
Rule (frozen): "his decode helps our models" if D_T0 point <= -4 AND one-sided 95 % upper < 0 (bf16 run decides; fp32 run
reported; a disagreement is written out) -> step 3: the best 7.24 arms (D30_1k2, D30_tail,
T0_3k soup) are decoded the same way (descriptive, vs T0m under the same decode). Otherwise our readouts keep the no-fusion fp32
decode. fp32 chain run: same numbers, descriptive.
7.28b amendment (post hoc, after the result; Preyansh: "amend gate B"): --amend-b drops the his_plain 85 +- 2 anchor (85 was
measured in his chain env; our chain gives his own plain n-best 89); gate B = his_q8fus chain 81 +- 2 only. Output
a28_read_<tag>_amendB.json, every run labelled "POST HOC: gate B amended". Default behaviour unchanged.
usage: a28_read.py --tag TAG --names names.json [--amend-b]"""
import argparse, json
from pathlib import Path
import numpy as np

SV = Path("/scratch/pa2753/synvid"); OUT = SV / "a28/read"; OUT.mkdir(parents=True, exist_ok=True)
SOUPS = ["T0t", "T0tR2", "T0tR3", "T0tR4"]; CONDS = ["fp32", "fp32fus", "q8", "q8fus"]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--names", required=True)
ap.add_argument("--amend-b", action="store_true")
a = ap.parse_args(); names = json.load(open(a.names))
key = lambda rp: rp.split("/")[-1].removesuffix(".npz")


def top1(n):
    return {key(x["rel_path"]): x["normalized_prediction"] for x in json.load(open(names[n]))}


def agree(n1, n2):
    p, q = top1(n1), top1(n2); assert set(p) == set(q); return sum(p[c] == q[c] for c in p)


def nb_equal(n1, n2):
    p = {key(x["rel_path"]): x["nbest"] for x in json.load(open(names[n1]))}; q = {key(x["rel_path"]): x["nbest"] for x in json.load(open(names[n2]))}
    return sum(p[c] == q[c] for c in p)


R = dict(tag=a.tag, checks={}, runs={})
R["checks"]["F1_fp32_vs_his_plain_top1"] = agree("F1_fp32", "his_plain"); R["checks"]["F1_fp32_vs_his_plain_nbest_equal"] = nb_equal("F1_fp32", "his_plain")
R["checks"]["F1_q8_vs_his_q8_top1"] = agree("F1_q8", "his_q8"); R["checks"]["F1_q8fus_vs_his_q8fus_top1"] = agree("F1_q8fus", "his_q8fus")
R["checks"]["F1_fp32fus_vs_his_fp32fus_top1"] = agree("F1_fp32fus", "his_fp32fus")
for x, y in (("F1_q8", "his_q8"), ("F1_q8fus", "his_q8fus"), ("F1_fp32fus", "his_fp32fus")): R["checks"][f"{x}_vs_{y}_nbest_equal"] = nb_equal(x, y)
R["checks"]["rebuild_top1"] = {s: agree(f"{s}_fp32", f"{s}_old") for s in SOUPS}
rebuilt_ok = [s for s in SOUPS if R["checks"]["rebuild_top1"][s] >= 190]
for dt in ("bf16", "fp32"):
    C = json.load(open(SV / f"a23/score/{a.tag}_{dt}.json")); pc = C["per_clip"]
    clips = sorted(pc["F1_fp32"]); assert len(clips) == 193 and all(sorted(pc[n]) == clips for n in pc)
    vec = lambda n, j: np.array([pc[n][c][j] for c in clips], float)  # j: 0 plain, 1 chain
    IDX = np.random.RandomState(0).randint(0, 193, (10000, 193))

    def boot(d):
        s = d[IDX].sum(1)
        return dict(point=round(float(d.sum()), 2), ci=[round(float(np.percentile(s, 2.5)), 2), round(float(np.percentile(s, 97.5)), 2)],
                    upper95_one_sided=round(float(np.percentile(s, 95)), 2))

    tot = {n: dict(plain=int(vec(n, 0).sum()), chain=int(vec(n, 1).sum())) for n in pc}
    a1, ap = R["checks"]["F1_fp32_vs_his_plain_top1"], tot["F1_fp32"]["plain"]
    g = dict(A=dict(top1=a1, plain=ap, strict=bool(a1 >= 190 and abs(ap - 112) <= 2), passed=bool(a1 > 180 and abs(ap - 112) <= 6)),
             B=dict(his_q8fus_chain=tot["his_q8fus"]["chain"], his_plain_chain=tot["his_plain"]["chain"],
                    passed=bool(abs(tot["his_q8fus"]["chain"] - 81) <= 2 and (a.amend_b or abs(tot["his_plain"]["chain"] - 85) <= 2)),
                    amended=bool(a.amend_b)),
             C=dict(F1_q8fus_chain=tot["F1_q8fus"]["chain"], passed=bool(77 <= tot["F1_q8fus"]["chain"] <= 85)))
    run = dict(totals=tot, gates=g)
    run["rebuild_chain_minus_old"] = {x: tot[f"{x}_fp32"]["chain"] - tot[f"{x}_old"]["chain"] for x in SOUPS}  # env/code-path noise scale
    if dt == "fp32" or (g["A"]["passed"] and g["B"]["passed"]):
        def split(soups):
            T = {c: [np.mean([vec(f"{s}_{c}", j) for s in soups], 0) for j in (0, 1)] for c in CONDS}
            F = {c: [vec(f"F1_{c}", j) for j in (0, 1)] for c in CONDS}
            s = dict(T0m={c: dict(plain=round(float(T[c][0].sum()), 2), chain=round(float(T[c][1].sum()), 2)) for c in CONDS},
                     F1={c: dict(plain=int(F[c][0].sum()), chain=int(F[c][1].sum())) for c in CONDS},
                     T0_members_chain={c: [tot[f"{x}_{c}"]["chain"] for x in soups] for c in CONDS})
            s["D_T0"] = boot(T["q8fus"][1] - T["fp32"][1]); s["D_F1"] = boot(F["q8fus"][1] - F["fp32"][1])
            s["M_his"] = boot(T["q8fus"][1] - F["q8fus"][1]); s["M_ours"] = boot(T["fp32"][1] - F["fp32"][1])
            s["components"] = {who: dict(int8_fp16=boot(X["q8"][1] - X["fp32"][1]), fusion_q8=boot(X["q8fus"][1] - X["q8"][1]),
                                         fusion_fp32=boot(X["fp32fus"][1] - X["fp32"][1])) for who, X in (("T0m", T), ("F1", F))}
            s["gap_T0m_fp32_minus_F1_q8fus"] = dict(total=boot(T["fp32"][1] - F["q8fus"][1]), decode_part=boot(T["fp32"][1] - T["q8fus"][1]),
                                                   model_part=s["M_his"])
            s["T0m_fp32_minus_his81"] = round(float(T["fp32"][1].sum()) - tot["his_q8fus"]["chain"], 2)
            s["D_per_soup"] = {x: dict(chain=tot[f"{x}_q8fus"]["chain"] - tot[f"{x}_fp32"]["chain"],
                                       plain=tot[f"{x}_q8fus"]["plain"] - tot[f"{x}_fp32"]["plain"]) for x in soups}
            s["D_per_soup_sd_chain"] = round(float(np.std([v["chain"] for v in s["D_per_soup"].values()], ddof=1)), 2) if len(soups) > 1 else None
            d = s["D_T0"]; s["his_decode_helps_our_models"] = bool(d["point"] <= -4 and d["upper95_one_sided"] < 0)
            return s
        run["split_all_soups"] = split(SOUPS)
        if len(rebuilt_ok) < 4 and rebuilt_ok: run["split_rebuild_ok_only"] = split(rebuilt_ok)
        lab = []
        if not g["A"]["strict"]: lab.append("gate A: env-level near-tie differences vs his decode")
        if not g["C"]["passed"]: lab.append("own replica of his decode; 81 not reproduced")
        if a.amend_b: lab.insert(0, "POST HOC: gate B amended (his_plain 85 anchor dropped)")
        if lab: run["label"] = "; ".join(lab)
    else:
        run["label"] = "STOP: gate A or B failed, no split (bf16)"
    R["runs"][dt] = run
(OUT / f"a28_read_{a.tag}{'_amendB' if a.amend_b else ''}.json").write_text(json.dumps(R, indent=1) + "\n")
f = R["runs"]["fp32"].get("split_all_soups", {}); bb = R["runs"]["bf16"].get("split_all_soups", {})
if f and bb and f["his_decode_helps_our_models"] != bb["his_decode_helps_our_models"]: R["rule_dtype_disagreement"] = True
(OUT / f"a28_read_{a.tag}{'_amendB' if a.amend_b else ''}.json").write_text(json.dumps(R, indent=1) + "\n")
b = R["runs"]["bf16"]; print(json.dumps(dict(checks=R["checks"], gates=b["gates"], label=b.get("label"),
                                             rebuild_chain_minus_old=b["rebuild_chain_minus_old"], disagreement=R.get("rule_dtype_disagreement", False),
                                             split={k: b.get("split_all_soups", {}).get(k) for k in ("T0m", "F1", "D_T0", "D_per_soup", "D_F1", "M_his", "M_ours", "his_decode_helps_our_models")}),
                                             indent=1))
