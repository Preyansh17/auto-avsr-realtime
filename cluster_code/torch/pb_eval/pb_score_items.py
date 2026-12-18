"""Score an arbitrary list of clips with the PathBench evaluators, then summarise by group.

Used to calibrate the metrics: real TORGO speakers span mild to severe, so if ArtP does not
separate them, a "no difference" between real and synthetic patient speech tells us nothing.

Input CSV columns: source (real|synthetic), speaker, severity, audio_path, transcript
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict

import numpy as np

import pb_score as pb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dartp", action="store_true", help="also run DArtP (needs lms/wiki_en_token.arpa.bin)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    items = list(csv.DictReader(open(args.items)))
    evs = pb.build_evaluators(include_dartp=args.dartp)
    names = [n for n, _, _ in evs]
    t0, rows = time.time(), []
    for i, it in enumerate(items):
        row = dict(it)
        for name, ev, needs_text in evs:
            val, err = pb.score_one(ev, needs_text, f"u{i}", it["audio_path"], it["transcript"])
            row[name] = val
            if err:
                row[f"{name}_err"] = err
        rows.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)

    fields = ["source", "speaker", "severity", "audio_path", "transcript"] + names + [f"{n}_err" for n in names]
    with open(f"{args.out_dir}/items_scored.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def table(key_fn, title):
        groups = defaultdict(list)
        for r in rows:
            groups[key_fn(r)].append(r)
        out = [f"\n### {title}", "| group | n | " + " | ".join(names) + " |", "|---|---:|" + "---:|" * len(names)]
        for k in sorted(groups):
            g = groups[k]
            cells = []
            for n in names:
                v = np.array([x[n] for x in g], float)
                v = v[np.isfinite(v)]
                cells.append(f"{v.mean():.3g}±{v.std(ddof=1) / np.sqrt(len(v)):.2g}" if len(v) > 1 else "n/a")
            out.append(f"| {k} | {len(g)} | " + " | ".join(cells) + " |")
        return "\n".join(out)

    md = "Cells are mean ± standard error.\n"
    md += table(lambda r: f"{r['source']} / {r['severity']}", "By source and severity")
    md += "\n" + table(lambda r: f"{r['source']} / {r['severity']} / {r['speaker']}", "By source, severity and speaker")
    open(f"{args.out_dir}/items_summary.md", "w").write(md + "\n")
    print(md)
    print(f"\ndone in {time.time() - t0:.0f}s; failures:",
          {n: sum(1 for r in rows if r.get(f'{n}_err')) for n in names})


if __name__ == "__main__":
    sys.exit(main())
