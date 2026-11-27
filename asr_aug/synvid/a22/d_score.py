"""PLAN 7.22 D readout: a25/code/a25_score.py unchanged except the output file, which goes to a22/d/score_<BASE>.json so
the A25 score.json is not overwritten. BASE from env A25_BASE (default T0; A25_BASE=D30_532 gives the stage-2 trigger
D30_1k2 - D30_532). usage: [A25_BASE=..] d_score.py ARM [ARM ...]   (CPU, usr2 env)"""
import os
from pathlib import Path

src = open("/scratch/pa2753/synvid/a25/code/a25_score.py").read()
old = '(A / ("score.json" if BASE == "T0" else f"score_{BASE}.json")).write_text'
assert src.count(old) == 1, "a25_score.py changed"
out = Path("/scratch/pa2753/synvid/a22/d"); out.mkdir(parents=True, exist_ok=True)
src = src.replace(old, f'(Path("{out}") / f"score_{{BASE}}.json").write_text')
exec(compile(src, "a25_score.py(d22)", "exec"), {"__name__": "__main__"})
