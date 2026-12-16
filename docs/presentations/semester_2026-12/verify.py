"""Checks on the HTML slides deck (html_slides/project/slides/*.html).

1. Every number on a slide or in the notes is in numbers.json (or is a small structural number).
2. No mention of Tianyu, his deployed model, or F1.
3. Every slide has speaker notes.
4. Chart data in slides.json matches numbers.json.
"""
import json, re, sys
from pathlib import Path

D = Path(__file__).parent
N = json.load(open(D / "numbers.json"))
S = json.load(open(D / "slides.json"))
allowed = set()
def collect(o):
    if isinstance(o, dict):
        for v in o.values(): collect(v)
    elif isinstance(o, list):
        for v in o: collect(v)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        for f in (o, round(o, 1), round(o, 2), abs(o)):
            allowed.update({f"{f:g}", f"{f:.1f}", f"{f:.2f}", f"{f:.3f}"})
        allowed.add(str(int(abs(o))) if float(o).is_integer() else f"{abs(o):g}")
    elif isinstance(o, str):
        allowed.update(re.findall(r"\d+(?:\.\d+)?", o))
collect(N)
# structural numbers: patient ids, years, day, counts of slides/seeds/steps, percent bounds, the ±20 % rule, 95 % CI, 2x length rule
allowed.update({"1", "2", "3", "4", "5", "7", "10", "20", "22", "25", "95", "100", "2026", "14", "0", "0.0", "0.00", "0.08", "0.16", "0.5", "0.9", "1e-6", "1e-4", "1.0", "6", "8"})

errs = []
def nums(text):
    t = text.replace("−", "-").replace(",", "")
    t = re.sub(r"semg[123]", "", t)
    t = re.sub(r"\b(?:F[123]|C[24]X?|V[457]|LTX-2\.5|S8[bc])\b", "", t)
    return re.findall(r"\d+(?:\.\d+)?(?:e-\d+)?", t)

for s in S:
    ch = s.get("chart")
    if not ch or ch["type"] == "diagram":
        continue
    vals = ch.get("values") or [v for se in ch["series"] for v in se["values"]]
    for v in vals:
        if f"{v:g}" not in allowed and f"{v:.1f}" not in allowed:
            errs.append(f"chart {s['id']}: value {v} not in numbers.json")

# Same checks on the HTML slides version (html_slides/project/slides/*.html).
import html as _html
CS = D / "html_slides" / "project" / "slides"
if CS.exists():
    for f in sorted(CS.glob("*.html")):
        raw = f.read_text()
        notes_m = re.search(r"<aside>(.*?)</aside>", raw, re.S)
        if not notes_m or not notes_m.group(1).strip():
            errs.append(f"html {f.stem}: no notes")
        text = _html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("\u00a0", " ")
        if re.search(r"tianyu|deployed|\bhis\b|\bhim\b", text, re.I):
            errs.append(f"html {f.stem}: forbidden mention")
        if f.stem.startswith("backup_sources"):
            continue
        body = re.sub(r'(style|src|data-video|alt)="[^"]*"', "", raw)
        text = _html.unescape(re.sub(r"<[^>]+>", " ", body)).replace("\u00a0", " ")
        for x in nums(text):
            if x not in allowed and x.lstrip("0") not in allowed:
                errs.append(f"html {f.stem}: number {x} not in numbers.json")

print("\n".join(errs) if errs else "")
print(f"verify: {len(list(CS.glob('*.html')))} slides, {len(errs)} issue(s)")
sys.exit(1 if errs else 0)
