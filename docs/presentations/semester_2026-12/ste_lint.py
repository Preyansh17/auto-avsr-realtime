"""ASD-STE100 style checks for slides.json (slide text and speaker notes).

Rules checked (subset of STE100 that a script can check):
  - descriptive sentence <= 25 words, instruction sentence <= 20 words
  - no passive voice (be-verb + past participle)
  - no -ing words, except technical names in ALLOW_ING
  - no words from a small unapproved-word list
  - speaker notes 60-280 words on main slides
Exit code 1 if any check fails.
"""
import json, re, sys
from pathlib import Path

ALLOW_ING = {"speaking", "recording", "splicing", "setting", "timing", "learning", "biasing", "rescoring", "boosting", "framing", "opening", "reading", "streaming", "lip-reading", "training", "decoding", "string", "during", "nothing", "something", "anything", "everything"}
UNAPPROVED = {"utilize", "utilise", "leverage", "approximately", "numerous", "commence", "facilitate", "obtain", "additional",
              "prior", "subsequent", "regarding", "huge", "basically", "actually", "really", "just", "pretty"}
IMPERATIVE = {"add", "average", "make", "run", "report", "train", "use", "check", "give", "continue", "combine", "fine-tune"}
IRREG_PP = {"done", "made", "given", "seen", "taken", "known", "held", "found", "built", "kept", "shown", "written", "set", "put", "left", "read", "run", "sent", "told", "chosen"}
BE = r"\b(is|are|was|were|be|been|being)\b"

def sentences(text):
    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", text)
    return [p for p in parts if p]

def words(s):
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-.%±→×]*", s)

def check_sentence(s, where, errs):
    w = words(s)
    first = w[0].lower() if w else ""
    limit = 20 if first in IMPERATIVE else 25
    if len(w) > limit:
        errs.append(f"{where}: {len(w)} words > {limit}: {s}")
    for m in re.finditer(BE + r"\s+(?:\w+ly\s+)?(\w+)", s, re.I):
        pp = m.group(2).lower()
        if (pp.endswith("ed") and pp not in {"need", "based", "fixed", "tuned", "trained", "fine-tuned", "joined", "limited"}) or pp in IRREG_PP:
            errs.append(f"{where}: passive? '{m.group(0)}': {s}")
    for t in w:
        tl = t.lower().strip(".,;:")
        if tl.endswith("ing") and tl not in ALLOW_ING and len(tl) > 4:
            errs.append(f"{where}: -ing word '{tl}': {s}")
        if tl in UNAPPROVED and t != "Huge":  # USR 2.0 Huge is a model name
            errs.append(f"{where}: unapproved word '{tl}': {s}")

def texts(slide):
    out = []
    for k in ("title", "subtitle", "lead", "result", "why", "callout", "left_head", "right_head", "video_note"):
        if slide.get(k):
            out.append((k, slide[k]))
    for k in ("bullets", "left", "right"):
        for i, b in enumerate(slide.get(k, [])):
            out.append((f"{k}[{i}]", b))
    for c in slide.get("cards", []):
        out.append(("card", c["body"]))
    for t, d in slide.get("key", []):
        out.append((f"key {t}", d))
    for v in slide.get("videos", []):
        out.append(("video", v["caption"]))
    for p in slide.get("phases", []):
        out.append(("phase", p["what"]))
    tab = slide.get("table")
    if tab:
        for r in tab["rows"]:
            out.append(("table", " ".join(r)))
    return out

def main():
    S = json.load(open(Path(__file__).with_name("slides.json")))
    errs = []
    for n, s in enumerate(S, 1):
        for where, t in texts(s):
            for sen in sentences(t):
                check_sentence(sen, f"slide {n} {s['id']} {where}", errs)
        notes = s.get("notes", "")
        for sen in sentences(notes):
            check_sentence(sen, f"slide {n} {s['id']} notes", errs)
        nw = len(words(notes))
        if not s.get("backup") and not (60 <= nw <= 280):
            errs.append(f"slide {n} {s['id']} notes: {nw} words, need 60-280")
    for e in errs:
        print(e)
    print(f"STE lint: {len(errs)} issue(s) in {len(S)} slides")
    sys.exit(1 if errs else 0)

if __name__ == "__main__":
    main()
