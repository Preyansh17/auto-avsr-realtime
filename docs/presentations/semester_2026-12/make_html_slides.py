"""Build the HTML slides version of the deck from slides.json + numbers.json.

Writes html_slides/project/{deck.json, deck.css, slides/<id>.html}.
Same text, numbers and STE100 notes as the .pptx build (build_deck.js).
"""
import html
import json
from pathlib import Path

D = Path(__file__).parent
S = json.load(open(D / "slides.json"))
N = json.load(open(D / "numbers.json"))
OUT = D / "html_slides" / "project"
(OUT / "slides").mkdir(parents=True, exist_ok=True)

C = {"navy": "#1B2A41", "accent": "#0F7C7E", "green": "#2E8B57", "grey": "#9AA3AF",
     "orange": "#D9822B"}
NB = "\u00a0"


def e(t):
    """Escape slide text and keep numbers with their units on one line."""
    t = str(t).replace(" %", NB + "%").replace(" → ", NB + "→ ").replace("CI [", "CI" + NB + "[")
    return html.escape(t)


def col(k):
    return C.get(k, k)


def header(s):
    tag = e(s.get("section", "")) if s.get("section") else ""
    pill = ""
    if s.get("backup"):
        pill = '<p class="pill backup">Backup</p>'
    tag_p = f'<p class="tag">{tag}</p>' if tag else ""
    top = f'<div class="top">{tag_p}{pill}</div>\n'  # kept when empty so titles sit at one height
    return top + f'<h2>{e(s["title"])}</h2>\n'


def terms(s):
    t = s.get("key")
    if not t:
        return ""
    items = "".join(f'<p class="term"><b>{e(a)}:</b> {e(b)}</p>' for a, b in t)
    return (f'<div class="terms"><p class="terms-label">{e(s.get("key_label", "Key"))}</p>'
            f'<div class="terms-list n{len(t)}">{items}</div></div>\n')


def bullets(arr, cls="bullets"):
    return f'<ul class="{cls}">' + "".join(f"<li>{e(b)}</li>" for b in arr) + "</ul>"


def fmt(v, f):
    return str(int(round(v))) if f == "0" else (f"{v:.1f}" if f == "0.0" else f"{v:.2f}")


def hbar(ch):
    rows = []
    for lab, v, c in zip(ch["labels"], ch["values"], ch["colors"]):
        w = max(1.0, v / ch["max"] * 80)
        rows.append(
            f'<div class="hrow"><p class="hlab">{e(lab)}</p>'
            f'<div class="htrack"><div class="hbar" style="width:{w:.1f}%;background:{col(c)}"></div>'
            f'<p class="hval">{fmt(v, ch["fmt"])}</p></div></div>')
    return (f'<div class="chart"><p class="chart-title">{e(ch["title"])}</p>'
            + "".join(rows) + "</div>")


def gbar(ch):
    legend = "".join(
        f'<div class="lg"><div class="sw" style="background:{col(se["color"])}"></div>'
        f'<p class="lgt">{e(se["name"])}</p></div>' for se in ch["series"])
    groups = []
    for i, lab in enumerate(ch["labels"]):
        bars = "".join(
            f'<div class="htrack thin"><div class="hbar" style="width:{max(1.0, se["values"][i] / ch["max"] * 80):.1f}%;'
            f'background:{col(se["color"])}"></div><p class="hval">{fmt(se["values"][i], ch["fmt"])}</p></div>'
            for se in ch["series"])
        groups.append(f'<div class="grp"><p class="glab">{e(lab)}</p><div class="gbars">{bars}</div></div>')
    return (f'<div class="chart"><p class="chart-title">{e(ch["title"])}</p>'
            f'<div class="legend">{legend}</div>' + "".join(groups) + "</div>")


FACTORS = [("F1", "Mouth appearance", "Brightness, contrast, sharpness and size of the mouth area."),
           ("F2", "Mouth opening", "How wide the lips open, the range of opening, and how fast the lips move (lip landmarks)."),
           ("F3", "Timing", "Pause before speech, length of speech, pause after speech, seconds per word.")]


def diagram():
    rows = "".join(
        f'<div class="frow"><p class="fchip{" hl" if i == 2 else ""}">{tag}</p>'
        f'<div class="fbody"><p class="fname">{e(name)}</p><p class="fdesc">{e(desc)}</p></div></div>'
        for i, (tag, name, desc) in enumerate(FACTORS))
    return ('<div class="chart"><p class="chart-title">Similarity scorecard: 3 factors</p>' + rows + "</div>")


def videos(s):
    cells = "".join(
        f'<div class="vcell"><img src="{v["still"]}" data-video="{v["clip"]}" alt="{html.escape(v["alt"])}" '
        f'class="vid" style="width:540px;height:358px"><p class="vcap">{e(v["caption"])}</p></div>'
        for v in s["videos"])
    return (f'{bullets(s["bullets"], "bullets vb")}<div class="vrow">{cells}</div>'
            f'<p class="vnote">{e(s["video_note"])}</p>')


def table(head, rows, cls="tbl", widths=None):
    w = widths or [None] * len(head)
    th = "".join(f'<th{f" style=\"width:{x}\"" if x else ""}>{e(h)}</th>' for h, x in zip(head, w))
    body = "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><tr>{th}</tr>{body}</table>'


ICONS = {"method": "Verified", "reuse": "Tool", "next": "Lightbulb"}


def slide_html(s, sid=None, body_override=None, title_override=None):
    sid = sid or s["id"]
    notes = f"<aside>{html.escape(s.get('notes', ''))}</aside>"
    L = s["layout"]
    if L == "title":
        return (f'<section id="{sid}" class="cover">\n'
                f'<h1>{e(s["title"])}</h1>\n'
                f'<p class="cover-sub">{e(s["subtitle"])}</p>\n'
                f'<div class="cover-pts"><p class="cpt">semg1</p><p class="cpt">semg2</p><p class="cpt">semg3</p></div>\n'
                f'{notes}\n</section>\n')
    if title_override:
        s = dict(s, title=title_override)
    body = body_override
    if body is None:
        if L == "cards":
            cards = "".join(
                f'<div class="card"><h3>{e(c["head"])}</h3>'
                + "".join(f'<p class="card-p">{e(line)}</p>' for line in c["body"].split("\n"))
                + "</div>" for c in s["cards"])
            body = f'<p class="lead">{e(s["lead"])}</p><div class="cards">{cards}</div>'
        elif L == "timeline":
            ph = "".join(
                f'<div class="ph"><div class="ph-head"><x-shape kind="ellipse" class="dot d{i}"></x-shape><div class="seg"></div></div>'
                f'<p class="ph-when w{i}">{e(p["when"])}</p>'
                f'<div class="ph-card"><p class="ph-pt">{e(p["patient"])}</p><p class="ph-what">{e(p["what"])}</p></div></div>'
                for i, p in enumerate(s["phases"]))
            body = f'<div class="tl-row">{ph}</div>'
        elif L == "bullets_icon":
            body = (f'<div class="split"><div class="left">{bullets(s["bullets"])}</div>'
                    f'<div class="callout"><x-icon name="{ICONS.get(s["id"], "Star")}" class="c-icon"></x-icon>'
                    f'<p class="c-text">{e(s["callout"])}</p></div></div>')
        elif L == "chart_right":
            res = f'<p class="result">{e(s["result"])}</p>' if s.get("result") else ""
            ch = s["chart"]
            chart = hbar(ch) if ch["type"] == "bar" else gbar(ch) if ch["type"] == "grouped" else diagram()
            body = f'<div class="split cr"><div class="left">{bullets(s["bullets"])}{res}</div>{chart}</div>'
        elif L == "two_col":
            body = ('<div class="twocol">'
                    f'<div class="tc grey"><p class="tc-head">{e(s["left_head"])}</p>{bullets(s["left"])}</div>'
                    f'<div class="tc good"><p class="tc-head">{e(s["right_head"])}</p>{bullets(s["right"])}</div></div>')
        elif L == "table":
            lead = f'<p class="lead sm">{e(s["lead"])}</p>' if s.get("lead") else ""
            why = f'<p class="why">{e(s["why"])}</p>' if s.get("why") else ""
            cls = "tbl sm" if len(s["table"]["head"]) > 2 else "tbl"
            body = lead + table(s["table"]["head"], s["table"]["rows"], cls, widths=s.get("widths", ["58%", "42%"])) + why
        elif L == "video":
            body = videos(s)
        elif L == "scoreboard":
            body = ('<div class="sb">'
                    '<div class="sb-col wide"><p class="sb-head good">Improved: my baseline → my best</p>'
                    + table(["Patient", "Result", "Before → after"], s["wins"], "tbl sm", ["14%", "56%", "30%"]) +
                    '</div><div class="sb-col"><p class="sb-head">Did not help: reason</p>'
                    + table(["Idea", "Reason"], s["nulls"], "tbl sm", ["60%", "40%"]) + "</div></div>")
        elif L == "glossary":
            g = s["glossary"]
            half = (len(g) + 1) // 2
            cols = "".join(
                '<div class="gcol">' + "".join(f'<p class="gl"><b>{e(t)}:</b> {e(d)}</p>' for t, d in part) + "</div>"
                for part in (g[:half], g[half:]))
            body = f'<div class="gloss">{cols}</div>'
    return (f'<section id="{sid}" class="std">\n{header(s)}<div class="body">{body}</div>\n'
            f'{terms(s)}{notes}\n</section>\n')


order = []
files = {}
for s in S:
    if s["layout"] == "sources":
        rows = [[k.split("_")[0], v["source"]] for k, v in N.items() if not k.startswith("_")]
        per = 10
        parts = [rows[i:i + per] for i in range(0, len(rows), per)]
        for j, part in enumerate(parts):
            sid = s["id"] if j == 0 else f'{s["id"]}_{j + 1}'
            t = s["title"] + f" ({j + 1} of {len(parts)})"
            body = table(["Ref", "Source (Torch = /scratch/pa2753)"], part, "tbl src", ["8%", "92%"])
            ss = dict(s, notes=s.get("notes", "") if j == 0 else
                      "This slide continues the list of sources. Each line gives the file that holds the number.")
            files[sid] = slide_html(ss, sid=sid, body_override=body, title_override=t)
            order.append(sid)
        continue
    files[s["id"]] = slide_html(s)
    order.append(s["id"])

for sid, h in files.items():
    (OUT / "slides" / f"{sid}.html").write_text(h)

deck = {
    "v": 5,
    "createdOnFiles": {"v": 1, "at": "2026-12-14T10:50:06Z"},
    "lists": "css",
    "format": {"v": 1, "shared": ["project/deck.css"]},
    "title": "Advanced Project Fall 2026 Presentation",
    "cover": "title",
    "order": order,
    "sections": {
        "s1": {"description": "Goal, patients and timeline.", "start": "title"},
        "s2": {"description": "semg1: synthetic voice and synthetic speech for ASR.", "start": "sep_tts"},
        "s3": {"description": "semg1 and semg2: streaming models and what did not help.", "start": "semg2_win"},
        "s4": {"description": "semg3: lip reading and synthetic video.", "start": "audio_gens"},
        "s5": {"description": "semg3: similarity to real video, December tests, best clips.", "start": "similarity_win"},
        "s6": {"description": "Next steps.", "start": "next"},
        "s7": {"description": "Backup: null results and sources.", "start": "backup_nulls"},
    },
    "faces": {
        "space-grotesk": {"family": "Space Grotesk",
                          "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap"},
        "inter": {"family": "Inter",
                  "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&display=swap"},
    },
    "designSystems": [],
}
(OUT / "deck.json").write_text(json.dumps(deck, ensure_ascii=False, indent=1))
print(len(order), "slides:", ", ".join(order))
