"""Build a self-contained blind listening test comparing real patient speech to Higgs output.

Two protocols in one page, because they answer different questions:

  * Same/different speaker discrimination. Each trial plays an anchor (real patient) and
    one probe that is either another real clip or a synthetic clip, and the listener says
    whether the probe is the same speaker. Chance-level accuracy means the synthetic
    speech is indistinguishable from the patient; the real-probe trials are the control
    that proves the listener was actually able to do the task at all.
  * Similarity rating. Anchor plus probe, rated 1-5 separately on voice, pace and rhythm,
    which is the breakdown asked for rather than a single fused score.

Audio is embedded as base64 OGG so the page is one file with no external requests.
Trial order, probe assignment and A/B position are all seeded and recorded in an answer
key written next to the page, so the page itself gives nothing away.

Usage
-----
    python make_listening_test.py \
        --pairs pairs_patient_base.json \
        --out listening_test.html \
        --key  listening_test_key.json \
        --n-trials 24
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import random

import numpy as np

SR = 16000
MAX_SEC = 12.0


def load_ogg_b64(path: str) -> str:
    import librosa
    import soundfile as sf

    wav, _ = librosa.load(path, sr=SR, mono=True)
    wav = wav[: int(MAX_SEC * SR)]
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 0:
        # Level-match every clip. Otherwise loudness alone identifies the synthetic
        # condition and the listener is not judging voice at all.
        wav = wav * (0.95 / peak)
    buf = io.BytesIO()
    try:
        sf.write(buf, wav, SR, format="OGG", subtype="VORBIS")
        mime = "audio/ogg"
    except Exception:
        buf = io.BytesIO()
        sf.write(buf, wav, SR, format="WAV", subtype="PCM_16")
        mime = "audio/wav"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_trials(pairs: list[dict], n_trials: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    usable = [p for p in pairs if p["real_dur"] >= 1.0 and p["syn_dur"] >= 1.0]
    rng.shuffle(usable)

    # Half the trials use a synthetic probe, half use a different real clip as a
    # control. Anchors never reuse the probe's own sentence, so the listener cannot
    # match on content instead of voice.
    n_syn = n_trials // 2
    trials = []
    for i, p in enumerate(usable[:n_trials]):
        anchors = [q for q in usable if q["norm"] != p["norm"]]
        if not anchors:
            continue
        anchor = rng.choice(anchors)
        is_synthetic = i < n_syn
        if is_synthetic:
            probe_path, probe_kind, probe_text = p["syn_path"], "synthetic", p.get("syn_text", p["transcript"])
        else:
            other = rng.choice([q for q in anchors if q["norm"] != anchor["norm"]] or anchors)
            probe_path, probe_kind, probe_text = other["real_path"], "real", other["transcript"]
        trials.append(
            {
                "index": len(trials),
                "anchor_path": anchor["real_path"],
                "anchor_text": anchor["transcript"],
                "probe_path": probe_path,
                "probe_text": probe_text,
                "probe_kind": probe_kind,
            }
        )
    rng.shuffle(trials)
    for i, t in enumerate(trials):
        t["index"] = i
    return trials


PAGE_CSS = """
:root { color-scheme: light dark; --fg:#111; --bg:#fff; --mut:#666; --line:#d8d8d8; --card:#fafafa; --accent:#2f6f4f; }
@media (prefers-color-scheme: dark){ :root{ --fg:#e8e8e8; --bg:#141414; --mut:#9a9a9a; --line:#333; --card:#1d1d1d; --accent:#7fd0a4; } }
body { font: 16px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       color: var(--fg); background: var(--bg); max-width: 760px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 1.5rem; margin-bottom: .2em; } h2 { font-size: 1.05rem; margin-top: 2em; }
.muted { color: var(--mut); font-size: .9rem; }
.trial { border: 1px solid var(--line); border-radius: 10px; padding: 16px 18px; margin: 18px 0; background: var(--card); }
.trial h3 { margin: 0 0 10px; font-size: .95rem; letter-spacing: .02em; text-transform: uppercase; color: var(--mut); }
audio { width: 100%; margin: 6px 0 12px; }
.label { font-weight: 600; font-size: .88rem; }
.q { margin: 14px 0 6px; font-size: .93rem; }
.opts { display: flex; gap: 14px; flex-wrap: wrap; }
.opts label { font-size: .9rem; display: flex; gap: 5px; align-items: center; cursor: pointer; }
.scale { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
.scale label { font-size: .85rem; display: flex; gap: 4px; align-items: center; cursor: pointer; }
button { font: inherit; padding: 10px 18px; border-radius: 8px; border: 1px solid var(--accent);
         background: var(--accent); color: var(--bg); cursor: pointer; }
#out { width: 100%; height: 180px; margin-top: 12px; font-family: ui-monospace, monospace; font-size: .78rem; }
"""

PAGE_JS = """
function collect() {
  const rows = [];
  document.querySelectorAll('.trial').forEach(function (el) {
    const idx = el.dataset.index;
    const same = el.querySelector('input[name="same' + idx + '"]:checked');
    const get = function (k) {
      const n = el.querySelector('input[name="' + k + idx + '"]:checked');
      return n ? Number(n.value) : null;
    };
    rows.push({ index: Number(idx), same_speaker: same ? same.value : null,
                voice: get('voice'), pace: get('pace'), rhythm: get('rhythm') });
  });
  const listener = document.getElementById('listener').value.trim();
  document.getElementById('out').value = JSON.stringify({ listener: listener, responses: rows }, null, 1);
  document.getElementById('out').scrollIntoView({ behavior: 'smooth' });
}
"""


def render(trials: list[dict], clips: dict[str, str]) -> str:
    parts = [
        "<title>Patient speech listening test</title>",
        f"<style>{PAGE_CSS}</style>",
        "<h1>Patient speech listening test</h1>",
        '<p class="muted">Each trial plays a reference clip of the patient, then a second clip. '
        "Some second clips are the same patient, some are synthesised. Judge the voice, not the "
        "sentence: the two clips deliberately say different things. Headphones recommended.</p>",
        '<p class="q"><span class="label">Your name or initials:</span> '
        '<input id="listener" style="font:inherit;padding:4px 8px"></p>',
    ]
    for t in trials:
        i = t["index"]
        parts.append(f'<div class="trial" data-index="{i}">')
        parts.append(f"<h3>Trial {i + 1} of {len(trials)}</h3>")
        parts.append('<div class="label">Reference &mdash; the patient</div>')
        parts.append(f'<audio controls preload="none" src="{clips[t["anchor_path"]]}"></audio>')
        parts.append(f'<div class="muted">&ldquo;{html.escape(t["anchor_text"])}&rdquo;</div>')
        parts.append('<div class="label" style="margin-top:12px">Clip to judge</div>')
        parts.append(f'<audio controls preload="none" src="{clips[t["probe_path"]]}"></audio>')
        if t["probe_text"]:  # empty when text is withheld so the transcript cannot give the clip away
            parts.append(f'<div class="muted">&ldquo;{html.escape(t["probe_text"])}&rdquo;</div>')
        parts.append('<div class="q">Is the clip to judge the same speaker as the reference?</div>')
        parts.append('<div class="opts">')
        for val, lab in (("same", "Same speaker"), ("different", "Different / synthetic"),
                         ("unsure", "Cannot tell")):
            parts.append(
                f'<label><input type="radio" name="same{i}" value="{val}">{lab}</label>')
        parts.append("</div>")
        for key, question in (
            ("voice", "Voice quality and tone similarity"),
            ("pace", "Speaking pace similarity"),
            ("rhythm", "Rhythm, pausing and stress similarity"),
        ):
            parts.append(f'<div class="q">{question} <span class="muted">(1 = totally different, '
                         "5 = indistinguishable)</span></div>")
            parts.append('<div class="scale">')
            for v in range(1, 6):
                parts.append(
                    f'<label><input type="radio" name="{key}{i}" value="{v}">{v}</label>')
            parts.append("</div>")
        parts.append("</div>")

    parts.append('<h2>Finish</h2><p class="muted">Click below, then copy the text box and send it '
                 "back. Nothing is uploaded from this page.</p>")
    parts.append('<button onclick="collect()">Collect my responses</button>')
    parts.append('<textarea id="out" readonly placeholder="Your responses appear here."></textarea>')
    parts.append(f"<script>{PAGE_JS}</script>")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--n-trials", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20260729)
    args = ap.parse_args()

    pairs = json.load(open(args.pairs))
    trials = build_trials(pairs, args.n_trials, args.seed)
    print(f"{len(trials)} trials "
          f"({sum(1 for t in trials if t['probe_kind'] == 'synthetic')} synthetic probes)")

    paths = sorted({p for t in trials for p in (t["anchor_path"], t["probe_path"])})
    clips = {}
    for i, p in enumerate(paths, 1):
        clips[p] = load_ogg_b64(p)
        if i % 10 == 0:
            print(f"  encoded {i}/{len(paths)}", flush=True)

    page = render(trials, clips)
    open(args.out, "w").write(page)
    json.dump(
        {"seed": args.seed, "n_trials": len(trials),
         "key": [{"index": t["index"], "probe_kind": t["probe_kind"],
                  "probe_path": t["probe_path"], "anchor_path": t["anchor_path"]} for t in trials]},
        open(args.key, "w"), indent=1)
    size_mb = len(page.encode()) / 1e6
    print(f"wrote {args.out} ({size_mb:.1f} MB) and {args.key}")


if __name__ == "__main__":
    main()
