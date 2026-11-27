"""PLAN 7.22 X: conversational text corpus for generation (frozen before any generation).
Sources (downloaded 2026-11-26 with Preyansh's OK, a22/x/raw, sha256 in prep.json):
  SBCSAE   Santa Barbara Corpus of Spoken American English, 60 TRN transcripts (CC BY-ND 3.0 US; used internally as
           generation prompts only, nothing redistributed). Face-to-face conversation, Du Bois transcription.
  TM1      Taskmaster-1 woz-dialogs.json (CC BY 4.0), USER turns only (the spoken side), everyday tasks.
Cleaning: SBCSAE intonation units are joined per speaker turn and split into sentences at terminal units ('.' or '?');
a sentence is DROPPED if it holds an unintelligible (X), uncertain (#), truncated unit (--) or cut-off word (word-), else
markup is stripped ((H), (Hx), ((...)), <VOX ...>, @ laughter, [ ] overlaps, = lengthening, % glottal, ~ pseudonym mark,
.. / ... pauses). TM1 turns are split at . ? !; integers <= 999,999, h:mm times, N% and $N are written as words, any
other digit form drops the sentence. Both: words = norm() (lowercase a-z and apostrophe, as t2m2 phonemize.norm), 3-12
words, disfluency-only words (uh, um, hm, mhm, ...) and immediate word repeats removed first, sentences with
non-ASCII letters or a single-letter word other than a / i (spelled names, cut-offs) dropped, exact duplicates removed.
Leak rule (A18, unchanged): drop a sentence whose lowercased or normalised text equals any transcript in any patient role
file, V0 T / val, or the pool. No test word, n-gram or topic list is used anywhere.
Selection (fixed in PLAN 7.22.2 / E rule = random natural sample): 2,500 per source by random.Random(20261227), then the
5,000 interleaved by random.Random(20261228) so any prefix (X[:532], X[:1200]) is a random ~50/50 subset.
Output a22/x/x5000.jsonl {xid, src, text, words} + prep.json. CPU, plain python."""
import glob, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); X = SV / "a22/x"; RAW = X / "raw"; TH = "/scratch/th3482/Dysarthric_ASR/data/patients"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
norm = lambda t: re.sub(r"[^a-z' ]", " ", t.lower()).split()
FILL = {"uh", "um", "uhm", "hm", "hmm", "mhm", "mm", "uh-huh", "huh", "er", "erm", "ah", "eh"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num(n % 100))
    return num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + num(n % 1000))


def words_out(t):
    if re.search(r"[^\x00-\x7f]", t): return None  # accented / non-ASCII letters would be mangled by norm()
    ws = [w for w in norm(t) if w not in FILL and w.strip("'")]
    ws = [w for i, w in enumerate(ws) if i == 0 or w != ws[i - 1]]  # repeated-word disfluency (and and and -> and)
    if any(len(w) == 1 and w not in ("a", "i") for w in ws) or "hx" in ws: return None  # spelled-out names, truncation stubs
    return ws if 3 <= len(ws) <= 12 else None


# ---- SBCSAE
DROP_SB = re.compile(r"(?<![A-Za-z])X+(?![a-z])|#|--|\w-(\s|$|[\]\)>])|[^\x00-\x7f]")
def clean_sb(t):
    t = re.sub(r"\(\([^)]*\)\)", " ", t)            # ((COMMENT))
    t = re.sub(r"\([A-Za-z]+\)", " ", t)            # (H) (Hx) (TSK)
    t = re.sub(r"<[A-Z@%]+|[A-Z@%]+>", " ", t)      # <VOX ... VOX>, <@ ... @>
    t = re.sub(r"@+\w*", " ", t)                    # laughter pulses
    t = re.sub(r"\[\d?|\d?\]", "", t)               # overlap brackets (can sit inside a word: ama[zing)
    t = re.sub(r"[=%~]", "", t); t = re.sub(r"\.{2,}", " ", t)
    return t


sb, sb_units, sb_drop = [], 0, Counter()
for f in sorted((RAW / "sbcsae/TRN").glob("SBC*.trn")):
    spk, buf = None, []
    lines = f.read_text(encoding="latin-1").splitlines()
    def flush():
        global buf
        if buf: sb.append((f.stem, " ".join(buf)))
        buf = []
    for l in lines:
        m = re.match(r"^\s*[\d.]+\s+[\d.]+\s*(?:([A-Z~#*>][A-Z0-9_~#* ]{0,29}):)?\s*(.*)$", l)
        if not m: continue
        s, u = m.group(1), m.group(2).strip(); sb_units += 1
        if s and s.strip() and s.strip() != spk:
            flush(); spk = s.strip()
        buf.append(u)
        if re.search(r"[.?]\s*$", re.sub(r"\.{2,}", "", u)):  # terminal intonation unit ends the sentence
            flush()
    flush()
SB = []
for conv, t in sb:
    if DROP_SB.search(t): sb_drop["marker"] += 1; continue
    ws = words_out(clean_sb(t))
    if ws is None: sb_drop["length"] += 1; continue
    SB.append((conv, " ".join(ws)))

# ---- Taskmaster-1 (USER turns)
def numfix(t):
    t = re.sub(r"\$(\d+)(?:\.00)?", lambda m: m.group(1) + " dollars", t)
    t = re.sub(r"(\d+)\s?%", lambda m: m.group(1) + " percent", t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: num(int(m.group(1))) + ("" if m.group(2) == "00" else " " + ("oh " + ONES[int(m.group(2))] if m.group(2).startswith("0") else num(int(m.group(2))))), t)
    t = re.sub(r"\b(\d{1,3}(?:,\d{3})+|\d{1,6})\b", lambda m: num(int(m.group(1).replace(",", ""))), t)
    return None if re.search(r"\d", t) else t


tm, tm_drop = [], Counter()
for d in json.load(open(RAW / "taskmaster1/woz-dialogs.json")):
    for u in d["utterances"]:
        if u["speaker"] != "USER": continue
        for s in re.split(r"(?<=[.?!])\s+", u["text"].strip()):
            s2 = numfix(s)
            if s2 is None: tm_drop["digits"] += 1; continue
            ws = words_out(s2)
            if ws is None: tm_drop["length"] += 1; continue
            tm.append((d["conversation_id"], " ".join(ws)))

# ---- leak rule + dedupe
txt = lambda r: [r.get(k) for k in ("raw_sentence", "transcript", "norm", "text") if isinstance(r.get(k), str)]
block = set()
for f in glob.glob(f"{TH}/splits/*/roles/*.jsonl") + [f"{SV}/v0/split/roles/v0_T.jsonl", f"{SV}/v0/split/roles/v0_val.jsonl", f"{SV}/t2m2/pool/pool.jsonl"]:
    try: rs = jl(f)
    except Exception as e: print("skip", f, e); continue
    for r in rs:
        for t in txt(r): block |= {t.strip().lower(), " ".join(norm(t))}
seen, pools, leak = set(), {"SBCSAE": [], "TM1": []}, Counter()
for src, L in (("SBCSAE", SB), ("TM1", tm)):
    for cid, t in L:
        if t in seen: continue
        seen.add(t)
        if t in block: leak[src] += 1; continue
        pools[src].append((cid, t))
pick = []
for src in ("SBCSAE", "TM1"):
    P = sorted(pools[src], key=lambda x: x[1])
    pick += [(src, cid, t) for cid, t in random.Random(20261227).sample(P, 2500)]
random.Random(20261228).shuffle(pick)
rows = [dict(xid=f"x{i:04d}", src=s, conv=c, text=t, words=len(t.split())) for i, (s, c, t) in enumerate(pick)]
X.mkdir(parents=True, exist_ok=True)
body = "".join(json.dumps(r) + "\n" for r in rows); (X / "x5000.jsonl").write_text(body)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
prep = dict(n=len(rows), sha256=hashlib.sha256(body.encode()).hexdigest(),
            raw_sha256={"SBCorpus.zip": sha(RAW / "sbcsae/SBCorpus.zip"), "woz-dialogs.json": sha(RAW / "taskmaster1/woz-dialogs.json")},
            sbcsae=dict(intonation_units=sb_units, sentences=len(sb), dropped=dict(sb_drop), kept=len(SB), unique_after_leak=len(pools["SBCSAE"])),
            tm1=dict(sentences_kept=len(tm), dropped=dict(tm_drop), unique_after_leak=len(pools["TM1"])), leak_removed=dict(leak),
            words=dict(Counter(r["words"] for r in rows)), types=len({w for r in rows for w in r["text"].split()}),
            prefix_src={k: dict(Counter(r["src"] for r in rows[:k])) for k in (532, 1200)},
            licences={"SBCSAE": "CC BY-ND 3.0 US (internal use as generation prompts; not redistributed)", "TM1": "CC BY 4.0"})
(X / "prep.json").write_text(json.dumps(prep, indent=1) + "\n"); print(json.dumps(prep, indent=1))
if "--show" in sys.argv:  # public-corpus text only (no patient data)
    for src in ("SBCSAE", "TM1"):
        print(src, *[r["text"] for r in rows if r["src"] == src][:12], sep="\n  ")
