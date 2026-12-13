"""PLAN 7.31.5 P5: conversational-text pool from Preyansh's resource mix, checked for overlap with all patient material.
Sources (Torch ext/text, md5 in ext/text/md5.txt; downloaded 2026-12-09 with Preyansh's OK):
  SWB    Switchboard-1 MS98 word-alignment transcripts (OpenSLR SLR5), one utterance per line, conversation = swNNNN
  TURK   TurkAAC dialogues (turk-dialogues-filtered.txt; Vertanen), every turn, conversation = dialogue id
  ENRON  Enron mobile email sentences (mobile_orig.txt; Vertanen), conversation = sentence id prefix (one per message where known)
  MTS    MTS-Dialog doctor-patient dialogues (all 4 CSVs), every turn, conversation = file + ID
  (CallHome: not available, LDC licence.)
Mix (Preyansh's list, CallHome removed, renormalised): SWB 46, TURK 10, ENRON 10, MTS 5 -> 64.8 / 14.1 / 14.1 / 7.0 %; N = 3,800 (the
7.24.4 stage B size). Cleaning = 7.22 X (a22/x_prep.py): numbers to words else drop, norm() a-z + apostrophe, fillers and immediate
repeats removed, 3-12 words, no single letters but a / i, no non-ASCII; SWB: drop an utterance with a partial word (th[e]- / -[th]at)
or [unintelligible]-style tokens; [noise] / [laughter] / [silence] tokens removed.
Overlap rules (frozen in 7.31.5), removal only:
  (a) exact: lowercased or normalised text equals any transcript in any patient role file (th3482 splits, every role), v0 T / val, the
      t2m2 pool, a22 X x5000 (the existing synthetic text pool) or the B70 benchmark;
  (b) shares any 5-gram with a TEST-SIDE sentence (role files whose name has test / home / val / oov, + B70);
  (c) token Jaccard >= 0.8 with any test-side sentence (checked on the picked candidates, drawn in random order until each quota fills).
  At most 3 sentences per conversation; dedupe within the pool. No test word / n-gram / topic list is used to choose sentences.
Output a31/p5/p5_3800.jsonl {pid, src, conv, text, words} + a31/p5/prep.json (counts per source and rule; public-corpus examples only).
CPU, plain python. usage: p_prep.py"""
import csv, glob, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path

SV = Path("/scratch/pa2753/synvid"); T = SV / "ext/text"; OUT = SV / "a31/p5"; OUT.mkdir(parents=True, exist_ok=True)
TH = "/scratch/th3482/Dysarthric_ASR/data/patients"
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
norm = lambda t: re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " ")).split()
FILL = {"uh", "um", "uhm", "hm", "hmm", "mhm", "mm", "uh-huh", "huh", "er", "erm", "ah", "eh"}
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
N, SHARE = 3800, {"SWB": 46, "TURK": 10, "ENRON": 10, "MTS": 5}
csv.field_size_limit(10 ** 8)


def num(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000: return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num(n % 100))
    return num(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + num(n % 1000))


def numfix(t):
    t = re.sub(r"\$(\d+)(?:\.00)?", lambda m: m.group(1) + " dollars", t)
    t = re.sub(r"(\d+)\s?%", lambda m: m.group(1) + " percent", t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: num(int(m.group(1))) + ("" if m.group(2) == "00" else " " + ("oh " + ONES[int(m.group(2))] if m.group(2).startswith("0") else num(int(m.group(2))))), t)
    t = re.sub(r"\b(\d{1,3}(?:,\d{3})+|\d{1,6})\b", lambda m: num(int(m.group(1).replace(",", ""))), t)
    return None if re.search(r"\d", t) else t


def words_out(t):
    if t is None or re.search(r"[^\x00-\x7f]", t): return None
    ws = [w for w in norm(t) if w not in FILL and w.strip("'")]
    ws = [w for i, w in enumerate(ws) if i == 0 or w != ws[i - 1]]
    if any(len(w) == 1 and w not in ("a", "i") for w in ws): return None
    return ws if 3 <= len(ws) <= 12 else None


sents = lambda t: [s for s in re.split(r"(?<=[.?!])\s+", t.strip()) if s.strip()]
cand, drop = defaultdict(list), Counter()


def add(src, conv, s):
    ws = words_out(numfix(s))
    if ws is None: drop[f"{src}:clean"] += 1; return
    cand[src].append((conv, " ".join(ws)))


# SWB: "uttid start end words"
for f in sorted(glob.glob(f"{T}/switchboard/x/**/*-trans.text", recursive=True)):
    for l in open(f, encoding="latin-1"):
        p = l.split(None, 3)
        if len(p) < 4: continue
        conv = p[0][:6]; u = p[3].strip()
        if re.search(r"\w\[|\]\w|\w-(\s|$)|(^|\s)-\w|\[unintelligible|<", u): drop["SWB:partial"] += 1; continue
        add("SWB", conv, re.sub(r"\[[^\]]*\]", " ", u).replace("_1", ""))
# TURK: id \t turn1..turn6 (some rows merged with runs of spaces)
for l in list(open(f"{T}/turkaac/x/turk/turk-dialogues-filtered.txt", encoding="utf-8", errors="replace"))[1:]:
    p = l.rstrip("\n").split("\t"); cid = p[0].strip()
    for turn in p[1:]:
        for part in re.split(r"\s{3,}", turn.strip()):
            for s in sents(part): add("TURK", cid, s)
# ENRON mobile: lines, last tab field is the text
for l in open(f"{T}/enronmobile/x/enronmobile/mobile_orig.txt", encoding="utf-8", errors="replace"):
    p = l.rstrip("\n").split("\t"); txt = p[-1]; cid = p[0].split("_")[0] if len(p) > 1 else f"e{len(cand['ENRON'])}"
    for s in sents(txt): add("ENRON", cid, s)
# MTS-Dialog: dialogue column, "Doctor: ..." / "Patient: ..." lines
for f in sorted(glob.glob(f"{T}/mtsdialog/*.csv")):
    for r in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
        for line in (r.get("dialogue") or "").split("\n"):
            line = re.sub(r"^\s*[A-Za-z_ ]{2,20}:\s*", "", line)
            for s in sents(line): add("MTS", f"{Path(f).stem}:{r.get('ID')}", s)

# ---- overlap sources
txt = lambda r: [r.get(k) for k in ("raw_sentence", "transcript", "norm", "text") if isinstance(r.get(k), str)]
block, test_side, roles = set(), set(), 0
files = glob.glob(f"{TH}/splits/*/roles/*.jsonl") + [f"{SV}/v0/split/roles/v0_T.jsonl", f"{SV}/v0/split/roles/v0_val.jsonl", f"{SV}/t2m2/pool/pool.jsonl"]
B70 = [f"{SV}/t2m2/g4/real_a/rows.jsonl", f"{SV}/a24/conf/g4/real_a/rows.jsonl"]
for f in files + B70:
    try: rs = jl(f)
    except Exception as e: print("skip", f, e); continue
    roles += 1; tside = f in B70 or re.search(r"test|home|val|oov", Path(f).stem, re.I)
    for r in rs:
        for t in txt(r):
            n = " ".join(norm(t)); block |= {t.strip().lower(), n}
            if tside and n: test_side.add(n)
for r in jl(SV / "a22/x/x5000.jsonl"): block.add(r["text"])
grams = lambda ws, k=5: {" ".join(ws[i:i + k]) for i in range(len(ws) - k + 1)}
test_grams = set().union(*(grams(t.split()) for t in test_side))
test_sets = [set(t.split()) for t in test_side]; by_tok = defaultdict(list)
for i, s in enumerate(test_sets):
    for w in s: by_tok[w].append(i)


def jacc_hit(ws):
    s = set(ws); seen = set()
    for w in s:
        for i in by_tok.get(w, ()):
            if i in seen: continue
            seen.add(i); t = test_sets[i]
            if len(s & t) / len(s | t) >= 0.8: return True
    return False


rep = dict(n_target=N, share_listed=SHARE, roles_read=roles, test_side_sentences=len(test_side), sources={})
quota = {k: round(N * v / sum(SHARE.values())) for k, v in SHARE.items()}; quota["SWB"] += N - sum(quota.values())
seen_txt, rows = set(), []
for src in ("SWB", "TURK", "ENRON", "MTS"):
    C = cand[src]; c = Counter(); per_conv = Counter(); ok = []
    uniq = []
    for conv, t in C:
        if t in seen_txt: c["dup"] += 1; continue
        seen_txt.add(t); uniq.append((conv, t))
    rng = random.Random(20261209); order = sorted(uniq, key=lambda x: (x[1], x[0])); rng.shuffle(order)
    for conv, t in order:
        ws = t.split()
        if t in block: c["a_exact"] += 1; continue
        if grams(ws) & test_grams: c["b_5gram"] += 1; continue
        if len(ok) >= quota[src]: continue
        if per_conv[conv] >= 3: c["conv_cap"] += 1; continue
        if jacc_hit(ws): c["c_jaccard"] += 1; continue
        per_conv[conv] += 1; ok.append((src, conv, t))
    rep["sources"][src] = dict(candidates=len(C), unique=len(uniq), quota=quota[src], picked=len(ok), removed=dict(c),
                               cleaning_drops={k.split(":")[1]: v for k, v in drop.items() if k.startswith(src + ":")},
                               examples=[t for _, _, t in ok[:5]])
    rows += ok
random.Random(20261210).shuffle(rows)
out = [dict(pid=f"p{i:04d}", src=s, conv=c, text=t, words=len(t.split())) for i, (s, c, t) in enumerate(rows)]
(OUT / "p5_3800.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out))
rep.update(n=len(out), words=dict(sorted(Counter(r["words"] for r in out).items())), types=len({w for r in out for w in r["text"].split()}),
           src_share={k: round(v / len(out), 3) for k, v in Counter(r["src"] for r in out).items()})
(OUT / "prep.json").write_text(json.dumps(rep, indent=1) + "\n"); print(json.dumps(rep, indent=1))
if any(v["picked"] < v["quota"] for v in rep["sources"].values()): print("P5 NOTE: a source fell short of its quota"); sys.exit(0)
