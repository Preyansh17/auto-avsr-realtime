import csv

outliers = [
    "MY NAME IS HOUARN HE ANSWERED",
    "IT SEEMS TO BE A BAIT THE DEVIL LAYS TO MAKE MEN LOSE T",
    "AND MY FATHER THOUGH HE WOULD TRY",
    "THE MOST PEACEFUL AND LOVELY THING HE HAD EVER SEEN",
    "A CONDITION MORE ABJECT THAN THAT",
    "LET ME ASK YOU WHY YOU DECEIVED ME HOW HAVE I DECEIVED",
    "WITH A TRIUMPHANT SMILE OF SELF SATISFACTION THE GENERA",
    "THE WING WAS BLEEDING A LITTLE OH DEAR WHATEVER SHALL I",
]

pb = {r["transcript"][:40]: r for r in
      csv.DictReader(open("/scratch/pa2753/pb_eval/out/patient_syn_dartp/items_scored.csv"))
      if r["severity"] == "patient_stitch10"}
hub = {r["transcript"][:40]: r for r in
       csv.DictReader(open("/scratch/pa2753/tts_eval/out_v2/patient_paperstyle_stitch10/neural_per_utterance.csv"))
       if r["group"] == "synthetic"}

for stub in outliers:
    key = stub[:40]
    p, h = pb.get(key), hub.get(key)
    if not p or not h:
        print(f"MISSING match for: {stub[:40]}")
        continue
    print(f"\n--- {stub[:55]}")
    print(f"  ArtP={float(p['artp']):.3f}  DArtP={float(p['dartp']):.3f}")
    print(f"  HuBERT WER={float(h['wer']):.2f}  ins={h['n_ins']} del={h['n_del']} sub={h['n_sub']} ref_len={h['n_ref']}")
    print(f"  HuBERT heard: {h['hypothesis'][:80]}")
