import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run = sys.argv[1]
spe = None
rows = {}
for d in sorted(glob.glob(os.path.join(run, "lightning_logs", "version_*"))):
    for f in sorted(glob.glob(os.path.join(d, "events.out.tfevents.*"))):
        ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
        tags = ea.Tags()["scalars"]
        if "val_wer" not in tags: continue
        vw = {e.step: e.value for e in ea.Scalars("val_wer")}
        ep = {}
        if "epoch" in tags:
            for e in ea.Scalars("epoch"): ep.setdefault(e.step, e.value)
        for s, v in vw.items():
            rows[s] = (v, ep.get(s), os.path.basename(d))
steps = sorted(rows)
print("n_val", len(steps), "first steps", steps[:3])
for s in steps:
    v, e, d = rows[s]
    print(s, e, round(v, 4), d)
