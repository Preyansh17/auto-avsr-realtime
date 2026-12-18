import sys, glob, os, re, json
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run = sys.argv[1]
out = {}
for ev in sorted(glob.glob(os.path.join(run, "lightning_logs", "version_*", "events.out*"))):
    ea = EventAccumulator(ev, size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]
    ep = {e.step: e.value for e in ea.Scalars("epoch")} if "epoch" in tags else {}
    for e in ea.Scalars("val_wer"):
        epoch = ep.get(e.step)
        if epoch is None:
            # nearest epoch scalar at or before step
            ks = [k for k in ep if k <= e.step]
            epoch = ep[max(ks)] if ks else None
        out[int(epoch)] = (round(e.value, 4), e.step, os.path.basename(os.path.dirname(ev)))
for k in sorted(out):
    print(k, *out[k])
