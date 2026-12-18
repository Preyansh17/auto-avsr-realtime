import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for d in sys.argv[1:]:
    for f in sorted(glob.glob(d + "/lightning_logs/version_*/events.out.tfevents.*")):
        ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
        tags = ea.Tags()["scalars"]
        ep = {e.step: e.value for e in ea.Scalars("epoch")} if "epoch" in tags else {}
        vw = [(e.step, e.value) for e in ea.Scalars("val_wer")] if "val_wer" in tags else []
        print("##", f.split("/")[-3], f.split("/")[-2], "n_val=", len(vw))
        print(" ".join(f"e{int(ep.get(s, -1))}:{v:.4f}" for s, v in vw))
