import sys, glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for f in sys.argv[1:]:
    ea = EventAccumulator(f, size_guidance={"scalars": 0}); ea.Reload()
    tags = ea.Tags()["scalars"]
    print("##", f.split("/")[-4], f.split("/")[-2], [t for t in tags if "lr" in t.lower() or "learning" in t.lower()])
    for t in tags:
        if "learning" in t.lower() or t.startswith("lr"):
            s = ea.Scalars(t)
            idx = [0, 1, 2, 5, 10, 20, len(s)//2, len(s)-1]
            print(t, len(s), " ".join(f"step{s[i].step}:{s[i].value:.3g}" for i in idx if i < len(s)))
