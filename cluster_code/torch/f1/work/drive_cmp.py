import pandas as pd
for v in ["ho","wide","ref15","ref30"]:
    d=pd.concat([pd.read_parquet(f"preds/drive_{v}/sim_per_drive_{i}.parquet") for i in (0,1)])
    ok=d.ok.astype(bool)
    print(f"{v:6s} n={len(d)} score {d.score.mean():.4f} s_start {d.s_start.mean():.4f} s_span {d.s_span.mean():.4f} s_path {d.s_path.mean():.4f} e_start med {d.e_start[ok].median():.1f} e_span med {d.e_span[ok].median():.1f}")
