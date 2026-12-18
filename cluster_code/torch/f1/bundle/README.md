# Track-B bundle (unseen circuits), 2026-12-01

Repo code: github.com/somadisingh/f1slam (src/). Track ids: src/submission.py TRACKS (23, NFC).

| file | what | produced by |
|---|---|---|
| a1_features_unseen_and_sim.npz | per-frame MegaLoc PCA-512 features at 5 fps for the 3,332 flagged test clips + all train clips of the 6 simulation circuits (with telemetry fraction per train frame) | src/a1_embed.py, src/a1_pca.py |
| openset_test.csv | per test clip: med_top1 (median top-1 kNN similarity to train), unseen flag (threshold 0.49) | src/openset.py |
| unseen_groups.csv | flagged test clips -> fragment id (place-recognition components; 19 fragments) | src/unseen_cluster.py |
| sim_groups_0/1.csv | same grouping for simulation triples (hungarian/singapore/british; japanese/canadian/bahrain) | src/unseen_cluster.py |
| geo_res.pkl | dict clip_id -> {circuit: {ll, fs, fe, f6}} geometry-HMM result per candidate circuit (test: dutch/miami/são_paulo; sim: its triple) | src/geo_match.py |
| geo_test_assigned.csv | final fragment->circuit assignment + predictions for the flagged test clips (in LB 0.87327 submission) | src/geo_assign.py |
| geo_test_refined.csv | same after 2 rounds of pseudo-label kNN self-refinement (sim +0.03; not yet submitted) | src/pseudo_refine.py |
| flow_train_shard_0.npz | Farneback flow-grid features (9x16 cells x (dx,dy) = 288, fp16) every 0.2 s for 2,000 train clips (100/circuit); keys clip_ids, split, offsets, t (s), F | src/flow_feats.py |
| flow_geo_shard_0.npz | same for the 3,332 flagged test clips + all clips of the 6 simulation circuits | src/flow_feats.py |

Yaw-rate regressor: HistGradientBoosting on F -> (heading(t+0.1)-heading(t-0.1))/0.2, leave-circuits-out corr 0.855 (src/motion_reg.py).
Simulated unseen score (fragment-level, 2 triples): 0.693 / 0.693; LB v2 implies ~0.58 on the real unseen circuits.
