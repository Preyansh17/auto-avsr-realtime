#!/bin/bash
# CPU budget: QOS cpu48 caps me at 48 CPUs total, so prosody shards (16 cpu, 2 at a time),
# neural shards (4 cpu, 4 at a time) and merges (2 cpu) fit exactly and nothing starves.
# Chain the v2 evaluation: for each run, a prosody shard array and a neural shard array run
# independently, and each is followed by a merge job that starts only if all its shards
# succeeded. Usage:  submit_all.sh [run-name ...]      (no names = every run in the table)
#                    DRY=1 submit_all.sh ...            (print the sbatch lines only)
set -euo pipefail
V2=/scratch/pa2753/tts_eval/v2

# name | run dir under its root | prosody shards | neural shards | pairs json | root (default: th3482 runs, read-only)
TABLE=$(cat <<'EOF'
patient_base|patient_higgs_whisper_20260702_072656|2|2|pairs_patient_base.json
patient_paperstyle|patient_higgs_whisper_paperstyle_20260702_080650|2|2|
patient_paperstyle_stitch5|patient_higgs_whisper_paperstyle_stitch5_20260709_074502|2|2|
patient_paperstyle_stitch10|patient_higgs_whisper_paperstyle_stitch10_20260709_074502|2|2|
torgo_zeroshot|torgo_higgs_whisper_20260702_021056|8|8|
torgo_stitch5|torgo_higgs_whisper_stitch5_20260709_074502|5|5|
torgo_stitch10_cap75|torgo_higgs_whisper_stitch10_cap75_20260709_104517|4|4|
gen_R1_stitch5_s1|R1_stitch5_s1|2|2|pairs_gen_R1_stitch5_s1.json|/scratch/pa2753/gen_runs
gen_R1b_stitch10_s1|R1b_stitch10_s1|2|2|pairs_gen_R1b_stitch10_s1.json|/scratch/pa2753/gen_runs
gen_R2_median1_s1|R2_median1_s1|2|2|pairs_gen_R2_median1_s1.json|/scratch/pa2753/gen_runs
gen_R3_median5_s1|R3_median5_s1|2|2|pairs_gen_R3_median5_s1.json|/scratch/pa2753/gen_runs
gen_R1_stitch5_s2|R1_stitch5_s2|2|2|pairs_gen_R1_stitch5_s2.json|/scratch/pa2753/gen_runs
gen_R1_stitch5_s3|R1_stitch5_s3|2|2|pairs_gen_R1_stitch5_s3.json|/scratch/pa2753/gen_runs
gen_S_ras_off|S_ras_off|2|2|pairs_gen_S_ras_off.json|/scratch/pa2753/gen_runs
gen_S_temp07|S_temp07|2|2|pairs_gen_S_temp07.json|/scratch/pa2753/gen_runs
gen_S_temp13|S_temp13|2|2|pairs_gen_S_temp13.json|/scratch/pa2753/gen_runs
gen_S_scene|S_scene|2|2|pairs_gen_S_scene.json|/scratch/pa2753/gen_runs
gen_LP_low1_s1|LP_low1_s1|2|2|pairs_gen_LP_low1_s1.json|/scratch/pa2753/gen_runs
gen_LP_low5_s1|LP_low5_s1|2|2|pairs_gen_LP_low5_s1.json|/scratch/pa2753/gen_runs
gen_M_median1_s1|M_median1_s1|1|1|pairs_gen_M_median1_s1.json|/scratch/pa2753/gen_runs
gen_M_median1_s2|M_median1_s2|1|1|pairs_gen_M_median1_s2.json|/scratch/pa2753/gen_runs
gen_M_median1_s3|M_median1_s3|1|1|pairs_gen_M_median1_s3.json|/scratch/pa2753/gen_runs
gen_M_median5_s1|M_median5_s1|1|1|pairs_gen_M_median5_s1.json|/scratch/pa2753/gen_runs
gen_EXP1GT_bingge_stitch5|EXP1GT_bingge_stitch5|1|1|pairs_gen_EXP1GT_bingge_stitch5.json|/scratch/pa2753/gen_runs
gen_EXP1GT_bingge_stitch10|EXP1GT_bingge_stitch10|1|1|pairs_gen_EXP1GT_bingge_stitch10.json|/scratch/pa2753/gen_runs
EOF
)

want=("$@")
submit() {  # submit <sbatch args...>  -> prints job id
  if [ "${DRY:-0}" = 1 ]; then echo "DRYJOB"; echo "sbatch $*" >&2; else sbatch --parsable "$@"; fi
}

while IFS='|' read -r name rundir np nn pairs root; do
  [ -z "$name" ] && continue
  if [ ${#want[@]} -gt 0 ] && [[ ! " ${want[*]} " =~ " $name " ]]; then continue; fi
  exp="ALL,NAME=$name,RUN_DIR=$rundir,PAIRS=$pairs,RUNS_ROOT=${root:-/scratch/th3482/TORGO/runs}"

  if [ "${REMERGE:-0}" = 1 ]; then   # re-run only the merges, prosody first (neural reads its exclusions)
    pm=$(submit --job-name=v2_merge_prosody --export="$exp,KIND=prosody,NSHARDS=$np" "$V2/merge.sbatch")
    nm=$(submit --dependency=afterok:$pm --kill-on-invalid-dep=yes --job-name=v2_merge_neural          --export="$exp,KIND=neural,NSHARDS=$nn" "$V2/merge.sbatch")
    echo "$name  remerge prosody $pm -> neural $nm"; continue
  fi
  p=$(submit --array=0-$((np-1))%2 --export="$exp,NSHARDS=$np" "$V2/prosody_shard.sbatch")
  pm=$(submit --dependency=afterok:$p --kill-on-invalid-dep=yes --job-name=v2_merge_prosody \
       --export="$exp,KIND=prosody,NSHARDS=$np" "$V2/merge.sbatch")
  n=$(submit --array=0-$((nn-1))%4 --export="$exp,NSHARDS=$nn" "$V2/neural_shard.sbatch")
  nm=$(submit --dependency=afterok:$n --kill-on-invalid-dep=yes --job-name=v2_merge_neural \
       --export="$exp,KIND=neural,NSHARDS=$nn" "$V2/merge.sbatch")
  echo "$name  prosody $p -> merge $pm   |   neural $n -> merge $nm"
done <<< "$TABLE"
