# sourced by pool_replace.sh / pool_tick.sh (PLAN 8.3.6)
SV=/scratch/pa2753/synvid; A=$SV/a24; P=$SV/a32/pool; X=$P/x; L=$P/launch_log.txt; ST=$P/gen_ids.txt; CH=$P/chain_ids.txt
export POOL_NCH=4  # PLAN 8.3.9 LV-400: chunks c00-c03 per fold (x5000 order < 400); 12 = full 8.3
CACC=torch_pr_39_tandon_advanced; TL=6:00:00;  # 6 h: ~2 h per chunk on H200, ~3.5 h on A100; TIMEOUT is resubmitted (resumes)
 PRE="--comment=preemption=yes;requeue=true"; RES="--gres=gpu:1 --cpus-per-task=16 --mem=160G"
LORA="--lora $A/s8/train_iphone/checkpoints/step_02000/weights.safetensors 1.0"
# (account constraint) options; A100 allowed except after a chunk failed on a bad node (then h100|h200 only)
# "np:<account>" = non-preemptible (2026-12-14 02:40: preemptible estimates all ~21:15 while np tandon_priority h100|h200 ~10:09; Preyansh "whatever is faster")
OPTS_ALL="torch_pr_60_general,a100|h100|h200 torch_pr_39_general,a100|h100|h200 torch_pr_60_tandon_priority,h100|h200 torch_pr_60_tandon_advanced,a100|h100|h200 np:torch_pr_60_tandon_priority,h100|h200 np:torch_pr_60_tandon_advanced,h100|h200"
OPTS_H="torch_pr_60_general,h100|h200 torch_pr_60_tandon_priority,h100|h200 torch_pr_39_general,h100|h200 torch_pr_60_tandon_advanced,h100|h200 np:torch_pr_60_tandon_priority,h100|h200 np:torch_pr_60_tandon_advanced,h100|h200"
af() { case $1 in np:*) echo "--account=${1#np:}";; *) echo "--account=$1 $PRE";; esac; }  # account flags (+ preemption unless np:)
est() { sbatch --test-only $(af $1) --constraint="$2" --requeue $RES --time=$TL --wrap=true 2>&1 | grep -o "start at [0-9T:-]*" | cut -c10-; }
pick() { local best="" bt=9999 o a c e; for o in $1; do a=${o%%,*}; c=${o#*,}; e=$(est $a "$c"); [ -n "$e" ] && [[ "$e" < "$bt" ]] && { bt=$e; best="$a $c"; }; done; echo "${best:-torch_pr_60_general h100|h200} $bt"; }
subgen() {  # f c account constraint -> job id
  local f=$1 c=$2 acc=$3 con=$4
  env A21_ITEMS=$X/items_F${f}_$c A21_G=$X/gen_F${f}_$c SEED=1 NOSCORE=1 PIPE=one "A21_PROMPT_PREFIX=semg3person " "A21_AUTO_DUR=1 10" \
      "LTX_EXTRA=$LORA" sbatch --parsable --job-name=a32p_g_F${f}_$c $(af $acc) --constraint="$con" --requeue --time=$TL \
      --output=$SV/a32/logs/%x_%j.out --export=ALL $A/code/gate.sbatch
}
