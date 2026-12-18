set -e
cd /scratch/pa2753/f1
T=/scratch/pa2753/f1/work/rebuild_check/script_test
S=$T/rebuild_v4e_v4j.sh
COMMON="ROOT=/scratch/pa2753/f1,ASSETS=$T/assets,A1_OOF=/scratch/pa2753/f1/bundle/a1_oof_predictions_v2.csv,A1_HO=/scratch/pa2753/f1/bundle/v3_bundle/a1_v3_refine2/holdout.parquet,A1_TEST=/scratch/pa2753/f1/preds/sub/sub_v4c_drive_refine.csv"
J1=$(sbatch --parsable -A torch_pr_60_general -p cs -c 16 --mem 96G -t 1:00:00 -J f1b_rc_script_main -o $T/main_%j.out --export=ALL,$COMMON,OUT=$T/out,ALIGN_ROOT=/scratch/pa2753/f1/preds,EXPECT_ORIG=1 --wrap "bash $S")
J2=$(sbatch --parsable -A torch_pr_60_general -p cs -c 16 --mem 40G -t 1:00:00 -J f1b_rc_script_align -o $T/align_%j.out --export=ALL,$COMMON,OUT=$T/out,ALIGN_ROOT=$T/align,STEPS=align_task,SEG=2,TASK=8,THUMBS=/scratch/pa2753/f1/work/thumbs_u8 --wrap "bash $S")
J3=$(sbatch --parsable -A torch_pr_60_general -p cs -c 4 --mem 8G -t 0:30:00 -J f1b_rc_script_thumbs -o $T/thumbs_%j.out --export=ALL,$COMMON,OUT=$T/out,THUMBS=$T/thumbs,STEPS="thumbs_shard",THUMB_SHARDS=25680,SHARD=100 --wrap "bash $S; THUMB_SHARDS=25680 SHARD=20000 STEPS=thumbs_shard bash $S")
echo $J1 $J2 $J3
