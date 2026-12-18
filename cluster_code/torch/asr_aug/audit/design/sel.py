import sys,glob,os
sys.path.insert(0,"/scratch/pa2753/asr_aug/code")
import report as R
for f in sorted(glob.glob("/scratch/pa2753/experiments/whisper_asr/whisper_largev3_specaug_splitv1_merged_wdwarmup_seed*/sel_*_hyps.tsv")):
    d=R.load(f); print(f.split("/")[-2][-5:], os.path.basename(f), "WER %.2f" % (100*R.wer(d.values())), "n", len(d))
