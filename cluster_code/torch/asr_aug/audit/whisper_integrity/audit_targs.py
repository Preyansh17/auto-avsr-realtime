"""Diff saved Seq2SeqTrainingArguments (best/training_args.bin) of every run against R seed1."""
import warnings

import torch

warnings.filterwarnings("ignore")
BASE = "/scratch/pa2753/asr_aug/runs"
ARMS = ["R", "S", "M0.5", "M1", "M2", "M4", "A0.5", "B0.5", "D0.5"]
IGN = {"output_dir", "logging_dir", "run_name", "seed", "data_seed", "_n_gpu", "local_rank", "distributed_state",
       "deepspeed_plugin", "__cached__setup_devices"}


def load(p):
    a = torch.load(p, weights_only=False, map_location="cpu")
    return {k: v for k, v in vars(a).items()}


ref = load(f"{BASE}/whisper_R_seed1/best/training_args.bin")
keys = sorted(k for k in ref if k not in IGN)
print("ref key fields:", {k: ref[k] for k in ["learning_rate", "warmup_steps", "weight_decay", "num_train_epochs",
                                               "per_device_train_batch_size", "gradient_accumulation_steps", "bf16",
                                               "eval_strategy", "save_strategy", "metric_for_best_model",
                                               "greater_is_better", "load_best_model_at_end", "save_total_limit",
                                               "generation_max_length", "generation_num_beams", "lr_scheduler_type",
                                               "max_steps", "seed", "data_seed", "dataloader_num_workers", "optim",
                                               "gradient_checkpointing", "gradient_checkpointing_kwargs"] if k in ref})
for arm in ARMS:
    for s in (1, 2, 3):
        d = load(f"{BASE}/whisper_{arm}_seed{s}/best/training_args.bin")
        diffs = {k: (ref.get(k), d.get(k)) for k in set(keys) | (set(d) - IGN) if str(ref.get(k)) != str(d.get(k))}
        print(f"{arm} s{s}: seed={d['seed']} data_seed={d['data_seed']} out={d['output_dir']} diffs={diffs}")
