"""Run the real train_lora.main() loop on CPU with a tiny model + synthetic data: normalisation, schedule, resume equivalence."""
import os, sys, json, shutil, types, warnings, time, glob, importlib.util, random, hashlib
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
import torch
torch.set_num_threads(2)
warnings.filterwarnings("ignore")
CODE = "/scratch/pa2753/higgs_ft/scratch_correctness/code"
ROOT = "/scratch/pa2753/higgs_ft/scratch_correctness/ft_root"
os.environ["HIGGS_FT_ROOT"] = ROOT
sys.path.insert(0, CODE)
import higgs_ft_lib as L
from transformers import AutoTokenizer
from transformers.models.higgs_audio_v2 import HiggsAudioV2Config, HiggsAudioV2ForConditionalGeneration

T0 = time.time()
def tick(m): print(f"[{time.time()-T0:5.1f}s] {m}", flush=True)

SNAP = glob.glob("/scratch/pa2753/hf_cache/hub/models--bosonai--higgs-audio-v2-generation-3B-base/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(SNAP)

class StubProc:
    def __init__(self, tok):
        self.tokenizer = tok
        self.audio_token = "<|AUDIO_OUT|>"; self.audio_delay_token = "<|reserved_special_token_6|>"
        self.audio_token_id = tok.convert_tokens_to_ids(self.audio_token)
        self.audio_delay_token_id = tok.convert_tokens_to_ids(self.audio_delay_token)
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return self.tokenizer.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)
    def get_audio_tokens(self, n):
        return self.audio_token * (n - 7) + self.audio_delay_token * 7
proc = StubProc(tok)

# ------------------------------------------------------------------ synthetic data dir
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(f"{ROOT}/data/codes"); os.makedirs(f"{ROOT}/runs")
words = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta", "iota", "kappa", "lambda", "mu", "nu", "xi"]
clips, train, val, test, index = {}, [], [], [], {}
DUR = {}
for i in range(14):
    u = f"utt{i:02d}"
    dur = 1.5 + 0.35 * (i % 5)
    norm = f"say {words[i]} now please"
    clips[u] = {"audio_path": f"/fake/{u}.wav", "transcript": f"Say {words[i]} now please", "norm": norm,
                "duration_sec": dur, "manifest_split": "train"}
    DUR[f"/fake/{u}.wav"] = dur
    T = int(dur * 25)
    g = torch.Generator().manual_seed(100 + i)
    torch.save(torch.randint(0, 1024, (8, T), generator=g).to(torch.int16), f"{ROOT}/data/codes/{u}.pt")
    index[u] = T
    (val if i in (10, 11) else test if i in (12, 13) else train).append(u)
json.dump({"tts_train": train, "tts_val": val, "tts_test": test, "clips": clips, "log": {"split_hash": "synthetic"}},
          open(f"{ROOT}/data/splits.json", "w"))
json.dump(index, open(f"{ROOT}/data/codes_index.json", "w"))
print("train clips", len(train), "val", len(val))

# ------------------------------------------------------------------ monkeypatches
L.load_wave = lambda p: (np.random.RandomState(int(hashlib.md5(p.encode()).hexdigest()[:8], 16)).randn(int(24000 * DUR[p])) * 0.05).astype(np.float32)
def fake_encode(proc_, wave):
    T = -(-len(wave) // 960)
    g = torch.Generator().manual_seed(int(abs(float(wave[:50].sum())) * 1e4) % 2**31)
    with torch.inference_mode():
        return torch.randint(0, 1024, (8, T), generator=g).clone().long()
L.encode_wave = fake_encode
def fake_load_models(device, model_path=None):
    torch.manual_seed(123)
    cfg = HiggsAudioV2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                             num_key_value_heads=2, head_dim=16, codebook_size=1026, vocab_size=128256)
    return proc, HiggsAudioV2ForConditionalGeneration(cfg).eval()
L.load_models = fake_load_models

src = open(f"{CODE}/train_lora.py").read().replace('dev = "cuda:0"', 'dev = "cpu"')
spec = importlib.util.spec_from_loader("train_lora_cpu", loader=None)
tl = importlib.util.module_from_spec(spec)
tl.__file__ = f"{CODE}/train_lora.py"
exec(compile(src, f"{CODE}/train_lora.py", "exec"), tl.__dict__)
tl.ROOT = ROOT; tl.DATA = f"{ROOT}/data"

def run(argv, boom_after_val_calls=None):
    sys.argv = ["train_lora.py"] + argv
    if boom_after_val_calls is not None:
        orig = tl.val_loss
        cnt = {"n": 0}
        def bad(*a, **k):
            cnt["n"] += 1
            if cnt["n"] > boom_after_val_calls:
                raise RuntimeError("SIMULATED TIMEOUT")
            return orig(*a, **k)
        tl.val_loss = bad
    try:
        tl.main()
    except RuntimeError as e:
        print("!!", e)
    finally:
        if boom_after_val_calls is not None:
            tl.val_loss = orig

common = ["--epochs", "3", "--accum", "4", "--dropout", "0", "--r", "4", "--alpha", "8", "--lr", "1e-3", "--seed", "0"]
print("=== FULL run (token weighting)")
run(["--run", "full"] + common)
tick("full done")
print("=== PART run, crash during epoch 2 (before its checkpoint is written)")
run(["--run", "part"] + common, boom_after_val_calls=2)   # val calls: before-training(1), after ep1(2), after ep2(3 -> boom)
print("files after crash:", sorted(os.listdir(f"{ROOT}/runs/part")))
print("=== PART resumed")
run(["--run", "part", "--resume"] + common)
tick("resume done")

from safetensors.torch import load_file
a = load_file(f"{ROOT}/runs/full/epoch_03/adapter_model.safetensors")
b = load_file(f"{ROOT}/runs/part/epoch_03/adapter_model.safetensors")
mx = max(float((a[k] - b[k]).abs().max()) for k in a)
print("adapter keys", len(a), "e.g.", list(a)[:2], "dtype", next(iter(a.values())).dtype)
print("max |full - resumed| over all adapter tensors after epoch 3:", mx)
ma = max(float((load_file(f"{ROOT}/runs/full/epoch_02/adapter_model.safetensors")[k] - load_file(f"{ROOT}/runs/part/epoch_02/adapter_model.safetensors")[k]).abs().max()) for k in a)
print("max |full - resumed| at epoch 2:", ma)
sf = torch.load(f"{ROOT}/runs/full/last.pt"); sp_ = torch.load(f"{ROOT}/runs/part/last.pt")
print("last.pt epoch/step full", sf["epoch"], sf["step"], "part", sp_["epoch"], sp_["step"])
import itertools
d = max(float((sf["opt"]["state"][k]["exp_avg"] - sp_["opt"]["state"][k]["exp_avg"]).abs().max()) for k in sf["opt"]["state"])
print("max |exp_avg full - resumed|:", d)
print("metrics full:\n", open(f"{ROOT}/runs/full/metrics.jsonl").read())
print("metrics part (note duplicated/ordering):\n", open(f"{ROOT}/runs/part/metrics.jsonl").read())
print("config.json (part):", {k: v for k, v in json.load(open(f"{ROOT}/runs/part/config.json")).items() if k in ("resume", "steps_per_epoch", "total_steps", "warmup_steps", "n_train_clips", "n_val_clips")})

# --- resume weight loading result keys
from peft import LoraConfig, get_peft_model, load_peft_weights, set_peft_model_state_dict
_, m = fake_load_models("cpu")
for p in m.parameters(): p.requires_grad_(False)
pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=L.LORA_TARGET_REGEX, bias="none"))
before = [p for p in pm.parameters() if p.requires_grad]
res = set_peft_model_state_dict(pm, load_peft_weights(f"{ROOT}/runs/full/epoch_03"))
after = [p for p in pm.parameters() if p.requires_grad]
print("param objects preserved by set_peft_model_state_dict:", all(x is y for x, y in zip(before, after)))
print("unexpected keys:", len(res.unexpected_keys), "| missing LoRA keys:", [k for k in res.missing_keys if "lora_" in k][:3], "| total missing (base weights):", len(res.missing_keys))
w = [p for n, p in pm.named_parameters() if "lora_B" in n][0]
print("loaded B nonzero:", float(w.abs().max()) > 0)
