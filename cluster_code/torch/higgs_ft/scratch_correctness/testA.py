"""Tiny-model correctness tests for tts_finetune (CPU, tiny randomly-initialised Higgs, real tokenizer only)."""
import os, sys, re, json, time, random, glob, types, warnings
os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch
torch.set_num_threads(2)
warnings.filterwarnings("ignore")
sys.path.insert(0, "/scratch/pa2753/higgs_ft/scratch_correctness/code")
import higgs_ft_lib as L
from transformers import AutoTokenizer
from transformers.models.higgs_audio_v2 import HiggsAudioV2Config, HiggsAudioV2ForConditionalGeneration

T0 = time.time()
def tick(msg):
    print(f"[{time.time()-T0:5.1f}s] {msg}", flush=True)

SNAP = glob.glob("/scratch/pa2753/hf_cache/hub/models--bosonai--higgs-audio-v2-generation-3B-base/snapshots/*")[0]
tok = AutoTokenizer.from_pretrained(SNAP)
tick("tokenizer loaded")


class StubProc:
    """Same surface the lib uses from HiggsAudioV2Processor."""
    def __init__(self, tok):
        self.tokenizer = tok
        self.audio_token = "<|AUDIO_OUT|>"
        self.audio_delay_token = "<|reserved_special_token_6|>"
        self.audio_token_id = tok.convert_tokens_to_ids(self.audio_token)
        self.audio_delay_token_id = tok.convert_tokens_to_ids(self.audio_delay_token)
        self.audio_bos_token_id = tok.convert_tokens_to_ids("<|audio_out_bos|>")
        self.audio_eos_token_id = tok.convert_tokens_to_ids("<|audio_eos|>")

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        return self.tokenizer.apply_chat_template(messages, tokenize=tokenize, add_generation_prompt=add_generation_prompt)

    def get_audio_tokens(self, n):
        return self.audio_token * (n - 7) + self.audio_delay_token * 7


proc = StubProc(tok)
print("ids:", proc.audio_token_id, proc.audio_delay_token_id, proc.audio_bos_token_id, proc.audio_eos_token_id)

def tiny_cfg(layers=28):
    return HiggsAudioV2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
                              num_key_value_heads=2, head_dim=16, codebook_size=1026, vocab_size=128256)

torch.manual_seed(0)
cfg = tiny_cfg(28)
model = HiggsAudioV2ForConditionalGeneration(cfg).eval()
tick(f"tiny model built: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params, "
     f"audio_lm_head {tuple(model.audio_lm_head.weight.shape)}")
for p in model.parameters():
    p.requires_grad_(False)

# ---------------------------------------------------------------- 1. regex vs module names
names = [n for n, _ in model.named_modules()]
matched = [n for n in names if re.fullmatch(L.LORA_TARGET_REGEX, n)]
from collections import Counter
grp = Counter(re.sub(r"layers\.\d+\.", "layers.N.", n) for n in matched)
print("REGEX matched", len(matched), dict(grp))
# negative control: modules that must NOT match
bad = [n for n in names if re.fullmatch(L.LORA_TARGET_REGEX, n) and not isinstance(model.get_submodule(n), torch.nn.Linear)]
print("non-Linear matched:", bad)
# near-miss names: confirm that no other Linear is hit
others = [n for n in names if isinstance(model.get_submodule(n), torch.nn.Linear) and not re.fullmatch(L.LORA_TARGET_REGEX, n)]
print("Linear modules NOT matched:", others)
# full dotted name as seen with PeftModel prefix
print("fullmatch with PeftModel prefix:", bool(re.fullmatch(L.LORA_TARGET_REGEX, "base_model.model.model.layers.3.self_attn.q_proj")))

# ---------------------------------------------------------------- 2. peft injection on bf16 base
from peft import LoraConfig, get_peft_model
import peft
from peft.tuners.lora import Linear as LoraLinear
m_bf = HiggsAudioV2ForConditionalGeneration(cfg).to(torch.bfloat16).eval()
for p in m_bf.parameters():
    p.requires_grad_(False)
pm_bf = get_peft_model(m_bf, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=L.LORA_TARGET_REGEX, bias="none"))
lora_mods = [(n, m) for n, m in pm_bf.named_modules() if isinstance(m, LoraLinear)]
print("peft injected LoRA Linear modules:", len(lora_mods), "e.g.", lora_mods[0][0])
print("lora param dtypes:", sorted({str(p.dtype) for p in pm_bf.parameters() if p.requires_grad}),
      "| base dtype:", next(m_bf.parameters()).dtype)
print("trainable (tiny dims):", sum(p.numel() for p in pm_bf.parameters() if p.requires_grad))
print("any non-lora trainable:", [n for n, p in pm_bf.named_parameters() if p.requires_grad and "lora_" not in n][:3])
print("peft_config base_model_name_or_path:", pm_bf.peft_config["default"].base_model_name_or_path)
tick("peft bf16 injected")

# ---------------------------------------------------------------- 3. example builder (real tokenizer + chat template)
def fake_codes(T, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 1024, (8, T), generator=g)

ref_c, tgt_c = fake_codes(40, 1), fake_codes(30, 2)
with torch.inference_mode():       # emulate encode_wave(): codes created under inference_mode
    ref_c_inf = ref_c.clone().long()
print("ref codes is_inference:", ref_c_inf.is_inference())
ex = L.build_example(proc, "Do you have the case schedule Do you know about that", ref_c_inf,
                     "Do you know about the case", tgt_c, eos_labels=True)
ids = ex["input_ids"][0]
print("seq len", ids.shape[0], "frames", ex["audio_input_ids"].shape, "n_ref_frames", ex["n_ref_frames"])
apos = ((ids == proc.audio_token_id) | (ids == proc.audio_delay_token_id)).nonzero().flatten()
first_tgt = int(apos[ex["n_ref_frames"]])
print("token before first target audio pos:", repr(tok.decode(ids[first_tgt - 1 : first_tgt])), "| 6 tokens before:", repr(tok.decode(ids[first_tgt - 6 : first_tgt])))
last_tgt = int(apos[-1])
print("tokens after last target audio pos:", repr(tok.decode(ids[last_tgt + 1 :])))
print("head:", repr(tok.decode(ids[:12])))
# inference prompt prefix == training prefix up to and including audio_out_bos before target
msgs_inf = [{"role": "system", "content": L.SYSTEM},
            {"role": "user", "content": L.normalize_for_higgs("Do you have the case schedule Do you know about that")},
            {"role": "assistant", "content": [{"type": "audio"}]},
            {"role": "user", "content": L.normalize_for_higgs("Do you know about the case")}]
p_inf = proc.apply_chat_template(msgs_inf, tokenize=False, add_generation_prompt=True)
sizes = iter([ex["n_ref_frames"]])
txt_inf = re.sub(re.escape(proc.audio_token), lambda _: proc.get_audio_tokens(next(sizes)), p_inf)
ids_inf = tok(txt_inf, return_tensors="pt")["input_ids"][0]
print("inference prompt len", ids_inf.shape[0], "| training prefix equal to inference prompt:",
      bool(torch.equal(ids_inf, ids[: ids_inf.shape[0]])), "| train frame0 at pos", first_tgt, "== len(inference prompt) :", ids_inf.shape[0])

# labels: layout
lp = ex["labels_pos"]
nlab = int((lp[1:] != L.IGNORE).sum())
print("labelled entries", nlab, "expected (T+9)*8 - bos(1+..)", "target frames", tgt_c.shape[1] + 9)
fr = ex["audio_input_ids"][0][ex["n_ref_frames"]:]
print("first 10 target frames:\n", fr[:10].tolist())
print("labels first 10 target frames:\n", ex["audio_labels"][0][ex["n_ref_frames"]:][:10].tolist())
print("last 10 target frames labels:\n", ex["audio_labels"][0][-10:].tolist())

# ---------------------------------------------------------------- 4. fwd+bwd, grads reach every LoRA group; HF loss parity
def grads_by_group(pm):
    out = {}
    for n, p in pm.named_parameters():
        if not p.requires_grad or "lora_" not in n:
            continue
        g = re.sub(r".*layers\.\d+\.", "", n)
        g = re.sub(r"\.default", "", g)
        ab = "B" if "lora_B" in n else "A"
        key = g.replace(".lora_A.weight", "").replace(".lora_B.weight", "") + f" [{ab}]"
        out.setdefault(key, []).append(0.0 if p.grad is None else float(p.grad.abs().max()))
    return {k: (len(v), min(v), max(v)) for k, v in sorted(out.items())}

def run_fwd_bwd(pm, ex, dtype_note):
    pm.train()
    s, c = L.example_ce(pm, ex, "cpu")
    loss = s.sum() / c.sum()
    loss.backward()
    return s, c, loss

# fp32 tiny model, LoRA fp32
m32 = HiggsAudioV2ForConditionalGeneration(cfg).eval()
for p in m32.parameters():
    p.requires_grad_(False)
pm32 = get_peft_model(m32, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=L.LORA_TARGET_REGEX, bias="none"))
s, c, loss = run_fwd_bwd(pm32, ex, "fp32")
print("fp32 fwd+bwd OK loss", float(loss))
print("GRAD at init (B=0 => A grads should be exactly 0):")
for k, v in grads_by_group(pm32).items():
    print("  ", k, v)
tick("fp32 fwd+bwd at init done")
# perturb B so A also gets gradients
pm32.zero_grad(set_to_none=True)
with torch.no_grad():
    for n, p in pm32.named_parameters():
        if "lora_B" in n:
            p.normal_(0, 0.02)
s, c, loss = run_fwd_bwd(pm32, ex, "fp32")
print("GRAD after perturbing B:")
for k, v in grads_by_group(pm32).items():
    print("  ", k, v)
# HF loss parity (eos masked to match processor convention)
pm32.eval()
exm = L.build_example(proc, "Do you have the case schedule Do you know about that", ref_c, "Do you know about the case", tgt_c, eos_labels=False)
with torch.no_grad():
    hf = pm32(**{k: exm[k] for k in L.MODEL_KEYS}, audio_labels=exm["audio_labels"]).loss
    s2, c2 = L.example_ce(pm32, exm, "cpu")
print("HF loss", float(hf), "| mine sum of per-codebook means", float((s2 / c2.clamp(min=1)).sum()), "| per-token CE", float(s2.sum() / c2.sum()))
# n_labelled vs c.sum
import importlib.util
sys.path.insert(0, "/scratch/pa2753/higgs_ft/scratch_correctness/code")
spec = importlib.util.spec_from_file_location("train_lora_mod", "/scratch/pa2753/higgs_ft/scratch_correctness/code/train_lora.py")
tl = importlib.util.module_from_spec(spec); spec.loader.exec_module(tl)
for e in (ex, exm):
    s_, c_ = L.example_ce(pm32, e, "cpu")
    print("n_labelled", tl.n_labelled(e), "== c.sum()", int(c_.sum()))
tick("grad tests done")

# ---------------------------------------------------------------- 5. bf16 base + fp32 LoRA fwd+bwd
pm_bf.train()
s, c = L.example_ce(pm_bf, ex, "cpu")
(s.sum() / c.sum()).backward()
print("bf16 base fwd+bwd OK; loss", float(s.sum() / c.sum()), "| B grads dtype", next(p.grad.dtype for n, p in pm_bf.named_parameters() if "lora_B" in n and p.grad is not None))
print("bf16 grads reaching: ", {k: v for k, v in grads_by_group(pm_bf).items() if "[B]" in k})
tick("bf16 done")

# ---------------------------------------------------------------- 6. accumulation normalisation vs reference gradient
def flat_grad(pm):
    return torch.cat([p.grad.flatten() for p in pm.parameters() if p.requires_grad and p.grad is not None])

group = [L.build_example(proc, "ref one two", fake_codes(20, 3), "target alpha", fake_codes(10, 4)),
         L.build_example(proc, "ref three four five six", fake_codes(35, 5), "target beta gamma delta", fake_codes(25, 6)),
         L.build_example(proc, "ref seven", fake_codes(12, 7), "target eps", fake_codes(7, 8))]
pm32.eval()
pm32.zero_grad(set_to_none=True)
n_group = sum(tl.n_labelled(e) for e in group)
for e in group:                          # train_lora.py token mode
    s_, c_ = L.example_ce(pm32, e, "cpu")
    (s_.sum() / n_group).backward()
g_tok = flat_grad(pm32).clone()
pm32.zero_grad(set_to_none=True)
tot = 0
for e in group:                          # reference: one big mean over every labelled token in the group
    s_, c_ = L.example_ce(pm32, e, "cpu")
    tot = tot + s_.sum()
(tot / sum(int(L.example_ce(pm32, e, "cpu")[1].sum()) for e in group)).backward()
g_ref = flat_grad(pm32).clone()
print("token mode: max|g_script - g_ref|", float((g_tok - g_ref).abs().max()), " ref max", float(g_ref.abs().max()))
pm32.zero_grad(set_to_none=True)
for e in group:                          # clip mode
    s_, c_ = L.example_ce(pm32, e, "cpu")
    ((s_.sum() / c_.sum()) / len(group)).backward()
g_clip = flat_grad(pm32).clone()
pm32.zero_grad(set_to_none=True)
loss_ref = sum((L.example_ce(pm32, e, "cpu")[0].sum() / L.example_ce(pm32, e, "cpu")[1].sum()) for e in group) / len(group)
loss_ref.backward()
print("clip mode: max|g_script - g_ref|", float((g_clip - flat_grad(pm32)).abs().max()))
tick("normalisation done")

# ---------------------------------------------------------------- 7. cosine / warmup arithmetic
total, warm, peak = 540, 27, 1e-4
lrs = [L.cosine_lr(s, total, warm, peak) for s in range(total)]
print("lr[0]", lrs[0], "lr[warm-1]", lrs[warm - 1], "lr[warm]", lrs[warm], "lr[last]", lrs[-1], "min", min(lrs), "monotone after warmup:", all(lrs[i] >= lrs[i + 1] for i in range(warm, total - 1)))
print("steps_per_epoch for 283 clips, accum 8:", -(-283 // 8), "-> total", -(-283 // 8) * 15, "warmup", max(1, int(0.05 * (-(-283 // 8) * 15))))
