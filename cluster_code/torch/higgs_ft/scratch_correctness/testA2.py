import faulthandler; faulthandler.dump_traceback_later(80, exit=True)
import os, sys, re, time, glob, warnings, importlib.util, random, json, math
os.environ["OMP_NUM_THREADS"] = "2"
import torch
torch.set_num_threads(2)
warnings.filterwarnings("ignore")
CODE = "/scratch/pa2753/higgs_ft/scratch_correctness/code"
sys.path.insert(0, CODE)
import higgs_ft_lib as L
from transformers import AutoTokenizer
from transformers.models.higgs_audio_v2 import HiggsAudioV2Config, HiggsAudioV2ForConditionalGeneration
from peft import LoraConfig, get_peft_model
T0 = time.time()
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
spec = importlib.util.spec_from_file_location("train_lora_mod", f"{CODE}/train_lora.py")
tl = importlib.util.module_from_spec(spec); spec.loader.exec_module(tl)

def codes(T, s):
    return torch.randint(0, 1024, (8, T), generator=torch.Generator().manual_seed(s))

torch.manual_seed(5)
cfg = HiggsAudioV2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, codebook_size=1026, vocab_size=128256)
m = HiggsAudioV2ForConditionalGeneration(cfg).eval()
for p in m.parameters(): p.requires_grad_(False)
pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=L.LORA_TARGET_REGEX, bias="none"))
with torch.no_grad():
    for n, p in pm.named_parameters():
        if "lora_B" in n: p.normal_(0, 0.02)
pm.eval()
group = [L.build_example(proc, "ref one two", codes(20, 3), "target alpha", codes(10, 4)),
         L.build_example(proc, "ref three four five six", codes(35, 5), "target beta gamma delta", codes(25, 6)),
         L.build_example(proc, "ref seven", codes(12, 7), "target eps", codes(7, 8))]
params = [p for p in pm.parameters() if p.requires_grad]
def flat(): return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in params])
print("[%.1fs] built" % (time.time() - T0), flush=True)

# --- token mode, exactly the train_lora.py formula
pm.zero_grad(set_to_none=True)
n_group = sum(tl.n_labelled(e) for e in group)
sc = []
for e in group:
    s, c = L.example_ce(pm, e, "cpu")
    sc.append((float(s.sum()), int(c.sum())))
    (s.sum() / n_group).backward()
g_tok = flat().clone()
# reference gradient of true token-mean over the group
pm.zero_grad(set_to_none=True)
tot = 0
for e in group:
    tot = tot + L.example_ce(pm, e, "cpu")[0].sum()
(tot / sum(c for _, c in sc)).backward()
g_ref = flat().clone()
print("token: n_group", n_group, "sum counts", sum(c for _, c in sc), "| max|g_script-g_ref|", float((g_tok - g_ref).abs().max()), "ref max", float(g_ref.abs().max()))

# --- clip mode
pm.zero_grad(set_to_none=True)
for e in group:
    s, c = L.example_ce(pm, e, "cpu")
    ((s.sum() / c.sum()) / len(group)).backward()
g_clip = flat().clone()
pm.zero_grad(set_to_none=True)
loss = sum(L.example_ce(pm, e, "cpu")[0].sum() / L.example_ce(pm, e, "cpu")[1].sum() for e in group) / len(group)
loss.backward()
print("clip: max|g_script-g_ref|", float((g_clip - flat()).abs().max()), "| token vs clip grad cosine", float(torch.nn.functional.cosine_similarity(g_tok, g_clip, dim=0)))
print("per-clip token counts", [c for _, c in sc], "-> clip weight per token: ", [round(1 / (c * len(group)), 6) for _, c in sc], "vs token mode", round(1 / n_group, 6))

# --- dead LoRA params (zero gradient) by layer
pm.zero_grad(set_to_none=True)
for e in group:
    s, c = L.example_ce(pm, e, "cpu")
    (s.sum() / n_group).backward()
dead = []
for n, p in pm.named_parameters():
    if p.requires_grad and "lora_B" in n and (p.grad is None or float(p.grad.abs().max()) == 0.0):
        dead.append(re.sub(r"base_model.model.model.|lora_B.default.weight", "", n))
print("LoRA B params with identically-zero grad (4-layer tiny):", dead)

# --- clip_grad_norm_ edge: nothing has grad
pm.zero_grad(set_to_none=True)
print("clip_grad_norm_ with no grads ->", float(torch.nn.utils.clip_grad_norm_(params, 1.0)))
opt = torch.optim.AdamW(params, lr=1e-3)
opt.step()
print("AdamW.step with no grads OK")

# --- Data.example None path with tiny MAX_SEQ_LEN
class FakePool:
    clips = {}
    def sample(self, rng, target, k=None, max_k=5):
        return torch.zeros(24000).numpy(), "x y z", ["a"]
d = tl.Data.__new__(tl.Data)
d.pool = FakePool(); d.proc = proc; d.clips = {"t": {"transcript": "hello there"}}
d._codes = {"t": codes(10, 1)}
L.encode_wave = lambda p, w: codes(30, 9)
L.MAX_SEQ_LEN = 50
print("Data.example with impossible MAX_SEQ_LEN ->", d.example(random.Random(0), "t", True))
L.MAX_SEQ_LEN = 1900
print("Data.example normal ->", type(d.example(random.Random(0), "t", True)).__name__)

# --- group formed when examples are None
print("empty group n_group =", sum(tl.n_labelled(e) for e in []), "; loss loop skipped; step still increments")
print("[%.1fs] done" % (time.time() - T0))
