import faulthandler; faulthandler.dump_traceback_later(170, exit=True)
import os, sys, re, time, glob, warnings, copy, shutil, hashlib
os.environ["OMP_NUM_THREADS"] = "2"
import torch
torch.set_num_threads(2)
warnings.filterwarnings("ignore")
CODE = "/scratch/pa2753/higgs_ft/scratch_correctness/code"
sys.path.insert(0, CODE)
import higgs_ft_lib as L
import gen_ft
from transformers import AutoTokenizer
from transformers.models.higgs_audio_v2 import HiggsAudioV2Config, HiggsAudioV2ForConditionalGeneration
from peft import LoraConfig, get_peft_model, PeftModel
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

def build_base():
    torch.manual_seed(77)
    cfg = HiggsAudioV2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, codebook_size=1026, vocab_size=128256)
    m = HiggsAudioV2ForConditionalGeneration(cfg).to(torch.bfloat16).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

D = "/scratch/pa2753/higgs_ft/scratch_correctness/adapters"
shutil.rmtree(D, ignore_errors=True)
def make_adapter(name, seed, zero=False):
    m = build_base()
    pm = get_peft_model(m, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=L.LORA_TARGET_REGEX, bias="none"))
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if "lora_B" in n and not zero:
                p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    pm.save_pretrained(f"{D}/{name}")
    return f"{D}/{name}"
a0 = make_adapter("zero", 0, zero=True)
a1 = make_adapter("a1", 1)
a2 = make_adapter("a2", 2)
print("saved adapter files:", sorted(os.listdir(a1)))

# inference inputs: reference audio + target text, same layout as Client.generate
def mk_inputs():
    g = torch.Generator().manual_seed(9)
    ref_codes = torch.randint(0, 1024, (8, 40), generator=g)
    ref_f = L.build_delay_pattern(ref_codes)
    msgs = [{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": "ref text here."},
            {"role": "assistant", "content": [{"type": "audio"}]}, {"role": "user", "content": "target text here."}]
    p = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    sizes = iter([ref_f.shape[0]])
    txt = re.sub(re.escape(proc.audio_token), lambda _: proc.get_audio_tokens(next(sizes)), p)
    enc = tok(txt, return_tensors="pt")
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "audio_input_ids": ref_f[None],
            "audio_input_ids_mask": torch.ones(1, ref_f.shape[0], dtype=torch.bool)}

OUT = {}
def stub_run_unit(client, unit):
    torch.manual_seed(1234)
    inputs = mk_inputs()
    gc = copy.deepcopy(client.model.generation_config)
    gc.do_sample = True; gc.temperature = 1.0; gc.top_k = 50; gc.top_p = 0.95; gc.max_new_tokens = 14
    gc.ras_win_len = 7; gc.ras_win_max_num_repeat = 2
    with torch.inference_mode():
        out = client.model.generate(**inputs, generation_config=gc)
    OUT.setdefault(unit["name"], []).append(out.clone())
    return 1, 0
gen_ft.run_unit = stub_run_unit

client = gen_ft.FTClient.__new__(gen_ft.FTClient)
client.model = build_base(); client.base = client.model; client.peft = None; client.loaded = set()
units = [("none1", "none"), ("a1_first", a1), ("a2", a2), ("none2", "none"), ("a1_second", a1), ("zero", a0), ("none3", "none"), ("none4", None)]
for name, ad in units:
    u = {"name": name, "adapter": ad}
    if ad is None:
        u = {"name": name}
    client.run(u)
    print(f"ran {name:10s} adapter={str(ad)[-12:]:12s} model type={type(client.model).__name__:20s} out shape={tuple(OUT[name][0].shape)}", flush=True)
eq = lambda x, y: bool(torch.equal(OUT[x][0], OUT[y][0]))
print("none1 (plain model, pre-peft) == none2 (peft present, adapters disabled):", eq("none1", "none2"))
print("none1 == none3:", eq("none1", "none3"), "| none1 == none4 (adapter key absent):", eq("none1", "none4"))
print("a1_first == a1_second (adapter re-activation):", eq("a1_first", "a1_second"))
print("a1 == none (adapter really changes output):", eq("a1_first", "none1"))
print("a1 == a2 (switching really switches):", eq("a1_first", "a2"))
print("zero-B adapter == none (epoch-0 adapter is a no-op):", eq("zero", "none1"))
print("PeftModel defines generate itself:", "generate" in PeftModel.__dict__, "| type(peft).generate is base generate:", getattr(client.peft, "generate").__func__ is type(client.base).generate)
print("adapters loaded:", sorted(client.loaded), "| active:", client.peft.active_adapters, "| peft_config keys:", sorted(client.peft.peft_config))
# is adapter 'a1' really the same weights as saved (compare one LoRA B)
nm = "a" + hashlib.sha1(a1.encode()).hexdigest()[:8]
from safetensors.torch import load_file
sd = load_file(f"{a1}/adapter_model.safetensors")
k = [x for x in sd if "layers.0.self_attn.q_proj.lora_B" in x][0]
live = dict(client.peft.named_parameters())[k.replace("lora_B.weight", f"lora_B.{nm}.weight")]
print("loaded adapter weight == saved:", bool(torch.equal(live.float(), sd[k].float())), "| dtype", live.dtype, "| requires_grad", live.requires_grad)
print("adapter name:", nm)
