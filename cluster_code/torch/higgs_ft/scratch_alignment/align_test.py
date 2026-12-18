"""Alignment tests for tts_finetune/higgs_ft_lib.py on a TINY random Higgs model + real tokenizer (CPU, login-node safe).

Run: PYTHONPATH=/scratch/pa2753/higgs_site python align_test.py
"""
import copy, glob, io, json, math, os, random, sys, time, traceback, types
import numpy as np
import torch

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import higgs_ft_lib as L  # the LOCAL file under review, copied here verbatim

T0 = time.time()
RES = {}


def section(name):
    def deco(fn):
        def run(*a, **k):
            print(f"\n===== {name} =====", flush=True)
            try:
                out = fn(*a, **k)
                RES[name] = out
            except Exception:
                RES[name] = {"EXC": traceback.format_exc()}
                print(RES[name]["EXC"], flush=True)
            print(f"[{time.time()-T0:.0f}s]", flush=True)
            return RES[name]
        return run
    return deco


# ---------------------------------------------------------------- setup: real tokenizer + fake audio codec + tiny model
SNAP = glob.glob("/scratch/pa2753/hf_cache/hub/models--bosonai--higgs-audio-v2-generation-3B-base/snapshots/*")[0]
from transformers import AutoTokenizer
from transformers.audio_utils import AudioInput  # noqa
from transformers.models.dac import DacFeatureExtractor
from transformers.models.higgs_audio_v2 import HiggsAudioV2Config, HiggsAudioV2ForConditionalGeneration, HiggsAudioV2Processor
from transformers.models.higgs_audio_v2_tokenizer import HiggsAudioV2TokenizerConfig, HiggsAudioV2TokenizerModel

tok = AutoTokenizer.from_pretrained(SNAP)
pc = json.load(open(f"{SNAP}/processor_config.json"))
fe = DacFeatureExtractor(**{k: v for k, v in pc["feature_extractor"].items() if k != "feature_extractor_type"})
chat_template = open(f"{SNAP}/chat_template.jinja").read()
TOKSNAP = glob.glob("/scratch/pa2753/hf_cache/hub/models--bosonai--higgs-audio-v2-tokenizer/snapshots/*")[0]
atok_cfg = HiggsAudioV2TokenizerConfig.from_pretrained(TOKSNAP)  # REAL config (cheap, no weights): gives the real num_quantizers


class FakeCodec(HiggsAudioV2TokenizerModel):
    """Stands in for the 769 MB audio codec: deterministic codes from the waveform, records what encode() receives."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.config = atok_cfg
        self.calls = []
        self._p = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return torch.device("cpu")

    def encode(self, input_values=None, **kw):
        x = input_values
        self.calls.append({"shape": tuple(x.shape), "dtype": str(x.dtype), "extra_keys": sorted(kw)})
        n = x.shape[-1]
        T = (n + 959) // 960
        pad = torch.nn.functional.pad(x.reshape(-1).float(), (0, T * 960 - n)).reshape(T, 960)
        feat = (pad.abs().mean(-1) * 1e5).long()  # (T,)
        codes = torch.stack([(feat * (c + 3) + 17 * c + torch.arange(T) * (c + 1)) % 1024 for c in range(atok_cfg.num_quantizers)], 0)
        return types.SimpleNamespace(audio_codes=codes[None])


codec = FakeCodec()
proc = HiggsAudioV2Processor(fe, tok, codec, chat_template=chat_template)
print("num_quantizers (real tokenizer config):", atok_cfg.num_quantizers, "| processor ids:",
      proc.audio_token_id, proc.audio_bos_token_id, proc.audio_eos_token_id, proc.audio_delay_token_id)

cfg = HiggsAudioV2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=16, codebook_size=1026)
assert (cfg.audio_token_id, cfg.audio_bos_token_id, cfg.audio_delay_token_id) == \
    (proc.audio_token_id, proc.audio_bos_token_id, proc.audio_delay_token_id), "config/tokenizer id mismatch"


def make_model(seed=0):
    torch.manual_seed(seed)
    m = HiggsAudioV2ForConditionalGeneration(cfg)
    for n, p in m.named_parameters():
        if p.dim() >= 2:
            torch.nn.init.normal_(p, 0, 0.35 if "embed_tokens" not in n else 0.5)
    m.eval()
    return m


model = make_model()
rng = np.random.RandomState(0)
SR = 24000
ref_wave = (rng.randn(int(2.0 * SR)) * 0.1).astype(np.float32)
tgt_wave = (rng.randn(int(1.5 * SR)) * 0.1).astype(np.float32)
REF_TEXT, TGT_TEXT = "the quick brown fox", "she sells sea shells"
ref_codes, tgt_codes = L.encode_wave(proc, ref_wave), L.encode_wave(proc, tgt_wave)
print("codes", tuple(ref_codes.shape), tuple(tgt_codes.shape), "| fake codec saw:", codec.calls[0])


def ex_default(eos=True):
    return L.build_example(proc, REF_TEXT, ref_codes, TGT_TEXT, tgt_codes, eos_labels=eos)


def bos_pos(ex):
    ids = ex["input_ids"][0]
    return int((ids == proc.audio_bos_token_id).nonzero()[-1])


# ---------------------------------------------------------------- (T5) tokenizer / prompt prefix
@section("T5_tokenizer_and_prefix")
def t5():
    out = {}
    msgs_gen = [{"role": "system", "content": L.SYSTEM},
                {"role": "user", "content": L.normalize_for_higgs(REF_TEXT)},
                {"role": "assistant", "content": [{"type": "audio"}]},
                {"role": "user", "content": L.normalize_for_higgs(TGT_TEXT)}]
    gen_prompt = proc.apply_chat_template(msgs_gen, tokenize=False, add_generation_prompt=True)
    print("gen prompt tail:", repr(gen_prompt[-140:]))
    full = ex_default()
    ids = full["input_ids"][0]
    # inference path, exactly as Client.generate does
    gi = proc(text=gen_prompt, audio=[ref_wave], sampling_rate=SR, return_tensors="pt")
    gids = gi["input_ids"][0]
    pb = bos_pos(full)
    out["bos_ids_at_start"] = ids[:3].tolist()
    out["n_begin_of_text"] = int((ids == tok.bos_token_id).sum())
    out["train_prefix_equals_gen_prompt_ids"] = bool(torch.equal(ids[: pb + 1], gids))
    out["gen_len"], out["train_prefix_len"] = int(gids.shape[0]), pb + 1
    out["ref_frames_equal"] = bool(torch.equal(full["audio_input_ids"][0, : full["n_ref_frames"]], gi["audio_input_ids"][0]))
    # kwargs the processor really uses for text and audio
    ok = proc._merge_kwargs(type(proc).__mro__[0].__init__.__globals__["HiggsAudioV2ProcessorKwargs"],
                            tokenizer_init_kwargs=proc.tokenizer.init_kwargs, return_tensors="pt", sampling_rate=SR)
    out["processor_text_kwargs"] = ok["text_kwargs"]
    out["processor_audio_kwargs"] = ok["audio_kwargs"]
    # my tokenizer call vs raw tokenizer with identical kwargs / without special tokens
    text = tok.decode(ids, skip_special_tokens=False)
    a = tok(text, padding=True, padding_side="left", return_tensors="pt")["input_ids"][0]
    b = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    out["add_special_tokens_changes_ids"] = (a.shape != b.shape) or (not torch.equal(a, b))
    out["tokenizer_add_bos_default"] = bool(a[0] == tok.bos_token_id)
    # decode the head and tail of the training sequence
    out["head"] = tok.decode(ids[:12])
    last_a = int(((ids == proc.audio_token_id) | (ids == proc.audio_delay_token_id)).nonzero()[-1])
    out["tail_after_last_audio"] = tok.decode(ids[last_a - 1:])
    out["seq_tail_token_ids"] = ids[last_a - 1:].tolist()
    out["batch_pad_tokens_in_example"] = int((full["attention_mask"] == 0).sum())
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- (T3) labels
@section("T3_label_masks")
def t3():
    out = {}
    for eos in (True, False):
        ex = ex_default(eos)
        lp, n_ref = ex["labels_pos"], ex["n_ref_frames"]
        ids = ex["input_ids"][0]
        apos = ((ids == proc.audio_token_id) | (ids == proc.audio_delay_token_id)).nonzero().flatten()
        T = tgt_codes.shape[1]
        tgt_pos = apos[n_ref:]
        ref_pos = apos[:n_ref]
        lab_tgt = lp[tgt_pos]  # (T+9, 8)
        frames_t = ex["audio_input_ids"][0, n_ref:]
        r = {"T": T, "n_target_frames": int(tgt_pos.numel()), "n_ref_frames": n_ref}
        r["ref_positions_any_label"] = bool((lp[ref_pos] != L.IGNORE).any())
        r["non_audio_positions_any_label"] = bool((lp[[i for i in range(lp.shape[0]) if i not in set(apos.tolist())]] != L.IGNORE).any())
        r["frame0_labels"] = lab_tgt[0].tolist()
        r["frame0_is_all_bos"] = bool((frames_t[0] == L.BOS_ID).all())
        r["bos_label_count"] = int((lab_tgt == L.BOS_ID).sum())
        r["eos_label_count"] = int((lab_tgt == L.EOS_ID).sum())
        r["data_label_count"] = int(((lab_tgt != L.IGNORE) & (lab_tgt < 1024)).sum())
        r["n_labelled_after_shift (train n_labelled)"] = int((lp[1:] != L.IGNORE).sum())
        r["expected_data=8T"] = 8 * T
        r["expected_eos=36"] = 36
        # first/last labelled frame
        lab_rows = (lab_tgt != L.IGNORE).any(-1).nonzero().flatten()
        r["first_labelled_frame"], r["last_labelled_frame"] = int(lab_rows[0]), int(lab_rows[-1])
        r["last_frame_labels"] = lab_tgt[-1].tolist()
        r["labels_equal_frames_where_set"] = bool(((lab_tgt == frames_t) | (lab_tgt == L.IGNORE)).all())
        # label of codebook c at frame k equals code (k-c-1)
        ok = True
        for c in range(8):
            for k in range(T + 9):
                t = k - c - 1
                want = tgt_codes[c, t].item() if 0 <= t < T else (L.BOS_ID if t < 0 else L.EOS_ID)
                if frames_t[k, c].item() != want:
                    ok = False
        r["delay_layout_matches_spec(cb c frame k = code[k-c-1])"] = ok
        out[f"eos_labels={eos}"] = r
    print(json.dumps(out, indent=1))
    # delay roundtrip + processor equivalence
    rt = L.revert_delay_pattern(L.build_delay_pattern(tgt_codes))
    ps = proc.build_delay_pattern(torch.cat([torch.full((1, 8, 1), 1024), tgt_codes[None], torch.full((1, 8, 1), 1025)], 2))[0].transpose(0, 1)
    out["revert_roundtrip_ok"] = bool(torch.equal(rt, tgt_codes))
    out["build_equals_processor_build"] = bool(torch.equal(L.build_delay_pattern(tgt_codes), ps))
    # processor.revert_delay_pattern on the same frames (decode path strips frame 0 and trailing frames)
    dec = proc.revert_delay_pattern(ps[1:])  # batch_decode passes frames[1:end] where end = first all-EOS frame
    out["processor_decode_slice_demo"] = "see below"
    n_all_eos = int((ps == 1025).all(-1).nonzero()[0])
    dec = proc.revert_delay_pattern(ps[1:n_all_eos])
    out["processor_decode_roundtrip_ok(frames[1:first_all_eos])"] = bool(torch.equal(dec.transpose(0, 1), tgt_codes))
    out["first_all_eos_frame_index"] = n_all_eos
    out["expected_T+8"] = tgt_codes.shape[1] + 8
    print({k: v for k, v in out.items() if not k.startswith("eos_labels")})
    return out


# ---------------------------------------------------------------- (T1) causality
@section("T1_causality")
def t1():
    ex = ex_default()
    ids = ex["input_ids"][0]
    apos = ((ids == proc.audio_token_id) | (ids == proc.audio_delay_token_id)).nonzero().flatten()
    n_ref = ex["n_ref_frames"]
    base = L.forward_logits(model, ex, "cpu").detach()
    res = []
    g = torch.Generator().manual_seed(1)
    for j in (n_ref + 1, n_ref + 5, n_ref + 12, n_ref + 20):
        ex2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ex.items()}
        fr = ex2["audio_input_ids"].clone()
        fr[0, j] = torch.randint(0, 1024, (8,), generator=g)
        ex2["audio_input_ids"] = fr
        pert = L.forward_logits(model, ex2, "cpu").detach()
        p = int(apos[j])
        before = (pert[:p] - base[:p]).abs().max().item()
        at = (pert[p] - base[p]).abs().max().item()
        after = (pert[p + 1:] - base[p + 1:]).abs().max().item()
        res.append({"perturbed_frame": j, "pos": p, "max|dlogit| at pos<p": before, "at p": at, "pos>p": after})
    # text tokens after the audio block must not matter either: drop `<|audio_eos|><|eot_id|>`
    last = int(apos[-1])
    ex3 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in ex.items()}
    ex3["input_ids"] = ex3["input_ids"][:, : last + 1]
    ex3["attention_mask"] = ex3["attention_mask"][:, : last + 1]
    trunc = L.forward_logits(model, ex3, "cpu").detach()
    d_trunc = (trunc[: last + 1] - base[: last + 1]).abs().max().item()
    print(json.dumps(res, indent=1), "\nlogit diff when trailing <|audio_eos|><|eot_id|> removed:", d_trunc,
          "| ex seq len", ids.shape[0], "last audio pos", last)
    return {"perturb": res, "trailing_text_removed_maxdiff": d_trunc, "logit_scale_std": float(base.std())}


# ---------------------------------------------------------------- (T2) generation parity
@section("T2_generation_vs_teacher_forcing")
def t2():
    # forced decode: a hook adds +100 on the wanted token of the *current step*, so generate() (real _sample, real logits
    # processor, KV cache, RAS) emits exactly the target frames. Then raw per-step logits must equal teacher-forced logits.
    T = tgt_codes.shape[1]
    tgt_frames = L.build_delay_pattern(tgt_codes)  # (T+9, 8)
    ex = ex_default()
    pb = bos_pos(ex)
    state = {"step": 0, "bias": []}

    def hook(mod, inp, out):
        s = state["step"]
        b = torch.zeros(out.shape[-1])
        if s < tgt_frames.shape[0]:
            for c in range(8):
                b[c * 1026 + int(tgt_frames[s, c])] = 100.0
        out = out.clone()
        out[:, -1, :] = out[:, -1, :] + b
        state["bias"].append(b)
        state["step"] += 1
        return out

    h = model.audio_lm_head.register_forward_hook(hook)
    msgs = [{"role": "system", "content": L.SYSTEM},
            {"role": "user", "content": L.normalize_for_higgs(REF_TEXT)},
            {"role": "assistant", "content": [{"type": "audio"}]},
            {"role": "user", "content": L.normalize_for_higgs(TGT_TEXT)}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=prompt, audio=[ref_wave], sampling_rate=SR, return_tensors="pt")
    gc = copy.deepcopy(model.generation_config)
    gc.do_sample, gc.temperature, gc.top_k, gc.top_p, gc.max_new_tokens = True, 1.0, 50, 0.95, T + 40
    gc.ras_win_len, gc.ras_win_max_num_repeat = 7, 2
    torch.manual_seed(0)
    with torch.inference_mode():
        go = model.generate(**inputs, generation_config=gc, return_dict_in_generate=True, output_logits=True)
    h.remove()
    seqs = go.audio_sequences[0]  # (n_ref + n_generated, 8)
    n_ref = ex["n_ref_frames"]
    gen_frames = seqs[n_ref:]
    r = {"T": T, "n_generated_frames": int(gen_frames.shape[0]), "expected_T+9": T + 9, "steps_run": state["step"]}
    r["generated_frames_equal_build_delay_pattern"] = bool(gen_frames.shape == tgt_frames.shape and torch.equal(gen_frames, tgt_frames))
    r["stopped_on_all_eos"] = bool((gen_frames[-1] == 1025).all())
    r["gen_input_ids_tail"] = tok.convert_ids_to_tokens(go.sequences[0, -12:].tolist())
    print("ids at positions of the last 12 generated frames:", r["gen_input_ids_tail"])
    # token-id placeholder pattern generation used vs training used for the target block
    gen_tail = go.sequences[0, inputs["input_ids"].shape[1]:]
    tr_ids = ex["input_ids"][0]
    apos = ((tr_ids == proc.audio_token_id) | (tr_ids == proc.audio_delay_token_id)).nonzero().flatten()[n_ref:]
    train_tail = tr_ids[apos]
    r["gen_placeholder_pattern"] = "".join("A" if t == proc.audio_token_id else "D" if t == proc.audio_delay_token_id else "E" if t == cfg.eos_token_id else "?" for t in gen_tail.tolist())
    r["train_placeholder_pattern"] = "".join("A" if t == proc.audio_token_id else "D" for t in train_tail.tolist())
    print("gen placeholders  :", r["gen_placeholder_pattern"])
    print("train placeholders:", r["train_placeholder_pattern"])
    # logits parity: step s  <->  position pb + s
    tf = L.forward_logits(model, ex, "cpu").detach()  # NOTE: hook is removed, so no bias here
    diffs = []
    for s, lg in enumerate(go.logits):
        pos = pb + s
        gl = lg.reshape(8, 1026) - state["bias"][s].reshape(8, 1026)
        diffs.append((gl - tf[pos]).abs().max().item())
    r["max_logit_diff_gen_vs_teacher_forced"] = max(diffs)
    r["n_steps_compared"] = len(diffs)
    r["logit_std"] = float(tf.std())
    print(json.dumps({k: v for k, v in r.items() if not k.endswith("pattern") and k != "gen_input_ids_tail"}, indent=1))
    return r


# ---------------------------------------------------------------- (T3b) HF loss parity + processor labels
@section("T3b_hf_loss_and_processor_parity")
def t3b():
    out = {}
    for eos in (True, False):
        ex = ex_default(eos)
        inp = {k: ex[k] for k in L.MODEL_KEYS}
        with torch.no_grad():
            hf = model(**inp, audio_labels=ex["audio_labels"]).loss
            s, c = L.example_ce(model, ex, "cpu")
        mine = float((s / c.clamp(min=1)).sum())
        out[f"eos={eos}"] = {"hf_loss": float(hf), "mine_sum_of_codebook_means": mine, "abs_diff": abs(float(hf) - mine)}
    # processor-built example (stock path) vs mine, eos masked
    msgs = [{"role": "system", "content": L.SYSTEM},
            {"role": "user", "content": L.normalize_for_higgs(REF_TEXT)},
            {"role": "assistant", "content": [{"type": "audio"}]},
            {"role": "user", "content": L.normalize_for_higgs(TGT_TEXT)},
            {"role": "assistant", "content": [{"type": "audio"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ref = proc(text=prompt, audio=[ref_wave, tgt_wave], sampling_rate=SR, return_tensors="pt", output_labels=True)
    ex = ex_default(False)
    n_ref = ex["n_ref_frames"]
    out["same_input_ids"] = bool(torch.equal(ref["input_ids"], ex["input_ids"]))
    out["same_attention_mask"] = bool(torch.equal(ref["attention_mask"], ex["attention_mask"]))
    out["same_audio_input_ids"] = bool(torch.equal(ref["audio_input_ids"], ex["audio_input_ids"]))
    out["same_audio_input_ids_mask"] = bool(torch.equal(ref["audio_input_ids_mask"], ex["audio_input_ids_mask"]))
    out["target_labels_equal_processor(eos masked)"] = bool(torch.equal(ref["audio_labels"][0][n_ref:], ex["audio_labels"][0][n_ref:]))
    out["processor_labels_reference_span_is_labelled(!)"] = bool((ref["audio_labels"][0][:n_ref] != -100).any())
    out["mine_reference_span_labelled"] = bool((ex["audio_labels"][0][:n_ref] != -100).any())
    # processor 'labels' (text labels) for the sake of completeness
    out["processor_text_labels_mask_audio_token_only?"] = "labels exist: %s" % ("labels" in ref)
    with torch.no_grad():
        hf_proc = model(**{k: ref[k] for k in L.MODEL_KEYS}, audio_labels=ref["audio_labels"]).loss
    out["hf_loss_with_processor_labels(ref span labelled)"] = float(hf_proc)
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- (T4) training controls
@section("T4_toy_training_controls")
def t4():
    # structured codes so the next frame is predictable from the previous one
    T = 24
    toy = torch.stack([torch.tensor([((t % 7) * 11 + 5 * c) % 1024 for t in range(T)]) for c in range(8)])
    ref_t = torch.stack([torch.tensor([((t % 5) * 13 + 3 * c) % 1024 for t in range(10)]) for c in range(8)])
    ex = L.build_example(proc, "hello there", ref_t, "good morning", toy, True)
    lp = ex["labels_pos"]

    def train(label_fn, steps=160, seed=3):
        m = make_model(seed)
        for n, p in m.named_parameters():
            p.requires_grad_("embed_tokens" not in n or "audio" in n)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.Adam(params, lr=3e-3)
        m.train()
        losses = []
        for i in range(steps):
            s, c = L.example_ce(m, ex, "cpu", label_fn(lp))
            loss = s.sum() / c.sum()
            loss.backward()
            opt.step()
            opt.zero_grad()
            losses.append(float(loss))
        m.eval()
        return m, losses

    def ce(m, labels):
        with torch.no_grad():
            s, c = L.example_ce(m, ex, "cpu", labels)
        return float(s.sum() / c.sum())

    ident = lambda x: x  # noqa: E731
    res = {}
    m_ok, l_ok = train(ident)
    res["trained_correct: loss first->last"] = (l_ok[0], l_ok[-1])
    res["trained_correct: CE correct / roll+1 (logit p vs label p) / roll-1 (logit p vs label p+2)"] = (
        ce(m_ok, lp), ce(m_ok, torch.roll(lp, 1, 0)), ce(m_ok, torch.roll(lp, -1, 0)))
    # sensitivity: train with the WRONG alignment (logits at p predict the same frame p) and see what correct CE does
    m_bad, l_bad = train(lambda x: torch.roll(x, 1, 0))
    res["trained_on_roll+1 (self-prediction bug): loss first->last"] = (l_bad[0], l_bad[-1])
    res["trained_on_roll+1: CE correct / roll+1"] = (ce(m_bad, lp), ce(m_bad, torch.roll(lp, 1, 0)))
    res["ln(1026)"] = math.log(1026)
    print(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------- (T6) stitch fidelity
@section("T6_stitch_fidelity")
def t6():
    import librosa, soundfile as sf
    sys.path.insert(0, "/scratch/pa2753/higgs_gen")
    from make_refs import stitch
    d = os.path.join(HERE, "stitch_tmp")
    os.makedirs(d, exist_ok=True)
    r = np.random.RandomState(5)
    paths = []
    for i, (sr, dur) in enumerate([(16000, 2.2), (16000, 3.1), (24000, 1.7), (16000, 2.9), (16000, 1.4)]):
        x = (r.randn(int(sr * dur)) * (0.4 if i == 1 else 0.05)).astype(np.float32)  # clip 1 drives the peak > 0.98
        x = np.clip(x * (4.0 if i == 1 else 1.0), -1, 1)
        p = f"{d}/c{i}.wav"
        sf.write(p, x, sr)
        paths.append(p)
    out = {}
    for k in (1, 3, 5):
        ref_path = f"{d}/ref{k}.wav"
        stitch(paths[:k], ref_path)
        inf = librosa.load(ref_path, sr=24000, mono=True)[0]  # what Client._ref feeds to the processor
        trn = L.stitch_waves([L.load_wave(p) for p in paths[:k]])
        out[f"k={k}"] = {"len_inf": len(inf), "len_trn": len(trn), "dtype_inf": str(inf.dtype), "dtype_trn": str(trn.dtype),
                         "max_abs_diff": float(np.abs(inf - trn).max()) if len(inf) == len(trn) else None,
                         "peak_inf": float(np.abs(inf).max())}
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- (T7) encode_wave vs processor audio path
@section("T7_encode_wave_vs_processor_path")
def t7():
    codec.calls.clear()
    c1 = L.encode_wave(proc, ref_wave)
    call_mine = codec.calls[-1]
    msgs = [{"role": "system", "content": L.SYSTEM}, {"role": "user", "content": "hi."}, {"role": "assistant", "content": [{"type": "audio"}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    codec.calls.clear()
    with torch.inference_mode():
        out = proc(text=prompt, audio=[ref_wave], sampling_rate=SR, return_tensors="pt")
    call_proc = codec.calls[-1]
    frames = out["audio_input_ids"][0]
    mine = L.build_delay_pattern(c1)
    r = {"mine_call": call_mine, "processor_call": call_proc, "same_call_signature": call_mine == call_proc,
         "frames_equal": bool(torch.equal(frames, mine))}
    print(json.dumps(r, indent=1))
    return r


SKIP = set(os.environ.get("SKIP", "").split(","))
for fn in (t5, t3, t1, t2, t3b, t6, t7, t4):
    if fn.__name__ in SKIP:
        continue
    fn()
json.dump(RES, open(os.path.join(HERE, "align_results_%s.json" % os.environ.get("TAG", "run")), "w"), indent=1, default=str)
print("\nDONE", f"{time.time()-T0:.0f}s wall", "cpu", time.process_time())
