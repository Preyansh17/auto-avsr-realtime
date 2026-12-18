"""Generate Higgs Audio v2 clips from a plan file: many small work units per job, one model load.

The prompt format, text normalisation and generation settings reproduce
TTS_Augmentation/torgo_pipeline/generate_higgs_tts.py (transformers backend) so clips are
comparable to the existing runs; the differences are that every setting can be overridden per
work unit, and that output goes wherever the plan says (never into th3482's folders).

    python gen_higgs.py --plan plan.json --task 0 --num-tasks 6

Each unit is resumable: a prompt whose wav and metadata row already exist is skipped.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

META_FIELDS = [
    "utt_id", "prompt_id", "speaker", "synthetic_split", "shard_id", "transcript", "norm_transcript",
    "audio_path", "duration_sec", "sample_rate", "rms", "abs_peak", "reference_audio_path",
    "reference_transcript", "reference_stitched_count", "reference_source_utt_ids", "seed",
    "higgs_model_path", "variant", "gen_seconds",
]
TERMINAL_PUNCT = {".", "!", "?", ",", ";", '"', "'"}


def display_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("﻿", " ")).strip()


def terminalize_prompt(text: str) -> str:
    text = display_text(text)
    if text and text[-1] not in TERMINAL_PUNCT:
        text += "."
    return text


def normalize_text(text: str) -> str:
    text = text.replace("﻿", " ")
    text = re.sub(r"\[[^\]]+\]", " ", text)
    text = re.sub(r"[^A-Za-z0-9']+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def stable_id(*parts: str, length: int = 16) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:length]


_REPL = {"，": ", ", "。": ".", "：": ":", "；": ";", "？": "?", "！": "!", "（": "(", "）": ")",
         "【": "[", "】": "]", "《": "<", "》": ">", "“": '"', "”": '"', "‘": "'", "’": "'",
         "、": ",", "—": "-", "…": "...", "·": ".", "「": '"', "」": '"', "『": '"', "』": '"'}


def normalize_for_higgs(text: str) -> str:
    t = terminalize_prompt(text)
    for src, dst in _REPL.items():
        t = t.replace(src, dst)
    t = t.replace("(", " ").replace(")", " ")
    t = t.replace("°F", " degrees Fahrenheit").replace("°C", " degrees Celsius")
    lines = t.split("\n")
    t = "\n".join(" ".join(line.split()) for line in lines if line.strip()).strip()
    return terminalize_prompt(t)


def wav_stats(path: str) -> dict:
    import numpy as np
    import soundfile as sf

    a, sr = sf.read(path, always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    a = a.astype("float64", copy=False)
    return {"duration_sec": len(a) / sr if sr else 0.0, "sample_rate": float(sr),
            "rms": float(np.sqrt(np.mean(a * a))) if len(a) else 0.0,
            "abs_peak": float(np.max(np.abs(a))) if len(a) else 0.0}


class Client:
    def __init__(self, model_path: str):
        import torch
        from transformers import AutoProcessor
        from transformers.models.higgs_audio_v2 import HiggsAudioV2ForConditionalGeneration

        self.torch = torch
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model_path = model_path
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = HiggsAudioV2ForConditionalGeneration.from_pretrained(
            model_path, device_map=self.device,
            torch_dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
        )
        self.model.eval()
        if hasattr(self.processor, "audio_tokenizer"):
            self.processor.audio_tokenizer.to(self.device)
            self.processor.audio_tokenizer.eval()
        self.sr = int(getattr(self.processor.feature_extractor, "sampling_rate", 24000))
        self._ref_cache: dict[str, object] = {}

    def _ref(self, path: str):
        if path not in self._ref_cache:
            import librosa

            self._ref_cache[path] = librosa.load(path, sr=self.sr, mono=True)[0]
        return self._ref_cache[path]

    def generate(self, text: str, ref_wav: str, ref_text: str, out_path: str, seed: int,
                 params: dict, system_prompt: str) -> None:
        torch = self.torch
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": normalize_for_higgs(ref_text)},
            {"role": "assistant", "content": [{"type": "audio"}]},
            {"role": "user", "content": normalize_for_higgs(text)},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = audio_ids = wav = None
        try:
            with torch.inference_mode():
                inputs = self.processor(text=prompt, audio=[self._ref(ref_wav)], sampling_rate=self.sr,
                                        return_tensors="pt").to(self.device)
                torch.manual_seed(seed)
                if self.device.startswith("cuda"):
                    torch.cuda.manual_seed_all(seed)
                gc = copy.deepcopy(self.model.generation_config)
                gc.do_sample = True
                gc.temperature = float(params["temperature"])
                gc.top_k = int(params["top_k"])
                gc.top_p = float(params["top_p"])
                gc.max_new_tokens = int(params["max_new_tokens"])
                gc.ras_win_len = params["ras_win_len"]
                gc.ras_win_max_num_repeat = params["ras_win_max_num_repeat"]
                audio_ids = self.model.generate(**inputs, generation_config=gc)
                wav = self.processor.decode(audio_ids)
            self.processor.save_audio(wav, out_path, sampling_rate=self.sr)
        finally:
            del inputs, audio_ids, wav
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()


def run_unit(client: Client, unit: dict) -> tuple[int, int]:
    out_root = Path(unit["out_root"])
    audio_dir = out_root / "synthetic" / "audio" / unit["speaker"] / "train"
    meta_path = out_root / "synthetic" / "metadata" / f"{unit['name']}.csv"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if meta_path.exists():
        done = {r["prompt_id"] for r in csv.DictReader(open(meta_path))}
    new_file = not meta_path.exists()
    ok = bad = 0
    with open(meta_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        if new_file:
            w.writeheader()
        for p in unit["prompts"]:
            out = audio_dir / f"{p['prompt_id']}.wav"
            if p["prompt_id"] in done and out.exists():
                ok += 1
                continue
            seed = int(unit["seed_base"]) + int(stable_id(p["prompt_id"], length=8), 16) % 1000000
            t0 = time.time()
            try:
                client.generate(display_text(p["text"]), unit["ref_wav"], unit["ref_text"], str(out), seed,
                                unit["params"], unit["system_prompt"])
                st = wav_stats(str(out))
            except Exception:
                bad += 1
                print(f"  FAILED {unit['name']} {p['prompt_id']}:\n{traceback.format_exc()}", flush=True)
                continue
            w.writerow({
                "utt_id": stable_id("synthetic", unit["variant"], p["prompt_id"], length=20),
                "prompt_id": p["prompt_id"], "speaker": unit["speaker"], "synthetic_split": "train",
                "shard_id": unit["name"], "transcript": display_text(p["text"]),
                "norm_transcript": normalize_text(p["text"]), "audio_path": str(out),
                "duration_sec": f"{st['duration_sec']:.6f}", "sample_rate": f"{st['sample_rate']:.0f}",
                "rms": f"{st['rms']:.8f}", "abs_peak": f"{st['abs_peak']:.8f}",
                "reference_audio_path": unit["ref_wav"], "reference_transcript": unit["ref_text"],
                "reference_stitched_count": unit.get("ref_count", ""), "reference_source_utt_ids": "",
                "seed": seed, "higgs_model_path": client.model_path, "variant": unit["variant"],
                "gen_seconds": f"{time.time() - t0:.2f}",
            })
            f.flush()
            ok += 1
    return ok, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--num-tasks", type=int, required=True)
    ap.add_argument("--limit-units", type=int, default=0, help="smoke test: only the first N of my units")
    ap.add_argument("--limit-prompts", type=int, default=0, help="smoke test: only the first N prompts per unit")
    args = ap.parse_args()

    plan = json.load(open(args.plan))
    mine = plan["units"][args.task :: args.num_tasks]
    if args.limit_units:
        mine = mine[: args.limit_units]
    total = sum(len(u["prompts"]) for u in mine)
    print(f"task {args.task}/{args.num_tasks}: {len(mine)} units, {total} clips", flush=True)

    client = Client(plan["model_path"])
    t0 = time.time()
    done = failed = 0
    for i, unit in enumerate(mine, 1):
        if args.limit_prompts:
            unit = {**unit, "prompts": unit["prompts"][: args.limit_prompts]}
        ok, bad = run_unit(client, unit)
        done += ok
        failed += bad
        print(f"  unit {i}/{len(mine)} {unit['name']}: ok={ok} failed={bad}  "
              f"[{(time.time() - t0) / 60:.1f} min elapsed]", flush=True)
    print(f"TASK_DONE ok={done} failed={failed}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
