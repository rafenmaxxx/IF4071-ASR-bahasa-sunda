import json
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from peft import PeftModel
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2AudioForConditionalGeneration


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "Qwen/Qwen2-Audio-7B-Instruct"
SAMPLE_RATE = 16000
PROMPTS = (
    "Transcribe the audio verbatim in Sundanese. Preserve fillers, repetitions, and code-switching. Do not translate, summarize, or add words. Return only the transcription.",
    "Write exactly what is spoken in this audio using Sundanese orthography. Keep the original language, fillers, repetitions, and mixed-language words. Do not translate or explain.",
    "Recognize the spoken Sundanese words in this audio and return a verbatim transcription only. Do not convert Sundanese into Indonesian. Preserve disfluencies and code-switching.",
)


def resolve_path(path):
    path = Path(str(path))
    return path if path.is_absolute() else ROOT_DIR / path


def load_audio(path, normalize=False):
    audio_path = resolve_path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
    if normalize:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio / peak * 0.95
    return np.asarray(audio, dtype=np.float32)


def make_conversation(processor, prompt, audio_path, response=None):
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio_url": str(resolve_path(audio_path))},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if response is not None:
        conversation.append({"role": "assistant", "content": response})
    return conversation


def format_conversation(processor, conversation, add_generation_prompt):
    return processor.apply_chat_template(
        conversation,
        add_generation_prompt=add_generation_prompt,
        tokenize=False,
    )


def load_model(model_name=DEFAULT_MODEL, quantization="4bit", adapter_path=None):
    if quantization == "4bit" and not torch.cuda.is_available():
        raise RuntimeError("4-bit QLoRA loading requires a CUDA GPU. Use --quantization fp16 on a supported GPU.")
    if quantization == "fp16" and not torch.cuda.is_available():
        raise RuntimeError("FP16 inference and training require a CUDA GPU. Use a supported GPU or update the loading configuration.")

    model_kwargs = {"device_map": "auto", "trust_remote_code": True}
    if quantization == "4bit":
        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model_kwargs["torch_dtype"] = compute_dtype
    elif quantization == "fp16":
        model_kwargs["torch_dtype"] = torch.float16
    elif quantization == "bf16":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 requires a CUDA GPU with BF16 support.")
        model_kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unsupported quantization: {quantization}")

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(model_name, **model_kwargs)
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(resolve_path(adapter_path)))
    model.eval()
    return processor, model


def _move_inputs(inputs, model):
    device = model.get_input_embeddings().weight.device
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}


@torch.inference_mode()
def transcribe(
    processor,
    model,
    audio_path,
    prompt,
    max_new_tokens=192,
    num_beams=1,
    length_penalty=1.0,
    no_repeat_ngram_size=0,
    normalize_audio=False,
):
    conversation = make_conversation(processor, prompt, audio_path)
    text = format_conversation(processor, conversation, add_generation_prompt=True)
    audio = load_audio(audio_path, normalize=normalize_audio)
    inputs = processor(text=text, audio=[audio], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = _move_inputs(inputs, model)
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": num_beams,
    }
    if num_beams > 1:
        gen_kwargs["length_penalty"] = length_penalty
    if no_repeat_ngram_size and no_repeat_ngram_size > 0:
        gen_kwargs["no_repeat_ngram_size"] = no_repeat_ngram_size
    generated = model.generate(**inputs, **gen_kwargs)
    generated = generated[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


def predict_split(
    processor,
    model,
    frame,
    prompt,
    max_new_tokens=192,
    num_beams=1,
    length_penalty=1.0,
    no_repeat_ngram_size=0,
    normalize_audio=False,
    progress_every=50,
    extra_fields=None,
):
    """Run inference over every row in a split dataframe and return (result_df, timing_dict)."""
    total = len(frame)
    rows = []
    started = time.perf_counter()
    for index, row in enumerate(frame.itertuples(index=False), start=1):
        item_started = time.perf_counter()
        prediction = normalize_prediction(
            transcribe(
                processor,
                model,
                row.Segment_Path,
                prompt,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                length_penalty=length_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                normalize_audio=normalize_audio,
            )
        )
        elapsed_item = time.perf_counter() - item_started
        record = row._asdict()
        record["prediction"] = prediction
        record["prompt"] = prompt
        record["num_beams"] = num_beams
        record["latency_seconds"] = round(elapsed_item, 4)
        if extra_fields:
            record.update(extra_fields)
        rows.append(record)
        if progress_every and (index % progress_every == 0 or index == total):
            elapsed = time.perf_counter() - started
            rate = elapsed / index
            eta = rate * (total - index)
            print(f"[{index}/{total}] {elapsed:.1f}s elapsed | {rate:.2f}s/sample | ETA {eta:.1f}s", flush=True)
    total_seconds = time.perf_counter() - started
    timing = {
        "total_seconds": round(total_seconds, 3),
        "seconds_per_sample": round(total_seconds / total, 4) if total else None,
    }
    return pd.DataFrame(rows), timing


def normalize_prediction(text):
    text = str(text or "").strip()
    prefixes = ("transcription:", "transcript:", "teks:", "transkripsi:")
    lowered = text.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return text[len(prefix):].strip()
    return text


def read_split(path):
    csv_path = resolve_path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Split file not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    required = {"Segment_Path", "clean_text", "Speaker"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {', '.join(sorted(missing))}")
    frame["Segment_Path"] = frame["Segment_Path"].astype(str)
    frame["clean_text"] = frame["clean_text"].fillna("").astype(str)
    return frame


def write_json(path, value):
    output_path = resolve_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
