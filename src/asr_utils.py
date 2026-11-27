import json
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
def transcribe(processor, model, audio_path, prompt, max_new_tokens=192):
    conversation = make_conversation(processor, prompt, audio_path)
    text = format_conversation(processor, conversation, add_generation_prompt=True)
    audio = load_audio(audio_path)
    inputs = processor(text=text, audio=[audio], sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = _move_inputs(inputs, model)
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = generated[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()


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
