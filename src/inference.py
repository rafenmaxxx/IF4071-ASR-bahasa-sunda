import argparse

from asr_utils import DEFAULT_MODEL, PROMPTS, load_model, normalize_prediction, resolve_path, transcribe


def parse_args():
    parser = argparse.ArgumentParser(description="Transcribe one Sundanese audio file with Qwen2-Audio.")
    parser.add_argument("--audio", required=True, help="Path to a WAV audio file.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--quantization", choices=("4bit", "fp16", "bf16"), default="4bit")
    parser.add_argument("--adapter-path")
    parser.add_argument("--experiment", choices=("exp1", "exp2"))
    parser.add_argument("--prompt", default=PROMPTS[0])
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--normalize-audio", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    adapter_path = args.adapter_path
    if args.experiment:
        adapter_path = f"model/lora_weights/{args.experiment}"
    processor, model = load_model(args.model, args.quantization, adapter_path)
    prediction = normalize_prediction(
        transcribe(
            processor,
            model,
            resolve_path(args.audio),
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            normalize_audio=args.normalize_audio,
        )
    )
    print(prediction)


if __name__ == "__main__":
    main()
