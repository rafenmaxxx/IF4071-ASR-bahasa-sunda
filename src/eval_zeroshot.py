import argparse

import pandas as pd
from jiwer import cer, wer

from asr_utils import (
    DEFAULT_MODEL,
    PROMPTS,
    ROOT_DIR,
    load_model,
    normalize_prediction,
    predict_split,
    read_split,
    resolve_path,
    transcribe,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the zero-shot Qwen2-Audio baseline.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--quantization", choices=("4bit", "fp16", "bf16"), default="4bit")
    parser.add_argument("--validation", default="dataset/splits/val.csv")
    parser.add_argument("--test", default="dataset/splits/test.csv")
    parser.add_argument("--validation-samples", type=int, default=60)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--output", default="results/zeroshot_predictions.csv")
    parser.add_argument("--metrics-output")
    parser.add_argument("--experiment-name")
    parser.add_argument("--prompt", choices=("auto", "1", "2", "3"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--normalize-audio", action="store_true")
    return parser.parse_args()


def resolve_metrics_output(args):
    if args.metrics_output:
        return resolve_path(args.metrics_output)
    output_path = resolve_path(args.output)
    default_output = resolve_path("results/zeroshot_predictions.csv")
    if output_path == default_output:
        return resolve_path("results/zeroshot_metrics.json")
    name = output_path.name
    if name.endswith("_predictions.csv"):
        metrics_name = name[: -len("_predictions.csv")] + "_metrics.json"
    else:
        metrics_name = output_path.stem + "_metrics.json"
    return output_path.with_name(metrics_name)


def choose_prompt(processor, model, validation, args):
    if args.prompt != "auto":
        prompt_number = int(args.prompt)
        return PROMPTS[prompt_number - 1], prompt_number, None

    sample = validation.head(args.validation_samples)
    scores = []
    for prompt_number, prompt in enumerate(PROMPTS, start=1):
        predictions = [
            normalize_prediction(
                transcribe(
                    processor,
                    model,
                    row.Segment_Path,
                    prompt,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=args.num_beams,
                    length_penalty=args.length_penalty,
                    no_repeat_ngram_size=args.no_repeat_ngram_size,
                    normalize_audio=args.normalize_audio,
                )
            )
            for row in sample.itertuples(index=False)
        ]
        references = sample["clean_text"].tolist()
        score = wer(references, predictions) if references else float("inf")
        scores.append({"prompt_number": prompt_number, "wer": float(score), "prompt": prompt})

    best = min(scores, key=lambda item: item["wer"])
    write_json("results/prompt_selection.json", {"validation_samples": len(sample), "candidates": scores, "selected": best})
    return best["prompt"], best["prompt_number"], best["wer"]


def main():
    args = parse_args()
    validation = read_split(args.validation)
    test = read_split(args.test)
    processor, model = load_model(args.model, args.quantization)
    prompt, prompt_number, validation_wer = choose_prompt(processor, model, validation, args)

    if args.max_test_samples:
        test = test.head(args.max_test_samples).copy()

    result, timing = predict_split(
        processor,
        model,
        test,
        prompt,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        normalize_audio=args.normalize_audio,
        extra_fields={"prompt_number": prompt_number},
    )

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    references = result["clean_text"].tolist()
    hypotheses = result["prediction"].tolist()
    experiment_name = args.experiment_name or (
        f"zeroshot_prompt{prompt_number}" if args.prompt != "auto" else "zeroshot"
    )
    metrics_path = resolve_metrics_output(args)
    metrics = {
        "experiment": experiment_name,
        "model": args.model,
        "quantization": args.quantization,
        "prompt_number": prompt_number,
        "prompt": prompt,
        "num_beams": args.num_beams,
        "length_penalty": args.length_penalty if args.num_beams > 1 else None,
        "no_repeat_ngram_size": args.no_repeat_ngram_size,
        "normalize_audio": args.normalize_audio,
        "sample_count": len(result),
        "validation_prompt_wer": validation_wer,
        "wer": float(wer(references, hypotheses)) if references else None,
        "cer": float(cer(references, hypotheses)) if references else None,
        "total_seconds": timing["total_seconds"],
        "seconds_per_sample": timing["seconds_per_sample"],
        "prediction_file": output_path.relative_to(ROOT_DIR).as_posix() if output_path.is_relative_to(ROOT_DIR) else str(output_path),
    }
    write_json(metrics_path, metrics)
    print(f"WER: {metrics['wer']:.4f} | CER: {metrics['cer']:.4f} | Samples: {len(result)} | Time: {timing['total_seconds']:.1f}s")


if __name__ == "__main__":
    main()
