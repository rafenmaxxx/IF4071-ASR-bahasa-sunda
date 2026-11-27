import argparse

import pandas as pd
from jiwer import cer, wer

from asr_utils import (
    DEFAULT_MODEL,
    PROMPTS,
    ROOT_DIR,
    normalize_prediction,
    read_split,
    resolve_path,
    transcribe,
    write_json,
    load_model,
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
    parser.add_argument("--prompt", choices=("auto", "1", "2", "3"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    return parser.parse_args()


def choose_prompt(processor, model, validation, args):
    if args.prompt != "auto":
        return PROMPTS[int(args.prompt) - 1], None

    sample = validation.head(args.validation_samples)
    scores = []
    for prompt_number, prompt in enumerate(PROMPTS, start=1):
        predictions = [
            normalize_prediction(transcribe(processor, model, row.Segment_Path, prompt, args.max_new_tokens))
            for row in sample.itertuples(index=False)
        ]
        references = sample["clean_text"].tolist()
        score = wer(references, predictions) if references else float("inf")
        scores.append({"prompt_number": prompt_number, "wer": float(score), "prompt": prompt})

    best = min(scores, key=lambda item: item["wer"])
    write_json("results/prompt_selection.json", {"validation_samples": len(sample), "candidates": scores, "selected": best})
    return best["prompt"], best["wer"]


def main():
    args = parse_args()
    validation = read_split(args.validation)
    test = read_split(args.test)
    processor, model = load_model(args.model, args.quantization)
    prompt, validation_wer = choose_prompt(processor, model, validation, args)

    if args.max_test_samples:
        test = test.head(args.max_test_samples).copy()

    predictions = []
    for row in test.itertuples(index=False):
        prediction = normalize_prediction(
            transcribe(processor, model, row.Segment_Path, prompt, args.max_new_tokens)
        )
        record = row._asdict()
        record["prediction"] = prediction
        record["prompt"] = prompt
        predictions.append(record)

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(predictions)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    references = result["clean_text"].tolist()
    hypotheses = result["prediction"].tolist()
    metrics = {
        "experiment": "zeroshot",
        "model": args.model,
        "quantization": args.quantization,
        "sample_count": len(result),
        "validation_prompt_wer": validation_wer,
        "wer": float(wer(references, hypotheses)) if references else None,
        "cer": float(cer(references, hypotheses)) if references else None,
        "prediction_file": output_path.relative_to(ROOT_DIR).as_posix() if output_path.is_relative_to(ROOT_DIR) else str(output_path),
    }
    write_json("results/zeroshot_metrics.json", metrics)
    print(f"WER: {metrics['wer']:.4f} | CER: {metrics['cer']:.4f} | Samples: {len(result)}")


if __name__ == "__main__":
    main()
