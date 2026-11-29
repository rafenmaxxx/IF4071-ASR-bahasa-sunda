"""Evaluate a saved LoRA adapter across one or more decoding strategies."""

import argparse
import json

from jiwer import cer, wer

from asr_utils import (
    DEFAULT_MODEL,
    PROMPTS,
    ROOT_DIR,
    load_model,
    predict_split,
    read_split,
    resolve_path,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned Qwen2-Audio LoRA adapter with custom decoding.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--quantization", choices=("4bit", "fp16", "bf16"), default="4bit")
    parser.add_argument("--experiment", choices=("exp1", "exp2"), default="exp2")
    parser.add_argument("--adapter-path", help="Override adapter directory (defaults to model/lora_weights/<experiment>).")
    parser.add_argument("--test", default="dataset/splits/test.csv")
    parser.add_argument("--prompt", help="Override prompt (defaults to prompt recorded in model/config.json).")
    parser.add_argument("--num-beams", nargs="+", type=int, default=[5], help="One or more beam widths to evaluate.")
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--normalize-audio", action="store_true")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--run-prefix", help="Prefix for output filenames (defaults to <experiment>).")
    parser.add_argument("--skip-existing", action="store_true", help="Skip beam widths whose prediction and metric files already exist.")
    return parser.parse_args()


def load_experiment_defaults(experiment):
    config_path = resolve_path("model/config.json")
    if not config_path.is_file():
        return {}
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return data.get("experiments", {}).get(experiment, {})


def build_run_name(prefix, num_beams, length_penalty, no_repeat_ngram_size):
    parts = [prefix, f"beam{num_beams}" if num_beams > 1 else "greedy"]
    if num_beams > 1 and abs(length_penalty - 1.0) > 1e-6:
        parts.append(f"lp{str(length_penalty).replace('.', 'p')}")
    if no_repeat_ngram_size > 0:
        parts.append(f"ng{no_repeat_ngram_size}")
    return "_".join(parts)


def verify_adapter(adapter_dir):
    resolved = resolve_path(adapter_dir)
    has_config = (resolved / "adapter_config.json").is_file()
    has_weights = (resolved / "adapter_model.safetensors").is_file() or (resolved / "adapter_model.bin").is_file()
    if not (has_config and has_weights):
        raise FileNotFoundError(
            f"Adapter weights incomplete at {resolved}. Ensure adapter_config.json and adapter_model.safetensors exist "
            "(restore from Google Drive artifacts/model/lora_weights/ or run train_lora.py first)."
        )
    return resolved


def main():
    args = parse_args()
    defaults = load_experiment_defaults(args.experiment)
    adapter_path = args.adapter_path or defaults.get("adapter_path") or f"model/lora_weights/{args.experiment}"
    prompt = args.prompt or defaults.get("prompt") or PROMPTS[0]
    normalize_audio = args.normalize_audio or bool(defaults.get("audio_peak_normalization", False))
    prefix = args.run_prefix or args.experiment
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    for beams in args.num_beams:
        if beams < 1:
            raise ValueError(f"--num-beams must be >= 1, got {beams}")
        run_name = build_run_name(prefix, beams, args.length_penalty, args.no_repeat_ngram_size)
        pred_path = output_dir / f"{run_name}_predictions.csv"
        metrics_path = output_dir / f"{run_name}_metrics.json"
        if args.skip_existing and pred_path.is_file() and metrics_path.is_file():
            print(f"Skipping {run_name} (outputs already exist).")
            continue
        pending.append((beams, run_name, pred_path, metrics_path))

    if not pending:
        print("All requested decoding evaluations already exist. Nothing to run.")
        return

    verify_adapter(adapter_path)
    test = read_split(args.test)
    if args.max_test_samples:
        test = test.head(args.max_test_samples).copy()

    processor, model = load_model(args.model, args.quantization, adapter_path)

    for beams, run_name, pred_path, metrics_path in pending:
        print(f"\n=== Running {run_name} (num_beams={beams}, length_penalty={args.length_penalty}, no_repeat_ngram_size={args.no_repeat_ngram_size}) ===", flush=True)
        result, timing = predict_split(
            processor,
            model,
            test,
            prompt,
            max_new_tokens=args.max_new_tokens,
            num_beams=beams,
            length_penalty=args.length_penalty,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            normalize_audio=normalize_audio,
            extra_fields={"experiment": run_name},
        )
        result.to_csv(pred_path, index=False, encoding="utf-8-sig")

        references = result["clean_text"].tolist()
        hypotheses = result["prediction"].tolist()
        metrics = {
            "experiment": run_name,
            "base_experiment": args.experiment,
            "model": args.model,
            "adapter_path": str(adapter_path),
            "quantization": args.quantization,
            "prompt": prompt,
            "normalize_audio": normalize_audio,
            "decoding": {
                "do_sample": False,
                "num_beams": beams,
                "length_penalty": args.length_penalty if beams > 1 else None,
                "no_repeat_ngram_size": args.no_repeat_ngram_size,
                "max_new_tokens": args.max_new_tokens,
            },
            "sample_count": len(result),
            "wer": float(wer(references, hypotheses)) if references else None,
            "cer": float(cer(references, hypotheses)) if references else None,
            "total_seconds": timing["total_seconds"],
            "seconds_per_sample": timing["seconds_per_sample"],
            "prediction_file": pred_path.relative_to(ROOT_DIR).as_posix() if pred_path.is_relative_to(ROOT_DIR) else str(pred_path),
        }
        write_json(metrics_path, metrics)
        print(f"[{run_name}] WER: {metrics['wer']:.4f} | CER: {metrics['cer']:.4f} | Samples: {len(result)} | Time: {timing['total_seconds']:.1f}s")


if __name__ == "__main__":
    main()
