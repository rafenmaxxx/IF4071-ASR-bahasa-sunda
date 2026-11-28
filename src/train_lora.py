import argparse
import gc
import json
from dataclasses import dataclass

import pandas as pd
import torch
import peft
import transformers
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments, set_seed

from asr_utils import (
    DEFAULT_MODEL,
    PROMPTS,
    ROOT_DIR,
    load_audio,
    load_model,
    make_conversation,
    normalize_prediction,
    read_split,
    resolve_path,
    transcribe,
    write_json,
)


EXPERIMENTS = {
    "exp1": {"learning_rate": 1e-4, "num_train_epochs": 3, "rank": 16, "alpha": 32},
    "exp2": {"learning_rate": 2e-4, "num_train_epochs": 4, "rank": 16, "alpha": 32},
}


class AudioTextDataset:
    def __init__(self, frame, prompt, normalize_audio=False):
        self.frame = frame.reset_index(drop=True)
        self.prompt = prompt
        self.normalize_audio = normalize_audio

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return {
            "audio_path": row["Segment_Path"],
            "text": row["clean_text"],
            "prompt": self.prompt,
            "normalize_audio": self.normalize_audio,
        }


@dataclass
class AudioTextCollator:
    processor: object

    def __call__(self, examples):
        audio_arrays = [load_audio(item["audio_path"], item["normalize_audio"]) for item in examples]
        prompts = []
        conversations = []
        for item in examples:
            conversation = make_conversation(self.processor, item["prompt"], item["audio_path"])
            prompts.append(self.processor.apply_chat_template(
                conversation,
                add_generation_prompt=True,
                tokenize=False,
            ))
            conversations.append(make_conversation(
                self.processor,
                item["prompt"],
                item["audio_path"],
                response=item["text"],
            ))

        full_texts = [
            self.processor.apply_chat_template(conversation, add_generation_prompt=False, tokenize=False)
            for conversation in conversations
        ]
        batch = self.processor(
            text=full_texts,
            audio=audio_arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        prefix_batch = self.processor(
            text=prompts,
            audio=audio_arrays,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        labels = batch["input_ids"].clone()
        padding_side = getattr(getattr(self.processor, "tokenizer", None), "padding_side", "right")
        seq_len = batch["input_ids"].shape[1]
        total_lengths = batch["attention_mask"].sum(dim=1).tolist()
        prefix_lengths = prefix_batch["attention_mask"].sum(dim=1).tolist()
        for index, (total_length, prefix_length) in enumerate(zip(total_lengths, prefix_lengths)):
            left_pad = seq_len - int(total_length) if padding_side == "left" else 0
            labels[index, : left_pad + int(prefix_length)] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return dict(batch)


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2-Audio with LoRA or QLoRA.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--experiment", choices=("exp1", "exp2", "all"), default="all")
    parser.add_argument("--quantization", choices=("4bit", "fp16", "bf16"), default="4bit")
    parser.add_argument("--train", default="dataset/splits/train.csv")
    parser.add_argument("--validation", default="dataset/splits/val.csv")
    parser.add_argument("--test", default="dataset/splits/test.csv")
    parser.add_argument("--prompt", default=PROMPTS[0])
    parser.add_argument("--output-dir", default="model/lora_weights")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--normalize-audio", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def take_limit(frame, limit):
    return frame.head(limit).copy() if limit else frame


def save_experiment_config(name, configuration):
    config_path = resolve_path("model/config.json")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        existing = {"base_model": DEFAULT_MODEL, "experiments": {}}
    existing["base_model"] = configuration["base_model"]
    existing.setdefault("experiments", {})[name] = configuration
    write_json("model/config.json", existing)


def predict_test(processor, model, test, prompt, output_path, max_new_tokens, normalize_audio=False):
    rows = []
    for row in test.itertuples(index=False):
        record = row._asdict()
        record["prediction"] = normalize_prediction(
            transcribe(
                processor,
                model,
                row.Segment_Path,
                prompt,
                max_new_tokens=max_new_tokens,
                normalize_audio=normalize_audio,
            )
        )
        rows.append(record)
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def train_experiment(name, args, train_frame, validation_frame, test_frame):
    settings = EXPERIMENTS[name]
    processor, model = load_model(args.model, args.quantization)
    if args.quantization == "4bit":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=settings["rank"],
        lora_alpha=settings["alpha"],
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    output_dir = resolve_path(f"{args.output_dir}/{name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=settings["learning_rate"],
        num_train_epochs=settings["num_train_epochs"],
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        fp16=args.quantization == "fp16" or (args.quantization == "4bit" and not torch.cuda.is_bf16_supported()),
        bf16=args.quantization == "bf16" or (args.quantization == "4bit" and torch.cuda.is_bf16_supported()),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="epoch",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        optim="paged_adamw_8bit" if args.quantization == "4bit" else "adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=AudioTextDataset(train_frame, args.prompt, args.normalize_audio),
        eval_dataset=AudioTextDataset(validation_frame, args.prompt, args.normalize_audio),
        data_collator=AudioTextCollator(processor),
    )
    train_output = trainer.train()
    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    metrics = trainer.evaluate()
    metrics["train_loss"] = float(train_output.training_loss)
    metrics["train_runtime"] = train_output.metrics.get("train_runtime")
    metrics["log_history"] = trainer.state.log_history
    metrics["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    metrics["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    metrics["batch_size"] = args.batch_size
    metrics["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    metrics["learning_rate"] = settings["learning_rate"]
    metrics["epochs"] = settings["num_train_epochs"]
    metrics["quantization"] = args.quantization
    metrics["base_model"] = args.model
    metrics["torch_version"] = torch.__version__
    metrics["transformers_version"] = transformers.__version__
    metrics["peft_version"] = peft.__version__
    write_json(f"results/{name}_training_metrics.json", metrics)

    model.config.use_cache = True
    model.eval()
    predict_test(
        processor,
        model,
        test_frame,
        args.prompt,
        f"results/{name}_predictions.csv",
        args.max_new_tokens,
        normalize_audio=args.normalize_audio,
    )
    save_experiment_config(name, {
        "base_model": args.model,
        "adapter_path": output_dir.relative_to(ROOT_DIR).as_posix() if output_dir.is_relative_to(ROOT_DIR) else str(output_dir),
        "quantization": args.quantization,
        "learning_rate": settings["learning_rate"],
        "epochs": settings["num_train_epochs"],
        "lora_rank": settings["rank"],
        "lora_alpha": settings["alpha"],
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "prompt": args.prompt,
        "audio_peak_normalization": args.normalize_audio,
    })
    del trainer, model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    set_seed(args.seed)
    train_frame = take_limit(read_split(args.train), args.max_train_samples)
    validation_frame = take_limit(read_split(args.validation), args.max_validation_samples)
    test_frame = take_limit(read_split(args.test), args.max_test_samples)
    experiments = ("exp1", "exp2") if args.experiment == "all" else (args.experiment,)
    for name in experiments:
        train_experiment(name, args, train_frame, validation_frame, test_frame)


if __name__ == "__main__":
    main()
