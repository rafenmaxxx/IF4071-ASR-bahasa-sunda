"""Offline analysis of existing predictions (no GPU, no jiwer required).

Reads results/*_predictions.csv and the split manifests, then writes
results/analysis_*.csv and results/training_log.json. The official WER/CER
(src/evaluate.py) are not modified; normalized variants are reported next to them.
"""

import ast
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from text_utils import normalize_sundanese_text


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
NOTEBOOK_PATH = ROOT_DIR / "notebook" / "colab_pipeline.ipynb"
EXPERIMENTS = ("zeroshot", "exp1", "exp2")
# Pembuka berbahasa Inggris yang kadang ditambahkan model pretrained, mis.
# "The transcription of the spoken Sundanese words is: ..."
PREAMBLE = re.compile(r"^\s*the\b[^:]{0,90}?(?:\bis\b|:)\s*:?\s*", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
DURATION_BINS = [0, 2, 5, 10, 30]
DURATION_LABELS = ["<=2 s", "2-5 s", "5-10 s", "10-30 s"]
FREQUENCY_LABELS = ["0 (tidak ada di train)", "1-2", "3-10", ">10"]


def align(reference, hypothesis):
    """Levenshtein alignment. Returns a list of (operation, ref_item, hyp_item)."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    table = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        table[i][0] = i
    for j in range(cols):
        table[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )
    i, j, operations = rows - 1, cols - 1, []
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            kind = "correct" if reference[i - 1] == hypothesis[j - 1] else "substitution"
            operations.append((kind, reference[i - 1], hypothesis[j - 1]))
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            operations.append(("deletion", reference[i - 1], ""))
            i -= 1
        else:
            operations.append(("insertion", "", hypothesis[j - 1]))
            j -= 1
    return operations[::-1]


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, ref_item in enumerate(reference, 1):
        current = [i]
        for j, hyp_item in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (ref_item != hyp_item)))
        previous = current
    return previous[-1]


def squeeze(text):
    """Collapse whitespace the same way jiwer's default transforms do."""
    return " ".join(str(text).split())


def error_rates(references, hypotheses):
    """Corpus-level WER and CER (total edits / total reference length)."""
    word_edits = word_total = char_edits = char_total = 0
    for reference, hypothesis in zip(references, hypotheses):
        reference, hypothesis = squeeze(reference), squeeze(hypothesis)
        word_edits += edit_distance(reference.split(), hypothesis.split())
        word_total += len(reference.split())
        char_edits += edit_distance(reference, hypothesis)
        char_total += len(reference)
    return (
        word_edits / word_total if word_total else float("nan"),
        char_edits / char_total if char_total else float("nan"),
    )


def load_predictions():
    test = pd.read_csv(ROOT_DIR / "dataset" / "splits" / "test.csv")
    test["clean_text"] = test["clean_text"].fillna("").astype(str)
    for name in EXPERIMENTS:
        path = RESULTS_DIR / f"{name}_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Prediction file not found: {path}")
        frame = pd.read_csv(path)[["Segment_Path", "prediction"]].rename(columns={"prediction": name})
        test = test.merge(frame, on="Segment_Path", how="left", validate="one_to_one")
        if test[name].isna().all():
            raise ValueError(f"{path} does not match the test split.")
        test[name] = test[name].fillna("").astype(str)
    return test


def compute_variant_rows(name, references, raw_hypotheses, extra_fields=None):
    """Compute raw, normalized, and normalized_no_preamble metrics for one experiment."""
    rows = []
    normalized = [normalize_sundanese_text(text) for text in raw_hypotheses]
    stripped = [normalize_sundanese_text(PREAMBLE.sub("", text)) for text in raw_hypotheses]
    preambles = sum(bool(PREAMBLE.match(text)) for text in raw_hypotheses)
    cjk_count = sum(bool(CJK_RE.search(text)) for text in raw_hypotheses)
    ref_words = sum(len(squeeze(text).split()) for text in references)
    for variant, hypotheses in (("raw", raw_hypotheses), ("normalized", normalized), ("normalized_no_preamble", stripped)):
        wer, cer = error_rates(references, hypotheses)
        counts = Counter()
        exact = spacing_only = 0
        for reference, hypothesis in zip(references, hypotheses):
            reference, hypothesis = squeeze(reference), squeeze(hypothesis)
            counts.update(op for op, _, _ in align(reference.split(), hypothesis.split()))
            if reference == hypothesis:
                exact += 1
            elif re.sub(r"[\s-]", "", reference) == re.sub(r"[\s-]", "", hypothesis):
                spacing_only += 1
        record = {
            "experiment": name, "variant": variant, "samples": len(references), "wer": wer, "cer": cer,
            "substitutions": counts["substitution"], "deletions": counts["deletion"],
            "insertions": counts["insertion"],
            "ref_words": ref_words,
            "exact_utterances": exact, "spacing_only_utterances": spacing_only,
            "preamble_count": preambles,
        }
        if extra_fields is not None:
            record["cjk_utterances"] = cjk_count
            record.update(extra_fields)
        rows.append(record)
    return rows


def overall_metrics(test):
    rows = []
    references = test["clean_text"].tolist()
    for name in EXPERIMENTS:
        rows.extend(compute_variant_rows(name, references, test[name].tolist()))
    return pd.DataFrame(rows)


def group_metrics(test):
    frame = test.copy()
    frame["Duration_Bucket"] = pd.cut(frame["Segment_Duration"], DURATION_BINS, labels=DURATION_LABELS).astype(str)
    rows = []
    for dimension in ("Speaker", "Gender", "Topic", "Quality", "Source_Group", "Duration_Bucket"):
        for group, subset in frame.groupby(dimension, sort=True):
            for name in EXPERIMENTS:
                wer, cer = error_rates(subset["clean_text"], subset[name])
                rows.append({
                    "dimension": dimension, "group": group, "experiment": name,
                    "samples": len(subset), "wer": wer, "cer": cer,
                })
    return pd.DataFrame(rows)


def word_analysis(test, top=15):
    train = pd.read_csv(ROOT_DIR / "dataset" / "splits" / "train.csv")
    train_counts = Counter(" ".join(train["clean_text"].fillna("").astype(str)).split())

    def bucket(word):
        count = train_counts[word]
        if count == 0:
            return FREQUENCY_LABELS[0]
        if count <= 2:
            return FREQUENCY_LABELS[1]
        return FREQUENCY_LABELS[2] if count <= 10 else FREQUENCY_LABELS[3]

    confusion_rows, word_rows, frequency_rows = [], [], []
    for name in EXPERIMENTS:
        pairs = Counter()
        totals, wrong = Counter(), Counter()
        bucket_total, bucket_correct = Counter(), Counter()
        for reference, hypothesis in zip(test["clean_text"], test[name]):
            hypothesis = normalize_sundanese_text(PREAMBLE.sub("", hypothesis))
            for operation, ref_word, hyp_word in align(reference.split(), hypothesis.split()):
                if operation != "correct":
                    pairs[(operation, ref_word, hyp_word)] += 1
                if operation == "insertion":
                    continue
                totals[ref_word] += 1
                bucket_total[bucket(ref_word)] += 1
                if operation == "correct":
                    bucket_correct[bucket(ref_word)] += 1
                else:
                    wrong[ref_word] += 1
        for operation in ("substitution", "deletion", "insertion"):
            selected = sorted(
                ((key, count) for key, count in pairs.items() if key[0] == operation),
                key=lambda item: (-item[1], item[0]),
            )[:top]
            for (_, ref_word, hyp_word), count in selected:
                confusion_rows.append({
                    "experiment": name, "type": operation, "reference": ref_word,
                    "prediction": hyp_word, "count": count,
                })
        for word, count in sorted(wrong.items(), key=lambda item: (-item[1], item[0]))[:top]:
            word_rows.append({
                "experiment": name, "word": word, "errors": count, "occurrences": totals[word],
                "error_share": count / totals[word], "train_count": train_counts[word],
            })
        for label in FREQUENCY_LABELS:
            if bucket_total[label]:
                frequency_rows.append({
                    "train_frequency": label, "experiment": name, "ref_words": bucket_total[label],
                    "correct": bucket_correct[label],
                    "error_share": 1 - bucket_correct[label] / bucket_total[label],
                })
    return pd.DataFrame(confusion_rows), pd.DataFrame(word_rows), pd.DataFrame(frequency_rows)


def scored_rows(subset, category):
    rows = []
    for row in subset.to_dict("records"):
        for name in EXPERIMENTS:
            wer, cer = error_rates([row["clean_text"]], [row[name]])
            rows.append({
                "category": category, "Segment_Path": row["Segment_Path"], "Speaker": row["Speaker"],
                "Quality": row["Quality"], "reference": row["clean_text"], "experiment": name,
                "prediction": row[name], "wer": wer, "cer": cer,
            })
    return rows


def select_examples(test):
    """Two best, two median and two worst utterances (>= 5 words), ranked by Exp 2 WER."""
    frame = test[test["clean_text"].str.split().str.len() >= 5].copy()
    frame["rank_wer"] = [error_rates([r], [h])[0] for r, h in zip(frame["clean_text"], frame["exp2"])]
    frame["words"] = frame["clean_text"].str.split().str.len()
    frame = frame.sort_values(["rank_wer", "words", "Segment_Path"], ascending=[True, False, True])
    middle = len(frame) // 2
    rows = []
    for category, subset in (
        ("terbaik", frame.head(2)),
        ("median", frame.iloc[middle - 1:middle + 1]),
        ("terburuk", frame.tail(2).iloc[::-1]),
    ):
        rows.extend(scored_rows(subset, category))
    return pd.DataFrame(rows)


def number_examples(test, limit=4):
    """Utterances where digits appear on either side (spoken vs written form)."""
    mask = test["clean_text"].str.contains(r"\d")
    for name in EXPERIMENTS:
        mask |= test[name].str.contains(r"\d")
    subset = test[mask].sort_values("Segment_Path")
    return pd.DataFrame(scored_rows(subset.head(limit), "angka")), int(mask.sum())


def notebook_outputs():
    if not NOTEBOOK_PATH.is_file():
        return []
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return [
        "".join("".join(output.get("text", [])) for output in cell.get("outputs", []))
        for cell in notebook["cells"] if cell.get("cell_type") == "code"
    ]


def training_log():
    """Per-epoch losses and environment details.

    Prefers the values saved by train_lora.py. For runs made before those fields
    were saved, they are recovered from the notebook cell outputs, and only if the
    best validation loss there matches the saved metrics file.
    """
    outputs = notebook_outputs()
    everything = "\n".join(outputs)
    log_path = RESULTS_DIR / "training_log.json"
    existing_log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else {}
    log = {"environment": existing_log.get("environment", {}), "experiments": {}}
    gpu = re.search(r"Detected GPU: (.+?) \(([\d.]+) GB VRAM\)", everything)
    if gpu:
        log["environment"].update(gpu=gpu.group(1), vram_gb=float(gpu.group(2)))
    versions = re.search(r"Versions -> (.+)", everything)
    if versions:
        log["environment"]["versions"] = dict(item.split("=", 1) for item in versions.group(1).strip().split(", "))

    for name in ("exp1", "exp2"):
        path = RESULTS_DIR / f"{name}_training_metrics.json"
        if not path.is_file():
            continue
        metrics = json.loads(path.read_text(encoding="utf-8"))
        history = metrics.get("log_history")
        source = "training_metrics"
        text = next((out for out in outputs if f"--experiment {name} " in out and "train_runtime" in out), "")
        if not history:
            history = [ast.literal_eval(item) for item in re.findall(r"\{'(?:loss|eval_loss|train_runtime)'[^{}]*\}", text)]
            source = "notebook_output"
        epochs, runtime = {}, metrics.get("train_runtime")
        for entry in history:
            if "train_runtime" in entry:
                runtime = float(entry["train_runtime"])
                continue
            if "epoch" not in entry:
                continue
            record = epochs.setdefault(round(float(entry["epoch"])), {})
            if "loss" in entry:
                record["train_loss_logged"] = float(entry["loss"])
            if "eval_loss" in entry:
                record["eval_loss"] = float(entry["eval_loss"])
        losses = [record["eval_loss"] for record in epochs.values() if "eval_loss" in record]
        if not losses or abs(min(losses) - float(metrics["eval_loss"])) > 1e-3:
            cached = existing_log.get("experiments", {}).get(name)
            if cached:
                log["experiments"][name] = cached
            else:
                print(f"Training log for {name} unavailable or inconsistent with {path.name}; skipped.")
            continue
        trainable = metrics.get("trainable_parameters")
        if trainable is None:
            match = re.search(r"trainable params: ([\d,]+)", text)
            trainable = int(match.group(1).replace(",", "")) if match else None
        log["experiments"][name] = {
            "source": source,
            "train_runtime_seconds": float(runtime) if runtime else None,
            "trainable_parameters": trainable,
            "best_epoch": min((e for e in epochs if "eval_loss" in epochs[e]), key=lambda e: epochs[e]["eval_loss"]),
            "epochs": [{"epoch": epoch, **epochs[epoch]} for epoch in sorted(epochs)],
        }
        if metrics.get("gpu"):
            log["environment"]["gpu"] = metrics["gpu"]
    return log


def extra_experiment_label(name):
    if name == "zeroshot":
        return "Zero-shot (Prompt 3)"
    if name == "zeroshot_prompt1":
        return "Zero-shot (Prompt 1)"
    if name == "exp1":
        return "Exp 1 (Greedy)"
    if name == "exp2":
        return "Exp 2 (Greedy)"
    match = re.match(r"^(exp\d+)_beam(\d+)(.*)$", name)
    if match:
        base, beams, suffix = match.groups()
        extra = suffix.replace("_", " ").strip()
        label = f"{base.replace('exp', 'Exp ')} (Beam {beams}"
        return f"{label}, {extra})" if extra else f"{label})"
    return name


def discover_extra_experiments():
    """Find prediction CSVs for additional prompt/decoding experiments."""
    found = []
    zs_p1 = RESULTS_DIR / "zeroshot_prompt1_predictions.csv"
    if zs_p1.is_file():
        found.append(("zeroshot_prompt1", zs_p1))
    beam_paths = sorted(
        list(RESULTS_DIR.glob("exp2_beam*_predictions.csv")) + list(RESULTS_DIR.glob("exp1_beam*_predictions.csv")),
        key=lambda p: (p.name[:4], int(m.group(1)) if (m := re.search(r"beam(\d+)", p.name)) else 0, p.name),
    )
    for path in beam_paths:
        name = path.name[: -len("_predictions.csv")]
        found.append((name, path))
    return found


def read_timing_meta(name, pred_frame):
    metrics_path = RESULTS_DIR / f"{name}_metrics.json"
    if metrics_path.is_file():
        meta = json.loads(metrics_path.read_text(encoding="utf-8"))
        if meta.get("total_seconds") is not None:
            return float(meta["total_seconds"]), meta.get("seconds_per_sample")
    if "latency_seconds" in pred_frame.columns and pred_frame["latency_seconds"].notna().any():
        total = float(pred_frame["latency_seconds"].sum())
        return round(total, 3), round(total / len(pred_frame), 4)
    return None, None


def compare_beam_utterances(test, base_name, beam_name, limit=6):
    """Compare utterance-level WER between greedy baseline and a beam search run."""
    improved = worsened = unchanged = 0
    changed_rows = []
    for row in test.itertuples(index=False):
        ref = row.clean_text
        base_hyp = getattr(row, base_name)
        beam_hyp = getattr(row, beam_name)
        base_wer, _ = error_rates([ref], [base_hyp])
        beam_wer, _ = error_rates([ref], [beam_hyp])
        if beam_wer < base_wer - 1e-9:
            improved += 1
        elif beam_wer > base_wer + 1e-9:
            worsened += 1
        else:
            unchanged += 1
        if squeeze(base_hyp) != squeeze(beam_hyp):
            changed_rows.append({
                "Segment_Path": row.Segment_Path,
                "Speaker": row.Speaker,
                "reference": ref,
                "greedy": base_hyp,
                "beam": beam_hyp,
                "greedy_wer": round(base_wer, 4),
                "beam_wer": round(beam_wer, 4),
                "delta_wer": round(beam_wer - base_wer, 4),
            })
    changed_rows.sort(key=lambda item: (item["delta_wer"], item["Segment_Path"]))
    half = max(1, limit // 2)
    selected = changed_rows[:half] + (changed_rows[-half:] if len(changed_rows) > half else [])
    seen = set()
    deduped = []
    for item in selected:
        if item["Segment_Path"] not in seen:
            seen.add(item["Segment_Path"])
            deduped.append(item)
    return {
        "base": base_name,
        "beam": beam_name,
        "improved_utterances": improved,
        "worsened_utterances": worsened,
        "unchanged_wer_utterances": unchanged,
        "text_changed_utterances": len(changed_rows),
        "examples": deduped[:limit],
    }


def run_extra_analysis(base_test):
    extra_items = discover_extra_experiments()
    if not extra_items:
        return None
    merged = base_test.copy()
    timings = {}
    all_names = ["zeroshot"]
    for name, path in extra_items:
        if name.startswith("zeroshot_"):
            all_names.append(name)
    all_names.extend(["exp1", "exp2"])
    for name, path in extra_items:
        if not name.startswith("zeroshot_"):
            all_names.append(name)

    for name, path in extra_items:
        frame = pd.read_csv(path)
        timings[name] = read_timing_meta(name, frame)
        pred_col = frame[["Segment_Path", "prediction"]].rename(columns={"prediction": name})
        merged = merged.merge(pred_col, on="Segment_Path", how="left", validate="one_to_one")
        merged[name] = merged[name].fillna("").astype(str)

    references = merged["clean_text"].tolist()
    comp_rows = []
    for name in all_names:
        total_sec, sec_per_sample = timings.get(name, (None, None))
        comp_rows.extend(compute_variant_rows(
            name,
            references,
            merged[name].tolist(),
            extra_fields={
                "label": extra_experiment_label(name),
                "total_seconds": total_sec,
                "seconds_per_sample": sec_per_sample,
            },
        ))
    comp_df = pd.DataFrame(comp_rows)

    speaker_rows = []
    for speaker, subset in merged.groupby("Speaker", sort=True):
        for name in all_names:
            wer, cer = error_rates(subset["clean_text"], subset[name])
            speaker_rows.append({
                "Speaker": speaker,
                "experiment": name,
                "label": extra_experiment_label(name),
                "samples": len(subset),
                "wer": wer,
                "cer": cer,
            })
    speaker_df = pd.DataFrame(speaker_rows)

    raw_map = comp_df[comp_df["variant"] == "raw"].set_index("experiment")
    no_pre_map = comp_df[comp_df["variant"] == "normalized_no_preamble"].set_index("experiment")
    summary = {"experiments": all_names, "deltas": {}, "beam_comparisons": []}
    if "zeroshot_prompt1" in raw_map.index:
        summary["deltas"]["zeroshot_prompt1_vs_prompt3"] = {
            "wer_raw_diff": float(raw_map.loc["zeroshot_prompt1", "wer"] - raw_map.loc["zeroshot", "wer"]),
            "cer_raw_diff": float(raw_map.loc["zeroshot_prompt1", "cer"] - raw_map.loc["zeroshot", "cer"]),
            "wer_clean_diff": float(no_pre_map.loc["zeroshot_prompt1", "wer"] - no_pre_map.loc["zeroshot", "wer"]),
            "preamble_prompt3": int(raw_map.loc["zeroshot", "preamble_count"]),
            "preamble_prompt1": int(raw_map.loc["zeroshot_prompt1", "preamble_count"]),
            "cjk_prompt3": int(raw_map.loc["zeroshot", "cjk_utterances"]),
            "cjk_prompt1": int(raw_map.loc["zeroshot_prompt1", "cjk_utterances"]),
        }
    for name, _ in extra_items:
        if name.startswith("exp2_beam") and name in raw_map.index:
            diff_info = compare_beam_utterances(merged, "exp2", name)
            diff_info["wer_raw_diff"] = float(raw_map.loc[name, "wer"] - raw_map.loc["exp2", "wer"])
            diff_info["cer_raw_diff"] = float(raw_map.loc[name, "cer"] - raw_map.loc["exp2", "cer"])
            diff_info["seconds_per_sample"] = timings.get(name, (None, None))[1]
            summary["beam_comparisons"].append(diff_info)

    comp_df.to_csv(RESULTS_DIR / "new_experiments_comparison.csv", index=False, encoding="utf-8-sig")
    speaker_df.to_csv(RESULTS_DIR / "new_experiments_by_speaker.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / "new_experiments_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"comparison": comp_df, "by_speaker": speaker_df, "summary": summary}


def run_analysis(verbose=False):
    test = load_predictions()
    confusions, words, frequency = word_analysis(test)
    numbers, number_count = number_examples(test)
    tables = {
        "metrics": overall_metrics(test),
        "by_group": group_metrics(test),
        "confusions": confusions,
        "hard_words": words,
        "word_frequency": frequency,
        "examples": select_examples(test),
        "numbers": numbers,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(RESULTS_DIR / f"analysis_{name}.csv", index=False, encoding="utf-8-sig")
    log = training_log()
    (RESULTS_DIR / "training_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    tables["training_log"] = log
    tables["number_utterances"] = number_count
    extra = run_extra_analysis(test)
    if extra is not None:
        tables["extra"] = extra
    if verbose:
        for name in ("metrics", "word_frequency"):
            print(f"\n== {name}\n{tables[name].to_string(index=False)}")
        if extra is not None:
            raw_extra = extra["comparison"][extra["comparison"]["variant"] == "raw"]
            print("\n== new_experiments_comparison (raw)\n" + raw_extra[["experiment", "label", "wer", "cer", "preamble_count", "cjk_utterances", "seconds_per_sample"]].to_string(index=False))
    return tables


if __name__ == "__main__":
    run_analysis(verbose=True)
    print(f"\nAnalysis files written to {RESULTS_DIR}")
