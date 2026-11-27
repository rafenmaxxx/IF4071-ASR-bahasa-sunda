import argparse

import pandas as pd
from jiwer import cer, wer

from asr_utils import ROOT_DIR, resolve_path, write_json


PREDICTION_FILES = {
    "zeroshot": "results/zeroshot_predictions.csv",
    "exp1": "results/exp1_predictions.csv",
    "exp2": "results/exp2_predictions.csv",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare ASR runs and prepare error-analysis samples.")
    parser.add_argument("--test", default="dataset/splits/test.csv")
    parser.add_argument("--output-dir", default="results")
    return parser.parse_args()


def read_predictions(experiment, relative_path, test):
    path = resolve_path(relative_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing predictions for {experiment}: {path}")
    predictions = pd.read_csv(path).rename(columns={"prediction": experiment})
    if "Segment_Path" not in predictions or experiment not in predictions:
        raise ValueError(f"Prediction file must contain Segment_Path and prediction columns: {path}")
    if predictions["Segment_Path"].duplicated().any():
        raise ValueError(f"Duplicate audio IDs found in prediction file: {path}")
    unexpected = ~predictions["Segment_Path"].isin(test["Segment_Path"])
    if unexpected.any():
        raise ValueError(f"Prediction file contains {int(unexpected.sum())} audio IDs outside the test split: {path}")
    predictions = predictions[["Segment_Path", experiment]]
    merged = test.merge(predictions, on="Segment_Path", how="left", validate="one_to_one")
    if merged[experiment].isna().any():
        missing_count = int(merged[experiment].isna().sum())
        raise ValueError(f"{experiment} is missing {missing_count} test predictions.")
    return merged


def score_frame(frame, hypothesis_column):
    references = frame["clean_text"].fillna("").astype(str).tolist()
    hypotheses = frame[hypothesis_column].fillna("").astype(str).tolist()
    return {
        "samples": len(frame),
        "wer": float(wer(references, hypotheses)) if references else None,
        "cer": float(cer(references, hypotheses)) if references else None,
    }


def grouped_scores(frame, group_column, experiment_columns):
    rows = []
    for group_value, subset in frame.groupby(group_column, dropna=False, sort=True):
        for experiment in experiment_columns:
            metrics = score_frame(subset, experiment)
            rows.append({
                "dimension": group_column,
                "group": "Unknown" if pd.isna(group_value) else group_value,
                "experiment": experiment,
                **metrics,
            })
    return rows


def select_error_samples(frame, best_model, experiment_columns):
    selected = frame.copy()
    selected["sample_wer"] = [
        float(wer([reference], [hypothesis]))
        for reference, hypothesis in zip(selected["clean_text"], selected[best_model])
    ]
    selected["sample_cer"] = [
        float(cer([reference], [hypothesis]))
        for reference, hypothesis in zip(selected["clean_text"], selected[best_model])
    ]
    selected = selected.sort_values(["sample_wer", "Segment_Path"], kind="stable").reset_index(drop=True)
    count = len(selected)
    if count <= 15:
        sample = selected
    else:
        ranges = [
            selected.iloc[:5],
            selected.iloc[max(0, count // 2 - 2):count // 2 + 3],
            selected.iloc[-5:],
        ]
        sample = pd.concat(ranges).drop_duplicates("Segment_Path")

    sample = sample.copy()
    sample["best_finetuned_model"] = best_model
    sample["review_category"] = ""
    sample["review_notes"] = ""
    columns = [
        column for column in (
            "File", "Segment_Path", "Speaker", "Source_Group", "Quality", "Environment",
            "clean_text", *experiment_columns, "sample_wer", "sample_cer",
            "best_finetuned_model", "review_category", "review_notes",
        ) if column in sample.columns
    ]
    return sample[columns]


def main():
    args = parse_args()
    test = pd.read_csv(resolve_path(args.test))
    required = {"Segment_Path", "clean_text", "Speaker"}
    missing = required - set(test.columns)
    if missing:
        raise ValueError(f"Test split is missing columns: {', '.join(sorted(missing))}")
    test["clean_text"] = test["clean_text"].fillna("").astype(str)

    frames = {
        name: read_predictions(name, path, test)
        for name, path in PREDICTION_FILES.items()
    }
    experiment_columns = list(PREDICTION_FILES)
    combined = test.copy()
    for experiment, frame in frames.items():
        combined = combined.merge(
            frame[["Segment_Path", experiment]],
            on="Segment_Path",
            how="left",
            validate="one_to_one",
        )

    comparisons = []
    for experiment in experiment_columns:
        comparisons.append({"experiment": experiment, **score_frame(combined, experiment)})
    comparisons.sort(key=lambda row: (row["wer"], row["cer"]))
    best_finetuned = min(("exp1", "exp2"), key=lambda name: (score_frame(combined, name)["wer"], score_frame(combined, name)["cer"]))

    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparisons).to_csv(output_dir / "experiment_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(select_error_samples(combined, best_finetuned, experiment_columns)).to_csv(
        output_dir / "error_analysis_samples.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    for dimension in ("Speaker", "Quality", "Environment", "Source_Group"):
        if dimension in combined:
            summary_rows.extend(grouped_scores(combined, dimension, experiment_columns))
    pd.DataFrame(summary_rows).to_csv(output_dir / "error_analysis_summary.csv", index=False, encoding="utf-8-sig")
    write_json("results/evaluation_summary.json", {
        "test_samples": len(combined),
        "best_finetuned_model_by_wer": best_finetuned,
        "comparisons": comparisons,
        "grouped_analysis_rows": len(summary_rows),
        "error_sample_count": min(15, len(combined)),
    })
    display_path = output_dir.relative_to(ROOT_DIR).as_posix() if output_dir.is_relative_to(ROOT_DIR) else output_dir
    print(f"Saved comparison and error analysis to {display_path}")


if __name__ == "__main__":
    main()
