import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from asr_utils import ROOT_DIR, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Package audio segments and split manifests for a GPU environment.")
    parser.add_argument("--audio-dir", default="dataset/audio_segments")
    parser.add_argument("--splits-dir", default="dataset/splits")
    parser.add_argument("--output", default="audio_segments.zip")
    parser.add_argument("--include-metadata", action="store_true")
    return parser.parse_args()


def collect_split_audio_paths(audio_dir, split_files):
    referenced = set()
    for split_path in split_files:
        frame = pd.read_csv(split_path)
        for rel in frame["Segment_Path"].dropna().astype(str):
            resolved = resolve_path(rel)
            if not resolved.is_file():
                raise FileNotFoundError(f"Audio segment referenced by {split_path.name} is missing: {resolved}")
            referenced.add(resolved)
    return sorted(referenced)


def main():
    args = parse_args()
    audio_dir = resolve_path(args.audio_dir)
    splits_dir = resolve_path(args.splits_dir)
    required_splits = [splits_dir / name for name in ("train.csv", "val.csv", "test.csv")]
    missing = [path for path in [audio_dir, *required_splits] if not path.exists()]
    if missing:
        raise FileNotFoundError("Required dataset files are missing: " + ", ".join(str(path) for path in missing))

    audio_paths = collect_split_audio_paths(audio_dir, required_splits)
    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in audio_paths:
            arcname = Path("audio_segments") / path.relative_to(audio_dir) if path.is_relative_to(audio_dir) else Path("audio_segments") / path.name
            archive.write(path, arcname)
        for path in required_splits:
            archive.write(path, Path("splits") / path.name)
        summary = splits_dir / "split_summary.md"
        if summary.is_file():
            archive.write(summary, Path("splits") / summary.name)
        metadata = resolve_path("dataset/metadata_combined.csv")
        if args.include_metadata and metadata.is_file():
            archive.write(metadata, Path("metadata_combined.csv"))

    print(f"Dataset archive created at {output_path} ({len(audio_paths)} audio files)")


if __name__ == "__main__":
    main()
