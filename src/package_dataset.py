import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from asr_utils import ROOT_DIR, resolve_path


def parse_args():
    parser = argparse.ArgumentParser(description="Package audio segments and split manifests for a GPU environment.")
    parser.add_argument("--audio-dir", default="dataset/audio_segments")
    parser.add_argument("--splits-dir", default="dataset/splits")
    parser.add_argument("--output", default="audio_segments.zip")
    parser.add_argument("--include-metadata", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    audio_dir = resolve_path(args.audio_dir)
    splits_dir = resolve_path(args.splits_dir)
    required_splits = [splits_dir / name for name in ("train.csv", "val.csv", "test.csv")]
    missing = [path for path in [audio_dir, *required_splits] if not path.exists()]
    if missing:
        raise FileNotFoundError("Required dataset files are missing: " + ", ".join(str(path) for path in missing))

    output_path = resolve_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_path, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(audio_dir.rglob("*.wav")):
            archive.write(path, Path("audio_segments") / path.relative_to(audio_dir))
        for path in required_splits:
            archive.write(path, Path("splits") / path.name)
        summary = splits_dir / "split_summary.md"
        if summary.is_file():
            archive.write(summary, Path("splits") / summary.name)
        metadata = resolve_path("dataset/metadata_combined.csv")
        if args.include_metadata and metadata.is_file():
            archive.write(metadata, Path("metadata_combined.csv"))

    print(f"Dataset archive created at {output_path}")


if __name__ == "__main__":
    main()
