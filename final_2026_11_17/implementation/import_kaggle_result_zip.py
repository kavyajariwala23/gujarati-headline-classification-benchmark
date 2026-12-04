"""Import a Kaggle result ZIP without replacing conflicting evidence files."""

import argparse
import hashlib
import zipfile
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--results-dir", required=True, type=Path)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    added = matched = 0
    with zipfile.ZipFile(args.archive) as bundle:
        names = bundle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Archive contains duplicate names")
        for name in names:
            path = Path(name)
            if path.name != name or path.suffix not in {".json", ".csv"}:
                raise ValueError(f"Unexpected archive member: {name}")
            if not (name.startswith("indicbertv2_seed") or name.startswith("mbert_seed")):
                raise ValueError(f"Unexpected job name: {name}")
            contents = bundle.read(name)
            destination = args.results_dir / name
            if destination.exists():
                if sha256(destination.read_bytes()) != sha256(contents):
                    raise ValueError(f"Conflicting result: {destination}")
                matched += 1
            else:
                destination.write_bytes(contents)
                added += 1
    print(f"Imported {added} files; matched {matched} existing files from {args.archive}")


if __name__ == "__main__":
    main()
