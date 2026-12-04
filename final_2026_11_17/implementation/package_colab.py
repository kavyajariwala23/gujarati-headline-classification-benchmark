"""Package the frozen, hash-checked SHC experiment for Colab upload."""

from pathlib import Path
import zipfile

ROOT = Path(r"D:\College\SEM7\NLP_Research")
HERE = Path(__file__).resolve().parent
FILES = [
    "dataset/author_shc/Gujarati_SHC_Train.csv",
    "dataset/author_shc/Gujarati_SHC_Valid.csv",
    "dataset/author_shc/Gujarati_SHC_Test.csv",
    "implementation/part1_2026-10-18/subsets.json",
    "implementation/part1_2026-10-18/eval_manifest.json",
    "research/paper_draft_v5_2026-10-28/audit_output/tokenizer_audit.json",
]
RUNNER = [
    "encoder_sweep_schedule.json",
    "run_scheduled_encoder_job.py",
    "transformer_pilot.py",
]

def main() -> None:
    target = HERE / "shc_colab_run_bundle.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for relative in FILES:
            source = ROOT / relative
            if not source.is_file():
                raise FileNotFoundError(source)
            archive.write(source, f"project/{relative.replace(chr(92), '/')}")
        for name in RUNNER:
            source = ROOT / "implementation/part10_2026-11-15" / name
            archive.write(source, f"runner/{name}")
        archive.write(HERE / "colab_sweep.py", "runner/colab_sweep.py")
    print(target, target.stat().st_size)

if __name__ == "__main__":
    main()
