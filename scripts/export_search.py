"""Export the paper's search checks without releasing the manuscript or private inputs."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "paper/sigir2027"
DEST = ROOT / "reproduction/search"

# Explicitly enumerate public code, histograms, summary tables and model fingerprints.
MANIFEST = {
    "tables": "prefix.tex coverage.tex transfer.tex",
    "analysis": "locked_tables.py",
    "analysis/prefix": (
        "allocations.csv finite.jsonl parity.csv protocol.md reference_check.csv "
        "reproduce.md results.csv retention.csv sensitivity.csv total.csv"
    ),
    "analysis/prefix/code": (
        "allocate.py checks.py display.py finite.py finite_summary.py prefix_cache.py "
        "prefix_select.py reference_check.py replay.py report.py retention.py "
        "sensitivity.py stage.py validate_paths.py"
    ),
    "analysis/qwen": "audit.json check.py evaluate.py paired.csv protocol.md results.csv score.py",
    "analysis/qwen/ieee": "audit.json paired.csv results.csv",
    "analysis/locked": (
        "joint_outcomes.csv interaction.csv locked.csv isd_pairs.csv parity_groups.csv "
        "parity.csv refill.csv timing.json tuning.csv validation.csv provenance.json verify.py"
    ),
}


def export(check):
    expected = {Path(folder) / name for folder, names in MANIFEST.items() for name in names.split()}
    for rel in sorted(expected):
        text = (SOURCE / rel).read_text(encoding="utf-8")
        if check:
            if (DEST / rel).read_text(encoding="utf-8") != text:
                raise ValueError(f"Search release is out of date: {rel}")
        else:
            (DEST / rel).parent.mkdir(parents=True, exist_ok=True)
            (DEST / rel).write_text(text, encoding="utf-8")
    for subfolder in ("tables", "analysis"):
        for f in (DEST / subfolder).rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.relative_to(DEST) not in expected:
                raise ValueError(f"Unexpected file in search release: {f}")
    print(f"Checked {len(expected)} search files." if check else f"Exported {len(expected)} search files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    export(parser.parse_args().check)
