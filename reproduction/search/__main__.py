"""Check both panels of Table 4 and Table 5 from the public CPU archive."""
from pathlib import Path
import subprocess
import sys

from .analysis.locked_tables import coverage_rows, table_text

ROOT = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise SystemExit("Run without -O so data assertions are enabled.")
    for args in [
        ["analysis/locked/verify.py"],
        ["analysis/prefix/code/checks.py", "tables/prefix.tex"],
        ["analysis/prefix/code/retention.py"],
        ["analysis/qwen/check.py"],
    ]:
        subprocess.run([sys.executable, "-B", *args], check=True, cwd=ROOT)
    if (ROOT / "tables/coverage.tex").read_text() != table_text(coverage_rows()):
        raise ValueError("Table 4 width comparison differs from archived hit counts.")
    print("Verified Table 4 (both panels) and Table 5.")


if __name__ == "__main__":
    main()
