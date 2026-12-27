"""Bundle the public code and optional numerical supplement from the research tree."""

import hashlib
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/reproduction/PopContrast_reproduction.zip"
PAPER = Path("paper/sigir2027")
GENREC = "fb4bd1a1832df0312580a705d3440d1988856e31"


def main():
    # Include working-tree changes without staging anything. Restrict the archive
    # to source directories, public inputs and previews, never runtime caches.
    public = (
        subprocess.check_output(
            [
                "git",
                "ls-files",
                "-z",
                "--cached",
                "--others",
                "--exclude-standard",
                "--",
                "README.md",
                "Makefile",
                ".gitattributes",
                ".gitignore",
                "requirements*.txt",
                "assets/diagrams",
                "assets/readme",
                "configs",
                "experiments",
                "popcontrast",
                "reproduction",
                "scripts",
            ],
            cwd=ROOT,
        )
        .decode()
        .split("\0")
    )
    paths = {Path(k) for k in public if k and (ROOT / k).is_file()}
    allowed = {".md", ".png", ".pdf", ".py", ".txt", ".json", ".csv", ".tex", ".jsonl"}
    for path in paths:
        if path.suffix not in allowed and path.name not in (
            "Makefile",
            ".gitattributes",
            ".gitignore",
        ):
            raise ValueError(f"Unexpected file type: {path}")
    if not (ROOT / PAPER / "analysis/manifest.json").is_file():
        raise SystemExit(
            "Build the supplement from the research tree with the numerical analysis files."
        )
    for pattern in (
        "analysis/*.py",
        "analysis/*.json",
        "analysis/*.csv",
        "analysis/locked/*.csv",
        "analysis/locked/*.json",
        "analysis/locked/*.py",
        "analysis/qwen/*.csv",
        "analysis/qwen/*.py",
        "analysis/qwen/*.json",
        "analysis/qwen/*.md",
        "analysis/qwen/ieee/*.csv",
        "analysis/qwen/ieee/*.json",
        "analysis/prefix/*.csv",
        "analysis/prefix/*.jsonl",
        "analysis/prefix/*.md",
        "analysis/prefix/code/*.py",
        "figures/overview/*.tex",
        "figures/overview/*.png",
        "tables/*.tex",
        "figures/*.pdf",
    ):
        paths.update(p.relative_to(ROOT) for p in (ROOT / PAPER).glob(pattern))
    files = {p.as_posix(): (ROOT / p).read_bytes() for p in paths}
    # Export the pinned upstream files, excluding local edits, data and weights.
    upstream = subprocess.check_output(
        [
            "git",
            "-C",
            "genrec",
            "archive",
            "--format=zip",
            GENREC,
            "--",
            "LICENSE",
            "README.md",
            "pyproject.toml",
            "genrec",
            "config/base.gin",
            "config/tiger/amazon",
        ],
        cwd=ROOT,
    )
    with ZipFile(BytesIO(upstream)) as archive:
        for entry in archive.infolist():
            if not entry.is_dir():
                files["genrec/" + entry.filename] = archive.read(entry)
    files["genrec/REVISION"] = (GENREC + "\n").encode()
    # Keep only analysis targets. No manuscript source, reviews or draft text.
    makefile = (ROOT / PAPER / "Makefile").read_text()
    guide = (ROOT / PAPER / "README.md").read_text()
    replay = guide[guide.index("## Replaying the paired search comparisons"):
                   guide.index("## Checking the reference and search comparisons")]
    files[str(PAPER / "README.md")] = (
        "# Numerical supplement\n\n"
        "See [the prefix study](analysis/prefix/reproduce.md) for TIGER and [the Qwen replay](analysis/qwen/protocol.md) for Table 5. "
        "Run the commands below from this directory. The optional target **make overview** "
        "rebuilds Figure 2 with XeLaTeX, Comic Neue, TeX Gyre Pagella Math and Fandol Kai.\n\n"
        + replay.replace("From the extracted manuscript directory, run", "Run")
    ).encode()
    files[str(PAPER / "Makefile")] = (
        ".PHONY: verify intervals tables plots overview\n"
        + "overview:\n\tpython3 -B analysis/overview_type.py\n"
        + "plots:\n"
        + makefile.split("\nplots:\n", 1)[1].split("# Needs", 1)[0]
        + "verify:\n"
        + makefile.split("\nverify:\n", 1)[1]
    ).encode()
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(OUT, "w", compression=ZIP_DEFLATED) as package:
        for name, data in sorted(files.items()):
            package.writestr("PopContrast/" + name, data)
    with ZipFile(OUT) as package:
        if package.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    print(f"{OUT}: {len(files)} files, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
