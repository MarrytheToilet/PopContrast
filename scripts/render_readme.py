"""Export the manuscript's figure PDFs as high-resolution GitHub previews."""

import argparse
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    "popcontrast_overview": "overview",
    "marginal_single_column": "frequency",
    "ranks": "ranks",
    "budgets": "budgets",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", type=Path, default=ROOT / "paper/sigir2027/figures")
    parser.add_argument("--output", type=Path, default=ROOT / "assets/readme")
    args = parser.parse_args()
    paths = {args.figures / f"{stem}.pdf": name for stem, name in FIGURES.items()}
    for path in paths:
        if not path.is_file():
            parser.error(
                f"Missing {path.name}. Pass the source bundle's figures folder via --figures."
            )
    args.output.mkdir(exist_ok=True, parents=True)
    for path, name in paths.items():
        with fitz.open(path) as doc:
            page = doc[0]
            width = 2000 if name == "overview" else 1440
            image = page.get_pixmap(dpi=round(width * 72 / page.rect.width))
            image.save(str(args.output / f"{name}.png"))
            print(name, image.width, image.height)


if __name__ == "__main__":
    main()
