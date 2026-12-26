"""Reselect PopContrast-G on validation, score the held-out lists and trace ISD hits."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
# In manuscript order. Keep this module usable with the standard library alone.
FIXED = {
    "TIGER / Beauty": "beauty_s1_l3_fast/evaluation",
    "TIGER / Clothing": "clothing_s1_l3_fast/evaluation",
    "TIGER / Sports": "sports_s1_l3/evaluation",
    "TIGER / Toys": "toys_s1_l3/evaluation",
    "TIGER / ML-1M": "ml1m_s1_l4/evaluation",
    "TIGER / Games": "games2023_s1_l4/evaluation",
    "Qwen2.5-1.5B / Beauty": "lcrec_qwen1p5b_beauty_s1_compact/evaluation",
    "Qwen2.5-3B / Beauty": "lcrec_qwen3b_beauty_s1_compact/evaluation_fp32",
    "SmolLM2 / Clothing": "lcrec_smollm360m_clothing_s1/evaluation_fp32",
    "SmolLM2 / Games": "lcrec_smollm360m_games2023_s1/evaluation",
}
SEARCH = ("Beauty", "Sports", "Toys")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select(valid):
    """Same users for each beta. Compare hit counts with an integer recall floor."""
    if set(valid) != set(GRID):
        raise ValueError("Incomplete validation grid")
    floor = 95 * valid[0]["hits"]
    return max(
        (b for b, v in valid.items() if 100 * v["hits"] >= floor),
        key=lambda b: (valid[b]["tail_hits"], valid[b]["hits"], -b),
    )


def replay(rows):
    groups = defaultdict(dict)
    for record in rows:
        name, split = record["setting"], record["split"]
        beta = float(record["beta"])
        group = groups[name, split]
        if split not in ("valid", "test") or beta not in GRID or beta in group:
            raise ValueError(f"Invalid or duplicate row for {name} {split} {beta}")
        group[beta] = {
            k: int(v) for k, v in record.items() if k not in ("setting", "split", "beta")
        }
    results = []
    for name in dict.fromkeys(k[0] for k in groups):
        valid = groups[name, "valid"]
        beta = select(valid)
        test = groups[name, "test"]
        isd = name in SEARCH
        if set(test) != ({0, beta} if isd else set(GRID)):
            raise ValueError(f"Test grid does not match the protocol for {name}")
        for grid, n in [(valid, 1000 if isd else 5000), (test, 7000 if isd else 5000)]:
            raw = grid[0]
            for b, r in grid.items():
                tail, hits = r["tail_users"], r["tail_hits"]
                if not (
                    r["users"] == n
                    and 0 < tail == raw["tail_users"] < n
                    and 0 <= hits <= r["retrieved"] == raw["retrieved"] <= tail
                    and 0 <= r["hits"] - hits <= n - tail
                    and 0 <= r["lost"] <= raw["tail_hits"]
                    and 0 <= r["gained"] <= raw["retrieved"] - raw["tail_hits"]
                    and hits == raw["tail_hits"] + r["gained"] - r["lost"]
                ):
                    raise ValueError(f"Inconsistent paired counts for {name} at beta={b}")
        raw, final = test[0], test[beta]
        delta = final["hits"] - raw["hits"]
        results.append(
            dict(
                setting=name,
                beta=beta,
                users=raw["users"],
                tail_users=raw["tail_users"],
                retrieved=raw["retrieved"],
                before=raw["tail_hits"],
                after=final["tail_hits"],
                gained=final["gained"],
                lost=final["lost"],
                head_delta=delta - final["gained"] + final["lost"],
                overall_pp=round(100 * delta / raw["users"], 4),
            )
        )
    return results


def trace(rows, results):
    """Recount fusion gains at the same weights and on the same ISD pool."""
    if {r["dataset"] for r in rows} != {r["setting"] for r in results}:
        raise ValueError("Rank and search datasets differ")
    bands = []
    for result in results:
        name = result["setting"]
        ranks = [r for r in rows if r["dataset"] == name]
        if any(
            min(int(r[k]) for k in ("before", "after", "raw_rank", "g_rank")) < 1
            or r["group"] not in ("shared", "isd_only")
            for r in ranks
        ):
            raise ValueError(f"Invalid rank or origin for {name}")
        before = [r for r in ranks if int(r["before"]) <= 10]
        gains = [r for r in ranks if int(r["before"]) > 10 >= int(r["after"])]
        losses = [r for r in before if int(r["after"]) > 10]
        if (len(ranks), len(before), len(gains), len(losses)) != (
            result["retrieved"],
            result["before"],
            result["gained"],
            result["lost"],
        ):
            raise ValueError(f"Rank transitions disagree with aggregate counts for {name}")
        for label, lo, hi in [("11-15", 11, 15), ("16+", 16, float("inf"))]:
            subset = [r for r in ranks if r["group"] == "isd_only" and lo <= int(r["before"]) <= hi]
            bands.append(
                dict(
                    dataset=name,
                    fusion_rank=label,
                    targets=len(subset),
                    recovered=sum(int(r["after"]) <= 10 for r in subset),
                )
            )
    return bands


def table(rows):
    lines = [
        "| Model / dataset | β | Retrieved | Tail hits | Tail R@10 | Δ overall |",
        "|:--|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        n, a, b = r["tail_users"], r["before"], r["after"]
        hits = f"**{b}**" if b > a else str(b)
        lines.append(
            f"| {r['setting']} | {r['beta']:g} | {r['retrieved']} | {a} → {hits} | "
            f"{100 * a / n:.2f}% → {100 * b / n:.2f}% | {r['overall_pp']:+.2f} pp |"
        )
    return "\n".join(lines)


def report(source, output, check=False):
    fixed = replay(read_csv(source / "fixed.csv")) if (source / "fixed.csv").exists() else []
    search = replay(read_csv(source / "search.csv")) if (source / "search.csv").exists() else []
    bands = trace(read_csv(source / "ranks.csv"), search) if search else []
    if not fixed and not search:
        raise ValueError(f"No inputs found in {source}")
    if check:
        if [r["setting"] for r in fixed] != list(FIXED) or [r["setting"] for r in search] != list(
            SEARCH
        ):
            raise ValueError("Missing or unexpected settings in the reference snapshot")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for rows in (fixed, search):
            if table(rows) not in readme:
                raise ValueError("README table does not match the replay")
    for name, rows in (("fixed", fixed), ("search", search)):
        if rows:
            print(f"\n{name.upper()}\n{table(rows)}")
            write_csv(output / f"{name}.csv", rows)
    if fixed:
        print(
            "Tail recall improved in",
            sum(r["after"] > r["before"] for r in fixed),
            "of",
            len(fixed),
        )
    if search:
        write_csv(output / "rank_bands.csv", bands)
        gains, losses = (sum(r[k] for r in search) for k in ("gained", "lost"))
        print(f"ISD tail hits: {gains} gained, {losses} lost, net {gains - losses:+d}")
        for label in ("11-15", "16+"):
            subset = [r for r in bands if r["fusion_rank"] == label]
            print(
                f"Newly retrieved, ranks {label}: "
                f"{sum(r['recovered'] for r in subset)}/{sum(r['targets'] for r in subset)} recovered"
            )
    print(f"\nWrote results to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/quick")
    parser.add_argument("--check", action="store_true", help="Also compare the two README tables")
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(DATA):
        parser.error("Choose an output folder outside the reference data")
    report(DATA, args.output, args.check)
