"""Build the small replay inputs from validation and test predictions."""

import json
from pathlib import Path

import numpy as np

from .quick import FIXED, GRID, ROOT, SEARCH, replay, write_csv

BUNDLES = ROOT / "results/benchmark/data"


def read(path):
    return json.loads(path.read_text())


def counts(folder, split, setting, data, selected, compact=None):
    isd = setting in SEARCH
    filename = f"{split}_predictions.npz" if isd else f"{split}_top10.npz"
    path = folder / filename
    if not path.exists() and compact:
        path = compact / filename
    with np.load(path) as z:
        idx, y = z["indices"], z["targets"]
        if len(np.unique(idx)) != len(y) or not np.array_equal(y, data[split + "_target"][idx]):
            raise ValueError(f"Predictions and split disagree in {path}")
        # Earlier archived runs store the methods in one compressed array.
        lists = dict(zip(z["methods"], z["top10"].swapaxes(0, 1))) if "methods" in z else z
        tail = ~data["head_mask"][y]
        baseline = "isd" if isd else "raw"
        raw = (lists[baseline] == y[:, None]).any(axis=1)
        if isd:
            metrics = read(folder / f"{split}_results.json")
            retrieved = metrics["candidate_recall"]["isd"]["tail_targets"]
        else:
            audit = folder / "candidate_relevance_audit.json"
            if not audit.exists():
                from experiments.benchmark.audit_candidate_relevance import (
                    audit as audit_candidates,
                )

                if audit_candidates(folder) is None:
                    raise ValueError(f"Missing complete evaluation or candidates in {folder}")
            retrieved = read(audit)["partitions"][split]["tail_targets_available"]
        rows = []
        grid = sorted({0.0, selected}) if isd and split == "test" else GRID
        for b in grid:
            key = baseline if not b else f"{'isd_popcontrast' if isd else 'geometric'}:{b}"
            hit = (lists[key] == y[:, None]).any(axis=1)
            rows.append(
                dict(
                    setting=setting,
                    split=split,
                    beta=b,
                    users=len(y),
                    tail_users=int(tail.sum()),
                    retrieved=retrieved,
                    hits=int(hit.sum()),
                    tail_hits=int((hit & tail).sum()),
                    gained=int((hit & ~raw & tail).sum()),
                    lost=int((~hit & raw & tail).sum()),
                )
            )
    return rows


def rank_rows(folder, name, data, beta):
    """Recompute the four exact target ranks and check both fused top-ten lists."""
    from experiments.benchmark.isd_probe import build_statistics, item_ranks, standardize

    stats = build_statistics(data)
    prior = standardize(data["legacy_marginal"])
    with np.load(folder / "test_raw_candidates.npz") as z:
        ordinary = dict(z)
    with np.load(folder / "test_isd_candidates.npz") as z:
        pool = dict(z)
    with np.load(folder / "test_predictions.npz") as z:
        lists = (z["isd"], z[f"isd_popcontrast:{beta}"])
        for field in ("indices", "targets"):
            for cache in (ordinary, pool):
                np.testing.assert_array_equal(cache[field], z[field])

    for j, (idx, y) in enumerate(zip(pool["indices"], pool["targets"])):
        lo, hi = pool["offsets"][j : j + 2]
        ids = pool["items"][lo:hi]
        if data["head_mask"][y] or y not in ids:
            continue
        history = data["test_history"][idx]
        if y in history:
            continue
        support, eligible = item_ranks(history, stats)
        mask = eligible[ids]
        ids, raw = ids[mask], pool["raw"][lo:hi][mask]
        a, b = ordinary["offsets"][j : j + 2]
        group = "shared" if y in ordinary["items"][a:b] else "isd_only"
        ranks = []
        for score, saved in zip((raw, raw - beta * prior[ids]), lists):
            decoder = np.argsort(np.lexsort((ids, -score))) + 1
            fused = 1 / (60 + decoder) + 1 / (60 + support[ids])
            ordered = ids[np.lexsort((ids, -fused))]
            np.testing.assert_array_equal(ordered[:10], saved[j][saved[j] >= 0])
            ranks.extend([int(decoder[ids == y].item()), int(np.flatnonzero(ordered == y)[0]) + 1])
        yield dict(
            dataset=name,
            group=group,
            raw_rank=ranks[0],
            g_rank=ranks[2],
            before=ranks[1],
            after=ranks[3],
        )


def collect(root, output, fixed, search, compact=None):
    recipes = read(ROOT / "configs/benchmark.json")
    rows = []
    for name in fixed:
        run = FIXED[name]
        folder = root / "runs" / run
        data = BUNDLES / (recipes[run]["training"]["split"] + ".npz")
        selected = read(folder / "validation_selection.json")["geometric"]["budget_5pct"]
        beta = float(selected.split(":")[1]) if selected != "raw" else 0.0
        with np.load(data) as bundle:
            for split in ("valid", "test"):
                rows.extend(
                    counts(folder, split, name, bundle, beta, compact / run if compact else None)
                )
        if replay(rows)[-1]["beta"] != beta:
            raise ValueError(f"Validation selection mismatch for {name}")
    if rows:
        write_csv(output / "fixed.csv", rows)
    rows, ranks = [], []
    for name in search:
        ds = name.lower()
        pilot = root / "isd_probe" / ds
        confirm = root / "isd_confirmation" / ds
        with (
            np.load(pilot / "test_predictions.npz") as a,
            np.load(confirm / "test_predictions.npz") as b,
        ):
            if len(a["indices"]) != 3000 or np.intersect1d(a["indices"], b["indices"]).size:
                raise ValueError(f"Pilot and confirmation cohorts are inconsistent on {name}")
        selected = read(pilot / "selection.json")["selected"]
        if selected != read(confirm / "selection.json")["selected"]:
            raise ValueError(f"Search choices changed after validation on {name}")
        beta = float(selected["isd_popcontrast"].split(":")[1])
        with np.load(BUNDLES / (ds + ".npz")) as bundle:
            data = dict(bundle)
        rows.extend(counts(pilot, "valid", name, data, beta))
        rows.extend(counts(confirm, "test", name, data, beta))
        if replay(rows)[-1]["beta"] != beta:
            raise ValueError(f"Search selection mismatch for {name}")
        ranks.extend(rank_rows(confirm, name, data, beta))
    if rows:
        write_csv(output / "search.csv", rows)
        write_csv(output / "ranks.csv", ranks)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--compact", type=Path, help="Fallback directory for archived top-ten lists"
    )
    args = parser.parse_args()
    collect(args.root, args.output, FIXED, SEARCH, args.compact)
