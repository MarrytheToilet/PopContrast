"""Replay head-history policies and compare references on archived top-10 lists.

Run from the project root with python -m experiments.benchmark.history_policy.
The primary sample, additional seeds and Clothing complement are reported
separately. Each comparison conditions on a checkpoint and its chosen strengths.
"""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, hypergeom

ROOT = Path(__file__).resolve().parents[2] / "results"
BASE = ROOT / "benchmark"
RUNS = BASE / "runs"
PRED = ROOT / "core_analysis/predictions"
OUT = BASE / "history_policy"
PRIMARY = {
    "Beauty": "beauty_s1_l3_fast/evaluation",
    "Clothing": "clothing_s1_l3_fast/evaluation",
    "Sports": "sports_s1_l3/evaluation",
    "Toys": "toys_s1_l3/evaluation",
    "ML-1M": "ml1m_s1_l4/evaluation",
    "Games": "games2023_s1_l4/evaluation",
    "Qwen1.5B": "lcrec_qwen1p5b_beauty_s1_compact/evaluation",
    "Qwen3B": "lcrec_qwen3b_beauty_s1_compact/evaluation_fp32",
    "Smol-Clothing": "lcrec_smollm360m_clothing_s1/evaluation_fp32",
    "Smol-Games": "lcrec_smollm360m_games2023_s1/evaluation",
}
SEEDS = {
    f"{ds}-s{s}": f"{ds.lower()}_s{s}_l3/evaluation"
    for ds in ("Beauty", "Clothing")
    for s in (0, 2)
}
FAMILIES = {"G": "geometric", "A": "arithmetic", "Null": "null"}
CUTS = [(1, 2), (2, 3), (3, 4), (4, 5)]


def read(path):
    with path.open() as f:
        return json.load(f)


def predictions(path, split):
    """Accept original per-method NPZ files and compact prediction archives."""
    filename = f"{split}_top10.npz"
    source = RUNS / path / filename
    if not source.exists():
        source = PRED / path / filename
    with np.load(source) as archive:
        z = dict(archive)
    if "methods" not in z:
        names = [k for k in z if k not in ("indices", "targets")]
        z = dict(
            indices=z["indices"],
            targets=z["targets"],
            methods=names,
            top10=np.stack([z[k] for k in names], axis=1),
        )
    return z


def rows(path, split, data):
    z = predictions(path, split)
    ids = z["indices"]
    assert len(ids) == len(np.unique(ids))
    assert np.array_equal(data[split + "_target"][ids], z["targets"])
    hist = data[split + "_history"][ids]
    mask = data["head_mask"].astype(bool)
    length = (hist >= 0).sum(1)
    count = ((hist >= 0) & mask[hist.clip(min=0)]).sum(1)
    assert np.all(length > 0)
    assert np.array_equal(length, z.get("history_length", length))
    assert np.array_equal(count, z.get("history_head_count", count))
    top = z["top10"]
    assert top.shape == (len(ids), len(z["methods"]), 10)
    assert top.min() >= 0 and top.max() < mask.size
    return dict(
        ids=ids,
        length=length,
        count=count,
        head=mask[z["targets"]],
        target=z["targets"],
        lists=dict(zip(z["methods"], top.transpose(1, 0, 2))),
    )


def complement(z, primary):
    """Exclude the same test requests for every seed, checking the overlap first."""
    assert np.array_equal(z["ids"], np.arange(39387))
    ids = primary["ids"]
    for key, top in z["lists"].items():
        assert np.array_equal(top[ids], primary["lists"][key])
    keep = ~np.isin(z["ids"], ids)
    assert keep.sum() == 34387
    return {
        **{k: v[keep] for k, v in z.items() if k != "lists"},
        "lists": {k: v[keep] for k, v in z["lists"].items()},
    }


def selected(val, run):
    """Reconstruct the validation choices before reading the test predictions."""
    ref = read(RUNS / run / "validation_selection.json")
    scores = {}
    for name, top in val["lists"].items():
        h = (top == val["target"][:, None]).any(1)
        scores[name] = int(h[~val["head"]].sum()), int(h.sum())
    choices = {"raw": "raw"}
    for key, fam in FAMILIES.items():
        keys = ["raw"] + [n for n in scores if n.startswith(fam + ":")]
        for floor, rule in [(95, "budget_5pct"), (100, "strict")]:
            admissible = [
                n for n in keys if 100 * scores[n][1] >= floor * scores["raw"][1]
            ]
            best = max(admissible, key=lambda n: scores[n])
            assert best == ref[fam][rule], (run, rule, best, ref[fam][rule])
            if floor == 95:
                choices[key] = best
            elif key == "G":
                choices["strict"] = best
    g, null = (scores[choices[k]] for k in ("G", "Null"))
    choices["choose_G_else_Null"] = choices[
        "G" if g[0] > null[0] and g[1] >= null[1] else "Null"
    ]
    return choices


def paired(x, y, mask):
    """Conservative pointwise 95% interval for P(win)-P(loss) and exact paired test."""
    d = x[mask].astype(int) - y[mask].astype(int)
    n = len(d)
    loss, _, win = np.bincount(d + 1, minlength=3).tolist()

    # Simultaneous bounds for discordance rate and conditional win rate.
    # Each Clopper-Pearson interval has at most 2.5% noncoverage.
    def interval(k, m):
        return (
            0 if k == 0 else beta.ppf(0.0125, k, m - k + 1),
            1 if k == m else beta.ppf(0.9875, k + 1, m - k),
        )

    corners = [
        100 * q * (2 * r - 1)
        for q in interval(win + loss, n)
        for r in interval(win, win + loss)
    ]
    p = binomtest(win, win + loss).pvalue if win + loss else 1.0
    return dict(
        n=n,
        win=win,
        loss=loss,
        delta_pp=100 * (win - loss) / n,
        lower_pp=min(corners),
        upper_pp=max(corners),
        p=p,
    )


def holm(ps):
    order = np.argsort(ps)
    adjusted = np.empty(len(ps))
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(ps)[order] * np.arange(len(ps), 0, -1))
    )
    return adjusted.tolist()


def equal_size_random(n, treated, wins, losses, observed):
    """Exact conditional randomization distribution of net hits, given fixed lists.

    Draw treated users uniformly without replacement. Conditional on W sampled
    wins among them, the remaining treated users are drawn from all non-winners.
    This check quantifies the random policy's variability for these users only.
    """
    w = np.arange(max(0, treated - n + wins), min(wins, treated) + 1)[:, None]
    losses_drawn = np.arange(losses + 1)[None, :]
    prob = hypergeom.pmf(w, n, wins, treated)
    if wins == n:
        return dict(mean=treated, low=treated, high=treated, p_two_sided=1.0)
    prob = prob * hypergeom.pmf(losses_drawn, n - wins, losses, treated - w)
    d = w - losses_drawn
    pmf = np.bincount(
        d.ravel() + losses, weights=prob.ravel(), minlength=wins + losses + 1
    )
    mean = treated * (wins - losses) / n
    assert np.isclose(pmf.sum(), 1.0) and np.isclose(np.sum(d * prob), mean)
    low, high = (np.searchsorted(pmf.cumsum(), [0.025, 0.975]) - losses).tolist()
    p = np.sum(prob[np.abs(d - mean) >= abs(observed - mean) - 1e-10])
    return dict(mean=mean, low=low, high=high, p_two_sided=min(1.0, float(p)))


def history_gate(count, length, a, b):
    """True keeps the raw list. Only prefix information enters this decision."""
    return b * count >= a * length


def analyze(z, choices, size, audit=None, saved=None):
    head = z["head"]
    n = len(head)
    heavy = history_gate(z["count"], z["length"], 2, 3)
    groups = dict(
        all=np.ones(n, bool),
        tail=~head,
        head=head,
        heavy_head=heavy & head,
        heavy_tail=heavy & ~head,
    )
    out = dict(
        users=n,
        exempt=int(heavy.sum()),
        tail=int((~head).sum()),
        heavy_head=int(groups["heavy_head"].sum()),
        policies={},
        comparisons={},
    )
    if audit:
        assert n == audit["users"] == 5000 and out["tail"] == audit["tail_users"]
        out["reachable_tail"] = audit["tail_targets_available"]
        out["reachable_head"] = (
            round(audit["candidate_overall_recall_ceiling"] * n) - out["reachable_tail"]
        )
    lists = {key: z["lists"][method] for key, method in choices.items()}
    hits = {}

    def record(name, top, method, exempt=0):
        assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
        marked = top == z["target"][:, None]
        h = hits[name] = marked.any(1)
        values = {k + "_hits": int(h[v].sum()) for k, v in groups.items()}
        assert values["all_hits"] == values["tail_hits"] + values["head_hits"]
        m = dict(
            method=method,
            exempt=exempt,
            **values,
            R10=float(h.mean()),
            tailR10=float(h[~head].mean()),
            headR10=float(h[head].mean()),
            cov10=len(np.unique(top)) / size,
            N10=float((h / np.log2(2 + marked.argmax(1))).mean()),
        )
        if saved and name in choices:
            for field in ("R10", "N10", "tailR10", "headR10", "cov10"):
                assert abs(m[field] - saved[method][field]) < 1.0e-8, (method, field)
        if audit:
            for group in ("tail", "head"):
                assert values[group + "_hits"] <= out["reachable_" + group]
                m["conversion_" + group] = (
                    values[group + "_hits"] / out["reachable_" + group]
                )
        out["policies"][name] = m

    for k, v in lists.items():
        record(k, v, choices[k])
    for key in sorted(FAMILIES.keys() & lists.keys()):
        for a, b in CUTS if key == "G" else [(2, 3)]:
            keep = history_gate(z["count"], z["length"], a, b)
            name = f"{key}@{a}/{b}"
            top = np.where(keep[:, None], lists["raw"], lists[key])
            record(name, top, choices[key], int(keep.sum()))
            assert np.array_equal(hits[name], np.where(keep, hits["raw"], hits[key]))
    pairs = [
        ("G", "raw"),
        ("strict", "raw"),
        ("G@2/3", "raw"),
        ("G@2/3", "strict"),
        ("G@2/3", "G"),
        ("G", "Null"),
        ("A", "Null"),
        ("G", "A"),
        ("G@2/3", "Null@2/3"),
        ("G@2/3", "A@2/3"),
    ]
    for x, y in pairs:
        if x in hits and y in hits:
            out["comparisons"][x + "-" + y] = {
                k: paired(hits[x], hits[y], mask) for k, mask in groups.items()
            }
    # Under uniform random assignment of the same number of corrections,
    # each user's inclusion probability equals the treated fraction.
    out["random_expected_hits"] = {
        k: float(
            hits["raw"][v].sum()
            + (~heavy).mean() * (hits["G"][v].sum() - hits["raw"][v].sum())
        )
        for k, v in groups.items()
    }
    out["random_change"] = {}
    for group in ("head", "tail", "all"):
        original = out["comparisons"]["G-raw"][group]
        gated = out["comparisons"]["G@2/3-raw"][group]
        out["random_change"][group] = equal_size_random(
            n,
            int((~heavy).sum()),
            original["win"],
            original["loss"],
            gated["win"] - gated["loss"],
        )
    if "Null" in choices:
        for strength in sorted({choices["G"], choices["Null"]} - {"raw"}):
            suffix = strength.split(":")[1]
            gh, nh = [
                (z["lists"][f + ":" + suffix] == z["target"][:, None]).any(1)
                for f in ("geometric", "null")
            ]
            out["comparisons"]["G-Null@" + suffix] = {"tail": paired(gh, nh, ~head)}
    return out


def write_csv(path, data):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for row in data for k in row))
        )
        writer.writeheader()
        writer.writerows(data)


def main():
    out = {}
    seen = {}
    for label, run in {**PRIMARY, **SEEDS}.items():
        audit = read(RUNS / run / "candidate_relevance_audit.json")
        ds = audit["dataset"]
        with np.load(BASE / "data" / f"{ds}.npz") as data:
            size = data["head_mask"].size
            val = rows(run, "valid", data)
            assert len(val["ids"]) == 5000
            choices = selected(val, run)
            test = rows(run, "test", data)
            group = "primary" if label in PRIMARY else "seed"
            result = analyze(
                test,
                choices,
                size,
                audit["partitions"]["test"],
                read(RUNS / run / "test_metrics.json"),
            )
            out[label] = dict(group=group, run=run, **result)
            if ds in ("clothing", "beauty") and not run.startswith("lcrec"):
                ids = seen.setdefault(ds, test["ids"])
                assert np.array_equal(ids, test["ids"])
            if ds == "clothing" and not run.startswith("lcrec"):
                seed = int(run.split("_")[1][1:])
                extra_run = f"full_users_clothing_s{seed}"
                extra = complement(rows(extra_run, "test", data), test)
                names = {k: choices[k] for k in ("raw", "G", "strict")}
                out[f"Clothing-extra-s{seed}"] = dict(
                    group="complement", run=extra_run, **analyze(extra, names, size)
                )
    for key in ("G-Null", "A-Null", "G-A", "G@2/3-raw", "G@2/3-strict", "G@2/3-G"):
        for group in ("tail", "all", "head"):
            family = [out[k]["comparisons"][key][group] for k in PRIMARY]
            for row, p in zip(family, holm([r["p"] for r in family])):
                row["holm_across_primary"] = p
    for group in ("head", "tail", "all"):
        family = [out[k]["random_change"][group] for k in PRIMARY]
        for row, p in zip(family, holm([r["p_two_sided"] for r in family])):
            row["holm_across_primary"] = p
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    policies, paired_rows = [], []
    for label, obj in out.items():
        base = dict(
            setting=label, sample=obj["group"], users=obj["users"], tail=obj["tail"]
        )
        for key, values in obj["policies"].items():
            policies.append(dict(**base, policy=key, **values))
        policies.append(
            dict(
                **base,
                policy="random_expectation",
                exempt=obj["exempt"],
                **{k + "_hits": v for k, v in obj["random_expected_hits"].items()},
            )
        )
        for key, groups in obj["comparisons"].items():
            for target, row in groups.items():
                paired_rows.append(dict(**base, comparison=key, target=target, **row))
        for group, row in obj["random_change"].items():
            paired_rows.append(
                dict(**base, comparison="random-vs-history", target=group, **row)
            )
        print(
            label,
            " ".join(
                f"{k}={v['all_hits']}/{v['tail_hits']}/{v['head_hits']}"
                for k, v in obj["policies"].items()
                if k in ("raw", "G", "strict", "G@2/3")
            ),
        )
    write_csv(OUT / "policies.csv", policies)
    write_csv(OUT / "paired.csv", paired_rows)


if __name__ == "__main__":
    main()
