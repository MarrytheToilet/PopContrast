"""Fixed width-20 tests of popularity-threshold ranking and greedy DPP.

Run with OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark.diversity_replay.
Reuse the original candidate cache, tokenization features and validation splits.
Adomavicius & Kwon (2012) Sec. 3.3 and Chen et al. (2018) Eq. 13 are
adapted to completed-item scores. The candidate mask never changes.
"""

from hashlib import sha256
import json

import numpy as np

from .history_policy import BASE, RUNS, PRIMARY, paired, predictions, read, write_csv

DATA = BASE / "data"
OUT = BASE / "diversity_replay"
CASES = {key: PRIMARY[key] for key in ("Sports", "Toys", "ML-1M")}
CASES["Clothing-padded"] = "clothing_s1_l3/evaluation"
WEIGHTS = (1.0, 0.99, 0.95, 0.9, 0.75, 0.5, 0.25, 0.1, 0.0)
OBJECTIVES = ("tailR10", "cov10", "ilad")


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def dpp(S, relevance, live, theta):
    """Batched Cholesky residuals. Ties follow raw relevance, then item ID."""
    n, m = live.shape
    rows = np.arange(n)
    diag = np.diagonal(S, axis1=1, axis2=2).copy()
    active = live.copy()
    C = np.zeros((n, 10, m))
    selected = np.empty((n, 10), int)
    for k in range(10):
        gain = theta * relevance + (1 - theta) * np.log(np.maximum(diag, 1e-15))
        j = np.where(active, gain, -np.inf).argmax(1)
        selected[:, k] = j
        active[rows, j] = False
        if k < 9:
            prev = np.einsum("bi,bim->bm", C[rows, :k, j], C[:, :k, :])
            assert np.all(diag[rows, j] > 0)
            C[:, k] = (S[rows, j] - prev) / np.sqrt(diag[rows, j, None])
            diag -= C[:, k] ** 2
    return selected


def brute_check(S, r, theta, chosen):
    for k in range(10):
        sets = np.array([list(chosen[:k]) + [j] for j in range(len(r))])
        ix = np.array([j for j in range(len(r)) if j not in chosen[:k]])
        V = S[sets[ix, :, None], sets[ix, None, :]]
        sign, ld = np.linalg.slogdet(V)
        assert (sign > 0).all()
        gains = theta * r[ix] + (1 - theta) * ld
        assert gains.max() - gains[ix == chosen[k]].item() < 1e-8


def batch_rank(f, pop, E, cutoffs, thetas):
    counts = np.diff(f["offsets"])
    n = len(counts)
    assert min(counts) >= 10
    names = ["raw", *cutoffs, *thetas]
    tops = {key: np.empty((n, 10), int) for key in names}
    offsets = f["offsets"]
    ids, raw = f["items"], f["raw"]
    assert np.isfinite(raw).all() and ids.min() >= 0 and ids.max() < len(pop)
    by_count = np.argsort(counts, kind="stable")
    for start in range(0, n, 128):
        users = by_count[start : start + 128]
        sizes = counts[users]
        rank = np.arange(max(sizes))
        live = rank < sizes[:, None]
        loc = np.where(live, offsets[users, None] + rank, 0)
        ii = ids[loc]
        check_ids = np.sort(np.where(live, ii, len(pop)), axis=1)
        assert not (
            (np.diff(check_ids, axis=1) == 0) & (check_ids[:, 1:] != len(pop))
        ).any()
        score = np.where(live, raw[loc], -np.inf).astype(float)
        perm = np.lexsort((ii, -score), axis=1)
        items = np.take_along_axis(ii, perm, 1)
        sc = np.take_along_axis(score, perm, 1)
        tops["raw"][users] = items[:, :10]
        for key, t in cutoffs.items():
            # Above threshold, increasing count then raw score and item ID.
            # All other candidates retain their original rank after this group.
            keyval = np.where(live & (sc >= t), pop[items], int(pop.max()) + 1)
            order = np.argsort(keyval, axis=1, kind="stable")[:, :10]
            tops[key][users] = np.take_along_axis(items, order, 1)
        if thetas:
            center = np.where(live, sc, 0).sum(1) / sizes
            diff = np.where(live, sc - center[:, None], 0)
            scale = np.maximum(1e-8, np.sqrt((diff**2).sum(1) / sizes))
            rel = diff / scale[:, None]
            X = E[items]
            S = (1 + X @ X.transpose(0, 2, 1)) / 2
            S[:, rank, rank] = 1 + 1e-10
            for key, theta in thetas.items():
                pos = dpp(S, rel, live, theta)
                if start == 0:
                    brute_check(
                        S[0, : sizes[0], : sizes[0]], rel[0, : sizes[0]], theta, pos[0]
                    )
                tops[key][users] = np.take_along_axis(items, pos, 1)
    for key, theta in thetas.items():
        if theta == 1:
            assert np.array_equal(tops[key], tops["raw"])
    return tops


def intra_list(a, E):
    """ILAD, Chen et al. (2018), using the exact same S as in DPP."""
    k = a.shape[1]
    sums = np.sum(E[a], axis=1)
    return float(np.mean((k * k - (sums**2).sum(1)) / (2 * k * (k - 1))))


def metrics(top, target, head, E):
    assert (np.diff(np.sort(top, axis=1), axis=1) > 0).all()
    marks = top == target[:, None]
    h = marks.any(1)
    mask = head[target]
    return dict(
        hits=int(h.sum()),
        tail_hits=int(h[~mask].sum()),
        R10=float(h.mean()),
        N10=float((h / np.log2(2 + marks.argmax(1))).mean()),
        tailR10=float(h[~mask].mean()),
        headR10=float(h[mask].mean()),
        cov10=len(np.unique(top)) / len(head),
        ilad=intra_list(top, E),
    ), h


def evaluate(run):
    base = RUNS / run
    config = read(base / "config.json")
    assert config["beam"] == 20
    ds = read(base / "candidate_relevance_audit.json")["dataset"]
    with np.load(DATA / f"{ds}.npz") as data:
        pop, head = data["pop_counts"], data["head_mask"].astype(bool)
        targets = {s: data[s + "_target"] for s in ("valid", "test")}
    emb = DATA / f"{ds}_embeddings.npy"
    E = np.load(emb).astype(float)
    assert len(E) == len(head)
    E /= np.linalg.norm(E, axis=1)[:, None]
    selections = read(base / "validation_selection.json")
    result = dict(run=run, embeddings_sha256=checksum(emb))
    for split in ("valid", "test"):
        cache = base / f"{split}_candidates.npz"
        with np.load(cache) as packed:
            f = dict(packed)
        result[split + "_sha256"] = checksum(cache)
        y = f["targets"]
        assert len(np.unique(f["indices"])) == len(y) == 5000
        assert np.array_equal(targets[split][f["indices"]], y)
        z = predictions(run, split)
        assert np.array_equal(z["indices"], f["indices"]) and np.array_equal(
            y, z["targets"]
        )
        saved = dict(zip(z["methods"], z["top10"].transpose(1, 0, 2)))
        if split == "valid":
            qs = np.arange(100, 0, -1)
            cuts = {
                f"pop:q{q}": float(c) for q, c in zip(qs, np.percentile(f["raw"], qs))
            }
            cuts["pop:all"] = -np.inf
            thetas = {f"dpp:{x}": x for x in WEIGHTS}
            grid = {"pop": list(cuts), "dpp": list(thetas)}
            for fam in ("geometric", "arithmetic", "null", "logcount"):
                grid[fam] = [k for k in saved if k.startswith(fam + ":")]
            result["params"] = {
                k: v if np.isfinite(v) else "all" for k, v in {**cuts, **thetas}.items()
            }
        else:
            used = set(result["selected"].values())
            cuts = {k: v for k, v in cuts.items() if k in used}
            thetas = {k: v for k, v in thetas.items() if k in used}
        tops = batch_rank(f, pop, E, cuts, thetas)
        assert np.array_equal(tops["raw"], saved["raw"])
        for keys in grid.values():
            for k in keys:
                if k in saved and (split == "valid" or k in used):
                    tops[k] = saved[k]
        summary = read(base / f"{split}_metrics.json")
        scores, hits = {}, {}
        for k, top in tops.items():
            scores[k], hits[k] = metrics(top, y, head, E)
            if k in saved:
                for metric in ("R10", "N10", "tailR10", "cov10", "headR10"):
                    assert abs(scores[k][metric] - summary[k][metric]) < 1e-8
        result[split] = scores
        result[split + "_candidate_union"] = int(len(np.unique(f["items"])))
        result["catalog"] = len(head)
        assert max(m["cov10"] for m in scores.values()) <= result[
            split + "_candidate_union"
        ] / len(head)
        if split == "valid":
            selected = {}
            for fam, keys in grid.items():
                for floor, rule in [(95, "budget_5pct"), (100, "strict")]:
                    feasible = [
                        k
                        for k in ["raw", *keys]
                        if scores[k]["hits"] * 100 >= floor * scores["raw"]["hits"]
                    ]
                    for obj in OBJECTIVES:
                        name = f"{fam}_{floor}_{obj}"
                        selected[name] = max(
                            feasible, key=lambda k: (scores[k][obj], scores[k]["hits"])
                        )
                        if fam in selections and obj == "tailR10":
                            assert selected[name] == selections[fam][rule]
            result["selected"] = selected
        else:
            result["paired_G_minus_other_tail"] = {
                key: paired(
                    hits[selected["geometric_" + key.split("_", 1)[1]]],
                    hits[method],
                    ~head[y],
                )
                for key, method in selected.items()
                if key.startswith(("pop_", "dpp_"))
            }
    return result


def main():
    output = {}
    summary = []
    for label, run in CASES.items():
        x = output[label] = evaluate(run)
        summary.append(
            dict(
                setting=label,
                floor="both",
                objective="all",
                family="raw",
                method="raw",
                **x["test"]["raw"],
            )
        )
        for key, method in x["selected"].items():
            fam, floor, obj = key.split("_")
            summary.append(
                dict(
                    setting=label,
                    floor=floor,
                    objective=obj,
                    family=fam,
                    method=method,
                    **x["test"][method],
                )
            )
        print(label, "overall / tail hits / coverage / ILAD", flush=True)
        for fam in ("raw", "pop", "dpp", "geometric", "arithmetic", "null"):
            k = "raw" if fam == "raw" else x["selected"][fam + "_95_tailR10"]
            v = x["test"][k]
            print(
                fam,
                k,
                v["hits"],
                v["tail_hits"],
                round(v["cov10"] * 100, 2),
                round(v["ilad"], 4),
            )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    write_csv(OUT / "selections.csv", summary)


if __name__ == "__main__":
    main()
