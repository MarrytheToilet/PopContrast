"""Audit the top-10 records and rerun the four intact beams with seen-item masks.

Use OPENBLAS_NUM_THREADS=1 python -m experiments.benchmark.audit_replay.
The saved top-10 archives alone cannot support exact refilling after masking.
"""

import json
import numpy as np
from scipy.special import logsumexp

from .diversity_replay import CASES, WEIGHTS, batch_rank, checksum
from .history_policy import BASE, RUNS, PRIMARY, SEEDS, paired, holm, read, write_csv

OUTPUT = BASE / "replay_audit"
BETAS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FAMILIES = ("geometric", "arithmetic", "null", "logcount")
POLICIES = ("no_filter", "last_50", "all_seen")


def reconstruct(data):
    """Each original training sequence contributes its first item and all next labels."""
    u = data["train_user"].astype(np.int64)
    first = np.r_[True, np.diff(u) != 0]
    assert np.array_equal(u[first], np.arange(len(data["valid_user"])))
    assert np.array_equal(data["valid_user"], u[first])
    assert np.array_equal(data["test_user"], u[first])
    assert np.array_equal(data["test_history"][:, :-1], data["valid_history"][:, 1:])
    assert np.array_equal(data["test_history"][:, -1], data["valid_target"])
    ends = np.r_[first[1:], True]
    assert np.array_equal(
        data["train_history"][ends, 1:], data["valid_history"][:, :-1]
    )
    assert np.array_equal(data["train_target"][ends], data["valid_history"][:, -1])
    n = len(data["head_mask"])
    joined = np.r_[
        data["train_history"][first, -1] + u[first] * n, data["train_target"] + u * n
    ]
    counts = np.bincount(joined % n, minlength=n)
    assert np.array_equal(counts, data["pop_counts"])
    head = np.zeros(n, bool)
    head[np.lexsort((np.arange(n), -counts))[: round(n * 0.2)]] = True
    assert np.array_equal(head, data["head_mask"])
    return {"valid": joined, "test": np.r_[joined, data["valid_target"] + n * u[first]]}


def select(scores, grid, floor=95):
    raw = scores["raw"]["all"]
    eligible = [k for k in ["raw", *grid] if 100 * scores[k]["all"] >= floor * raw]
    return max(eligible, key=lambda k: (scores[k]["tail"], scores[k]["all"]))


def count_hits(hits, tail, heavy):
    return dict(
        all=int(hits.sum()),
        tail=int(hits[tail].sum()),
        head=int(hits[~tail].sum()),
        head_in_group=int(hits[heavy & ~tail].sum()),
    )


def score_policy(run, data, seen):
    """Independent validation of all per-user counts and a matched beta search."""
    sources = BASE.parent / "core_analysis"
    result = {}
    users = []
    grids = {fam: [f"{fam}:{b}" for b in BETAS] for fam in FAMILIES}
    for split in ("valid", "test"):
        file = sources / "predictions" / run / f"{split}_top10.npz"
        if not file.exists():
            file = RUNS / run / f"{split}_top10.npz"
        with np.load(file) as obj:
            if "top10" in obj:
                lists = dict(zip(obj["methods"], obj["top10"].swapaxes(0, 1)))
            else:
                lists = {
                    k: obj[k] for k in obj.files if k not in ("indices", "targets")
                }
            ids = obj["indices"].astype(np.int64)
            y = obj["targets"]
        users.append(ids)
        expected = (
            np.random.default_rng(7).permutation(len(data["valid_user"]))[:5000]
            if split == "valid"
            else data["legacy_test_idx"][:5000]
        )
        assert np.array_equal(ids, expected) and np.unique(ids).size == 5000
        assert np.array_equal(y, data[split + "_target"][ids])
        n = len(data["head_mask"])
        assert not np.isin(ids * n + y, seen[split]).any()
        hist = data[split + "_history"][ids]
        # Compute group membership from the input window, ignoring cached group flags.
        head = data["head_mask"]
        heavy = np.array(
            [
                3 * np.count_nonzero(head[row[row >= 0]])
                >= 2 * np.count_nonzero(row >= 0)
                for row in hist
            ]
        )
        tail = ~head[y]
        saved = read(RUNS / run / f"{split}_metrics.json")
        scores, hits = {}, {}
        for k in ["raw"] + sum(grids.values(), []):
            a = lists[k]
            assert (
                np.all((0 <= a) & (a < n))
                and (np.diff(np.sort(a, axis=1), axis=1) > 0).all()
            )
            matches = a == y[:, None]
            hit = matches.sum(1) == 1
            assert int(hit.sum()) == saved[k]["hits"]
            assert abs(hit[tail].mean() - saved[k]["tailR10"]) < 1.0e-10
            assert abs(hit[~tail].mean() - saved[k]["headR10"]) < 1.0e-10
            assert abs(np.unique(a).size / n - saved[k]["cov10"]) < 1.0e-10
            assert (
                abs(
                    (matches @ np.reciprocal(np.log2(np.arange(2, 12)))).mean()
                    - saved[k]["N10"]
                )
                < 1.0e-10
            )
            for suffix in ("", "_by_history") if k != "raw" else ("",):
                b = hit.copy()
                if suffix:
                    b[heavy] = hits["raw"][heavy]
                hits[k + suffix] = b
                scores[k + suffix] = count_hits(b, tail, heavy)
        repeat = (lists["raw"][:, :, None] == hist[:, None, :]).any(2)
        entries = dict(
            n=len(y),
            heavy=int(heavy.sum()),
            head_in_group=int((~tail & heavy).sum()),
            tail_targets=int(tail.sum()),
            seen_slots=int(np.isin(ids[:, None] * n + lists["raw"], seen[split]).sum()),
            recent_slots=int(repeat.sum()),
        )
        # Exempt requests have constant hits for every beta. For the subgroup
        # budget, exclude them from both the baseline and the corrected counts.
        treated = {k: count_hits(v & ~heavy, tail, heavy) for k, v in hits.items()}
        if split == "valid":
            chosen = {"raw": "raw"}
            for fam, grid in grids.items():
                for floor, rule in [(95, "budget_5pct"), (100, "strict")]:
                    k = select(scores, grid, floor)
                    assert (
                        k == read(RUNS / run / "validation_selection.json")[fam][rule]
                    )
                    chosen[f"{fam}_{floor}"] = k
                    chosen[f"{fam}_gate_{floor}"] = select(
                        scores, [q + "_by_history" for q in grid], floor
                    )
                    chosen[f"{fam}_treated_{floor}"] = select(
                        treated, [q + "_by_history" for q in grid], floor
                    )
                    chosen[f"{fam}_fixed_{floor}"] = (
                        k + "_by_history" if k != "raw" else k
                    )
            result["choices"] = chosen
        entries["scores"] = {tag: scores[k] for tag, k in result["choices"].items()}
        entries["treated_scores"] = {
            tag: {m: treated[k][m] for m in ("all", "tail", "head")}
            for tag, k in chosen.items()
        }
        for key, k in chosen.items():
            if "_by_history" in k:
                for m in ("all", "head", "tail"):
                    assert (
                        scores[k][m] - scores["raw"][m]
                        == treated[k][m] - treated["raw"][m]
                    )
            if split == "valid" and "_treated_" in key:
                assert (
                    100 * treated[k]["all"]
                    >= int(key.rsplit("_", 1)[1]) * treated["raw"]["all"]
                )
        result[split] = entries
        if split == "test":
            pairs = {}
            for a, b in [
                ("geometric_gate_95", "raw"),
                ("geometric_gate_95", "geometric_95"),
                ("geometric_treated_95", "raw"),
                ("geometric_treated_95", "geometric_95"),
                ("geometric_treated_95", "geometric_fixed_95"),
                ("geometric_treated_95", "null_treated_95"),
                ("geometric_fixed_95", "geometric_95"),
                ("geometric_95", "null_95"),
                ("geometric_fixed_95", "raw"),
                ("geometric_gate_95", "null_gate_95"),
            ]:
                pairs[a + "-" + b] = {
                    key: paired(hits[chosen[a]], hits[chosen[b]], mask)
                    for key, mask in [
                        ("all", np.ones_like(tail)),
                        ("tail", tail),
                        ("head", ~tail),
                    ]
                }
            result["paired"] = pairs
            # Stratify using raw recommendations alone. This never drops a request
            # from the full comparison, nor infers missing items from a top-10 file.
            result["by_raw_repetition"] = {}
            for label, mask in [("absent", ~repeat.any(1)), ("present", repeat.any(1))]:
                result["by_raw_repetition"][label] = dict(
                    n=int(mask.sum()),
                    tail_targets=int(tail[mask].sum()),
                    scores={
                        name: count_hits(hits[chosen[name]] & mask, tail, heavy)
                        for name in (
                            "raw",
                            "geometric_95",
                            "geometric_fixed_95",
                            "geometric_gate_95",
                            "geometric_treated_95",
                        )
                    },
                )
            result["uniform_grid"] = {
                k: scores[k] for k in ["raw", *grids["geometric"]]
            }
    result["same_user_different_time"] = int(np.intersect1d(*users).size)
    return result


def matrices(f, blocked):
    """Pad only for vectorization. -1 is never a recommendation or an exposure."""
    sizes = np.diff(f["offsets"])
    col = np.arange(sizes.max())
    live = col < sizes[:, None]
    at = np.where(live, f["offsets"][:-1, None] + col, 0)
    valid = live & ~blocked[at]
    return f["items"][at], f["raw"][at], valid


def rerank(items, scores, valid):
    order = np.lexsort((items, -scores, ~valid), axis=1)[:, :10]
    return np.take_along_axis(np.where(valid, items, -1), order, axis=1)


def diversity_lists(f, blocked, data, E, cuts, thetas, raw):
    """For fewer than ten eligible items all rankings have identical hit sets."""
    lengths = np.diff(f["offsets"])
    sizes = np.diff(np.r_[0, (~blocked).cumsum()][f["offsets"]])
    enough = sizes >= 10
    if not enough.any():
        for k in (*cuts, *thetas):
            yield k, raw.copy()
        return
    live = np.repeat(enough, lengths) & ~blocked
    sub = dict(
        items=f["items"][live],
        raw=f["raw"][live],
        offsets=np.r_[0, np.cumsum(sizes[enough])],
    )
    res = batch_rank(sub, data["pop_counts"], E, cuts, thetas)
    assert np.array_equal(res.pop("raw"), raw[enough])
    for k, a in res.items():
        top = raw.copy()
        top[enough] = a
        yield k, top


def beam_replay(run, data, seen):
    p = RUNS / run
    audit = read(p / "candidate_relevance_audit.json")
    with np.load(p / "sampled_history_scores.npz") as bank:
        assert np.array_equal(bank["indices"], data["legacy_marginal_idx"][:128])
        score_bank = bank["scores"]
    with np.load(p / "priors.npz") as ref:
        means = dict(
            geometric=score_bank.mean(0),
            arithmetic=logsumexp(score_bank, axis=0) - np.log(len(score_bank)),
            null=ref["null"],
            logcount=np.log1p(data["pop_counts"]),
        )
        priors = {}
        for k, v in means.items():
            assert np.allclose(v, ref[k], rtol=0, atol=1.0e-10)
            priors[k] = (v - v.mean()) / np.std(v, ddof=1)
    E = np.load(BASE / "data" / f"{audit['dataset']}_embeddings.npy").astype(float)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    output = {tag: {} for tag in POLICIES}
    archive = read(BASE / "diversity_replay/results.json")
    original = next(v for v in archive.values() if v["run"] == run)
    for split in ("valid", "test"):
        filename = p / f"{split}_candidates.npz"
        assert checksum(filename) == audit["source_sha256"][filename.name]
        with np.load(filename) as obj:
            f = dict(obj)
        with np.load(p / f"{split}_top10.npz") as obj:
            saved = dict(obj)
        ids = f["indices"].astype(np.int64)
        y = f["targets"]
        assert np.array_equal(ids, saved["indices"]) and np.array_equal(
            y, data[split + "_target"][ids]
        )
        assert np.array_equal(y, saved["targets"])
        n = len(E)
        rr = np.repeat(ids, np.diff(f["offsets"]))
        j = f["items"]
        recent = (data[split + "_history"][rr] == j[:, None]).any(1)
        full = np.isin(rr * n + j, seen[split])
        assert not np.any(recent & ~full)
        assert not np.any(np.isin(ids * n + y, seen[split]))
        tail = ~data["head_mask"][y]
        for tag, blocked in zip(POLICIES, [np.zeros_like(full), recent, full]):
            results = output[tag]
            items, scores, valid = matrices(f, blocked)
            nlive = valid.sum(1)
            reachable = ((items == y[:, None]) & valid).any(1)
            assert (
                int(reachable[tail].sum())
                == audit["partitions"][split]["tail_targets_available"]
            )
            assert (
                abs(
                    reachable.mean()
                    - audit["partitions"][split]["candidate_overall_recall_ceiling"]
                )
                < 1e-12
            )
            grid = {fam: [f"{fam}:{b}" for b in BETAS] for fam in FAMILIES}
            ranking = {"raw": rerank(items, scores, valid)}
            for fam, keys in grid.items():
                for b, k in zip(BETAS, keys):
                    ranking[k] = rerank(items, scores - b * priors[fam][items], valid)
            if tag == "no_filter":
                for k, a in ranking.items():
                    assert np.array_equal(a, saved[k]), (
                        run,
                        split,
                        k,
                        np.sum(a != saved[k]),
                    )
            if split == "valid":
                qs = np.arange(100, 0, -1)
                cuts = {
                    f"pop:q{q}": float(val)
                    for q, val in zip(qs, np.percentile(f["raw"][~blocked], qs))
                }
                cuts["pop:all"] = -np.inf
                thetas = {f"dpp:{b}": b for b in WEIGHTS}
                grid.update(pop=list(cuts), dpp=list(thetas))
                results["thresholds"] = {
                    k: v for k, v in cuts.items() if np.isfinite(v)
                }
            else:
                used = set(results["selected"].values())
                cuts = {
                    k: v
                    for k, v in {**results["thresholds"], "pop:all": -np.inf}.items()
                    if k in used
                }
                thetas = {f"dpp:{b}": b for b in WEIGHTS if f"dpp:{b}" in used}
            ranking.update(
                diversity_lists(f, blocked, data, E, cuts, thetas, ranking["raw"])
            )
            summary = {}
            hits = {}
            for k, a in ranking.items():
                assert np.array_equal((a >= 0).sum(1), np.minimum(nlive, 10))
                hit = (a == y[:, None]).any(1)
                hits[k] = hit
                assert not (hit & ~reachable).any()
                summary[k] = dict(
                    all=int(hit.sum()),
                    head=int(hit[~tail].sum()),
                    tail=int(hit[tail].sum()),
                    coverage=float(len(np.unique(a[a >= 0])) / n),
                )
            if split == "valid":
                results["selected"] = {"raw": "raw"}
                for fam, keys in grid.items():
                    for floor in (95, 100):
                        name = f"{fam}_{floor}"
                        chosen = select(summary, keys, floor)
                        results["selected"][name] = chosen
                        if tag == "no_filter":
                            assert original["selected"][name + "_tailR10"] == chosen
            chosen = results["selected"]
            if tag == "no_filter":
                for k in chosen.values():
                    assert summary[k]["all"] == original[split][k]["hits"]
                    assert summary[k]["tail"] == original[split][k]["tail_hits"]
                    assert summary[k]["coverage"] == original[split][k]["cov10"]
            results[split] = dict(
                short_lists=int((nlive < 10).sum()),
                tail_targets=int(tail.sum()),
                empty=int((nlive == 0).sum()),
                slots=int(np.minimum(10, nlive).sum()),
                available_tail=int(reachable[tail].sum()),
                available_head=int(reachable[~tail].sum()),
                scores={key: summary[k] for key, k in chosen.items()},
            )
            if split == "test":
                pairs = {}
                for b in (
                    "raw",
                    "null_95",
                    "arithmetic_95",
                    "pop_95",
                    "dpp_95",
                    "logcount_95",
                ):
                    pairs["G-" + b] = {
                        label: paired(hits[chosen["geometric_95"]], hits[chosen[b]], m)
                        for label, m in [("all", np.ones_like(tail)), ("tail", tail)]
                    }
                results["paired"] = pairs
    return output


def correct(out, keys):
    for comparison in out[keys[0]]["paired"]:
        for metric in out[keys[0]]["paired"][comparison]:
            family = [out[k]["paired"][comparison][metric] for k in keys]
            for v, p in zip(family, holm([v["p"] for v in family])):
                v["holm"] = p


def compare_archive(obs):
    previous = read(BASE / "history_policy/results.json")
    for name in {**PRIMARY, **SEEDS}:
        ref = previous[name]
        replay = obs[name]
        assert replay["test"]["heavy"] == ref["exempt"]
        for tag, key in [
            ("raw", "raw"),
            ("geometric_95", "G"),
            ("geometric_100", "strict"),
            ("null_95", "Null"),
            ("arithmetic_95", "A"),
            ("geometric_fixed_95", "G@2/3"),
        ]:
            a = replay["test"]["scores"][tag]
            b = ref["policies"][key]
            for group in ("tail", "head", "all"):
                assert a[group] == b[group + "_hits"]
            assert a["head_in_group"] == b["heavy_head_hits"]
        for contrast, key in [
            ("geometric_fixed_95-geometric_95", "G@2/3-G"),
            ("geometric_fixed_95-raw", "G@2/3-raw"),
            ("geometric_95-null_95", "G-Null"),
        ]:
            for group, row in replay["paired"][contrast].items():
                original = ref["comparisons"][key][group]
                for field in ("win", "loss", "p"):
                    assert original[field] == row[field]
                if name in PRIMARY:
                    assert original["holm_across_primary"] == row["holm"]


def main():
    obs, beams = {}, {}
    records = []
    for name, run in {**PRIMARY, **SEEDS, **CASES}.items():
        ds = read(RUNS / run / "candidate_relevance_audit.json")["dataset"]
        with np.load(BASE / "data" / f"{ds}.npz") as packed:
            data = {
                key: packed[key]
                for key in [
                    "valid_user",
                    "test_user",
                    "train_user",
                    "valid_history",
                    "test_history",
                    "train_history",
                    "train_target",
                    "valid_target",
                    "test_target",
                    "pop_counts",
                    "head_mask",
                    "legacy_marginal_idx",
                    "legacy_test_idx",
                ]
            }
        seen = reconstruct(data)
        m = obs[name] = score_policy(run, data, seen)
        print(name, m["test"]["scores"]["geometric_gate_95"], flush=True)
        if name in CASES:
            beams[name] = beam_replay(run, data, seen)
            for tag, v in beams[name].items():
                print(tag, v["test"]["scores"]["geometric_95"], flush=True)
    correct(obs, list(PRIMARY))
    compare_archive(obs)
    for tag in POLICIES:
        correct({k: v[tag] for k, v in beams.items()}, list(CASES))
    for family, settings in [
        ("history", obs),
        *((mode, {k: v[mode] for k, v in beams.items()}) for mode in POLICIES),
    ]:
        for name, x in settings.items():
            for k, method in x.get("choices", x.get("selected")).items():
                row = dict(protocol=family, setting=name, strategy=k, method=method)
                for split in ("valid", "test"):
                    row.update(
                        {split + "_" + f: v for f, v in x[split]["scores"][k].items()}
                    )
                    if "treated_scores" in x[split]:
                        row.update(
                            {
                                split + "_treated_" + f: v
                                for f, v in x[split]["treated_scores"][k].items()
                            }
                        )
                records.append(row)
    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "comparisons.csv", records)
    (OUTPUT / "audit.json").write_text(
        json.dumps(dict(history=obs, filters=beams), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
