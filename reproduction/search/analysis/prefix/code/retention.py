"""Account for exhaustive top-ten entries by popularity. No target labels in the metric."""
import argparse
from collections import Counter, defaultdict

from report import D, DATA, dump, read


def collect():
    """Replay exact and finite lists. Count requests with the same three counts."""
    import numpy as np
    import replay

    records = read(D / "results.csv")
    cells = []
    for name in DATA:
        tokens, y, histories, tail, scores, refs, weights = replay.load(name)
        tree = replay.prep(tokens)
        with np.load(replay.B / "data" / (name.split("_")[0] + ".npz")) as data:
            head = data["head_mask"].astype(bool)
        assert np.array_equal(~head[y], tail)
        with np.load(replay.CACHE / (name + "_test.npz")) as cache:
            for ref in ("Raw", "G", "A", "Empty"):
                z = refs["G" if ref == "Raw" else ref].astype("d")
                tilt = -weights.get(ref, 0.) * (z - z.mean()) / z.std(ddof=1)
                full = replay.complete_list(scores, tilt, histories)
                assert (full >= 0).all() and (np.diff(np.sort(full, axis=1), axis=1) > 0).all()
                is_head = head[full]
                for rec in records:
                    if (rec["name"], rec["ref"]) != (name, ref):
                        continue
                    mode = rec["method"]
                    key = "G_raw" if mode in ("rerank", "terminal") else ref + "_" + mode
                    beam, _ = replay.beam(tree, cache[key + "_2"], scores, histories,
                                          tilt, mode != "rerank")
                    # Compare from the exhaustive side. Padding (-1) never indexes head_mask.
                    kept = (full[:, :, None] == beam[:, None, :]).any(axis=2)
                    hit = (beam == y[:, None]).any(axis=1)
                    assert (hit & tail).sum() == int(rec["tail"])
                    assert (hit & ~tail).sum() == int(rec["head"])
                    freq = Counter(zip((~is_head).sum(1), (kept & ~is_head).sum(1),
                                       (kept & is_head).sum(1)))
                    for (t, kt, kh), n in sorted(freq.items()):
                        cells.append(dict(name=name, ref=ref, method=mode, full_tail=t,
                                          kept_tail=kt, kept_head=kh, requests=n))
        print("Replayed", name, flush=True)
    aggregate(cells)
    dump("retention.csv", cells)


def aggregate(cells=None):
    """Pool counts across the original cohorts. Additional seeds stay separate."""
    if cells is None:
        cells = read(D / "retention.csv")
    counts = defaultdict(Counter)
    seen = set()
    for c in cells:
        key = c["name"], c["ref"], c["method"]
        tail, kt, kh, n = (int(c[k]) for k in ("full_tail", "kept_tail", "kept_head", "requests"))
        assert 0 <= kt <= tail <= 10 and 0 <= kh <= 10 - tail and n > 0
        cell = key + (tail, kt, kh)
        assert cell not in seen
        seen.add(cell)
        counts[key].update(n=n, tail=n * tail, head=n * (10 - tail),
                           kt=n * kt, kh=n * kh, exact=n * int(kt + kh == 10))
    rows = {(r["name"], r["ref"], r["method"]): r for r in read(D / "results.csv")}
    assert counts.keys() == rows.keys()
    pooled = defaultdict(Counter)
    for (name, ref, mode), s in counts.items():
        r = rows[name, ref, mode]
        assert s["n"] == int(r["n"]) and s["exact"] == int(r["identical"])
        assert s["kt"] + s["kh"] == int(r["overlap"])
        assert s["tail"] == counts[name, ref, "rerank"]["tail"]
        if name in DATA[:3]:
            pooled[ref, mode].update(s)
    for r in read(D / "total.csv"):
        s = pooled[r["ref"], r["method"]]
        assert s["kt"] + s["kh"] == int(r["overlap"])
        assert s["tail"] + s["head"] == 10 * int(r["n"])
    return pooled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="requires the private score archive")
    if parser.parse_args().collect:
        collect()
    for (ref, mode), s in aggregate().items():
        print(f"{ref:5} {mode:10} tail {s['kt']}/{s['tail']} ({100*s['kt']/s['tail']:.2f}%)"
              f"  head {s['kh']}/{s['head']} ({100*s['kh']/s['head']:.2f}%)")
