"""Reproduce the SIFT1M subset experiment. See --help for options."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

# Fix thread counts before importing any numerical libraries.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import faiss
import h5py
import numpy as np
from report_results import make_report
from importlib.metadata import version

CENTERS = (64, 256)
PROBES = (1, 4, 16)
TOP = 10
ROUNDS = 5
DATA_SHA256 = "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_vectors(path, smoke):
    n, q = (20000, 100) if smoke else (100000, 1000)
    with h5py.File(path, "r") as dataset:
        base, queries = dataset["train"], dataset["test"]
        if base.shape != (1000000, 128) or queries.shape != (10000, 128):
            raise ValueError(f"Unexpected SIFT1M shapes: {base.shape}, {queries.shape}")
        rng = np.random.default_rng(42)
        rows = np.sort(rng.choice(len(base), n, replace=False))
        xb = np.empty((n, 128), dtype=np.float32)
        # Read contiguous blocks. Many individual HDF5 reads can be very slow.
        for start in range(0, len(base), 10000):
            end = min(start + 10000, len(base))
            lo, hi = np.searchsorted(rows, (start, end))
            if hi > lo:
                xb[lo:hi] = base[start:end][rows[lo:hi] - start]
        xq = np.ascontiguousarray(queries[:q], dtype=np.float32)
    train_rows = np.random.default_rng(43).choice(n, 16384, replace=False)
    if not (np.isfinite(xb).all() and np.isfinite(xq).all()):
        raise ValueError("Non-finite input vectors")
    return xb, xq, rows, train_rows


def train_index(xb, xq, xt, k):
    coarse = faiss.IndexFlatL2(xb.shape[1])
    index = faiss.IndexIVFFlat(coarse, xb.shape[1], k, faiss.METRIC_L2)
    index.cp.seed, index.cp.niter, index.cp.nredo = 42, 25, 1
    index.cp.max_points_per_centroid = 256
    start = perf_counter()
    index.train(xt)
    trained = perf_counter()
    index.add(xb)
    added = perf_counter()
    sizes = np.array([index.invlists.list_size(i) for i in range(k)])
    if sizes.sum() != len(xb) or index.ntotal != len(xb):
        raise ValueError("Index and database size differ")
    d2, _ = index.quantizer.search(xq, 1)
    row = dict(K=k, train_s=trained-start, add_s=added-trained,
               distortion=float(d2.mean()), mean_size=float(sizes.mean()),
               max_size=int(sizes.max()), empty=int((sizes == 0).sum()))
    return index, sizes, row


def hit_counts(ids, truth):
    return np.array([len(set(a) & set(b)) for a, b in zip(ids, truth)])


def check_all_lists(index, xb, xq, truth):
    index.nprobe = index.nlist
    _, ids = index.search(xq, TOP)
    different = np.flatnonzero(hit_counts(ids, truth) != TOP)
    unexplained = []
    for q in different:
        if np.any(ids[q] < 0) or len(set(ids[q])) != TOP:
            unexplained.append(int(q))
            continue
        changed = list(set(truth[q]) ^ set(ids[q]))
        # Recompute exact squared distances, checking only the cutoff tie.
        delta = xb[changed].astype("float64") - xq[q]
        changed_d2 = np.sum(delta * delta, axis=1)
        target = xb[truth[q]].astype("float64") - xq[q]
        cutoff = np.sum(target * target, axis=1).max()
        if not np.allclose(changed_d2, cutoff, rtol=1e-7, atol=1e-5):
            unexplained.append(int(q))
    return dict(K=index.nlist, queries=len(xq),
                matching_sets=int(len(xq)-len(different)),
                tie_only=int(len(different)-len(unexplained)),
                unexplained_queries=unexplained)


def benchmark(flat, indexes, xq):
    configs = [(0, 0)] + [(k, p) for k in CENTERS for p in PROBES]
    times = {cfg: [] for cfg in configs}
    found = {}
    raw = []
    # Round zero warms up all settings; rotate their order each timed round.
    for rnd in range(ROUNDS + 1):
        shift = rnd % len(configs)
        for k, p in configs[shift:] + configs[:shift]:
            index = indexes[k] if k else flat
            if k:
                index.nprobe = p
            start = perf_counter()
            _, ids = index.search(xq, TOP)
            duration = perf_counter() - start
            found[k, p] = ids
            if rnd:
                times[k, p].append(duration)
                raw.append(dict(round=rnd, K=k, P=p, batch_s=duration))
    return times, found, raw


def summarize(times, found, truth, indexes, sizes, xq, n):
    rows = []
    baseline = float(np.median(times[0, 0]))
    for (k, p), runs in times.items():
        candidates = float(n)
        if k:
            _, lists = indexes[k].quantizer.search(xq, p)
            candidates = float(sizes[k][lists].sum(axis=1).mean())
        median = float(np.median(runs))
        recall = float(hit_counts(found[k, p], truth).mean() / TOP)
        rows.append(dict(method="IVFFlat" if k else "Flat", K=k, P=p,
                         candidates=candidates, recall=recall,
                         ms_per_query=1000*median/len(xq),
                         speedup=baseline/median, median_s=median,
                         min_s=min(runs), max_s=max(runs)))
    return rows


def example(found, truth, indexes, xb, xq):
    k = 256
    a, b = found[k, 1], found[k, 16]
    improved = np.flatnonzero(hit_counts(b, truth) > hit_counts(a, truth))
    q = int(improved[0]) if len(improved) else 0
    _, lists = indexes[k].quantizer.search(xq[q:q+1], k)
    order = lists[0].tolist()
    gains = sorted((set(b[q]) & set(truth[q])) - set(a[q]))
    gained = []
    for item in gains:
        _, cid = indexes[k].quantizer.search(xb[item:item+1], 1)
        center = int(cid[0, 0])
        gained.append(dict(id=int(item), center=center, center_rank=order.index(center)+1))
    return dict(query=q, K=k, improved=bool(len(improved)), exact=truth[q].tolist(),
                P1=a[q].tolist(), P16=b[q].tolist(), first_16_centers=order[:16],
                gained=gained)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, default=Path("results"))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not args.data.is_file():
        cli.error("Dataset not found: " + str(args.data))
    mode = "smoke" if args.smoke else "full"
    name = mode + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = args.out / (name + ".partial")
    out.mkdir(parents=True)
    faiss.omp_set_num_threads(1)
    print("1/4 Preparing SIFT1M vectors", flush=True)
    xb, xq, base_ids, train_ids = load_vectors(args.data, args.smoke)
    with args.data.open("rb") as data_stream:
        digest = hashlib.file_digest(data_stream, "sha256").hexdigest()
    if digest != DATA_SHA256:
        raise ValueError("Dataset checksum differs from the documented SIFT1M file.")
    save_json(out/"environment.json", dict(mode=mode, base=len(xb), queries=len(xq),
              cpu=cpu_name(), os=platform.platform(), python=sys.version,
              numpy=np.__version__, faiss=faiss.__version__, h5py=h5py.__version__,
              matplotlib=version("matplotlib"), threads=faiss.omp_get_max_threads(),
              dataset_sha256=digest, centers=CENTERS, probes=PROBES, top=TOP, rounds=ROUNDS,
              train_size=len(train_ids), seed_base=42, seed_train=43, seed_kmeans=42,
              iterations=25, initializations=1))
    flat = faiss.IndexFlatL2(xb.shape[1])
    flat.add(xb)
    distances, truth = flat.search(xq, TOP)
    xt = np.ascontiguousarray(xb[train_ids])
    indexes, sizes, models, checks = {}, {}, [], []
    print("2/4 Training and validating K=64 and K=256", flush=True)
    for k in CENTERS:
        idx, sizes[k], row = train_index(xb, xq, xt, k)
        indexes[k] = idx
        models.append(row)
        checks.append(check_all_lists(idx, xb, xq, truth))
    save_json(out/"checks.json", checks)
    if any(c["unexplained_queries"] for c in checks):
        raise RuntimeError(f"Unexplained full-scan mismatches: see {out}/checks.json")
    print("3/4 Benchmarking seven settings, five timed rounds", flush=True)
    times, found, raw = benchmark(flat, indexes, xq)
    rows = summarize(times, found, truth, indexes, sizes, xq, len(xb))
    save_csv(out/"training.csv", models)
    save_csv(out/"cluster_sizes.csv",
             [dict(K=k, cluster=c, size=int(size))
              for k in CENTERS for c, size in enumerate(sizes[k])])
    save_csv(out/"search.csv", rows)
    save_csv(out/"timings.csv", raw)
    arrays = {f"ids_{k}_{p}": ids for (k, p), ids in found.items()}
    np.savez_compressed(out/"neighbors.npz", base_ids=base_ids, train_ids=train_ids,
                        exact_ids=truth, exact_distances=distances, **arrays)
    save_json(out/"case.json", example(found, truth, indexes, xb, xq))
    print("4/4 Saving figure and completing the run", flush=True)
    make_report(out)
    final = args.out / name
    out.rename(final)
    print("OK:", final.resolve())


if __name__ == "__main__":
    main()
