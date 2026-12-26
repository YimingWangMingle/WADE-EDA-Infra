import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import statistics as stats
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Barrier
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if (HERE / "aewo.py").is_file():
    import aewo
    from galaxy_store import GalaxyStore, SetPredicate
else:
    sys.path.insert(0, str(HERE.parent / "src"))
    from kreda.envs import aewo
    from kreda.envs.galaxy_store import GalaxyStore, SetPredicate

ARCHIVE = HERE / "aewo-execution-ablation.zip"
GALAXY = "4a8af7c032745039e43fd7dd3abf2720da84a021e3f81c6e67f2e0d970f2e072"
VARIANTS = {
    "independent": dict(mode="independent"),
    "exact": dict(mode="exact"),
    "full": {},
    "no_frontier": dict(use_frontier=False),
    "no_joint": dict(joint=False),
    "no_increment": dict(incremental=False),
}
REPLAY = ["independent", "exact", "full"]
ABLATIONS = ["no_frontier", "no_joint", "no_increment", "full"]


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def trajectories():
    path = HERE / "trajectories.json"
    if path.is_file():
        raw = path.read_bytes()
    else:
        with ZipFile(ARCHIVE) as z:
            raw = z.read("trajectories.json")
    if sha(raw) != "5fb81cfccc14d39776114d1155f47fc55b927556badfb0b264e153e0f0ca048c":
        raise ValueError("trajectories.json")
    return raw


def galaxy():
    folder = next((d / "galaxy_parts" for d in (HERE, HERE.parent, Path.cwd() / "evaluation")
                   if (d / "galaxy_parts").is_dir()), HERE / "galaxy_parts")
    parts = sorted(folder.glob("galaxies.tar.gz.a?"))
    with tarfile.open(fileobj=BytesIO(b"".join(p.read_bytes() for p in parts))) as tar:
        member, = [m for m in tar if m.name.endswith("galaxies.csv")]
        raw = tar.extractfile(member).read()
    if sha(raw) != GALAXY:
        raise ValueError("Unexpected Galaxy snapshot")
    frame = pd.read_csv(BytesIO(raw), dtype={"objID": str},
                        usecols=["objID", *GalaxyStore.exploration_columns])
    assert len(frame) == 2616449
    # The archived standalone benchmark masked sentinels before binning.
    for column in GalaxyStore.exploration_columns:
        frame[column] = frame[column].mask(frame[column] == -9999)
    return GalaxyStore(frame, 10, dataset_version=GALAXY)


def recorded(store):
    @lru_cache(None)
    def region(p):
        return store._candidate([SetPredicate(*item) for item in p])

    traces = json.loads(trajectories())
    assert len(traces) == 50 and all(len(t) == 20 for _, t in traces)
    return [[(region(tuple(map(tuple, p))), tuple(k), tuple(m)) for p, k, m in t]
            for _, t in traces]


def replay(engine, traces, concurrency):
    def run(group):
        session = engine.session()
        barrier.wait(timeout=60)
        return [session.aggregate(*step) for step in group]

    results = []
    with ThreadPoolExecutor(concurrency) as pool:
        for i in range(0, len(traces), concurrency):
            group = traces[i:i + concurrency]
            barrier = Barrier(len(group))
            results.extend(pool.map(run, group))
    return results


def populations(store):
    return [store._candidate([SetPredicate("u", i)]) for i in range(10)]


def adaptive(engine, regions, concurrency):
    results = [[] for _ in range(50)]
    for first in range(0, 50, concurrency):
        active = {engine.session(): j for j in range(first, min(first + concurrency, 50))}
        position = {s: j % 3 for s, j in active.items()}
        for step in range(20):
            ready = list(active)
            now = perf_counter()
            for s in ready:
                s.source_region = regions[position[s]].signature
                s.delivered = now
            waves = []
            while ready:
                wave = engine.generation_order(ready, 4, now)
                assert wave
                waves.append(wave)
                ready = [s for s in ready if s not in wave]
            for wave in waves:
                futures = {}
                for s in wave:
                    i = active[s]
                    region = regions[position[s]]
                    key = ("g", "r", "i", "z")[(i // 3 + step) % 4]
                    query = aewo.Request(region.signature, ("redshift", key))
                    future = Future()
                    futures[s] = (query, future)
                    engine.pending.append((s, query, region, perf_counter(), future))
                    engine.stats["requests"] += 1
                with engine.cv:
                    while engine.pending:
                        batch, wait = engine.frontier(perf_counter())
                        assert wait == 0
                        for row in batch:
                            engine.pending.remove(row)
                        engine._execute_batch(batch)
                for s, (query, future) in futures.items():
                    answer = future.result()
                    results[active[s]].append((query, answer))
                    hist = defaultdict(int)
                    for (z, _), n in answer.items():
                        if z >= 0:
                            hist[z] += n
                    peak = min(hist, key=lambda z: (-hist[z], z))
                    position[s] = (position[s] + 1 + peak) % len(regions)
    return results


def fingerprint(results):
    h = hashlib.sha256()
    for trace in results:
        for item in trace:
            q, ans = item if isinstance(item, tuple) else (None, item)
            h.update(repr((q, sorted(ans.items()))).encode())
    return h.hexdigest()


def trial(store, task, inputs, method, concurrency, capacity, reference):
    engine = aewo.Execution(store, capacity=capacity, feedback_costs=task is replay,
                            **VARIANTS[method])
    gc.collect()
    start = perf_counter()
    results = task(engine, inputs, concurrency)
    wall = perf_counter() - start
    r = engine.report()
    assert len(results) == 50 and all(len(t) == 20 for t in results)
    assert r["requests"] == 1000 and r["peak_cache_bytes"] <= capacity
    mismatches = sum(a != b for x, y in zip(reference, results, strict=True)
                     for a, b in zip(x, y, strict=True))
    if mismatches:
        raise ValueError(f"{method} differs on {mismatches} requests")
    return dict(wall_s=wall, optimizer_ms=1000*(r.get("selection_seconds", 0)
                + r.get("plan_seconds", 0)), mismatches=mismatches, digest=fingerprint(results), **r)


def summarize(out):
    groups = defaultdict(list)
    for line in (out / "runs.jsonl").read_text().splitlines():
        row = json.loads(line)
        groups[row["task"], row["concurrency"], row["method"]].append(row)
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "concurrency", "method", "n", "mean_s", "sd_s", "opt_ms",
                    "scans", "shared", "rollups", "components", "recomputed", "peak_bytes", "mismatches"])
        for key, rows in sorted(groups.items()):
            times = [r["wall_s"] for r in rows]
            w.writerow([*key, len(rows), stats.mean(times), stats.stdev(times) if len(rows)>1 else "",
                        *(stats.mean(r[k] for r in rows) for k in ("optimizer_ms", "physical_scans",
                          "shared_requests", "rollups", "components", "recomputed", "peak_cache_bytes")),
                        sum(r["mismatches"] for r in rows)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--suite", choices=["replay", "adaptive", "both", "components"], default="replay")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--capacity", type=int, default=8 << 20)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1 or os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Use assertions, PYTHONHASHSEED=0 and positive repeats")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(aewo.__file__), Path(aewo.__file__).with_name("galaxy_store.py")]
    meta = dict(trajectories=sha(trajectories()), galaxy=GALAXY, capacity=args.capacity,
                repeats=args.repeats, suite=args.suite, python=sys.version, numpy=np.__version__,
                pandas=pd.__version__, cpu=platform.processor(), system=platform.platform(),
                sources={s.name: sha(s.read_bytes()) for s in sources}, variants=VARIANTS)
    (out / "protocol.json").write_text(json.dumps(meta, indent=2))
    store = galaxy()
    for task, modes in [(replay, REPLAY), (adaptive, ABLATIONS)]:
        if args.suite == "components" and task is replay:
            modes = ABLATIONS
        elif args.suite not in ("both", task.__name__):
            continue
        data = recorded(store) if task is replay else populations(store)
        levels = [4, 8, 12] if modes is REPLAY else [12]
        reference = task(aewo.Execution(store, mode="independent"), data, levels[0])
        oracle = fingerprint(reference)
        (out / f"{task.__name__}-oracle.txt").write_text(oracle)
        print(task.__name__, "independent oracle", oracle, flush=True)
        for c in levels:
            for rep in range(args.repeats):
                offset = rep % len(modes)
                for name in modes[offset:] + modes[:offset]:
                    row = trial(store, task, data, name, c, args.capacity, reference)
                    assert row["digest"] == oracle
                    row.update(task=task.__name__, method=name, concurrency=c, repetition=rep+1)
                    with (out / "runs.jsonl").open("a") as log:
                        print(json.dumps(row, allow_nan=False), file=log)
                    summarize(out)
                    print(c, rep+1, name, round(row["wall_s"], 3), row["physical_scans"],
                          round(row["optimizer_ms"]), row["shared_requests"], flush=True)


if __name__ == "__main__":
    main()
