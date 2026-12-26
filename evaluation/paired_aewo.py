import gc
import json
import os
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import numpy as np
import pandas as pd

import run_aewo as bench
import shared_demand as micro

aewo = bench.aewo
METHODS = ["full", "no_joint", "no_increment", "no_frontier"]
SUITES = {"fixed": 10, "tight": 10, "adaptive": 20, "together": 10, "split": 10, "shuffled": 20}
SEED = 20261224


def order(rep):
    rows = [(0, 1, 2, 3), (1, 2, 0, 3), (2, 3, 1, 0), (3, 2, 0, 1), (0, 3, 1, 2)]
    row = [METHODS[i] for i in rows[rep % len(rows)]]
    return row if rep % 10 < 5 else row[::-1]


def summarize(out):
    df = pd.read_json(out / "runs.jsonl", lines=True)
    df["wall_ms"] = 1000 * df.wall_s
    df["evictions"] = df.get("evictions", pd.Series(dtype=float)).fillna(0)
    cols = ["wall_ms", "physical_scans", "optimizer_ms", "recomputed", "evictions",
            "shared_requests", "exact_hits", "rollups", "peak_cache_bytes", "mismatches"]
    grouped = df.groupby(["suite", "method"])
    summary = grouped[cols].mean()
    summary["n"] = grouped.size()
    summary["sd_ms"] = grouped.wall_ms.std()
    summary["optimizer_sd_ms"] = grouped.optimizer_ms.std()
    summary.to_csv(out / "summary.csv")
    stats = []
    for name, part in df.groupby("suite"):
        assert part.groupby("rep").digest.nunique().eq(1).all()
        for metric in ("wall_ms", "physical_scans", "optimizer_ms", "recomputed"):
            table = part.pivot(index="rep", columns="method", values=metric)
            rng = np.random.default_rng(SEED)
            indices = rng.integers(0, len(table), (20000, len(table)))
            for arm in METHODS[1:]:
                diff = (table[arm] - table.full).to_numpy()
                low, high = np.quantile(diff[indices].mean(axis=1), [.025, .975])
                stats.append(dict(suite=name, other=arm, metric=metric, other_minus_full=diff.mean(),
                                  low=low, high=high, wins=sum(diff>0), ties=sum(diff==0), losses=sum(diff<0)))
    pd.DataFrame(stats).to_csv(out / "paired.csv", index=False)


def main(out):
    assert __debug__ and os.environ.get("PYTHONHASHSEED") == "0"
    out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    orders = ["".join(rng.sample(micro.ROLES, len(micro.ROLES))) for _ in range(SUITES["shuffled"])]
    sources = [Path(s) for s in (aewo.__file__, __file__, bench.__file__, micro.__file__)]
    manifest = dict(seed=SEED, suites=SUITES, roles=orders, together="ACDABCADBCDA", split=micro.ROLES,
                    order=[order(i) for i in range(10)], trajectories=bench.sha(bench.trajectories()),
                    galaxy=bench.GALAXY, variants=bench.VARIANTS, python=sys.version, system=platform.platform(),
                    numpy=np.__version__, pandas=pd.__version__,
                    hashes={s.name: bench.sha(s.read_bytes()) for s in sources})
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2))
    store = bench.galaxy()
    regions = bench.populations(store)
    traces = bench.recorded(store)
    control = aewo.Execution(store, mode="independent")
    sizes = [aewo.size(control.session().counts(r, ("redshift","g")),
                      aewo.Request(r.signature, ("redshift","g"))) for r in regions]
    assert min(sizes) * 2 > max(sizes) == 18428
    for name, repeats in SUITES.items():
        task = {"fixed": bench.replay, "tight": bench.adaptive, "adaptive": bench.adaptive}.get(name)
        inputs = traces if task is bench.replay else regions
        capacity = (262144 if name == "tight" else 8 << 20) if task else max(sizes)
        for rep in range(repeats):
            roles = orders[rep] if name == "shuffled" else manifest.get(name)
            if rep == 0 or name == "shuffled":
                oracle = aewo.Execution(store, mode="independent")
                ref = task(oracle, inputs, 12) if task else micro.execute(oracle, regions, roles)
                digest = bench.fingerprint(ref)
            line = {}
            for pos, method in enumerate(order(rep)):
                if task:
                    record = bench.trial(store, task, inputs, method, 12, capacity, ref)
                else:
                    engine = aewo.Execution(store, capacity=capacity, feedback_costs=False,
                                                  **bench.VARIANTS[method])
                    gc.collect()
                    start = perf_counter()
                    answers = micro.execute(engine, regions, roles)
                    wall = perf_counter() - start
                    report = engine.report()
                    assert answers == ref and report["requests"] == 240 and report["peak_cache_bytes"] <= capacity
                    record = dict(wall_s=wall, digest=bench.fingerprint(answers), mismatches=0,
                                  optimizer_ms=1000*(report["plan_seconds"] + report.get("selection_seconds", 0)),
                                  **report)
                assert record["digest"] == digest
                record.update(method=method, rep=rep+1, suite=name, position=pos+1, roles=roles)
                with (out / "runs.jsonl").open("a") as f:
                    print(json.dumps(record, allow_nan=False), file=f)
                line[method] = (round(record["wall_s"]*1000, 1), record["physical_scans"])
            print(name, rep+1, line, flush=True)
        summarize(out)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
