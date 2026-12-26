import csv
import gc
from pathlib import Path
import sys
from time import perf_counter
import timeit

import run_aewo as bench
import shared_demand as micro
from run_aewo import aewo


def replay_selection(out, events):
    with (out / "selection.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rep", "incremental", "calls", "selection_ms", "recomputed", "mismatches"])
        for rep in range(20):
            for enabled in ((True, False) if rep % 2 == 0 else (False, True)):
                opt = aewo.JointOptimizer(262144, 16, incremental=enabled)
                elapsed = errors = 0
                gc.collect()
                for history, args, expected in events:
                    opt.history.clear()
                    opt.history.extend(history)
                    start = perf_counter()
                    selected = opt.select(*args)
                    elapsed += perf_counter() - start
                    errors += selected != expected
                writer.writerow([rep+1, enabled, len(events), elapsed*1000, opt.recomputed, errors])


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    store = bench.galaxy()
    regions = bench.populations(store)
    ids = {r.signature: i for i, r in enumerate(regions)}
    control = aewo.Execution(store, mode="independent")
    with (out/"copy_calibration.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["u", "cells", "ns_per_cell", "repeat"])
        for i, region in enumerate(regions):
            table = control.session().counts(region, ("redshift", "g"))
            for rep, seconds in enumerate(timeit.repeat(table.copy, repeat=5, number=100000)):
                writer.writerow([i, len(table), 1e9 * seconds / (100000 * len(table)), rep+1])

    def label(q):
        return str(ids[q.population]) + "_" + "-".join(q.keys)

    events = []
    with (out/"replacements.csv").open("x", newline="") as f, (out/"diagnosis.csv").open("x", newline="") as g:
        trace, summary = csv.writer(f), csv.writer(g)
        trace.writerow(["task", "model", "dispatch", "requests", "scans", "removed", "admitted", "bytes"])
        summary.writerow(["task", "model", "scans", "evictions", "hits", "digest"])
        for name, roles in [("together", "ACDABCADBCDA"), ("split", micro.ROLES), ("tight", None)]:
            digest = None
            for variant in ("full", "no_joint", "no_increment", "no_frontier"):
                e = aewo.Execution(store, capacity=18428 if roles else 262144,
                                   feedback_costs=False, **bench.VARIANTS[variant])
                original = e._execute_batch
                if variant == "full" and name == "tight":
                    select = e.optimizer.select

                    def capture(batch, cache, produced, costs, access):
                        keep = select(batch, cache, produced, costs, access)
                        args = batch, dict(cache), dict(produced), dict(costs), dict(access)
                        events.append((tuple(e.optimizer.history), args, keep))
                        return keep

                    e.optimizer.select = capture
                step = removed = 0

                def logged(batch):
                    nonlocal step, removed
                    before = set(e.cache)
                    n = e.stats["physical_scans"]
                    original(batch)
                    step += 1
                    gone = before - e.cache.keys()
                    removed += len(gone)
                    trace.writerow([name, variant, step, " ".join(label(row[1]) for row in batch),
                                    e.stats["physical_scans"] - n,
                                    " ".join(sorted(map(label, gone))),
                                    " ".join(sorted(map(label, e.cache.keys()-before))), e.bytes])
                    assert e.bytes == sum(entry[1] for entry in e.cache.values()) <= e.capacity
                    assert {k:v for b in e.by_region.values() for k,v in b.items()} == e.cache

                e._execute_batch = logged
                result = micro.execute(e, regions, roles) if roles else bench.adaptive(e, regions, 12)
                h = bench.fingerprint(result)
                if digest is None:
                    digest = h
                assert digest == h
                summary.writerow([name, variant, e.stats["physical_scans"], removed, e.stats["exact_hits"], h])
    replay_selection(out, events)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
