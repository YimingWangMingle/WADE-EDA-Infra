from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import isfinite
from sys import getsizeof
from threading import Condition
from time import perf_counter
from weakref import WeakSet

import numpy as np


@dataclass(frozen=True)
class Request:
    population: tuple
    keys: tuple
    measure: tuple = ("count",)

    def covers(self, other):
        return (
            self.population == other.population
            and self.measure == other.measure
            and set(other.keys).issubset(self.keys)
        )


@dataclass(frozen=True)
class Total:
    numerator: Fraction | int
    denominator: int

    def __add__(self, other):
        if other == 0:
            return self
        return Total(self.numerator + other.numerator, self.denominator + other.denominator)

    __radd__ = __add__


class Dispatch:
    def __init__(self, engine, batch):
        self.engine = engine
        self.batch = batch

    def __enter__(self):
        self.engine.running = True

    def __exit__(self, kind, error, traceback):
        self.engine.running = False
        if error is not None:
            for *_, future in self.batch:
                if not future.done():
                    future.set_exception(error)
        self.engine.cv.notify_all()
        return isinstance(error, Exception)


def project(table, source, target):
    if source == target:
        return table.copy()
    pos = [source.index(k) for k in target]
    result = Counter()
    for group, n in table.items():
        result[tuple(group[i] for i in pos)] += n
    return dict(result)


def size(table, key):
    return (
        getsizeof(table)
        + getsizeof(key)
        + getsizeof(key.population)
        + getsizeof(key.keys)
        + sum(
            getsizeof(g)
            + sum(map(getsizeof, g))
            + getsizeof(n)
            + (getsizeof(n.numerator) + getsizeof(n.denominator) if isinstance(n, Total) else 0)
            for g, n in table.items()
        )
    )


def _pareto(points, capacity):
    best = float("inf")
    result = []
    cheapest = {}
    for used, cost, keys in points:
        if used <= capacity and (used not in cheapest or cost < cheapest[used][0]):
            cheapest[used] = cost, keys
    for used in sorted(cheapest):
        cost, keys = cheapest[used]
        if used <= capacity and cost < best:
            result.append((used, cost, keys))
            best = cost
    return result


def _merge_curves(left, right, capacity):
    cheapest = {}
    for a, x, u in left:
        for b, y, v in right:
            used = a + b
            if used > capacity:
                break
            cost = x + y
            if used not in cheapest or cost < cheapest[used][0]:
                cheapest[used] = cost, u, v
    curve, best = [], float("inf")
    for used in sorted(cheapest):
        cost, u, v = cheapest[used]
        if cost < best:
            curve.append((used, cost, u | v))
            best = cost
    return curve


def _plans(frontier, tables, costs, access, latency=0.0):
    count = len(frontier)
    if count == 1:
        q = frontier[0]
        best, source = costs.get(q, 1e-5), None
        for key, (table, _) in tables.items():
            if key.covers(q):
                charge = max(1, len(table)) * access["exact" if key == q else "projection"]
                if charge < best:
                    best, source = charge, key
        return best * (1 + latency), ((1, source),)
    full = (1 << count) - 1
    options = defaultdict(list)
    for i, q in enumerate(frontier):
        options[1 << i].append((costs.get(q, 1e-5), None))
        for key, (table, _) in tables.items():
            if key.covers(q):
                kind = "exact" if q == key else "projection"
                options[1 << i].append((max(1, len(table)) * access[kind], key))
    singletons = [(*min(options[1 << i], key=lambda p: p[0]), i) for i in range(count)]
    if all(key is not None for _, key, _ in singletons):
        singletons.sort(key=lambda p: p[0])
        total = sum(t * (1 + latency * (count - j))
                    for j, (t, _, _) in enumerate(singletons))
        if total < min(costs.get(q, 1e-5) for q in frontier):
            return total, tuple((1 << i, k) for _, k, i in singletons)
    masks = range(1, full + 1) if count <= 6 else sorted({
        full, *(sum(1 << i for i, q in enumerate(frontier) if key.covers(q))
                for key in frontier)
    })
    for mask in masks:
        if mask.bit_count() > 1:
            consumers = [q for i, q in enumerate(frontier) if mask & (1 << i)]
            charges = [costs.get(q, 1e-5) for q in dict.fromkeys(consumers)]
            work = max(charges)
            work += access.get("group_fraction", 0.0) * (sum(charges) - work)
            options[mask].append((work, None))

    @lru_cache(None)
    def solve(left):
        if not left:
            return 0.0, ()
        best = float("inf")
        for mask, choices in options.items():
            if mask & left != mask or (not latency and not mask & (left & -left)):
                continue
            work, source = min(choices, key=lambda p: p[0])
            rest, tail = solve(left ^ mask)
            value = work * (1 + latency * left.bit_count()) + rest
            if value < best:
                best, plans = value, ((mask, source),) + tail
        return best, plans

    return solve(full)


def _price_batch(batch, tables, costs, access, joint):
    if len(batch) == 1 or batch.count(batch[0]) == len(batch):
        q = batch[0]
        miss = costs.get(q, 1e-5) * (1 if joint else len(batch))
        reads = [(len(batch) * max(1, len(t)) * access["exact" if k == q else "projection"], k)
                 for k, (t, _) in tables.items() if k.covers(q)]
        reads.sort(key=lambda pair: pair[0])

        def identical(chosen):
            for amount, key in reads:
                if key in chosen:
                    return min(miss, amount)
            return miss

        return identical

    if joint and len(batch) > 6:
        return lambda chosen: _plans(batch, {k: tables[k] for k in chosen}, costs, access)[0]

    fraction = access.get("group_fraction", 0.0)
    rows = []
    for q, n in sorted(Counter(batch).items(), key=lambda x: costs.get(x[0], 1e-5), reverse=True):
        reads = [(max(1, len(t)) * access["exact" if k == q else "projection"], k)
                 for k, (t, _) in tables.items() if k.covers(q)]
        reads.sort(key=lambda x: x[0])
        rows.append((costs.get(q, 1e-5), reads, n))

    def price(chosen):
        total, best = 0.0, float("inf")
        for scan, reads, n in rows:
            for charge, k in reads:
                if k in chosen:
                    break
            else:
                charge = scan
            read = n * min(charge, scan)
            if joint:
                best = min(best + min(read, fraction * scan), total + scan)
            total += read
        return min(total, best)

    return price


def _bundles(frontier, tables, capacity, width=8):
    covers = {k: {q for q in frontier if k.covers(q)} for k in tables}
    partial = [(0, frozenset(), frozenset(frontier))]
    while partial:
        candidates = {}
        for used, chosen, missing in partial:
            if not missing:
                yield chosen
                continue
            consumer = next(q for q in frontier if q in missing)
            for key, answers in covers.items():
                size = used + tables[key][1]
                if consumer in answers and size <= capacity:
                    keys = chosen | {key}
                    candidates[keys] = size, keys, missing - answers
        partial = sorted(candidates.values(), key=lambda p: (p[0], len(p[2])))[:width]


class JointOptimizer:

    def __init__(self, capacity, window, *, joint=True, incremental=True):
        self.capacity = capacity
        self.joint = joint
        self.incremental = incremental
        self.components = 0
        self.history = deque(maxlen=window)
        self.leaves = {}
        self.tree = {}
        self.recent = OrderedDict()
        self.width = 1
        self.recomputed = 0

    def _components(self, references, available):
        parents = list(range(len(references)))
        owners = {}

        def root(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i

        by_region = defaultdict(list)
        for k in available:
            by_region[k.population, k.measure].append(k)
        for i, batch in enumerate(references):
            for k in by_region[batch[0].population, batch[0].measure]:
                if any(k.covers(q) for q in batch):
                    parents[root(i)] = root(owners.setdefault(k, i))
        batches, keys = defaultdict(list), defaultdict(list)
        for i, batch in enumerate(references):
            batches[root(i)].append(batch)
        for k in available:
            keys[root(owners[k]) if k in owners else None].append(k)
        for component, group in keys.items():
            yield tuple(batches[component]), tuple(group)

    def _local(self, batches, tables, old, costs, access, fits=False):
        candidates = tuple(tables)
        if fits and old == frozenset(candidates):
            work = sum(_price_batch(b, tables, costs, access, self.joint)(old) for b in batches)
            return [(sum(n for _, n in tables.values()), work, old)]
        if not batches and len(candidates) > 6:
            states = (frozenset(candidates[i:]) for i in range(len(candidates) + 1))
        elif len(candidates) <= 6:
            fixed = old if fits else frozenset()
            remaining = tuple(k for k in candidates if k not in fixed)
            states = (fixed.union(s) for n in range(len(remaining) + 1)
                      for s in combinations(remaining, n))
        else:
            states = {old, frozenset(), frozenset(candidates)}
            for k in candidates:
                states.update((frozenset([k]), old - {k}, old | {k}))
            for batch in batches if self.joint else ():
                for bundle in _bundles(batch, tables, self.capacity):
                    states.update((bundle, old | bundle))

        groups = {}
        for b in batches:
            key = b if len(b) == 1 else frozenset(Counter(b).items())
            if key in groups:
                groups[key][1] += 1
            else:
                groups[key] = [_price_batch(b, tables, costs, access, self.joint), 1]
        prices = list(groups.values())

        def points():
            for keys in states:
                size = sum(tables[k][1] for k in keys)
                if size > self.capacity:
                    continue
                work = sum(price(keys) * n for price, n in prices)
                change = access["change"] * sum(tables[k][1] for k in keys ^ old)
                yield size, work + change, keys

        return _pareto(points(), self.capacity)

    def select(self, current, cache, produced, costs, access):
        if not self.incremental:
            self.leaves.clear()
            self.tree.clear()
            self.width = 1
        available = {**cache, **produced}
        references = [*self.history, *([current] if current else [])]
        problems = {}
        untouched = frozenset()
        fits = sum(n for _, n in available.values()) <= self.capacity
        for batches, keys in self._components(references, available):
            old = frozenset(k for k in keys if k in cache)
            if not batches and fits:
                untouched = old
                continue
            signature = (fits, batches, tuple((k, available[k][1], len(available[k][0])) for k in keys),
                         old, tuple(costs.get(q) for b in batches for q in b),
                         tuple(access.items()) if batches else access["change"])
            problems[signature] = batches, keys, old

        self.components += len(problems)
        dirty = set()
        for sig in self.leaves.keys() - problems.keys():
            slot = self.leaves.pop(sig)
            self.tree.pop(self.width + slot)
            dirty.add(slot)
        if len(problems) > self.width:
            leaves = {slot: self.tree[self.width + slot] for slot in self.leaves.values()}
            self.width = 1 << (len(problems) - 1).bit_length()
            self.tree = {self.width + slot: v for slot, v in leaves.items()}
            dirty.update(leaves)
        free = iter(sorted(set(range(self.width)) - set(self.leaves.values())))
        for sig, (batches, keys, old) in problems.items():
            if sig not in self.leaves:
                slot = next(free)
                self.leaves[sig] = slot
                choices = self.recent.pop(sig, None)
                if choices is None:
                    choices = self._local(
                        batches, {k: available[k] for k in keys}, old, costs, access, fits)
                    self.recomputed += 1
                if self.incremental and not fits and len(keys) <= 6:
                    self.recent[sig] = choices
                    if len(self.recent) > 2 * self.history.maxlen:
                        self.recent.popitem(last=False)
                self.tree[self.width + slot] = choices[-1:] if fits else choices
                dirty.add(slot)
        empty = [(0, 0.0, frozenset())]
        nodes = {(self.width + i) // 2 for i in dirty}
        while nodes and 0 not in nodes:
            for node in nodes:
                left = self.tree.get(2 * node, empty)
                right = self.tree.get(2 * node + 1, empty)
                self.tree[node] = _merge_curves(left, right, self.capacity)
            nodes = {n // 2 for n in nodes}
        return self.tree.get(1, empty)[-1][2] | untouched


class Execution:
    def __init__(
        self,
        store,
        mode="aewo",
        capacity=8 << 20,
        wait_ms=2.0,
        latency_weight=1.0,
        history=16,
        lookahead=3,
        policy_version="initial",
        frontier_size=8,
        *,
        use_frontier=True,
        joint=True,
        incremental=True,
        feedback_costs=True,
    ):
        if (
            mode not in {"independent", "exact", "aewo"}
            or capacity < 0
            or history < 1
            or not 1 <= frontier_size <= 12
            or lookahead < 1
        ):
            raise ValueError("invalid execution configuration")
        if any(not isfinite(v) or v < 0 for v in (wait_ms, latency_weight)):
            raise ValueError("invalid scheduler costs")
        self.store, self.mode, self.capacity = store, mode, int(capacity)
        self.delay, self.weight, self.lookahead = wait_ms / 1000, latency_weight, lookahead
        self.version = str(policy_version)
        self.frontier_size = frontier_size
        self.use_frontier = use_frontier
        self.feedback_costs = feedback_costs
        self.optimizer = JointOptimizer(self.capacity, history, joint=joint, incremental=incremental)
        self.access_cost = {"exact": 2e-9, "projection": 1e-7, "change": 1e-10,
                            "group_fraction": 0.5}
        self.cache, self.cost, self.bytes = OrderedDict(), {}, 0
        self.by_region = {}
        self.stats, self.sessions = Counter(), WeakSet()
        self.cv, self.pending, self.running = Condition(), [], False

    def session(self):
        with self.cv:
            s = Session(self)
            self.sessions.add(s)
            return s

    def report(self):
        with self.cv:
            work = sum(
                self.stats[k]
                for k in (
                    "service_seconds",
                    "evidence_seconds",
                    "operator_seconds",
                    "retrieval_seconds",
                    "admission_seconds",
                )
            )
            return dict(
                {
                    "requests": 0,
                    "rollups": 0,
                    "logical_steps": 0,
                    "physical_scans": 0,
                    "exact_hits": 0,
                    "shared_requests": 0,
                    "evidence_rows": 0,
                }
                | dict(self.stats),
                cache_bytes=self.bytes,
                components=self.optimizer.components,
                recomputed=self.optimizer.recomputed,
                mode=self.mode,
                capacity=self.capacity,
                measured_work_seconds=work,
                grouped_cost_seconds=work + self.weight * self.stats["latency_seconds"],
            )

    def reset_policy(self, version):
        with self.cv:
            self.version = str(version)

    def generation_order(self, sessions, slots, now):
        ready = sorted((s for s in sessions if s.active and s.remaining > 0 and not s.busy),
                       key=lambda s: s.delivered)
        if not ready or not self.use_frontier:
            return ready[:slots]
        anchor = ready[0].source_region
        return sorted(ready, key=lambda s: (
            now < s.delivered + self.delay,
            now < s.delivered + self.delay and s.source_region != anchor,
        ))[:slots]

    def frontier(self, now):
        head = min(self.pending, key=lambda row: row[3])
        if self.mode != "aewo":
            return [head], 0.0
        query = head[1]
        if not self.use_frontier:
            rows = []
            for row in sorted(self.pending, key=lambda r: r[3]):
                if (row[1].population, row[1].measure) != (query.population, query.measure):
                    break
                rows.append(row)
            return rows[:self.frontier_size], 0.0
        rows = sorted((r for r in self.pending if r[1].population == query.population
                       and r[1].measure == query.measure), key=lambda r: r[3])
        batch = rows[:self.frontier_size]
        wait = max(0.0, head[3] + self.delay - now)
        if (len(batch) == self.frontier_size or query in self.cache
                or not any(s.active and not s.busy and s.generating for s in self.sessions)):
            wait = 0.0
        return batch, wait

    def _execute_batch(self, batch):
        frontier = tuple(row[1] for row in batch)
        answers = [None] * len(batch)
        produced = {}
        if self.mode == "aewo":
            plan_start = perf_counter()
            for _, q, region, *_ in batch:
                if q not in self.cost:
                    if len(self.cost) >= 2048:
                        self.cost.pop(next(iter(self.cost)))
                    self.cost[q] = 1e-4 + region.row_count * 1e-7
            sources = self.by_region.get((frontier[0].population, frontier[0].measure), {})
            _, plans = _plans(frontier, sources, self.cost, self.access_cost, self.weight)
            self.stats["plan_seconds"] += perf_counter() - plan_start
        else:
            plans = [(1, frontier[0] if self.mode == "exact" and frontier[0] in self.cache else None)]

        for mask, key in plans:
            indices = [i for i in range(len(batch)) if mask & (1 << i)]
            if key is not None and key in self.cache and key.covers(frontier[indices[0]]):
                i = indices[0]
                start = perf_counter()
                answers[i] = project(self.cache[key][0], key.keys, frontier[i].keys)
                self.cache.move_to_end(key)
                if self.mode == "aewo":
                    self.by_region[key.population, key.measure].move_to_end(key)
                self.stats["exact_hits" if key == frontier[i] else "rollups"] += 1
                self.stats["retrieval_seconds"] += perf_counter() - start
            else:
                self._scan_plan(batch, indices, answers, produced)


        start = perf_counter()
        if self.mode == "aewo":
            if produced:
                self._materialize(frontier, produced)
            self.optimizer.history.append(frontier)
        elif self.mode == "exact":
            for k, entry in produced.items():
                while self.bytes + entry[1] > self.capacity:
                    self.bytes -= self.cache.popitem(last=False)[1][1]
                self.cache[k] = entry
                self.bytes += entry[1]
        self.stats["admission_seconds"] += perf_counter() - start
        self.stats["peak_cache_bytes"] = max(self.stats["peak_cache_bytes"], self.bytes)
        for row, answer in zip(batch, answers, strict=True):
            row[4].set_result(answer)

    def _materialize(self, frontier, produced):
        start = perf_counter()
        fits = self.bytes + sum(entry[1] for entry in produced.values()) <= self.capacity
        if fits:
            identity = frontier[0].population, frontier[0].measure
            residents = self.by_region.get(identity, {})
            keep = self.optimizer.select(frontier, residents, produced, self.cost, self.access_cost)
            evicted = ()
        else:
            history = self.optimizer.history
            candidates = {k: entry for k, entry in produced.items()
                          if any(k.covers(q) for b in history for q in b)}
            if candidates:
                keep = self.optimizer.select((), self.cache, candidates, self.cost, self.access_cost)
                evicted = self.cache.keys() - keep
            else:
                keep, evicted = (), ()
        self.stats["selection_seconds"] += perf_counter() - start
        self.stats["selection_events"] += 1
        for k in evicted:
            self.bytes -= self.cache.pop(k)[1]
            identity = k.population, k.measure
            del self.by_region[identity][k]
            if not self.by_region[identity]:
                del self.by_region[identity]
            self.stats["evictions"] += 1
        for k, entry in produced.items():
            if k in keep:
                self.cache[k] = entry
                self.by_region.setdefault((k.population, k.measure), OrderedDict())[k] = entry
                self.bytes += entry[1]

    def _scan_plan(self, batch, indices, answers, produced):
        rows = [batch[i] for i in indices]
        start = perf_counter()
        try:
            self.cv.release()
            try:
                values, groups = self.scan(rows)
            finally:
                self.cv.acquire()
        except (MemoryError, ValueError, OverflowError):
            if len(indices) == 1:
                raise
            for i in indices:
                self._scan_plan(batch, [i], answers, produced)
            return
        elapsed = perf_counter() - start
        self.stats.update(physical_scans=1, input_rows=rows[0][2].row_count,
                          service_seconds=elapsed, shared_requests=len(rows) - 1)
        for i, value in zip(indices, values, strict=True):
            answers[i] = value
        if self.mode == "independent":
            return
        for q, table in groups.items():
            if len(self.cost) >= 2048 and q not in self.cost:
                self.cost.pop(next(iter(self.cost)))
            if self.feedback_costs:
                self.cost[q] = 0.8 * self.cost.get(q, elapsed) + 0.2 * elapsed
            if q not in self.cache:
                n = size(table, q)
                if n <= self.capacity:
                    produced[q] = table, n

    def execute(self, session, region, keys, measure=("count",)):
        if region.snapshot is not self.store.snapshot:
            raise ValueError("region belongs to a different snapshot")
        if len(keys) != len(set(keys)) or any(
            k not in self.store.exploration_columns for k in keys
        ):
            raise ValueError("invalid grouping keys")
        q = Request(region.signature, tuple(keys), measure)
        start = perf_counter()
        future = Future()
        with self.cv:
            if session.busy:
                raise RuntimeError("dependent request submitted before its predecessor returned")
            session.busy = True
            session.issued = q
            self.stats["requests"] += 1
            try:
                self.pending.append((session, q, region, start, future))
                self.cv.notify_all()
                while not future.done():
                    if self.running:
                        self.cv.wait()
                        continue
                    batch, delay = self.frontier(perf_counter())
                    if delay > 0:
                        before = perf_counter()
                        self.cv.wait(delay)
                        self.stats["scheduler_wait_seconds"] += perf_counter() - before
                        continue
                    chosen = {id(row) for row in batch}
                    self.pending = [row for row in self.pending if id(row) not in chosen]
                    with Dispatch(self, batch):
                        self._execute_batch(batch)
                return future.result()
            finally:
                session.busy = False
                session.issued = None
                self.stats["latency_seconds"] += perf_counter() - start

    def scan(self, batch):
        region = batch[0][2]
        keys = tuple(dict.fromkeys(k for _, q, *_ in batch for k in q.keys))
        measure = batch[0][1].measure
        if (measure == ("count",) and len(batch) > 1
                and len(keys) > max(len(row[1].keys) for row in batch)
                and np.prod([self.store.bin_count(k)+1 for k in keys], dtype=object) > 4096):
            arrays = {k: self.store._bin_codes[k].to_numpy()[region.row_indices] for k in keys}
            results = {}
            for q in dict.fromkeys(row[1] for row in batch):
                results[q] = self._histogram(region, q.keys, arrays)
            return [results[row[1]].copy() for row in batch], results
        if measure != ("count",):
            kind, column, *args = measure
            db = self.store._bin_codes if kind == "proportion" else self.store._frame
            data = db.loc[region.row_indices, column].to_numpy()
            groups = (
                self.store._bin_codes.loc[region.row_indices, list(keys)].to_numpy()
                if keys
                else ((),) * len(data)
            )
            table = {}
            for group, value in zip(groups, data):
                group = tuple(map(int, group))
                valid = value >= 0 if kind == "proportion" else np.isfinite(value)
                add = (
                    (int(value == args[0]) if kind == "proportion" else Fraction(float(value)))
                    if valid
                    else 0
                )
                table[group] = table.get(group, 0) + Total(add, int(valid))
        else:
            table = self._histogram(region, keys, None)
        results = {q: project(table, keys, q.keys) for q in dict.fromkeys(row[1] for row in batch)}
        answers = [results[row[1]].copy() for row in batch]
        if len(batch) > 1:
            results[Request(batch[0][1].population, keys, measure)] = table
        return answers, results

    def _histogram(self, region, keys, arrays):
        def column(k):
            return arrays[k] if arrays is not None else self.store._bin_codes[k].to_numpy()[region.row_indices]

        if keys:
            if len(keys) == 1:
                values = column(keys[0])
                counts = np.bincount(values.astype(np.int64) + 1)
                table = {(int(i) - 1,): int(counts[i]) for i in np.flatnonzero(counts)}
            else:
                dims = tuple(self.store.bin_count(k) + 1 for k in keys)
                if np.prod(dims, dtype=object) <= 1 << 18:
                    ids = np.zeros(region.row_count, dtype=np.int64)
                    for k, radix in zip(keys, dims, strict=True):
                        ids *= radix
                        ids += column(k)
                        ids += 1
                    counts = np.bincount(ids)
                    used = np.flatnonzero(counts)
                    groups = np.column_stack(np.unravel_index(used, dims)) - 1
                    counts = counts[used]
                else:
                    values = np.column_stack([column(k) for k in keys])
                    groups, counts = np.unique(values, axis=0, return_counts=True)
                table = {tuple(map(int, g)): int(n) for g, n in zip(groups, counts)}
        else:
            table = {(): region.row_count} if region.row_count else {}
        return table


class Session:
    _wade_execution = None

    def __init__(self, engine):
        self.engine = engine
        self.source_region = ()
        self.remaining = 1
        self.busy = self.generating = False
        self.issued = None
        self.capture = False
        self.records = {}
        self.active = True
        self.generation_seconds = 0.0
        self.delivered = perf_counter()

    def __getattr__(self, name):
        return getattr(self.engine.store, name)

    def reset_history(self, horizon):
        with self.engine.cv:
            self.source_region = ()
            self.records.clear()
            self.remaining = horizon
            self.active = True
            self.generating = False
            self.generation_seconds = 0.0
            self.delivered = perf_counter()

    def decision_ready(self):
        with self.engine.cv:
            self.generating = self.active
            self.delivered = perf_counter()
            self.engine.cv.notify_all()

    def decision_made(self):
        with self.engine.cv:
            if self.generating:
                self.generation_seconds = max(0.0, perf_counter() - self.delivered)
            self.generating = False
            self.engine.cv.notify_all()

    def begin_action(self):
        with self.engine.cv:
            self.decision_made()
            self.engine.stats["logical_steps"] += 1

    def finish_action(self, action, candidates, done):
        with self.engine.cv:
            self.source_region = candidates[0].signature if candidates else ()
            self.remaining = max(0, self.remaining - 1)
            self.active = not done
            if not self.capture and not done:
                self.decision_ready()
            self.engine.cv.notify_all()

    def counts(self, region, keys):
        return self.engine.execute(self, region, keys)

    def aggregate(self, region, keys, measure):
        measure = tuple(measure)
        if measure == ("count",):
            return self.counts(region, keys)
        if (
            len(measure) < 2
            or measure[1] not in self.exploration_columns
            or not (
                measure[0] in ("avg", "sum")
                and len(measure) == 2
                or measure[0] == "proportion"
                and len(measure) == 3
                and 0 <= measure[2] < self.bin_count(measure[1])
            )
        ):
            raise ValueError("unsupported aggregate")
        kind = measure[0]
        state = ("numeric", measure[1]) if kind in ("avg", "sum") else measure
        totals = self.engine.execute(self, region, keys, state)
        if not keys and not totals:
            return {(): None}
        return {
            g: float(v.numerator / (1 if kind == "sum" else v.denominator))
            if v.denominator
            else None
            for g, v in totals.items()
        }

    def bin_counts(self, region, column):
        result = np.zeros(self.bin_count(column), dtype=np.float64)
        for (i,), n in self.counts(region, (column,)).items():
            if i >= 0:
                result[i] = n
        return result

    def observed(self, region, column):
        if region.snapshot is not self.engine.store.snapshot:
            raise ValueError("region belongs to a different snapshot")
        key = (region.signature, column)
        if key not in self.records:
            counts = self.bin_counts(region, column).astype(int).tolist()
            tic = perf_counter()
            data = self._frame.loc[region.row_indices, column].to_numpy(dtype=float)
            finite = data[np.isfinite(data)]
            record = {
                "valid_count": len(finite),
                "missing_count": region.row_count - len(finite),
                "mean": float(finite.mean()) if len(finite) else None,
                "std": float(finite.std()) if len(finite) else None,
                "bin_counts": counts,
            }
            with self.engine.cv:
                self.engine.stats["evidence_rows"] += region.row_count
                self.engine.stats["evidence_seconds"] += perf_counter() - tic
            self.records[key] = record
        return self.records[key]

    def facet(self, candidate, column, limit=10):
        if column in candidate.predicate_columns or limit <= 0:
            return self.engine.store.facet(candidate, column, limit)
        from kreda.envs.galaxy_store import SetPredicate

        counts = self.counts(candidate, (column,))
        bins = sorted(((-n, i) for (i,), n in counts.items() if i >= 0))
        return [
            self._candidate((*candidate.predicates, SetPredicate(column, i)))
            for _, i in bins[:limit]
        ]

    def _timed(self, name, *args):
        start = perf_counter()
        try:
            return getattr(self.engine.store, name)(*args)
        finally:
            with self.engine.cv:
                self.engine.stats["operator_seconds"] += perf_counter() - start

    def _candidate(self, predicates):
        return self._timed("_candidate", predicates)

    def supersets(self, candidate, limit=3):
        return self._timed("supersets", candidate, limit)

    def neighbors(self, candidate, column):
        return self._timed("neighbors", candidate, column)

    def distribution(self, candidate):
        return self._timed("distribution", candidate)
