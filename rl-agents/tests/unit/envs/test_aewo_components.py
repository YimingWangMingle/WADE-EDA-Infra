from collections import Counter
from itertools import combinations
from random import Random

import numpy as np
import pytest

from kreda.envs.aewo import Execution, JointOptimizer, Request, _plans, _price_batch


def test_compiled_selection_cost_matches_physical_enumeration():
    rng = Random(121)
    keys = [Request((), k) for k in [("r",), ("u",), ("r", "u"), ("g",)]]
    tables = {k: ({(0,): 2}, 1) for k in keys}
    for width in range(1, 8):
        batch = tuple(rng.choices(keys, k=width))
        costs = {k: rng.uniform(0.1, 4) for k in keys}
        for fraction in [0, 0.5, 1]:
            access = dict(exact=0.2, projection=0.6, group_fraction=fraction)
            joint = _price_batch(batch, tables, costs, access, True)
            standalone = _price_batch(batch, tables, costs, access, False)
            for n in range(len(keys) + 1):
                for ks in combinations(keys, n):
                    available = {k: tables[k] for k in ks}
                    assert joint(ks) == pytest.approx(_plans(batch, available, costs, access)[0])
                    separate = sum(_plans((q,), available, costs, access)[0] for q in batch)
                    assert standalone(ks) == pytest.approx(separate)


def test_joint_respects_duplicate_consumers_and_no_increment_rebuilds():
    a, b = Request((), ("r",)), Request((("u", 2),), ("g",))
    tables = {a: ({}, 1), b: ({}, 1)}
    costs, access = {a: 5, b: 8}, dict(exact=0.01, projection=0.2, change=0.1)
    for joint, incremental in [(True, True), (True, False), (False, True)]:
        opt = JointOptimizer(1, 4, joint=joint, incremental=incremental)
        opt.history.append((a, a))
        for _ in range(2):
            assert opt.select((b,), {}, tables, costs, access) == ({b} if joint else {a})
        assert opt.recomputed == (2 if incremental else 4)


def test_no_frontier_keeps_fifo_and_allows_adjacent_sharing(store):
    e = Execution(store, use_frontier=False)
    a, b, c = [e.session() for _ in range(3)]
    b.source_region = (("g", 1),)
    a.delivered, b.delivered, c.delivered = 0, .0001, .0002
    assert e.generation_order([c, b, a], 2, .0003) == [a, b]
    e.pending = [(s, Request(s.source_region, ("r",)), None, s.delivered, None)
                 for s in (a, b, c)]
    assert e.frontier(.0003)[0] == e.pending[:1]
    e.pending.pop(1)
    assert e.frontier(.0003)[0] == e.pending


def test_factorized_and_dense_counts_against_numpy(store):
    e = Execution(store)
    root = store.root()
    store._bin_codes.loc[0, "r"] = -1
    keys = store.exploration_columns
    batch = [(None, Request((), ("r", k)), root, 0, None) for k in keys if k != "r"]
    results, _ = e.scan(batch)
    for (_, query, *_), value in zip(batch, results, strict=True):
        expected = Counter(map(tuple, store._bin_codes[list(query.keys)].to_numpy()))
        assert value == expected
        assert e._histogram(root, query.keys, None) == expected
    empty = type("Empty", (), {"row_count": 0, "row_indices": np.array([], dtype=int)})()
    assert e._histogram(empty, ("g", "r"), None) == {}


@pytest.mark.parametrize("joint", [True, False])
def test_duplicate_prices_include_one_copy_per_consumer(joint):
    query = Request((), ("a",))
    finer = Request((), ("a", "b"))
    tables = {query: ({(1,): 2}, 1), finer: ({(1, 2): 2}, 2)}
    access = dict(exact=0.1, projection=0.4, group_fraction=0.5)
    costs = {query: 1}
    for n in [1, 2, 4, 7, 12]:
        batch = (query,) * n
        price = _price_batch(batch, tables, costs, access, joint)
        for subset in [(), (query,), (finer,), (finer, query)]:
            chosen = {k: tables[k] for k in subset}
            reference = (_plans(batch, chosen, costs, access)[0] if joint else
                         n * _plans((query,), chosen, costs, access)[0])
            assert price(subset) == pytest.approx(reference)


@pytest.mark.parametrize("joint", [True, False])
@pytest.mark.parametrize("incremental", [True, False])
def test_admission_uses_prior_demand_and_keeps_index_consistent(joint, incremental):
    engine = Execution(None, capacity=100, joint=joint, incremental=incremental, history=4)
    a, b, c = [Request((i,), ("u",)) for i in range(3)]
    engine.cost = {a: 1, b: 1, c: 1}

    def miss(q):
        engine._materialize((q,), {q: ({(0,): 2}, 100)})
        engine.optimizer.history.append((q,))
        indexed = {k: entry for bucket in engine.by_region.values() for k, entry in bucket.items()}
        assert indexed == engine.cache
        assert engine.bytes == sum(n for _, n in engine.cache.values()) == 100
        assert len(engine.by_region) == 1
        return next(iter(engine.cache))

    assert miss(a) == a
    assert miss(b) == a
    assert miss(b) == a
    assert miss(b) == b
    assert miss(c) == b
    assert engine.stats["evictions"] == 1


def test_recent_curve_reuse_requires_same_costs_and_is_bounded():
    opt = JointOptimizer(1, 2)
    a, b = Request((1,), ("r",)), Request((2,), ("r",))
    access = dict(exact=0.01, projection=0.2, change=0.1)
    costs = {a: 1, b: 2}
    tables = {a: ({}, 1), b: ({}, 1)}
    opt.history.append((a,))
    assert opt.select((b,), {}, tables, costs, access) == {b}
    opt.select((), {}, {}, costs, access)
    assert opt.select((b,), {}, tables, costs, access) == {b}
    assert opt.recomputed == 2
    for i in range(3, 12):
        costs[a] = i
        assert opt.select((b,), {}, tables, costs, access) == {a}
        assert len(opt.recent) <= 4
    assert opt.recomputed == 11
