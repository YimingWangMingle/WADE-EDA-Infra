import numpy as np
import pytest

from kreda.envs.aewo import Execution, JointOptimizer, Request, _plans
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.environment import EvidenceEnv
from kreda.rl.release_feedback import supported

ACCESS = {"exact": 0.1, "projection": 0.2, "change": 0.1}


def test_bundle_eliminates_shared_scan_and_duplicate_requests():
    a, b = Request((), ("u",)), Request((), ("r",))
    costs = {a: 10, b: 10}
    tables = {a: ({}, 1), b: ({}, 1)}
    assert JointOptimizer(1, 2).select((a, b), {}, tables, costs, ACCESS) == set()
    assert JointOptimizer(2, 2).select((a, b), {}, tables, costs, ACCESS) == {a, b}
    work, plans = _plans((a, b, a), {}, costs, ACCESS)
    assert work == 10 and plans == ((7, None),)
    work, plans = _plans((a, b, a), tables, costs, ACCESS)
    assert work == pytest.approx(0.3) and len(plans) == 3


def test_incremental_components_and_storage_match_full_search():
    a, b, c = [Request((n,), ("u",)) for n in range(3)]
    available = {a: ({}, 2), b: ({}, 3), c: ({}, 1)}
    costs = {a: 6, b: 9, c: 4}
    opt = JointOptimizer(3, 3)
    opt.history.extend([(a,), (b,)])
    assert opt.select((c,), {}, available, costs, ACCESS) == {a, c}
    assert opt.recomputed == 3
    costs[b] = 15
    assert opt.select((c,), {}, available, costs, ACCESS) == {b}
    assert opt.recomputed == 4
    for batch in [(c,), (b,), (a,), (b, b)]:
        opt.history.append(batch)
        fresh = JointOptimizer(3, 3)
        fresh.history.extend(opt.history)
        assert opt.select((), {}, available, costs, ACCESS) == fresh.select(
            (), {}, available, costs, ACCESS)
    assert opt.select((), {}, {}, costs, ACCESS) == set()


def test_plan_connects_and_splits_components():
    a, b, both = (Request((), keys) for keys in [("u",), ("r",), ("u", "r")])
    costs = {a: 10, b: 10}
    opt = JointOptimizer(2, 3)
    opt.history.extend([(a,), (b,)])
    tables = {a: ({}, 2), b: ({}, 2)}
    opt.select((), {}, tables, costs, ACCESS)
    assert len(opt.leaves) == 2
    assert opt.select((), {}, {**tables, both: ({}, 2)}, costs, ACCESS) == {both}
    assert len(opt.leaves) == 1
    opt.select((), {}, tables, costs, ACCESS)
    assert len(opt.leaves) == 2


def test_slot_order_and_deadline(store):
    engine = Execution(store, wait_ms=10, frontier_size=2)
    a, b, c = [engine.session() for _ in range(3)]
    b.source_region = (("r", 0),)
    a.delivered, b.delivered, c.delivered = 0, 0.001, 0.002
    assert engine.generation_order([c, b, a], 2, 0.003) == [a, c]
    assert engine.generation_order([c, b, a], 2, 0.012) == [a, b]
    q = Request((), ("u",))
    engine.pending = [(s, q, store.root(), s.delivered, None) for s in (b, a, c)]
    rows, delay = engine.frontier(0.012)
    assert [r[0] for r in rows] == [a, b] and delay == 0


def test_rollup_and_snapshot_isolation(store):
    engine = Execution(store, wait_ms=0)
    session = engine.session()
    root = store.root()
    session.counts(root, ("u", "r"))
    expected = Execution(store, "independent").session().counts(root, ("u",))
    assert session.counts(root, ("u",)) == expected
    assert engine.report()["rollups"] == 1
    assert engine.report()["physical_scans"] == 1
    assert engine.bytes <= engine.capacity
    with pytest.raises(ValueError, match="snapshot"):
        session.counts(type("Foreign", (), {"snapshot": object()})(), ("u",))


def test_observed_only_and_invariant_history(store):
    def make(mode):
        return EvidenceEnv(GalaxyEDAEnv(Execution(store, mode).session(), max_steps=3,
                                        allow_stop=False), context="test")
    a, b = make("aewo"), make("independent")
    np.testing.assert_array_equal(a.reset(seed=7)[0], b.reset(seed=7)[0])
    session = a.unwrapped.store
    with pytest.raises(ValueError, match="observed"):
        a.extractor.region(store.facet(store.root(), "u")[0])
    for _ in range(3):
        action = int(np.flatnonzero(a.action_masks())[0])
        left, right = a.step(action), b.step(action)
        np.testing.assert_array_equal(left[0], right[0])
        assert left[-1]["evidence"] == right[-1]["evidence"]
        before = session.engine.report()["requests"]
        a.extractor.cache.clear()
        for candidate in a.unwrapped.candidates:
            a.extractor.region(candidate)
        assert session.engine.report()["requests"] == before


def test_judge_facts_are_bound_to_returned_regions():
    task = {"continuation_a": [{"step_index": 5, "results": [{"region_id": "r2"}]}],
            "continuation_b": [], "regions": {"r2": {"statistics": {"r": {"mean": 2.5}}}}}
    def verify(reason):
        return supported(task, {"winner": "A", "reason": reason})
    assert verify("Observed [A:5:r2:r:mean=2.5]")
    assert not verify("[A:5:r2:r:mean=3]")
    assert not verify("[B:5:r2:r:mean=2.5]")
    assert not verify("[A:4:r2:r:mean=2.5]")
    assert not verify("Looks better")


def test_concurrent_dispatch_preserves_per_session_results(store):
    from kreda.rl.shared_vec import SharedVecEnv

    def make(engine):
        return EvidenceEnv(GalaxyEDAEnv(engine.session(), max_steps=3, allow_stop=False),
                           context="test")

    engine = Execution(store, frontier_size=2, wait_ms=1)
    vector = SharedVecEnv([lambda: make(engine)] * 3)
    controls = [make(Execution(store, "independent")) for _ in range(3)]
    try:
        vector.seed(32)
        vector.reset()
        for i, env in enumerate(controls):
            env.reset(seed=32 + i)
        for step in range(3):
            actions = [int(np.flatnonzero(env.action_masks())[i % np.sum(env.action_masks())])
                       for i, env in enumerate(controls)]
            _, _, dones, info = vector.step(np.array(actions))
            for i, env in enumerate(controls):
                expected = env.step(actions[i])[-1]["evidence"]
                assert info[i]["evidence"] == expected
                assert dones[i] == (step == 2)
    finally:
        vector.close()


def test_shared_plan_failure_retries_independently(store, monkeypatch):
    from concurrent.futures import Future

    engine = Execution(store)
    original = engine.scan
    def reject_shared(batch):
        if len(batch) > 1:
            raise MemoryError
        return original(batch)

    monkeypatch.setattr(engine, "scan", reject_shared)
    batch = [(engine.session(), Request((), (column,)), store.root(), 0, Future())
             for column in ("u", "r")]
    with engine.cv:
        engine._execute_batch(batch)
    for row in batch:
        assert row[4].result() == original([row])[0][0]
    assert engine.stats["physical_scans"] == 2


def test_training_pairs_and_two_order_grounding(store, tmp_path, monkeypatch):
    monkeypatch.setenv("WADE_PROMPT_DIR", str(tmp_path))
    from kreda.rl.collection import calibration_pairs, collect_pairs
    from kreda.rl.io import file_hash, read_jsonl, write_json, write_jsonl
    from kreda.rl.judging import prepare_judge
    from kreda.rl.release_feedback import accepted_labels
    from kreda.rl.release_protocol import TRAINING_EFFORT, TRAINING_EXPERT

    store._wade_execution = Execution(store)
    traces, pairs = collect_pairs(store, dataset_id="tiny", context="test", groups=10,
                                  horizon=4, prefix_lengths=[2])
    cross = calibration_pairs(traces, 1)
    assert len(cross) == 1 and cross[0]["split"] == "train"
    pairs = [pairs[0], *cross]
    material, expert = tmp_path / "materials", tmp_path / "expert"
    prepare_judge(traces, pairs, material, collection={"method": "ppo"})
    tasks = read_jsonl(material / "tasks.jsonl")
    assert len(tasks) == 4
    expert.mkdir()
    write_json(expert / "protocol.json", {
        "judge_sha256": file_hash(material / "files.json"), "model": TRAINING_EXPERT,
        "reasoning_effort": TRAINING_EFFORT,
    })
    responses = []
    for task in tasks:
        side = "A" if task["orientation"] == "ab" else "B"
        step = task["continuation_" + side.lower()][0]
        key = step["results"][0]["region_id"]
        count = task["regions"][key]["statistics"]["r"]["valid_count"]
        scores = "A=1100; B=1000;" if side == "A" else "A=1000; B=1100;"
        reason = f"{scores} [{side}:{step['step_index']}:{key}:r:valid_count={count}]"
        responses.append({"pair_id": task["pair_id"], "orientation": task["orientation"],
                          "winner": side, "reason": reason, "confidence": 0.9})
    write_jsonl(expert / "responses.jsonl", responses)
    assert len(accepted_labels(material, expert, pairs)[0]) == 2
    original = responses[0]["reason"]
    responses[0]["reason"] = original.replace("A=1100; B=1000;", "A=1000; B=1100;")
    write_jsonl(expert / "responses.jsonl", responses)
    assert len(accepted_labels(material, expert, pairs)[0]) == 1
    responses[0]["reason"] = "A=1100; B=1000; No evidence"
    write_jsonl(expert / "responses.jsonl", responses)
    assert len(accepted_labels(material, expert, pairs)[0]) == 1
