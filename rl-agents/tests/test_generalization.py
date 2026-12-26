import json
import random

import pandas as pd
import pytest
import torch

from evaluation.generalization import blind, hvfhv, supervision
from evaluation.generalization.llm import Actor, feedback_for
from evaluation.generalization.native import code_card, convert
from evaluation.generalization.prepare import prepare, task
from evaluation.generalization.sessions import rollout
from kreda.rl.config import load_store
from kreda.rl.io import publication, read_jsonl, write_jsonl
from kreda.rl.judge_runner import run_judge
from kreda.rl.judge_result import consistent_score
from kreda.rl.prompts import ACTION, VERSION, judge_prompt
from kreda.rl.release_protocol import BLIND_EFFORT, BLIND_MODEL, TRAINING_EFFORT, TRAINING_EXPERT


@pytest.fixture
def trips(tmp_path, monkeypatch):
    monkeypatch.setenv("WADE_PROMPT_DIR", str(tmp_path / "nonexistent"))
    path = tmp_path / "trips.parquet"
    path.touch()
    requests = pd.date_range("2024-01-01", periods=720, freq="h")
    frame = pd.DataFrame({
        "request_datetime": requests,
        "pickup_datetime": requests + pd.to_timedelta([i % 37 for i in range(720)], unit="m"),
        "PULocationID": [1, 2, 3, 4, 5] * 144,
        "shared_request_flag": ["Y", "N", "N", "N", "N", "N"] * 120,
    })
    sample = hvfhv.transform(frame, {i: i for i in range(1, 6)})
    monkeypatch.setattr(hvfhv, "sample", lambda source: (sample, {}))
    data = tmp_path / "dataset"
    prepare("hvfhv", path, data)
    return data


def choose(messages, seed):
    assert messages[0]["content"].endswith(ACTION)
    return str(random.Random(seed).choice(json.loads(messages[1]["content"])["legal_ids"]))


def test_profiles(trips):
    assert blind.profile_for(trips)["columns"] == list(hvfhv.EDGES)
    assert len(task("covertype")["columns"]) == 7
    with pytest.raises(ValueError, match="expected covertype or hvfhv"):
        task("unknown")
    for stage in ("initial", "refresh"):
        slots = supervision.schedule(stage)
        assert len(slots) == 1000
        assert [
            sum(s["split"] == label for s in slots) for label in ("train", "validation", "test")
        ] == [750, 125, 125]


@pytest.mark.parametrize("name,field", [
    ("galaxy", "redshift"), ("covertype", "Horizontal_Distance_To_Hydrology"),
    ("hvfhv", "wait_ge_10"),
])
def test_public_prompt(name, field):
    profile = blind.profile_for(None) if name == "galaxy" else task(name)
    prompt = judge_prompt(name, layout="blind", context=profile["context"])
    assert profile["context"] in prompt
    assert field in prompt and field in judge_prompt(name, grounded=True)
    assert all(word not in prompt.lower().split() for word in ("wade", "atena", "dora", "ppo"))
    assert "shared_prefix_length" in judge_prompt(name, layout="native")


def test_scorecard_symmetry():
    for a, b, label in [
        ("1111", "1110", "A"), ("1100", "1000", "A"),
        ("1110", "1101", "Tie"), ("0000", "1000", "Tie"),
    ]:
        reverse = {"A": "B", "Tie": "Tie"}[label]
        for x, y, expected in [(a, b, label), (b, a, reverse)]:
            for winner in ("A", "B", "Tie"):
                response = {"winner": winner, "reason": f"A={x}; B={y}; Observed."}
                assert consistent_score(response, VERSION) == (winner == expected)
    for reason in ("missing", "A=1011; B=0000; Invalid.", "A=1111; B=1100;"):
        assert not consistent_score({"winner": "A", "reason": reason}, VERSION)


def test_invalid_scores_are_not_wins(monkeypatch):
    monkeypatch.setattr(blind, "LLM_SEEDS", range(3))
    pairs, votes = [], []
    for seed in blind.LLM_SEEDS:
        pairs.append(dict(pair_id=seed, seed=seed, block=0, identical=seed == 1))
        for order, label, reason in [
            ("ab", "A", "A=1110; B=1100; Evidence."),
            ("ba", "B", "A=1100; B=1110; Evidence."),
        ]:
            if seed == 2 and order == "ba":
                reason = "A=1110; B=1100; Contradicts winner."
            votes.append(dict(pair_id=seed, orientation=order, winner=label,
                              reason=reason, confidence=1.0))
    result = blind.aggregate("llm", pairs, votes, rubric_version=VERSION)
    assert result["wins"] == 1 and result["invalid"] == 2


def test_reversal_and_blocks():
    pairs, responses = [], []
    for block, seeds in blind.blocks("rl").items():
        for i, seed in enumerate(seeds):
            pairs.append({"pair_id": str(seed), "seed": seed, "block": block})
            votes = ("A", "B") if block == 0 else ("B", "A")
            if block == 1:
                votes = ("Tie", "Tie") if i == 0 else ("A", "A")
            if block == 2:
                votes = ("B", "A") if i == 0 else ("Abstain", "Abstain")
            for order, vote in zip(("ab", "ba"), votes, strict=True):
                responses.append(
                    {
                        "pair_id": str(seed),
                        "orientation": order,
                        "winner": vote,
                        "confidence": 0.1,
                        "reason": "fixture",
                    }
                )
    result = blind.aggregate("rl", pairs, responses)
    assert result["preference"] == 30
    assert result["valid_rate"] == 62
    assert result["wins"] == 20 and result["losses"] == 41 and result["ties"] == 1
    for rows in [responses[:-1], responses + responses[:1]]:
        with pytest.raises(ValueError):
            blind.aggregate("rl", pairs, rows)


def test_blind_transport(trips, tmp_path, monkeypatch):
    monkeypatch.setattr(blind, "LLM_SEEDS", range(31001, 31003))
    profile = blind.profile_for(trips)
    for name, config in [("left", "wade.yaml"), ("right", "config.yaml")]:
        _, store, _, _ = load_store(trips / config)
        with publication(tmp_path / "evaluation" / name) as dest:
            write_jsonl(
                dest / "traces.jsonl",
                (rollout(store, profile, choose, s, name)[0] for s in blind.LLM_SEEDS),
            )
    material, answers = tmp_path / "blind", tmp_path / "answers"
    with pytest.raises(ValueError, match="incompatible dataset"):
        blind.materialize(tmp_path, "rl", "left", "right", material, trips)
    blind.materialize(tmp_path, "llm", "left", "right", material, trips)
    prompt = (material / "system_prompt.txt").read_text(encoding="utf-8")
    assert profile["context"] in prompt and "wait_ge_10" in prompt
    assert "private_template" not in json.loads((material / "manifest.json").read_bytes())
    tasks = read_jsonl(material / "tasks.jsonl")
    a, b = [t for t in tasks if t["pair_id"] == tasks[0]["pair_id"]]
    assert a["A"] == b["B"] and a["B"] == b["A"]

    def transport(payload):
        assert payload["messages"][0]["content"] == prompt
        text = payload["messages"][1]["content"]
        assert all(
            k not in text
            for k in ("policy_source", "pair_id", "orientation", "seed", "reward", "dataset_id")
        )
        assert "Trajectory A:" in text and "Trajectory B:" in text
        return {"winner": "Tie", "confidence": 1.0, "reason": "A=1100; B=1100; Same evidence."}, {}

    report = run_judge(
        material,
        answers,
        model=BLIND_MODEL,
        reasoning_effort=BLIND_EFFORT,
        base_url="https://judge.invalid",
        max_calls=4,
        transport=transport,
    )
    assert report["completed"] == 4
    assert blind.summarize(material, answers)["preference"] == 50
    from kreda.rl.private_text import material_text

    (material / "system_prompt.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        material_text(material)


def test_archived_template_never_silently_replaced(tmp_path, monkeypatch):
    from kreda.rl.io import digest, write_json
    from kreda.rl.private_text import material_text

    monkeypatch.setenv("WADE_PROMPT_DIR", str(tmp_path))
    write_json(tmp_path / "manifest.json", {
        "private_template": "old", "prompt_sha256": digest("original")
    })
    (tmp_path / "system_prompt.txt").write_text("new", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        material_text(tmp_path)
    template = tmp_path / "old.txt"
    template.write_text("original", encoding="utf-8")
    assert material_text(tmp_path) == "original"
    template.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="prompt changed"):
        material_text(tmp_path)


def test_feedback_binding(trips, tmp_path, monkeypatch):
    profile = blind.profile_for(trips)
    _, store, _, _ = load_store(trips / "wade.yaml")
    slots = supervision.schedule("initial")
    monkeypatch.setattr(
        supervision, "schedule", lambda stage: [slots[i] for i in (0, 1, 5, 72, 73, 86)]
    )
    supervision.collect(tmp_path, "initial", store, profile, choose, "base")
    folder = tmp_path / "initial"
    winners = iter(["A", "B"] * 6)

    def transport(payload):
        row = json.loads(payload["messages"][1]["content"])
        side = next(winners)
        step = row["continuation_" + side.lower()][0]
        region = step["results"][0]["region_id"]
        count = row["regions"][region]["statistics"]["wait_minutes"]["valid_count"]
        assert "wait_ge_10" in payload["messages"][0]["content"]
        scores = "A=1110; B=1100;" if side == "A" else "A=1100; B=1110;"
        reason = f"{scores} [{side}:{step['step_index']}:{region}:wait_minutes:valid_count={count}]"
        return {"winner": side, "confidence": 1.0, "reason": reason}, {}

    report = run_judge(
        folder / "materials",
        folder / "expert",
        model=TRAINING_EXPERT,
        reasoning_effort=TRAINING_EFFORT,
        base_url="https://judge.invalid",
        max_calls=12,
        transport=transport,
    )
    assert report["completed"] == 12
    for name in ("fit_reward", "fit_potential"):
        from functools import partial

        monkeypatch.setattr(supervision, name, partial(getattr(supervision, name), epochs=1))
    supervision.fit(folder)
    feedback = feedback_for(folder, profile, "base")
    _, _, values = rollout(store, profile, choose, 53001, "wade", split="train", feedback=feedback)
    assert len(values) == 20
    with pytest.raises(ValueError):
        feedback_for(folder, {**profile, "dataset_id": "other"}, "base")
    with pytest.raises(ValueError):
        feedback_for(folder, profile, "other")


def test_native_evidence(trips):
    profile = blind.profile_for(trips)
    rows = [
        {
            "protocol": "deepanalyze-native8192-v1",
            "task": profile["context"],
            "seed": 31001,
            "image": "local",
            "revision": "fixed",
        },
        {"step": 1, "request": {"model": "DeepAnalyze-8B"}},
        {"step": 1, "returncode": 0, "code": "print(2)", "execution": "2"},
        {"kind": "end", "tool_calls": 1, "status": "answer"},
    ]
    card = code_card(convert(rows, profile, 31001))
    assert list(card) == ["steps", "status"]
    assert "DeepAnalyze" not in json.dumps(card)
    assert card["steps"][0]["execution"] == "2"
    rows[-1]["status"] = "http_error"
    with pytest.raises(ValueError):
        convert(rows, profile, 31001)


def test_policy_checkpoint_binding(tmp_path):
    actor = Actor.__new__(Actor)
    actor.policy = "execution"
    actor.base = {"base": "original"}
    actor.params = {"weight": torch.nn.Parameter(torch.ones(2))}
    actor.rng = random.Random(42)
    actor.opt = torch.optim.AdamW(actor.params.values())
    profile = {"dataset_id": "target", "context": "task"}
    folder = tmp_path / "initial"
    actor.save(folder, profile, 16, None, actor.base)
    actor.restore(folder, profile, 16)
    with pytest.raises(ValueError):
        actor.restore(folder, {**profile, "dataset_id": "galaxy"}, 16)
    with pytest.raises(ValueError):
        actor.restore(folder, profile, 32)
    actor.policy = "wade"
    with pytest.raises(ValueError):
        actor.restore(folder, profile, 16)
