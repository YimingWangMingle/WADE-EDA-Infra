import importlib.util
import json
from pathlib import Path

from kreda.contracts.models import EDAAction, Operator
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.rl.data import trace_from_env
from kreda.rl.environment import EvidenceEnv
from kreda.rl.prompts import ACTION
from kreda.rl.schema import EvidenceStep

LLM = Path(__file__).resolve().parents[2] / "llm-agents"
REWARDS = {
    "valid": 1.0,
    "invalid_output": -1.0,
    "invalid": -1.0,
    "execution_failed": -1.0,
    "empty": -0.5,
    "noop": -0.1,
}


def module(relative):
    path = LLM / relative
    spec = importlib.util.spec_from_file_location("wade_" + path.stem, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def observation(env, step, recent, focus):
    raw = env.unwrapped
    legal = env.action_masks().nonzero()[0].tolist()
    menu = {}
    for i in legal:
        a = raw.action_catalog.decode(i)
        label = f"{a.operator.value.capitalize()} population {a.candidate_index}"
        menu[str(i)] = f"{label} by {a.column}" if a.column else label
    populations = []
    for i, c in enumerate(raw.candidates):
        r = env.extractor.region(c)
        means = {
            k: round(r.statistics[k].mean, 4) if r.statistics[k].mean is not None else None
            for k in focus
        }
        populations.append(
            {"population": i, "filters": r.intervals, "rows": r.row_count, "means": means}
        )
    obs = {
        "step": step,
        "populations": populations,
        "legal_ids": legal,
        "recent": recent[-3:],
        "available_actions": menu,
    }
    return [
        {
            "role": "system",
            "content": env.context + "\n" + ACTION,
        },
        {"role": "user", "content": json.dumps(obs, separators=(",", ":"))},
    ], legal


def rollout(
    store,
    profile,
    decide,
    seed,
    policy,
    *,
    split="evaluation",
    depth=0,
    branch=0,
    replay=(),
    feedback=None,
):
    env = EvidenceEnv(
        GalaxyEDAEnv(store, max_candidates=10, max_steps=20, allow_stop=False),
        context=profile["context"],
    )
    env.reset(seed=seed)
    recent, replies, rewards, evidence = [], [], [], []
    if feedback:
        reward, potential = feedback
        previous = potential.score([], env.root, env.context)
    for step in range(1, 21):
        messages, legal = observation(env, step, recent, profile["focus"])
        sampler = (
            seed * 100 + step
            if split == "evaluation"
            else seed + step + (40 * branch if step > depth else 0)
        )
        reply = replay[step - 1] if step <= len(replay) else decide(messages, sampler)
        replies.append(reply)
        try:
            idx = json.loads(reply)
        except (TypeError, ValueError):
            idx = None
        if type(idx) is int and idx in legal:
            env.step(idx)
            record = env.steps[-1].model_copy(update={"step_index": step - 1})
            evidence.append(record)
        else:
            record = EvidenceStep(
                step_index=step - 1,
                action=EDAAction(candidate_index=0, operator=Operator.STOP),
                outcome="invalid_output",
                source=None,
                results=[],
            )
        recent.append({"action_id": idx if type(idx) is int else None, "outcome": record.outcome})
        if feedback:
            current = (reward if step == 20 else potential).score(evidence, env.root, env.context)
            rewards.append(current - previous)
            previous = current
        else:
            rewards.append(REWARDS[record.outcome])
        if record.outcome == "invalid_output":
            env.steps.append(record)
        else:
            env.steps[-1] = record
    trace = trace_from_env(
        env,
        dataset_id=profile["dataset_id"],
        seed=seed,
        lineage_id=str(seed),
        split=split,
        prefix_length=depth,
        policy_source=policy,
    )
    env.close()
    return trace, replies, rewards
