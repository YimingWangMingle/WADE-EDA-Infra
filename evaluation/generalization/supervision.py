import gzip
import json

from kreda.rl.io import (
    canonical,
    digest,
    file_hash,
    publication,
    read_jsonl,
    verify_publication,
    write_json,
    write_jsonl,
)
from kreda.rl.judging import compact_pair
from kreda.rl.learning import fit_potential, fit_reward
from kreda.rl.prompts import judge_prompt, prompt_binding, save_prompt
from kreda.rl.release_feedback import accepted_labels
from kreda.rl.schema import Trace

from .sessions import module, rollout


def schedule(stage):
    path = {"initial": "initial-collect/initial_batch.py", "refresh": "refresh-collect/refresh.py"}[
        stage
    ]
    return module("supervision/" + path).schedule()


def collect(root, stage, store, profile, decide, source):
    folder = root / stage
    binding = {
        "dataset": profile["dataset_id"],
        "context": profile["context"],
        "stage": stage,
        "source": source,
    }
    prompt = judge_prompt(profile["name"], grounded=True)
    binding.update(prompt_binding(prompt))
    slots = schedule(stage)
    cache = folder / "collection"
    cache.mkdir(parents=True, exist_ok=True)
    for slot in slots:
        path = cache / f"{slot['slot']:04}.gz"
        if path.exists():
            continue
        depth = slot["depth"]
        branches = {}
        for index in slot["sources"]:
            seed = 8100000 + 100 * index
            replay = []
            for branch in (0, 1):
                tr, replies, _ = rollout(
                    store,
                    profile,
                    decide,
                    seed,
                    stage,
                    split=slot["split"],
                    depth=depth,
                    branch=branch,
                    replay=replay,
                )
                replay = replies[:depth]
                branches[index, branch] = tr.model_dump(mode="json")
        pair = [branches[tuple(k)] for k in slot["branches"]]
        tmp = path.with_suffix(".partial")
        with gzip.open(tmp, "wt", encoding="utf-8") as stream:
            stream.write(canonical({"binding": binding, "slot": slot, "traces": pair}))
        tmp.replace(path)
    publish(cache, folder / "materials", slots, binding, prompt)


def publish(cache, material, slots, binding, prompt):
    pairs = []
    with (
        publication(material) as out,
        (out / "tasks.jsonl").open("w", encoding="utf-8") as tasks,
        (out / "traces.jsonl").open("w", encoding="utf-8") as traces,
    ):
        for slot in slots:
            with gzip.open(cache / f"{slot['slot']:04}.gz", "rt", encoding="utf-8") as f:
                row = json.load(f)
            if row["binding"] != binding or row["slot"] != slot:
                raise ValueError("collection does not match dataset, checkpoint or schedule")
            a, b = [Trace.model_validate(r) for r in row["traces"]]
            shared = len(slot["sources"]) == 1
            depth = slot["depth"] if shared else 0
            if a.steps[:depth] != b.steps[:depth] or a.root != b.root:
                raise ValueError("different starting evidence")
            pid = digest([binding, slot])
            a.trace_id, b.trace_id = pid + "-a", pid + "-b"
            pairs.append(
                {
                    "pair_id": pid,
                    "a": a.trace_id,
                    "b": b.trace_id,
                    "split": slot["split"],
                    "kind": "shared_prefix" if shared else "cross_prefix",
                    "prefix_length": depth,
                }
            )
            for order, x, y in (("ab", a, b), ("ba", b, a)):
                traces.write(canonical(x) + "\n")
                tasks.write(
                    canonical(
                        dict(
                            pair_id=pid,
                            orientation=order,
                            context=x.context,
                            remaining_steps=20 - depth,
                            **compact_pair(x, y, depth),
                        )
                    )
                    + "\n"
                )
        write_jsonl(out / "pairs.jsonl", pairs)
        write_json(
            out / "manifest.json",
            {
                "binding": binding,
                "verify_support": True,
                "pairs": len(pairs),
                **save_prompt(out, prompt),
            },
        )


def fit(folder):
    material = folder / "materials"
    verify_publication(material)
    pairs = read_jsonl(material / "pairs.jsonl")
    labels, receipt = accepted_labels(material, folder / "expert", pairs)
    accepted = {lab["pair_id"] for lab in labels}
    usable, traces, seen, dropped = [], [], {}, []
    with (material / "traces.jsonl").open(encoding="utf-8") as f:
        for pair in pairs:
            a, b = (Trace.model_validate_json(next(f)) for _ in range(2))
            if pair["split"] == "test" or pair["pair_id"] not in accepted:
                continue
            if (a.trace_id, b.trace_id) != (pair["a"], pair["b"]):
                raise ValueError("trace pair mismatch")
            keys = []
            for t in (a, b):
                t.steps = [s for s in t.steps if s.outcome != "invalid_output"]
                for history in ([s for s in t.steps if s.step_index < t.prefix_length], t.steps):
                    keys.append(digest([s.model_dump(mode="json") for s in history]))
            if (
                not a.steps
                or not b.steps
                or keys[1] == keys[3]
                or (keys[0] == keys[2]) != (pair["kind"] == "shared_prefix")
                or any(k in seen and seen[k] != pair["split"] for k in keys)
            ):
                dropped.append(pair["pair_id"])
                continue
            seen.update(dict.fromkeys(keys, pair["split"]))
            traces.extend((a, b))
            usable.append(pair)
    keep = {p["pair_id"] for p in usable}
    opts = {
        "evaluate_test": False,
        "corpus_validator": module("supervision/initial-fit/run.py").validate,
    }
    if {p["split"] for p in usable} != {"train", "validation"}:
        raise ValueError("insufficient train or validation preferences")
    with publication(folder / "fit") as out:
        fit_reward(
            traces,
            usable,
            [lab for lab in labels if lab["pair_id"] in keep],
            out / "reward",
            **opts,
        )
        fit_potential(traces, out / "reward", out / "potential", **opts)
        write_json(
            out / "receipt.json",
            dict(
                receipt,
                excluded=dropped,
                used=len(usable),
                reward=file_hash(out / "reward/files.json"),
                potential=file_hash(out / "potential/files.json"),
            ),
        )
