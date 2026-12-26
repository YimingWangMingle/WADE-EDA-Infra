import argparse
import os
from collections import Counter
from pathlib import Path
from statistics import mean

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
from kreda.rl.judge_result import consistent_score, validate_result
from kreda.rl.judge_runner import run_judge
from kreda.rl.prompts import judge_prompt, save_prompt
from kreda.rl.release_feedback import read_json
from kreda.rl.release_protocol import (
    BLIND_EFFORT,
    BLIND_MODEL,
    GALAXY_ID,
    TRAINING_SEEDS,
    evaluation_seed_base,
)

from .renderer import render

LLM_SEEDS = range(31001, 31051)


def profile_for(data):
    if data is None:
        import yaml

        path = Path(__file__).resolve().parents[2] / "rl-agents/configs/kreda/galaxy.yaml"
        return {
            "name": "galaxy",
            "dataset_id": GALAXY_ID,
            "context": yaml.safe_load(path.read_text())["context"],
        }
    verify_publication(data)
    return read_json(data / "manifest.json")


def blocks(family):
    if family == "llm":
        return {0: LLM_SEEDS}
    return {i: range(evaluation_seed_base(i), evaluation_seed_base(i) + 20) for i in TRAINING_SEEDS}


def paths(root, family, method):
    if family == "llm":
        return [root / "evaluation" / method]
    if method in ("atena", "dora", "atena-wade", "dora-wade"):
        stage = "evaluate" if method.endswith("-wade") else "evaluate-control"
        return [root / method.split("-")[0] / f"{stage}-{i}" for i in TRAINING_SEEDS]
    return [root / "evaluation" / method / f"seed-{i}" for i in TRAINING_SEEDS]


def load_block(directory, seeds, profile):
    verify_publication(directory)
    rows = read_jsonl(directory / "traces.jsonl")
    if [row["seed"] for row in rows] != list(seeds):
        raise ValueError("incomplete or mismatched rollout seeds")
    for row in rows:
        if (row["dataset_id"], row["context"], row["split"]) != (
            profile["dataset_id"],
            profile["context"],
            "evaluation",
        ):
            raise ValueError("evaluation dataset, task or split mismatch")
        if "rows" in profile and (
            row["root"]["row_count"] != profile["rows"]
            or set(row["histogram_edges"]) != set(profile["columns"])
        ):
            raise ValueError("different population or attributes")
    return rows


def materialize(root, family, agent, opponent, output, data=None):
    if agent == opponent or any(Path(x).name != x or x in ("", "..") for x in (agent, opponent)):
        raise ValueError("expected distinct policy names")
    profile = profile_for(data)
    if profile["name"] not in ("galaxy", {"rl": "covertype", "llm": "hvfhv"}[family]):
        raise ValueError("incompatible dataset and comparison family")
    prompt = judge_prompt(profile["name"], layout="blind", context=profile["context"])
    pairs, tasks = [], []
    for (block, seeds), left, right in zip(
        blocks(family).items(),
        paths(root, family, agent),
        paths(root, family, opponent),
        strict=True,
    ):
        for a, b in zip(
            load_block(left, seeds, profile), load_block(right, seeds, profile), strict=True
        ):
            if (
                a["histogram_edges"] != b["histogram_edges"]
                or a["root"]["row_count"] != b["root"]["row_count"]
            ):
                raise ValueError("unmatched evaluation conditions")
            pair = {"block": block, "seed": a["seed"], "left": digest(a), "right": digest(b)}
            x, y = render(a), render(b)
            key = digest(pair)
            pairs.append(dict(pair, pair_id=key, identical=x == y))
            for order, first, second in (("ab", x, y), ("ba", y, x)):
                tasks.append(
                    {
                        "pair_id": key,
                        "orientation": order,
                        "encoding": "wade-blind-v1",
                        "A": first,
                        "B": second,
                    }
                )
    tasks.sort(key=lambda r: digest([r["pair_id"], r["orientation"]]))
    with publication(output) as out:
        write_json(
            out / "manifest.json",
            {
                **save_prompt(out, prompt),
                "family": family,
                "agent": agent,
                "opponent": opponent,
                "dataset": profile["name"],
                "dataset_id": profile["dataset_id"],
                "pairs": len(pairs),
            },
        )
        write_jsonl(out / "pairs.jsonl", pairs)
        write_jsonl(out / "tasks.jsonl", tasks)


def aggregate(family, pairs, responses, *, rubric_version=None):
    expected = [(b, s) for b, seeds in blocks(family).items() for s in seeds]
    if [(p["block"], p["seed"]) for p in pairs] != expected or len(
        {p["pair_id"] for p in pairs}
    ) != len(pairs):
        raise ValueError("incomplete or duplicate comparison block")
    votes = {}
    for r in responses:
        validate_result({k: r[k] for k in ("winner", "reason", "confidence")})
        key = r["pair_id"], r["orientation"]
        if key in votes:
            raise ValueError("duplicate response")
        votes[key] = r["winner"] if consistent_score(r, rubric_version) else "invalid"
    if set(votes) != {(p["pair_id"], o) for p in pairs for o in ("ab", "ba")}:
        raise ValueError("missing or unexpected response")
    counts = {b: Counter() for b in blocks(family)}
    for p in pairs:
        vote = tuple(votes[p["pair_id"], o] for o in ("ab", "ba"))
        result = {("A", "B"): "W", ("B", "A"): "L", ("Tie", "Tie"): "T"}.get(vote, "invalid")
        if p.get("identical") and result in ("W", "L"):
            result = "invalid"
        counts[p["block"]][result] += 1
    total = sum(counts.values(), Counter())
    rates = []
    for c in counts.values():
        n = c["W"] + c["L"] + c["T"]
        rates.append(100 * (c["W"] + 0.5 * c["T"]) / n if n else None)
    return {
        "wins": total["W"],
        "ties": total["T"],
        "losses": total["L"],
        "invalid": total["invalid"],
        "valid_rate": 100 * (len(pairs) - total["invalid"]) / len(pairs),
        "preference": mean(rates) if None not in rates else None,
        "block_preferences": rates,
    }


def summarize(material, responses):
    verify_publication(material)
    meta = read_json(material / "manifest.json")
    protocol = read_json(responses / "protocol.json")
    if (protocol["judge_sha256"], protocol["model"], protocol["reasoning_effort"]) != (
        file_hash(material / "files.json"),
        BLIND_MODEL,
        BLIND_EFFORT,
    ):
        raise ValueError("wrong blind judge or materials")
    return {
        **meta,
        **aggregate(
            meta["family"],
            read_jsonl(material / "pairs.jsonl"),
            read_jsonl(responses / "responses.jsonl"),
            rubric_version=meta.get("rubric_version"),
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("prepare")
    build.add_argument("root", type=Path)
    build.add_argument("family", choices=["rl", "llm"])
    build.add_argument("agent")
    build.add_argument("opponent")
    build.add_argument("output", type=Path)
    build.add_argument("--dataset-dir", type=Path)
    judge = commands.add_parser("judge")
    judge.add_argument("--max-calls", type=int, required=True)
    judge.add_argument("--base-url", required=True)
    for sub in (judge, commands.add_parser("summary")):
        sub.add_argument("material", type=Path)
        sub.add_argument("responses", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        materialize(
            args.root, args.family, args.agent, args.opponent, args.output, args.dataset_dir
        )
    elif args.mode == "judge":
        run_judge(
            args.material,
            args.responses,
            model=BLIND_MODEL,
            reasoning_effort=BLIND_EFFORT,
            base_url=args.base_url,
            max_calls=args.max_calls,
            api_key=os.environ["KREDA_JUDGE_API_KEY"],
        )
    else:
        print(canonical(summarize(args.material, args.responses)))


if __name__ == "__main__":
    main()
