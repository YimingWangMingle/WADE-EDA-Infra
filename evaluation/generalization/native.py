import re
import tempfile
from pathlib import Path

from kreda.rl.io import publication, read_jsonl, write_jsonl

from .sessions import module

STATUS = {"answer", "truncated", "invalid_response", "context_limit", "invalid_code", "round_limit"}


def code_card(trace):
    steps = trace["steps"]
    if (
        trace["horizon"] != 20
        or len(steps) > 20
        or trace["status"] not in STATUS
        or [s["step"] for s in steps] != list(range(1, len(steps) + 1))
    ):
        raise ValueError("invalid native budget")

    def anonymous(text):
        return re.sub(r"(?i)\b(?:deepanalyze|qwen|gemma|wade)[A-Za-z0-9._-]*", "[anonymous]", text)

    return {
        "steps": [
            {
                "step": s["step"],
                "code": anonymous(s["code"]),
                "returncode": s["returncode"],
                "execution": anonymous(s["execution"]),
            }
            for s in steps
        ],
        "status": trace["status"],
    }


def convert(rows, profile, seed):
    start, end = rows[0], rows[-1]
    steps = [
        {k: r[k] for k in ("step", "code", "returncode", "execution")}
        for r in rows
        if "execution" in r
    ]
    if (
        start["protocol"] != "deepanalyze-native8192-v1"
        or start["task"] != profile["context"]
        or start["seed"] != seed
        or end["kind"] != "end"
        or end["tool_calls"] != len(steps)
    ):
        raise ValueError("unexpected native trace")
    trace = {
        "schema_version": "native-code-v1",
        "context": profile["context"],
        "seed": seed,
        "horizon": 20,
        "dataset_id": profile["dataset_id"],
        "root": {"row_count": profile["rows"]},
        "split": "evaluation",
        "histogram_edges": {
            k: [None, *v[1:-1], None] for k, v in profile["identity"]["bin_edges"].items()
        },
        "steps": steps,
        "status": end["status"],
        "image": start["image"],
        "revision": start["revision"],
    }
    code_card(trace)
    return trace


def evaluate(root, data, profile, seeds):
    probe = module("tools/kreda_llm_pilot/native_probe.py")
    folder = root / "native"
    folder.mkdir(exist_ok=True)
    traces = []
    for seed in seeds:
        artifact = folder / f"{seed}.jsonl"
        if not artifact.exists():
            work = Path(tempfile.mkdtemp(dir=folder))
            status = probe.main(work, seed, dataset=data / "data.csv", context=profile["context"])
            if status not in STATUS:
                raise RuntimeError(f"native service failure in {work}")
            (work / "trace.jsonl").rename(artifact)
        traces.append(convert(read_jsonl(artifact), profile, seed))
    if len({(r["image"], r["revision"]) for r in traces}) != 1:
        raise ValueError("native environment changed")
    with publication(root / "evaluation" / "deepanalyze-8b") as dest:
        write_jsonl(dest / "traces.jsonl", traces)
