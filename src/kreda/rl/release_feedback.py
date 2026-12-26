import json
import re

from kreda.rl.data import reconcile
from kreda.rl.io import file_hash, read_jsonl, verify_publication
from kreda.rl.judge_result import consistent_score
from kreda.rl.release_protocol import TRAINING_EFFORT, TRAINING_EXPERT, verify_collection


def read_json(path):
    return json.loads(path.read_bytes())


def check_materials(root, method, round_name, parents):
    material = root / 'materials'
    verify_publication(material)
    verify_collection(read_json(material / 'collection.json'), method, round_name, parents)
    return material


def supported(task, response):
    branch = response["winner"]
    found = False
    citations = re.findall(r"\[([^\[\]]+)\]", response["reason"])
    for citation in citations:
        try:
            side, index, region, column, item = citation.split(":")
            field, value = item.split("=")
            if side not in ("A", "B") or field not in ("mean", "std", "valid_count", "missing_count"):
                return False
            steps = task["continuation_" + side.lower()]
            step = next(s for s in steps if s["step_index"] == int(index))
            if not any(r["region_id"] == region for r in step["results"]):
                return False
            observed = task["regions"][region]["statistics"][column][field]
            if observed is None or float(value) != observed:
                return False
            found |= side == branch
        except (KeyError, StopIteration, ValueError):
            return False
    return found


def accepted_labels(material, responses, pairs):
    protocol = read_json(responses / 'protocol.json')
    binding = {
        'judge_sha256': file_hash(material / 'files.json'),
        'model': TRAINING_EXPERT,
        'reasoning_effort': TRAINING_EFFORT,
    }
    if any(protocol.get(k) != v for k, v in binding.items()):
        raise ValueError('expert responses do not match the frozen materials and training profile')
    source = responses / 'responses.jsonl'
    responses = read_jsonl(source)
    accepted, rejected = reconcile(pairs, responses)
    manifest = material / "manifest.json"
    meta = read_json(manifest) if manifest.exists() else {}
    if "rubric_version" in meta:
        invalid = {r["pair_id"] for r in responses if not consistent_score(r, meta["rubric_version"])}
        rejected.extend({"pair_id": r["pair_id"], "reason": "invalid_scorecard"}
                        for r in accepted if r["pair_id"] in invalid)
        accepted = [r for r in accepted if r["pair_id"] not in invalid]
    if meta.get("verify_support"):
        indexed = {(r["pair_id"], r["orientation"]): r for r in responses}
        verified = set()
        with (material / "tasks.jsonl").open(encoding="utf-8") as tasks:
            for line in tasks:
                task = json.loads(line)
                key = task["pair_id"], task["orientation"]
                response = indexed[key]
                if response["winner"] in ("A", "B") and supported(task, response):
                    verified.add(key)
        grounded = []
        for label in accepted:
            pair_id = label["pair_id"]
            if all((pair_id, order) in verified for order in ("ab", "ba")):
                grounded.append(label)
            else:
                rejected.append({"pair_id": pair_id, "reason": "unverified_evidence"})
        accepted = grounded
    return accepted, {**binding, 'responses_sha256': file_hash(source),
                      'accepted_pairs': len(accepted), 'rejected_pairs': len(rejected)}


def verify_fit(root, material):
    fit = root / 'fit'
    verify_publication(fit)
    receipt = read_json(fit / 'binding.json')
    if receipt.get('judge_sha256') != file_hash(material / 'files.json'):
        raise ValueError('feedback does not match the frozen materials')
    method = read_json(material / 'collection.json')['method']
    expected_names = {'reward/files.json', 'potential/files.json'} if method in ('ppo', 'a2c') else {'feedback.npz'}
    if set(receipt['artifacts']) != expected_names:
        raise ValueError('feedback fit is incomplete')
    for name, expected in receipt['artifacts'].items():
        artifact = fit / name
        if artifact.name == 'files.json':
            verify_publication(artifact.parent)
        if file_hash(artifact) != expected:
            raise ValueError('feedback artifact changed')
    return fit


def run_expert(material, output, base_url, max_calls):
    import os

    from kreda.rl.judge_runner import run_judge

    return run_judge(material, output, model=TRAINING_EXPERT, reasoning_effort=TRAINING_EFFORT,
                     base_url=base_url, max_calls=max_calls,
                     api_key=os.environ.get('KREDA_JUDGE_API_KEY'))
