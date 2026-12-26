
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from kreda.baselines.sources import local_source_path, source_lock, verify_sources
from kreda.rl.io import digest, file_hash, publication, verify_publication, write_json


def sample_targets(directory, *, seed, per_class=100):
    if per_class <= 0:
        raise ValueError("per_class must be positive")
    rng = random.Random(seed)
    targets, hashes = set(), {}
    for path in sorted(Path(directory).glob("*.json")):
        items = json.loads(path.read_text())
        if not isinstance(items, list) or not items:
            raise ValueError(f"invalid target class: {path}")
        
        selected = rng.choices(items, k=per_class) if len(items) > per_class else items
        targets.update(map(str, selected))
        hashes[path.name] = file_hash(path)
    if not targets:
        raise ValueError("no official target classes found")
    return sorted(targets), hashes


def prepare_targets(source_root, store, dataset_id, output, *, seed=0, per_class=100):
    verify_sources("dora", source_root)
    expected_files = {local_source_path(source_root, p).name
                      for p in source_lock("dora")["files"]
                      if p.startswith("rl/targets/") and p.endswith(".json")}
    actual_files = {p.name for p in (Path(source_root) / "rl/targets").glob("*.json")}
    if actual_files != expected_files:
        raise ValueError("unpinned or missing DORA target class files")
    targets, hashes = sample_targets(Path(source_root) / "rl/targets",
                                     seed=seed, per_class=per_class)
    missing = set(targets) - set(store.object_ids)
    if missing:
        raise ValueError(f"{len(missing)} sampled official targets absent from dataset; "
                         "do not silently resample or change the target population")
    with publication(output) as out:
        write_json(out / "targets.json", targets)
        write_json(out / "metadata.json", {
            "kind": "dora-official-targets-v1", "dataset_id": dataset_id,
            "source_revision": source_lock("dora")["revision"], "source_files": hashes,
            "sampling": "sorted files; random.choices with replacement; set union",
            "seed": seed, "per_class": per_class, "unique_targets": len(targets),
            "dataset_rows": len(store.object_ids),
            "target_fraction": len(targets) / len(store.object_ids),
            "targets_sha256": file_hash(out / "targets.json"),
            "independent_of_grade_labels": True,
        })


def load_targets(directory, dataset_id, store):
    directory = Path(directory)
    verify_publication(directory)
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf8"))
    targets = json.loads((directory / "targets.json").read_text())
    validate_target_provenance(targets, meta, dataset_id)
    if not targets or len(targets) != len(set(targets)) or set(targets) - set(store.object_ids):
        raise ValueError("DORA targets must be unique, nonempty and present in the database")
    if file_hash(directory / "targets.json") != meta["targets_sha256"]:
        raise ValueError("DORA target hash mismatch")
    return targets, meta


def validate_target_provenance(targets, metadata, dataset_id):
    serialized = json.dumps(list(map(str, targets)), ensure_ascii=False, indent=2,
                            allow_nan=False) + "\n"
    
    
    content_hashes = {hashlib.sha256(serialized.encode()).hexdigest(),
                      hashlib.sha256(serialized.replace("\n", "\r\n").encode()).hexdigest()}
    if metadata.get("kind") == "dora-covertype-v1":
        if (metadata.get("dataset_id") == dataset_id == "78247f5e37fda5f3271c7066cd19754d064a08860d1e3ddb1fb1b2128366c78e"
                and metadata.get("source_revision") == "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
                and metadata.get("seed") == 0 and metadata.get("per_class") == 100
                and metadata.get("targets_sha256") in content_hashes
                and digest(targets) == "b68c96618fc9f6795c4d173a7914c93b0cd55f808fad04d3c0520c66164a1e8f"):
            return
        raise ValueError("Covertype target provenance mismatch")
    if (metadata.get("kind") != "dora-official-targets-v1"
            or metadata.get("dataset_id") != dataset_id
            or metadata.get("source_revision") != source_lock("dora")["revision"]
            or metadata.get("targets_sha256") not in content_hashes):
        raise ValueError("DORA target provenance mismatch: IDs, database or official revision")
