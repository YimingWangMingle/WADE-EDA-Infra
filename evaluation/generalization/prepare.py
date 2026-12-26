import argparse
import gzip
import random
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from evaluation.generalization import hvfhv
from kreda.rl.config import load_store
from kreda.rl.io import file_hash, publication, write_json
from kreda.rl.prompts import GOALS, TASK_RULES

COVER_SHA = "89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d"
COVER = {
    0: "Elevation",
    2: "Slope",
    3: "Horizontal_Distance_To_Hydrology",
    4: "Vertical_Distance_To_Hydrology",
    5: "Horizontal_Distance_To_Roadways",
    7: "Hillshade_Noon",
    9: "Horizontal_Distance_To_Fire_Points",
}
TASKS = {
    "covertype": (
        "Distances and elevation are in meters, slope is in degrees, and Hillshade_Noon is a shade index.",
        ["Horizontal_Distance_To_Hydrology", "Elevation"],
    ),
    "hvfhv": (hvfhv.SCHEMA, ["wait_minutes", "wait_ge_10"]),
}


def task(name):
    if name not in TASKS:
        raise ValueError("expected covertype or hvfhv")
    goal = GOALS[name]
    schema, focus = TASKS[name]
    return {
        "name": name,
        "context": f"{goal} {schema} {TASK_RULES}",
        "focus": focus,
        "columns": list(COVER.values()) if name == "covertype" else list(hvfhv.EDGES),
        "goal": goal,
        "schema": schema,
    }


def prepare(name, source, output):
    profile = task(name)
    labels = None
    metadata = {}
    if name == "covertype":
        if file_hash(source) != COVER_SHA:
            raise ValueError("expected UCI 31/covertype.zip")
        with (
            ZipFile(source) as archive,
            archive.open("covtype.data.gz") as member,
            gzip.GzipFile(fileobj=member) as stream,
        ):
            frame = pd.read_csv(stream, header=None, usecols=[*COVER, 54]).rename(columns=COVER)
        labels = frame.pop(54)
        if len(frame) != 581012 or set(labels) != set(range(1, 8)):
            raise ValueError("unexpected Covertype data")
    else:
        frame, metadata = hvfhv.sample(source)
    frame = frame.apply(pd.to_numeric, errors="raise")
    if np.isinf(frame.to_numpy()).any() or frame.eq(-9999).any().any():
        raise ValueError("represent missing observations with empty CSV fields")
    frame.insert(0, "objID", np.arange(len(frame)))
    with publication(output) as out:
        frame.to_csv(out / "data.csv", index=False, lineterminator="\n")
        config = {
            "dataset_path": "data.csv",
            "columns": profile["columns"],
            "context": profile["context"],
            "n_bins": 10,
            "horizon": 20,
            "max_candidates": 10,
        }
        if name == "hvfhv":
            config["bin_edges"] = hvfhv.EDGES
        write_json(out / "config.yaml", config)
        write_json(out / "wade.yaml", dict(config, execution={"mode": "aewo"}))
        _, _, db, identity = load_store(out / "config.yaml")
        write_json(
            out / "manifest.json",
            dict(
                profile,
                dataset_id=db,
                rows=len(frame),
                source_sha256=file_hash(source),
                identity=identity,
                **metadata,
            ),
        )
        if labels is not None:
            rng = random.Random(0)
            targets = sorted(
                {
                    str(i)
                    for c in sorted(labels.unique())
                    for i in rng.choices(labels.index[labels == c].tolist(), k=100)
                }
            )
            write_json(out / "targets.json", targets)
            write_json(
                out / "metadata.json",
                {
                    "kind": "dora-covertype-v1",
                    "dataset_id": db,
                    "source_revision": COVER_SHA,
                    "seed": 0,
                    "per_class": 100,
                    "unique_targets": len(targets),
                    "targets_sha256": file_hash(out / "targets.json"),
                    "independent_of_grade_labels": True,
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=tuple(TASKS))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output)
