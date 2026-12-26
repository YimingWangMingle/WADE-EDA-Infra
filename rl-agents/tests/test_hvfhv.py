import pandas as pd
import pytest

from evaluation.generalization import hvfhv
from kreda.contracts import Operator
from kreda.envs.galaxy_env import GalaxyEDAEnv
from kreda.envs.galaxy_store import GalaxyStore, InvalidOperation
from kreda.rl.evidence import EvidenceExtractor


def test_hvfhv_selection():
    start = pd.Series(
        pd.to_datetime(
            [
                "2024-01-01 00:00",
                "2024-01-13 23:55",
                "2023-12-31 23:59",
                "2024-01-31 23:59",
                "2024-01-04 13:00",
                "2024-01-06 15:00",
                "2024-01-06 15:00",
                None,
            ]
        )
    )
    frame = pd.DataFrame(
        {
            "request_datetime": start,
            "pickup_datetime": start
            + pd.to_timedelta([599, 600, 120, 60, -1, 90, 180, 0], unit="s"),
            "PULocationID": [7, 8, 7, 7, 7, 99, 8, 8],
            "shared_request_flag": ["N", "Y", "N", "Y", "N", "N", None, "N"],
        }
    )
    selected = hvfhv.transform(frame, {7: 2, 8: 5})
    assert selected.index.tolist() == [0, 1]
    assert selected.wait_minutes.tolist() == [599 / 60, 10]
    assert selected.wait_ge_10.tolist() == [0, 1]
    assert selected.weekend.tolist() == [0, 1]
    assert selected.request_week.tolist() == [1, 2]
    assert selected.request_hour.tolist() == [0, 23]
    assert selected.pickup_borough.tolist() == [2, 5]
    assert selected.shared_request.tolist() == [0, 1]


def test_hvfhv_categories():
    frame = pd.DataFrame(
        [[i, 11, 1, i, 8, 0, 1, 1] for i in range(1, 6)],
        columns=["objID", *hvfhv.EDGES],
    )
    store = GalaxyStore(
        frame,
        10,
        dataset_version="test",
        exploration_columns=list(hvfhv.EDGES),
        bin_edges=hvfhv.EDGES,
    )
    env = GalaxyEDAEnv(store)
    env.reset()
    env.candidates = store.facet(store.root(), "pickup_borough")
    assert len(env.candidates) == 5
    chosen = env.candidates[0]
    stats = EvidenceExtractor(store).region(chosen).statistics["pickup_borough"]
    assert stats.mean is None and stats.std is None
    assert sum(stats.bin_counts) == 1
    with pytest.raises(InvalidOperation):
        store.neighbors(chosen, "pickup_borough")
    env.candidates = store.facet(chosen, "request_hour")
    actions = [env.action_catalog.decode(i) for i in env.action_masks().nonzero()[0]]
    assert not any(a.operator == Operator.DISTRIBUTION for a in actions)
    assert [a.column for a in actions if a.operator == Operator.NEIGHBOR] == ["request_hour"]
    assert any(a.operator == Operator.SUPERSET for a in actions)
    env.close()
