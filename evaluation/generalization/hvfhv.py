import numpy as np
import pandas as pd

from kreda.rl.io import file_hash

TRIPS_SHA = "9897de352aa52cea36b70348cc6721b8d4494327ce39c85f0dba83d86ecaa098"
ZONES_SHA = "1a99e105092230f8620f301edcca7f80d3080642ff404d28ed957d3fa222c8ed"
BOROUGHS = {"Bronx": 1, "Brooklyn": 2, "Manhattan": 3, "Queens": 4, "Staten Island": 5}
COLUMNS = ["request_datetime", "pickup_datetime", "PULocationID", "shared_request_flag"]
SIZE = 1_000_000
SEED = 0
EDGES = {
    "wait_minutes": [-1, 1, 2, 3, 4, 5, 7, 10, 15, 30, 44641],
    "wait_ge_10": [-0.5, 0.5, 1.5],
    "pickup_borough": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    "request_hour": [h - 0.5 for h in range(0, 25, 3)],
    "weekend": [-0.5, 0.5, 1.5],
    "request_week": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
    "shared_request": [-0.5, 0.5, 1.5],
}
SCHEMA = (
    "NYC HVFHV, January 2024, recorded trips. wait_minutes is pickup minus request time. "
    "wait_ge_10 is 1 for waits of at least 10 minutes and 0 otherwise. "
    "pickup_borough is nominal (1 Bronx, 2 Brooklyn, 3 Manhattan, 4 Queens, 5 Staten Island). "
    "request_hour is local (0-23), weekend is 1 on Saturday or Sunday, request_week runs "
    "from 1 (Jan 1-7) to 5 (Jan 29-31). shared_request is 1 for requested shared rides."
)


def transform(frame, zones):
    request = frame["request_datetime"]
    pickup = frame["pickup_datetime"]
    borough = frame["PULocationID"].map(zones)
    shared = frame["shared_request_flag"].map({"Y": 1, "N": 0})
    valid = (
        (request >= "2024-01-01")
        & (pickup < "2024-02-01")
        & (pickup >= request)
        & borough.notna()
        & shared.notna()
    )
    request = request[valid]
    seconds = (pickup[valid] - request).dt.total_seconds()
    return pd.DataFrame(
        {
            "wait_minutes": seconds / 60,
            "wait_ge_10": (seconds >= 600).astype("int8"),
            "pickup_borough": borough[valid].astype("int8"),
            "request_hour": request.dt.hour.astype("int8"),
            "weekend": (request.dt.dayofweek >= 5).astype("int8"),
            "request_week": ((request.dt.day - 1) // 7 + 1).astype("int8"),
            "shared_request": shared[valid].astype("int8"),
        }
    )


def sample(source):
    from pyarrow.parquet import ParquetFile

    lookup = source.with_name("taxi_zone_lookup.csv")
    if file_hash(source) != TRIPS_SHA or file_hash(lookup) != ZONES_SHA:
        raise ValueError("expected TLC fhvhv_tripdata_2024-01.parquet and taxi_zone_lookup.csv")
    zones = pd.read_csv(lookup, index_col="LocationID")["Borough"].map(BOROUGHS)
    with ParquetFile(source) as trips:
        rows = trips.metadata.num_rows
        batches = trips.iter_batches(batch_size=262144, columns=COLUMNS)
        frame = pd.concat((transform(b.to_pandas(), zones) for b in batches), ignore_index=True)
    rng = np.random.Generator(np.random.PCG64(SEED))
    selected = np.sort(rng.choice(len(frame), SIZE, replace=False))
    return frame.iloc[selected].reset_index(drop=True), {
        "lookup_sha256": ZONES_SHA,
        "source_rows": rows,
        "eligible_rows": len(frame),
        "sample_seed": SEED,
        "sample_size": SIZE,
        "borough_codes": BOROUGHS,
    }
