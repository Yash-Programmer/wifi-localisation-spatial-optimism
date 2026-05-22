from __future__ import annotations

import numpy as np
import pandas as pd

from ftm_spatial_overfitting.config import SchemaConfig
from ftm_spatial_overfitting.spatial_blocking import (
    assign_spatial_blocks,
    generate_random_splits,
    generate_spatial_splits,
)


def _schema() -> SchemaConfig:
    return SchemaConfig(
        id_col="sample_id",
        timestamp_col="relative_time_s",
        floor_col="floor",
        x_col="x",
        y_col="y",
        explicit_rssi_cols=[],
        explicit_ftm_cols=[],
        rssi_prefixes=["rssi_ap_"],
        ftm_prefixes=["ftm_ap_"],
        rtt_unit="ps",
    )


def _sample_df() -> pd.DataFrame:
    rows = []
    idx = 0
    for floor in ["A", "B"]:
        for gx in range(4):
            for gy in range(3):
                for _ in range(5):
                    rows.append(
                        {
                            "sample_id": idx,
                            "relative_time_s": float(idx) / 100.0,
                            "floor": floor,
                            "x": float(gx) + 0.1,
                            "y": float(gy) + 0.1,
                        }
                    )
                    idx += 1
    return pd.DataFrame(rows)


def test_assign_blocks_and_generate_splits() -> None:
    df = _sample_df()
    schema = _schema()

    blocked = assign_spatial_blocks(df, schema=schema, grid_size_m=1.0, min_samples_per_block=4)
    assert "block_id" in blocked.columns
    assert blocked["block_id"].nunique() > 2

    spatial_splits = generate_spatial_splits(
        blocked,
        schema=schema,
        use_buffer=False,
        buffer_radius_m=0.0,
    )
    assert len(spatial_splits) == blocked["block_id"].nunique()

    random_splits = generate_random_splits(
        blocked,
        floor_col=schema.floor_col,
        n_splits=5,
        n_repeats=1,
        random_state=42,
    )
    assert len(random_splits) >= 2

    one = spatial_splits[0]
    assert len(np.intersect1d(one.train_idx, one.test_idx)) == 0
