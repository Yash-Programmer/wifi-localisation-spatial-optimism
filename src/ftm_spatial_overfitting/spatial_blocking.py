from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, RepeatedStratifiedKFold

from .config import SchemaConfig


@dataclass
class SplitIndices:
    split_id: str
    train_idx: np.ndarray
    test_idx: np.ndarray
    split_scheme: str
    test_block: str | None = None


def assign_position_ids(
    df: pd.DataFrame,
    schema: SchemaConfig,
    precision: int = 2,
) -> pd.DataFrame:
    """Assign a unique position_id to each row based on (floor, x_rounded, y_rounded)."""
    out = df.copy()
    x_r = np.round(out[schema.x_col].to_numpy(dtype=float), precision)
    y_r = np.round(out[schema.y_col].to_numpy(dtype=float), precision)
    floors = out[schema.floor_col].astype(str).to_numpy()
    out["position_id"] = [
        f"{f}_{x:.{precision}f}_{y:.{precision}f}"
        for f, x, y in zip(floors, x_r, y_r)
    ]
    return out


def subsample_by_position(
    df: pd.DataFrame,
    n_per_position: int,
    random_state: int,
) -> pd.DataFrame:
    """Keep at most n_per_position rows per unique position_id."""
    if n_per_position <= 0 or "position_id" not in df.columns:
        return df
    rng = np.random.default_rng(random_state)
    keep_idx: list[int] = []
    for _, group in df.groupby("position_id", sort=False):
        idx = group.index.to_numpy()
        if len(idx) <= n_per_position:
            keep_idx.extend(idx.tolist())
        else:
            keep_idx.extend(rng.choice(idx, size=n_per_position, replace=False).tolist())
    return df.loc[sorted(keep_idx)].copy()


def assign_spatial_blocks(
    df: pd.DataFrame,
    schema: SchemaConfig,
    grid_size_m: float,
    min_samples_per_block: int,
) -> pd.DataFrame:
    out = df.copy()
    x_col, y_col, floor_col = schema.x_col, schema.y_col, schema.floor_col

    block_ids: list[pd.Series] = []
    for floor_value, floor_df in out.groupby(floor_col, sort=False):
        x0 = float(floor_df[x_col].min())
        y0 = float(floor_df[y_col].min())

        ix = np.floor((floor_df[x_col].to_numpy(dtype=float) - x0) / grid_size_m).astype(int)
        iy = np.floor((floor_df[y_col].to_numpy(dtype=float) - y0) / grid_size_m).astype(int)

        floor_block_ids = pd.Series(
            [f"{floor_value}|{a}|{b}" for a, b in zip(ix, iy, strict=True)],
            index=floor_df.index,
        )
        block_ids.append(floor_block_ids)

    out["block_id"] = pd.concat(block_ids).sort_index()

    block_counts = out["block_id"].value_counts()
    valid_blocks = block_counts[block_counts >= min_samples_per_block].index
    out = out[out["block_id"].isin(valid_blocks)].copy()

    if out.empty:
        raise ValueError(
            "No valid spatial blocks remain after min_samples_per_block filtering. "
            "Reduce grid size or lower min_samples_per_block."
        )

    return out


def generate_spatial_splits(
    df: pd.DataFrame,
    schema: SchemaConfig,
    use_buffer: bool,
    buffer_radius_m: float,
) -> list[SplitIndices]:
    x_col, y_col, floor_col = schema.x_col, schema.y_col, schema.floor_col
    splits: list[SplitIndices] = []

    for block in sorted(df["block_id"].unique()):
        test_mask = df["block_id"] == block
        train_mask = ~test_mask

        if use_buffer and buffer_radius_m > 0:
            test_df = df[test_mask]
            floor_value = test_df[floor_col].iloc[0]
            same_floor = df[floor_col] == floor_value

            min_x, max_x = float(test_df[x_col].min()), float(test_df[x_col].max())
            min_y, max_y = float(test_df[y_col].min()), float(test_df[y_col].max())

            in_buffer = (
                same_floor
                & (df[x_col] >= (min_x - buffer_radius_m))
                & (df[x_col] <= (max_x + buffer_radius_m))
                & (df[y_col] >= (min_y - buffer_radius_m))
                & (df[y_col] <= (max_y + buffer_radius_m))
            )
            train_mask = train_mask & (~in_buffer)

        train_idx = df.index[train_mask].to_numpy()
        test_idx = df.index[test_mask].to_numpy()

        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        splits.append(
            SplitIndices(
                split_id=f"spatial_{block}",
                train_idx=train_idx,
                test_idx=test_idx,
                split_scheme="spatial",
                test_block=str(block),
            )
        )

    if not splits:
        raise ValueError("Spatial split generation produced zero valid folds.")
    return splits


def generate_random_splits(
    df: pd.DataFrame,
    floor_col: str,
    n_splits: int,
    n_repeats: int,
    random_state: int,
    group_by_position: bool = False,
) -> list[SplitIndices]:
    indices = np.arange(len(df))

    # ---- Position-grouped random CV (prevents within-position leakage) ----
    if group_by_position and "position_id" in df.columns:
        groups = df["position_id"].to_numpy()
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        actual_splits = min(n_splits, n_groups)
        if actual_splits < 2:
            raise ValueError(
                f"Only {n_groups} unique positions; need at least 2 for grouped random CV."
            )

        splits: list[SplitIndices] = []
        for repeat in range(n_repeats):
            seed = random_state + repeat
            # Shuffle group-to-fold assignment by permuting group labels
            rng = np.random.default_rng(seed)
            group_order = rng.permutation(unique_groups)
            group_to_fold = {g: i % actual_splits for i, g in enumerate(group_order)}
            fold_labels = np.array([group_to_fold[g] for g in groups])

            for fold_id in range(actual_splits):
                test_mask = fold_labels == fold_id
                train_mask = ~test_mask

                train_idx = df.index[train_mask].to_numpy()
                test_idx = df.index[test_mask].to_numpy()
                if len(train_idx) == 0 or len(test_idx) == 0:
                    continue

                split_num = repeat * actual_splits + fold_id + 1
                splits.append(
                    SplitIndices(
                        split_id=f"random_{split_num}",
                        train_idx=train_idx,
                        test_idx=test_idx,
                        split_scheme="random",
                        test_block=None,
                    )
                )
        if not splits:
            raise ValueError("Grouped random CV produced zero valid folds.")
        return splits

    # ---- Legacy: packet-level random CV (fallback) ----
    y = df[floor_col].astype(str).to_numpy()
    unique, counts = np.unique(y, return_counts=True)

    if len(unique) < 2:
        k = min(max(2, n_splits), len(df))
        if k < 2:
            raise ValueError("Not enough samples for random CV.")

        kf = KFold(n_splits=k, shuffle=True, random_state=random_state)
        splits: list[SplitIndices] = []
        for i, (train_rel, test_rel) in enumerate(kf.split(indices), start=1):
            train_idx = df.index[train_rel].to_numpy()
            test_idx = df.index[test_rel].to_numpy()
            splits.append(
                SplitIndices(
                    split_id=f"random_{i}",
                    train_idx=train_idx,
                    test_idx=test_idx,
                    split_scheme="random",
                    test_block=None,
                )
            )
        return splits

    min_class_count = int(np.min(counts))
    if n_splits > min_class_count:
        n_splits = max(2, min_class_count)

    if n_splits < 2:
        raise ValueError(
            "Not enough samples per floor for stratified random CV. "
            "Ensure at least 2 samples in each floor stratum."
        )

    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    splits: list[SplitIndices] = []
    for i, (train_rel, test_rel) in enumerate(splitter.split(indices, y), start=1):
        train_idx = df.index[train_rel].to_numpy()
        test_idx = df.index[test_rel].to_numpy()
        splits.append(
            SplitIndices(
                split_id=f"random_{i}",
                train_idx=train_idx,
                test_idx=test_idx,
                split_scheme="random",
                test_block=None,
            )
        )
    return splits
