"""Build a normal-only training split while preserving the original test file."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Whitelist by name. Neither labels, identifiers nor extra columns enter the model.
NUMERIC = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "swin",
    "stcpb",
    "dtcpb",
    "dwin",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "is_ftp_login",
    "ct_ftp_cmd",
    "ct_flw_http_mthd",
    "is_sm_ips_ports",
]
CATEGORICAL = ["proto", "service", "state"]
FEATURES = NUMERIC + CATEGORICAL
SPLITS = ("train", "val", "test")
ARRAYS = [f"{prefix}_{split}" for split in SPLITS for prefix in ("X", "y")]


def _check_features(frame):
    missing = set(FEATURES).difference(frame.columns)
    if missing or frame.columns.has_duplicates or frame.empty:
        raise ValueError(
            f"Expected nonempty data with unique columns. Missing features: {sorted(missing)}"
        )
    if frame[FEATURES].isna().any().any():
        raise ValueError("Missing feature values are not supported")
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in NUMERIC):
        raise ValueError("Expected numeric UNSW-NB15 measurements")
    if not np.isfinite(frame[NUMERIC].to_numpy(dtype=np.float64)).all():
        raise ValueError("Non-finite measurements are not supported")


def _read_split(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing Parquet file: {path.name}")
    frame = pd.read_parquet(path)
    _check_features(frame)
    if "label" not in frame or not frame["label"].isin([0, 1]).all():
        raise ValueError("Expected a complete binary label column")
    # Discard unused levels stored in the Parquet dictionary.
    for col in CATEGORICAL:
        frame[col] = frame[col].astype(str)
    return frame


def _profile(frame):
    """Count conflicting groups, not pairs of rows in those groups."""
    pairs = frame.drop_duplicates(subset=FEATURES + ["label"])
    return {
        "rows": len(frame),
        "normal": int(frame["label"].eq(0).sum()),
        "attacks": int(frame["label"].eq(1).sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_feature_rows": int(frame.duplicated(subset=FEATURES).sum()),
        "conflicting_feature_groups": int(pairs.duplicated(subset=FEATURES).sum()),
    }


def _row_keys(array):
    """Compare exact model inputs, including any collisions caused by rounding."""
    return pd.Series([row.tobytes() for row in array])


def _encode(frame, scaler, encoder):
    numbers = scaler.transform(frame[NUMERIC].to_numpy(dtype=np.float64))
    indicators = encoder.transform(frame[CATEGORICAL])
    x = np.concatenate((numbers, indicators), axis=1).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Preprocessing produced non-finite float32 values")
    x[x == 0] = 0  # Canonicalize signed zero for exact byte comparisons.
    return x


def _fit_splits(train, val, test):
    """Give test rows priority, then validation rows, and refit after exclusions."""
    before = len(train), len(val)
    while True:
        if train.empty or val.empty:
            raise ValueError("Not enough disjoint normal rows for training and validation")
        scaler = StandardScaler().fit(train[NUMERIC].to_numpy(dtype=np.float64))
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
        encoder.fit(train[CATEGORICAL])
        matrices = [_encode(f, scaler, encoder) for f in (train, val, test)]
        tr, va, te = map(_row_keys, matrices)
        drop_train = tr.isin(te) | tr.isin(va) | tr.duplicated()
        drop_val = va.isin(te) | va.duplicated()
        if not drop_train.any() and not drop_val.any():
            break
        train = train.iloc[~drop_train.to_numpy()]
        val = val.iloc[~drop_val.to_numpy()]

    levels = {col: cats.tolist() for col, cats in zip(CATEGORICAL, encoder.categories_)}
    state = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), "categories": levels}
    names = NUMERIC + encoder.get_feature_names_out().tolist()
    unknown = {
        split: int((~frame[CATEGORICAL].isin(levels)).any(axis=1).sum())
        for split, frame in (("val", val), ("test", test))
    }
    removed = {"train": before[0] - len(train), "val": before[1] - len(val)}
    return matrices, state, names, unknown, removed


def transform_features(frame, transform):
    """Apply the saved JSON parameters to unlabeled rows without refitting.

    A category absent from training produces zeros in its entire one-hot block.
    """
    _check_features(frame)
    numeric = frame[NUMERIC].to_numpy(dtype=np.float64)
    scaled = (numeric - np.asarray(transform["mean"])) / np.asarray(transform["scale"])
    blocks = [scaled]
    for col in CATEGORICAL:
        levels = np.asarray(transform["categories"][col], dtype=str)
        blocks.append(frame[col].to_numpy(dtype=str)[:, None] == levels)
    x = np.concatenate(blocks, axis=1).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Invalid transformation or input measurements")
    return x


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(data_dir, output_dir=None, random_state=42):
    """Read both source files and optionally persist the arrays and JSON metadata."""
    paths = [Path(data_dir) / f"UNSW_NB15_{part}-set.parquet" for part in ("training", "testing")]
    training, test = map(_read_split, paths)
    if test["label"].nunique() != 2:
        raise ValueError("Evaluation requires both normal and attack rows in the test file")
    normal = training.loc[training["label"] == 0, FEATURES]
    unique = normal.drop_duplicates()
    # Ignore test labels in all overlap checks. Keep every test row in source order.
    combined = pd.concat([unique, test[FEATURES]], ignore_index=True)
    overlap = combined.duplicated(keep=False).iloc[: len(unique)].to_numpy()
    pool = unique.iloc[~overlap]
    if len(pool) < 2:
        raise ValueError("Need at least two unique normal training rows absent from test")
    train, val = train_test_split(pool, test_size=0.2, random_state=random_state)
    matrices, state, names, unknown, removed = _fit_splits(train, val, test)
    x_train, x_val, x_test = matrices
    summary = {
        "sha256": {path.name: _sha256(path) for path in paths},
        "training_source": _profile(training),
        "testing_source": _profile(test),
        "normal_duplicates_removed": len(normal) - len(unique),
        "training_groups_matching_test_removed": int(overlap.sum()),
        "float32_collisions_removed": removed,
        "unknown_category_rows": unknown,
        "sizes": {split: len(x) for split, x in zip(SPLITS, matrices)},
        "input_dim": len(names),
        "random_state": int(random_state),
    }
    result = {
        "X_train": x_train,
        "X_val": x_val,
        "X_test": x_test,
        "y_train": np.zeros(len(x_train), dtype=np.int64),
        "y_val": np.zeros(len(x_val), dtype=np.int64),
        "y_test": test["label"].to_numpy(dtype=np.int64),
        "feature_names": names,
        "summary": summary,
        "transform": state,
    }
    if output_dir is not None:
        save_preprocessed_data(result, output_dir)
    return result


def save_preprocessed_data(data, output_dir):
    """Store arrays separately from their JSON schema and transformation parameters."""
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    for name in ARRAYS:
        np.save(root / f"{name}.npy", data[name], allow_pickle=False)
    metadata = {k: data[k] for k in ("feature_names", "summary", "transform")}
    (root / "metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_preprocessed_data(input_dir="data/processed"):
    """Read non-executable arrays and JSON and check the split contract."""
    root = Path(input_dir)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    data = {k: metadata[k] for k in ("feature_names", "summary", "transform")}
    for name in ARRAYS:
        data[name] = np.load(root / f"{name}.npy", allow_pickle=False)
    width = len(data["feature_names"])
    if width != data["summary"]["input_dim"] or len(set(data["feature_names"])) != width:
        raise ValueError("Invalid feature schema")
    seen = set()
    for split in SPLITS:
        x, y = data[f"X_{split}"], data[f"y_{split}"]
        n = data["summary"]["sizes"][split]
        if n <= 0 or x.shape != (n, width) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise ValueError(f"Invalid {split} features")
        expected = [0, 1] if split == "test" else [0]
        if (
            y.shape != (n,)
            or not np.issubdtype(y.dtype, np.integer)
            or np.unique(y).tolist() != expected
        ):
            raise ValueError(f"Invalid {split} labels")
        keys = set(_row_keys(x))
        if seen.intersection(keys) or (split != "test" and len(keys) != n):
            raise ValueError(f"Duplicate or overlapping {split} features")
        seen.update(keys)
    return data
