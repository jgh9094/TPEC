#!/usr/bin/env python3
"""
Write the shared train/test/CV split files for the OpenML regression CASH sweep.

Every method that uses a (task, seed) must see exactly the same train and test rows and the same CV folds.
This script computes each split once and saves it; the EA loads it with ``load_data_pd(..., split_file=...)``.

The split is built exactly as ``BaseEA._build_split`` builds it for regression: a plain shuffled train/test
split (no stratification, since the target is continuous), then a shuffled KFold over the training rows. It is
computed on row positions. The splitters depend only on the number of rows and the seed, not on feature values.

Output (under ``--out``, default ``<data_path>/splits``):

    task_<id>/seed_<seed>.npz     train_idx, test_idx, fold, n_rows, seed, n_folds, train_p, y_sha256
    manifest.csv                  task_id, seed, n_rows, n_train, n_test, file_sha256

Existing files are never overwritten unless ``--force`` is given (a split must not change in the middle of a
sweep). A second run without ``--force`` writes nothing.

Usage:
    python Experiments/OpenML-CASH/Regression/TPEC/make_splits.py --data_path <suite folder> [--seeds 0-40] [--task_ids ...]
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

MANIFEST_COLUMNS = ["task_id", "seed", "n_rows", "n_train", "n_test", "file_sha256"]


def parse_seeds(text: str):
    """'0-40' -> 0..40 (inclusive); '3,7,9' -> [3, 7, 9]; '5' -> [5]."""
    text = text.strip()
    if "-" in text:
        low, high = (int(part) for part in text.split("-", 1))
        if high < low:
            raise ValueError(f"empty seed range: {text!r}")
        return list(range(low, high + 1))
    return [int(part) for part in text.split(",")]


def label_hash(y) -> str:
    """Hash of the target column; BaseEA checks the same value before using a split file."""
    return hashlib.sha256("\n".join(map(str, y)).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_split(y: np.ndarray, seed: int, train_p: float, n_folds: int):
    """Return (train_idx, test_idx, fold) for one (target, seed), exactly as BaseEA._build_split does for regression."""
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, train_size=train_p, random_state=seed, shuffle=True)
    fold = np.full(len(train_idx), -1, dtype=np.int8)
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(splitter.split(train_idx)):
        fold[val] = k
    assert (fold >= 0).all(), "every training row must be a validation row in exactly one fold"
    return train_idx, test_idx, fold


def check_targets(y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, fold: np.ndarray, n_folds: int,
                  task_id: int, seed: int):
    """Each fold's training part and validation part, and the test part, need at least 2 distinct target
    values, so R^2 and the mean-predictor baselines are defined for every fold and for the test set."""
    y_train = y[train_idx]
    parts = [("the test split", y[test_idx])]
    for k in range(n_folds):
        parts.append((f"the training part of fold {k}", y_train[fold != k]))
        parts.append((f"the validation part of fold {k}", y_train[fold == k]))
    for name, part in parts:
        if len(np.unique(part)) < 2:
            raise ValueError(f"task {task_id}, seed {seed}: {name} has fewer than 2 distinct target values")


def read_target(data_path: Path, task_id: int, target: str) -> np.ndarray:
    """Only the target column is read; its values match the full read that BaseEA does."""
    return pd.read_csv(data_path / f"task_{task_id}.csv", usecols=[target])[target].values


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Write the shared split files (train/test rows and CV folds) per (task, seed).")
    ap.add_argument("--data_path", required=True, help="Suite folder with tasks_summary.csv and task_<id>.csv.")
    ap.add_argument("--out", default=None, help="Output folder (default: <data_path>/splits).")
    ap.add_argument("--seeds", default="0-40", help="Seeds as a-b (inclusive) or a comma list. Default 0-40.")
    ap.add_argument("--train_p", type=float, default=0.70, help="Training proportion. Default 0.70.")
    ap.add_argument("--n_folds", type=int, default=5, help="Number of CV folds. Default 5.")
    ap.add_argument("--task_ids", type=int, nargs="+", default=None, help="Only these tasks. Default: every task in tasks_summary.csv.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing split files.")
    args = ap.parse_args(argv)

    assert 0.0 < args.train_p < 1.0, "--train_p must be between 0 and 1 (exclusive)"
    assert args.n_folds >= 2, "--n_folds must be at least 2"
    data_path = Path(args.data_path).expanduser().resolve()
    out = Path(args.out).expanduser().resolve() if args.out else data_path / "splits"
    seeds = parse_seeds(args.seeds)

    with open(data_path / "tasks_summary.csv", newline="") as f:
        tasks = [(int(row["task_id"]), row["target_name"]) for row in csv.DictReader(f)]
    if args.task_ids:
        wanted = set(args.task_ids)
        unknown = wanted - {task_id for task_id, _ in tasks}
        if unknown:
            raise ValueError(f"task ids not in tasks_summary.csv: {sorted(unknown)}")
        tasks = [(task_id, target) for task_id, target in tasks if task_id in wanted]

    written, skipped = 0, 0
    rows = {}
    for task_id, target in tasks:
        y = read_target(data_path, task_id, target)
        for seed in seeds:
            path = out / f"task_{task_id}" / f"seed_{seed}.npz"
            if path.exists() and not args.force:
                # keep the file, but refuse one that no longer matches the target
                with np.load(path) as saved:
                    if str(saved["y_sha256"]) != label_hash(y):
                        raise ValueError(f"{path} was made from different target values; rerun with --force to replace it")
                    train_idx, test_idx = saved["train_idx"], saved["test_idx"]
                skipped += 1
            else:
                train_idx, test_idx, fold = build_split(y, seed, args.train_p, args.n_folds)
                check_targets(y, train_idx, test_idx, fold, args.n_folds, task_id, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path,
                    train_idx=train_idx.astype(np.int64),
                    test_idx=test_idx.astype(np.int64),
                    fold=fold.astype(np.int8),
                    n_rows=np.int64(len(y)),
                    seed=np.int64(seed),
                    n_folds=np.int64(args.n_folds),
                    train_p=np.float64(args.train_p),
                    y_sha256=np.array(label_hash(y)),
                )
                written += 1
            rows[(task_id, seed)] = {
                "task_id": task_id, "seed": seed, "n_rows": len(y),
                "n_train": len(train_idx), "n_test": len(test_idx), "file_sha256": file_sha256(path),
            }

    # the manifest is merged with any earlier one (other tasks/seeds keep their rows) and rewritten
    # only when its content changes, so a run that writes nothing leaves it untouched
    manifest = out / "manifest.csv"
    merged = {}
    if manifest.exists():
        with open(manifest, newline="") as f:
            for row in csv.DictReader(f):
                merged[(int(row["task_id"]), int(row["seed"]))] = row
    merged.update({key: {k: str(v) for k, v in row.items()} for key, row in rows.items()})
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(merged[key] for key in sorted(merged))
    new_text = buffer.getvalue()
    if not manifest.exists() or manifest.read_text() != new_text:
        out.mkdir(parents=True, exist_ok=True)
        manifest.write_text(new_text)
    print(f"Split files written: {written}; skipped (already present): {skipped}; folder: {out}")


if __name__ == "__main__":
    main()
