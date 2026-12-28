#!/usr/bin/env python3
"""Assemble the combined ChemVD training set and candidate registry.

The combined dataset contains:

* the original Suzuki training set;
* the previously prepared 1,3-bifunctionalization task; and
* the newly prepared FD_wqp task.

The script creates recovery-friendly symlinks and an exact-identity candidate
registry union so existing data directories remain untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_REGISTRY = Path(
    "/mnt/shared-storage-user/yezihao/workspace/data/chemvd/"
    "reagent_split/candidate_registry.parquet"
)
DEFAULT_ORIGINAL_TRAIN = Path(
    "/mnt/shared-storage-user/yezihao/workspace/data/chemvd/chemvd_data/"
    "Suzuki-RANG-split/train/data_0000.jsonl"
)
DEFAULT_ORIGINAL_EVAL = Path(
    "/mnt/shared-storage-user/yezihao/workspace/data/chemvd/chemvd_data/"
    "Suzuki-RANG-split/eval/data_0000.jsonl"
)
DEFAULT_BIFUNC_TRAIN = (
    PROJECT_ROOT / "data/bifunctionalization/chemvd/train_ready.jsonl"
)
DEFAULT_BIFUNC_REGISTRY = (
    PROJECT_ROOT / "data/bifunctionalization/chemvd/candidate_registry.parquet"
)
DEFAULT_FD_TRAIN = PROJECT_ROOT / "data/fd_wqp/chemvd/train_ready.jsonl"
DEFAULT_FD_REGISTRY = (
    PROJECT_ROOT / "data/fd_wqp/chemvd/candidate_registry.parquet"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data/chemvd_joint"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the combined ChemVD training dataset."
    )
    parser.add_argument("--base-registry", type=Path, default=DEFAULT_BASE_REGISTRY)
    parser.add_argument("--original-train", type=Path, default=DEFAULT_ORIGINAL_TRAIN)
    parser.add_argument("--original-eval", type=Path, default=DEFAULT_ORIGINAL_EVAL)
    parser.add_argument(
        "--bifunctionalization-train",
        type=Path,
        default=DEFAULT_BIFUNC_TRAIN,
    )
    parser.add_argument(
        "--bifunctionalization-registry",
        type=Path,
        default=DEFAULT_BIFUNC_REGISTRY,
    )
    parser.add_argument("--fd-wqp-train", type=Path, default=DEFAULT_FD_TRAIN)
    parser.add_argument("--fd-wqp-registry", type=Path, default=DEFAULT_FD_REGISTRY)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def require_file(path: Path, description: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def count_jsonl_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    target = target_path.resolve()
    if link_path.is_symlink():
        current = link_path.resolve()
        if current != target:
            raise ValueError(
                f"Existing symlink {link_path} points to {current}, expected {target}"
            )
        return
    if link_path.exists():
        raise FileExistsError(
            f"Refusing to replace existing non-symlink path: {link_path}"
        )
    os.symlink(target, link_path)


def read_registry(path: Path, source_name: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {
        "candidate_id",
        "canonical_reagent_key",
        "canonical_smiles",
        "preferred_name",
        "category",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    frame = frame.copy()
    frame["category"] = frame["category"].astype(str).str.strip()
    frame["canonical_reagent_key"] = frame["canonical_reagent_key"].astype(str)
    frame["source_registry"] = source_name
    return frame


def unique_not_in(
    frame: pd.DataFrame,
    existing_keys: set[Tuple[str, str]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    keys = list(
        zip(
            frame["category"].astype(str).str.strip(),
            frame["canonical_reagent_key"].astype(str),
        )
    )
    novel_mask = [key not in existing_keys for key in keys]
    overlap_mask = [not value for value in novel_mask]
    novel = frame.loc[novel_mask].copy()
    overlap = frame.loc[overlap_mask].copy()
    return novel, overlap


def build_combined_registry(
    base_path: Path,
    bifunc_path: Path,
    fd_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    base = read_registry(base_path, "original")
    bifunc = read_registry(bifunc_path, "bifunctionalization")
    fd = read_registry(fd_path, "fd_wqp")

    base_keys = set(
        zip(
            base["category"],
            base["canonical_reagent_key"],
        )
    )
    bifunc_novel, bifunc_overlap = unique_not_in(bifunc, base_keys)
    after_bifunc_keys = base_keys | set(
        zip(
            bifunc_novel["category"],
            bifunc_novel["canonical_reagent_key"],
        )
    )
    fd_novel, fd_overlap = unique_not_in(fd, after_bifunc_keys)

    combined = pd.concat([base, bifunc_novel, fd_novel], ignore_index=True)
    duplicate_identity = combined.duplicated(
        ["category", "canonical_reagent_key"],
        keep="first",
    )
    duplicate_id = combined["candidate_id"].duplicated(keep="first")
    if duplicate_identity.any() or duplicate_id.any():
        raise ValueError(
            "Combined registry contains duplicates: "
            f"identity={int(duplicate_identity.sum())}, "
            f"id={int(duplicate_id.sum())}"
        )

    counts = {
        "base_rows": int(len(base)),
        "bifunctionalization_rows": int(len(bifunc)),
        "bifunctionalization_exact_overlap_rows": int(len(bifunc_overlap)),
        "bifunctionalization_novel_rows": int(len(bifunc_novel)),
        "fd_wqp_rows": int(len(fd)),
        "fd_wqp_exact_overlap_rows_after_base_plus_bifunctionalization": int(
            len(fd_overlap)
        ),
        "fd_wqp_novel_rows_after_base_plus_bifunctionalization": int(
            len(fd_novel)
        ),
        "combined_rows": int(len(combined)),
        "dedup_key": ["category", "canonical_reagent_key"],
    }
    return combined, counts


def main() -> None:
    args = parse_args()
    base_registry = require_file(args.base_registry, "Base candidate registry")
    original_train = require_file(args.original_train, "Original Suzuki train JSONL")
    original_eval = require_file(args.original_eval, "Original Suzuki eval JSONL")
    bifunc_train = require_file(
        args.bifunctionalization_train,
        "Bifunctionalization train JSONL",
    )
    bifunc_registry = require_file(
        args.bifunctionalization_registry,
        "Bifunctionalization candidate registry",
    )
    fd_train = require_file(args.fd_wqp_train, "FD_wqp train JSONL")
    fd_registry = require_file(
        args.fd_wqp_registry,
        "FD_wqp candidate registry",
    )

    output_root = args.output_root.resolve()
    train_dir = output_root / "train"
    eval_dir = output_root / "eval"
    registry_dir = output_root / "registry"

    ensure_symlink(train_dir / "original_suzuki.jsonl", original_train)
    ensure_symlink(train_dir / "bifunctionalization.jsonl", bifunc_train)
    ensure_symlink(train_dir / "fd_wqp.jsonl", fd_train)
    ensure_symlink(eval_dir / "data_0000.jsonl", original_eval)

    combined, registry_counts = build_combined_registry(
        base_registry,
        bifunc_registry,
        fd_registry,
    )
    registry_dir.mkdir(parents=True, exist_ok=True)
    registry_csv = registry_dir / "candidate_registry_expanded.csv"
    registry_parquet = registry_dir / "candidate_registry_expanded.parquet"
    combined.to_csv(registry_csv, index=False, encoding="utf-8-sig")
    combined.to_parquet(registry_parquet, index=False)

    train_sources = [
        {
            "name": "original_suzuki",
            "path": str(original_train),
            "rows": count_jsonl_rows(original_train),
        },
        {
            "name": "bifunctionalization",
            "path": str(bifunc_train),
            "rows": count_jsonl_rows(bifunc_train),
        },
        {
            "name": "fd_wqp",
            "path": str(fd_train),
            "rows": count_jsonl_rows(fd_train),
        },
    ]
    total_train_rows = sum(item["rows"] for item in train_sources)

    manifest = {
        "dataset": "ChemVDJointAll",
        "train_sources": train_sources,
        "total_train_rows": total_train_rows,
        "train_dir": str(train_dir),
        "eval_dataset_path": str(eval_dir / "data_0000.jsonl"),
        "candidate_registry": registry_counts,
        "candidate_registry_parquet": str(registry_parquet),
        "candidate_registry_csv": str(registry_csv),
    }
    (registry_dir / "candidate_registry_expanded_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    readme_lines = [
        "# ChemVD 联合训练数据",
        "",
        "本目录由 `scripts/prepare_chemvd_joint_dataset.py` 生成，包含：",
        "",
        *[
            f"- `train/{item['name']}.jsonl`：{item['rows']} 条"
            for item in train_sources
        ],
        f"- 训练样本总数：{total_train_rows}",
        f"- 候选库并集：{registry_counts['combined_rows']} 条",
        "",
        "训练集通过软链接复用原始数据，不复制大文件。",
        "",
        f"候选库：`{registry_parquet}`",
        "",
    ]
    (output_root / "README.md").write_text(
        "\n".join(readme_lines),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
