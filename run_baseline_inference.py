#!/usr/bin/env python3
"""Run ChemVD baseline condition retrieval for a reaction CSV.

This script is intended for the first pre-fine-tuning checkpoint:
it loads ChemVD-8B-Full, queries every reaction in the CSV, and writes
category/reagent rankings for manual chemical review.

Example:
    python run_baseline_inference.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_DIR = Path(
    "/mnt/shared-storage-user/yezihao/workspace/models/ChemVD-8B-Full"
)
DEFAULT_BASE_MODEL_PATH = Path(
    "/mnt/shared-storage-user/yezihao/workspace/models/Llama-3.1-8B"
)
DEFAULT_REACTIONS_CSV = Path(
    "/mnt/shared-storage-user/yezihao/workspace/ReConLiG/generation/"
    "real_reaction/real_reaction_L4-9_gcy.csv"
)
DEFAULT_CANDIDATE_REGISTRY = Path(
    "/mnt/shared-storage-user/yezihao/workspace/data/chemvd/"
    "reagent_split/candidate_registry.parquet"
)
DEFAULT_CATEGORIES_PATH = PROJECT_ROOT / "candidates/categories/categories.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/baseline_bifunctionalization"
DEFAULT_CONDITION_CATEGORIES = (
    "catalyst",
    "ligand",
    "base",
    "additive",
    "solvent",
    "atmosphere",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load ChemVD-8B-Full and retrieve condition categories/reagents "
            "for every reaction in a CSV."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--reactions-csv", type=Path, default=DEFAULT_REACTIONS_CSV)
    parser.add_argument("--reactants-column", default="reactants")
    parser.add_argument("--products-column", default="products")
    parser.add_argument(
        "--id-column",
        default=None,
        help="Optional CSV column used as the reaction ID. Defaults to row_<n>.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Only process the first N CSV rows.",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--base-model-path", type=Path, default=DEFAULT_BASE_MODEL_PATH)
    parser.add_argument(
        "--candidate-registry",
        type=Path,
        default=DEFAULT_CANDIDATE_REGISTRY,
        help="Parquet registry with candidate_id/category/preferred_name/canonical_smiles.",
    )
    parser.add_argument("--categories-path", type=Path, default=DEFAULT_CATEGORIES_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device, for example cuda:0 or cpu.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--topk-categories",
        type=int,
        default=8,
        help="Number of top condition categories to print and retrieve reagents for.",
    )
    parser.add_argument(
        "--topk-reagents",
        type=int,
        default=20,
        help="Number of top reagents to retrieve within each selected category.",
    )
    parser.add_argument(
        "--condition-categories",
        default=",".join(DEFAULT_CONDITION_CATEGORIES),
        help=(
            "Comma-separated categories used to assemble a full candidate recipe. "
            "The top-1 reagent is retrieved for each listed category."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and canonicalize reactions without loading the model.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def require_file(path: Path, description: str) -> Path:
    resolved = resolve_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def require_dir(path: Path, description: str) -> Path:
    resolved = resolve_path(path)
    if not resolved.is_dir():
        raise FileNotFoundError(f"{description} not found: {resolved}")
    return resolved


def canonicalize_side(raw_smiles: object, side_name: str, row_id: str) -> str:
    from core.utils.chem_tools import canonicalize_smiles

    fragments = [
        fragment.strip()
        for fragment in str(raw_smiles or "").split(".")
        if fragment.strip()
    ]
    if not fragments:
        raise ValueError(f"{row_id}: empty {side_name} SMILES.")

    canonical_fragments: List[str] = []
    for fragment in fragments:
        canonical = canonicalize_smiles(fragment)
        if canonical is None:
            raise ValueError(
                f"{row_id}: invalid {side_name} fragment {fragment!r}."
            )
        canonical_fragments.append(canonical)

    # This ordering matches HierarchicalConditionDataset's reaction construction.
    return ".".join(sorted(set(canonical_fragments)))


def load_queries(args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[str]]:
    csv_path = require_file(args.reactions_csv, "Reaction CSV")
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    required_columns = [args.reactants_column, args.products_column]
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing columns {missing_columns}; "
            f"available columns are {frame.columns.tolist()}."
        )
    if args.id_column and args.id_column not in frame.columns:
        raise ValueError(
            f"ID column {args.id_column!r} is absent; available columns are "
            f"{frame.columns.tolist()}."
        )
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise ValueError("--max-rows must be positive.")
        frame = frame.iloc[: args.max_rows]

    queries: List[Dict[str, object]] = []
    used_ids = set()
    for row_index, row in frame.iterrows():
        query_id = (
            str(row[args.id_column]).strip()
            if args.id_column
            else f"row_{row_index + 1}"
        )
        if not query_id:
            raise ValueError(f"CSV row {row_index + 1} has an empty reaction ID.")
        if query_id in used_ids:
            raise ValueError(f"Duplicate reaction ID: {query_id!r}.")
        used_ids.add(query_id)

        reactants = canonicalize_side(
            row[args.reactants_column], "reactant", query_id
        )
        products = canonicalize_side(
            row[args.products_column], "product", query_id
        )
        metadata = {
            column: str(row[column]).strip()
            for column in frame.columns
            if column not in {args.reactants_column, args.products_column}
            and str(row[column]).strip()
        }
        queries.append(
            {
                "query_id": query_id,
                "csv_row": int(row_index) + 2,
                "reaction": f"{reactants}>>{products}",
                "reactants": reactants,
                "products": products,
                "metadata": metadata,
            }
        )
    if not queries:
        raise ValueError(f"No reaction rows found in {csv_path}.")
    return queries, frame.columns.tolist()


def load_checkpoint_metadata(
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], Path, Path]:
    checkpoint_dir = require_dir(args.checkpoint_dir, "ChemVD checkpoint directory")
    weights_path = require_file(
        checkpoint_dir / "trainable_weights.safetensors",
        "ChemVD trainable weights",
    )
    model_config_path = require_file(
        checkpoint_dir / "model_config.json", "ChemVD model config"
    )
    base_model_path = require_dir(args.base_model_path, "Llama base model directory")

    with model_config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("model_config"), Mapping
    ):
        raise ValueError(f"Invalid ChemVD model config: {model_config_path}")
    model_cfg = dict(payload["model_config"])
    model_cfg["model_path"] = str(base_model_path)
    for key in ("reaction_model_path", "category_model_path", "reagent_model_path"):
        if key in model_cfg:
            model_cfg[key] = str(base_model_path)

    expected_encoder = str(model_cfg.get("reaction_encoder_type", "")).lower()
    expected_reagent = str(model_cfg.get("reagent_encoder_type", "")).lower()
    if expected_encoder != "drfp" or expected_reagent != "morgan":
        raise ValueError(
            "This baseline script expects the released ChemVD architecture with "
            f"DRFP/Morgan encoders, got {expected_encoder!r}/{expected_reagent!r}."
        )

    # This checkpoint stores only trainable projection/fusion weights. Verify its
    # keys before load_state_dict(strict=False), which would otherwise hide a
    # silently mismatched checkpoint.
    manifest_path = checkpoint_dir / "checkpoint_manifest.json"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        expected_keys = manifest.get("trainable_parameter_names")
        if expected_keys:
            from safetensors import safe_open

            with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
                actual_keys = set(handle.keys())
            expected_key_set = {str(key) for key in expected_keys}
            if actual_keys != expected_key_set:
                raise ValueError(
                    "Checkpoint weight keys do not match checkpoint_manifest.json. "
                    f"Missing={sorted(expected_key_set - actual_keys)}, "
                    f"unexpected={sorted(actual_keys - expected_key_set)}."
                )
    return model_cfg, weights_path, model_config_path


def build_candidate_registry(
    args: argparse.Namespace,
    model_cfg: Mapping[str, object],
):
    from core.hierarchical_condition_data import HierarchicalConditionRegistry
    from core.prompt_renderer import PromptRenderer

    registry_path = require_file(args.candidate_registry, "Candidate registry")
    categories_path = require_file(args.categories_path, "Condition category table")
    candidates = pd.read_parquet(registry_path)
    required_columns = {
        "candidate_id",
        "category",
        "preferred_name",
        "canonical_smiles",
    }
    missing_columns = sorted(required_columns - set(candidates.columns))
    if missing_columns:
        raise ValueError(
            f"{registry_path} is missing columns: {missing_columns}."
        )

    prompt_renderer = PromptRenderer(
        reaction_version=str(model_cfg.get("reaction_prompt", "R0")).upper(),
        category_version=str(model_cfg.get("category_prompt", "C_LEGACY")).upper(),
        reagent_version=str(model_cfg.get("reagent_prompt", "G0")).upper(),
    )
    registry = HierarchicalConditionRegistry(
        categories_path=str(categories_path),
        prompt_renderer=prompt_renderer,
    )
    internal_to_external: Dict[Tuple[str, int], str] = {}
    category_names = set(registry.category_name_to_id)

    for row in candidates.sort_values(["category", "candidate_id"]).to_dict("records"):
        category = str(row["category"]).strip()
        if category not in category_names:
            raise ValueError(
                f"Candidate category {category!r} is absent from {categories_path}."
            )
        candidate_id = str(row["candidate_id"])
        reagent_id = registry.register_reagent(
            {
                "iupac": str(row.get("preferred_name") or ""),
                "smiles": str(row.get("canonical_smiles") or ""),
            },
            category_name=category,
        )
        if reagent_id is None:
            raise ValueError(f"Candidate {candidate_id!r} has no usable identity.")
        key = (category, int(reagent_id))
        if key in internal_to_external:
            raise ValueError(
                f"Candidates {internal_to_external[key]!r} and {candidate_id!r} "
                f"collapse to one identity in category {category!r}."
            )
        internal_to_external[key] = candidate_id

    return (
        registry,
        internal_to_external,
        registry_path,
        categories_path,
        candidates,
    )


def parse_condition_categories(value: str, registry) -> List[str]:
    categories = [
        category.strip()
        for category in str(value).split(",")
        if category.strip()
    ]
    if not categories:
        raise ValueError("--condition-categories must contain at least one category.")
    unknown = sorted(set(categories) - set(registry.category_name_to_id))
    if unknown:
        raise ValueError(
            f"Unknown --condition-categories values: {unknown}; "
            f"available={sorted(registry.category_name_to_id)}."
        )
    return list(dict.fromkeys(categories))


def validate_runtime(args: argparse.Namespace) -> None:
    if args.topk_categories <= 0:
        raise ValueError("--topk-categories must be positive.")
    if args.topk_reagents <= 0:
        raise ValueError("--topk-reagents must be positive.")

    if not args.dry_run:
        import torch

        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "The requested CUDA device is unavailable. Run this script in the GPU "
                "environment, or pass --device cpu."
            )
        if args.device.startswith("cuda"):
            device = torch.device(args.device)
            if device.index is not None:
                torch.cuda.set_device(device)
            device_index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            print(
                f"Using GPU {device_index}: "
                f"{torch.cuda.get_device_name(device_index)}",
                flush=True,
            )


def add_candidate_ids(
    predictions: Sequence[Dict[str, object]],
    internal_to_external: Mapping[Tuple[str, int], str],
) -> None:
    for category_prediction in predictions:
        category = str(category_prediction["category"])
        for reagent in category_prediction.get("reagents", []):
            key = (category, int(reagent["reagent_id"]))
            reagent["candidate_id"] = internal_to_external.get(key)


def run_inference(
    args: argparse.Namespace,
    queries: Sequence[Dict[str, object]],
    model_cfg: Mapping[str, object],
    weights_path: Path,
    registry,
    internal_to_external: Mapping[Tuple[str, int], str],
    condition_categories: Sequence[str],
) -> Dict[str, object]:
    import torch

    from core.utils.eval_test_prediction import load_model_and_tokenizer_for_arch

    device = torch.device(args.device)
    print(f"Loading ChemVD weights: {weights_path}", flush=True)
    model, tokenizer, tokenizer_kwargs = load_model_and_tokenizer_for_arch(
        model_arch="hierarchical",
        model_cfg=model_cfg,
        weights_path=str(weights_path),
        device=device,
    )

    print(
        f"Building inference index for {len(registry.reagent_records)} reagent "
        f"records across {len(registry.category_records)} categories...",
        flush=True,
    )
    inference_index = model.build_inference_index(
        registry=registry,
        tokenizer=tokenizer,
        device=device,
        tokenizer_kwargs=dict(tokenizer_kwargs),
    )
    print("Inference index ready.", flush=True)

    detailed_results: List[Dict[str, object]] = []
    with torch.inference_mode():
        for index, query in enumerate(queries, start=1):
            reaction = str(query["reaction"])
            print(
                f"[{index}/{len(queries)}] {query['query_id']}: {reaction}",
                flush=True,
            )
            reaction_embedding = model.encode_reactions(
                reaction,
                tokenizer=tokenizer,
                device=device,
                tokenizer_kwargs=dict(tokenizer_kwargs),
            )[0]
            result = model.hierarchical_predict(
                reaction=reaction,
                registry=registry,
                tokenizer=tokenizer,
                topk_categories=args.topk_categories,
                topk_reagents_per_category=args.topk_reagents,
                reaction_embedding=reaction_embedding,
                inference_index=inference_index,
                device=device,
                tokenizer_kwargs=dict(tokenizer_kwargs),
            )
            add_candidate_ids(result["predictions"], internal_to_external)

            category_scores = dict(result["category_scores"])
            category_ranking = sorted(
                category_scores,
                key=lambda category: (-float(category_scores[category]), category),
            )
            for category_rank, category_prediction in enumerate(
                result["predictions"], start=1
            ):
                category_prediction["category_rank"] = category_rank
                for reagent_rank, reagent in enumerate(
                    category_prediction["reagents"], start=1
                ):
                    reagent["reagent_rank"] = reagent_rank

            # The category ranker can exclude a required category from its top-k.
            # Retrieve one reagent for every requested condition slot so the JSON
            # always contains a complete, reviewable candidate recipe.
            suggested_condition_set: Dict[str, object] = {}
            for category in condition_categories:
                category_record = registry.get_category_record(category)
                category_id = category_record.category_id
                top_reagents = model.retrieve_reagents_for_category(
                    reaction=reaction,
                    category=category_record,
                    registry=registry,
                    tokenizer=tokenizer,
                    topk=1,
                    reaction_embedding=reaction_embedding,
                    category_embedding=inference_index["category_embeddings"][category_id],
                    inference_index=inference_index,
                    device=device,
                    tokenizer_kwargs=dict(tokenizer_kwargs),
                )
                add_candidate_ids(
                    [{"category": category, "reagents": top_reagents}],
                    internal_to_external,
                )
                top_reagent = top_reagents[0] if top_reagents else None
                suggested_condition_set[category] = {
                    "category_score": float(category_scores[category]),
                    "reagent": top_reagent,
                }

            detailed_results.append(
                {
                    **query,
                    "category_ranking": category_ranking,
                    "category_scores": {
                        category: float(category_scores[category])
                        for category in category_ranking
                    },
                    "predictions": result["predictions"],
                    "suggested_condition_set": suggested_condition_set,
                }
            )

    return {
        "detail": detailed_results,
        "inference_index_stats": {
            "category_records": len(registry.category_records),
            "reagent_records": len(registry.reagent_records),
            "candidate_mappings": len(internal_to_external),
        },
        "device_name": (
            torch.cuda.get_device_name(
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            if device.type == "cuda"
            else "cpu"
        ),
    }


def write_outputs(
    output_dir: Path,
    args: argparse.Namespace,
    weights_path: Path,
    model_config_path: Path,
    registry_path: Path,
    categories_path: Path,
    candidates: pd.DataFrame,
    results: Mapping[str, object],
) -> Tuple[Path, Path]:
    output_dir = resolve_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "baseline_report.json"
    flat_path = output_dir / "baseline_predictions.csv"

    category_counts = Counter(str(value) for value in candidates["category"])
    report = {
        "baseline": "ChemVD-8B-Full, no fine-tuning",
        "checkpoint_weights": str(weights_path),
        "checkpoint_model_config": str(model_config_path),
        "base_model_path": str(resolve_path(args.base_model_path)),
        "candidate_registry": str(registry_path),
        "categories_path": str(categories_path),
        "candidate_rows": int(len(candidates)),
        "candidate_counts_by_category": dict(sorted(category_counts.items())),
        "arguments": {
            "reactants_column": args.reactants_column,
            "products_column": args.products_column,
            "topk_categories": args.topk_categories,
            "topk_reagents": args.topk_reagents,
            "condition_categories": list(
                dict.fromkeys(
                    category.strip()
                    for category in args.condition_categories.split(",")
                    if category.strip()
                )
            ),
            "seed": args.seed,
        },
        **results,
    }
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")

    flat_rows: List[Dict[str, object]] = []
    for reaction_result in results["detail"]:
        base_row = {
            "query_id": reaction_result["query_id"],
            "csv_row": reaction_result["csv_row"],
            "reaction": reaction_result["reaction"],
        }
        for category_prediction in reaction_result["predictions"]:
            for reagent in category_prediction["reagents"]:
                flat_rows.append(
                    {
                        **base_row,
                        "section": "category_retrieval",
                        "category": category_prediction["category"],
                        "category_rank": category_prediction["category_rank"],
                        "category_score": category_prediction["score"],
                        "reagent_rank": reagent["reagent_rank"],
                        "candidate_id": reagent.get("candidate_id"),
                        "reagent_name": reagent["iupac"],
                        "reagent_smiles": reagent["smiles"],
                        "reagent_score": reagent["score"],
                    }
                )
        for category, payload in reaction_result["suggested_condition_set"].items():
            reagent = payload["reagent"]
            flat_rows.append(
                {
                    **base_row,
                    "section": "suggested_condition_set",
                    "category": category,
                    "category_rank": None,
                    "category_score": payload["category_score"],
                    "reagent_rank": 1 if reagent else None,
                    "candidate_id": reagent.get("candidate_id") if reagent else None,
                    "reagent_name": reagent.get("iupac") if reagent else None,
                    "reagent_smiles": reagent.get("smiles") if reagent else None,
                    "reagent_score": reagent.get("score") if reagent else None,
                }
            )
    pd.DataFrame(flat_rows).to_csv(flat_path, index=False, encoding="utf-8-sig")
    return report_path, flat_path


def print_summary(results: Mapping[str, object]) -> None:
    for reaction_result in results["detail"]:
        print(f"\n{reaction_result['query_id']}")
        print("  top categories:", flush=True)
        for category_rank, category_prediction in enumerate(
            reaction_result["predictions"][:5], start=1
        ):
            print(
                f"    {category_rank}. {category_prediction['category']} "
                f"({category_prediction['score']:.4f})"
            )
        print("  suggested top-1 recipe:")
        for category, payload in reaction_result["suggested_condition_set"].items():
            reagent = payload["reagent"]
            reagent_label = (
                f"{reagent['iupac']} [{reagent['smiles']}] "
                f"score={reagent['score']:.4f}"
                if reagent
                else "N/A"
            )
            print(
                f"    {category}: {reagent_label} "
                f"(category_score={payload['category_score']:.4f})"
            )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    queries, csv_columns = load_queries(args)
    model_cfg, weights_path, model_config_path = load_checkpoint_metadata(args)
    validate_runtime(args)
    registry, internal_to_external, registry_path, categories_path, candidates = (
        build_candidate_registry(args, model_cfg)
    )
    condition_categories = parse_condition_categories(
        args.condition_categories, registry
    )
    print(
        f"Prepared {len(queries)} reactions from {resolve_path(args.reactions_csv)} "
        f"with columns {csv_columns}."
    )
    print(
        f"Candidate registry: {len(candidates)} rows, "
        f"{len(registry.reagent_records)} reusable reagent identities."
    )
    if args.dry_run:
        print(
            "Dry run passed. No model was loaded and no output files were written."
        )
        for query in queries:
            print(f"  {query['query_id']}: {query['reaction']}")
        return

    import numpy as np
    import torch

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    results = run_inference(
        args=args,
        queries=queries,
        model_cfg=model_cfg,
        weights_path=weights_path,
        registry=registry,
        internal_to_external=internal_to_external,
        condition_categories=condition_categories,
    )
    report_path, flat_path = write_outputs(
        output_dir=args.output_dir,
        args=args,
        weights_path=weights_path,
        model_config_path=model_config_path,
        registry_path=registry_path,
        categories_path=categories_path,
        candidates=candidates,
        results=results,
    )
    print_summary(results)
    print(f"\nSaved detailed report: {report_path}")
    print(f"Saved flat predictions: {flat_path}")


if __name__ == "__main__":
    main()
