#!/usr/bin/env python3
"""Convert the FD_wqp wet-lab CSV exports into ChemVD training artifacts.

The two source CSV files are cumulative snapshots (round 1 and round 7) of
manual screening and Bayesian-optimization experiments for the
enantioselective Suzuki coupling of an alpha-TMS benzyl chloride with
4-methoxyphenylboronic acid.

ChemVD trains on categorical reagent identities, not temperature or loading.
This script therefore:

1. canonicalizes the reaction and every reagent SMILES with RDKit;
2. deduplicates rows by the five ChemVD condition categories:
   catalyst, ligand, solvent, additive and base;
3. keeps the highest-yielding representative in each duplicate group
   (ties: higher selectivity, then the newer cumulative file);
4. preserves temperature, loadings, selectivity and source provenance as
   audit metadata; and
5. writes ChemVD-ready JSONL, task candidate registry and an expanded
   registry merged with the original ChemVD candidate registry.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import pandas as pd
from rdkit import Chem


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data/fd_wqp/source"
DEFAULT_REVIEW_DIR = PROJECT_ROOT / "data/fd_wqp/review"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data/fd_wqp/chemvd"
DEFAULT_BASE_REGISTRY = Path(
    "/mnt/shared-storage-user/yezihao/workspace/data/chemvd/"
    "reagent_split/candidate_registry.parquet"
)
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data/fd_wqp"

SOURCE_FILES = (
    "pre_wet_exp_result_original.csv",
    "pre_wet_exp_result.csv",
)
NEWEST_SOURCE_FILE = "pre_wet_exp_result.csv"

# Supplied by the user; kept verbatim in the manifest and canonicalized below.
INPUT_REACTANTS_SMILES = "ClC([Si](C)(C)C)C1=CC=CC=C1.OB(O)C2=CC=C(OC)C=C2"
INPUT_PRODUCT_SMILES = (
    "C[Si]([C@@H](C1=CC=CC=C1)C2=CC=C(OC)C=C2)(C)C"
)

SOURCE_COLUMN_TO_CHEMVD_CATEGORY = {
    "Palladium_Source": "catalyst",
    "Chiral_Ligand": "ligand",
    "Solvent": "solvent",
    "Additive": "additive",
    "Base": "base",
}

REQUIRED_SOURCE_COLUMNS = (
    "Entry",
    "Palladium_Source",
    "Chiral_Ligand",
    "Chiral_Ligand_Loading",
    "Solvent",
    "Temperature",
    "Additive",
    "Additive_Loading",
    "Base",
    "Base_Loading",
    "Yield",
    "Selectivity",
)

LOCAL_MAPPING_SOURCE = (
    "local:ChemBOMAS-prod/Data/00-basic/FD_wqp/name_to_smiles_v2.csv"
)
CHEMVD_REGISTRY_SOURCE = "local:ChemVD candidate_registry.parquet"
STANDARD_SOURCE = "curated_standard_structure"


def _entry(
    smiles: str,
    source: str,
    note: str = "",
) -> Dict[str, str]:
    return {"smiles": smiles, "mapping_source": source, "notes": note}


# Metal-complex representations intentionally follow the simplified,
# fragment-based convention used by the previous ChemVD adaptation. They are
# stable RDKit-valid identities for Morgan fingerprints rather than claims
# about the exact solid-state coordination geometry.
REAGENT_STRUCTURES: Dict[str, Dict[str, str]] = {
    # Palladium sources
    "Pd2(dba)3·CHCl3": _entry(
        "[Pd].[Pd].O=C(/C=C/c1ccccc1)/C=C/c1ccccc1."
        "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1."
        "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1.ClC(Cl)Cl",
        "project_disconnected_metal_representation",
        "Two Pd atoms, three dba ligands and one chloroform molecule.",
    ),
    "Pd(dba)2": _entry(
        "[Pd].O=C(/C=C/c1ccccc1)/C=C/c1ccccc1."
        "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1",
        "project_disconnected_metal_representation",
        "One Pd atom plus two dba ligands.",
    ),
    "Pd2(dba)3": _entry(
        "[Pd].[Pd].O=C(/C=C/c1ccccc1)/C=C/c1ccccc1."
        "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1."
        "O=C(/C=C/c1ccccc1)/C=C/c1ccccc1",
        "project_disconnected_metal_representation",
        "Two Pd atoms plus three dba ligands.",
    ),
    "[Pd-G3]2": _entry(
        "[Pd+2].[Pd+2].CS(=O)(=O)[O-].CS(=O)(=O)[O-]."
        "Nc1ccccc1-c1cccc[c-]1.Nc1ccccc1-c1cccc[c-]1",
        "confirmed_user_abbreviation",
        "Confirmed as the third-generation Buchwald precatalyst; represented "
        "as the ligand-free G3 palladacycle dimer "
        "(2-aminobiphenyl/Pd/mesylate) because the chiral ligand is recorded "
        "separately.",
    ),
    "PdCl2": _entry(
        "[Cl][Pd][Cl]",
        CHEMVD_REGISTRY_SOURCE,
        "Matched the ChemVD candidate registry representation.",
    ),
    "Pd(TFA)2": _entry(
        "FC(F)(F)C(=O)O[Pd]OC(=O)C(F)(F)F",
        LOCAL_MAPPING_SOURCE,
    ),
    "Pd(acac)2": _entry(
        "CC(=O)/C=C(/C)[O][Pd][O]/C(C)=C\\C(C)=O",
        LOCAL_MAPPING_SOURCE,
    ),
    "[Pd(dmba)Cl]2": _entry(
        "[Pd+2].[Pd+2].[Cl-].[Cl-].CN(C)Cc1cccc[c-]1."
        "CN(C)Cc1cccc[c-]1",
        "project_disconnected_metal_representation",
        "Simplified dimeric representation of cyclopalladated "
        "N,N-dimethylbenzylamine plus chloride.",
    ),
    "[Pd(y-allyl)Cl]2": _entry(
        "[Cl][Pd][Cl].C=CC",
        "project_disconnected_metal_representation",
        "Simplified allyl-Pd-chloride representation following the prior "
        "ChemVD adaptation.",
    ),
    "Pd(OAc)2": _entry(
        "CC(=O)[O][Pd][O]C(C)=O",
        CHEMVD_REGISTRY_SOURCE,
        "Matched the ChemVD candidate registry representation.",
    ),
    "[Pd(π-cinnamyl)Cl]2": _entry(
        "[Cl][Pd][Cl].C=CCc1ccccc1",
        "project_disconnected_metal_representation",
        "Simplified cinnamyl-Pd-chloride representation following the prior "
        "ChemVD adaptation.",
    ),
    "Pd(nbd)Cl2": _entry(
        "[Cl][Pd][Cl].C1=CC2C=CC1C2",
        "project_disconnected_metal_representation",
        "PdCl2 plus norbornadiene fragments.",
    ),
    # Chiral MingPhos ligands
    "L_2OMe": _entry(
        "COc1cccc(OC)c1[C@H](N[S@](=O)C(C)(C)C)c1ccccc1"
        "P(c1ccccc1)c1ccccc1",
        LOCAL_MAPPING_SOURCE,
    ),
    "L_3OMe": _entry(
        "COc1cc(OC)c([C@H](N[S@](=O)C(C)(C)C)c2ccccc2"
        "P(c2ccccc2)c2ccccc2)c(OC)c1",
        LOCAL_MAPPING_SOURCE,
    ),
    "L_3OMe_CF3": _entry(
        "COc1cc(OC)c([C@H](N[S@](=O)C(C)(C)C)c2cc(C(F)(F)F)ccc2"
        "P(c2ccccc2)c2ccccc2)c(OC)c1",
        LOCAL_MAPPING_SOURCE,
    ),
    "L_OMe_2tBu": _entry(
        "COc1c(C(C)(C)C)cc([C@H](N[S@](=O)C(C)(C)C)c2ccccc2"
        "P(c2ccccc2)c2ccccc2)cc1C(C)(C)C",
        LOCAL_MAPPING_SOURCE,
    ),
    "L_2F_CF3": _entry(
        "CC(C)(C)[S@@](=O)N[C@H](c1cc(C(F)(F)F)ccc1"
        "P(c1ccccc1)c1ccccc1)c1c(F)cccc1F",
        LOCAL_MAPPING_SOURCE,
    ),
    "L_2F_2OMe": _entry(
        "COc1cc([C@@H](N[S@](=O)C(C)(C)C)c2c(F)cccc2F)"
        "c(P(c2ccccc2)c2ccccc2)cc1OC",
        LOCAL_MAPPING_SOURCE,
    ),
    # Solvents
    "DCM": _entry("ClCCl", LOCAL_MAPPING_SOURCE),
    "DMF": _entry("CN(C)C=O", STANDARD_SOURCE),
    "THF": _entry("C1CCOC1", LOCAL_MAPPING_SOURCE),
    "EA": _entry("CCOC(C)=O", LOCAL_MAPPING_SOURCE),
    "1,4-dioxane": _entry("C1COCCO1", LOCAL_MAPPING_SOURCE),
    "DMSO": _entry("CS(C)=O", STANDARD_SOURCE),
    "CH3CN": _entry("CC#N", LOCAL_MAPPING_SOURCE),
    "Et2O": _entry("CCOCC", STANDARD_SOURCE),
    "MeOH": _entry("CO", STANDARD_SOURCE),
    "TCE": _entry(
        "ClC(Cl)C(Cl)Cl",
        "interpreted_proj_abbreviation",
        "Interpreted as 1,1,2,2-tetrachloroethane, consistent with the high "
        "screening temperature used in these experiments.",
    ),
    "Tol": _entry("Cc1ccccc1", STANDARD_SOURCE),
    "n-Hexane": _entry("CCCCCC", STANDARD_SOURCE),
    "DCE": _entry("ClCCCl", LOCAL_MAPPING_SOURCE),
    # Additives (Nothing is represented by omitting the additive category)
    "Ag2CO3": _entry("[Ag+].[Ag+].[O-]C(=O)[O-]", STANDARD_SOURCE),
    "Ag2O": _entry("[Ag+].[Ag+].[O-2]", STANDARD_SOURCE),
    "Ag2SO4": _entry("[Ag+].[Ag+].[O-]S(=O)(=O)[O-]", STANDARD_SOURCE),
    "Ag3PO4": _entry(
        "[Ag+].[Ag+].[Ag+].[O-]P(=O)([O-])[O-]",
        STANDARD_SOURCE,
    ),
    "AgBF4": _entry("[Ag+].F[B-](F)(F)F", STANDARD_SOURCE),
    "AgCl": _entry("[Ag+].[Cl-]", STANDARD_SOURCE),
    "AgI": _entry("[Ag+].[I-]", LOCAL_MAPPING_SOURCE),
    "AgOMs": _entry(
        "[Ag+].CS(=O)(=O)[O-]",
        STANDARD_SOURCE,
        "Silver methanesulfonate.",
    ),
    "AgOTf": _entry(
        "[Ag+].O=S(=O)([O-])C(F)(F)F",
        STANDARD_SOURCE,
        "Silver trifluoromethanesulfonate.",
    ),
    "CH3COOAg": _entry(
        "[Ag+].CC(=O)[O-]",
        STANDARD_SOURCE,
        "Silver acetate.",
    ),
    "CsI": _entry("[Cs+].[I-]", LOCAL_MAPPING_SOURCE),
    "CuI": _entry("[Cu+].[I-]", LOCAL_MAPPING_SOURCE),
    "KI": _entry("[K+].[I-]", LOCAL_MAPPING_SOURCE),
    "LiI": _entry("[Li+].[I-]", STANDARD_SOURCE),
    "NaI": _entry("[Na+].[I-]", LOCAL_MAPPING_SOURCE),
    "RbI": _entry("[Rb+].[I-]", LOCAL_MAPPING_SOURCE),
    "TBAI": _entry(
        "CCCC[N+](CCCC)(CCCC)CCCC.[I-]",
        STANDARD_SOURCE,
    ),
    "ZnI2": _entry("[Zn+2].[I-].[I-]", STANDARD_SOURCE),
    # Bases
    "Cs2CO3": _entry(
        "[Cs+].[Cs+].[O-]C(=O)[O-]",
        LOCAL_MAPPING_SOURCE,
    ),
    "CsOPiv": _entry(
        "[Cs+].CC(C)(C)C(=O)[O-]",
        LOCAL_MAPPING_SOURCE,
    ),
    "DABCO": _entry("C1CN2CCN1CC2", STANDARD_SOURCE),
    "DBU": _entry("C1CCC2=NCCCN2CC1", STANDARD_SOURCE),
    "DIPEA": _entry("CCN(C(C)C)C(C)C", STANDARD_SOURCE),
    "DMAN": _entry(
        "CN(C)c1cccc2c(N(C)C)cccc12",
        STANDARD_SOURCE,
        "1,8-Bis(dimethylamino)naphthalene (proton sponge).",
    ),
    "DMAP": _entry("CN(C)c1ccncc1", STANDARD_SOURCE),
    "Et3N": _entry("CCN(CC)CC", LOCAL_MAPPING_SOURCE),
    "K2CO3": _entry("[K+].[K+].[O-]C(=O)[O-]", LOCAL_MAPPING_SOURCE),
    "K2HPO4": _entry(
        "[K+].[K+].[O-]P(=O)([O-])O",
        STANDARD_SOURCE,
    ),
    "K3PO4": _entry(
        "[K+].[K+].[K+].[O-]P(=O)([O-])[O-]",
        LOCAL_MAPPING_SOURCE,
    ),
    "KOAc": _entry("[K+].CC(=O)[O-]", LOCAL_MAPPING_SOURCE),
    "KOH": _entry("[K+].[OH-]", LOCAL_MAPPING_SOURCE),
    "KOtBu": _entry("[K+].CC(C)(C)[O-]", LOCAL_MAPPING_SOURCE),
    "LiCO3": _entry(
        "[Li+].[Li+].[O-]C(=O)[O-]",
        "interpreted_proj_abbreviation",
        "Source label 'LiCO3' normalized to lithium carbonate (Li2CO3).",
    ),
    "LiOH": _entry("[Li+].[OH-]", STANDARD_SOURCE),
    "LiOtBu": _entry("[Li+].CC(C)(C)[O-]", STANDARD_SOURCE),
    "NMPy": _entry(
        "CN1CCCC1",
        "interpreted_proj_abbreviation",
        "Interpreted as N-methylpyrrolidine (a tertiary amine base), not "
        "N-methyl-2-pyrrolidone (NMP).",
    ),
    "NMeCy2": _entry(
        "CN(C1CCCCC1)C1CCCCC1",
        LOCAL_MAPPING_SOURCE,
    ),
    "NaHCO3": _entry(
        "[Na+].O=C([O-])O",
        STANDARD_SOURCE,
    ),
    "NaOtBu": _entry(
        "[Na+].CC(C)(C)[O-]",
        LOCAL_MAPPING_SOURCE,
    ),
    "PMP": _entry(
        "CN1C(C)(C)CCCC1(C)C",
        LOCAL_MAPPING_SOURCE,
        "1,2,2,6,6-Pentamethylpiperidine.",
    ),
    "TMG": _entry(
        "CN(C)C(=N)N(C)C",
        STANDARD_SOURCE,
        "1,1,3,3-Tetramethylguanidine.",
    ),
}

DISPLAY_NAME_OVERRIDES = {
    "LiCO3": "Li2CO3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert the two FD_wqp experimental CSV snapshots into "
            "ChemVD-ready training data."
        )
    )
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--base-registry",
        type=Path,
        default=DEFAULT_BASE_REGISTRY,
        help=(
            "Original ChemVD candidate registry used to create the expanded "
            "deployment/negative-sampling registry."
        ),
    )
    return parser.parse_args()


def canonicalize_smiles(smiles: str, label: str) -> str:
    normalized = str(smiles or "").strip()
    molecule = Chem.MolFromSmiles(normalized)
    if molecule is None:
        raise ValueError(f"Invalid SMILES for {label}: {normalized!r}")
    return Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True,
    )


def canonicalize_reaction_side(
    raw_smiles: str,
    label: str,
    *,
    sort_fragments: bool,
) -> str:
    fragments = [
        canonicalize_smiles(fragment, f"{label} fragment")
        for fragment in str(raw_smiles or "").split(".")
        if fragment.strip()
    ]
    if not fragments:
        raise ValueError(f"Empty {label} SMILES.")
    fragments = list(dict.fromkeys(fragments))
    if sort_fragments:
        fragments.sort()
    return ".".join(fragments)


def build_canonical_reaction() -> Tuple[str, str, str]:
    reactants = canonicalize_reaction_side(
        INPUT_REACTANTS_SMILES,
        "reactant",
        sort_fragments=True,
    )
    products = canonicalize_reaction_side(
        INPUT_PRODUCT_SMILES,
        "product",
        sort_fragments=True,
    )
    return f"{reactants}>>{products}", reactants, products


def parse_number(value: object) -> float | None:
    text = str(value or "").strip()
    if text.lower() in {"", "nothing", "none", "null", "nan", "n/a", "na", "-"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def normalize_percent(value: object, label: str) -> Tuple[float, float]:
    number = parse_number(value)
    if number is None:
        raise ValueError(f"Missing numeric value for {label}: {value!r}")
    if number < 0:
        raise ValueError(f"Negative value for {label}: {number}")
    if number > 1.0:
        if number > 100.0:
            raise ValueError(f"{label} exceeds 100: {number}")
        normalized = number / 100.0
    else:
        normalized = number
    return max(0.0, min(1.0, normalized)), number


def canonical_reagent_for_name(name: str) -> Dict[str, str]:
    if name not in REAGENT_STRUCTURES:
        raise KeyError(f"No SMILES mapping for reagent name: {name!r}")
    payload = REAGENT_STRUCTURES[name]
    canonical_smiles = canonicalize_smiles(payload["smiles"], name)
    return {
        "source_name": name,
        "display_name": DISPLAY_NAME_OVERRIDES.get(name, name),
        "canonical_smiles": canonical_smiles,
        "canonical_reagent_key": f"smiles::{canonical_smiles}",
        "mapping_source": payload["mapping_source"],
        "notes": payload["notes"],
    }


def load_source_rows(source_dir: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for source_name in SOURCE_FILES:
        path = source_dir / source_name
        if not path.is_file():
            raise FileNotFoundError(f"Source CSV not found: {path}")
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = [
            column
            for column in REQUIRED_SOURCE_COLUMNS
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")
        if frame["Entry"].duplicated().any():
            duplicates = frame.loc[
                frame["Entry"].duplicated(keep=False), "Entry"
            ].tolist()
            raise ValueError(
                f"{path} has duplicate Entry values: {sorted(set(duplicates))}"
            )
        frame = frame.copy()
        frame["source_file"] = source_name
        frame["source_row"] = range(2, len(frame) + 2)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_curated_rows(
    raw: pd.DataFrame,
    canonical_reaction: str,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, str]]]:
    used_names: set[str] = set()
    records: List[MutableMapping[str, object]] = []
    reagent_cache: Dict[str, Dict[str, str]] = {}

    for _, row in raw.iterrows():
        record: MutableMapping[str, object] = row.to_dict()
        yield_normalized, yield_percent = normalize_percent(
            row["Yield"],
            f"{row['source_file']}:{row['Entry']} Yield",
        )
        selectivity_normalized, selectivity_percent = normalize_percent(
            row["Selectivity"],
            f"{row['source_file']}:{row['Entry']} Selectivity",
        )
        record["reaction"] = canonical_reaction
        record["yield_normalized"] = round(yield_normalized, 6)
        record["yield_percent"] = yield_percent
        record["selectivity_normalized"] = round(selectivity_normalized, 6)
        record["selectivity_percent"] = selectivity_percent

        signature_parts: List[str] = []
        for source_column, category in SOURCE_COLUMN_TO_CHEMVD_CATEGORY.items():
            name = str(row[source_column] or "").strip()
            record[f"{source_column}_canonical_smiles"] = ""
            if category == "additive" and name == "Nothing":
                signature_parts.append(f"{category}=none")
                continue
            if not name:
                raise ValueError(
                    f"Empty {source_column} in "
                    f"{row['source_file']}:{row['Entry']}"
                )
            if name not in reagent_cache:
                reagent_cache[name] = canonical_reagent_for_name(name)
            reagent = reagent_cache[name]
            used_names.add(name)
            record[f"{source_column}_canonical_smiles"] = reagent[
                "canonical_smiles"
            ]
            signature_parts.append(
                f"{category}={reagent['canonical_reagent_key']}"
            )
        record["chemvd_condition_signature"] = "|".join(signature_parts)
        record["source_priority"] = (
            0 if row["source_file"] == NEWEST_SOURCE_FILE else 1
        )
        records.append(record)

    curated = pd.DataFrame(records)
    curated["chemvd_condition_signature"] = curated[
        "chemvd_condition_signature"
    ].astype(str)
    return curated, reagent_cache


def build_dedup_outputs(
    curated: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    all_condition_columns = [
        "Palladium_Source",
        "Chiral_Ligand",
        "Chiral_Ligand_Loading",
        "Solvent",
        "Temperature",
        "Additive",
        "Additive_Loading",
        "Base",
        "Base_Loading",
    ]
    no_base_loading_columns = [
        column for column in all_condition_columns if column != "Base_Loading"
    ]
    exact_condition_duplicates = int(
        curated.duplicated(all_condition_columns).sum()
    )
    unique_excluding_base_loading = int(
        curated[no_base_loading_columns].drop_duplicates().shape[0]
    )

    sorted_curated = curated.sort_values(
        by=[
            "yield_normalized",
            "selectivity_normalized",
            "source_priority",
            "source_row",
        ],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).copy()

    selected = sorted_curated.drop_duplicates(
        subset=["chemvd_condition_signature"],
        keep="first",
    ).copy()
    selected["selected_for_training"] = True

    selected_refs_by_signature: Dict[str, List[str]] = defaultdict(list)
    for row in curated.itertuples(index=False):
        selected_refs_by_signature[
            str(row.chemvd_condition_signature)
        ].append(f"{row.source_file}:{row.Entry}")

    selected["original_index"] = [
        f"fd_wqp__{entry}" for entry in selected["Entry"].astype(str)
    ]
    if selected["original_index"].duplicated().any():
        duplicates = selected.loc[
            selected["original_index"].duplicated(keep=False),
            ["original_index", "chemvd_condition_signature"],
        ]
        raise ValueError(
            "Selected rows produced non-unique original_index values:\n"
            f"{duplicates.to_string(index=False)}"
        )
    selected["all_source_refs"] = [
        ";".join(selected_refs_by_signature[str(signature)])
        for signature in selected["chemvd_condition_signature"]
    ]
    selected["n_source_rows"] = selected["chemvd_condition_signature"].map(
        selected_refs_by_signature
    ).map(len)

    selected_by_signature = selected.set_index(
        "chemvd_condition_signature"
    )[["original_index", "source_file", "Entry"]]
    curated_with_selection = curated.copy()
    curated_with_selection["selected_original_index"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["original_index"])
    curated_with_selection["selected_source_file"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["source_file"])
    curated_with_selection["selected_entry"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["Entry"])
    curated_with_selection["is_selected_representative"] = (
        curated_with_selection["source_file"]
        == curated_with_selection["selected_source_file"]
    ) & (
        curated_with_selection["Entry"]
        == curated_with_selection["selected_entry"]
    )
    curated_with_selection["all_source_refs"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(
        lambda signature: ";".join(
            selected_refs_by_signature[str(signature)]
        )
    )
    curated_with_selection["n_source_rows"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(
        lambda signature: len(selected_refs_by_signature[str(signature)])
    )

    selected_mask = curated_with_selection["is_selected_representative"]
    dropped = curated_with_selection.loc[~selected_mask].copy()
    dropped["dedup_reason"] = (
        "duplicate ChemVD condition signature; kept highest-yield "
        "representative"
    )

    report = {
        "source_rows": int(len(curated)),
        "source_rows_by_file": {
            str(file): int(count)
            for file, count in Counter(curated["source_file"]).items()
        },
        "exact_duplicate_condition_rows_including_base_loading": (
            exact_condition_duplicates
        ),
        "unique_conditions_excluding_base_loading": (
            unique_excluding_base_loading
        ),
        "chemvd_unique_condition_signatures": int(len(selected)),
        "removed_duplicate_rows": int(len(dropped)),
        "dedup_categories": list(SOURCE_COLUMN_TO_CHEMVD_CATEGORY.values()),
        "dedup_key": (
            "canonical reagent SMILES for catalyst, ligand, solvent, "
            "additive and base; additive 'Nothing' encoded as none"
        ),
        "representative_selection": (
            "highest normalized yield; ties: highest selectivity, newest "
            "source file, smallest source row"
        ),
        "metadata_only_columns": [
            "Temperature",
            "Chiral_Ligand_Loading",
            "Additive_Loading",
            "Base_Loading",
            "Selectivity",
        ],
    }
    return selected, dropped, report


def build_train_records(
    selected: pd.DataFrame,
    canonical_reaction: str,
    reagent_cache: Mapping[str, Dict[str, str]],
) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for row in selected.to_dict("records"):
        positive_reagents: Dict[str, List[Dict[str, str]]] = {}
        for source_column, category in SOURCE_COLUMN_TO_CHEMVD_CATEGORY.items():
            source_name = str(row[source_column]).strip()
            if category == "additive" and source_name == "Nothing":
                continue
            reagent = reagent_cache[source_name]
            entity = {
                "iupac": reagent["display_name"],
                "smiles": reagent["canonical_smiles"],
            }
            if reagent["display_name"] != source_name:
                entity["source_name"] = source_name
            positive_reagents.setdefault(category, []).append(entity)

        metadata = {
            "source_file": row["source_file"],
            "source_entry": row["Entry"],
            "all_source_refs": row["all_source_refs"].split(";"),
            "n_source_rows": int(row["n_source_rows"]),
            "temperature_c": parse_number(row["Temperature"]),
            "selectivity_percent": float(row["selectivity_percent"]),
            "selectivity_normalized": float(row["selectivity_normalized"]),
            "chiral_ligand_loading_mol_percent": parse_number(
                row["Chiral_Ligand_Loading"]
            ),
            "additive_loading_equiv": parse_number(row["Additive_Loading"]),
            "base_loading_equiv": parse_number(row["Base_Loading"]),
            "source_conditions": {
                "Palladium_Source": row["Palladium_Source"],
                "Chiral_Ligand": row["Chiral_Ligand"],
                "Solvent": row["Solvent"],
                "Temperature": row["Temperature"],
                "Additive": row["Additive"],
                "Additive_Loading": row["Additive_Loading"],
                "Base": row["Base"],
                "Base_Loading": row["Base_Loading"],
            },
            "input_reactants_smiles": INPUT_REACTANTS_SMILES,
            "input_product_smiles": INPUT_PRODUCT_SMILES,
        }
        records.append(
            {
                "reaction": canonical_reaction,
                "yield": float(row["yield_normalized"]),
                "positive_reagents_by_category": positive_reagents,
                "original_index": row["original_index"],
                "metadata": metadata,
            }
        )
    return records


def build_candidate_registry(
    selected_records: Sequence[Mapping[str, object]],
    reagent_cache: Mapping[str, Dict[str, str]],
) -> pd.DataFrame:
    identity_rows: Dict[Tuple[str, str], Dict[str, object]] = {}
    positive_counts: Counter[Tuple[str, str]] = Counter()

    for sample in selected_records:
        seen_in_sample: set[Tuple[str, str]] = set()
        positives = sample["positive_reagents_by_category"]
        assert isinstance(positives, Mapping)
        for category, entities in positives.items():
            assert isinstance(entities, list)
            for entity in entities:
                assert isinstance(entity, Mapping)
                canonical_smiles = str(entity["smiles"])
                canonical_key = f"smiles::{canonical_smiles}"
                identity = (str(category), canonical_key)
                source_name = str(entity.get("source_name", entity["iupac"]))
                reagent = reagent_cache.get(
                    source_name,
                    reagent_cache.get(str(entity["iupac"]), {}),
                )
                if identity not in identity_rows:
                    identity_rows[identity] = {
                        "candidate_id": "fdwqp_"
                        + hashlib.sha1(
                            f"{identity[0]}|{identity[1]}".encode("utf-8")
                        ).hexdigest()[:12],
                        "canonical_reagent_key": canonical_key,
                        "canonical_smiles": canonical_smiles,
                        "preferred_name": str(entity["iupac"]),
                        "category": str(category),
                        "source_names": set(),
                        "mapping_notes": set(),
                    }
                identity_rows[identity]["source_names"].add(source_name)
                if reagent.get("notes"):
                    identity_rows[identity]["mapping_notes"].add(
                        str(reagent["notes"])
                    )
                seen_in_sample.add(identity)
        for identity in seen_in_sample:
            positive_counts[identity] += 1

    rows: List[Dict[str, object]] = []
    for identity in sorted(identity_rows):
        payload = identity_rows[identity]
        rows.append(
            {
                "candidate_id": payload["candidate_id"],
                "canonical_reagent_key": payload[
                    "canonical_reagent_key"
                ],
                "canonical_smiles": payload["canonical_smiles"],
                "preferred_name": payload["preferred_name"],
                "category": payload["category"],
                "train_positive_count": int(positive_counts[identity]),
                "seen_status": "seen",
                "appeared_as_positive": True,
                "appeared_as_negative": False,
                "source_splits": ["fd_wqp"],
                "source_names": ";".join(sorted(payload["source_names"])),
                "mapping_notes": " | ".join(
                    sorted(payload["mapping_notes"])
                ),
            }
        )
    registry = pd.DataFrame(rows)
    if registry["candidate_id"].duplicated().any():
        raise ValueError("Generated duplicate candidate_id values.")
    if registry.duplicated(
        ["category", "canonical_reagent_key"]
    ).any():
        raise ValueError("Generated duplicate category/reagent identities.")
    return registry


def merge_with_base_registry(
    base_path: Path,
    task_registry: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    if not base_path.is_file():
        raise FileNotFoundError(
            f"Original ChemVD candidate registry not found: {base_path}"
        )
    base = pd.read_parquet(base_path)
    required = {
        "candidate_id",
        "canonical_reagent_key",
        "canonical_smiles",
        "preferred_name",
        "category",
    }
    missing = sorted(required - set(base.columns))
    if missing:
        raise ValueError(
            f"Base registry is missing required columns: {missing}"
        )

    base = base.copy()
    # Preserve the original registry rows and SMILES verbatim. Canonicalize
    # only for identity comparison so existing candidate identities remain
    # stable.
    base["canonicalize_for_key"] = [
        canonicalize_smiles(str(smiles), f"base candidate {candidate_id}")
        for candidate_id, smiles in zip(
            base["candidate_id"], base["canonical_smiles"]
        )
    ]
    base["source_registry"] = "original"
    base_keys = set(
        zip(
            base["category"].astype(str).str.strip(),
            "smiles::" + base["canonicalize_for_key"],
        )
    )

    task = task_registry.copy()
    task["source_registry"] = "fd_wqp"
    is_novel = [
        (str(category).strip(), str(key))
        not in base_keys
        for category, key in zip(
            task["category"],
            task["canonical_reagent_key"],
        )
    ]
    novel = task.loc[is_novel].copy()

    base_out = base.drop(columns=["canonicalize_for_key"])
    merged = pd.concat([base_out, novel], ignore_index=True)
    duplicate_identity = merged.duplicated(
        ["category", "canonical_reagent_key"],
        keep="first",
    )
    duplicate_id = merged["candidate_id"].duplicated(keep="first")
    if duplicate_identity.any() or duplicate_id.any():
        raise ValueError(
            "Merged registry contains duplicate identities or candidate IDs: "
            f"identity={int(duplicate_identity.sum())}, "
            f"id={int(duplicate_id.sum())}"
        )

    manifest = {
        "base_registry": str(base_path),
        "source_registry": "fd_wqp",
        "original_rows": int(len(base)),
        "task_rows": int(len(task)),
        "exact_overlap_rows": int(len(task) - len(novel)),
        "novel_task_rows": int(len(novel)),
        "expanded_rows": int(len(merged)),
        "dedup_key": ["category", "canonical_reagent_key"],
    }
    return merged, manifest


def write_csv_utf8_sig(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_review_outputs(
    review_dir: Path,
    curated_with_selection: pd.DataFrame,
    selected: pd.DataFrame,
    dropped: pd.DataFrame,
    dedup_report: Mapping[str, object],
) -> None:
    review_dir.mkdir(parents=True, exist_ok=True)
    write_csv_utf8_sig(
        curated_with_selection,
        review_dir / "condition_trials_all_sources.csv",
    )
    write_csv_utf8_sig(
        selected,
        review_dir / "condition_trials_chemvd_dedup.csv",
    )
    write_csv_utf8_sig(
        dropped,
        review_dir / "deduplicated_rows.csv",
    )
    (review_dir / "dedup_report.json").write_text(
        json.dumps(dedup_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_reagent_mapping(
    output_dir: Path,
    reagent_cache: Mapping[str, Dict[str, str]],
    selected: pd.DataFrame,
) -> pd.DataFrame:
    used_names = set()
    for source_column, category in SOURCE_COLUMN_TO_CHEMVD_CATEGORY.items():
        for name in selected[source_column].astype(str).str.strip().unique():
            if category == "additive" and name == "Nothing":
                continue
            used_names.add(name)

    rows: List[Dict[str, str]] = []
    name_to_source_column = {}
    for source_column, category in SOURCE_COLUMN_TO_CHEMVD_CATEGORY.items():
        for name in selected[source_column].astype(str).str.strip().unique():
            if category == "additive" and name == "Nothing":
                continue
            name_to_source_column.setdefault(name, source_column)

    for name in sorted(used_names):
        payload = reagent_cache[name]
        source_column = name_to_source_column[name]
        rows.append(
            {
                "source_column": source_column,
                "chemvd_category": SOURCE_COLUMN_TO_CHEMVD_CATEGORY[
                    source_column
                ],
                "source_name": name,
                "canonical_name": payload["display_name"],
                "canonical_smiles": payload["canonical_smiles"],
                "canonical_reagent_key": payload[
                    "canonical_reagent_key"
                ],
                "mapping_source": payload["mapping_source"],
                "notes": payload["notes"],
            }
        )
    frame = pd.DataFrame(rows)
    write_csv_utf8_sig(
        frame,
        output_dir / "reagent_name_to_smiles.csv",
    )
    return frame


def write_readme(
    data_root: Path,
    manifest: Mapping[str, object],
    reagent_mapping: pd.DataFrame,
) -> None:
    dedup = manifest["dedup"]
    assert isinstance(dedup, Mapping)
    expanded = manifest.get("expanded_registry")
    expanded_text = "未生成"
    if isinstance(expanded, Mapping):
        expanded_text = (
            f"{expanded['expanded_rows']} 条 "
            f"（原始 {expanded['original_rows']} + 新增 "
            f"{expanded['novel_task_rows']}）"
        )

    interpreted = reagent_mapping[
        reagent_mapping["mapping_source"].isin(
            {
                "interpreted_proj_abbreviation",
                "confirmed_user_abbreviation",
            }
        )
    ]
    interpreted_lines = [
        f"- `{row.source_name}` -> `{row.canonical_name}`: {row.notes}"
        for row in interpreted.itertuples(index=False)
    ]
    lines = [
        "# FD_wqp 反应条件训练数据",
        "",
        "本目录由 `scripts/prepare_fd_wqp_training_data.py` 生成。",
        "",
        "## 目录",
        "",
        "- `source/`：移动到此处的两个原始 CSV 快照，不修改内容。",
        "- `review/`：带来源、规范化 SMILES、去重组和去重报告的人工审核表。",
        "- `chemvd/train_ready.jsonl`：可直接供 ChemVD 训练加载的记录。",
        "- `chemvd/candidate_registry.parquet`：本任务候选库。",
        "- `chemvd/candidate_registry_expanded.parquet`：与原 ChemVD 候选库合并后的部署/负采样候选库。",
        "",
        "## 数量",
        "",
        f"- 原始条件行：{dedup['source_rows']}",
        f"- ChemVD 条件签名去重后：{dedup['chemvd_unique_condition_signatures']}",
        f"- 丢弃重复行：{dedup['removed_duplicate_rows']}",
        f"- 本任务候选数：{manifest['candidate_registry_rows']}",
        f"- 合并候选库：{expanded_text}",
        "",
        "## 去重口径",
        "",
        "ChemVD 当前模型只消费五类条件实体的身份：`catalyst`、`ligand`、"
        "`solvent`、`additive`、`base`，不消费温度或载量。因此训练集按这五类条件的"
        "规范化 SMILES 签名去重；同一签名内优先保留产率最高的一条，产率相同再按"
        "选择性、较新来源文件排序。温度、载量、选择性和全部来源引用保存在 JSONL 的"
        "`metadata` 及 `review/` 表中。",
        "",
        "## 反应 SMILES",
        "",
        f"- 原料输入：`{manifest['input_smiles']['reactants']}`",
        f"- 产物输入：`{manifest['input_smiles']['product']}`",
        f"- 规范化反应：`{manifest['canonical_reaction']}`",
        "",
        "## 缩写解释",
        "",
        *interpreted_lines,
        "",
        "金属络合物采用项目既有的简化断片表示，适合作为 Morgan 指纹输入。"
        "`[Pd-G3]2` 已确认指第三代 Buchwald 预催化剂，本数据以 G3 "
        "palladacycle 二聚体表示，手性配体在 ligand 字段中单独记录。",
        "",
    ]
    (data_root / "README.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    review_dir = args.review_dir.resolve()
    output_dir = args.output_dir.resolve()
    data_root = args.data_root.resolve()
    base_registry_path = args.base_registry.resolve()

    canonical_reaction, _, _ = build_canonical_reaction()
    raw = load_source_rows(source_dir)
    curated, reagent_cache = build_curated_rows(raw, canonical_reaction)
    selected, dropped, dedup_report = build_dedup_outputs(curated)

    # Reconstruct the all-sources table with the selection columns used by
    # the review output.
    selected_by_signature = selected.set_index(
        "chemvd_condition_signature"
    )[["original_index", "source_file", "Entry"]]
    curated_with_selection = curated.copy()
    curated_with_selection["selected_original_index"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["original_index"])
    curated_with_selection["selected_source_file"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["source_file"])
    curated_with_selection["selected_entry"] = curated_with_selection[
        "chemvd_condition_signature"
    ].map(selected_by_signature["Entry"])
    curated_with_selection["is_selected_representative"] = (
        curated_with_selection["source_file"]
        == curated_with_selection["selected_source_file"]
    ) & (
        curated_with_selection["Entry"]
        == curated_with_selection["selected_entry"]
    )

    train_records = build_train_records(
        selected,
        canonical_reaction,
        reagent_cache,
    )
    registry = build_candidate_registry(train_records, reagent_cache)

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "train_ready.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for record in train_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    registry_csv = output_dir / "candidate_registry.csv"
    registry_parquet = output_dir / "candidate_registry.parquet"
    registry.to_csv(registry_csv, index=False, encoding="utf-8-sig")
    registry.to_parquet(registry_parquet, index=False)

    merged_registry, expanded_manifest = merge_with_base_registry(
        base_registry_path,
        registry,
    )
    expanded_csv = output_dir / "candidate_registry_expanded.csv"
    expanded_parquet = output_dir / "candidate_registry_expanded.parquet"
    merged_registry.to_csv(expanded_csv, index=False, encoding="utf-8-sig")
    merged_registry.to_parquet(expanded_parquet, index=False)
    expanded_manifest.update(
        {
            "parquet": str(expanded_parquet),
            "csv": str(expanded_csv),
        }
    )
    (output_dir / "candidate_registry_expanded_manifest.json").write_text(
        json.dumps(expanded_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    write_review_outputs(
        review_dir,
        curated_with_selection,
        selected,
        dropped,
        dedup_report,
    )
    reagent_mapping = write_reagent_mapping(
        output_dir,
        reagent_cache,
        selected,
    )

    manifest = {
        "dataset": "FD_wqp",
        "chemvd_category_mapping": SOURCE_COLUMN_TO_CHEMVD_CATEGORY,
        "input_smiles": {
            "reactants": INPUT_REACTANTS_SMILES,
            "product": INPUT_PRODUCT_SMILES,
        },
        "canonical_reaction": canonical_reaction,
        "source_files": [
            str((source_dir / name).resolve()) for name in SOURCE_FILES
        ],
        "training_records": len(train_records),
        "unique_reactions": len({record["reaction"] for record in train_records}),
        "candidate_registry_rows": int(len(registry)),
        "candidate_categories": {
            str(category): int(count)
            for category, count in Counter(registry["category"]).items()
        },
        "dedup": dedup_report,
        "expanded_registry": expanded_manifest,
        "train_jsonl": str(jsonl_path),
        "candidate_registry": str(registry_parquet),
        "candidate_registry_csv": str(registry_csv),
        "candidate_registry_expanded": str(expanded_parquet),
        "candidate_registry_expanded_csv": str(expanded_csv),
        "reagent_mapping": str(
            output_dir / "reagent_name_to_smiles.csv"
        ),
        "review_dir": str(review_dir),
        "validation": {
            "all_reaction_components_valid": True,
            "all_reagents_mapped": True,
            "duplicate_original_index": False,
            "duplicate_candidate_identity": False,
            "duplicate_candidate_id": False,
        },
        "interpreted_abbreviations": reagent_mapping.loc[
            reagent_mapping["mapping_source"]
            == "interpreted_proj_abbreviation",
            ["source_name", "canonical_name", "notes"],
        ].to_dict("records"),
        "confirmed_abbreviations": reagent_mapping.loc[
            reagent_mapping["mapping_source"]
            == "confirmed_user_abbreviation",
            ["source_name", "canonical_name", "notes"],
        ].to_dict("records"),
    }
    (output_dir / "conversion_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_readme(data_root, manifest, reagent_mapping)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
