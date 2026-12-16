"""Mutation application, single-point scanning, cohort split, case setup, and disruption."""

from collections import Counter
from collections.abc import Callable, Mapping
import hashlib
import json
import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

from src.config import CASE_SEED, EDIT_BUDGETS, SEED, SPLIT_SEED, VALID_BASES, VALID_PAIRS
from src.dataset_processing import KNOWN_REGION_LABELS
from src.structure_analysis import (
    _validate_pairs,
    _validate_sequence,
    compare_pairs,
    fold_mfe,
    parse_pairs,
)

ALLOWED_ORDERED_PAIRS = ("AU", "UA", "CG", "GC", "GU", "UG")

MUTATION_SCAN_COLUMNS = [
    "rna_id",
    "position",
    "ref_base",
    "alt_base",
    "paired_in_mfe",
    "region_label",
    "mutated_structure",
    "mutated_mfe",
    "distance",
    "f1",
    "delta_mfe",
    "fold_status",
    "error",
]

RECOVERY_CASE_COLUMNS = [
    "case_id",
    "rna_id",
    "split",
    "target_kind",
    "reference_sequence",
    "target_structure",
    "initiating_position",
    "ref_base",
    "alt_base",
    "modified_sequence",
    "protected_positions",
    "paired_in_mfe",
    "initial_structure",
    "initial_distance",
    "initial_f1",
    "initial_mfe",
    "setup_status",
]


def _is_integral(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, (bool, np.bool_))


def length_bin_label(length: int) -> str:
    """Map supported RNA length (30-120) to its stratification bin."""
    if 30 <= length <= 60:
        return "30-60"
    if 61 <= length <= 90:
        return "61-90"
    if 91 <= length <= 120:
        return "91-120"
    raise ValueError(f"Sequence length {length} outside supported range 30-120")


def apply_mutations(sequence: str, substitutions: list[tuple[int, str]] | tuple[tuple[int, str], ...]) -> str:
    """Apply validated zero-based point substitutions without modifying original bases in place."""
    _validate_sequence(sequence)
    if not isinstance(substitutions, (list, tuple)):
        raise ValueError("substitutions must be a list or tuple of (position, base) pairs")

    seq_chars = list(sequence)
    seen_positions: set[int] = set()
    validated_edits: list[tuple[int, str]] = []

    for item in substitutions:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("each substitution must be a (position, base) pair")
        pos, alt = item
        if not _is_integral(pos):
            raise ValueError(f"substitution position must be an integer, got {pos!r}")
        pos_int = int(pos)
        if not (0 <= pos_int < len(sequence)):
            raise ValueError(f"substitution position {pos_int} out of range [0, {len(sequence) - 1}]")
        if pos_int in seen_positions:
            raise ValueError(f"repeated substitution position {pos_int}")
        if not isinstance(alt, str) or len(alt) != 1 or alt not in VALID_BASES:
            raise ValueError(f"invalid replacement base {alt!r}")
        if alt == sequence[pos_int]:
            raise ValueError(f"unchanged base {alt} at position {pos_int}")
        seen_positions.add(pos_int)
        validated_edits.append((pos_int, alt))

    for pos_int, alt in validated_edits:
        seq_chars[pos_int] = alt
    return "".join(seq_chars)


def _is_finite_real(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _is_integral_real(value: Any) -> bool:
    if not _is_finite_real(value):
        return False
    if isinstance(value, numbers.Integral):
        return True
    return float(value).is_integer()


def _normalize_optional(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
        return None
    return value


def _validate_fold_result(sequence: str, structure: Any, energy: Any) -> tuple[set[tuple[int, int]], float]:
    if not isinstance(structure, str) or len(structure) != len(sequence):
        raise ValueError("folded structure length mismatch")
    pairs = parse_pairs(structure)
    _validate_pairs(sequence, pairs)
    if not _is_finite_real(energy):
        raise ValueError("folded energy is not a finite real number")
    return pairs, float(energy)


def _validate_fold_payload(sequence: str, payload: Any) -> tuple[str, set[tuple[int, int]], float]:
    """Validate folder return mapping ('structure', 'mfe') and compatibility."""
    if not isinstance(payload, Mapping):
        raise ValueError("folder output must be a mapping with 'structure' and 'mfe'")
    if "structure" not in payload or "mfe" not in payload:
        raise ValueError("folder output must contain 'structure' and 'mfe'")
    structure = payload["structure"]
    pairs, mfe = _validate_fold_result(sequence, structure, payload["mfe"])
    return structure, pairs, mfe


class _FoldFailure(ValueError):
    """Raised when calling a folder or validating its returned payload fails."""


def _fold_checked(
    sequence: str,
    folder: Callable[[str], Any],
) -> tuple[str, set[tuple[int, int]], float]:
    """Call folder(sequence) and validate its returned fold payload."""
    try:
        payload = folder(sequence)
    except Exception as exc:
        raise _FoldFailure(str(exc) or type(exc).__name__) from exc
    try:
        return _validate_fold_payload(sequence, payload)
    except ValueError as exc:
        raise _FoldFailure(str(exc) or "invalid fold payload") from exc


def scan_mutations(
    sequence: str,
    rna_id: str | None = None,
    reference_structure: str | None = None,
    reference_energy: float | None = None,
    structural_annotation: str | None = None,
    folder=None,
) -> list[dict[str, Any]]:
    """Fold all 3*L single-base substitutions of a valid RNA and compare to its reference MFE."""
    _validate_sequence(sequence)
    fold_fn = fold_mfe if folder is None else folder

    if reference_structure is not None or reference_energy is not None:
        if reference_structure is None or reference_energy is None:
            raise ValueError("both reference_structure and reference_energy must be provided together")
        ref_pairs, ref_mfe = _validate_fold_result(sequence, reference_structure, reference_energy)
    else:
        ref_res = fold_fn(sequence)
        _, ref_pairs, ref_mfe = _validate_fold_payload(sequence, ref_res)

    paired_sites = {i for i, _ in ref_pairs} | {j for _, j in ref_pairs}
    use_sa = isinstance(structural_annotation, str) and len(structural_annotation) == len(sequence)

    rows: list[dict[str, Any]] = []
    for pos, ref_base in enumerate(sequence):
        region_label = (
            structural_annotation[pos]
            if use_sa and structural_annotation[pos] in KNOWN_REGION_LABELS
            else "unknown"
        )
        paired = pos in paired_sites
        for alt_base in ("A", "C", "G", "U"):
            if alt_base == ref_base:
                continue
            mutant_seq = apply_mutations(sequence, [(pos, alt_base)])
            try:
                mut_ss, mut_pairs, mut_mfe = _fold_checked(mutant_seq, fold_fn)
            except _FoldFailure as exc:
                rows.append(
                    {
                        "rna_id": rna_id,
                        "position": pos + 1,
                        "ref_base": ref_base,
                        "alt_base": alt_base,
                        "paired_in_mfe": paired,
                        "region_label": region_label,
                        "mutated_structure": None,
                        "mutated_mfe": None,
                        "distance": None,
                        "f1": None,
                        "delta_mfe": None,
                        "fold_status": "error",
                        "error": str(exc) or type(exc).__name__,
                    }
                )
                continue

            cmp_res = compare_pairs(ref_pairs, mut_pairs)
            rows.append(
                {
                    "rna_id": rna_id,
                    "position": pos + 1,
                    "ref_base": ref_base,
                    "alt_base": alt_base,
                    "paired_in_mfe": paired,
                    "region_label": region_label,
                    "mutated_structure": mut_ss,
                    "mutated_mfe": mut_mfe,
                    "distance": int(cmp_res["distance"]),
                    "f1": float(cmp_res["f1"]),
                    "delta_mfe": float(mut_mfe - ref_mfe),
                    "fold_status": "ok",
                    "error": None,
                }
            )
    return rows


def validate_scan_rows(
    scan_rows: list[dict[str, Any]] | pd.DataFrame,
    sequence: str,
    reference_structure: str,
    *,
    rna_id: str | None = None,
    structural_annotation: str | None = None,
    reference_energy: float | None = None,
    require_reference_energy: bool = False,
) -> list[dict[str, Any]]:
    """Validate completeness, keys, labels, structures, delta_mfe, and metrics for one RNA's 3L scan."""
    _validate_sequence(sequence)
    if not isinstance(reference_structure, str) or len(reference_structure) != len(sequence):
        raise ValueError("reference_structure length mismatch")
    ref_pairs = parse_pairs(reference_structure)
    _validate_pairs(sequence, ref_pairs)
    ref_mfe_float: float | None = None
    if require_reference_energy and reference_energy is None:
        raise ValueError("reference_energy is required for scan validation")
    if reference_energy is not None:
        if not _is_finite_real(reference_energy):
            raise ValueError(f"reference_energy must be a finite real number, got {reference_energy!r}")
        ref_mfe_float = float(reference_energy)
    paired_sites = {i for i, _ in ref_pairs} | {j for _, j in ref_pairs}
    use_sa = isinstance(structural_annotation, str) and len(structural_annotation) == len(sequence)

    if isinstance(scan_rows, pd.DataFrame):
        missing_cols = set(MUTATION_SCAN_COLUMNS) - set(scan_rows.columns)
        if missing_cols:
            raise ValueError(f"Scan rows missing columns: {sorted(missing_cols)}")
        rows = scan_rows.to_dict(orient="records")
    else:
        rows = list(scan_rows)

    seq_len = len(sequence)
    if len(rows) != 3 * seq_len:
        raise ValueError(f"Expected {3 * seq_len} scan rows for {rna_id}, got {len(rows)}")

    expected_keys = {
        (rna_id, pos0 + 1, alt)
        for pos0, ref in enumerate(sequence)
        for alt in ("A", "C", "G", "U")
        if alt != ref
    }
    seen_keys: set[tuple[str | None, int, str]] = set()
    normalized_rows: list[dict[str, Any]] = []

    for row in rows:
        missing_keys = set(MUTATION_SCAN_COLUMNS) - set(row.keys())
        if missing_keys:
            raise ValueError(f"Scan row missing fields: {sorted(missing_keys)}")

        row_id = _normalize_optional(row["rna_id"])
        if row_id != rna_id:
            raise ValueError(f"Unexpected rna_id {row_id!r}, expected {rna_id!r}")

        pos_raw = row["position"]
        if not _is_integral(pos_raw):
            raise ValueError(f"Invalid scan position {pos_raw!r}")
        pos = int(pos_raw)
        if not (1 <= pos <= seq_len):
            raise ValueError(f"Scan position {pos} out of range [1, {seq_len}]")

        expected_ref = sequence[pos - 1]
        if row["ref_base"] != expected_ref:
            raise ValueError(f"Invalid ref_base {row['ref_base']!r} at pos {pos}, expected {expected_ref!r}")
        alt = row["alt_base"]
        if not isinstance(alt, str) or len(alt) != 1 or alt not in VALID_BASES or alt == expected_ref:
            raise ValueError(f"Invalid alt_base {alt!r} at pos {pos}")

        key = (row_id, pos, alt)
        if key in seen_keys:
            raise ValueError(f"Duplicate scan key {key}")
        seen_keys.add(key)

        paired = row["paired_in_mfe"]
        if not isinstance(paired, (bool, np.bool_)) or bool(paired) != ((pos - 1) in paired_sites):
            raise ValueError(f"Invalid paired_in_mfe at pos {pos}")

        expected_label = (
            structural_annotation[pos - 1]
            if use_sa and structural_annotation[pos - 1] in KNOWN_REGION_LABELS
            else "unknown"
        )
        if row["region_label"] != expected_label:
            raise ValueError(f"Invalid region_label {row['region_label']!r} at pos {pos}")

        status = row["fold_status"]
        mut_ss = _normalize_optional(row["mutated_structure"])
        mut_mfe = _normalize_optional(row["mutated_mfe"])
        dist = _normalize_optional(row["distance"])
        f1_val = _normalize_optional(row["f1"])
        delta_val = _normalize_optional(row["delta_mfe"])
        err_val = _normalize_optional(row["error"])

        if status == "ok":
            if err_val is not None:
                raise ValueError(f"Successful scan row has non-null error at {key}")
            mutant_seq = apply_mutations(sequence, [(pos - 1, alt)])
            mut_pairs, mut_mfe_float = _validate_fold_result(mutant_seq, mut_ss, mut_mfe)
            if not _is_finite_real(delta_val):
                raise ValueError(f"Non-finite delta_mfe {delta_val!r} at {key}")
            if ref_mfe_float is not None:
                expected_delta = mut_mfe_float - ref_mfe_float
                if abs(float(delta_val) - expected_delta) > 1e-12:
                    raise ValueError(
                        f"delta_mfe mismatch at {key}: got {delta_val!r}, expected {expected_delta!r}"
                    )
            cmp_res = compare_pairs(ref_pairs, mut_pairs)
            if not _is_integral_real(dist) or int(float(dist)) != cmp_res["distance"]:
                raise ValueError(f"Invalid distance {dist!r} at {key}")
            if not _is_finite_real(f1_val) or abs(float(f1_val) - cmp_res["f1"]) > 1e-12:
                raise ValueError(f"Invalid f1 {f1_val!r} at {key}")
        elif status == "error":
            if not isinstance(err_val, str) or not err_val.strip():
                raise ValueError(f"Failed scan row missing error reason at {key}")
            if any(v is not None for v in (mut_ss, mut_mfe, dist, f1_val, delta_val)):
                raise ValueError(f"Failed scan row has non-null measurements at {key}")
        else:
            raise ValueError(f"Unsupported fold_status {status!r} at {key}")

        normalized_rows.append(dict(row))

    if seen_keys != expected_keys:
        raise ValueError(f"Scan key mismatch for {rna_id}: missing={len(expected_keys - seen_keys)}")
    return normalized_rows


def summarize_scan(
    scan_rows: list[dict[str, Any]] | pd.DataFrame,
    length: int | None = None,
    *,
    sequence: str | None = None,
    reference_structure: str | None = None,
    rna_id: str | None = None,
    structural_annotation: str | None = None,
    reference_energy: float | None = None,
    require_reference_energy: bool = False,
) -> dict[str, Any]:
    """Summarize per-RNA mutation scan outcomes over explicit valid and failed rows."""
    if sequence is not None and reference_structure is not None:
        rows = validate_scan_rows(
            scan_rows,
            sequence,
            reference_structure,
            rna_id=rna_id,
            structural_annotation=structural_annotation,
            reference_energy=reference_energy,
            require_reference_energy=require_reference_energy,
        )
        seq_len = len(sequence)
        expected = 3 * seq_len
    else:
        rows = scan_rows.to_dict(orient="records") if isinstance(scan_rows, pd.DataFrame) else list(scan_rows)
        seq_len = length if length is not None else (len(rows) // 3 if rows else 0)
        expected = 3 * seq_len if length is not None else len(rows)
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} scan rows, got {len(rows)}")
        if rows and "position" in rows[0] and "alt_base" in rows[0]:
            keys = {(_normalize_optional(r.get("rna_id")), int(r["position"]), r["alt_base"]) for r in rows}
            if len(keys) != len(rows):
                raise ValueError("Duplicate scan keys detected")

    ok_rows = []
    n_failed = 0
    for r in rows:
        status = r.get("fold_status")
        if status == "ok":
            ok_rows.append(r)
        elif status == "error":
            n_failed += 1
        else:
            raise ValueError(f"Unsupported fold_status {status!r}")

    n_success = len(ok_rows)
    if n_success == 0 or seq_len <= 0:
        return {
            "expected_attempts": expected,
            "n_success": 0,
            "n_failed": n_failed,
            "n_disruptive": 0,
            "fraction_disruptive": None,
            "mean_norm_distance": None,
            "median_norm_distance": None,
        }

    n_disruptive = sum(1 for r in ok_rows if int(r["distance"]) > 0)
    norm_distances = [float(r["distance"]) / seq_len for r in ok_rows]
    return {
        "expected_attempts": expected,
        "n_success": n_success,
        "n_failed": n_failed,
        "n_disruptive": n_disruptive,
        "fraction_disruptive": float(n_disruptive / n_success),
        "mean_norm_distance": float(np.mean(norm_distances)),
        "median_norm_distance": float(np.median(norm_distances)),
    }


def validate_and_join_profiles(records: pd.DataFrame, profiles: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join curated records and reference profiles one-to-one and classify recovery eligibility."""
    req_rec = {"rna_id", "sequence", "annotated_structure"}
    req_prof = {
        "rna_id",
        "reference_mfe_structure",
        "reference_mfe_energy",
        "annotated_distance",
        "annotated_f1",
        "fold_status",
        "error",
    }
    if req_rec - set(records.columns):
        raise ValueError(f"Curated records missing columns: {sorted(req_rec - set(records.columns))}")
    if req_prof - set(profiles.columns):
        raise ValueError(f"Profiles missing columns: {sorted(req_prof - set(profiles.columns))}")
    if records.empty or profiles.empty:
        raise ValueError("Records and profiles must be non-empty")
    if any(not isinstance(r, str) or not r.strip() for r in records["rna_id"]) or not records["rna_id"].is_unique:
        raise ValueError("Curated records have missing, blank, or duplicate rna_id")
    if any(not isinstance(r, str) or not r.strip() for r in profiles["rna_id"]) or not profiles["rna_id"].is_unique:
        raise ValueError("Profiles have missing, blank, or duplicate rna_id")
    if not records["sequence"].is_unique:
        raise ValueError("Curated records contain duplicate sequences")

    rec_ids = set(records["rna_id"])
    prof_ids = set(profiles["rna_id"])
    if rec_ids != prof_ids:
        raise ValueError(
            f"RNA ID mismatch between records and profiles: missing_in_profiles={len(rec_ids - prof_ids)}, "
            f"extra_in_profiles={len(prof_ids - rec_ids)}"
        )

    joined = records.merge(profiles, on="rna_id", how="inner", validate="one_to_one")
    joined = joined.sort_values("rna_id").reset_index(drop=True)

    seq_hashes: set[str] = set()
    eligible_flags: list[bool] = []
    exclusions: Counter[str] = Counter()

    for _, row in joined.iterrows():
        seq = row["sequence"]
        ann_ss = row["annotated_structure"]
        _validate_sequence(seq)
        if not isinstance(ann_ss, str) or len(ann_ss) != len(seq):
            raise ValueError(f"Annotated structure length mismatch for {row['rna_id']}")
        ann_pairs = parse_pairs(ann_ss)
        if not ann_pairs:
            raise ValueError(f"All-dot annotated structure for {row['rna_id']}")
        _validate_pairs(seq, ann_pairs)

        seq_hash = hashlib.sha256(seq.encode("ascii")).hexdigest()
        if seq_hash in seq_hashes:
            raise ValueError("Duplicate sequence SHA-256 in curated records")
        seq_hashes.add(seq_hash)

        status = row["fold_status"]
        if status == "ok":
            if not pd.isna(row["error"]):
                raise ValueError(f"Successful profile has non-null error for {row['rna_id']}")
            pred_ss = row["reference_mfe_structure"]
            pred_pairs, _ = _validate_fold_result(seq, pred_ss, row["reference_mfe_energy"])
            cmp_res = compare_pairs(ann_pairs, pred_pairs)
            dist_val = row["annotated_distance"]
            if not _is_integral_real(dist_val) or int(float(dist_val)) != cmp_res["distance"]:
                raise ValueError(f"annotated_distance invalid or mismatch for {row['rna_id']}")
            f1_val = row["annotated_f1"]
            if not _is_finite_real(f1_val) or not (0.0 <= float(f1_val) <= 1.0) or abs(float(f1_val) - cmp_res["f1"]) > 1e-12:
                raise ValueError(f"annotated_f1 invalid or mismatch for {row['rna_id']}")

            paired_sites = {i for i, _ in pred_pairs} | {j for _, j in pred_pairs}
            if not pred_pairs:
                exclusions["all_dot_reference_mfe"] += 1
                eligible_flags.append(False)
            elif len(paired_sites) == len(seq):
                exclusions["no_unpaired_reference_mfe"] += 1
                eligible_flags.append(False)
            else:
                eligible_flags.append(True)
        elif status == "error":
            null_cols = ("reference_mfe_structure", "reference_mfe_energy", "annotated_distance", "annotated_f1")
            if any(not pd.isna(row[c]) for c in null_cols) or not isinstance(row["error"], str) or not row["error"].strip():
                raise ValueError(f"Invalid failed profile fields for {row['rna_id']}")
            exclusions["reference_fold_failed"] += 1
            eligible_flags.append(False)
        else:
            raise ValueError(f"Unsupported fold_status {status!r} for {row['rna_id']}")

    joined["recovery_eligible"] = eligible_flags
    accounting = {
        "n_total": int(len(joined)),
        "n_eligible": int(sum(eligible_flags)),
        "exclusions": {
            "reference_fold_failed": int(exclusions.get("reference_fold_failed", 0)),
            "all_dot_reference_mfe": int(exclusions.get("all_dot_reference_mfe", 0)),
            "no_unpaired_reference_mfe": int(exclusions.get("no_unpaired_reference_mfe", 0)),
        },
    }
    return joined, accounting


def assign_cohort_split(eligible_df: pd.DataFrame, split_seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically stratify eligible RNAs (source_db x length_bin) into ~20% dev / 80% eval."""
    if eligible_df.empty:
        raise ValueError("No eligible RNAs to split")

    work = eligible_df.copy()
    if "source_db" not in work.columns:
        work["source_db"] = "unknown"
    work["source_db"] = work["source_db"].fillna("unknown").astype(str)
    work["length_bin"] = [length_bin_label(len(s)) for s in work["sequence"]]

    strata: dict[tuple[str, str], list[str]] = {}
    for rid, src, lbin in zip(work["rna_id"], work["source_db"], work["length_bin"]):
        strata.setdefault((src, lbin), []).append(rid)

    sorted_keys = sorted(strata.keys())
    n_total = len(work)
    target_dev = (n_total * 2 + 5) // 10  # deterministic half-up rounding of 20%

    alloc = {k: (len(strata[k]) * 2) // 10 for k in sorted_keys}
    remainders = {k: (len(strata[k]) * 2) % 10 for k in sorted_keys}
    caps = {k: (len(strata[k]) - 1 if len(strata[k]) >= 2 else 0) for k in sorted_keys}

    remaining = target_dev - sum(alloc.values())
    while remaining > 0:
        feasible = [k for k in sorted_keys if alloc[k] < caps[k]]
        if not feasible:
            break
        feasible.sort(key=lambda k: (-remainders[k], k))
        for k in feasible:
            if remaining == 0:
                break
            alloc[k] += 1
            remaining -= 1

    # Only assign singletons to development if needed to achieve target_dev while preserving evaluation.
    if remaining > 0 and n_total >= 2:
        max_dev_total = n_total - 1
        singletons = [k for k in sorted_keys if len(strata[k]) == 1 and alloc[k] == 0]
        for k in singletons:
            if remaining == 0 or sum(alloc.values()) >= max_dev_total:
                break
            alloc[k] += 1
            remaining -= 1

    rng = np.random.default_rng(split_seed)
    split_by_id: dict[str, str] = {}
    stratum_counts: dict[str, dict[str, int]] = {}

    for key in sorted_keys:
        ids = sorted(strata[key])
        rng.shuffle(ids)
        n_dev = alloc[key]
        for rid in ids[:n_dev]:
            split_by_id[rid] = "development"
        for rid in ids[n_dev:]:
            split_by_id[rid] = "evaluation"
        stratum_counts[f"{key[0]}|{key[1]}"] = {
            "total": len(ids),
            "development": n_dev,
            "evaluation": len(ids) - n_dev,
        }

    manifest_rows = []
    for rid, src, lbin, seq in sorted(
        zip(work["rna_id"], work["source_db"], work["length_bin"], work["sequence"]),
        key=lambda item: item[0],
    ):
        manifest_rows.append(
            {
                "rna_id": rid,
                "source_db": src,
                "length_bin": lbin,
                "split": split_by_id[rid],
                "sequence_sha256": hashlib.sha256(seq.encode("ascii")).hexdigest(),
            }
        )

    manifest_df = pd.DataFrame(
        manifest_rows,
        columns=["rna_id", "source_db", "length_bin", "split", "sequence_sha256"],
    )
    actual_dev = int((manifest_df["split"] == "development").sum())
    actual_eval = int((manifest_df["split"] == "evaluation").sum())
    summary = {
        "split_seed": split_seed,
        "n_eligible": n_total,
        "target_development_quota": target_dev,
        "actual_development": actual_dev,
        "actual_evaluation": actual_eval,
        "quota_deviation": actual_dev - target_dev,
        "strata": stratum_counts,
    }
    return manifest_df, summary


def validate_split_manifest(manifest_df: pd.DataFrame, eligible_df: pd.DataFrame) -> pd.DataFrame:
    """Validate split manifest completeness, labels, sequence hashes, strata, and disjointness."""
    req = {"rna_id", "source_db", "length_bin", "split", "sequence_sha256"}
    if req - set(manifest_df.columns):
        raise ValueError(f"Split manifest missing columns: {sorted(req - set(manifest_df.columns))}")
    if any(not isinstance(r, str) or not r.strip() for r in manifest_df["rna_id"]) or not manifest_df["rna_id"].is_unique:
        raise ValueError("Split manifest has missing, blank, or duplicate rna_id")
    if any(not isinstance(r, str) or not r.strip() for r in eligible_df["rna_id"]) or not eligible_df["rna_id"].is_unique:
        raise ValueError("Eligible records have missing, blank, or duplicate rna_id")

    elig_ids = set(eligible_df["rna_id"])
    man_ids = set(manifest_df["rna_id"])
    if man_ids != elig_ids:
        raise ValueError(
            f"Split manifest RNA ID mismatch: missing={len(elig_ids - man_ids)}, extra={len(man_ids - elig_ids)}"
        )

    for col in ("source_db", "length_bin", "split", "sequence_sha256"):
        if manifest_df[col].isna().any() or any(not isinstance(v, str) or not v.strip() for v in manifest_df[col]):
            raise ValueError(f"Split manifest column {col!r} contains null or non-string values")

    splits = set(manifest_df["split"])
    if not splits.issubset({"development", "evaluation"}):
        raise ValueError(f"Invalid split labels: {sorted(splits - {'development', 'evaluation'})}")

    elig_src = (
        eligible_df["source_db"].fillna("unknown").astype(str)
        if "source_db" in eligible_df.columns
        else pd.Series(["unknown"] * len(eligible_df))
    )
    expected_map = {
        rid: (
            src,
            length_bin_label(len(seq)),
            hashlib.sha256(seq.encode("ascii")).hexdigest(),
        )
        for rid, src, seq in zip(eligible_df["rna_id"], elig_src, eligible_df["sequence"])
    }

    for rid, src, lbin, shash in zip(
        manifest_df["rna_id"],
        manifest_df["source_db"],
        manifest_df["length_bin"],
        manifest_df["sequence_sha256"],
    ):
        exp_src, exp_bin, exp_hash = expected_map[rid]
        if src != exp_src or lbin != exp_bin or shash != exp_hash:
            raise ValueError(f"Split manifest metadata mismatch for {rid}")

    dev_mask = manifest_df["split"] == "development"
    dev_ids = set(manifest_df.loc[dev_mask, "rna_id"])
    eval_ids = set(manifest_df.loc[~dev_mask, "rna_id"])
    if not dev_ids.isdisjoint(eval_ids):
        raise ValueError("Development and evaluation splits share RNA IDs")
    dev_hashes = set(manifest_df.loc[dev_mask, "sequence_sha256"])
    eval_hashes = set(manifest_df.loc[~dev_mask, "sequence_sha256"])
    if not dev_hashes.isdisjoint(eval_hashes):
        raise ValueError("Development and evaluation splits share sequence hashes")
    return manifest_df


def select_initiating_mutations(
    rna_id: str,
    sequence: str,
    mfe_structure: str,
    case_seed: int = CASE_SEED,
) -> tuple[tuple[int, str], tuple[int, str]]:
    """Deterministically select one paired and one unpaired initiating substitution (0-based)."""
    pairs = parse_pairs(mfe_structure)
    paired_positions = sorted({i for i, _ in pairs} | {j for _, j in pairs})
    unpaired_positions = sorted(set(range(len(sequence))) - set(paired_positions))
    if not paired_positions or not unpaired_positions:
        raise ValueError(f"RNA {rna_id} lacks both paired and unpaired MFE positions")

    digest = hashlib.sha256(f"{rna_id}:{case_seed}".encode("utf-8")).hexdigest()
    rng = np.random.default_rng(int(digest[:8], 16))

    p_pos = int(paired_positions[int(rng.integers(len(paired_positions)))])
    p_alts = sorted(b for b in VALID_BASES if b != sequence[p_pos])
    p_alt = p_alts[int(rng.integers(len(p_alts)))]

    u_pos = int(unpaired_positions[int(rng.integers(len(unpaired_positions)))])
    u_alts = sorted(b for b in VALID_BASES if b != sequence[u_pos])
    u_alt = u_alts[int(rng.integers(len(u_alts)))]

    return (p_pos, p_alt), (u_pos, u_alt)


CASE_SCHEDULE_COLUMNS = RECOVERY_CASE_COLUMNS[:12]


def _validate_split_mapping(split: Mapping[str, str], eligible_ids: set[str]) -> dict[str, str]:
    """Validate mapping-based split assignments (cannot verify absent source/hash metadata)."""
    split_map: dict[str, str] = {}
    for k, v in split.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"Invalid rna_id key in split mapping: {k!r}")
        if not isinstance(v, str) or v not in {"development", "evaluation"}:
            raise ValueError(f"Invalid split label {v!r} for {k}")
        split_map[k] = v

    map_ids = set(split_map.keys())
    if map_ids != eligible_ids:
        raise ValueError(
            f"Split mapping RNA ID mismatch: missing={len(eligible_ids - map_ids)}, "
            f"extra={len(map_ids - eligible_ids)}"
        )
    return split_map


def build_case_schedule(
    eligible_df: pd.DataFrame,
    split: pd.DataFrame | Mapping[str, str],
    *,
    case_seed: int = CASE_SEED,
) -> tuple[pd.DataFrame, str]:
    """Build deterministic frozen paired/unpaired initiating schedule and its canonical hash.

    DataFrame manifests validate source_db, length_bin, sequence_sha256, and partition hash
    disjointness via validate_split_manifest(); dict/mapping inputs only verify exact ID set
    and development/evaluation labels because they omit sequence hash and source metadata.
    """
    req = {"rna_id", "sequence", "reference_mfe_structure"}
    if req - set(eligible_df.columns):
        raise ValueError(f"Eligible records missing columns: {sorted(req - set(eligible_df.columns))}")
    if any(not isinstance(r, str) or not r.strip() for r in eligible_df["rna_id"]) or not eligible_df["rna_id"].is_unique:
        raise ValueError("Eligible records have missing, blank, or duplicate rna_id")

    eligible_sorted = eligible_df.sort_values("rna_id").reset_index(drop=True)
    eligible_ids = set(eligible_sorted["rna_id"])

    if isinstance(split, pd.DataFrame):
        validate_split_manifest(split, eligible_sorted)
        split_map = dict(zip(split["rna_id"], split["split"]))
    elif isinstance(split, Mapping):
        split_map = _validate_split_mapping(split, eligible_ids)
    else:
        raise ValueError("split must be a DataFrame or mapping of rna_id to split label")

    rows: list[dict[str, Any]] = []
    for _, row in eligible_sorted.iterrows():
        rna_id = row["rna_id"]
        seq = row["sequence"]
        target_ss = row["reference_mfe_structure"]
        (p_pos, p_alt), (u_pos, u_alt) = select_initiating_mutations(rna_id, seq, target_ss, case_seed)

        for label, pos0, alt_base, is_paired in (
            ("paired", p_pos, p_alt, True),
            ("unpaired", u_pos, u_alt, False),
        ):
            rows.append(
                {
                    "case_id": f"{rna_id}:{label}",
                    "rna_id": rna_id,
                    "split": split_map[rna_id],
                    "target_kind": "mfe_reference",
                    "reference_sequence": seq,
                    "target_structure": target_ss,
                    "initiating_position": int(pos0 + 1),
                    "ref_base": seq[pos0],
                    "alt_base": alt_base,
                    "modified_sequence": apply_mutations(seq, [(pos0, alt_base)]),
                    "protected_positions": json.dumps([pos0 + 1]),
                    "paired_in_mfe": bool(is_paired),
                }
            )

    rows.sort(key=lambda item: item["case_id"])
    schedule_payload = [
        [c["case_id"], int(c["initiating_position"]), c["ref_base"], c["alt_base"]] for c in rows
    ]
    schedule_hash = hashlib.sha256(
        json.dumps(schedule_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    sched_df = pd.DataFrame(rows, columns=CASE_SCHEDULE_COLUMNS)
    return sched_df, schedule_hash


def build_cases(
    records: pd.DataFrame,
    profiles: pd.DataFrame,
    split: pd.DataFrame | dict[str, str],
    *,
    case_seed: int = CASE_SEED,
    scan_lookup: dict[tuple[str, int, str], dict[str, Any]] | None = None,
    folder=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Freeze deterministic paired/unpaired initiating mutations and evaluate seed folds."""
    if scan_lookup is not None and not isinstance(scan_lookup, Mapping):
        raise ValueError("scan_lookup must be a mapping or None")

    fold_fn = fold_mfe if folder is None else folder
    joined, eligibility = validate_and_join_profiles(records, profiles)
    eligible = joined[joined["recovery_eligible"]].sort_values("rna_id").reset_index(drop=True)

    # Freeze complete choice schedule before folding any mutated seed.
    sched_df, schedule_hash = build_case_schedule(eligible, split, case_seed=case_seed)
    schedule = sched_df.to_dict(orient="records")

    case_rows: list[dict[str, Any]] = []
    failure_reasons: dict[str, str] = {}
    reused_from_scan = 0
    cached_scan_failures = 0
    seed_fold_attempts = 0
    seed_fold_successes = 0
    seed_fold_failures = 0

    for item in schedule:
        target_pairs = parse_pairs(item["target_structure"])
        mod_seq = item["modified_sequence"]
        scan_key = (item["rna_id"], item["initiating_position"], item["alt_base"])

        use_fresh = True
        if scan_lookup is not None and scan_key in scan_lookup:
            cached = scan_lookup[scan_key]
            if not isinstance(cached, Mapping):
                raise ValueError(f"Cached scan entry for {scan_key} must be a mapping")
            c_status = cached.get("fold_status")
            if not isinstance(c_status, str) or c_status not in ("ok", "error"):
                raise ValueError(f"Unsupported cached scan fold_status {c_status!r} for {scan_key}")
            if c_status == "ok":
                if "mutated_structure" not in cached or "mutated_mfe" not in cached:
                    raise ValueError(f"Cached scan entry for {scan_key} missing structure/mfe")
                seed_ss = cached["mutated_structure"]
                seed_pairs, seed_mfe = _validate_fold_result(mod_seq, seed_ss, cached["mutated_mfe"])
                reused_from_scan += 1
                use_fresh = False
            else:
                cached_scan_failures += 1

        if use_fresh:
            seed_fold_attempts += 1
            try:
                seed_ss, seed_pairs, seed_mfe = _fold_checked(mod_seq, fold_fn)
            except _FoldFailure as exc:
                seed_fold_failures += 1
                failure_reasons[item["case_id"]] = str(exc) or type(exc).__name__
                case_rows.append(
                    {
                        "case_id": item["case_id"],
                        "rna_id": item["rna_id"],
                        "split": item["split"],
                        "target_kind": item["target_kind"],
                        "reference_sequence": item["reference_sequence"],
                        "target_structure": item["target_structure"],
                        "initiating_position": item["initiating_position"],
                        "ref_base": item["ref_base"],
                        "alt_base": item["alt_base"],
                        "modified_sequence": mod_seq,
                        "protected_positions": item["protected_positions"],
                        "paired_in_mfe": item["paired_in_mfe"],
                        "initial_structure": None,
                        "initial_distance": None,
                        "initial_f1": None,
                        "initial_mfe": None,
                        "setup_status": "setup_error",
                    }
                )
                continue
            seed_fold_successes += 1

        cmp_res = compare_pairs(target_pairs, seed_pairs)
        case_rows.append(
            {
                "case_id": item["case_id"],
                "rna_id": item["rna_id"],
                "split": item["split"],
                "target_kind": item["target_kind"],
                "reference_sequence": item["reference_sequence"],
                "target_structure": item["target_structure"],
                "initiating_position": item["initiating_position"],
                "ref_base": item["ref_base"],
                "alt_base": item["alt_base"],
                "modified_sequence": mod_seq,
                "protected_positions": item["protected_positions"],
                "paired_in_mfe": item["paired_in_mfe"],
                "initial_structure": seed_ss,
                "initial_distance": int(cmp_res["distance"]),
                "initial_f1": float(cmp_res["f1"]),
                "initial_mfe": float(seed_mfe),
                "setup_status": "ok",
            }
        )

    cases_df = pd.DataFrame(case_rows, columns=RECOVERY_CASE_COLUMNS)
    str_cols = [
        "case_id",
        "rna_id",
        "split",
        "target_kind",
        "reference_sequence",
        "target_structure",
        "ref_base",
        "alt_base",
        "modified_sequence",
        "protected_positions",
        "initial_structure",
        "setup_status",
    ]
    for col in str_cols:
        cases_df[col] = cases_df[col].astype("string")
    cases_df["initiating_position"] = cases_df["initiating_position"].astype("int64")
    cases_df["paired_in_mfe"] = cases_df["paired_in_mfe"].astype("bool")
    cases_df["initial_distance"] = cases_df["initial_distance"].astype("Int64")
    cases_df["initial_f1"] = cases_df["initial_f1"].astype("float64")
    cases_df["initial_mfe"] = cases_df["initial_mfe"].astype("float64")

    ok_mask = cases_df["setup_status"] == "ok"
    n_scheduled = int(len(cases_df))
    n_ok = int(ok_mask.sum())
    n_setup_error = n_scheduled - n_ok
    n_already_matches = int((cases_df.loc[ok_mask, "initial_distance"] == 0).sum())
    n_needs_recovery = n_ok - n_already_matches

    setup_summary = {
        "case_seed": case_seed,
        "schedule_hash": schedule_hash,
        "eligibility": eligibility,
        "n_scheduled_cases": n_scheduled,
        "n_setup_ok": n_ok,
        "n_setup_error": n_setup_error,
        "n_already_matches": n_already_matches,
        "n_needs_recovery": n_needs_recovery,
        "reused_from_scan": reused_from_scan,
        "cached_scan_failures": cached_scan_failures,
        "seed_fold_attempts": seed_fold_attempts,
        "seed_fold_successes": seed_fold_successes,
        "seed_fold_failures": seed_fold_failures,
        "folded_seeds": seed_fold_attempts,
        "failure_reasons": failure_reasons,
    }
    return cases_df, setup_summary


def analyze_disruption(
    target_structure: str,
    modified_structure: str,
    modified_sequence: str,
) -> dict[str, Any]:
    """Analyze pair disruption and seed compatibility relative to a target structure."""
    if not isinstance(modified_sequence, str) or not modified_sequence or not set(modified_sequence).issubset(VALID_BASES):
        raise ValueError("modified_sequence must be a nonempty A/C/G/U string")
    if not isinstance(target_structure, str) or not isinstance(modified_structure, str):
        raise ValueError("structures must be strings")
    if not (len(target_structure) == len(modified_structure) == len(modified_sequence)):
        raise ValueError("target_structure, modified_structure, and modified_sequence must have equal length")

    target_pairs = parse_pairs(target_structure)
    if any((j - i) <= 3 for i, j in target_pairs):
        raise ValueError("target pair span must exceed 3")
    pred_pairs = parse_pairs(modified_structure)
    _validate_pairs(modified_sequence, pred_pairs)

    cmp_res = compare_pairs(target_pairs, pred_pairs)
    affected = {i for i, _ in cmp_res["lost"]} | {j for _, j in cmp_res["lost"]}
    affected |= {i for i, _ in cmp_res["unexpected"]} | {j for _, j in cmp_res["unexpected"]}

    compat_lost = sorted((i, j) for i, j in cmp_res["lost"] if (modified_sequence[i] + modified_sequence[j]) in VALID_PAIRS)
    incompat_lost = sorted((i, j) for i, j in cmp_res["lost"] if (modified_sequence[i] + modified_sequence[j]) not in VALID_PAIRS)

    return {
        "retained": cmp_res["retained"],
        "lost": cmp_res["lost"],
        "unexpected": cmp_res["unexpected"],
        "affected_sites": sorted(affected),
        "distance": cmp_res["distance"],
        "f1": cmp_res["f1"],
        "compatible_lost_pairs": compat_lost,
        "incompatible_lost_pairs": incompat_lost,
    }


def compatibility_lower_bound(
    modified_sequence: str,
    target_pairs: set[tuple[int, int]] | list[tuple[int, int]],
    protected_positions: set[int] | list[int],
    budget: int,
) -> dict[str, Any]:
    """Compute minimum Hamming edits needed for target-pair compatibility under protected locks."""
    if not isinstance(modified_sequence, str) or not modified_sequence or not set(modified_sequence).issubset(VALID_BASES):
        raise ValueError("modified_sequence must be a nonempty A/C/G/U string")
    if not _is_integral(budget) or int(budget) not in EDIT_BUDGETS:
        raise ValueError(f"budget must be in {EDIT_BUDGETS}")
    budget_int = int(budget)
    seq_len = len(modified_sequence)

    protected_set: set[int] = set()
    for pos in protected_positions:
        if not _is_integral(pos) or not (0 <= int(pos) < seq_len):
            raise ValueError(f"invalid protected position {pos!r}")
        protected_set.add(int(pos))

    seen_sites: set[int] = set()
    validated_pairs: list[tuple[int, int]] = []
    for pair in target_pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("each target pair must be a 2-tuple")
        i, j = pair
        if not (_is_integral(i) and _is_integral(j)):
            raise ValueError("pair indices must be integers")
        i_int, j_int = int(i), int(j)
        if not (0 <= i_int < j_int < seq_len) or (j_int - i_int) <= 3:
            raise ValueError(f"invalid target pair ({i_int}, {j_int})")
        if i_int in seen_sites or j_int in seen_sites:
            raise ValueError("target pairs must be disjoint")
        seen_sites.update((i_int, j_int))
        validated_pairs.append((i_int, j_int))

    min_total = 0
    for i_int, j_int in sorted(validated_pairs):
        best_pair_cost: int | None = None
        for b1, b2 in ALLOWED_ORDERED_PAIRS:
            if i_int in protected_set and b1 != modified_sequence[i_int]:
                continue
            if j_int in protected_set and b2 != modified_sequence[j_int]:
                continue
            cost = int(b1 != modified_sequence[i_int]) + int(b2 != modified_sequence[j_int])
            if best_pair_cost is None or cost < best_pair_cost:
                best_pair_cost = cost
        if best_pair_cost is None:
            return {
                "min_required_edits": None,
                "exact_impossible": True,
                "reason": "incompatible_locks",
                "blocked_pair": (i_int, j_int),
            }
        min_total += best_pair_cost

    if min_total > budget_int:
        return {
            "min_required_edits": min_total,
            "exact_impossible": True,
            "reason": "insufficient_budget",
            "blocked_pair": None,
        }
    return {
        "min_required_edits": min_total,
        "exact_impossible": False,
        "reason": "compatibility_feasible",
        "blocked_pair": None,
    }


def _agg_mutation_group(df: pd.DataFrame, len_col: str = "length") -> dict[str, Any]:
    """Compute micro counts and normalized distance stats for a subset of scan rows."""
    n_expected = int(len(df))
    ok = df[df["fold_status"] == "ok"]
    n_valid = int(len(ok))
    n_failed = n_expected - n_valid
    n_rnas = int(df["rna_id"].nunique()) if n_expected > 0 else 0
    if n_valid == 0:
        return {
            "n_rnas": n_rnas,
            "n_expected": n_expected,
            "n_valid": 0,
            "n_failed": n_failed,
            "n_disruptive": 0,
            "fraction_disruptive": None,
            "mean_norm_distance": None,
            "median_norm_distance": None,
        }
    dist_arr = ok["distance"].to_numpy(dtype=float)
    norm_d = dist_arr / ok[len_col].to_numpy(dtype=float)
    n_disruptive = int((dist_arr > 0).sum())
    return {
        "n_rnas": n_rnas,
        "n_expected": n_expected,
        "n_valid": n_valid,
        "n_failed": n_failed,
        "n_disruptive": n_disruptive,
        "fraction_disruptive": float(n_disruptive / n_valid),
        "mean_norm_distance": float(np.mean(norm_d)),
        "median_norm_distance": float(np.median(norm_d)),
    }


def compute_per_rna_scan_summary(
    scan_df: pd.DataFrame,
    curated_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute per-RNA mutation sensitivity summary preserving all reference RNAs."""
    meta = curated_df[["rna_id", "sequence", "source_db"]].merge(
        profiles_df[["rna_id", "fold_status"]], on="rna_id", how="inner", validate="one_to_one"
    )
    meta["length"] = meta["sequence"].str.len().astype(int)
    meta = meta.sort_values("rna_id").reset_index(drop=True)

    grouped_scan: dict[str, pd.DataFrame] = (
        {rid: grp for rid, grp in scan_df.groupby("rna_id", sort=False)} if not scan_df.empty else {}
    )

    rows = []
    group_counts = {"both_valid_groups": 0, "paired_only": 0, "unpaired_only": 0, "neither": 0}
    for rid, seq_len, src_db, ref_status in zip(
        meta["rna_id"], meta["length"], meta["source_db"], meta["fold_status"]
    ):
        sub = grouped_scan.get(rid)
        if sub is None or ref_status != "ok":
            group_counts["neither"] += 1
            rows.append(
                {
                    "rna_id": rid,
                    "length": int(seq_len),
                    "source_db": str(src_db),
                    "reference_fold_status": str(ref_status),
                    "expected_attempts": 0,
                    "n_success": 0,
                    "n_failed": 0,
                    "n_disruptive": 0,
                    "fraction_disruptive": None,
                    "mean_norm_distance": None,
                    "median_norm_distance": None,
                    "paired_expected": 0,
                    "paired_valid": 0,
                    "paired_error": 0,
                    "paired_mean_norm_distance": None,
                    "unpaired_expected": 0,
                    "unpaired_valid": 0,
                    "unpaired_error": 0,
                    "unpaired_mean_norm_distance": None,
                    "within_rna_diff": None,
                }
            )
            continue

        sub = sub.assign(length=int(seq_len))
        overall = _agg_mutation_group(sub)
        p_stats = _agg_mutation_group(sub[sub["paired_in_mfe"]])
        u_stats = _agg_mutation_group(sub[~sub["paired_in_mfe"]])

        has_p = p_stats["n_valid"] > 0
        has_u = u_stats["n_valid"] > 0
        if has_p and has_u:
            group_counts["both_valid_groups"] += 1
            within_diff = float(p_stats["mean_norm_distance"] - u_stats["mean_norm_distance"])
        elif has_p:
            group_counts["paired_only"] += 1
            within_diff = None
        elif has_u:
            group_counts["unpaired_only"] += 1
            within_diff = None
        else:
            group_counts["neither"] += 1
            within_diff = None

        rows.append(
            {
                "rna_id": rid,
                "length": int(seq_len),
                "source_db": str(src_db),
                "reference_fold_status": str(ref_status),
                "expected_attempts": overall["n_expected"],
                "n_success": overall["n_valid"],
                "n_failed": overall["n_failed"],
                "n_disruptive": overall["n_disruptive"],
                "fraction_disruptive": overall["fraction_disruptive"],
                "mean_norm_distance": overall["mean_norm_distance"],
                "median_norm_distance": overall["median_norm_distance"],
                "paired_expected": p_stats["n_expected"],
                "paired_valid": p_stats["n_valid"],
                "paired_error": p_stats["n_failed"],
                "paired_mean_norm_distance": p_stats["mean_norm_distance"],
                "unpaired_expected": u_stats["n_expected"],
                "unpaired_valid": u_stats["n_valid"],
                "unpaired_error": u_stats["n_failed"],
                "unpaired_mean_norm_distance": u_stats["mean_norm_distance"],
                "within_rna_diff": within_diff,
            }
        )

    return pd.DataFrame(rows), group_counts


def compute_sensitivity_aggregates(
    scan_df: pd.DataFrame,
    per_rna_df: pd.DataFrame,
    curated_df: pd.DataFrame,
    *,
    bootstrap_reps: int = 2000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute public sensitivity summary CSV table and structured aggregate dictionary."""
    len_map = dict(zip(curated_df["rna_id"], curated_df["sequence"].str.len().astype(int)))
    work = scan_df.copy()
    work["length"] = work["rna_id"].map(len_map)
    work["length_bin"] = [length_bin_label(int(x)) for x in work["length"]]
    work["substitution"] = work["ref_base"].astype(str) + "->" + work["alt_base"].astype(str)

    csv_rows: list[dict[str, Any]] = []

    def _add_row(section: str, group: str, stats: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
        row = {
            "section": section,
            "group": group,
            "n_rnas": stats.get("n_rnas"),
            "n_expected": stats.get("n_expected"),
            "n_valid": stats.get("n_valid"),
            "n_failed": stats.get("n_failed"),
            "n_disruptive": stats.get("n_disruptive"),
            "fraction_disruptive": stats.get("fraction_disruptive"),
            "mean_norm_distance": stats.get("mean_norm_distance"),
            "median_norm_distance": stats.get("median_norm_distance"),
            "paired_rna_count": None,
            "paired_diff_mean": None,
            "paired_diff_median": None,
            "paired_diff_ci_low": None,
            "paired_diff_ci_high": None,
            "notes": "",
        }
        if extra:
            row.update(extra)
        csv_rows.append(row)

    # 1. Overall micro and macro summaries.
    overall_micro = _agg_mutation_group(work)
    _add_row("overall", "micro_all_mutations", overall_micro, {"notes": "valid-mutation-weighted"})

    valid_rnas = per_rna_df[per_rna_df["n_success"] > 0]
    macro_summary = {
        "n_rnas": int(len(valid_rnas)),
        "n_expected": int(per_rna_df["expected_attempts"].sum()),
        "n_valid": int(per_rna_df["n_success"].sum()),
        "n_failed": int(per_rna_df["n_failed"].sum()),
        "n_disruptive": int(per_rna_df["n_disruptive"].sum()),
        "fraction_disruptive": float(valid_rnas["fraction_disruptive"].mean()) if len(valid_rnas) else None,
        "mean_norm_distance": float(valid_rnas["mean_norm_distance"].mean()) if len(valid_rnas) else None,
        "median_norm_distance": float(valid_rnas["mean_norm_distance"].median()) if len(valid_rnas) else None,
    }
    _add_row("overall", "macro_per_rna", macro_summary, {"notes": "equal-weight per RNA with >=1 valid fold"})

    # 2. MFE paired vs unpaired and within-RNA paired comparison.
    paired_stats = _agg_mutation_group(work[work["paired_in_mfe"]])
    unpaired_stats = _agg_mutation_group(work[~work["paired_in_mfe"]])
    _add_row("mfe_site_type", "paired_in_mfe", paired_stats, {"notes": "predicted MFE paired endpoints"})
    _add_row("mfe_site_type", "unpaired_in_mfe", unpaired_stats, {"notes": "predicted MFE unpaired positions"})

    both_df = per_rna_df.dropna(subset=["within_rna_diff"])
    n_both = int(len(both_df))
    if n_both > 0:
        diffs = both_df["within_rna_diff"].to_numpy(dtype=float)
        diff_mean = float(np.mean(diffs))
        diff_median = float(np.median(diffs))
        if n_both >= 2 and bootstrap_reps > 0:
            rng = np.random.default_rng(seed)
            boot_means = np.empty(bootstrap_reps, dtype=float)
            for b in range(bootstrap_reps):
                sample_idx = rng.integers(0, n_both, size=n_both)
                boot_means[b] = diffs[sample_idx].mean()
            ci_low, ci_high = (float(v) for v in np.percentile(boot_means, [2.5, 97.5]))
            ci_note = f"{bootstrap_reps} RNA bootstrap replicates, seed={seed}"
        else:
            ci_low = ci_high = None
            ci_note = "insufficient paired RNAs for bootstrap CI"
    else:
        diff_mean = diff_median = ci_low = ci_high = None
        ci_note = "no RNAs with both paired and unpaired valid observations"

    _add_row(
        "mfe_site_type",
        "within_rna_paired_minus_unpaired",
        {"n_rnas": n_both},
        {
            "paired_rna_count": n_both,
            "paired_diff_mean": diff_mean,
            "paired_diff_median": diff_median,
            "paired_diff_ci_low": ci_low,
            "paired_diff_ci_high": ci_high,
            "notes": ci_note,
        },
    )

    # 3. All 12 ordered substitutions.
    sub_summaries = {}
    for b1 in ("A", "C", "G", "U"):
        for b2 in ("A", "C", "G", "U"):
            if b1 == b2:
                continue
            label = f"{b1}->{b2}"
            st = _agg_mutation_group(work[work["substitution"] == label])
            sub_summaries[label] = st
            _add_row("substitution", label, st)

    # 4. Annotated region groups (S, H, I, B, M, E, X, and unknown if present).
    region_order = list(KNOWN_REGION_LABELS) + (["unknown"] if (work["region_label"] == "unknown").any() else [])
    region_summaries = {}
    for lbl in region_order:
        sub_df = work[work["region_label"] == lbl]
        st = _agg_mutation_group(sub_df)
        region_summaries[lbl] = st
        note = "sparse group (<30 RNAs)" if 0 < st["n_rnas"] < 30 else ""
        _add_row("annotation_region", lbl, st, {"notes": note})

    # 5. Length bins for descriptive context.
    length_bin_summaries = {}
    for lbin in ("30-60", "61-90", "91-120"):
        st = _agg_mutation_group(work[work["length_bin"] == lbin])
        length_bin_summaries[lbin] = st
        _add_row("length_bin", lbin, st)

    summary_df = pd.DataFrame(csv_rows)
    details = {
        "overall_micro": overall_micro,
        "overall_macro": macro_summary,
        "paired_in_mfe": paired_stats,
        "unpaired_in_mfe": unpaired_stats,
        "within_rna_paired_effect": {
            "n_rnas_both_groups": n_both,
            "paired_mean_of_rna_means": float(both_df["paired_mean_norm_distance"].mean()) if n_both else None,
            "unpaired_mean_of_rna_means": float(both_df["unpaired_mean_norm_distance"].mean()) if n_both else None,
            "paired_median_of_rna_means": float(both_df["paired_mean_norm_distance"].median()) if n_both else None,
            "unpaired_median_of_rna_means": float(both_df["unpaired_mean_norm_distance"].median()) if n_both else None,
            "mean_difference": diff_mean,
            "median_difference": diff_median,
            "ci_95_low": ci_low,
            "ci_95_high": ci_high,
            "bootstrap_replicates": bootstrap_reps if n_both >= 2 else 0,
            "bootstrap_seed": seed,
        },
        "substitutions": sub_summaries,
        "annotation_regions": region_summaries,
        "length_bins": length_bin_summaries,
    }
    return summary_df, details
