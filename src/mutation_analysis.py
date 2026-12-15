"""Mutation application, single-point scanning, cohort split, case setup, and disruption."""

from collections import Counter
import hashlib
import json
import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

from src.config import CASE_SEED, EDIT_BUDGETS, SPLIT_SEED, VALID_BASES, VALID_PAIRS
from src.dataset_processing import KNOWN_REGION_LABELS
from src.structure_analysis import (
    _validate_pairs,
    _validate_sequence,
    compare_pairs,
    fold_mfe,
    parse_pairs,
)

ALLOWED_ORDERED_PAIRS = ("AU", "UA", "CG", "GC", "GU", "UG")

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
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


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


def _validate_fold_result(sequence: str, structure: Any, energy: Any) -> tuple[set[tuple[int, int]], float]:
    if not isinstance(structure, str) or len(structure) != len(sequence):
        raise ValueError("folded structure length mismatch")
    pairs = parse_pairs(structure)
    _validate_pairs(sequence, pairs)
    if isinstance(energy, bool) or not isinstance(energy, numbers.Real):
        raise ValueError("folded energy is not numeric")
    mfe = float(energy)
    if not math.isfinite(mfe):
        raise ValueError("folded energy is not finite")
    return pairs, mfe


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
        ref_pairs, ref_mfe = _validate_fold_result(sequence, ref_res["structure"], ref_res["mfe"])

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
                pred = fold_fn(mutant_seq)
                mut_pairs, mut_mfe = _validate_fold_result(mutant_seq, pred["structure"], pred["mfe"])
                cmp_res = compare_pairs(ref_pairs, mut_pairs)
                rows.append(
                    {
                        "rna_id": rna_id,
                        "position": pos + 1,
                        "ref_base": ref_base,
                        "alt_base": alt_base,
                        "paired_in_mfe": paired,
                        "region_label": region_label,
                        "mutated_structure": pred["structure"],
                        "mutated_mfe": mut_mfe,
                        "distance": int(cmp_res["distance"]),
                        "f1": float(cmp_res["f1"]),
                        "delta_mfe": float(mut_mfe - ref_mfe),
                        "fold_status": "ok",
                        "error": None,
                    }
                )
            except Exception as exc:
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
    return rows


def summarize_scan(scan_rows: list[dict[str, Any]], length: int | None = None) -> dict[str, Any]:
    """Summarize per-RNA mutation scan outcomes over valid folds."""
    expected = len(scan_rows) if length is None else 3 * length
    seq_len = length if length is not None else (len(scan_rows) // 3 if scan_rows else 0)
    ok_rows = [r for r in scan_rows if r.get("fold_status") == "ok"]
    n_success = len(ok_rows)
    n_failed = expected - n_success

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

    n_disruptive = sum(1 for r in ok_rows if r["distance"] > 0)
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
    if records["rna_id"].isna().any() or not records["rna_id"].is_unique:
        raise ValueError("Curated records have missing or duplicate rna_id")
    if profiles["rna_id"].isna().any() or not profiles["rna_id"].is_unique:
        raise ValueError("Profiles have missing or duplicate rna_id")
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
            pred_ss = row["reference_mfe_structure"]
            pred_pairs, _ = _validate_fold_result(seq, pred_ss, row["reference_mfe_energy"])
            cmp_res = compare_pairs(ann_pairs, pred_pairs)
            if pd.isna(row["annotated_distance"]) or int(row["annotated_distance"]) != cmp_res["distance"]:
                raise ValueError(f"annotated_distance mismatch for {row['rna_id']}")
            if pd.isna(row["annotated_f1"]) or abs(float(row["annotated_f1"]) - cmp_res["f1"]) > 1e-12:
                raise ValueError(f"annotated_f1 mismatch for {row['rna_id']}")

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
    fold_fn = fold_mfe if folder is None else folder
    joined, eligibility = validate_and_join_profiles(records, profiles)
    eligible = joined[joined["recovery_eligible"]].sort_values("rna_id").reset_index(drop=True)

    if isinstance(split, pd.DataFrame):
        split_map = dict(zip(split["rna_id"], split["split"]))
    else:
        split_map = dict(split)

    # Freeze complete choice schedule before folding any mutated seed.
    schedule = []
    for _, row in eligible.iterrows():
        rna_id = row["rna_id"]
        if rna_id not in split_map:
            raise ValueError(f"Missing split assignment for eligible RNA {rna_id}")
        seq = row["sequence"]
        target_ss = row["reference_mfe_structure"]
        (p_pos, p_alt), (u_pos, u_alt) = select_initiating_mutations(rna_id, seq, target_ss, case_seed)

        for label, pos0, alt_base, is_paired in (
            ("paired", p_pos, p_alt, True),
            ("unpaired", u_pos, u_alt, False),
        ):
            schedule.append(
                {
                    "case_id": f"{rna_id}:{label}",
                    "rna_id": rna_id,
                    "split": split_map[rna_id],
                    "target_kind": "mfe_reference",
                    "reference_sequence": seq,
                    "target_structure": target_ss,
                    "pos0": pos0,
                    "initiating_position": pos0 + 1,
                    "ref_base": seq[pos0],
                    "alt_base": alt_base,
                    "modified_sequence": apply_mutations(seq, [(pos0, alt_base)]),
                    "protected_positions": json.dumps([pos0 + 1]),
                    "paired_in_mfe": is_paired,
                }
            )

    schedule.sort(key=lambda item: item["case_id"])
    schedule_payload = [
        [c["case_id"], c["initiating_position"], c["ref_base"], c["alt_base"]] for c in schedule
    ]
    schedule_hash = hashlib.sha256(
        json.dumps(schedule_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    case_rows: list[dict[str, Any]] = []
    failure_reasons: dict[str, str] = {}
    reused_from_scan = 0
    folded_seeds = 0

    for item in schedule:
        target_pairs = parse_pairs(item["target_structure"])
        mod_seq = item["modified_sequence"]
        scan_key = (item["rna_id"], item["initiating_position"], item["alt_base"])
        cached = scan_lookup.get(scan_key) if scan_lookup else None

        try:
            if cached is not None and cached.get("fold_status") == "ok":
                seed_ss = cached["mutated_structure"]
                seed_pairs, seed_mfe = _validate_fold_result(mod_seq, seed_ss, cached["mutated_mfe"])
                reused_from_scan += 1
            else:
                folded = fold_fn(mod_seq)
                seed_ss = folded["structure"]
                seed_pairs, seed_mfe = _validate_fold_result(mod_seq, seed_ss, folded["mfe"])
                folded_seeds += 1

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
        except Exception as exc:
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
        "folded_seeds": folded_seeds,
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
