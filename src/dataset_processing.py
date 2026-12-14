"""Dataset auditing, ordered curation, property derivation, and exploratory statistics."""

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import PRIMARY_RANGE, VALID_BASES, VALID_PAIRS
from src.structure_analysis import parse_pairs

CURATED_COLUMNS = [
    "rna_id",
    "sequence",
    "annotated_structure",
    "structural_annotation",
    "functional_annotation",
    "source_db",
    "length",
    "gc_fraction",
    "pair_count",
    "paired_fraction",
    "stem_count",
    "duplicate_count",
]

REJECTED_COLUMNS = [
    "original_index",
    "rna_id",
    "first_reason",
    "rejection_detail",
    "length",
]

KNOWN_SOURCE_DBS = {"RFAM", "CRW", "SRP", "tmRNA", "PDB", "RNP", "SPR"}
KNOWN_REGION_LABELS = ("S", "H", "I", "B", "M", "E")


def _is_missing_or_blank(value: Any) -> bool:
    if value is None or pd.isna(value):
        return True
    return str(value).strip() == ""


def _clean_optional_str(value: Any) -> str | None:
    if _is_missing_or_blank(value):
        return None
    return str(value).strip()


def _length_bucket(length: int) -> str:
    if length < 30:
        return "<30"
    if length <= 60:
        return "30-60"
    if length <= 90:
        return "61-90"
    if length <= 120:
        return "91-120"
    if length <= 200:
        return "121-200"
    if length <= 300:
        return "201-300"
    return ">300"


def derive_source_db(rna_id: str) -> str:
    """Derive source database provenance from an RNA ID prefix, or 'unknown'."""
    if not isinstance(rna_id, str) or not rna_id.strip():
        return "unknown"
    parts = rna_id.strip().split("_")
    if parts[0] == "bpRNA" and len(parts) >= 2 and parts[1].strip():
        return parts[1].strip()
    if parts[0] in KNOWN_SOURCE_DBS:
        return parts[0]
    return "unknown"


def compute_stem_count(pairs: set[tuple[int, int]]) -> int:
    """Count contiguous base-pair stacks (pairs (i, j) whose outer neighbor (i-1, j+1) is absent)."""
    return sum(1 for i, j in pairs if (i - 1, j + 1) not in pairs)


def compute_numeric_summary(values: pd.Series | np.ndarray | list[float | int]) -> dict[str, Any]:
    """Compute count, min, median, IQR, max, mean, and std for a numeric array."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "min": None,
            "q25": None,
            "median": None,
            "q75": None,
            "iqr": None,
            "max": None,
            "mean": None,
            "std": None,
        }
    q25 = float(np.percentile(arr, 25))
    median = float(np.median(arr))
    q75 = float(np.percentile(arr, 75))
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "q25": q25,
        "median": median,
        "q75": q75,
        "iqr": float(q75 - q25),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
    }


def derive_properties(record: dict[str, Any]) -> dict[str, Any]:
    """Derive sequence and structural summary properties for a single valid RNA record."""
    sequence = str(record["sequence"]).strip().upper()
    structure = str(
        record.get("annotated_structure")
        if "annotated_structure" in record
        else record.get("secondary_structure", "")
    ).strip()
    pairs = parse_pairs(structure)
    length = len(sequence)
    if length == 0:
        raise ValueError("sequence cannot be empty")
    gc_count = sequence.count("G") + sequence.count("C")
    pair_count = len(pairs)
    rna_id = str(record.get("rna_id") or record.get("id") or "").strip()
    source_db = record.get("source_db") or derive_source_db(rna_id)
    duplicate_count = int(record.get("duplicate_count", 0))
    return {
        "length": length,
        "gc_fraction": float(gc_count / length),
        "pair_count": pair_count,
        "paired_fraction": float((2 * pair_count) / length),
        "stem_count": compute_stem_count(pairs),
        "duplicate_count": duplicate_count,
        "source_db": source_db,
    }


def audit_raw_dataset(
    frame: pd.DataFrame,
    *,
    source_url: str | None = None,
    download_date: str | None = None,
    source_revision: str | None = None,
    file_size_bytes: int | None = None,
    sha256: str | None = None,
    arrow_schema: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit raw dataset schema, nulls, blanks, duplicates, conflicts, and lengths."""
    n_records, n_columns = frame.shape
    columns = list(frame.columns)
    dtypes = {col: str(frame[col].dtype) for col in columns}

    missing_values: dict[str, int] = {}
    blank_values: dict[str, int] = {}
    for col in columns:
        is_na = frame[col].isna()
        missing_values[col] = int(is_na.sum())
        non_na = frame.loc[~is_na, col].astype(str)
        blank_values[col] = int((non_na.str.strip() == "").sum())

    exact_dup_rows = int(frame.duplicated().sum())

    # Repeated IDs
    if "id" in frame.columns:
        valid_ids = frame.loc[~frame["id"].isna(), "id"].astype(str)
        valid_ids = valid_ids[valid_ids.str.strip() != ""]
        id_counts = valid_ids.value_counts()
        rep_id_groups = id_counts[id_counts > 1]
        repeated_ids = {
            "extra_duplicate_rows": int(valid_ids.duplicated().sum()),
            "distinct_ids_repeated": int(len(rep_id_groups)),
            "total_rows_with_repeated_id": int(rep_id_groups.sum()),
        }
        # Conflicting IDs: same ID with >1 distinct full-row tuple
        other_cols = [c for c in columns if c != "id"]
        sub_id = frame.loc[valid_ids.index].copy()
        sub_id["_id_str"] = valid_ids
        if other_cols:
            n_unique_per_id = sub_id.drop_duplicates().groupby("_id_str").size()
            conflicting_id_keys = n_unique_per_id[n_unique_per_id > 1].index
            conflicting_ids = {
                "distinct_conflicting_ids": int(len(conflicting_id_keys)),
                "total_rows_affected": int(sub_id["_id_str"].isin(conflicting_id_keys).sum()),
            }
        else:
            conflicting_ids = {"distinct_conflicting_ids": 0, "total_rows_affected": 0}
    else:
        repeated_ids = {
            "extra_duplicate_rows": 0,
            "distinct_ids_repeated": 0,
            "total_rows_with_repeated_id": 0,
        }
        conflicting_ids = {"distinct_conflicting_ids": 0, "total_rows_affected": 0}

    # Repeated sequences and conflicting target structures
    if "sequence" in frame.columns:
        valid_seqs = frame.loc[~frame["sequence"].isna(), "sequence"].astype(str)
        valid_seqs = valid_seqs[valid_seqs.str.strip() != ""]
        seq_counts = valid_seqs.value_counts()
        rep_seq_groups = seq_counts[seq_counts > 1]
        repeated_sequences = {
            "extra_duplicate_rows": int(valid_seqs.duplicated().sum()),
            "distinct_sequences_repeated": int(len(rep_seq_groups)),
            "total_rows_with_repeated_sequence": int(rep_seq_groups.sum()),
        }
        if "secondary_structure" in frame.columns:
            sub_seq = frame.loc[valid_seqs.index, ["sequence", "secondary_structure"]].copy()
            sub_seq["_seq_str"] = valid_seqs
            sub_seq["_ss_str"] = sub_seq["secondary_structure"].fillna("").astype(str)
            n_struct_per_seq = sub_seq.groupby("_seq_str")["_ss_str"].nunique()
            conflict_seq_keys = n_struct_per_seq[n_struct_per_seq > 1].index
            conflicting_seq_structures = {
                "distinct_conflicting_sequences": int(len(conflict_seq_keys)),
                "total_rows_affected": int(sub_seq["_seq_str"].isin(conflict_seq_keys).sum()),
            }
        else:
            conflicting_seq_structures = {
                "distinct_conflicting_sequences": 0,
                "total_rows_affected": 0,
            }

        seq_lengths = frame.loc[~frame["sequence"].isna(), "sequence"].astype(str).str.len()
        length_stats = compute_numeric_summary(seq_lengths)
        bucket_order = ["<30", "30-60", "61-90", "91-120", "121-200", "201-300", ">300"]
        bucket_counts = Counter(_length_bucket(int(x)) for x in seq_lengths)
        percentiles = {}
        if len(seq_lengths) > 0:
            arr = seq_lengths.to_numpy(dtype=float)
            for p in (5, 10, 25, 50, 75, 90, 95, 99):
                percentiles[f"p{p}"] = float(np.percentile(arr, p))
        length_distribution = {
            "bins": {b: int(bucket_counts.get(b, 0)) for b in bucket_order},
            "percentiles": percentiles,
        }
    else:
        repeated_sequences = {
            "extra_duplicate_rows": 0,
            "distinct_sequences_repeated": 0,
            "total_rows_with_repeated_sequence": 0,
        }
        conflicting_seq_structures = {
            "distinct_conflicting_sequences": 0,
            "total_rows_affected": 0,
        }
        length_stats = compute_numeric_summary([])
        length_distribution = {"bins": {}, "percentiles": {}}

    return {
        "source": {
            "url": source_url,
            "download_date": download_date,
            "revision": source_revision,
            "file_size_bytes": file_size_bytes,
            "sha256": sha256,
        },
        "n_records": int(n_records),
        "n_columns": int(n_columns),
        "columns": columns,
        "dtypes": dtypes,
        "arrow_schema": arrow_schema,
        "missing_values_per_column": missing_values,
        "blank_values_per_column": blank_values,
        "exact_duplicate_rows": exact_dup_rows,
        "repeated_ids": repeated_ids,
        "repeated_sequences": repeated_sequences,
        "conflicting_ids": conflicting_ids,
        "identical_sequences_with_conflicting_structures": conflicting_seq_structures,
        "sequence_length_stats": length_stats,
        "sequence_length_distribution": length_distribution,
    }


def curate_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Apply ordered curation rules to raw dataset and derive curated properties.

    Returns (curated_df, audit_dict, rejected_df).
    """
    required_cols = {"id", "sequence", "secondary_structure", "structural_annotation"}
    missing_cols = required_cols - set(frame.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    has_func_col = "functional_annotation" in frame.columns
    raw_count = len(frame)

    records: list[dict[str, Any]] = []
    for pos, (orig_idx, row) in enumerate(frame.iterrows()):
        seq_raw = row["sequence"]
        seq_len = None if pd.isna(seq_raw) else len(str(seq_raw).strip())
        records.append(
            {
                "orig_pos": pos,
                "original_index": orig_idx,
                "id_raw": row["id"],
                "seq_raw": seq_raw,
                "ss_raw": row["secondary_structure"],
                "sa_raw": row["structural_annotation"],
                "fa_raw": row["functional_annotation"] if has_func_col else None,
                "raw_length": seq_len,
            }
        )

    # Pre-filter conflict audit on raw records (stripped where present)
    pre_id_groups: dict[str, set[tuple[str, str, str]]] = {}
    pre_seq_structs: dict[str, set[str]] = {}
    for rec in records:
        if not _is_missing_or_blank(rec["id_raw"]) and not _is_missing_or_blank(rec["seq_raw"]):
            rid = str(rec["id_raw"]).strip()
            seq_norm = str(rec["seq_raw"]).strip().upper()
            ss_norm = "" if _is_missing_or_blank(rec["ss_raw"]) else str(rec["ss_raw"]).strip()
            sa_norm = "" if _is_missing_or_blank(rec["sa_raw"]) else str(rec["sa_raw"]).strip()
            pre_id_groups.setdefault(rid, set()).add((seq_norm, ss_norm, sa_norm))
            pre_seq_structs.setdefault(seq_norm, set()).add(ss_norm)

    pre_filter_conflicting_ids = sum(1 for vals in pre_id_groups.values() if len(vals) > 1)
    pre_filter_conflicting_seq_structs = sum(1 for vals in pre_seq_structs.values() if len(vals) > 1)

    rejected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    def _reject(rec: dict[str, Any], reason: str, detail: str) -> None:
        rid_clean = _clean_optional_str(rec["id_raw"])
        length_val = rec.get("length", rec.get("raw_length"))
        rejected_rows.append(
            {
                "original_index": rec["original_index"],
                "rna_id": rid_clean,
                "first_reason": reason,
                "rejection_detail": detail,
                "length": length_val,
            }
        )

    def _record_step(filter_name: str, n_before: int, n_after: int) -> None:
        summary_rows.append(
            {
                "filter_name": filter_name,
                "n_before": int(n_before),
                "n_removed": int(n_before - n_after),
                "n_after": int(n_after),
            }
        )

    # Rule 1: Reject missing/blank required fields; audit missing functional flags separately
    n_missing_func_raw = sum(1 for r in records if _is_missing_or_blank(r["fa_raw"]))
    surviving: list[dict[str, Any]] = []
    n_before = len(records)
    for rec in records:
        missing_fields = [
            name
            for name, key in (
                ("id", "id_raw"),
                ("sequence", "seq_raw"),
                ("secondary_structure", "ss_raw"),
                ("structural_annotation", "sa_raw"),
            )
            if _is_missing_or_blank(rec[key])
        ]
        if missing_fields:
            _reject(rec, "missing_required_fields", f"missing:{','.join(missing_fields)}")
            continue
        rec["rna_id"] = str(rec["id_raw"]).strip()
        rec["sequence"] = str(rec["seq_raw"]).strip().upper()
        rec["annotated_structure"] = str(rec["ss_raw"]).strip()
        rec["structural_annotation"] = str(rec["sa_raw"]).strip()
        rec["functional_annotation"] = _clean_optional_str(rec["fa_raw"])
        rec["length"] = len(rec["sequence"])
        surviving.append(rec)
    _record_step("missing_required_fields", n_before, len(surviving))

    # Rule 2: Reject sequences containing characters other than A, C, G, U
    n_before = len(surviving)
    next_surviving = []
    for rec in surviving:
        if not rec["sequence"] or not set(rec["sequence"]).issubset(VALID_BASES):
            bad_chars = sorted(set(rec["sequence"]) - VALID_BASES)
            _reject(rec, "invalid_sequence_alphabet", f"non_acgu:{''.join(bad_chars)}")
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("invalid_sequence_alphabet", n_before, len(surviving))

    # Rule 3: Reject unequal sequence, structure, and structural annotation lengths
    n_before = len(surviving)
    invalid_func_len_count = 0
    next_surviving = []
    for rec in surviving:
        L = len(rec["sequence"])
        if len(rec["annotated_structure"]) != L or len(rec["structural_annotation"]) != L:
            _reject(rec, "unequal_annotation_lengths", "length_mismatch")
            continue
        if rec["functional_annotation"] is not None and len(rec["functional_annotation"]) != L:
            rec["functional_annotation"] = None
            invalid_func_len_count += 1
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("unequal_annotation_lengths", n_before, len(surviving))

    # Rule 4: Reject unsupported structural symbols, pseudoknots, and unbalanced brackets
    n_before = len(surviving)
    syntax_detail_counts: Counter[str] = Counter()
    next_surviving = []
    for rec in surviving:
        try:
            rec["pairs"] = parse_pairs(rec["annotated_structure"])
        except ValueError as exc:
            detail = str(exc)
            syntax_detail_counts[detail] += 1
            _reject(rec, "invalid_structure_syntax", detail)
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("invalid_structure_syntax", n_before, len(surviving))

    # Rule 5: Reject no-pair annotations, spans j-i <= 3, or incompatible base pairs
    n_before = len(surviving)
    pair_detail_counts: Counter[str] = Counter()
    next_surviving = []
    for rec in surviving:
        pairs = rec["pairs"]
        seq = rec["sequence"]
        if not pairs:
            pair_detail_counts["no_pairs"] += 1
            _reject(rec, "invalid_pairs_or_unpaired", "no_pairs")
            continue
        if any((j - i) <= 3 for i, j in pairs):
            pair_detail_counts["pair_span_too_short"] += 1
            _reject(rec, "invalid_pairs_or_unpaired", "pair_span_too_short")
            continue
        if any((seq[i] + seq[j]) not in VALID_PAIRS for i, j in pairs):
            pair_detail_counts["incompatible_base_pair"] += 1
            _reject(rec, "invalid_pairs_or_unpaired", "incompatible_base_pair")
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("invalid_pairs_or_unpaired", n_before, len(surviving))

    # Rule 6: Retain lengths 30-120 inclusive; record separate counts for excluded length bins
    min_len, max_len = PRIMARY_RANGE
    n_before = len(surviving)
    excluded_length_bins: Counter[str] = Counter()
    next_surviving = []
    for rec in surviving:
        L = rec["length"]
        if L < min_len or L > max_len:
            bucket = _length_bucket(L)
            excluded_length_bins[bucket] += 1
            _reject(rec, "length_out_of_range", f"length_bin:{bucket}")
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("length_out_of_range", n_before, len(surviving))

    # Rule 7a: Remove exact duplicates
    n_before = len(surviving)
    seen_exact: dict[tuple[str, str, str, str, str | None], dict[str, Any]] = {}
    exact_dup_counts: Counter[tuple[str, str, str, str, str | None]] = Counter()
    next_surviving = []
    for rec in surviving:
        key = (
            rec["rna_id"],
            rec["sequence"],
            rec["annotated_structure"],
            rec["structural_annotation"],
            rec["functional_annotation"],
        )
        if key in seen_exact:
            exact_dup_counts[key] += 1
            _reject(rec, "exact_duplicate", "exact_duplicate")
        else:
            seen_exact[key] = rec
            rec["exact_dup_absorbed"] = 0
            next_surviving.append(rec)
    for key, rec in seen_exact.items():
        rec["exact_dup_absorbed"] = exact_dup_counts[key]
    surviving = next_surviving
    _record_step("exact_duplicate", n_before, len(surviving))

    # Rule 7b: Reject all remaining conflicting IDs
    n_before = len(surviving)
    id_counts = Counter(rec["rna_id"] for rec in surviving)
    conflicting_id_set = {rid for rid, cnt in id_counts.items() if cnt > 1}
    next_surviving = []
    for rec in surviving:
        if rec["rna_id"] in conflicting_id_set:
            _reject(rec, "conflicting_id", "conflicting_id")
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("conflicting_id", n_before, len(surviving))

    # Rule 7c: Reject identical sequences with conflicting target structures
    n_before = len(surviving)
    seq_struct_map: dict[str, set[str]] = {}
    for rec in surviving:
        seq_struct_map.setdefault(rec["sequence"], set()).add(rec["annotated_structure"])
    conflicting_seq_set = {seq for seq, structs in seq_struct_map.items() if len(structs) > 1}
    next_surviving = []
    for rec in surviving:
        if rec["sequence"] in conflicting_seq_set:
            _reject(rec, "conflicting_structure_for_sequence", "conflicting_structure_for_sequence")
            continue
        next_surviving.append(rec)
    surviving = next_surviving
    _record_step("conflicting_structure_for_sequence", n_before, len(surviving))

    # Rule 8: Repeated sequences with identical target -> keep lexicographically smallest ID (orig_pos tie)
    n_before = len(surviving)
    seq_groups: dict[str, list[dict[str, Any]]] = {}
    for rec in surviving:
        seq_groups.setdefault(rec["sequence"], []).append(rec)

    retained_records: list[dict[str, Any]] = []
    for seq, group in seq_groups.items():
        group_sorted = sorted(group, key=lambda r: (r["rna_id"], r["orig_pos"]))
        winner = group_sorted[0]
        extra_collapsed = sum(r["exact_dup_absorbed"] for r in group_sorted) + (len(group_sorted) - 1)
        winner["duplicate_count"] = int(extra_collapsed)
        retained_records.append(winner)
        for loser in group_sorted[1:]:
            _reject(loser, "repeated_sequence_deduplication", f"canonical_id:{winner['rna_id']}")

    # Preserve original dataset order among retained records
    retained_records.sort(key=lambda r: r["orig_pos"])
    _record_step("repeated_sequence_deduplication", n_before, len(retained_records))

    # Rule 9: Derive provenance and properties; audit labels and S disagreement
    curated_rows: list[dict[str, Any]] = []
    missing_func_retained = 0
    for rec in retained_records:
        if rec["functional_annotation"] is None:
            missing_func_retained += 1
        props = derive_properties(rec)
        curated_rows.append(
            {
                "rna_id": rec["rna_id"],
                "sequence": rec["sequence"],
                "annotated_structure": rec["annotated_structure"],
                "structural_annotation": rec["structural_annotation"],
                "functional_annotation": rec["functional_annotation"],
                "source_db": props["source_db"],
                "length": props["length"],
                "gc_fraction": props["gc_fraction"],
                "pair_count": props["pair_count"],
                "paired_fraction": props["paired_fraction"],
                "stem_count": props["stem_count"],
                "duplicate_count": props["duplicate_count"],
            }
        )

    curated_df = pd.DataFrame(curated_rows, columns=CURATED_COLUMNS)
    if len(curated_df) == 0:
        curated_df = curated_df.astype(
            {
                "rna_id": "object",
                "sequence": "object",
                "annotated_structure": "object",
                "structural_annotation": "object",
                "functional_annotation": "object",
                "source_db": "object",
                "length": "int64",
                "gc_fraction": "float64",
                "pair_count": "int64",
                "paired_fraction": "float64",
                "stem_count": "int64",
                "duplicate_count": "int64",
            }
        )

    rejected_df = pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS)
    if len(rejected_df) > 0:
        rejected_df["length"] = rejected_df["length"].astype("Int64")
    else:
        rejected_df = rejected_df.astype(
            {
                "original_index": "int64",
                "rna_id": "object",
                "first_reason": "object",
                "rejection_detail": "object",
                "length": "Int64",
            }
        )

    if raw_count != len(curated_df) + len(rejected_df):
        raise AssertionError(
            f"Record accounting mismatch: raw={raw_count}, curated={len(curated_df)}, rejected={len(rejected_df)}"
        )

    audit = {
        "raw_count": int(raw_count),
        "curated_count": int(len(curated_df)),
        "rejected_count": int(len(rejected_df)),
        "summary_rows": summary_rows,
        "missing_functional_annotation_raw": int(n_missing_func_raw),
        "invalid_length_functional_annotation": int(invalid_func_len_count),
        "missing_functional_annotation_curated": int(missing_func_retained),
        "syntax_rejection_details": dict(syntax_detail_counts),
        "pair_rejection_details": dict(pair_detail_counts),
        "excluded_length_bins": {
            "<30": int(excluded_length_bins.get("<30", 0)),
            "121-200": int(excluded_length_bins.get("121-200", 0)),
            "201-300": int(excluded_length_bins.get("201-300", 0)),
            ">300": int(excluded_length_bins.get(">300", 0)),
        },
        "pre_filter_conflicting_ids": int(pre_filter_conflicting_ids),
        "pre_filter_conflicting_sequence_structures": int(pre_filter_conflicting_seq_structs),
    }

    return curated_df, audit, rejected_df


def compute_dataset_statistics(curated_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exploratory statistics on the full curated RNA cohort."""
    n_curated = int(len(curated_df))
    if n_curated == 0:
        return {"n_curated": 0}

    length_summary = compute_numeric_summary(curated_df["length"])
    gc_summary = compute_numeric_summary(curated_df["gc_fraction"])
    pair_count_summary = compute_numeric_summary(curated_df["pair_count"])
    paired_fraction_summary = compute_numeric_summary(curated_df["paired_fraction"])
    stem_count_summary = compute_numeric_summary(curated_df["stem_count"])

    # Length groups 30-60, 61-90, 91-120
    bins = {
        "30-60": int(((curated_df["length"] >= 30) & (curated_df["length"] <= 60)).sum()),
        "61-90": int(((curated_df["length"] >= 61) & (curated_df["length"] <= 90)).sum()),
        "91-120": int(((curated_df["length"] >= 91) & (curated_df["length"] <= 120)).sum()),
    }
    length_groups = {
        k: {"count": v, "fraction": float(v / n_curated)} for k, v in bins.items()
    }

    # Source DB distribution
    src_counts = curated_df["source_db"].value_counts()
    source_distribution = {
        str(k): {"count": int(v), "fraction": float(v / n_curated)}
        for k, v in src_counts.items()
    }

    # Structural annotation composition, unknown labels, and S vs actual paired disagreement
    label_counts: Counter[str] = Counter()
    total_nt = 0
    total_s_labeled = 0
    total_actual_paired = 0
    s_but_unpaired = 0
    paired_but_not_s = 0
    rnas_with_disagreement = 0

    for _, row in curated_df.iterrows():
        sa = str(row["structural_annotation"])
        ss = str(row["annotated_structure"])
        pairs = parse_pairs(ss)
        paired_sites = {i for i, _ in pairs} | {j for _, j in pairs}
        s_sites = {idx for idx, ch in enumerate(sa) if ch == "S"}

        label_counts.update(sa)
        total_nt += len(sa)
        total_s_labeled += len(s_sites)
        total_actual_paired += len(paired_sites)

        s_unp = len(s_sites - paired_sites)
        p_not_s = len(paired_sites - s_sites)
        s_but_unpaired += s_unp
        paired_but_not_s += p_not_s
        if s_unp > 0 or p_not_s > 0:
            rnas_with_disagreement += 1

    region_composition = {
        lbl: {
            "count": int(label_counts.get(lbl, 0)),
            "fraction": float(label_counts.get(lbl, 0) / total_nt) if total_nt else 0.0,
        }
        for lbl in sorted(label_counts.keys())
    }

    unknown_label_keys = sorted(lbl for lbl in label_counts if lbl not in KNOWN_REGION_LABELS)
    unknown_total = sum(label_counts[lbl] for lbl in unknown_label_keys)
    unknown_labels = {
        "labels": {
            lbl: {
                "count": int(label_counts[lbl]),
                "fraction": float(label_counts[lbl] / total_nt) if total_nt else 0.0,
            }
            for lbl in unknown_label_keys
        },
        "total_count": int(unknown_total),
        "total_fraction": float(unknown_total / total_nt) if total_nt else 0.0,
    }

    total_disagreeing = s_but_unpaired + paired_but_not_s
    s_disagreement = {
        "n_rnas_checked": n_curated,
        "n_rnas_with_disagreement": int(rnas_with_disagreement),
        "fraction_rnas_with_disagreement": float(rnas_with_disagreement / n_curated),
        "total_nucleotides": int(total_nt),
        "total_s_labeled_positions": int(total_s_labeled),
        "total_actual_paired_positions": int(total_actual_paired),
        "s_labeled_but_unpaired_positions": int(s_but_unpaired),
        "actual_paired_but_not_s_positions": int(paired_but_not_s),
        "total_disagreeing_positions": int(total_disagreeing),
        "disagreeing_position_fraction": float(total_disagreeing / total_nt) if total_nt else 0.0,
    }

    # Spearman correlation between GC fraction and paired fraction
    if n_curated >= 2 and curated_df["gc_fraction"].nunique() > 1 and curated_df["paired_fraction"].nunique() > 1:
        rho, p_val = spearmanr(curated_df["gc_fraction"], curated_df["paired_fraction"])
        spearman_result = {
            "sample_size": n_curated,
            "rho": None if np.isnan(rho) else float(rho),
            "p_value": None if np.isnan(p_val) else float(p_val),
        }
    else:
        spearman_result = {"sample_size": n_curated, "rho": None, "p_value": None}

    missing_func = int(curated_df["functional_annotation"].isna().sum())

    return {
        "n_curated": n_curated,
        "missing_functional_annotation_count": missing_func,
        "length": length_summary,
        "gc_fraction": gc_summary,
        "pair_count": pair_count_summary,
        "paired_fraction": paired_fraction_summary,
        "stem_count": stem_count_summary,
        "length_groups": length_groups,
        "source_db_distribution": source_distribution,
        "structural_annotation_composition": region_composition,
        "unknown_structural_annotation_labels": unknown_labels,
        "s_label_vs_actual_paired_disagreement": s_disagreement,
        "spearman_gc_vs_paired_fraction": spearman_result,
    }
