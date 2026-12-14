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
KNOWN_REGION_LABELS = ("S", "H", "I", "B", "M", "E", "X")
LENGTH_BUCKETS = ("<30", "30-60", "61-90", "91-120", "121-200", "201-300", ">300")


def _is_blank(value: Any) -> bool:
    return value is None or pd.isna(value) or str(value).strip() == ""


def _clean_str(value: Any) -> str | None:
    return None if _is_blank(value) else str(value).strip()


def _length_bucket(length: int) -> str:
    for limit, label in (
        (30, "<30"),
        (61, "30-60"),
        (91, "61-90"),
        (121, "91-120"),
        (201, "121-200"),
        (301, "201-300"),
    ):
        if length < limit:
            return label
    return ">300"


def derive_source_db(rna_id: str) -> str:
    """Return a recognized bpRNA source database name, or 'unknown'."""
    if not isinstance(rna_id, str) or not rna_id.strip():
        return "unknown"
    parts = rna_id.strip().split("_")
    if parts[0] == "bpRNA" and len(parts) >= 3 and parts[1] in KNOWN_SOURCE_DBS and parts[2]:
        return parts[1]
    if parts[0] in KNOWN_SOURCE_DBS and len(parts) >= 2 and parts[1]:
        return parts[0]
    return "unknown"


def compute_stem_count(pairs: set[tuple[int, int]]) -> int:
    """Count maximal contiguous base-pair stacks."""
    return sum(1 for i, j in pairs if (i - 1, j + 1) not in pairs)


def compute_numeric_summary(values: pd.Series | np.ndarray | list[float | int]) -> dict[str, Any]:
    """Compute min, median, IQR, max, mean, and std for numeric values."""
    arr = np.asarray(list(values), dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {k: (0 if k == "count" else None) for k in ("count", "min", "q25", "median", "q75", "iqr", "max", "mean", "std")}
    q25, median, q75 = (float(v) for v in np.percentile(arr, [25, 50, 75]))
    return {
        "count": int(arr.size),
        "min": float(arr.min()),
        "q25": q25,
        "median": median,
        "q75": q75,
        "iqr": float(q75 - q25),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def derive_properties(record: dict[str, Any]) -> dict[str, Any]:
    """Calculate length, GC fraction, pair count, paired fraction, stem count, and source."""
    seq = str(record["sequence"]).strip().upper()
    ss = str(record.get("annotated_structure") or record.get("secondary_structure", "")).strip()
    if not seq:
        raise ValueError("sequence cannot be empty")
    pairs = parse_pairs(ss)
    length = len(seq)
    pair_count = len(pairs)
    rna_id = str(record.get("rna_id") or record.get("id") or "").strip()
    return {
        "length": length,
        "gc_fraction": float((seq.count("G") + seq.count("C")) / length),
        "pair_count": pair_count,
        "paired_fraction": float((2 * pair_count) / length),
        "stem_count": compute_stem_count(pairs),
        "duplicate_count": int(record.get("duplicate_count", 0)),
        "source_db": record.get("source_db") or derive_source_db(rna_id),
    }


def _repeat_stats(series: pd.Series) -> dict[str, int]:
    valid = series.dropna().astype(str)
    valid = valid[valid.str.strip() != ""]
    counts = valid.value_counts()
    repeated = counts[counts > 1]
    return {
        "extra_duplicate_rows": int(valid.duplicated().sum()),
        "distinct_values_repeated": int(len(repeated)),
        "total_rows_with_repeated_value": int(repeated.sum()),
    }


def audit_raw_dataset(
    frame: pd.DataFrame,
    *,
    provenance: dict[str, Any] | None = None,
    arrow_schema: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Audit raw dataset schema, missing/blank values, duplicates, conflicts, and lengths."""
    columns = list(frame.columns)
    missing = {c: int(frame[c].isna().sum()) for c in columns}
    blanks = {c: int((frame[c].dropna().astype(str).str.strip() == "").sum()) for c in columns}

    repeated_ids = _repeat_stats(frame["id"]) if "id" in frame else _repeat_stats(pd.Series(dtype=str))
    repeated_seqs = _repeat_stats(frame["sequence"]) if "sequence" in frame else _repeat_stats(pd.Series(dtype=str))

    conflicting_ids = {"distinct_conflicting_ids": 0, "total_rows_affected": 0}
    if "id" in frame and len(columns) > 1:
        sub = frame.loc[~frame["id"].isna()].copy()
        sub["_id"] = sub["id"].astype(str).str.strip()
        sub = sub[sub["_id"] != ""]
        n_unique = sub.drop_duplicates().groupby("_id").size()
        keys = n_unique[n_unique > 1].index
        conflicting_ids = {
            "distinct_conflicting_ids": int(len(keys)),
            "total_rows_affected": int(sub["_id"].isin(keys).sum()),
        }

    conflicting_structs = {"distinct_conflicting_sequences": 0, "total_rows_affected": 0}
    length_stats = compute_numeric_summary([])
    length_dist: dict[str, Any] = {"bins": {}, "percentiles": {}}
    if "sequence" in frame:
        seqs = frame["sequence"].dropna().astype(str)
        if "secondary_structure" in frame:
            sub_s = frame.loc[seqs.index, ["sequence", "secondary_structure"]].copy()
            sub_s["_seq"] = seqs
            sub_s["_ss"] = sub_s["secondary_structure"].fillna("").astype(str)
            n_ss = sub_s.groupby("_seq")["_ss"].nunique()
            keys = n_ss[n_ss > 1].index
            conflicting_structs = {
                "distinct_conflicting_sequences": int(len(keys)),
                "total_rows_affected": int(sub_s["_seq"].isin(keys).sum()),
            }

        lengths = seqs.str.len()
        length_stats = compute_numeric_summary(lengths)
        bucket_counts = Counter(_length_bucket(int(x)) for x in lengths)
        percentiles = {}
        if len(lengths) > 0:
            arr = lengths.to_numpy(dtype=float)
            percentiles = {f"p{p}": float(np.percentile(arr, p)) for p in (5, 10, 25, 50, 75, 90, 95, 99)}
        length_dist = {
            "bins": {b: int(bucket_counts.get(b, 0)) for b in LENGTH_BUCKETS},
            "percentiles": percentiles,
        }

    return {
        "provenance": provenance or {},
        "n_records": int(len(frame)),
        "n_columns": int(len(columns)),
        "columns": columns,
        "dtypes": {c: str(frame[c].dtype) for c in columns},
        "arrow_schema": arrow_schema,
        "missing_values_per_column": missing,
        "blank_values_per_column": blanks,
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "repeated_ids": repeated_ids,
        "repeated_sequences": repeated_seqs,
        "conflicting_ids": conflicting_ids,
        "identical_sequences_with_conflicting_structures": conflicting_structs,
        "sequence_length_stats": length_stats,
        "sequence_length_distribution": length_dist,
    }


def curate_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Apply ordered curation rules and return (curated_df, audit_dict, rejected_df)."""
    required = {"id", "sequence", "secondary_structure", "structural_annotation"}
    missing_cols = required - set(frame.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    has_func = "functional_annotation" in frame.columns
    records = []
    for pos, (orig_idx, row) in enumerate(frame.iterrows()):
        seq_raw = row["sequence"]
        records.append(
            {
                "orig_pos": pos,
                "original_index": orig_idx,
                "id_raw": row["id"],
                "seq_raw": seq_raw,
                "ss_raw": row["secondary_structure"],
                "sa_raw": row["structural_annotation"],
                "fa_raw": row["functional_annotation"] if has_func else None,
                "raw_length": None if pd.isna(seq_raw) else len(str(seq_raw).strip()),
            }
        )

    # Pre-filter conflict audit across non-blank IDs and sequences.
    pre_ids: dict[str, set[tuple[str, str, str]]] = {}
    pre_seqs: dict[str, set[str]] = {}
    for rec in records:
        if not _is_blank(rec["id_raw"]) and not _is_blank(rec["seq_raw"]):
            rid = str(rec["id_raw"]).strip()
            seq_u = str(rec["seq_raw"]).strip().upper()
            ss_s = "" if _is_blank(rec["ss_raw"]) else str(rec["ss_raw"]).strip()
            sa_s = "" if _is_blank(rec["sa_raw"]) else str(rec["sa_raw"]).strip()
            pre_ids.setdefault(rid, set()).add((seq_u, ss_s, sa_s))
            pre_seqs.setdefault(seq_u, set()).add(ss_s)

    rejected_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    surviving = records

    def run_filter(name: str, check_fn) -> None:
        nonlocal surviving
        n_before = len(surviving)
        kept = []
        for rec in surviving:
            detail = check_fn(rec)
            if detail is None:
                kept.append(rec)
            else:
                rejected_rows.append(
                    {
                        "original_index": rec["original_index"],
                        "rna_id": _clean_str(rec["id_raw"]),
                        "first_reason": name,
                        "rejection_detail": detail,
                        "length": rec.get("length", rec["raw_length"]),
                    }
                )
        surviving = kept
        summary_rows.append(
            {"filter_name": name, "n_before": n_before, "n_removed": n_before - len(kept), "n_after": len(kept)}
        )

    # 1. Missing/blank required fields; normalize surviving strings.
    missing_fa_raw = sum(1 for r in records if _is_blank(r["fa_raw"]))

    def _rule_required(rec: dict[str, Any]) -> str | None:
        missing = [
            k for k, col in (("id", "id_raw"), ("sequence", "seq_raw"), ("secondary_structure", "ss_raw"), ("structural_annotation", "sa_raw"))
            if _is_blank(rec[col])
        ]
        if missing:
            return f"missing:{','.join(missing)}"
        rec["rna_id"] = str(rec["id_raw"]).strip()
        rec["sequence"] = str(rec["seq_raw"]).strip().upper()
        rec["annotated_structure"] = str(rec["ss_raw"]).strip()
        rec["structural_annotation"] = str(rec["sa_raw"]).strip()
        rec["functional_annotation"] = _clean_str(rec["fa_raw"])
        rec["length"] = len(rec["sequence"])
        return None

    run_filter("missing_required_fields", _rule_required)

    # 2. A/C/G/U alphabet only.
    def _rule_alphabet(rec: dict[str, Any]) -> str | None:
        seq = rec["sequence"]
        if not seq or not set(seq).issubset(VALID_BASES):
            return f"non_acgu:{''.join(sorted(set(seq) - VALID_BASES))}"
        return None

    run_filter("invalid_sequence_alphabet", _rule_alphabet)

    # 3. Equal sequence, structure, and structural annotation lengths.
    invalid_fa_len = 0

    def _rule_lengths(rec: dict[str, Any]) -> str | None:
        nonlocal invalid_fa_len
        L = rec["length"]
        if len(rec["annotated_structure"]) != L or len(rec["structural_annotation"]) != L:
            return "length_mismatch"
        if rec["functional_annotation"] is not None and len(rec["functional_annotation"]) != L:
            rec["functional_annotation"] = None
            invalid_fa_len += 1
        return None

    run_filter("unequal_annotation_lengths", _rule_lengths)

    # 4. Ordinary dot-bracket syntax via parse_pairs().
    syntax_details: Counter[str] = Counter()

    def _rule_syntax(rec: dict[str, Any]) -> str | None:
        try:
            rec["pairs"] = parse_pairs(rec["annotated_structure"])
            return None
        except ValueError as exc:
            detail = str(exc)
            syntax_details[detail] += 1
            return detail

    run_filter("invalid_structure_syntax", _rule_syntax)

    # 5. Pair presence, minimum span (j - i > 3), and allowed base-pair compatibility.
    pair_details: Counter[str] = Counter()

    def _rule_pairs(rec: dict[str, Any]) -> str | None:
        pairs, seq = rec["pairs"], rec["sequence"]
        if not pairs:
            detail = "no_pairs"
        elif any(j - i <= 3 for i, j in pairs):
            detail = "pair_span_too_short"
        elif any((seq[i] + seq[j]) not in VALID_PAIRS for i, j in pairs):
            detail = "incompatible_base_pair"
        else:
            return None
        pair_details[detail] += 1
        return detail

    run_filter("invalid_pairs_or_unpaired", _rule_pairs)

    # 6. Supported sequence length range 30-120 nt inclusive.
    min_len, max_len = PRIMARY_RANGE
    excl_len_bins: Counter[str] = Counter()

    def _rule_len_range(rec: dict[str, Any]) -> str | None:
        L = rec["length"]
        if min_len <= L <= max_len:
            return None
        bucket = _length_bucket(L)
        excl_len_bins[bucket] += 1
        return f"length_bin:{bucket}"

    run_filter("length_out_of_range", _rule_len_range)

    # 7. Exact duplicates.
    seen_exact: dict[tuple, dict[str, Any]] = {}

    def _rule_exact_dup(rec: dict[str, Any]) -> str | None:
        key = (
            rec["rna_id"],
            rec["sequence"],
            rec["annotated_structure"],
            rec["structural_annotation"],
            rec["functional_annotation"],
        )
        if key in seen_exact:
            seen_exact[key]["exact_dup_absorbed"] += 1
            return "exact_duplicate"
        rec["exact_dup_absorbed"] = 0
        seen_exact[key] = rec
        return None

    run_filter("exact_duplicate", _rule_exact_dup)

    # 8. Remaining conflicting IDs.
    id_counts = Counter(r["rna_id"] for r in surviving)
    conflict_ids = {rid for rid, cnt in id_counts.items() if cnt > 1}
    run_filter("conflicting_id", lambda r: "conflicting_id" if r["rna_id"] in conflict_ids else None)

    # 9. Identical sequences with conflicting annotated structures.
    seq_structs: dict[str, set[str]] = {}
    for rec in surviving:
        seq_structs.setdefault(rec["sequence"], set()).add(rec["annotated_structure"])
    conflict_seqs = {s for s, ss_set in seq_structs.items() if len(ss_set) > 1}
    run_filter(
        "conflicting_structure_for_sequence",
        lambda r: "conflicting_structure_for_sequence" if r["sequence"] in conflict_seqs else None,
    )

    # 10. Repeated sequences with identical structures -> retain lexicographically smallest ID.
    groups: dict[str, list[dict[str, Any]]] = {}
    for rec in surviving:
        groups.setdefault(rec["sequence"], []).append(rec)

    winners: dict[int, str] = {}
    for group in groups.values():
        group_sorted = sorted(group, key=lambda r: (r["rna_id"], r["orig_pos"]))
        winner = group_sorted[0]
        winner["duplicate_count"] = sum(r["exact_dup_absorbed"] for r in group_sorted) + (len(group_sorted) - 1)
        winners[winner["orig_pos"]] = ""
        for loser in group_sorted[1:]:
            winners[loser["orig_pos"]] = winner["rna_id"]

    run_filter(
        "repeated_sequence_deduplication",
        lambda r: None if winners[r["orig_pos"]] == "" else f"canonical_id:{winners[r['orig_pos']]}",
    )

    # Derive final properties in preserved original row order.
    curated_rows = []
    missing_fa_curated = 0
    for rec in surviving:
        if rec["functional_annotation"] is None:
            missing_fa_curated += 1
        props = derive_properties(rec)
        curated_rows.append(
            {
                "rna_id": rec["rna_id"],
                "sequence": rec["sequence"],
                "annotated_structure": rec["annotated_structure"],
                "structural_annotation": rec["structural_annotation"],
                "functional_annotation": rec["functional_annotation"],
                **props,
            }
        )

    curated_df = pd.DataFrame(curated_rows, columns=CURATED_COLUMNS)
    if curated_df.empty:
        curated_df = curated_df.astype(
            {
                "length": "int64",
                "gc_fraction": "float64",
                "pair_count": "int64",
                "paired_fraction": "float64",
                "stem_count": "int64",
                "duplicate_count": "int64",
            }
        )

    rejected_df = pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS)
    rejected_df["length"] = rejected_df["length"].astype("Int64")
    if rejected_df.empty:
        rejected_df["original_index"] = rejected_df["original_index"].astype("int64")

    if len(frame) != len(curated_df) + len(rejected_df):
        raise AssertionError("Record accounting mismatch: raw != curated + rejected")

    audit = {
        "raw_count": int(len(frame)),
        "curated_count": int(len(curated_df)),
        "rejected_count": int(len(rejected_df)),
        "summary_rows": summary_rows,
        "missing_functional_annotation_raw": int(missing_fa_raw),
        "invalid_length_functional_annotation": int(invalid_fa_len),
        "missing_functional_annotation_curated": int(missing_fa_curated),
        "syntax_rejection_details": dict(syntax_details),
        "pair_rejection_details": dict(pair_details),
        "excluded_length_bins": {b: int(excl_len_bins.get(b, 0)) for b in ("<30", "121-200", "201-300", ">300")},
        "pre_filter_conflicting_ids": sum(1 for v in pre_ids.values() if len(v) > 1),
        "pre_filter_conflicting_sequence_structures": sum(1 for v in pre_seqs.values() if len(v) > 1),
    }
    return curated_df, audit, rejected_df


def compute_dataset_statistics(curated_df: pd.DataFrame) -> dict[str, Any]:
    """Compute exploratory statistics across all curated RNAs."""
    n = int(len(curated_df))
    if n == 0:
        return {"n_curated": 0}

    length_groups = {
        label: {"count": (cnt := int(((curated_df["length"] >= lo) & (curated_df["length"] <= hi)).sum())), "fraction": float(cnt / n)}
        for label, lo, hi in (("30-60", 30, 60), ("61-90", 61, 90), ("91-120", 91, 120))
    }

    source_distribution = {
        str(k): {"count": int(v), "fraction": float(v / n)}
        for k, v in curated_df["source_db"].value_counts().items()
    }

    label_counts: Counter[str] = Counter()
    total_nt = total_s = total_paired = s_unpaired = paired_not_s = rnas_disagree = 0
    for sa, ss in zip(curated_df["structural_annotation"], curated_df["annotated_structure"]):
        pairs = parse_pairs(str(ss))
        paired_sites = {i for i, _ in pairs} | {j for _, j in pairs}
        s_sites = {idx for idx, ch in enumerate(str(sa)) if ch == "S"}

        label_counts.update(str(sa))
        total_nt += len(str(sa))
        total_s += len(s_sites)
        total_paired += len(paired_sites)

        s_u = len(s_sites - paired_sites)
        p_ns = len(paired_sites - s_sites)
        s_unpaired += s_u
        paired_not_s += p_ns
        if s_u or p_ns:
            rnas_disagree += 1

    region_composition = {
        lbl: {"count": int(cnt), "fraction": float(cnt / total_nt) if total_nt else 0.0}
        for lbl, cnt in sorted(label_counts.items())
    }
    unknown_keys = sorted(lbl for lbl in label_counts if lbl not in KNOWN_REGION_LABELS)
    unknown_total = sum(label_counts[lbl] for lbl in unknown_keys)
    unknown_labels = {
        "labels": {lbl: region_composition[lbl] for lbl in unknown_keys},
        "total_count": int(unknown_total),
        "total_fraction": float(unknown_total / total_nt) if total_nt else 0.0,
    }

    total_disagree = s_unpaired + paired_not_s
    s_disagreement = {
        "n_rnas_checked": n,
        "n_rnas_with_disagreement": int(rnas_disagree),
        "fraction_rnas_with_disagreement": float(rnas_disagree / n),
        "total_nucleotides": int(total_nt),
        "total_s_labeled_positions": int(total_s),
        "total_actual_paired_positions": int(total_paired),
        "s_labeled_but_unpaired_positions": int(s_unpaired),
        "actual_paired_but_not_s_positions": int(paired_not_s),
        "total_disagreeing_positions": int(total_disagree),
        "disagreeing_position_fraction": float(total_disagree / total_nt) if total_nt else 0.0,
    }

    if n >= 2 and curated_df["gc_fraction"].nunique() > 1 and curated_df["paired_fraction"].nunique() > 1:
        rho, p_val = spearmanr(curated_df["gc_fraction"], curated_df["paired_fraction"])
        spearman_result = {
            "sample_size": n,
            "rho": None if np.isnan(rho) else float(rho),
            "p_value": None if np.isnan(p_val) else float(p_val),
        }
    else:
        spearman_result = {"sample_size": n, "rho": None, "p_value": None}

    return {
        "n_curated": n,
        "missing_functional_annotation_count": int(curated_df["functional_annotation"].isna().sum()),
        "length": compute_numeric_summary(curated_df["length"]),
        "gc_fraction": compute_numeric_summary(curated_df["gc_fraction"]),
        "pair_count": compute_numeric_summary(curated_df["pair_count"]),
        "paired_fraction": compute_numeric_summary(curated_df["paired_fraction"]),
        "stem_count": compute_numeric_summary(curated_df["stem_count"]),
        "length_groups": length_groups,
        "source_db_distribution": source_distribution,
        "structural_annotation_composition": region_composition,
        "unknown_structural_annotation_labels": unknown_labels,
        "s_label_vs_actual_paired_disagreement": s_disagreement,
        "spearman_gc_vs_paired_fraction": spearman_result,
    }
