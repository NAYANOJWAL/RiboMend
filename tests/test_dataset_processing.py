"""Unit tests for dataset curation, property calculation, statistics, and source handling."""

import pandas as pd
import pytest

from src.dataset_processing import (
    KNOWN_SOURCE_DBS,
    compute_dataset_statistics,
    curate_dataset,
    derive_properties,
    derive_source_db,
)


def _make_rna(length: int = 30) -> tuple[str, str, str, str]:
    """Build a valid synthetic RNA with two 4-bp stems when length >= 30, or one 4-bp hairpin otherwise."""
    if length < 30:
        loop_len = length - 8
        seq = "GGGG" + ("A" * loop_len) + "CCCC"
        ss = "((((" + ("." * loop_len) + "))))"
        sa = "SSSS" + ("H" * loop_len) + "SSSS"
        return seq, ss, sa, "N" * length
    tail = length - 24
    seq = "GGGGAAAACCCC" + "ACGUAAAAACGU" + ("A" * tail)
    ss = "((((....))))" + "((((....))))" + ("." * tail)
    sa = "SSSSHHHHSSSS" + "SSSSHHHHSSSS" + ("E" * tail)
    return seq, ss, sa, "N" * length


def _row(rid: str | None, seq: str | None, ss: str, sa: str, fa: str | None = None) -> dict:
    return {
        "id": rid,
        "sequence": seq,
        "secondary_structure": ss,
        "structural_annotation": sa,
        "functional_annotation": fa,
    }


def test_derive_source_db():
    for db in KNOWN_SOURCE_DBS:
        assert derive_source_db(f"bpRNA_{db}_100") == db
    assert derive_source_db("bpRNA_UNKNOWN_100") == "unknown"
    assert derive_source_db("bpRNA_RFAM") == "unknown"
    assert derive_source_db("custom_100") == "unknown"
    assert derive_source_db("") == "unknown"


def test_derive_properties():
    seq, ss, _, _ = _make_rna(30)
    props = derive_properties(
        {
            "rna_id": "bpRNA_RFAM_100",
            "sequence": seq,
            "annotated_structure": ss,
            "duplicate_count": 2,
        }
    )
    assert props["length"] == 30
    assert props["gc_fraction"] == pytest.approx(12 / 30)
    assert props["pair_count"] == 8
    assert props["paired_fraction"] == pytest.approx(16 / 30)
    assert props["stem_count"] == 2
    assert props["duplicate_count"] == 2
    assert props["source_db"] == "RFAM"


def test_length_boundaries():
    df = pd.DataFrame(
        [
            _row("bpRNA_RFAM_29", *_make_rna(29)),
            _row("bpRNA_RFAM_30", *_make_rna(30)),
            _row("bpRNA_CRW_120", *_make_rna(120)),
            _row("bpRNA_CRW_121", *_make_rna(121)),
        ]
    )
    curated, audit, rejected = curate_dataset(df)
    assert list(curated["rna_id"]) == ["bpRNA_RFAM_30", "bpRNA_CRW_120"]
    assert list(rejected["rna_id"]) == ["bpRNA_RFAM_29", "bpRNA_CRW_121"]
    assert list(rejected["first_reason"]) == ["length_out_of_range", "length_out_of_range"]
    assert audit["excluded_length_bins"]["<30"] == 1
    assert audit["excluded_length_bins"]["121-200"] == 1


def test_curation_rejections_and_accounting():
    seq, ss, sa, fa = _make_rna(30)
    seq_alt = "GGGGAAAACCCCUGCA" + "AAAA" + "UGCA" + "A" * 6

    rows = [
        _row("bpRNA_RFAM_null", None, ss, sa, fa),
        _row("  ", seq, ss, sa, fa),
        _row("bpRNA_RFAM_badchar", "T" + seq[1:], ss, sa, fa),
        _row("bpRNA_RFAM_mismatch", seq, ss, sa[:-1], fa),
        _row("bpRNA_RFAM_pk", seq, "[" + ss[1:-1] + "]", sa, fa),
        _row("bpRNA_RFAM_unbal", seq, "." + ss[1:], sa, fa),
        _row("bpRNA_RFAM_nopair", seq, "." * 30, sa, fa),
        _row("bpRNA_RFAM_span3", "GAAC" + "A" * 26, "(..)" + "." * 26, sa, fa),
        _row("bpRNA_RFAM_badpair", "A" + seq[1:], ss, sa, fa),
        _row("bpRNA_RFAM_ok_nofunc", f" {seq.lower()} ", ss, sa, None),
        _row("bpRNA_UNKNOWN_ok", seq_alt, ss, sa, "NNN"),
    ]
    curated, audit, rejected = curate_dataset(pd.DataFrame(rows))

    assert audit["raw_count"] == 11
    assert audit["curated_count"] == 2
    assert audit["rejected_count"] == 9
    assert audit["raw_count"] == len(curated) + len(rejected)
    assert list(curated["rna_id"]) == ["bpRNA_RFAM_ok_nofunc", "bpRNA_UNKNOWN_ok"]
    assert curated["functional_annotation"].isna().all()
    assert list(curated["source_db"]) == ["RFAM", "unknown"]
    assert audit["invalid_length_functional_annotation"] == 1

    reasons = dict(zip(rejected["original_index"], rejected["first_reason"]))
    details = dict(zip(rejected["original_index"], rejected["rejection_detail"]))
    assert reasons == {
        0: "missing_required_fields",
        1: "missing_required_fields",
        2: "invalid_sequence_alphabet",
        3: "unequal_annotation_lengths",
        4: "invalid_structure_syntax",
        5: "invalid_structure_syntax",
        6: "invalid_pairs_or_unpaired",
        7: "invalid_pairs_or_unpaired",
        8: "invalid_pairs_or_unpaired",
    }
    assert details[4] == "unsupported structure symbol"
    assert details[5] == "unmatched closing bracket"
    assert details[6] == "no_pairs"
    assert details[7] == "pair_span_too_short"
    assert details[8] == "incompatible_base_pair"

    summary = audit["summary_rows"]
    assert summary[0]["n_before"] == 11
    assert summary[-1]["n_after"] == 2
    assert sum(row["n_removed"] for row in summary) == 9
    for i in range(len(summary) - 1):
        assert summary[i]["n_after"] == summary[i + 1]["n_before"]


def test_duplicate_and_conflicting_sequences():
    s30, ss30, sa30, fa30 = _make_rna(30)
    s31, ss31, sa31, fa31 = _make_rna(31)
    s32, ss32_1, sa32_1, fa32 = _make_rna(32)
    ss32_2 = "((((....))))" + "." * 20
    s33, ss33, sa33, fa33 = _make_rna(33)

    rows = [
        _row("bpRNA_RFAM_dup1", s30, ss30, sa30, fa30),
        _row("bpRNA_RFAM_dup1", s30, ss30, sa30, fa30),
        _row("bpRNA_CRW_conflict", s30, ss30, sa30, fa30),
        _row("bpRNA_CRW_conflict", s31, ss31, sa31, fa31),
        _row("bpRNA_PDB_c1", s32, ss32_1, sa32_1, fa32),
        _row("bpRNA_PDB_c2", s32, ss32_2, "SSSSHHHHSSSS" + "E" * 20, fa32),
        _row("bpRNA_SRP_09", s33, ss33, sa33, fa33),
        _row("bpRNA_SRP_01", s33, ss33, sa33, fa33),
    ]
    curated, audit, rejected = curate_dataset(pd.DataFrame(rows))

    assert list(curated["rna_id"]) == ["bpRNA_RFAM_dup1", "bpRNA_SRP_01"]
    assert dict(zip(curated["rna_id"], curated["duplicate_count"])) == {"bpRNA_RFAM_dup1": 1, "bpRNA_SRP_01": 1}
    assert audit["raw_count"] == 8
    assert audit["curated_count"] == 2

    reasons = dict(zip(rejected["original_index"], rejected["first_reason"]))
    assert reasons[1] == "exact_duplicate"
    assert reasons[2] == "conflicting_id"
    assert reasons[3] == "conflicting_id"
    assert reasons[4] == "conflicting_structure_for_sequence"
    assert reasons[5] == "conflicting_structure_for_sequence"
    assert reasons[6] == "repeated_sequence_deduplication"


def test_structural_annotation_x_and_unknown_labels():
    seq, ss, sa, fa = _make_rna(30)
    sa_with_x = sa[:-6] + "X" * 6
    sa_with_unknown = sa[:-6] + "Z" * 6

    curated_x, _, _ = curate_dataset(pd.DataFrame([_row("bpRNA_RFAM_x", seq, ss, sa_with_x, fa)]))
    stats_x = compute_dataset_statistics(curated_x)
    assert stats_x["structural_annotation_composition"]["X"]["count"] == 6
    assert stats_x["unknown_structural_annotation_labels"]["total_count"] == 0

    curated_z, _, _ = curate_dataset(pd.DataFrame([_row("bpRNA_RFAM_z", seq, ss, sa_with_unknown, fa)]))
    stats_z = compute_dataset_statistics(curated_z)
    assert stats_z["unknown_structural_annotation_labels"]["total_count"] == 6
    assert stats_z["unknown_structural_annotation_labels"]["labels"]["Z"]["count"] == 6
