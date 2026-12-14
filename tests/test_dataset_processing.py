"""Unit tests for dataset curation, property calculation, and rejection accounting."""

import pandas as pd
import pytest

from src.dataset_processing import curate_dataset, derive_properties


def _make_valid_seq(length: int = 30) -> tuple[str, str, str, str]:
    """Construct a synthetic valid RNA of exact length >= 30 with two stems."""
    if length < 30:
        # Simple 1-stem hairpin for boundary failure tests
        stem = "G" * 5
        c_stem = "C" * 5
        loop = "A" * (length - 10)
        seq = stem + loop + c_stem
        ss = "(" * 5 + "." * len(loop) + ")" * 5
        sa = "S" * 5 + "H" * len(loop) + "S" * 5
        fa = "N" * length
        return seq, ss, sa, fa
    # Two-stem structure: 5bp stem + 6nt hairpin + 4nt unpaired + 4bp stem + 5nt hairpin + remaining E
    part1 = "GGGGC" + "AAAAAA" + "GCCCC"  # 16 nt, 5 pairs
    part2 = "AAAA"  # 4 nt exterior
    part3 = "ACGU" + "AAAAA" + "ACGU"  # 13 nt? wait: A-U, C-G, G-C, U-A -> ACGU pairs with ACGU reversed = ACGU!
    # Wait: (0,12): A-U, (1,11): C-G, (2,10): G-C, (3,9): U-A -> ACGU + AAAAA + ACGU is 13 nt? 4+5+4=13, 16+4+13=33
    # Let's build parameterized exact length >= 30 cleanly:
    # Stem 1: GGGG (4) + AAAA (4) + CCCC (4) -> 12 nt, pairs (0,11),(1,10),(2,9),(3,8)
    # Stem 2: ACGU (4) + AAAA (4) + ACGU (4) -> 12 nt, pairs (12,23),(13,22),(14,21),(15,20)
    # Remaining: length - 24 'A's as exterior 'E'
    rem = length - 24
    seq = "GGGGAAAACCCC" + "ACGUAAAAACGU" + ("A" * rem)
    ss = "((((....))))" + "((((....))))" + ("." * rem)
    sa = "SSSSHHHHSSSS" + "SSSSHHHHSSSS" + ("E" * rem)
    fa = "N" * length
    return seq, ss, sa, fa


def _row(
    rid: str,
    seq: str,
    ss: str,
    sa: str,
    fa: str | None = None,
) -> dict:
    return {
        "id": rid,
        "sequence": seq,
        "secondary_structure": ss,
        "structural_annotation": sa,
        "functional_annotation": fa,
    }


def test_derive_properties_independent_values():
    # 30 nt: 4 G + 4 C + 2 G + 2 C = 12 G/C -> 12/30 = 0.4
    seq, ss, sa, fa = _make_valid_seq(30)
    # Count GC manually: GGGG(4) + CCCC(4) + C(1)+G(1)+C(1)+G(1) = 12; 12/30 = 0.4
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
    assert props["paired_fraction"] == pytest.approx((2 * 8) / 30)
    assert props["stem_count"] == 2
    assert props["duplicate_count"] == 2
    assert props["source_db"] == "RFAM"


def test_length_boundaries():
    s29, ss29, sa29, fa29 = _make_valid_seq(29)
    s30, ss30, sa30, fa30 = _make_valid_seq(30)
    s120, ss120, sa120, fa120 = _make_valid_seq(120)
    s121, ss121, sa121, fa121 = _make_valid_seq(121)

    df = pd.DataFrame(
        [
            _row("bpRNA_RFAM_29", s29, ss29, sa29, fa29),
            _row("bpRNA_RFAM_30", s30, ss30, sa30, fa30),
            _row("bpRNA_CRW_120", s120, ss120, sa120, fa120),
            _row("bpRNA_CRW_121", s121, ss121, sa121, fa121),
        ]
    )
    curated, audit, rejected = curate_dataset(df)
    assert list(curated["rna_id"]) == ["bpRNA_RFAM_30", "bpRNA_CRW_120"]
    assert list(rejected["rna_id"]) == ["bpRNA_RFAM_29", "bpRNA_CRW_121"]
    assert list(rejected["first_reason"]) == ["length_out_of_range", "length_out_of_range"]
    assert audit["excluded_length_bins"]["<30"] == 1
    assert audit["excluded_length_bins"]["121-200"] == 1


def test_curation_rejections_and_ordered_accounting():
    s30, ss30, sa30, fa30 = _make_valid_seq(30)

    # Invalid alphabet (T instead of U, lowercase/whitespace trimmed before check)
    seq_t = "T" + s30[1:]
    # Unequal annotation lengths
    sa_short = sa30[:-1]
    # Pseudoknot symbol
    ss_pk = "[" + ss30[1:-1] + "]"
    # Unbalanced brackets
    ss_unbal = "(" + ss30[1:]
    # No pairs
    ss_nopair = "." * 30
    # Short span j - i <= 3: e.g. pair at (0, 3) -> j - i = 3
    ss_shortspan = "(..)" + "." * 26
    seq_shortspan = "GAA" + "C" + "A" * 26
    # Incompatible base pair: A-A at (0, 11)
    seq_badpair = "A" + s30[1:]
    # Valid with missing functional annotation and invalid-length functional annotation
    # Note: lowercase + outer whitespace should be accepted after normalization
    rows = [
        _row("bpRNA_RFAM_null_seq", None, ss30, sa30, fa30),  # 0: missing_required_fields
        _row("  ", s30, ss30, sa30, fa30),  # 1: blank id -> missing_required_fields
        _row("bpRNA_RFAM_bad_char", seq_t, ss30, sa30, fa30),  # 2: invalid_sequence_alphabet
        _row("bpRNA_RFAM_len_mismatch", s30, ss30, sa_short, fa30),  # 3: unequal_annotation_lengths
        _row("bpRNA_RFAM_pk", s30, ss_pk, sa30, fa30),  # 4: invalid_structure_syntax
        _row("bpRNA_RFAM_unbal", s30, ss_unbal, sa30, fa30),  # 5: invalid_structure_syntax
        _row("bpRNA_RFAM_nopair", s30, ss_nopair, sa30, fa30),  # 6: invalid_pairs_or_unpaired
        _row("bpRNA_RFAM_span3", seq_shortspan, ss_shortspan, sa30, fa30),  # 7: invalid_pairs_or_unpaired
        _row("bpRNA_RFAM_badpair", seq_badpair, ss30, sa30, fa30),  # 8: invalid_pairs_or_unpaired
        _row("bpRNA_RFAM_ok_nofunc", f"  {s30.lower()} ", ss30, sa30, None),  # 9: valid, missing func
        _row("custom_ok_badfunc_len", "GGGGAAAACCCC" + "UGCA" + "AAAA" + "UGCA" + "A" * 6, ss30, sa30, "NNN"),  # 10: valid, invalid func len -> null
    ]

    df = pd.DataFrame(rows)
    curated, audit, rejected = curate_dataset(df)

    assert audit["raw_count"] == 11
    assert audit["curated_count"] == 2
    assert audit["rejected_count"] == 9
    assert audit["raw_count"] == audit["curated_count"] + audit["rejected_count"]

    assert list(curated["rna_id"]) == ["bpRNA_RFAM_ok_nofunc", "custom_ok_badfunc_len"]
    assert curated["functional_annotation"].isna().all()
    assert list(curated["source_db"]) == ["RFAM", "unknown"]
    assert audit["invalid_length_functional_annotation"] == 1

    # Verify summary rows telescope properly
    summary = audit["summary_rows"]
    assert summary[0]["n_before"] == 11
    assert summary[-1]["n_after"] == 2
    assert sum(row["n_removed"] for row in summary) == 9
    for i in range(len(summary) - 1):
        assert summary[i]["n_after"] == summary[i + 1]["n_before"]


def test_duplicate_and_conflicting_sequences():
    s30_a, ss30_a, sa30_a, fa30_a = _make_valid_seq(30)
    # Another distinct valid sequence of length 31
    s31_b, ss31_b, sa31_b, fa31_b = _make_valid_seq(31)
    # A third valid sequence of length 32 with two different structures
    s32_c, ss32_c1, sa32_c1, fa32_c = _make_valid_seq(32)
    # Alternative valid compatible structure on s32_c (only stem 1, stem 2 unpaired)
    ss32_c2 = "((((....))))" + "." * 20
    sa32_c2 = "SSSSHHHHSSSS" + "E" * 20

    # A fourth valid sequence of length 33 for repeated-sequence lexicographical tie-break
    s33_d, ss33_d, sa33_d, fa33_d = _make_valid_seq(33)

    rows = [
        # Exact duplicate pair
        _row("bpRNA_RFAM_dup1", s30_a, ss30_a, sa30_a, fa30_a),
        _row("bpRNA_RFAM_dup1", s30_a, ss30_a, sa30_a, fa30_a),
        # Conflicting ID: same ID, different sequences
        _row("bpRNA_CRW_conflict", s30_a, ss30_a, sa30_a, fa30_a),
        _row("bpRNA_CRW_conflict", s31_b, ss31_b, sa31_b, fa31_b),
        # Conflicting target structures for identical sequence s32_c
        _row("bpRNA_PDB_c1", s32_c, ss32_c1, sa32_c1, fa32_c),
        _row("bpRNA_PDB_c2", s32_c, ss32_c2, sa32_c2, fa32_c),
        # Repeated sequence with identical target: keep lexicographically smallest ID (bpRNA_SRP_01)
        _row("bpRNA_SRP_09", s33_d, ss33_d, sa33_d, fa33_d),
        _row("bpRNA_SRP_01", s33_d, ss33_d, sa33_d, fa33_d),
    ]

    df = pd.DataFrame(rows)
    curated, audit, rejected = curate_dataset(df)

    # Note: bpRNA_CRW_conflict row 2 has s30_a (rejected at 7b), so s30_a survives via bpRNA_RFAM_dup1!
    # s32_c is rejected completely at 7c.
    # s33_d survives with bpRNA_SRP_01 and duplicate_count = 1.
    assert list(curated["rna_id"]) == ["bpRNA_RFAM_dup1", "bpRNA_SRP_01"]
    dup_map = dict(zip(curated["rna_id"], curated["duplicate_count"]))
    assert dup_map["bpRNA_RFAM_dup1"] == 1
    assert dup_map["bpRNA_SRP_01"] == 1

    assert audit["raw_count"] == 8
    assert audit["curated_count"] == 2
    assert audit["rejected_count"] == 6

    reasons = dict(zip(rejected["original_index"], rejected["first_reason"]))
    assert reasons[1] == "exact_duplicate"
    assert reasons[2] == "conflicting_id"
    assert reasons[3] == "conflicting_id"
    assert reasons[4] == "conflicting_structure_for_sequence"
    assert reasons[5] == "conflicting_structure_for_sequence"
    assert reasons[6] == "repeated_sequence_deduplication"
