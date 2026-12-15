"""Unit and integration tests for mutation analysis, cohort splitting, case setup, and disruption."""

from itertools import product
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import RNA

from scripts.run_benchmark import main as benchmark_main, run_cases
from src.mutation_analysis import (
    ALLOWED_ORDERED_PAIRS,
    RECOVERY_CASE_COLUMNS,
    analyze_disruption,
    apply_mutations,
    assign_cohort_split,
    build_cases,
    compatibility_lower_bound,
    scan_mutations,
    select_initiating_mutations,
    summarize_scan,
    validate_and_join_profiles,
)
from src.structure_analysis import compare_pairs, fold_mfe, parse_pairs

SYN_REF = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
SYN_REF_SS = ("(" * 8) + ("." * 14) + (")" * 8)


def _make_valid_rna(length: int = 30, tag: str = "A") -> tuple[str, str, str]:
    """Build a valid synthetic RNA (30-120 nt) with distinct sequences via tail variation."""
    tail = length - 24
    # Vary first unpaired tail positions deterministically with tag while preserving A/C/G/U alphabet.
    filler = (tag * tail)[:tail]
    seq = "GGGGAAAACCCC" + "ACGUAAAAACGU" + filler
    ss = "((((....))))" + "((((....))))" + ("." * tail)
    sa = "SSSSHHHHSSSS" + "SSSSHHHHSSSS" + ("E" * tail)
    return seq, ss, sa


# --- apply_mutations tests ---


def test_apply_mutations_valid():
    assert apply_mutations(SYN_REF, []) == SYN_REF
    mut1 = apply_mutations(SYN_REF, [(2, "A")])
    assert len(mut1) == len(SYN_REF)
    assert mut1[2] == "A"
    assert mut1[:2] == SYN_REF[:2] and mut1[3:] == SYN_REF[3:]

    mut2 = apply_mutations(SYN_REF, [(2, "A"), (27, "U")])
    assert mut2[2] == "A" and mut2[27] == "U"
    assert sum(a != b for a, b in zip(SYN_REF, mut2)) == 2


@pytest.mark.parametrize(
    "bad_edits",
    [
        [(True, "A")],
        [(2.0, "A")],
        [(-1, "A")],
        [(30, "A")],
        [(2, "A"), (2, "C")],
        [(2, "G")],  # unchanged base
        [(2, "T")],  # non-ACGU
        [(2, "a")],  # lowercase not normalized
        [(2, "AA")],  # insertion
        [(2, "")],  # deletion
        "G3A",
        [(2,)],
    ],
)
def test_apply_mutations_rejects_invalid_edits(bad_edits):
    with pytest.raises(ValueError):
        apply_mutations(SYN_REF, bad_edits)  # type: ignore[arg-type]


def test_apply_mutations_rejects_invalid_sequence():
    with pytest.raises(ValueError):
        apply_mutations("T" * 30, [(0, "A")])
    with pytest.raises(ValueError):
        apply_mutations("A" * 29, [(0, "C")])


# --- scan_mutations and summarize_scan tests ---


def test_scan_mutations_enumeration_fake_folder_and_errors():
    seq, ann_ss, sa = _make_valid_rna(30, "A")
    # Distinct reference MFE vs annotated structure to prove comparison uses reference MFE.
    ref_mfe_ss = "((((....))))" + ("." * 18)
    sa_custom = sa[:-1] + "Z"  # unsupported label becomes 'unknown'

    fold_calls: list[str] = []

    stem_sites = {0, 1, 2, 3, 8, 9, 10, 11}

    def fake_folder(s: str) -> dict:
        fold_calls.append(s)
        if s == seq:
            return {"structure": ref_mfe_ss, "mfe": -5.0}
        if s[0] == "A":
            raise RuntimeError("mutant fail")
        # Return all-dot when stem is altered or at pos 30->C so pairs stay valid.
        if any(s[i] != seq[i] for i in stem_sites) or s[29] == "C":
            return {"structure": "." * 30, "mfe": 0.0}
        return {"structure": ref_mfe_ss, "mfe": -4.5}

    rows = scan_mutations(seq, rna_id="bpRNA_RFAM_1", structural_annotation=sa_custom, folder=fake_folder)
    assert len(rows) == 3 * 30
    assert len(fold_calls) == 1 + (3 * 30)
    assert len(set(fold_calls[1:])) == 3 * 30
    assert all(r["alt_base"] != r["ref_base"] for r in rows)
    assert rows[0]["position"] == 1 and rows[-1]["position"] == 30
    assert rows[0]["paired_in_mfe"] is True
    assert rows[12 * 3]["paired_in_mfe"] is False
    assert rows[0]["region_label"] == "S"
    assert rows[-1]["region_label"] == "unknown"

    # Failed row (pos 1 mutated to A) has null metrics.
    err_row = rows[0]
    assert err_row["alt_base"] == "A"
    assert err_row["fold_status"] == "error"
    assert err_row["error"] == "mutant fail"
    assert err_row["distance"] is None and err_row["f1"] is None and err_row["delta_mfe"] is None

    # Disrupted row (pos 30 mutated to C -> all dots -> distance 4, delta_mfe +5.0).
    dot_row = [r for r in rows if r["position"] == 30 and r["alt_base"] == "C"][0]
    assert dot_row["distance"] == 4
    assert dot_row["f1"] == pytest.approx(0.0)
    assert dot_row["delta_mfe"] == pytest.approx(5.0)

    summary = summarize_scan(rows, length=30)
    assert summary["expected_attempts"] == 90
    assert summary["n_failed"] == 1
    assert summary["n_success"] == 89
    # 8*3 - 1 = 23 valid stem mutants + pos 30->C = 24 disruptive mutants.
    assert summary["n_disruptive"] == 24
    assert summary["fraction_disruptive"] == pytest.approx(24 / 89)

    # All-failed scan summary handles undefined denominators as None.
    all_err = [{**r, "fold_status": "error", "distance": None} for r in rows]
    err_summary = summarize_scan(all_err, length=30)
    assert err_summary["n_success"] == 0
    assert err_summary["fraction_disruptive"] is None
    assert err_summary["mean_norm_distance"] is None
    assert err_summary["median_norm_distance"] is None


def test_scan_mutations_reuses_supplied_profile_and_all_dot_reference():
    seq = "A" * 30
    calls = 0

    def counting_folder(s: str) -> dict:
        nonlocal calls
        calls += 1
        return {"structure": "." * 30, "mfe": 0.0}

    rows = scan_mutations(seq, reference_structure="." * 30, reference_energy=0.0, folder=counting_folder)
    assert len(rows) == 90
    assert calls == 90  # reference not re-folded
    assert all(r["paired_in_mfe"] is False for r in rows)


def test_scan_mutations_real_viennarna_integration():
    rows = scan_mutations(SYN_REF, rna_id="syn_1")
    assert len(rows) == 90
    assert all(r["fold_status"] == "ok" for r in rows)
    g3a = [r for r in rows if r["position"] == 3 and r["alt_base"] == "A"][0]
    assert g3a["mutated_structure"] == "((.(((((..............))))))).".replace("", "")
    assert g3a["distance"] == 5


# --- Split, eligibility, and case setup tests ---


def test_split_and_cases_determinism_exclusions_and_no_unpaired():
    # Build synthetic cohort across sources/lengths + 1 all-dot MFE + 1 failed profile.
    specs = [
        ("bpRNA_RFAM_01", 32, "A", "RFAM", "ok", "((((....))))" + ("." * 20)),
        ("bpRNA_RFAM_02", 34, "C", "RFAM", "ok", "((((....))))" + ("." * 22)),
        ("bpRNA_RFAM_03", 36, "G", "RFAM", "ok", "((((....))))" + ("." * 24)),
        ("bpRNA_RFAM_04", 38, "U", "RFAM", "ok", "((((....))))" + ("." * 26)),
        ("bpRNA_RFAM_05", 40, "AC", "RFAM", "ok", "((((....))))" + ("." * 28)),
        ("bpRNA_PDB_99", 70, "AG", "PDB", "ok", "((((....))))" + ("." * 58)),  # singleton -> evaluation
        ("bpRNA_CRW_dot", 30, "A", "CRW", "ok", "." * 30),  # excluded: all-dot MFE
        ("bpRNA_CRW_err", 31, "C", "CRW", "error", None),  # excluded: fold failure
    ]
    rec_rows, prof_rows = [], []
    for rid, length, tag, src, status, pred_ss in specs:
        seq, ann_ss, sa = _make_valid_rna(length, tag)
        rec_rows.append(
            {
                "rna_id": rid,
                "sequence": seq,
                "annotated_structure": ann_ss,
                "structural_annotation": sa,
                "functional_annotation": None,
                "source_db": src,
            }
        )
        if status == "ok":
            cmp_r = compare_pairs(parse_pairs(ann_ss), parse_pairs(pred_ss))
            prof_rows.append(
                {
                    "rna_id": rid,
                    "reference_mfe_structure": pred_ss,
                    "reference_mfe_energy": -5.0,
                    "annotated_distance": cmp_r["distance"],
                    "annotated_f1": cmp_r["f1"],
                    "fold_status": "ok",
                    "error": None,
                }
            )
        else:
            prof_rows.append(
                {
                    "rna_id": rid,
                    "reference_mfe_structure": None,
                    "reference_mfe_energy": None,
                    "annotated_distance": None,
                    "annotated_f1": None,
                    "fold_status": "error",
                    "error": "fold failed",
                }
            )

    records_df = pd.DataFrame(rec_rows)
    profiles_df = pd.DataFrame(prof_rows)

    joined, elig = validate_and_join_profiles(records_df, profiles_df)
    assert elig["n_total"] == 8
    assert elig["n_eligible"] == 6
    assert elig["exclusions"] == {
        "reference_fold_failed": 1,
        "all_dot_reference_mfe": 1,
        "no_unpaired_reference_mfe": 0,
    }

    eligible = joined[joined["recovery_eligible"]].reset_index(drop=True)
    manifest1, split_sum = assign_cohort_split(eligible)
    assert split_sum["actual_development"] + split_sum["actual_evaluation"] == 6
    assert set(manifest1.loc[manifest1["rna_id"] == "bpRNA_PDB_99", "split"]) == {"evaluation"}
    assert set(manifest1["rna_id"]) == set(eligible["rna_id"])

    # Shuffling input rows must produce identical split manifest and case schedule.
    shuf_rec = records_df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    shuf_prof = profiles_df.sample(frac=1.0, random_state=11).reset_index(drop=True)
    joined2, _ = validate_and_join_profiles(shuf_rec, shuf_prof)
    manifest2, _ = assign_cohort_split(joined2[joined2["recovery_eligible"]].reset_index(drop=True))
    pd.testing.assert_frame_equal(manifest1, manifest2)

    # Build cases with controlled folder producing D0=0 (unpaired mutant of RFAM_01) and setup_error rows.
    seq_01 = _make_valid_rna(32, "A")[0]
    _, unp_mut_01 = select_initiating_mutations("bpRNA_RFAM_01", seq_01, "((((....))))" + ("." * 20))
    d0_zero_seq = apply_mutations(seq_01, [unp_mut_01])

    def seed_folder(s: str) -> dict:
        if s == d0_zero_seq:
            return {"structure": "((((....))))" + ("." * 20), "mfe": -5.0}  # D0 = 0
        if len(s) == 34:
            raise RuntimeError("seed fail")
        return {"structure": "." * len(s), "mfe": 0.0}

    cases1, sum1 = build_cases(records_df, profiles_df, manifest1, folder=seed_folder)
    cases2, sum2 = build_cases(shuf_rec, shuf_prof, manifest2, folder=seed_folder)
    assert list(cases1.columns) == RECOVERY_CASE_COLUMNS
    assert len(cases1) == 12
    assert sum1["schedule_hash"] == sum2["schedule_hash"]
    assert sum1["n_already_matches"] >= 1
    assert sum1["n_setup_error"] >= 1
    pd.testing.assert_frame_equal(cases1, cases2)

    # Verify one-based protected_positions JSON and single edit distance.
    for _, row in cases1.iterrows():
        locks = json.loads(row["protected_positions"])
        assert locks == [int(row["initiating_position"])]
        diffs = sum(a != b for a, b in zip(row["reference_sequence"], row["modified_sequence"]))
        assert diffs == 1

    # Defensive no-unpaired eligibility check via unit monkeypatch on parse_pairs output isn't needed:
    # verify select_initiating_mutations raises if an all-paired mask is given.
    with pytest.raises(ValueError, match="paired and unpaired"):
        select_initiating_mutations("x", "G" * 8, "(((())))")


# --- Disruption and compatibility lower bound tests ---


def test_analyze_disruption_real_synthetic_fixture():
    mut_seq = apply_mutations(SYN_REF, [(2, "A")])
    ref_fold = fold_mfe(SYN_REF)
    mut_fold = fold_mfe(mut_seq)

    dis = analyze_disruption(ref_fold["structure"], mut_fold["structure"], mut_seq)
    assert dis["distance"] == 5
    # 1-based lost (1,30),(2,29),(3,28) -> 0-based (0,29),(1,28),(2,27)
    assert dis["lost"] == {(0, 29), (1, 28), (2, 27)}
    # 1-based unexpected (1,29),(2,28) -> 0-based (0,28),(1,27)
    assert dis["unexpected"] == {(0, 28), (1, 27)}
    assert dis["affected_sites"] == [0, 1, 2, 27, 28, 29]
    assert dis["compatible_lost_pairs"] == [(0, 29), (1, 28)]
    assert dis["incompatible_lost_pairs"] == [(2, 27)]  # A-C is incompatible

    # Lower bound on G3A (0-based pos 2 locked as A) for K=1,2,3: pos 27 (C) -> U costs 1 edit.
    ref_pairs = parse_pairs(ref_fold["structure"])
    for budget in (1, 2, 3):
        lb = compatibility_lower_bound(mut_seq, ref_pairs, {2}, budget)
        assert lb["min_required_edits"] == 1
        assert lb["exact_impossible"] is False
        assert lb["reason"] == "compatibility_feasible"


def test_compatibility_lower_bound_cases_and_bruteforce():
    # 1. Zero edits when already compatible.
    seq = "GGGGAAAACCCC"
    pairs = {(0, 11), (1, 10)}
    assert compatibility_lower_bound(seq, pairs, {0}, 1) == {
        "min_required_edits": 0,
        "exact_impossible": False,
        "reason": "compatibility_feasible",
        "blocked_pair": None,
    }

    # 2. One edit with one locked endpoint (pos 0 locked as A, pos 11 editable C -> U).
    seq_one = "AGGGAAAACCCC"
    assert compatibility_lower_bound(seq_one, {(0, 11)}, {0}, 1)["min_required_edits"] == 1

    # 3. Two locked incompatible endpoints -> impossible due to locks.
    assert compatibility_lower_bound(seq_one, {(0, 11)}, {0, 11}, 3) == {
        "min_required_edits": None,
        "exact_impossible": True,
        "reason": "incompatible_locks",
        "blocked_pair": (0, 11),
    }

    # 4. Multiple disjoint pairs exceeding budget -> insufficient_budget.
    seq_two = "AAGGAAAACCCC"  # (0,11) A-C needs 1, (1,10) A-C needs 1 -> total 2 > K=1
    assert compatibility_lower_bound(seq_two, {(0, 11), (1, 10)}, {0, 1}, 1) == {
        "min_required_edits": 2,
        "exact_impossible": True,
        "reason": "insufficient_budget",
        "blocked_pair": None,
    }

    # 5. Both editable incompatible pair (A-A) needs 1 edit (change either A->U).
    seq_aa = "AGGGAAAACCCA"
    assert compatibility_lower_bound(seq_aa, {(0, 11)}, set(), 1)["min_required_edits"] == 1

    # 6. Brute-force cross-check on 8-nt fixture with 2 disjoint pairs: (0,7) and (1,6).
    test_seq = "ACGUACGA"
    test_pairs = [(0, 7), (1, 6)]
    locks = {0}
    valid_pair_set = set(ALLOWED_ORDERED_PAIRS)
    best_bf = None
    for bases in product("ACGU", repeat=4):
        cand = list(test_seq)
        cand[0], cand[7], cand[1], cand[6] = bases
        if cand[0] != test_seq[0]:  # locked
            continue
        if (cand[0] + cand[7]) in valid_pair_set and (cand[1] + cand[6]) in valid_pair_set:
            cost = sum(cand[idx] != test_seq[idx] for idx in (0, 1, 6, 7))
            best_bf = cost if best_bf is None else min(best_bf, cost)
    lb_res = compatibility_lower_bound(test_seq, set(test_pairs), locks, 3)
    assert lb_res["min_required_edits"] == best_bf

    # 7. Malformed target/lock/budget rejections.
    with pytest.raises(ValueError):
        compatibility_lower_bound(seq, {(0, 11), (0, 10)}, set(), 1)  # overlapping
    with pytest.raises(ValueError):
        compatibility_lower_bound(seq, {(0, 11)}, {99}, 1)  # bad lock
    with pytest.raises(ValueError):
        compatibility_lower_bound(seq, {(0, 11)}, set(), 4)  # bad budget


# --- Cases CLI tests ---


def test_run_cases_cli_success_all_failure_and_join_errors(tmp_path, monkeypatch):
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    s2, ss2, sa2 = _make_valid_rna(34, "C")
    rec_df = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "sequence": s1, "annotated_structure": ss1, "structural_annotation": sa1, "source_db": "RFAM"},
            {"rna_id": "bpRNA_RFAM_2", "sequence": s2, "annotated_structure": ss2, "structural_annotation": sa2, "source_db": "RFAM"},
        ],
        index=[5, 9],
    )
    prof_df = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "reference_mfe_structure": ss1, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
            {"rna_id": "bpRNA_RFAM_2", "reference_mfe_structure": ss2, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
        ]
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cur_path = data_dir / "curated_rna.parquet"
    ref_path = data_dir / "reference_folds.parquet"
    rec_df.to_parquet(cur_path, index=True)
    prof_df.to_parquet(ref_path, index=False)

    out_ok = tmp_path / "out_ok"
    rep_ok = tmp_path / "rep_ok"
    exit_ok = benchmark_main(["--task", "cases", "--data", str(cur_path), "--out", str(out_ok), "--report-dir", str(rep_ok)])
    assert exit_ok == 0
    assert (out_ok / "split_manifest.csv").is_file()
    cases_saved = pd.read_parquet(out_ok / "recovery_cases.parquet")
    assert len(cases_saved) == 4
    assert list(cases_saved.columns) == RECOVERY_CASE_COLUMNS

    # All-seed failure preserves records with setup_error and returns nonzero CLI status.
    out_fail = tmp_path / "out_fail"
    rep_fail = tmp_path / "rep_fail"
    monkeypatch.setattr("src.mutation_analysis.fold_mfe", lambda seq: (_ for _ in ()).throw(RuntimeError("seed boom")))
    exit_fail = benchmark_main(["--task", "cases", "--data", str(cur_path), "--out", str(out_fail), "--report-dir", str(rep_fail)])
    assert exit_fail == 1
    fail_cases = pd.read_parquet(out_fail / "recovery_cases.parquet")
    assert len(fail_cases) == 4
    assert list(fail_cases["setup_status"]) == ["setup_error"] * 4
    assert fail_cases["initial_structure"].isna().all()
    assert fail_cases["initial_distance"].isna().all()
    schema = pq.ParquetFile(out_fail / "recovery_cases.parquet").schema_arrow
    assert pa.types.is_string(schema.field("initial_structure").type)
    assert pa.types.is_int64(schema.field("initial_distance").type)

    # Mismatched profile join fails cleanly before folding.
    prof_df.iloc[:1].to_parquet(ref_path, index=False)
    with pytest.raises(ValueError, match="RNA ID mismatch"):
        run_cases(cur_path, tmp_path / "out_bad", tmp_path / "rep_bad")
