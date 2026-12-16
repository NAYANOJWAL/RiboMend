"""Unit and integration tests for mutation analysis, cohort splitting, case setup, and disruption."""

import hashlib
from itertools import product
import json
import subprocess

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import RNA

from scripts.generate_results import (
    build_heatmap_matrix,
    generate_sensitivity_results,
    load_verified_sensitivity_batches,
    main as results_main,
    validate_sensitivity_results,
)
from scripts.run_benchmark import (
    _canonical_hash,
    _sha256_file,
    get_model_settings,
    main as benchmark_main,
    run_cases,
    run_sensitivity,
    run_sensitivity_diagnostic,
    select_diagnostic_rnas,
)
from src.config import get_config, hash_config
from src.mutation_analysis import (
    ALLOWED_ORDERED_PAIRS,
    MUTATION_SCAN_COLUMNS,
    RECOVERY_CASE_COLUMNS,
    analyze_disruption,
    apply_mutations,
    assign_cohort_split,
    build_case_schedule,
    build_cases,
    compatibility_lower_bound,
    compute_per_rna_scan_summary,
    compute_sensitivity_aggregates,
    scan_mutations,
    select_initiating_mutations,
    summarize_scan,
    validate_and_join_profiles,
    validate_scan_rows,
    validate_split_manifest,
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
    assert g3a["mutated_structure"] == "((.(((((..............))))))).", "expected exact G3A fold"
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


# --- Review corrections A-E tests ---


def test_correction_a_frozen_case_protection_and_reuse(tmp_path):
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    s2, ss2, sa2 = _make_valid_rna(34, "C")
    rec_df = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "sequence": s1, "annotated_structure": ss1, "structural_annotation": sa1, "source_db": "RFAM"},
            {"rna_id": "bpRNA_RFAM_2", "sequence": s2, "annotated_structure": ss2, "structural_annotation": sa2, "source_db": "RFAM"},
        ]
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
    rec_df.to_parquet(cur_path, index=False)
    prof_df.to_parquet(data_dir / "reference_folds.parquet", index=False)

    out_dir = tmp_path / "out"
    rep_dir = tmp_path / "rep"
    res1 = run_cases(cur_path, out_dir, rep_dir)
    assert res1["reused"] is False

    # Reuse with zero new folds.
    calls = 0

    def fail_if_called(seq: str) -> dict:
        nonlocal calls
        calls += 1
        return fold_mfe(seq)

    res2 = run_cases(cur_path, out_dir, rep_dir, folder=fail_if_called)
    assert res2["reused"] is True
    assert calls == 0

    # Tamper with initial_structure inside recovery_cases.parquet -> rejected with zero folds.
    bad_cases = pd.read_parquet(out_dir / "recovery_cases.parquet")
    bad_cases.loc[0, "initial_structure"] = "." * len(bad_cases.loc[0, "modified_sequence"])
    bad_cases.to_parquet(out_dir / "recovery_cases.parquet", index=False)
    with pytest.raises(ValueError, match="separate"):
        run_cases(cur_path, out_dir, rep_dir, folder=fail_if_called)
    assert calls == 0

    # Missing provenance file -> rejected with zero folds.
    (rep_dir / "case_setup_summary.json").unlink()
    with pytest.raises(ValueError, match="Missing provenance"):
        run_cases(cur_path, out_dir, rep_dir, folder=fail_if_called)
    assert calls == 0

    # Partial pair (only split_manifest exists) -> rejected with zero folds.
    (out_dir / "recovery_cases.parquet").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        run_cases(cur_path, out_dir, rep_dir, folder=fail_if_called)
    assert calls == 0


def test_correction_b_seed_fold_attempt_and_cache_accounting(monkeypatch):
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    rec_df = pd.DataFrame([{"rna_id": "bpRNA_RFAM_1", "sequence": s1, "annotated_structure": ss1, "structural_annotation": sa1, "source_db": "RFAM"}])
    prof_df = pd.DataFrame([{"rna_id": "bpRNA_RFAM_1", "reference_mfe_structure": ss1, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None}])
    split_df = pd.DataFrame([{"rna_id": "bpRNA_RFAM_1", "source_db": "RFAM", "length_bin": "30-60", "split": "development", "sequence_sha256": hashlib.sha256(s1.encode()).hexdigest()}])

    (p_pos, p_alt), (u_pos, u_alt) = select_initiating_mutations("bpRNA_RFAM_1", s1, ss1)
    p_key = ("bpRNA_RFAM_1", p_pos + 1, p_alt)
    u_key = ("bpRNA_RFAM_1", u_pos + 1, u_alt)

    # 1. Paired reuses valid cache (0 fresh folds); unpaired has cached error -> 1 fresh fold attempt succeeds!
    fresh_calls: list[str] = []

    def fresh_ok_folder(seq: str) -> dict:
        fresh_calls.append(seq)
        return {"structure": "." * len(seq), "mfe": 0.0}

    scan_lookup = {
        p_key: {"fold_status": "ok", "mutated_structure": "." * 30, "mutated_mfe": 0.0},
        u_key: {"fold_status": "error", "error": "cached scan error"},
    }
    cases_ok, s_cached_ok = build_cases(rec_df, prof_df, split_df, scan_lookup=scan_lookup, folder=fresh_ok_folder)
    assert len(fresh_calls) == 1
    assert s_cached_ok["reused_from_scan"] == 1
    assert s_cached_ok["cached_scan_failures"] == 1
    assert s_cached_ok["seed_fold_attempts"] == s_cached_ok["folded_seeds"] == 1
    assert s_cached_ok["seed_fold_successes"] == 1
    assert s_cached_ok["seed_fold_failures"] == 0
    assert s_cached_ok["n_scheduled_cases"] == 2
    assert s_cached_ok["n_setup_ok"] == 2 and s_cached_ok["n_setup_error"] == 0

    # 2. Cached error followed by failing fresh fold -> 1 fresh attempt fails -> setup_error, no retry.
    fresh_fail_calls = 0

    def fresh_fail_folder(_seq: str) -> dict:
        nonlocal fresh_fail_calls
        fresh_fail_calls += 1
        raise RuntimeError("fresh fold failed")

    cases_err, s_cached_err = build_cases(rec_df, prof_df, split_df, scan_lookup=scan_lookup, folder=fresh_fail_folder)
    assert fresh_fail_calls == 1
    assert s_cached_err["reused_from_scan"] == 1
    assert s_cached_err["cached_scan_failures"] == 1
    assert s_cached_err["seed_fold_attempts"] == 1
    assert s_cached_err["seed_fold_successes"] == 0
    assert s_cached_err["seed_fold_failures"] == 1
    assert s_cached_err["n_setup_ok"] == 1 and s_cached_err["n_setup_error"] == 1
    assert list(cases_err.sort_values("case_id")["setup_status"]) == ["ok", "setup_error"]

    # 3. Missing cache vs full cache share identical schedule_hash and protected locks.
    cases_uncached, s_uncached = build_cases(rec_df, prof_df, split_df, folder=lambda _s: (_ for _ in ()).throw(RuntimeError("boom")))
    assert s_uncached["reused_from_scan"] == 0 and s_uncached["cached_scan_failures"] == 0
    assert s_uncached["seed_fold_attempts"] == 2 and s_uncached["seed_fold_failures"] == 2
    assert s_uncached["schedule_hash"] == s_cached_ok["schedule_hash"]
    assert list(cases_ok["protected_positions"]) == list(cases_uncached["protected_positions"])

    # 4. Corrupt/explicit-None/non-string cache entries fail visibly with key in message; empty dict means cache miss.
    empty_calls: list[str] = []
    cases_empty, s_empty = build_cases(
        rec_df,
        prof_df,
        split_df,
        scan_lookup={},
        folder=lambda s: (empty_calls.append(s) or {"structure": "." * len(s), "mfe": 0.0}),
    )
    assert len(empty_calls) == 2 and s_empty["reused_from_scan"] == 0 and len(cases_empty) == 2

    for bad_entry in (
        None,
        "not_a_mapping",
        {},
        {"fold_status": np.array(["ok"])},
        {"fold_status": pd.NA},
        {"fold_status": True},
        {"fold_status": 1},
        {"fold_status": ["ok"]},
        {"fold_status": "pending"},
        {"fold_status": "ok"},
    ):
        with pytest.raises(ValueError, match="bpRNA_RFAM_1"):
            build_cases(rec_df, prof_df, split_df, scan_lookup={p_key: bad_entry}, folder=fresh_ok_folder)

    for bad_ok_entry in (
        {"fold_status": "ok", "mutated_structure": "bad_len", "mutated_mfe": 0.0},
        {"fold_status": "ok", "mutated_structure": "." * 30, "mutated_mfe": float("nan")},
    ):
        with pytest.raises(ValueError):
            build_cases(rec_df, prof_df, split_df, scan_lookup={p_key: bad_ok_entry}, folder=fresh_ok_folder)

    # 5. Folder ValueError/empty error -> setup_error; validator internal bugs, KeyboardInterrupt, and metric bugs propagate.
    import src.mutation_analysis as ma

    _, s_val_err = build_cases(rec_df, prof_df, split_df, folder=lambda _s: (_ for _ in ()).throw(ValueError("bad seed")))
    assert s_val_err["seed_fold_failures"] == 2 and s_val_err["n_setup_error"] == 2
    cases_empty_err, s_empty_err = build_cases(rec_df, prof_df, split_df, folder=lambda _s: (_ for _ in ()).throw(RuntimeError("")))
    assert s_empty_err["seed_fold_failures"] == 2 and set(cases_empty_err["setup_status"]) == {"setup_error"}
    assert set(s_empty_err["failure_reasons"].values()) == {"RuntimeError"}

    with monkeypatch.context() as m:
        m.setattr(ma, "_validate_fold_payload", lambda _s, _p: (_ for _ in ()).throw(RuntimeError("seed val bug")))
        with pytest.raises(RuntimeError, match="seed val bug"):
            build_cases(rec_df, prof_df, split_df, folder=fresh_ok_folder)
    with monkeypatch.context() as m:
        m.setattr(ma, "_validate_fold_payload", lambda _s, _p: (_ for _ in ()).throw(TypeError("seed type bug")))
        with pytest.raises(TypeError, match="seed type bug"):
            build_cases(rec_df, prof_df, split_df, folder=fresh_ok_folder)
    with pytest.raises(KeyboardInterrupt):
        build_cases(rec_df, prof_df, split_df, folder=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()))

    monkeypatch.setattr(ma, "compare_pairs", lambda _t, _p: (_ for _ in ()).throw(RuntimeError("metric crash")))
    with pytest.raises(RuntimeError, match="metric crash"):
        build_cases(rec_df, prof_df, split_df, folder=fresh_ok_folder)


def test_correction_c_and_e_profile_and_split_validation():
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    s2, ss2, sa2 = _make_valid_rna(32, "C")
    rec_df = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "sequence": s1, "annotated_structure": ss1, "source_db": "RFAM"},
            {"rna_id": "bpRNA_RFAM_2", "sequence": s2, "annotated_structure": ss2, "source_db": "RFAM"},
        ]
    )
    prof_ok = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "reference_mfe_structure": ss1, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
            {"rna_id": "bpRNA_RFAM_2", "reference_mfe_structure": "." * 32, "reference_mfe_energy": 0.0, "annotated_distance": 8, "annotated_f1": 0.0, "fold_status": "ok", "error": None},
        ]
    )
    joined, elig = validate_and_join_profiles(rec_df, prof_ok)
    assert elig["n_eligible"] == 1 and elig["exclusions"]["all_dot_reference_mfe"] == 1

    # Reject fractional distance (e.g. 0.5 or 8.5), boolean, out-of-range f1, non-null error on ok row.
    bad_frac = prof_ok.copy()
    bad_frac["annotated_distance"] = [0.5, 8.0]
    with pytest.raises(ValueError, match="annotated_distance"):
        validate_and_join_profiles(rec_df, bad_frac)

    bad_err = prof_ok.copy()
    bad_err.loc[0, "error"] = "stale error"
    with pytest.raises(ValueError, match="non-null error"):
        validate_and_join_profiles(rec_df, bad_err)

    # Split manifest validation checks.
    elig_df = joined[joined["recovery_eligible"]].reset_index(drop=True)
    man, _ = assign_cohort_split(elig_df)
    validate_split_manifest(man, elig_df)

    bad_label = man.copy()
    bad_label["split"] = "train"
    with pytest.raises(ValueError, match="Invalid split labels"):
        validate_split_manifest(bad_label, elig_df)

    bad_hash = man.copy()
    bad_hash["sequence_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="metadata mismatch"):
        validate_split_manifest(bad_hash, elig_df)


def test_correction_d_scan_validation_rejects_missing_duplicate_and_bad_rows():
    seq, ss, sa = _make_valid_rna(30, "A")
    rows = scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, structural_annotation=sa, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    validated = validate_scan_rows(rows, seq, ss, rna_id="r1", structural_annotation=sa)
    assert len(validated) == 90

    # Missing row must raise instead of inferring n_failed = expected - n_success.
    with pytest.raises(ValueError, match="Expected 90"):
        validate_scan_rows(rows[:-1], seq, ss, rna_id="r1", structural_annotation=sa)
    with pytest.raises(ValueError, match="Expected 90"):
        summarize_scan(rows[:-1], length=30)

    # Duplicate key replacing another key must raise.
    dup_rows = rows[:-1] + [dict(rows[0])]
    with pytest.raises(ValueError, match="Duplicate scan key"):
        validate_scan_rows(dup_rows, seq, ss, rna_id="r1", structural_annotation=sa)

    # Failed row with non-null distance must raise.
    bad_err = [dict(r) for r in rows]
    bad_err[0].update({"fold_status": "error", "error": "fail", "mutated_structure": None, "mutated_mfe": None, "f1": None, "delta_mfe": None})
    with pytest.raises(ValueError, match="non-null measurements"):
        validate_scan_rows(bad_err, seq, ss, rna_id="r1", structural_annotation=sa)


# --- Sensitivity batch runner, aggregation, and heatmap tests ---


def test_sensitivity_batch_runner_resume_quarantine_and_workers(tmp_path):
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    s2, ss2, sa2 = _make_valid_rna(34, "C")
    s3, ss3, sa3 = _make_valid_rna(38, "G")
    s4, ss4, sa4 = _make_valid_rna(31, "U")  # failed reference -> excluded cleanly

    rec_df = pd.DataFrame(
        [
            {"rna_id": "rna_1", "sequence": s1, "annotated_structure": ss1, "structural_annotation": sa1, "source_db": "RFAM"},
            {"rna_id": "rna_2", "sequence": s2, "annotated_structure": ss2, "structural_annotation": sa2, "source_db": "CRW"},
            {"rna_id": "rna_3", "sequence": s3, "annotated_structure": ss3, "structural_annotation": sa3, "source_db": "RFAM"},
            {"rna_id": "rna_4", "sequence": s4, "annotated_structure": ss4, "structural_annotation": sa4, "source_db": "RFAM"},
        ]
    )
    prof_df = pd.DataFrame(
        [
            {"rna_id": "rna_1", "reference_mfe_structure": "." * 30, "reference_mfe_energy": 0.0, "annotated_distance": 8, "annotated_f1": 0.0, "fold_status": "ok", "error": None},
            {"rna_id": "rna_2", "reference_mfe_structure": ss2, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
            {"rna_id": "rna_3", "reference_mfe_structure": ss3, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
            {"rna_id": "rna_4", "reference_mfe_structure": None, "reference_mfe_energy": None, "annotated_distance": None, "annotated_f1": None, "fold_status": "error", "error": "ref err"},
        ]
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cur_path = data_dir / "curated_rna.parquet"
    rec_df.to_parquet(cur_path, index=False)
    prof_df.to_parquet(data_dir / "reference_folds.parquet", index=False)

    out1 = tmp_path / "out1"
    run1 = tmp_path / "run1"

    # Invalid arguments rejected.
    with pytest.raises(ValueError):
        run_sensitivity(cur_path, out1, run1, workers=0)
    with pytest.raises(ValueError):
        run_sensitivity(cur_path, out1, run1, batch_size=0)
    with pytest.raises(ValueError):
        run_sensitivity(cur_path, out1, run1, batch_size=2, batch_index=5)

    # Run only batch 0 (2 RNAs) using fake folder.
    fold_calls = 0

    def fake_folder(seq: str) -> dict:
        nonlocal fold_calls
        fold_calls += 1
        if len(seq) == 30 and seq[0] == "A":
            raise RuntimeError("mut fail")
        return {"structure": "." * len(seq), "mfe": 0.0}

    r_b0 = run_sensitivity(cur_path, out1, run1, workers=1, batch_size=2, batch_index=0, folder=fake_folder)
    assert r_b0["n_batches"] == 2
    assert r_b0["completed_batches"] == 1
    assert r_b0["excluded_failed_reference_rnas"] == ["rna_4"]
    calls_after_b0 = fold_calls
    assert calls_after_b0 == 3 * (30 + 34)

    # Aggregation must fail on incomplete scan (missing batch 1).
    with pytest.raises(ValueError, match="Incomplete"):
        load_verified_sensitivity_batches(cur_path, run1, data_dir=out1)

    # Resume remaining batches: batch 0 skipped with 0 folds, only batch 1 (38 nt -> 114 folds) runs!
    r_res = run_sensitivity(cur_path, out1, run1, workers=1, batch_size=2, resume=True, folder=fake_folder)
    assert r_res["skipped_batches"] == 1 and r_res["completed_batches"] == 1
    assert fold_calls - calls_after_b0 == 3 * 38

    # Quarantine orphan batch (delete completion metadata for batch 0 -> quarantined & cleanly rerun).
    (run1 / "batches" / "batch_0000.json").unlink()
    r_q = run_sensitivity(cur_path, out1, run1, workers=1, batch_size=2, resume=True, folder=fake_folder)
    assert len(r_q["quarantined"]) == 1 and r_q["completed_batches"] == 1 and r_q["skipped_batches"] == 1
    assert (run1 / "quarantine_log.json").is_file()

    # Corrupted parquet triggers explicit error on resume.
    pq_b1 = out1 / "mutation_scan.parquet" / "batch_0001.parquet"
    df_b1 = pd.read_parquet(pq_b1)
    df_b1.iloc[:5].to_parquet(pq_b1, index=False)
    with pytest.raises(ValueError, match="Corrupted batch"):
        run_sensitivity(cur_path, out1, run1, workers=1, batch_size=2, resume=True, folder=fake_folder)

    # Real CPU smoke test: 1 worker vs 2 workers yield identical scientific rows.
    out_w1, run_w1 = tmp_path / "out_w1", tmp_path / "run_w1"
    out_w2, run_w2 = tmp_path / "out_w2", tmp_path / "run_w2"
    run_sensitivity(cur_path, out_w1, run_w1, workers=1, batch_size=2)
    run_sensitivity(cur_path, out_w2, run_w2, workers=2, batch_size=2)
    df_w1 = pd.concat([pd.read_parquet(p) for p in sorted((out_w1 / "mutation_scan.parquet").glob("*.parquet"))], ignore_index=True)
    df_w2 = pd.concat([pd.read_parquet(p) for p in sorted((out_w2 / "mutation_scan.parquet").glob("*.parquet"))], ignore_index=True)
    pd.testing.assert_frame_equal(df_w1, df_w2)

    # Test aggregation + figure generation on real smoke scan output.
    agg_res = generate_sensitivity_results(cur_path, run_w1, out_w1, tmp_path / "res")
    assert agg_res["n_rows"] == 3 * (30 + 34 + 38)
    assert (tmp_path / "res" / "mutation_impact_summary.csv").is_file()
    assert (tmp_path / "res" / "figures" / "mutation_sensitivity.png").is_file()

    # Test all-failure batch schema preserves Arrow types.
    out_err, run_err = tmp_path / "out_err", tmp_path / "run_err"
    run_sensitivity(cur_path, out_err, run_err, workers=1, batch_size=5, folder=lambda s: (_ for _ in ()).throw(RuntimeError("all fail")))
    schema = pq.ParquetFile(out_err / "mutation_scan.parquet" / "batch_0000.parquet").schema_arrow
    assert pa.types.is_string(schema.field("mutated_structure").type)
    assert pa.types.is_int64(schema.field("distance").type)
    assert pa.types.is_float64(schema.field("mutated_mfe").type)


def test_per_rna_macro_micro_weighting_and_heatmap_masking():
    # Hand-calculated weighting: RNA A (len 30, 1 valid mut D=3 -> D/L=0.1) & RNA B (len 40, 3 valid muts D=0 -> D/L=0.0).
    # Micro mean D/L = (0.1 + 0 + 0 + 0) / 4 = 0.025; Macro mean D/L = (0.1 + 0.0) / 2 = 0.05!
    s1, ss1, sa1 = _make_valid_rna(30, "A")
    s2, ss2, sa2 = _make_valid_rna(40, "C")
    cur_df = pd.DataFrame(
        [
            {"rna_id": "A", "sequence": s1, "annotated_structure": ss1, "source_db": "RFAM"},
            {"rna_id": "B", "sequence": s2, "annotated_structure": ss2, "source_db": "RFAM"},
        ]
    )
    prof_df = pd.DataFrame(
        [
            {"rna_id": "A", "reference_mfe_structure": ss1, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
            {"rna_id": "B", "reference_mfe_structure": ss2, "reference_mfe_energy": -4.0, "annotated_distance": 0, "annotated_f1": 1.0, "fold_status": "ok", "error": None},
        ]
    )
    scan_df = pd.DataFrame(
        [
            {"rna_id": "A", "position": 1, "ref_base": "G", "alt_base": "A", "paired_in_mfe": True, "region_label": "S", "mutated_structure": "." * 30, "mutated_mfe": 0.0, "distance": 3, "f1": 0.0, "delta_mfe": 4.0, "fold_status": "ok", "error": None},
            {"rna_id": "A", "position": 13, "ref_base": "A", "alt_base": "C", "paired_in_mfe": False, "region_label": "E", "mutated_structure": None, "mutated_mfe": None, "distance": None, "f1": None, "delta_mfe": None, "fold_status": "error", "error": "fail"},
            {"rna_id": "B", "position": 1, "ref_base": "G", "alt_base": "A", "paired_in_mfe": True, "region_label": "S", "mutated_structure": ss2, "mutated_mfe": -4.0, "distance": 0, "f1": 1.0, "delta_mfe": 0.0, "fold_status": "ok", "error": None},
            {"rna_id": "B", "position": 2, "ref_base": "G", "alt_base": "U", "paired_in_mfe": True, "region_label": "S", "mutated_structure": ss2, "mutated_mfe": -4.0, "distance": 0, "f1": 1.0, "delta_mfe": 0.0, "fold_status": "ok", "error": None},
            {"rna_id": "B", "position": 25, "ref_base": "C", "alt_base": "A", "paired_in_mfe": False, "region_label": "E", "mutated_structure": ss2, "mutated_mfe": -4.0, "distance": 0, "f1": 1.0, "delta_mfe": 0.0, "fold_status": "ok", "error": None},
        ]
    )
    per_rna, counts = compute_per_rna_scan_summary(scan_df, cur_df, prof_df)
    assert counts == {"both_valid_groups": 1, "paired_only": 1, "unpaired_only": 0, "neither": 0}
    summary_df, details = compute_sensitivity_aggregates(scan_df, per_rna, cur_df, bootstrap_reps=100)
    assert details["overall_micro"]["mean_norm_distance"] == pytest.approx(0.025)
    assert details["overall_macro"]["mean_norm_distance"] == pytest.approx(0.05)
    assert details["within_rna_paired_effect"]["n_rnas_both_groups"] == 1
    assert details["within_rna_paired_effect"]["ci_95_low"] is None  # N=1 insufficient for CI

    # Heatmap indexing and masking check: pos 1 ref='G', mut A->3/30=0.1, pos 13 ref='A', mut C->failed!
    mat, orig_m, fail_m = build_heatmap_matrix(scan_df[scan_df["rna_id"] == "A"], s1)
    assert mat.shape == (4, 30)
    assert orig_m[2, 0] == True and fail_m[2, 0] == False  # pos 1 G is original
    assert mat[0, 0] == pytest.approx(3 / 30)  # pos 1 alt A
    assert fail_m[1, 12] == True and np.isnan(mat[1, 12])  # pos 13 alt C failed -> NaN + fail_mask


# --- Chapter 11 cleanup audit & validation regression tests (A-E) ---


def _build_fixture_cohort(tmp_path, n_rnas: int = 4):
    rows_rec, rows_prof = [], []
    tags = ("A", "C", "G", "U", "AC", "AG")
    lengths = (30, 34, 62, 92, 42, 70)
    for i in range(n_rnas):
        rid = f"bpRNA_RFAM_{i + 1:02d}"
        seq, ann_ss, sa = _make_valid_rna(lengths[i], tags[i])
        ref_ss = ann_ss
        rows_rec.append(
            {
                "rna_id": rid,
                "sequence": seq,
                "annotated_structure": ann_ss,
                "structural_annotation": sa,
                "source_db": "RFAM",
            }
        )
        rows_prof.append(
            {
                "rna_id": rid,
                "reference_mfe_structure": ref_ss,
                "reference_mfe_energy": -4.0,
                "annotated_distance": 0,
                "annotated_f1": 1.0,
                "fold_status": "ok",
                "error": None,
            }
        )
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    cur_path = data_dir / "curated_rna.parquet"
    ref_path = data_dir / "reference_folds.parquet"
    rec_df = pd.DataFrame(rows_rec)
    prof_df = pd.DataFrame(rows_prof)
    rec_df.to_parquet(cur_path, index=False)
    prof_df.to_parquet(ref_path, index=False)
    return data_dir, cur_path, rec_df, prof_df


def test_cleanup_d_energy_delta_validation():
    seq, ss, sa = _make_valid_rna(30, "A")
    rows = scan_mutations(
        seq,
        rna_id="r1",
        reference_structure=ss,
        reference_energy=-5.0,
        structural_annotation=sa,
        folder=lambda s: {"structure": "." * 30, "mfe": 0.0 if s[0] != "A" else -5.0},
    )
    # Exact check passes including zero delta_mfe (-5.0 - -5.0 == 0.0).
    validate_scan_rows(
        rows,
        seq,
        ss,
        rna_id="r1",
        structural_annotation=sa,
        reference_energy=-5.0,
        require_reference_energy=True,
    )

    # Production path rejects missing or invalid reference_energy.
    with pytest.raises(ValueError, match="reference_energy is required"):
        validate_scan_rows(rows, seq, ss, rna_id="r1", require_reference_energy=True)
    for bad_ref in (True, float("nan"), "bad"):
        with pytest.raises(ValueError, match="finite real"):
            validate_scan_rows(rows, seq, ss, rna_id="r1", reference_energy=bad_ref)  # type: ignore[arg-type]

    # Finite but wrong delta_mfe must fail when reference_energy is enforced.
    bad_delta = [dict(r) for r in rows]
    bad_delta[0]["delta_mfe"] = float(bad_delta[0]["delta_mfe"]) + 0.01
    with pytest.raises(ValueError, match="delta_mfe mismatch"):
        validate_scan_rows(
            bad_delta,
            seq,
            ss,
            rna_id="r1",
            structural_annotation=sa,
            reference_energy=-5.0,
            require_reference_energy=True,
        )

    # Failed row keeps null measurements cleanly alongside reference_energy check.
    with_err = [dict(r) for r in rows]
    with_err[-1].update(
        {
            "fold_status": "error",
            "error": "fold failed",
            "mutated_structure": None,
            "mutated_mfe": None,
            "distance": None,
            "f1": None,
            "delta_mfe": None,
        }
    )
    validate_scan_rows(
        with_err,
        seq,
        ss,
        rna_id="r1",
        structural_annotation=sa,
        reference_energy=-5.0,
        require_reference_energy=True,
    )


def test_cleanup_c_shared_schedule_and_split_validation(tmp_path):
    _, _, rec_df, prof_df = _build_fixture_cohort(tmp_path, n_rnas=4)
    joined, _ = validate_and_join_profiles(rec_df, prof_df)
    eligible = joined[joined["recovery_eligible"]].sort_values("rna_id").reset_index(drop=True)
    manifest_df, _ = assign_cohort_split(eligible)
    split_map = dict(zip(manifest_df["rna_id"], manifest_df["split"]))

    sched_df, h_df = build_case_schedule(eligible, manifest_df)
    sched_map, h_map = build_case_schedule(eligible, split_map)
    assert h_df == h_map
    pd.testing.assert_frame_equal(sched_df, sched_map)

    # Duplicate DataFrame rows, bad labels, or missing/extra mapping keys must raise.
    dup_man = pd.concat([manifest_df, manifest_df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate rna_id"):
        build_case_schedule(eligible, dup_man)

    bad_map_missing = {k: v for k, v in list(split_map.items())[:-1]}
    with pytest.raises(ValueError, match="RNA ID mismatch"):
        build_case_schedule(eligible, bad_map_missing)

    bad_map_extra = {**split_map, "bpRNA_EXTRA_99": "evaluation"}
    with pytest.raises(ValueError, match="RNA ID mismatch"):
        build_case_schedule(eligible, bad_map_extra)

    bad_map_label = {**split_map, manifest_df.iloc[0]["rna_id"]: "test"}
    with pytest.raises(ValueError, match="Invalid split label"):
        build_case_schedule(eligible, bad_map_label)


def test_cleanup_b_case_provenance_legacy_and_model_mismatch(tmp_path, monkeypatch):
    data_dir, cur_path, _, _ = _build_fixture_cohort(tmp_path, n_rnas=2)
    out_dir = tmp_path / "cases_out"
    rep_dir = tmp_path / "cases_rep"

    # Fresh new-format cases write model_settings, case_config, and provenance_hash.
    res = run_cases(cur_path, out_dir, rep_dir)
    assert res["reused"] is False
    saved_sum = json.loads((rep_dir / "case_setup_summary.json").read_text(encoding="utf-8"))
    assert "provenance_hash" in saved_sum
    assert saved_sum["model_settings"] == get_model_settings()

    calls = 0

    def counting_folder(s: str) -> dict:
        nonlocal calls
        calls += 1
        return fold_mfe(s)

    assert run_cases(cur_path, out_dir, rep_dir, folder=counting_folder)["reused"] is True
    assert calls == 0

    # Changing effective temperature rejects reuse with zero folder calls.
    bad_model = {**get_model_settings(), "temperature": 25.0}
    monkeypatch.setattr("scripts.run_benchmark.get_model_settings", lambda: bad_model)
    with pytest.raises(ValueError, match="mismatch current settings"):
        run_cases(cur_path, out_dir, rep_dir, folder=counting_folder)
    assert calls == 0
    monkeypatch.undo()

    # Fractional initial_distance or incompatible initial_structure in Parquet fails before folding.
    orig_cases_bytes = (out_dir / "recovery_cases.parquet").read_bytes()
    tamper_c = pd.read_parquet(out_dir / "recovery_cases.parquet")
    tamper_float = tamper_c.copy()
    tamper_float["initial_distance"] = tamper_float["initial_distance"].astype("float64") + 0.5
    tamper_float.to_parquet(out_dir / "recovery_cases.parquet", index=False)
    with pytest.raises(ValueError, match="do not match"):
        run_cases(cur_path, out_dir, rep_dir, folder=counting_folder)
    assert calls == 0
    (out_dir / "recovery_cases.parquet").write_bytes(orig_cases_bytes)

    # Simulate valid legacy case provenance (summary lacks model_settings; verify via --case-config).
    legacy_sum = dict(saved_sum)
    for k in ("guide_version", "model_settings", "case_config", "provenance_hash"):
        legacy_sum.pop(k)
    (rep_dir / "case_setup_summary.json").write_text(json.dumps(legacy_sum, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks provenance_hash"):
        run_cases(cur_path, out_dir, rep_dir, folder=counting_folder)

    # Supply legacy case_setup run_config.json + commit_validation.json matching Git commit 00955c32.
    legacy_dir = tmp_path / "legacy_cfg"
    legacy_dir.mkdir()
    c_sha = "00955c3294314b22f87e05c6b5e6d5ae77b3b6cd"
    src_hashes = {
        p: hashlib.sha256(subprocess.check_output(["git", "cat-file", "blob", f"{c_sha}:{p}"])).hexdigest()
        for p in ("src/config.py", "src/structure_analysis.py", "src/mutation_analysis.py", "scripts/run_benchmark.py")
    }
    legacy_cfg = {
        "guide_version": "V2.0",
        "viennarna_version": RNA.__version__,
        "config": get_config(),
        "config_hash": hash_config(get_config()),
        "model_settings": get_model_settings(),
        "source_hashes": src_hashes,
        "input_dataset_sha256": saved_sum["input_dataset_sha256"],
        "reference_profile_sha256": saved_sum["reference_profile_sha256"],
        "split_manifest_sha256": saved_sum["split_manifest_sha256"],
        "recovery_cases_sha256": saved_sum["recovery_cases_sha256"],
        "schedule_hash": saved_sum["setup"]["schedule_hash"],
    }
    legacy_cfg["run_config_sha256"] = _canonical_hash(legacy_cfg)
    cfg_file = legacy_dir / "run_config.json"
    cfg_file.write_text(json.dumps(legacy_cfg, indent=2), encoding="utf-8")
    (legacy_dir / "commit_validation.json").write_text(
        json.dumps({"commit_sha": c_sha, "run_config_sha256": legacy_cfg["run_config_sha256"]}, indent=2),
        encoding="utf-8",
    )
    reused_legacy = run_cases(cur_path, out_dir, rep_dir, case_config_path=cfg_file, folder=counting_folder)
    assert reused_legacy["reused"] is True
    assert reused_legacy["provenance"]["mode"] == "legacy_case_config"
    assert calls == 0


def test_cleanup_a_and_e_batch_validation_historical_audit_and_diagnostic(tmp_path):
    data_dir, cur_path, rec_df, prof_df = _build_fixture_cohort(tmp_path, n_rnas=4)
    rep_dir = tmp_path / "profiling"
    run_cases(cur_path, data_dir, rep_dir)

    run_dir = tmp_path / "sens_run"
    res_dir = tmp_path / "results"
    run_sensitivity(cur_path, data_dir, run_dir, workers=1, batch_size=2)
    generate_sensitivity_results(cur_path, run_dir, data_dir, res_dir)

    # Diagnostic selection picks dev RNAs only and diagnostic CLI runs cleanly with exact w1/w2 match.
    split_df = pd.read_csv(data_dir / "split_manifest.csv")
    d_cur, d_prof, d_meta = select_diagnostic_rnas(rec_df, prof_df, split_df, per_bin=1)
    assert set(d_cur["rna_id"]).issubset(set(split_df.loc[split_df["split"] == "development", "rna_id"]))
    assert d_meta["n_selected"] == len(d_cur) >= 1

    diag_out = tmp_path / "diag_out"
    diag_res = run_sensitivity_diagnostic(cur_path, diag_out, per_bin=1, batch_size=2, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    assert diag_res["report"]["exact_row_equivalence"] is True
    assert (diag_out / "diagnostic_report.json").is_file()

    # Production directory cannot be overwritten by diagnostic.
    with pytest.raises(ValueError, match="separate from production"):
        run_sensitivity_diagnostic(cur_path, data_dir)

    # Read-only audit passes cleanly without new bulk folds and preserves saved hashes.
    before_csv_sha = _sha256_file(res_dir / "mutation_impact_summary.csv")
    audit_out = tmp_path / "audit_out"
    exit_audit = results_main(
        [
            "--task",
            "validate-sensitivity",
            "--data",
            str(cur_path),
            "--input",
            str(run_dir),
            "--data-dir",
            str(data_dir),
            "--out",
            str(audit_out),
            "--results-dir",
            str(res_dir),
            "--report-dir",
            str(rep_dir),
        ]
    )
    assert exit_audit == 0
    audit_rep = json.loads((audit_out / "chapter11_cleanup_report.json").read_text(encoding="utf-8"))
    assert audit_rep["new_folds_executed"]["bulk_cohort_refolds"] == 0
    assert audit_rep["new_folds_executed"]["case_seed_folds"] == 0
    assert audit_rep["case_cross_check"]["case_seed_mismatches"] == 0
    assert _sha256_file(res_dir / "mutation_impact_summary.csv") == before_csv_sha

    # Tamper batch 0 with duplicate key (same per-RNA row count + updated sha256) -> rejected BEFORE writing outputs!
    pq0 = data_dir / "mutation_scan.parquet" / "batch_0000.parquet"
    meta0_path = run_dir / "batches" / "batch_0000.json"
    df0 = pd.read_parquet(pq0)
    bad_dup = df0.copy()
    bad_dup.iloc[1] = bad_dup.iloc[0]
    bad_dup.to_parquet(pq0, index=False)
    meta0 = json.loads(meta0_path.read_text(encoding="utf-8"))
    meta0["parquet_sha256"] = _sha256_file(pq0)
    meta0_path.write_text(json.dumps(meta0, indent=2), encoding="utf-8")

    bad_res_dir = tmp_path / "bad_res"
    with pytest.raises(ValueError, match="Duplicate scan key"):
        generate_sensitivity_results(cur_path, run_dir, data_dir, bad_res_dir)
    assert not (bad_res_dir / "mutation_impact_summary.csv").exists()

    # Restore valid batch 0 and test historical provenance + no mixing on resume + tampered delta/CSV.
    df0.to_parquet(pq0, index=False)
    meta0["parquet_sha256"] = _sha256_file(pq0)
    meta0_path.write_text(json.dumps(meta0, indent=2), encoding="utf-8")

    # Tampered CSV fails validate_sensitivity_results without overwriting inputs.
    bad_csv_df = pd.read_csv(res_dir / "mutation_impact_summary.csv")
    bad_csv_df.loc[0, "fraction_disruptive"] = 0.0
    tampered_res = tmp_path / "tampered_res"
    tampered_res.mkdir()
    (tampered_res / "figures").mkdir()
    bad_csv_df.to_csv(tampered_res / "mutation_impact_summary.csv", index=False)
    (tampered_res / "figures" / "mutation_sensitivity.png").write_bytes(
        (res_dir / "figures" / "mutation_sensitivity.png").read_bytes()
    )
    with pytest.raises(ValueError, match="numeric mismatch"):
        validate_sensitivity_results(
            cur_path, run_dir, data_dir, tmp_path / "audit_fail", results_dir=tampered_res, report_dir=rep_dir
        )

    # Historical provenance check: differing source_hashes without historical commit record fails explicitly.
    cfg_path = run_dir / "run_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    hist_commit = "ba1c3eb9d209c2e25f38b9b2973a50b12133b665"
    cfg["source_hashes"] = {
        p: hashlib.sha256(subprocess.check_output(["git", "cat-file", "blob", f"{hist_commit}:{p}"])).hexdigest()
        for p in ("src/config.py", "src/structure_analysis.py", "src/mutation_analysis.py", "scripts/run_benchmark.py")
    }
    cfg_no_hash = {k: v for k, v in cfg.items() if k not in ("config_hash", "operational")}
    new_cfg_hash = _canonical_hash(cfg_no_hash)
    cfg["config_hash"] = new_cfg_hash
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for bidx in range(2):
        bp = run_dir / "batches" / f"batch_{bidx:04d}.json"
        bm = json.loads(bp.read_text(encoding="utf-8"))
        bm["config_hash"] = new_cfg_hash
        bp.write_text(json.dumps(bm, indent=2), encoding="utf-8")

    with pytest.raises(ValueError, match="no producer commit provenance"):
        load_verified_sensitivity_batches(cur_path, run_dir, data_dir, allow_historical=True)

    # Supply valid historical commit_validation.json -> read-only load succeeds; live resume refuses to mix!
    (run_dir / "commit_validation.json").write_text(
        json.dumps({"commit_sha": hist_commit, "config_hash": new_cfg_hash, "source_hashes_match": True}, indent=2),
        encoding="utf-8",
    )
    loaded_df, _, _ = load_verified_sensitivity_batches(cur_path, run_dir, data_dir, allow_historical=True)
    assert len(loaded_df) == 654
    with pytest.raises(ValueError, match="mismatch current codebase"):
        run_sensitivity(cur_path, data_dir, run_dir, workers=1, batch_size=2, resume=True)


def test_numeric_boundary_scan_payloads_and_csv_lf_writers(tmp_path, monkeypatch):
    from scripts.prepare_dataset import prepare_dataset
    import src.mutation_analysis as ma

    seq, ss, sa = _make_valid_rna(30, "A")
    rows = scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, structural_annotation=sa, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})

    # Numeric scalar boundary safety: reject arrays, huge unrepresentable int, np.bool_, pd.NA without crashing.
    for bad_ref in (np.array([1.0, 2.0]), 10**400, np.bool_(True), pd.NA):
        with pytest.raises(ValueError, match="finite real"):
            validate_scan_rows(rows, seq, ss, rna_id="r1", reference_energy=bad_ref)  # type: ignore[arg-type]

    # Malformed folder outputs in scan_mutations become error rows; internal compare_pairs bug propagates.
    bad_returns = [None, "bad", {"mfe": 0.0}, {"structure": "bad_len", "mfe": 0.0}, {"structure": "." * 30, "mfe": float("inf")}]
    idx = 0

    def flaky_scan_folder(s: str) -> dict:
        nonlocal idx
        val = bad_returns[idx] if idx < len(bad_returns) else {"structure": "." * 30, "mfe": 0.0}
        idx += 1
        return val  # type: ignore[return-value]

    flaky_rows = scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, structural_annotation=sa, folder=flaky_scan_folder)
    assert len(flaky_rows) == 90
    assert sum(1 for r in flaky_rows if r["fold_status"] == "error") == len(bad_returns)
    assert sum(1 for r in flaky_rows if r["fold_status"] == "ok") == 90 - len(bad_returns)

    val_err_rows = scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda _s: (_ for _ in ()).throw(ValueError("fold value err")))
    assert all(r["fold_status"] == "error" and r["error"] == "fold value err" for r in val_err_rows)
    empty_err_rows = scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda _s: (_ for _ in ()).throw(RuntimeError("")))
    assert all(r["fold_status"] == "error" and r["error"] == "RuntimeError" for r in empty_err_rows)

    with monkeypatch.context() as m:
        m.setattr(ma, "_validate_fold_payload", lambda _s, _p: (_ for _ in ()).throw(RuntimeError("scan val bug")))
        with pytest.raises(RuntimeError, match="scan val bug"):
            scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    with monkeypatch.context() as m:
        m.setattr(ma, "_validate_fold_payload", lambda _s, _p: (_ for _ in ()).throw(TypeError("scan type bug")))
        with pytest.raises(TypeError, match="scan type bug"):
            scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    with pytest.raises(KeyboardInterrupt):
        scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()))

    monkeypatch.setattr(ma, "compare_pairs", lambda _t, _p: (_ for _ in ()).throw(RuntimeError("internal cmp bug")))
    with pytest.raises(RuntimeError, match="internal cmp bug"):
        scan_mutations(seq, rna_id="r1", reference_structure=ss, reference_energy=-5.0, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    monkeypatch.undo()

    # Future CSV writes use canonical LF without CR/CRLF/CRCRLF across all three scripts.
    raw_df = pd.DataFrame(
        [{"id": "bpRNA_RFAM_1", "sequence": seq, "secondary_structure": ss, "structural_annotation": sa, "functional_annotation": None}]
    )
    raw_pq = tmp_path / "raw_mini.parquet"
    raw_df.to_parquet(raw_pq, index=False)
    prep_out, prep_prof, prep_res = tmp_path / "prep_out", tmp_path / "prep_prof", tmp_path / "prep_res"
    prepare_dataset(raw_pq, prep_out, prep_prof, prep_res)
    summary_bytes = (prep_res / "dataset_summary.csv").read_bytes()
    assert b"\n" in summary_bytes and b"\r" not in summary_bytes
    assert not pd.read_csv(prep_res / "dataset_summary.csv").empty

    cohort_tmp = tmp_path / "cohort"
    cohort_tmp.mkdir()
    _, cur_path, _, _ = _build_fixture_cohort(cohort_tmp, n_rnas=2)
    cases_out, cases_rep = tmp_path / "c_out", tmp_path / "c_rep"
    run_cases(cur_path, cases_out, cases_rep)
    man_bytes = (cases_out / "split_manifest.csv").read_bytes()
    assert b"\n" in man_bytes and b"\r" not in man_bytes
    assert len(pd.read_csv(cases_out / "split_manifest.csv")) == 2

    sens_run, sens_res = tmp_path / "s_run", tmp_path / "s_res"
    run_sensitivity(cur_path, cases_out, sens_run, workers=1, batch_size=2, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    generate_sensitivity_results(cur_path, sens_run, cases_out, sens_res)
    sens_csv_bytes = (sens_res / "mutation_impact_summary.csv").read_bytes()
    assert b"\n" in sens_csv_bytes and b"\r" not in sens_csv_bytes
    assert not pd.read_csv(sens_res / "mutation_impact_summary.csv").empty


