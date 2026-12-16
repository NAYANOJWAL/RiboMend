"""Unit tests for structural parsing, comparison, folding, ensemble metrics, and profiling."""

import json
import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import RNA

from scripts.run_benchmark import PROFILE_COLUMNS, main as benchmark_main, run_profile
from src.config import VALID_PAIRS
from src.structure_analysis import (
    compare_pairs,
    compute_ensemble_defect_from_bpp,
    fold_ensemble,
    fold_mfe,
    make_model,
    parse_pairs,
    target_compatible,
)

SYN_SEQ = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
SYN_SS = ("(" * 8) + ("." * 14) + (")" * 8)
SYN_SEQ_2 = "GGGGAAAACCCC" + ("A" * 6) + "GGGGAAAACCCC"
SYN_SS_2 = "((((....))))" + ("." * 6) + "((((....))))"


def _zero_bpp(length: int) -> list[list[float]]:
    return [[0.0] * (length + 1) for _ in range(length + 1)]


# --- Parser and pair comparison tests ---


def test_parse_pairs_valid_and_all_dots():
    assert parse_pairs("((...))") == {(0, 6), (1, 5)}
    assert parse_pairs("((..((...))..))") == {(0, 14), (1, 13), (4, 10), (5, 9)}
    assert parse_pairs("......") == set()
    assert parse_pairs("") == set()


def test_parse_pairs_invalid():
    for bad, msg in [
        ("(()", "unmatched opening bracket"),
        ("())", "unmatched closing bracket"),
        (")(", "unmatched closing bracket"),
        ("((.[.))", "unsupported structure symbol"),
        ("((.{.))", "unsupported structure symbol"),
        ("((.<.))", "unsupported structure symbol"),
        ("((.A.a.))", "unsupported structure symbol"),
        ("((.. ))", "unsupported structure symbol"),
        (None, "structure must be a string"),
    ]:
        with pytest.raises(ValueError, match=msg):
            parse_pairs(bad)  # type: ignore[arg-type]


def test_compare_pairs_cases():
    s_target = "((...))"
    s_pred = "(.....)"
    t_pairs = parse_pairs(s_target)
    p_pairs = parse_pairs(s_pred)

    res = compare_pairs(t_pairs, p_pairs)
    assert res["retained"] == {(0, 6)}
    assert res["lost"] == {(1, 5)}
    assert res["unexpected"] == set()
    assert res["distance"] == 1 == RNA.bp_distance(s_target, s_pred)
    assert res["f1"] == pytest.approx(2 / 3)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(0.5)

    same = compare_pairs(t_pairs, t_pairs)
    assert same["distance"] == 0
    assert same["f1"] == pytest.approx(1.0)

    both_empty = compare_pairs(set(), set())
    assert both_empty["distance"] == 0
    assert both_empty["f1"] == pytest.approx(1.0)
    assert both_empty["precision"] is None
    assert both_empty["recall"] is None

    one_empty = compare_pairs(t_pairs, set())
    assert one_empty["distance"] == 2 == RNA.bp_distance(s_target, ".......")
    assert one_empty["f1"] == pytest.approx(0.0)
    assert one_empty["precision"] is None
    assert one_empty["recall"] == pytest.approx(0.0)

    s_other = "(..().)"
    diff = compare_pairs(t_pairs, parse_pairs(s_other))
    assert diff["lost"] == {(1, 5)}
    assert diff["unexpected"] == {(3, 4)}
    assert diff["distance"] == 2 == RNA.bp_distance(s_target, s_other)


# --- Model, MFE folding, and target compatibility tests ---


def test_make_model_settings():
    md = make_model()
    assert (md.temperature, md.dangles, md.circ, md.noGU, md.noLP) == (37.0, 2, 0, 0, 0)


def test_fold_mfe_valid_and_all_dot():
    res = fold_mfe(SYN_SEQ)
    assert len(res["structure"]) == len(SYN_SEQ)
    assert math.isfinite(res["mfe"])
    pairs = parse_pairs(res["structure"])
    assert all((j - i) > 3 and (SYN_SEQ[i] + SYN_SEQ[j]) in VALID_PAIRS for i, j in pairs)

    dot_res = fold_mfe("A" * 30)
    assert dot_res["structure"] == "." * 30
    assert math.isfinite(dot_res["mfe"])


@pytest.mark.parametrize("bad", ["", "A" * 29, "A" * 121, "T" * 30, ("A" * 29) + "N", SYN_SEQ.lower()])
def test_fold_mfe_rejects_invalid_inputs(bad):
    with pytest.raises(ValueError):
        fold_mfe(bad)


def test_target_compatible():
    seq = "GGGGAAAACCCC"
    assert target_compatible(seq, "((((....))))") is True
    assert target_compatible(seq, "." * 12) is True
    assert target_compatible("A" * 12, "((((....))))") is False
    assert target_compatible(seq, "((((...))))") is False
    assert target_compatible(seq, "((((....)))") is False
    assert target_compatible(seq, "([[[....]]])") is False
    assert target_compatible("GAAC" + ("A" * 8), "(..)........") is False


# --- A. Probability validation tests ---


def test_bpp_defect_valid_cases():
    bpp = _zero_bpp(4)
    bpp[1][4] = 0.8
    bpp[2][3] = 0.1
    # Garbage in index 0, diagonal, and lower triangle must be ignored.
    bpp[0][1] = -99.0
    bpp[2][2] = 5.0
    bpp[4][1] = 10.0
    assert compute_ensemble_defect_from_bpp(bpp, "(..)") == pytest.approx(0.15)

    assert compute_ensemble_defect_from_bpp(_zero_bpp(4), "....") == pytest.approx(0.0)

    # Tiny floating-point deviations within 1e-9 are permitted and clipped.
    bpp_tol = _zero_bpp(4)
    bpp_tol[1][4] = -1e-12
    bpp_tol[1][2] = 0.5 + 1e-12
    bpp_tol[1][3] = 0.5 + 1e-12
    assert compute_ensemble_defect_from_bpp(bpp_tol, "....") is not None


def test_bpp_defect_regression_negative_and_total_exceeding_one():
    # Regression: all-dot 4-nt target with p(1,4)=-0.1 and p(2,3)=0.2 previously gave 0.05.
    bpp_neg = _zero_bpp(4)
    bpp_neg[1][4] = -0.1
    bpp_neg[2][3] = 0.2
    assert compute_ensemble_defect_from_bpp(bpp_neg, "....") is None

    # Every individual entry in [0, 1], but nucleotide 1 sums to 1.1 > 1.0.
    bpp_sum = _zero_bpp(4)
    bpp_sum[1][2] = 0.6
    bpp_sum[1][3] = 0.5
    assert compute_ensemble_defect_from_bpp(bpp_sum, "....") is None


@pytest.mark.parametrize(
    "bad_val",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), "0.5", None, True],
)
def test_bpp_defect_rejects_invalid_entries_including_unused_pairs(bad_val):
    # Pair (1, 2) -> 1-based (2, 3) is unused by target "(..)" but still invalidates matrix.
    bpp = _zero_bpp(4)
    bpp[1][4] = 0.8
    bpp[2][3] = bad_val  # type: ignore[assignment]
    assert compute_ensemble_defect_from_bpp(bpp, "(..)") is None


def test_bpp_defect_rejects_missing_or_truncated_rows():
    assert compute_ensemble_defect_from_bpp(None, "....") is None
    assert compute_ensemble_defect_from_bpp([[0.0] * 5 for _ in range(4)], "....") is None
    truncated = _zero_bpp(4)
    truncated[2] = [0.0, 0.0]
    assert compute_ensemble_defect_from_bpp(truncated, "....") is None


# --- B. Ensemble failure tests ---


def test_fold_ensemble_compatible_and_incompatible_valid():
    ens = fold_ensemble(SYN_SEQ, SYN_SS)
    assert ens["ensemble_status"] == "ok"
    assert math.isfinite(ens["mfe"])
    assert math.isfinite(ens["ensemble_energy"])
    assert 0.0 <= ens["target_probability"] <= 1.0
    assert 0.0 <= ens["ensemble_defect"] <= 1.0
    assert ens["base_pair_probabilities"] is not None
    bpp_defect = compute_ensemble_defect_from_bpp(ens["base_pair_probabilities"], SYN_SS)
    assert ens["ensemble_defect"] == pytest.approx(bpp_defect, abs=1e-6)

    incompat_seq = "AAACGCGC" + ("A" * 14) + "GCGCGCCC"
    incompat = fold_ensemble(incompat_seq, SYN_SS)
    assert incompat["ensemble_status"] == "incompatible_target"
    assert incompat["target_probability"] == 0.0
    assert math.isfinite(incompat["ensemble_energy"])
    assert 0.0 <= incompat["ensemble_defect"] <= 1.0
    assert incompat["base_pair_probabilities"] is not None


def test_fold_ensemble_incompatible_failure_paths(monkeypatch):
    incompat_seq = "AAACGCGC" + ("A" * 14) + "GCGCGCCC"

    # Incompatible target when pf() raises: probability stays 0.0, MFE retained.
    def _pf_boom(self):
        raise RuntimeError("pf failed")

    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "pf", _pf_boom)
        res = fold_ensemble(incompat_seq, SYN_SS)
        assert res["ensemble_status"] == "error"
        assert res["target_probability"] == 0.0
        assert res["mfe_structure"] is not None and math.isfinite(res["mfe"])
        assert res["ensemble_energy"] is None
        assert res["ensemble_defect"] is None
        assert res["base_pair_probabilities"] is None

    # Incompatible target when BPP is unavailable.
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "bpp", lambda self: None)
        res = fold_ensemble(incompat_seq, SYN_SS)
        assert res["ensemble_status"] == "missing"
        assert res["target_probability"] == 0.0
        assert math.isfinite(res["ensemble_energy"])
        assert res["base_pair_probabilities"] is None
        assert res["ensemble_defect"] is None

    # Incompatible target when BPP is invalid (negative entry).
    bad_bpp = _zero_bpp(len(incompat_seq))
    bad_bpp[1][2] = -0.2
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "bpp", lambda self: bad_bpp)
        res = fold_ensemble(incompat_seq, SYN_SS)
        assert res["ensemble_status"] == "missing"
        assert res["target_probability"] == 0.0
        assert math.isfinite(res["ensemble_energy"])
        assert res["base_pair_probabilities"] is None
        assert res["ensemble_defect"] is None

    # Incompatible target when native ensemble_defect fails and valid BPP fallback succeeds.
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "ensemble_defect", lambda self, t: -1.0)
        res = fold_ensemble(incompat_seq, SYN_SS)
        assert res["ensemble_status"] == "incompatible_target"
        assert res["target_probability"] == 0.0
        assert res["base_pair_probabilities"] is not None
        assert 0.0 <= res["ensemble_defect"] <= 1.0


def test_fold_ensemble_compatible_failures_and_malformed_target(monkeypatch):
    # Compatible target with missing BPP retains MFE, ensemble_energy, and target_probability.
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "bpp", lambda self: None)
        res = fold_ensemble(SYN_SEQ, SYN_SS)
        assert res["ensemble_status"] == "missing"
        assert math.isfinite(res["mfe"]) and math.isfinite(res["ensemble_energy"])
        assert res["target_probability"] is not None
        assert res["base_pair_probabilities"] is None
        assert res["ensemble_defect"] is None

    # Compatible target with failed target probability retains BPP and defect.
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "pr_structure", lambda self, t: (_ for _ in ()).throw(RuntimeError("pr failed")))
        res = fold_ensemble(SYN_SEQ, SYN_SS)
        assert res["ensemble_status"] == "error"
        assert res["target_probability"] is None
        assert math.isfinite(res["ensemble_energy"])
        assert res["base_pair_probabilities"] is not None
        assert res["ensemble_defect"] is not None

    # Compatible target with invalid native defect reports missing.
    with monkeypatch.context() as m:
        m.setattr(RNA.fold_compound, "ensemble_defect", lambda self, t: -0.5)
        res = fold_ensemble(SYN_SEQ, SYN_SS)
        assert res["ensemble_status"] == "missing"
        assert res["ensemble_defect"] is None

    # Malformed target does not get target_probability=0.0.
    malformed = fold_ensemble(SYN_SEQ, "(" + SYN_SS)
    assert malformed["ensemble_status"] == "error"
    assert malformed["target_probability"] is None
    assert malformed["mfe_structure"] is not None and math.isfinite(malformed["mfe"])


# --- C. Curated input validation tests ---


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_1", "sequence": SYN_SEQ, "annotated_structure": SYN_SS},
            {"rna_id": "bpRNA_RFAM_2", "sequence": SYN_SEQ_2, "annotated_structure": SYN_SS_2},
        ]
    )


@pytest.mark.parametrize(
    ("mutator", "err_match"),
    [
        (lambda df: df.drop(columns=["annotated_structure"]), "Missing required columns"),
        (lambda df: df.iloc[0:0], "empty"),
        (lambda df: df.assign(rna_id=[" ", "bpRNA_RFAM_2"]), "blank or null rna_id"),
        (lambda df: df.assign(rna_id=["bpRNA_RFAM_1", "bpRNA_RFAM_1"]), "Duplicate rna_id"),
        (lambda df: df.assign(sequence=[SYN_SEQ, SYN_SEQ]), "Duplicate sequences"),
        (lambda df: df.assign(sequence=["T" + SYN_SEQ[1:], SYN_SEQ_2]), "Invalid sequence"),
        (lambda df: df.assign(sequence=["A" * 29, SYN_SEQ_2]), "Invalid sequence"),
        (lambda df: df.assign(annotated_structure=[SYN_SS[:-1], SYN_SS_2]), "length mismatch"),
        (lambda df: df.assign(annotated_structure=["[" + SYN_SS[1:-1] + "]", SYN_SS_2]), "unsupported structure symbol"),
        (lambda df: df.assign(annotated_structure=["." + SYN_SS[1:], SYN_SS_2]), "unmatched closing bracket"),
        (lambda df: df.assign(sequence=["A" + SYN_SEQ[1:], SYN_SEQ_2]), "Incompatible annotated base pair"),
        (lambda df: df.assign(sequence=["GAAC" + ("A" * 26), SYN_SEQ_2], annotated_structure=["(..)" + ("." * 26), SYN_SS_2]), "span <= 3"),
        (lambda df: df.assign(annotated_structure=["." * 30, SYN_SS_2]), "All-dot annotated structure"),
    ],
)
def test_run_profile_rejects_invalid_curated_input_before_folding(tmp_path, mutator, err_match):
    bad_df = mutator(_valid_df())
    data_path = tmp_path / "bad.parquet"
    bad_df.to_parquet(data_path, index=False)

    fold_calls = 0

    def counting_folder(seq: str) -> dict:
        nonlocal fold_calls
        fold_calls += 1
        return fold_mfe(seq)

    with pytest.raises(ValueError, match=err_match):
        run_profile(data_path, tmp_path / "out", tmp_path / "report", folder=counting_folder)
    assert fold_calls == 0


# --- D. Reference profile execution and failure accounting tests ---


def test_run_profile_success_partial_all_dot_and_nondefault_index(tmp_path):
    df = _valid_df()
    df.index = [10, 25]
    data_path = tmp_path / "curated.parquet"
    df.to_parquet(data_path, index=True)

    # Full success with non-default index and valid all-dot prediction.
    res_ok = run_profile(
        data_path,
        tmp_path / "ok_out",
        tmp_path / "ok_rep",
        folder=lambda seq: {"structure": "." * len(seq), "mfe": 0.0},
    )
    assert res_ok["summary"]["n_scheduled"] == 2
    assert res_ok["summary"]["n_ok"] == 2
    assert res_ok["summary"]["n_all_dot_mfe"] == 2
    assert res_ok["summary"]["n_paired_mfe"] == 0
    assert (tmp_path / "ok_rep" / "reference_agreement.png").is_file()

    # Partial folding failure on valid curated RNAs.
    def partial_fail(seq: str) -> dict:
        if seq == SYN_SEQ_2:
            raise RuntimeError("synthetic fold failure")
        return fold_mfe(seq)

    res_part = run_profile(data_path, tmp_path / "part_out", tmp_path / "part_rep", folder=partial_fail)
    saved = pd.read_parquet(res_part["profile_path"])
    assert list(saved.columns) == PROFILE_COLUMNS
    assert list(saved["rna_id"]) == ["bpRNA_RFAM_1", "bpRNA_RFAM_2"]
    assert list(saved["fold_status"]) == ["ok", "error"]
    assert pd.isna(saved.loc[1, "reference_mfe_structure"])
    assert pd.isna(saved.loc[1, "reference_mfe_energy"])
    assert pd.isna(saved.loc[1, "annotated_distance"])
    assert pd.isna(saved.loc[1, "annotated_f1"])
    assert saved.loc[1, "error"] == "synthetic fold failure"
    assert res_part["summary"]["n_ok"] == 1
    assert res_part["summary"]["n_error"] == 1
    assert (tmp_path / "part_rep" / "reference_agreement.png").is_file()


def test_run_profile_complete_failure_saves_records_and_nonzero_cli(tmp_path, monkeypatch):
    df = _valid_df()
    data_path = tmp_path / "curated.parquet"
    df.to_parquet(data_path, index=False)

    out_dir = tmp_path / "fail_out"
    report_dir = tmp_path / "fail_rep"
    report_dir.mkdir(parents=True, exist_ok=True)
    stale_fig = report_dir / "reference_agreement.png"
    stale_fig.write_bytes(b"stale")

    def always_fail(seq: str) -> dict:
        raise RuntimeError("vienna failure")

    monkeypatch.setattr("scripts.run_benchmark.fold_mfe", always_fail)
    exit_code = benchmark_main(
        ["--task", "profile", "--data", str(data_path), "--out", str(out_dir), "--report-dir", str(report_dir)]
    )
    assert exit_code == 1

    saved = pd.read_parquet(out_dir / "reference_folds.parquet")
    assert list(saved.columns) == PROFILE_COLUMNS
    assert len(saved) == 2
    assert list(saved["fold_status"]) == ["error", "error"]
    assert saved["reference_mfe_structure"].isna().all()
    assert saved["reference_mfe_energy"].isna().all()
    assert saved["annotated_distance"].isna().all()
    assert saved["annotated_f1"].isna().all()
    assert list(saved["error"]) == ["vienna failure", "vienna failure"]

    schema = pq.ParquetFile(out_dir / "reference_folds.parquet").schema_arrow
    for col in ("rna_id", "reference_mfe_structure", "fold_status", "error"):
        assert pa.types.is_string(schema.field(col).type)


def test_run_profile_validates_fold_payloads_and_propagates_metric_errors(tmp_path, monkeypatch):
    import numpy as np
    import scripts.run_benchmark as rb

    df = _valid_df()
    # Non-scalar array in length column rejected before folding.
    bad_df = df.copy()
    bad_df["length"] = [np.array([30]), np.array([30])]
    bad_path = tmp_path / "bad_arr.parquet"
    bad_df.to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="length column"):
        run_profile(bad_path, tmp_path / "out_arr", tmp_path / "rep_arr")

    good_path = tmp_path / "good.parquet"
    df.to_parquet(good_path, index=False)

    # Malformed folder outputs (None, missing fields, wrong length, incompatible pairs, nonfinite energy) become error rows.
    for bad_payload in (
        None,
        "bad",
        {"mfe": -1.0},
        {"structure": "bad_len", "mfe": -1.0},
        {"structure": ("." * 8) + "(" + ("." * 12) + ")" + ("." * 8), "mfe": -1.0},  # A-A at (8, 21) incompatible
        {"structure": "(..)" + "." * 26, "mfe": -1.0},
        {"structure": "." * 30, "mfe": float("nan")},
        {"structure": "." * 30, "mfe": True},
    ):
        def _folder_seq(seq: str, p=bad_payload):
            return p if seq == SYN_SEQ else {"structure": "." * len(seq), "mfe": 0.0}

        res = run_profile(good_path, tmp_path / "p_out", tmp_path / "p_rep", folder=_folder_seq)
        assert res["summary"]["n_error"] == 1 and res["summary"]["n_ok"] == 1
        saved = pd.read_parquet(res["profile_path"])
        assert saved.loc[0, "fold_status"] == "error"
        assert pd.isna(saved.loc[0, "reference_mfe_structure"])
        assert pd.isna(saved.loc[0, "annotated_distance"])

    # Internal compare_pairs exception propagates visibly rather than becoming fold error.
    monkeypatch.setattr(rb, "compare_pairs", lambda _t, _p: (_ for _ in ()).throw(RuntimeError("profile metric bug")))
    with pytest.raises(RuntimeError, match="profile metric bug"):
        run_profile(good_path, tmp_path / "m_out", tmp_path / "m_rep", folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    assert pa.types.is_float64(schema.field("reference_mfe_energy").type)
    assert pa.types.is_int64(schema.field("annotated_distance").type)
    assert pa.types.is_float64(schema.field("annotated_f1").type)

    summary = json.loads((report_dir / "reference_fold_summary.json").read_text(encoding="utf-8"))
    assert summary["n_scheduled"] == 2
    assert summary["n_ok"] == 0
    assert summary["n_error"] == 2
    assert summary["n_all_dot_mfe"] == 0
    assert summary["n_paired_mfe"] == 0
    assert summary["n_exact_annotation_match"] == 0
    assert summary["exact_annotation_match_pct"] is None
    assert summary["annotated_distance"]["count"] == 0
    assert summary["annotated_distance"]["median"] is None
    assert summary["failure_reasons"] == {"vienna failure": 2}
    assert not stale_fig.exists()


@pytest.mark.parametrize("bad_len", [30.5, True, None, "30", float("nan")])
def test_run_profile_rejects_invalid_length_column_before_folding(tmp_path, bad_len):
    df = _valid_df()
    df["length"] = [bad_len, bad_len]
    data_path = tmp_path / "bad_len.parquet"
    df.to_parquet(data_path, index=False)

    fold_calls = 0

    def counting_folder(seq: str) -> dict:
        nonlocal fold_calls
        fold_calls += 1
        return fold_mfe(seq)

    with pytest.raises(ValueError, match="length column"):
        run_profile(data_path, tmp_path / "out", tmp_path / "rep", folder=counting_folder)
    assert fold_calls == 0


def test_run_profile_normalized_distance_unequal_lengths_and_schema(tmp_path):
    seq40 = "GGGGAAAACCCC" + ("A" * 16) + "GGGGAAAACCCC"
    ss40 = "((((....))))" + ("." * 16) + "((((....))))"
    df = pd.DataFrame(
        [
            {"rna_id": "bpRNA_RFAM_30", "sequence": SYN_SEQ, "annotated_structure": SYN_SS, "length": 30.0},
            {"rna_id": "bpRNA_RFAM_40", "sequence": seq40, "annotated_structure": ss40, "length": 40.0},
        ],
        index=[100, 200],
    )
    data_path = tmp_path / "curated.parquet"
    df.to_parquet(data_path, index=True)

    # Fail row 0 (30 nt) and return all dots for row 1 (40 nt -> distance=8, norm_d=8/40=0.2).
    def fake_folder(seq: str) -> dict:
        if len(seq) == 30:
            raise RuntimeError("boom")
        return {"structure": "." * len(seq), "mfe": 0.0}

    out_dir = tmp_path / "out"
    rep_dir = tmp_path / "rep"
    res = run_profile(data_path, out_dir, rep_dir, folder=fake_folder)
    assert res["summary"]["n_ok"] == 1
    assert res["summary"]["n_error"] == 1
    assert res["summary"]["normalized_distance"]["median"] == pytest.approx(8 / 40)

    schema = pq.ParquetFile(out_dir / "reference_folds.parquet").schema_arrow
    for col in ("rna_id", "reference_mfe_structure", "fold_status", "error"):
        assert pa.types.is_string(schema.field(col).type)


def test_run_profile_validates_fold_payloads_and_propagates_metric_errors(tmp_path, monkeypatch):
    import numpy as np
    import scripts.run_benchmark as rb

    df = _valid_df()
    # Non-scalar array in length column rejected before folding.
    bad_df = df.copy()
    bad_df["length"] = [np.array([30]), np.array([30])]
    bad_path = tmp_path / "bad_arr.parquet"
    bad_df.to_parquet(bad_path, index=False)
    with pytest.raises(ValueError, match="length column"):
        run_profile(bad_path, tmp_path / "out_arr", tmp_path / "rep_arr")

    good_path = tmp_path / "good.parquet"
    df.to_parquet(good_path, index=False)

    # Malformed folder outputs (None, missing fields, wrong length, incompatible pairs, nonfinite energy) become error rows.
    for bad_payload in (
        None,
        "bad",
        {"mfe": -1.0},
        {"structure": "bad_len", "mfe": -1.0},
        {"structure": ("." * 8) + "(" + ("." * 12) + ")" + ("." * 8), "mfe": -1.0},  # A-A at (8, 21) incompatible
        {"structure": "(..)" + "." * 26, "mfe": -1.0},
        {"structure": "." * 30, "mfe": float("nan")},
        {"structure": "." * 30, "mfe": True},
    ):
        def _folder_seq(seq: str, p=bad_payload):
            return p if seq == SYN_SEQ else {"structure": "." * len(seq), "mfe": 0.0}

        res = run_profile(good_path, tmp_path / "p_out", tmp_path / "p_rep", folder=_folder_seq)
        assert res["summary"]["n_error"] == 1 and res["summary"]["n_ok"] == 1
        saved = pd.read_parquet(res["profile_path"])
        assert saved.loc[0, "fold_status"] == "error"
        assert pd.isna(saved.loc[0, "reference_mfe_structure"])
        assert pd.isna(saved.loc[0, "annotated_distance"])

    # Internal compare_pairs exception propagates visibly rather than becoming fold error.
    monkeypatch.setattr(rb, "compare_pairs", lambda _t, _p: (_ for _ in ()).throw(RuntimeError("profile metric bug")))
    with pytest.raises(RuntimeError, match="profile metric bug"):
        run_profile(good_path, tmp_path / "m_out", tmp_path / "m_rep", folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
