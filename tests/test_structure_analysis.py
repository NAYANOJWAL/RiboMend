"""Unit tests for structural parsing, comparison, folding, ensemble metrics, and profiling."""

import math

import pandas as pd
import pytest
import RNA

from scripts.run_benchmark import PROFILE_COLUMNS, run_profile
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


def test_parse_pairs_valid_nested():
    assert parse_pairs("((...))") == {(0, 6), (1, 5)}
    assert parse_pairs("((..((...))..))") == {(0, 14), (1, 13), (4, 10), (5, 9)}


def test_parse_pairs_all_dots():
    assert parse_pairs("......") == set()
    assert parse_pairs("") == set()


def test_parse_pairs_unbalanced_brackets():
    with pytest.raises(ValueError, match="unmatched opening bracket"):
        parse_pairs("(()")
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        parse_pairs("())")
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        parse_pairs(")(")


def test_parse_pairs_unsupported_symbols_and_pseudoknots():
    for bad in ["((.[.))", "((.{.))", "((.<.))", "((.A.a.))", "((.. ))", "((.-.))"]:
        with pytest.raises(ValueError, match="unsupported structure symbol"):
            parse_pairs(bad)


def test_parse_pairs_non_string():
    with pytest.raises(ValueError):
        parse_pairs(None)  # type: ignore[arg-type]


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
    assert same["precision"] == pytest.approx(1.0)
    assert same["recall"] == pytest.approx(1.0)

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
    other_pairs = parse_pairs(s_other)
    diff = compare_pairs(t_pairs, other_pairs)
    assert diff["lost"] == {(1, 5)}
    assert diff["unexpected"] == {(3, 4)}
    assert diff["distance"] == 2 == RNA.bp_distance(s_target, s_other)


def test_make_model_settings():
    md = make_model()
    assert md.temperature == 37.0
    assert md.dangles == 2
    assert md.circ == 0
    assert md.noGU == 0
    assert md.noLP == 0


def test_fold_mfe_valid_and_all_dot():
    seq = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
    res = fold_mfe(seq)
    assert len(res["structure"]) == len(seq)
    assert math.isfinite(res["mfe"])
    pairs = parse_pairs(res["structure"])
    assert all((j - i) > 3 and (seq[i] + seq[j]) in VALID_PAIRS for i, j in pairs)

    all_a = "A" * 30
    dot_res = fold_mfe(all_a)
    assert dot_res["structure"] == "." * 30
    assert math.isfinite(dot_res["mfe"])


def test_fold_mfe_rejects_invalid_inputs():
    for bad in ["", "A" * 29, "A" * 121, "T" * 30, ("A" * 29) + "N", "gggcgcgc" + ("a" * 14) + "gcgcgccc"]:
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
    assert target_compatible("GAAC" + "A" * 8, "(..)........") is False


def test_compute_ensemble_defect_from_bpp_hand_calculated():
    # 4-nt target "(..)" -> pairs={(0,3)}, unpaired=[1,2]
    # 1-based BPP upper triangle: p(1,4)=0.8, p(2,3)=0.1, others 0
    bpp = [[0.0] * 5 for _ in range(5)]
    bpp[1][4] = 0.8
    bpp[2][3] = 0.1
    # p_unpaired(pos 2 -> 1-based 2) = 1 - 0.1 = 0.9; pos 3 -> 0.9
    # defect = 1 - (2*0.8 + 0.9 + 0.9) / 4 = 1 - 3.4/4 = 0.15
    defect = compute_ensemble_defect_from_bpp(bpp, "(..)")
    assert defect == pytest.approx(0.15)


def test_fold_ensemble_compatible_incompatible_and_failures(monkeypatch):
    seq = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
    target = ("(" * 8) + ("." * 14) + (")" * 8)

    ens = fold_ensemble(seq, target)
    assert ens["ensemble_status"] == "ok"
    assert math.isfinite(ens["mfe"])
    assert math.isfinite(ens["ensemble_energy"])
    assert 0.0 <= ens["target_probability"] <= 1.0
    assert 0.0 <= ens["ensemble_defect"] <= 1.0
    assert ens["base_pair_probabilities"][1][30] > 0.5
    bpp_defect = compute_ensemble_defect_from_bpp(ens["base_pair_probabilities"], target)
    assert ens["ensemble_defect"] == pytest.approx(bpp_defect, abs=1e-6)

    incompat_seq = "AAACGCGC" + ("A" * 14) + "GCGCGCCC"
    incompat = fold_ensemble(incompat_seq, target)
    assert incompat["ensemble_status"] == "incompatible_target"
    assert incompat["target_probability"] == 0.0
    assert 0.0 <= incompat["ensemble_defect"] <= 1.0

    # Preserve MFE when partition function / BPP fails or returns None.
    monkeypatch.setattr(RNA.fold_compound, "bpp", lambda self: None)
    missing_bpp = fold_ensemble(seq, target)
    assert missing_bpp["mfe_structure"] == ens["mfe_structure"]
    assert missing_bpp["mfe"] == ens["mfe"]
    assert missing_bpp["ensemble_defect"] is None
    assert missing_bpp["target_probability"] is None
    assert missing_bpp["ensemble_status"] == "missing"

    def _boom(self):
        raise RuntimeError("pf failed")

    monkeypatch.setattr(RNA.fold_compound, "pf", _boom)
    err_pf = fold_ensemble(seq, target)
    assert err_pf["mfe_structure"] == ens["mfe_structure"]
    assert err_pf["mfe"] == ens["mfe"]
    assert err_pf["ensemble_energy"] is None
    assert err_pf["ensemble_defect"] is None
    assert err_pf["ensemble_status"] == "error"


def test_run_profile_synthetic_and_failed_fold(tmp_path):
    s1 = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
    s2 = "A" * 30
    s3 = "GGGGAAAACCCC" + ("A" * 6) + "GGGGAAAACCCC"
    df = pd.DataFrame(
        [
            {"rna_id": "rna_1", "sequence": s1, "annotated_structure": ("(" * 8) + ("." * 14) + (")" * 8)},
            {"rna_id": "rna_2", "sequence": s2, "annotated_structure": "." * 30},
            {"rna_id": "rna_3", "sequence": s3, "annotated_structure": "((((....))))" + ("." * 6) + "((((....))))"},
        ]
    )
    data_path = tmp_path / "curated.parquet"
    df.to_parquet(data_path, index=False)

    def fake_folder(seq: str) -> dict:
        if seq == s2:
            raise RuntimeError("synthetic fold failure")
        return fold_mfe(seq)

    out_dir = tmp_path / "out"
    report_dir = tmp_path / "report"
    res = run_profile(data_path, out_dir, report_dir, folder=fake_folder)

    saved = pd.read_parquet(res["profile_path"])
    assert list(saved.columns) == PROFILE_COLUMNS
    assert list(saved["rna_id"]) == ["rna_1", "rna_2", "rna_3"]
    assert list(saved["fold_status"]) == ["ok", "error", "ok"]
    assert pd.isna(saved.loc[1, "reference_mfe_structure"])
    assert pd.isna(saved.loc[1, "reference_mfe_energy"])
    assert pd.isna(saved.loc[1, "annotated_distance"])
    assert pd.isna(saved.loc[1, "annotated_f1"])
    assert saved.loc[1, "error"] == "synthetic fold failure"
    assert res["summary"]["n_scheduled"] == 3
    assert res["summary"]["n_ok"] == 2
    assert res["summary"]["n_error"] == 1
