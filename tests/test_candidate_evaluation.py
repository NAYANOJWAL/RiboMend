"""Unit and integration tests for MFE-based candidate evaluation and recommendation."""

import copy
import hashlib
import json
import math

import numpy as np
import pytest
import RNA

import src.candidate_evaluation as ce
import src.recovery_search as rs
import src.structure_analysis as sa
from src.candidate_evaluation import evaluate_candidates
from src.mutation_analysis import apply_mutations
from src.recovery_search import search
from src.structure_analysis import compare_pairs, fold_mfe, parse_pairs

# 30-nt test scaffold: pairs (0,11)=AU, (1,10)=GU, (2,9)=GC, (3,8)=GC, (14,19)=GC, (22,27)=GC.
TARGET_SS = "((((....))))" + "." * 18
X0_DEFAULT = "AGGGAAAACCUUAAGAAAACAAGAAAACAA"  # 30 nt; pairs (14,19)=G-C (span 5), (22,27)=G-C (span 5)
SS_D3_BASE = "(..........)" + "." * 18  # {(0,11)} -> tp=1, |P|=1, |T|=4 -> D=3, F1=0.4
SS_D3_BETTER_F1 = "((........)).." + "(....)" + "." * 10  # {(0,11),(1,10),(14,19)} -> tp=2, |P|=3 -> D=3, F1=4/7
SS_D1_FEWER_PAIRS = "(((......)))" + "." * 18  # tp=3, |P|=3 -> D=1, F1=6/7
SS_D1_MORE_PAIRS = "((((....)))).." + "(....)" + "." * 10  # tp=4, |P|=5 -> D=1, F1=8/9
SS_D0_EXACT = TARGET_SS  # tp=4, |P|=4 -> D=0, F1=1.0
SS_D5_WORSE = "..............(....)..(....).."  # {(14,19),(22,27)} -> tp=0, |P|=2 -> D=6, F1=0.0


def _make_entry(seq: str, ss: str, *, mfe: float = -2.0, edit_count: int = 0, target: str = TARGET_SS) -> dict:
    cmp_res = compare_pairs(parse_pairs(target), parse_pairs(ss))
    return {
        "sequence": seq,
        "structure": ss,
        "mfe": float(mfe),
        "distance": int(cmp_res["distance"]),
        "f1": float(cmp_res["f1"]),
        "edit_count": int(edit_count),
    }


def _make_case(
    *,
    case_id: str = "case_1:paired",
    x0: str = X0_DEFAULT,
    target: str = TARGET_SS,
    protected: set[int] | None = None,
    max_edits: int = 3,
    seed_ss: str = SS_D3_BASE,
    seed_mfe: float = -1.5,
    setup_status: str = "ok",
    error: str | None = None,
) -> dict:
    case = {
        "case_id": case_id,
        "target_structure": target,
        "modified_sequence": x0,
        "protected": {5} if protected is None else set(protected),
        "max_edits": max_edits,
        "seed_entry": None if setup_status == "setup_error" else _make_entry(x0, seed_ss, mfe=seed_mfe, edit_count=0, target=target),
    }
    if setup_status != "ok":
        case["setup_status"] = setup_status
    if error is not None:
        case["error"] = error
    return case


def _oracle_dominance(entries: list[dict], case_id: str) -> tuple[list[str], list[dict]]:
    dom_ids: list[str] = []
    nondom_by_cost: dict[int, list[dict]] = {}
    for a in entries:
        is_dom = any(
            (b["edit_count"] <= a["edit_count"] and b["distance"] <= a["distance"])
            and (b["edit_count"] < a["edit_count"] or b["distance"] < a["distance"])
            for b in entries
        )
        cid = hashlib.sha256(f"{case_id}\0{a['sequence']}".encode("utf-8")).hexdigest()
        if is_dom:
            dom_ids.append(cid)
        else:
            nondom_by_cost.setdefault(a["edit_count"], []).append(a)
    pareto_reps = [
        min(nondom_by_cost[k], key=lambda e: (e["distance"], -e["f1"], e["sequence"]))
        for k in sorted(nondom_by_cost)
    ]
    return sorted(dom_ids), pareto_reps


def test_exact_cost_and_at_most_across_budgets_and_missing_cost_layers():
    # Missing cost 1 (pair jump 0 -> 2): cost0=seed(D=3), cost2=D=1, cost3=worse(D=6).
    case_jump = _make_case(max_edits=3)
    c2 = apply_mutations(X0_DEFAULT, [(12, "C"), (13, "C")])
    c3_worse = apply_mutations(X0_DEFAULT, [(12, "C"), (13, "C"), (20, "C")])
    e_seed = case_jump["seed_entry"]
    e2 = _make_entry(c2, SS_D1_FEWER_PAIRS, mfe=-4.0, edit_count=2)
    e3_worse = _make_entry(c3_worse, SS_D5_WORSE, mfe=-12.0, edit_count=3)  # lower MFE must NOT win

    run_jump = {"archive": [e_seed, e2, e3_worse], "setup_status": "ok", "stop_reason": "beam_exhausted", "error": None}
    out_jump = evaluate_candidates(case_jump, run_jump)

    assert len(out_jump["exact_cost"]) == 4
    assert out_jump["exact_cost"][0]["sequence"] == X0_DEFAULT
    assert out_jump["exact_cost"][1] is None  # missing cost preserved as None
    assert out_jump["exact_cost"][2]["sequence"] == c2 and out_jump["exact_cost"][2]["distance"] == 1
    assert out_jump["exact_cost"][3]["sequence"] == c3_worse and out_jump["exact_cost"][3]["distance"] == 6
    assert out_jump["exact_cost"][3]["recovery_pct"] == -100.0  # 100*(3-6)/3 = -100.0
    assert out_jump["exact_cost"][3]["outcome"] == "no_improvement"

    # At-most curve reuses lower cost: b=1 -> seed(D=3), b=2 -> c2(D=1), b=3 -> c2(D=1, differs from worse cost3!).
    assert [a["sequence"] for a in out_jump["at_most"]] == [X0_DEFAULT, c2, c2]
    assert [a["distance"] for a in out_jump["at_most"]] == [3, 1, 1]
    assert [a["edit_count"] for a in out_jump["at_most"]] == [0, 2, 2]
    assert out_jump["recommendation"]["sequence"] == c2
    assert out_jump["recommendation"]["distance"] == 1
    assert math.isclose(out_jump["recommendation"]["recovery_pct"], 100.0 * 2.0 / 3.0, rel_tol=1e-12)
    assert out_jump["outcome"] == "partial_recovery"

    # K=1, K=2, and all cost layers present with best exact-cost at k=2 differing from k=3 recommendation.
    c1 = apply_mutations(X0_DEFAULT, [(12, "U")])
    c3_exact = apply_mutations(X0_DEFAULT, [(12, "U"), (13, "U"), (20, "U")])
    e1 = _make_entry(c1, SS_D1_FEWER_PAIRS, mfe=-3.0, edit_count=1)
    e3_exact = _make_entry(c3_exact, SS_D0_EXACT, mfe=-6.0, edit_count=3)

    for k in (1, 2, 3):
        arch = [e for e in (e_seed, e1, e2, e3_exact) if e["edit_count"] <= k]
        case_k = _make_case(max_edits=k)
        out_k = evaluate_candidates(case_k, {"archive": arch, "setup_status": "ok", "stop_reason": "beam_exhausted", "error": None})
        assert len(out_k["exact_cost"]) == k + 1
        assert len(out_k["at_most"]) == k
        if k == 1:
            assert out_k["recommendation"]["sequence"] == c1 and out_k["outcome"] == "partial_recovery"
        elif k == 2:
            # c2 (edit_count=2, D=1, F1=6/7) loses to c1 (edit_count=1, D=1, F1=6/7) in at_most via edit_count tiebreak!
            assert out_k["exact_cost"][2]["sequence"] == c2
            assert out_k["at_most"][1]["sequence"] == c1
        else:
            assert out_k["recommendation"]["sequence"] == c3_exact and out_k["outcome"] == "exact_match"
            assert out_k["recommendation"]["recovery_pct"] == 100.0


def test_strict_seed_fallback_tie_breaks_metadata_ignored_and_order_invariance():
    case = _make_case(max_edits=3)
    seed = case["seed_entry"]  # D0=3, F1=0.4

    # Same D=3 as seed, strictly better F1=4/7 > 0.4, PLUS worse D=6: fallback must return seed at every budget!
    c1_tie = apply_mutations(X0_DEFAULT, [(12, "C")])
    c2_worse = apply_mutations(X0_DEFAULT, [(12, "C"), (13, "C")])
    e1_tie = _make_entry(c1_tie, SS_D3_BETTER_F1, mfe=-20.0, edit_count=1)
    e2_worse = _make_entry(c2_worse, SS_D5_WORSE, mfe=-25.0, edit_count=2)
    out_fb = evaluate_candidates(case, {"archive": [e2_worse, e1_tie, seed], "setup_status": "ok", "stop_reason": "plateau", "error": None})
    assert [a["sequence"] for a in out_fb["at_most"]] == [X0_DEFAULT, X0_DEFAULT, X0_DEFAULT]
    assert out_fb["recommendation"]["sequence"] == X0_DEFAULT
    assert out_fb["exact_cost"][1]["sequence"] == c1_tie  # still shown as exact-cost alternative!
    assert out_fb["outcome"] == "no_improvement"

    # Equal improved D=1: higher F1 (8/9 at edit=2) beats lower edits (6/7 at edit=1)!
    # Tie on (D=1, F1=8/9) at edit=2: lower lexical sequence wins exact_cost[2] and at_most[1].
    c1_low_f1 = apply_mutations(X0_DEFAULT, [(12, "U")])  # D=1, F1=6/7, edit=1
    c2_hi_lex_b = apply_mutations(X0_DEFAULT, [(12, "G"), (28, "G")])  # D=1, F1=8/9, edit=2
    c2_hi_lex_a = apply_mutations(X0_DEFAULT, [(12, "C"), (28, "G")])  # C < G lexically
    c3_hi_f1_same = apply_mutations(X0_DEFAULT, [(12, "C"), (28, "G"), (29, "G")])  # D=1, F1=8/9, edit=3 -> loses on edit_count=2

    e1_low = _make_entry(c1_low_f1, SS_D1_FEWER_PAIRS, mfe=-2.0, edit_count=1)
    e2_b = _make_entry(c2_hi_lex_b, SS_D1_MORE_PAIRS, mfe=-30.0, edit_count=2)  # more negative MFE must not beat c2_a
    e2_a = _make_entry(c2_hi_lex_a, SS_D1_MORE_PAIRS, mfe=-1.0, edit_count=2)
    e3_same = _make_entry(c3_hi_f1_same, SS_D1_MORE_PAIRS, mfe=-40.0, edit_count=3)

    # Include extra ensemble metadata (valid/None/missing) to verify it is ignored for MFE evaluation/ranking.
    e2_a_meta = {**e2_a, "ensemble_defect": 0.99, "target_probability": None}
    e2_b_meta = {**e2_b, "ensemble_defect": 0.01, "ensemble_status": "missing"}
    arch = [seed, e1_low, e2_b_meta, e2_a_meta, e3_same]

    out1 = evaluate_candidates(case, {"archive": arch, "setup_status": "ok", "stop_reason": "beam_exhausted", "error": None})
    assert out1["at_most"][0]["sequence"] == c1_low_f1
    assert out1["at_most"][1]["sequence"] == c2_hi_lex_a  # higher F1 beats lower edit count; lexical a < b; ensemble/MFE ignored
    assert out1["at_most"][2]["sequence"] == c2_hi_lex_a  # lower edit_count (2 < 3) beats c3_same
    assert out1["exact_cost"][2]["sequence"] == c2_hi_lex_a

    # Archive order invariance
    shuffled = list(reversed(arch))
    out2 = evaluate_candidates(case, {"archive": shuffled, "setup_status": "ok", "stop_reason": "beam_exhausted", "error": None})
    assert out1 == out2


def test_pareto_dominance_against_brute_force_oracle_and_ranking_independence():
    # Target with 5 pairs {(0,11),(1,10),(2,9),(3,8),(14,19)} and x0_dom having A-U at (21,28) -> D0=4.
    target5 = "((((....)))).." + "(....)" + "." * 10
    assert len(target5) == 30
    x0_dom = X0_DEFAULT[:21] + "A" + X0_DEFAULT[22:28] + "U" + X0_DEFAULT[29:]
    case5 = _make_case(case_id="dom_case", x0=x0_dom, target=target5, seed_ss=SS_D3_BASE, max_edits=3)
    seed5 = case5["seed_entry"]  # (0, 4)

    ss_d2_low_f1 = "(((......)))" + "." * 18
    # P_4tp_1fp? Wait: |T|=5 -> tp=4 gives lost=1, so +1 unexpected gives D=2!
    # "((((....)))).........(......)." has (21,28) -> let's count: 0..11 is 12, dots 12..20 is 9, '(' at 21, 22..27 is 6 dots, ')' at 28, '.' at 29 -> 12+9+1+6+1+1 = 30!
    ss_d2_hi_f1 = "((((....))))" + "." * 9 + "(......)."  # {(0,11),(1,10),(2,9),(3,8),(21,28)} -> |P|=5, tp=4 -> D=2, F1=8/10=0.80 > 0.75!

    c1_a = apply_mutations(x0_dom, [(12, "C")])
    c1_b = apply_mutations(x0_dom, [(12, "G")])
    c1_worse = apply_mutations(x0_dom, [(12, "U")])
    c2_hi_f1 = apply_mutations(x0_dom, [(12, "C"), (13, "C")])
    c3_tie_a = apply_mutations(x0_dom, [(12, "C"), (13, "C"), (20, "C")])
    c3_tie_b = apply_mutations(x0_dom, [(12, "G"), (13, "G"), (20, "G")])

    e1_a = _make_entry(c1_a, ss_d2_low_f1, edit_count=1, target=target5)  # (1, 2), F1=0.75
    e1_b = _make_entry(c1_b, ss_d2_low_f1, edit_count=1, target=target5)  # (1, 2), F1=0.75
    e1_w = _make_entry(c1_worse, SS_D3_BASE, edit_count=1, target=target5)  # (1, 4), dominated by seed (0,4) & e1_a
    e2_dom_winner = _make_entry(c2_hi_f1, ss_d2_hi_f1, edit_count=2, target=target5)  # (2, 2), F1=0.80 -> DOMINATED by (1,2), STILL wins b=2 ranking!
    e3_ta = _make_entry(c3_tie_a, ss_d2_low_f1, edit_count=3, target=target5)  # (3, 2) -> dominated
    e3_tb = _make_entry(c3_tie_b, ss_d2_hi_f1, edit_count=3, target=target5)  # (3, 2) -> dominated

    entries = [seed5, e1_a, e1_b, e1_w, e2_dom_winner, e3_ta, e3_tb]
    out = evaluate_candidates(case5, {"archive": entries, "setup_status": "ok", "stop_reason": "beam_exhausted", "error": None})

    exp_dom_ids, exp_pareto = _oracle_dominance(entries, "dom_case")
    assert out["dominated_candidate_ids"] == exp_dom_ids
    assert [p["sequence"] for p in out["pareto_frontier"]] == [p["sequence"] for p in exp_pareto]
    assert [p["edit_count"] for p in out["pareto_frontier"]] == [0, 1]  # seed + c1_a (lexical tie over c1_b)
    assert out["seed"]["dominated"] is False
    assert out["exact_cost"][1]["dominated"] is False
    assert out["exact_cost"][2]["dominated"] is True  # c2_hi_f1 IS dominated!
    assert out["recommendation"]["sequence"] == c2_hi_f1  # yet c2_hi_f1 WINS V2 ranking because F1=0.80 > 0.75!
    assert out["recommendation"]["dominated"] is True


def test_outcomes_recovery_empty_both_and_status_contracts():
    # 1. D0=0 -> already_matches, recovery_pct=None, both empty dot-bracket -> F1=1.0
    all_dots = "." * 30
    case_empty_both = _make_case(case_id="dots_both", target=all_dots, seed_ss=all_dots, max_edits=3)
    out_dots = evaluate_candidates(
        case_empty_both,
        {"archive": [case_empty_both["seed_entry"]], "setup_status": "ok", "stop_reason": "already_matches", "error": None},
    )
    assert out_dots["initial_distance"] == 0 and out_dots["seed"]["f1"] == 1.0
    assert out_dots["seed"]["recovery_pct"] is None and out_dots["recommendation"]["recovery_pct"] is None
    assert out_dots["outcome"] == "already_matches" and out_dots["stop_reason"] == "already_matches"

    # Error/watchdog fallback on matching seed keeps already_matches outcome with original error stop reason!
    out_dots_err = evaluate_candidates(
        case_empty_both,
        {"archive": [], "setup_status": "ok", "stop_reason": "worker_timeout", "error": "killed after 30s"},
    )
    assert out_dots_err["outcome"] == "already_matches"
    assert out_dots_err["stop_reason"] == "worker_timeout" and out_dots_err["error"] == "killed after 30s"
    assert out_dots_err["recommendation"]["sequence"] == X0_DEFAULT

    # 2. Timeout with valid improvement + ordinary fold_errors still retains improvement; timeout/worker_timeout with empty/seed -> no_improvement.
    case = _make_case(max_edits=3)
    c1 = apply_mutations(X0_DEFAULT, [(12, "C")])
    e1 = _make_entry(c1, SS_D1_FEWER_PAIRS, edit_count=1)
    out_to_imp = evaluate_candidates(
        case,
        {"archive": [case["seed_entry"], e1], "setup_status": "ok", "stop_reason": "timeout", "error": "2 fold error(s); last: bad"},
    )
    assert out_to_imp["outcome"] == "partial_recovery"
    assert out_to_imp["stop_reason"] == "timeout"
    assert out_to_imp["error"] == "2 fold error(s); last: bad"

    out_empty_fb = evaluate_candidates(
        case,
        {"archive": [], "setup_status": "ok", "stop_reason": "error", "error": "worker crashed"},
    )
    assert out_empty_fb["outcome"] == "no_improvement"
    assert out_empty_fb["recommendation"]["sequence"] == X0_DEFAULT
    assert out_empty_fb["exact_cost"][1:] == [None, None, None]

    # 3. Setup_error with nulls and empty collections; preserves error string.
    case_err = _make_case(setup_status="setup_error", error="seed fold failed")
    out_setup_err = evaluate_candidates(
        case_err,
        {"archive": [], "setup_status": "setup_error", "stop_reason": "error", "error": "seed fold failed"},
    )
    assert out_setup_err["outcome"] == "error"
    assert out_setup_err["setup_status"] == "setup_error" and out_setup_err["stop_reason"] == "error"
    assert out_setup_err["error"] == "seed fold failed"
    assert out_setup_err["initial_distance"] is None and out_setup_err["seed"] is None
    assert out_setup_err["exact_cost"] == [None, None, None, None] and out_setup_err["at_most"] == [None, None, None]
    assert out_setup_err["recommendation"] is None and out_setup_err["recommendation_id"] is None
    assert out_setup_err["pareto_frontier"] == [] and out_setup_err["dominated_candidate_ids"] == []
    assert out_setup_err["constraint_violations"] is None

    # Chapter 12 follow-up guard: fallback to case.error if run lacks 'error', precedence for explicit run.error (even None), reject malformed.
    out_case_fb = evaluate_candidates(
        _make_case(setup_status="setup_error", error="case setup err"),
        {"archive": [], "setup_status": "setup_error", "stop_reason": "error"},
    )
    assert out_case_fb["error"] == "case setup err"
    out_explicit_none = evaluate_candidates(
        _make_case(setup_status="setup_error", error="case setup err"),
        {"archive": [], "setup_status": "setup_error", "stop_reason": "error", "error": None},
    )
    assert out_explicit_none["error"] is None
    out_run_prec = evaluate_candidates(
        _make_case(setup_status="setup_error", error="case setup err"),
        {"archive": [], "setup_status": "setup_error", "stop_reason": "error", "error": "run err"},
    )
    assert out_run_prec["error"] == "run err"
    with pytest.raises(ValueError, match="setup_error preserved error"):
        evaluate_candidates(
            {**_make_case(setup_status="setup_error"), "error": 123},
            {"archive": [], "setup_status": "setup_error", "stop_reason": "error"},
        )

    # Reject ordinary empty archive and contradictory setup/stop states.
    for bad_run in (
        {"archive": [], "setup_status": "ok", "stop_reason": "fold_budget", "error": None},
        {"archive": [], "setup_status": "ok", "stop_reason": "worker_timeout", "error": ""},
        {"archive": [case["seed_entry"]], "setup_status": "ok", "stop_reason": "already_matches", "error": None},  # D0=3 != 0
        {"archive": [case_empty_both["seed_entry"], _make_entry(c1, all_dots, edit_count=1, target=all_dots)], "setup_status": "ok", "stop_reason": "already_matches", "error": None},
    ):
        with pytest.raises(ValueError):
            target_case = case_empty_both if "dots_both" in str(bad_run) or len(bad_run["archive"]) == 2 else case
            evaluate_candidates(target_case, bad_run)

    with pytest.raises(ValueError):
        evaluate_candidates(case_err, {"archive": [e1], "setup_status": "setup_error", "stop_reason": "error", "error": "bad"})
    with pytest.raises(ValueError):
        evaluate_candidates(case_err, {"archive": [], "setup_status": "setup_error", "stop_reason": "timeout", "error": "bad"})
    with pytest.raises(ValueError):
        evaluate_candidates(case_err, {"archive": [], "setup_status": "ok", "stop_reason": "error", "error": "mismatch"})


def test_hard_validation_all_candidates_and_case_leakage():
    case = _make_case(protected={2, 5}, max_edits=2)
    seed = case["seed_entry"]
    c_good = apply_mutations(X0_DEFAULT, [(12, "C")])
    e_good = _make_entry(c_good, SS_D0_EXACT, edit_count=1)  # best winner!

    # Compatible/all-dot targets AND valid incompatible targets must be accepted cleanly!
    incompat_target = ".....(.......)................"  # (5,13) has A-A in X0_DEFAULT
    case_incompat = _make_case(target=incompat_target, seed_ss="." * 30, max_edits=1)
    assert evaluate_candidates(
        case_incompat,
        {"archive": [case_incompat["seed_entry"]], "setup_status": "ok", "stop_reason": "space_exhausted", "error": None},
    )["outcome"] == "no_improvement"

    # Reference leakage & case contract errors
    with pytest.raises(ValueError, match="reference_sequence"):
        evaluate_candidates({**case, "reference_sequence": X0_DEFAULT}, {"archive": [seed], "setup_status": "ok", "stop_reason": "plateau"})
    with pytest.raises(ValueError):
        evaluate_candidates({**case, "protected": {30}}, {"archive": [seed], "setup_status": "ok", "stop_reason": "plateau"})
    with pytest.raises(ValueError):
        evaluate_candidates({**case, "max_edits": 4}, {"archive": [seed], "setup_status": "ok", "stop_reason": "plateau"})
    with pytest.raises(ValueError):
        evaluate_candidates(case, {"archive": [seed], "setup_status": "ok", "stop_reason": "plateau", "effective_settings": {"MAX_EDITS": 3}})

    # Losing/corrupt candidate entries mixed alongside a winning exact match must still fail evaluation (never skipped!).
    bad_entries = [
        "not_a_mapping",
        {"sequence": c_good, "structure": SS_D3_BASE},
        _make_entry(X0_DEFAULT[:29], SS_D3_BASE[:29], edit_count=1),
        {**_make_entry(c_good, SS_D3_BASE, edit_count=1), "sequence": c_good.replace("A", "T", 1)},
        _make_entry(apply_mutations(X0_DEFAULT, [(5, "C")]), SS_D3_BASE, edit_count=1),  # violates protected index 5!
        _make_entry(apply_mutations(X0_DEFAULT, [(12, "C"), (13, "C"), (14, "C")]), SS_D3_BASE, edit_count=3),  # > max_edits=2
        {**_make_entry(apply_mutations(X0_DEFAULT, [(12, "G")]), SS_D3_BASE, edit_count=1), "edit_count": 2},
        {**_make_entry(apply_mutations(X0_DEFAULT, [(12, "G")]), SS_D3_BASE, edit_count=1), "edit_count": True},
        {**_make_entry(apply_mutations(X0_DEFAULT, [(12, "G")]), SS_D3_BASE, edit_count=1), "edit_count": 1.0},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "structure": "[" + "." * 28 + "]"},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "structure": "..............(....)..........".replace("(....)", "(..)..")},  # span 3 incompatible/short
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "structure": "......(......)................"},  # (6,13) A-A incompatible
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "mfe": float("nan")},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "mfe": True},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "mfe": np.array([-1.0])},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "f1": float("inf")},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "f1": float("nan")},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "f1": True},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "f1": np.array([1.0])},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "f1": 0.5},
        {**e_good, "sequence": apply_mutations(X0_DEFAULT, [(12, "G")]), "distance": 99},
        {**_make_entry(apply_mutations(X0_DEFAULT, [(12, "G")]), SS_D3_BASE, edit_count=1), "distance": True},
    ]
    for bad in bad_entries:
        with pytest.raises(ValueError):
            evaluate_candidates(case, {"archive": [seed, e_good, bad], "setup_status": "ok", "stop_reason": "beam_exhausted"})

    for bad_run in (
        "not_a_mapping",
        {"archive": [seed]},
        {"archive": "bad", "setup_status": "ok", "stop_reason": "plateau"},
        {"archive": [seed], "setup_status": "ok", "stop_reason": ""},
        {"archive": [seed], "setup_status": "ok", "stop_reason": "plateau", "error": 123},
    ):
        with pytest.raises(ValueError):
            evaluate_candidates(case, bad_run)  # type: ignore[arg-type]

    # Duplicate sequences, missing seed, and mismatched seed MFE/structure fail cleanly.
    with pytest.raises(ValueError, match="duplicate sequence"):
        evaluate_candidates(case, {"archive": [seed, e_good, dict(e_good)], "setup_status": "ok", "stop_reason": "beam_exhausted"})
    with pytest.raises(ValueError, match="missing seed"):
        evaluate_candidates(case, {"archive": [e_good], "setup_status": "ok", "stop_reason": "beam_exhausted"})
    with pytest.raises(ValueError, match="disagrees with case seed_entry"):
        evaluate_candidates(case, {"archive": [{**seed, "mfe": -99.0}, e_good], "setup_status": "ok", "stop_reason": "beam_exhausted"})


def test_output_contract_ids_edits_json_immutability_and_zero_folds(monkeypatch):
    # Patch all folding/search/generation functions to prove evaluate_candidates calls NONE of them!
    def _forbid(*_a, **_kw):
        raise AssertionError("evaluate_candidates must not fold or generate sequences")

    monkeypatch.setattr(sa, "fold_mfe", _forbid)
    monkeypatch.setattr(sa, "fold_ensemble", _forbid)
    monkeypatch.setattr(RNA, "fold_compound", _forbid)
    monkeypatch.setattr(rs, "generate_moves", _forbid)
    monkeypatch.setattr(rs, "search", _forbid)

    case = _make_case(case_id="id_check:paired", protected={2}, max_edits=3)
    c2 = apply_mutations(X0_DEFAULT, [(12, "C"), (25, "U")])
    e2 = _make_entry(c2, SS_D0_EXACT, mfe=-7.5, edit_count=2)
    run = {"archive": [case["seed_entry"], e2], "setup_status": "ok", "stop_reason": "exact_found", "error": None}

    case_before = copy.deepcopy(case)
    run_before = copy.deepcopy(run)
    res = evaluate_candidates(case, run)
    assert case == case_before and run == run_before

    expected_seed_id = hashlib.sha256(f"id_check:paired\0{X0_DEFAULT}".encode("utf-8")).hexdigest()
    expected_cand_id = hashlib.sha256(f"id_check:paired\0{c2}".encode("utf-8")).hexdigest()
    assert res["seed"]["candidate_id"] == expected_seed_id
    assert res["recommendation_id"] == expected_cand_id
    assert res["recommendation"]["candidate_id"] == expected_cand_id

    # Different sequence or different case_id -> different candidate_id; same inputs under different stop_reason/method -> identical ID!
    res_other_id = evaluate_candidates({**case, "case_id": "id_check:unpaired"}, run)
    assert res_other_id["recommendation_id"] != expected_cand_id
    res_diff_stop = evaluate_candidates(case, {**run, "stop_reason": "beam_exhausted"})
    assert res_diff_stop["recommendation_id"] == expected_cand_id

    assert res["seed"]["edits"] == []
    assert res["recommendation"]["edits"] == [
        {"position": 12, "from_base": "A", "to_base": "C"},
        {"position": 25, "from_base": "A", "to_base": "U"},
    ]
    assert X0_DEFAULT[2] == c2[2]

    # Disjoint mutable output objects across slots and JSON safety (no NaN/NumPy types)
    res["recommendation"]["edits"][0]["position"] = 999
    assert res["at_most"][2]["edits"][0]["position"] == 12
    assert isinstance(res["recommendation"]["mfe"], float) and type(res["recommendation"]["distance"]) is int
    dumped = json.dumps(res, allow_nan=False)
    assert json.loads(dumped)["recommendation_id"] == expected_cand_id

    case_err = _make_case(setup_status="setup_error", error="boom")
    res_err = evaluate_candidates(case_err, {"archive": [], "setup_status": "setup_error", "stop_reason": "error", "error": "boom"})
    assert json.loads(json.dumps(res_err, allow_nan=False))["outcome"] == "error"


def test_search_and_real_viennarna_synthetic_integration():
    # 1. All 4 search methods against deterministic fake folder
    case_fake = _make_case(case_id="fake_int:paired", protected={2, 5}, max_edits=3)
    target_pairs = parse_pairs(TARGET_SS)

    def fake_folder(seq: str) -> dict:
        if seq[12] == "C" and seq[13] == "C":
            return {"structure": SS_D0_EXACT, "mfe": -8.0}
        if seq[12] == "U":
            return {"structure": SS_D1_FEWER_PAIRS, "mfe": -4.0}
        return {"structure": SS_D3_BASE, "mfe": -1.5}

    for method in ("random", "greedy", "beam", "guided_beam"):
        run = search(case_fake, method, settings={"FOLD_BUDGET": 30, "BRANCH_LIMIT": 8}, seed=42, folder=fake_folder)
        ev = evaluate_candidates(case_fake, run)
        arch_seqs = {e["sequence"] for e in run["archive"]}
        assert ev["recommendation"]["sequence"] in arch_seqs
        ds = [a["distance"] for a in ev["at_most"]]
        assert all(ds[i] >= ds[i + 1] for i in range(len(ds) - 1)) and ds[0] <= ev["initial_distance"]
        exp_dom, exp_pf = _oracle_dominance(run["archive"], case_fake["case_id"])
        assert ev["dominated_candidate_ids"] == exp_dom
        assert [p["sequence"] for p in ev["pareto_frontier"]] == [p["sequence"] for p in exp_pf]

    # 2. Real pinned ViennaRNA 30-nt synthetic integration across all 4 methods
    ref = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"
    target = ("(" * 8) + ("." * 14) + (")" * 8)
    x0 = apply_mutations(ref, [(2, "A")])
    seed_f = fold_mfe(x0)
    seed_cmp = compare_pairs(parse_pairs(target), parse_pairs(seed_f["structure"]))
    syn_case = {
        "case_id": "syn_30nt:G3A",
        "target_structure": target,
        "modified_sequence": x0,
        "protected": {2},
        "max_edits": 3,
        "seed_entry": {
            "sequence": x0,
            "structure": seed_f["structure"],
            "mfe": seed_f["mfe"],
            "distance": seed_cmp["distance"],
            "f1": seed_cmp["f1"],
            "edit_count": 0,
        },
    }
    t_pairs = parse_pairs(target)
    for method in ("random", "greedy", "beam", "guided_beam"):
        run = search(syn_case, method, seed=42)
        ev = evaluate_candidates(syn_case, run)
        for slot in [*ev["at_most"], *(e for e in ev["exact_cost"] if e is not None)]:
            s = slot["sequence"]
            assert s[2] == "A"
            assert sum(1 for a, b in zip(x0, s) if a != b) == slot["edit_count"]
            assert RNA.bp_distance(target, slot["structure"]) == slot["distance"]
            p_set = parse_pairs(slot["structure"])
            tp = len(t_pairs & p_set)
            assert math.isclose(slot["f1"], (2 * tp / (len(t_pairs) + len(p_set))), rel_tol=1e-12)
        ds = [a["distance"] for a in ev["at_most"]]
        assert all(ds[i] >= ds[i + 1] for i in range(len(ds) - 1))
        exp_dom, exp_pf = _oracle_dominance(run["archive"], "syn_30nt:G3A")
        assert ev["dominated_candidate_ids"] == exp_dom
        assert [p["sequence"] for p in ev["pareto_frontier"]] == [p["sequence"] for p in exp_pf]
