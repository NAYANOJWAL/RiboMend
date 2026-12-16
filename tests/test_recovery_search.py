"""Unit and integration tests for shared recovery action space, evaluator, and baselines."""

import copy
import random

import pytest
import RNA

from src.config import get_config
from src.mutation_analysis import apply_mutations
import src.recovery_search as rs
from src.recovery_search import (
    _guided_priority_terms,
    _order_beam_queue,
    _prepare_parent_guidance,
    generate_moves,
    search,
)
from src.structure_analysis import compare_pairs, fold_mfe, parse_pairs

SYN_REF = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"


def _make_simple_case(
    *,
    seq: str | None = None,
    target: str | None = None,
    protected: set[int] | None = None,
    max_edits: int = 3,
    folder=None,
    setup_status: str = "ok",
):
    x0 = ("GGGGAAAACCCC" + ("A" * 18)) if seq is None else seq
    t_ss = ("((((....))))" + ("." * 18)) if target is None else target
    locks = {0} if protected is None else set(protected)
    if setup_status == "setup_error":
        return {
            "case_id": "syn:err",
            "target_structure": t_ss,
            "modified_sequence": x0,
            "protected": locks,
            "seed_entry": None,
            "max_edits": max_edits,
            "setup_status": "setup_error",
            "error": "synthetic seed fold failed",
        }

    fold_fn = (lambda s: {"structure": "." * len(s), "mfe": 0.0}) if folder is None else folder
    seed_fold = fold_fn(x0)
    cmp_r = compare_pairs(parse_pairs(t_ss), parse_pairs(seed_fold["structure"]))
    seed_entry = {
        "sequence": x0,
        "structure": seed_fold["structure"],
        "mfe": float(seed_fold["mfe"]),
        "distance": int(cmp_r["distance"]),
        "f1": float(cmp_r["f1"]),
        "edit_count": 0,
    }
    return {
        "case_id": "syn:test",
        "target_structure": t_ss,
        "modified_sequence": x0,
        "protected": locks,
        "seed_entry": seed_entry,
        "max_edits": max_edits,
    }


# --- Contract, settings, leakage, setup_error, and already_matches tests ---


def test_case_validation_leakage_incompatibility_and_immutability():
    # Incompatible target (A-G at pair (0,11) and C-C etc.) is allowed in recovery.
    x0 = "AGGGAAAACCCC" + ("A" * 18)
    case = _make_simple_case(seq=x0, target="((((....))))" + ("." * 18), protected={0})
    original_case = copy.deepcopy(case)
    settings = {"FOLD_BUDGET": 5, "BRANCH_LIMIT": 4}
    original_settings = copy.deepcopy(settings)

    run = search(case, "greedy", settings=settings, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    assert run["setup_status"] == "ok"
    assert case == original_case
    assert settings == original_settings

    # Reject reference_sequence leakage in both search and generate_moves.
    leaked = {**case, "reference_sequence": "GGGGAAAACCCC" + ("A" * 18)}
    with pytest.raises(ValueError, match="reference_sequence"):
        search(leaked, "random")
    with pytest.raises(ValueError, match="reference_sequence"):
        generate_moves(case["seed_entry"], leaked)

    # Setup error and already_matches never call folder.
    calls = 0

    def forbid_folder(s: str) -> dict:
        nonlocal calls
        calls += 1
        return {"structure": "." * len(s), "mfe": 0.0}

    err_case = _make_simple_case(setup_status="setup_error")
    err_run = search(err_case, "random", folder=forbid_folder)
    assert calls == 0
    assert err_run["archive"] == []
    assert err_run["max_depth"] is None
    assert err_run["fold_calls"] == 0 and err_run["proposals"] == 0 and err_run["fold_errors"] == 0
    assert err_run["stop_reason"] == "error" and err_run["setup_status"] == "setup_error"
    assert isinstance(err_run["error"], str) and err_run["error"]

    match_case = _make_simple_case(folder=lambda s: {"structure": "((((....))))" + ("." * 18), "mfe": -5.0})
    match_run = search(match_case, "greedy", folder=forbid_folder)
    assert calls == 0
    assert len(match_run["archive"]) == 1 and match_run["archive"][0]["distance"] == 0
    assert match_run["fold_calls"] == 0 and match_run["proposals"] == 0 and match_run["max_depth"] == 0
    assert match_run["stop_reason"] == "already_matches"


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"modified_sequence": "T" * 30},
        {"modified_sequence": "A" * 29},
        {"target_structure": "((((....))))"},
        {"target_structure": "((((....)))"},
        {"target_structure": "(..)........" + "." * 18},
        {"protected": {True}},
        {"protected": {30}},
        {"protected": "0"},
        {"max_edits": 4},
        {"max_edits": True},
        {"case_id": "  "},
        {"seed_entry": None},
    ],
)
def test_rejects_malformed_case_fields(bad_patch):
    case = _make_simple_case()
    case.update(bad_patch)
    with pytest.raises(ValueError):
        search(case, "greedy", folder=lambda s: {"structure": "." * 30, "mfe": 0.0})


def test_rejects_bad_seed_method_and_settings_and_hash_stability():
    case = _make_simple_case(max_edits=2)

    for bad_m in ("hill_climb", "dfs", ""):
        with pytest.raises(ValueError, match="unsupported search method"):
            search(case, bad_m)

    # All four supported methods share setup_error, already_matches, and config_hash contract.
    no_fold = lambda s: (_ for _ in ()).throw(AssertionError("should not fold"))  # noqa: E731
    err_case = _make_simple_case(setup_status="setup_error")
    match_case = _make_simple_case(folder=lambda s: {"structure": "((((....))))" + ("." * 18), "mfe": -5.0})
    hashes_by_method = set()
    full_cfg = {**get_config(), "MAX_EDITS": 2}
    for m in ("random", "greedy", "beam", "guided_beam"):
        r_err = search(err_case, m, folder=no_fold)
        assert r_err["archive"] == [] and r_err["max_depth"] is None and r_err["stop_reason"] == "error"
        r_ok0 = search(match_case, m, folder=no_fold)
        assert len(r_ok0["archive"]) == 1 and r_ok0["stop_reason"] == "already_matches" and r_ok0["max_depth"] == 0
        hashes_by_method.add(search(case, m, settings=full_cfg, seed=42, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})["config_hash"])
    assert len(hashes_by_method) == 1

    r_w2 = search(case, "beam", settings={"BEAM_WIDTH": 2}, seed=42, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    r_w4 = search(case, "beam", settings={"BEAM_WIDTH": 4}, seed=42, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    assert r_w2["config_hash"] != r_w4["config_hash"]

    bad_seed_entry = {**case["seed_entry"], "distance": 99}
    with pytest.raises(ValueError, match="distance mismatch"):
        search({**case, "seed_entry": bad_seed_entry}, "greedy")

    incompat_case = _make_simple_case(seq="A" * 30, target="." * 30)
    # Build manually so A-A pairs trigger incompatible predicted pair error on seed_entry.
    bad_ss = "((((............))))" + "." * 10
    incompat_case["seed_entry"]["structure"] = bad_ss
    incompat_case["seed_entry"]["distance"] = 4
    incompat_case["seed_entry"]["f1"] = 0.0
    with pytest.raises(ValueError, match="incompatible base pair"):
        search(incompat_case, "random")

    for bad_cfg in (
        {"FOLD_BUDGET": 0},
        {"FOLD_BUDGET": True},
        {"BRANCH_LIMIT": 1.5},
        {"PROPOSAL_CAP": -2},
        {"BEAM_WIDTH": False},
        {"OFFLINE_TIMEOUT_S": 0},
        {"OFFLINE_TIMEOUT_S": float("nan")},
        {"OFFLINE_TIMEOUT_S": True},
        {"UNKNOWN_KEY": 1},
        {"MAX_EDITS": 3},  # conflicts with case max_edits=2
        {"TEMPERATURE": 25.0},
    ):
        with pytest.raises(ValueError):
            search(case, "random", settings=bad_cfg)

    with pytest.raises(ValueError):
        search(case, "random", seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        search(case, "random", seed=-1)

    no_fold = lambda s: (_ for _ in ()).throw(RuntimeError("stop quickly"))  # noqa: E731
    # Identical effective settings yield identical config_hash regardless of method or get_config().
    full_cfg = {**get_config(), "MAX_EDITS": 2}
    r_none = search(case, "random", settings=None, seed=42, folder=no_fold)
    r_full = search(case, "greedy", settings=full_cfg, seed=42, folder=no_fold)
    assert r_none["config_hash"] == r_full["config_hash"]

    r_diff_cap = search(case, "random", settings={"FOLD_BUDGET": 64}, seed=42, folder=no_fold)
    r_diff_seed = search(case, "random", settings=None, seed=7, folder=no_fold)
    r_diff_k = search({**case, "max_edits": 3}, "random", settings=None, seed=42, folder=no_fold)
    assert len({r_none["config_hash"], r_diff_cap["config_hash"], r_diff_seed["config_hash"], r_diff_k["config_hash"]}) == 4


# --- Shared monotone action space tests ---


def test_generate_moves_exact_single_and_pair_enumeration(monkeypatch):
    # Only pos 0, 1, 2, 29 editable; target has pairs (0, 29) and retained (1, 28) with pos 28 locked.
    x0 = "AG" + ("A" * 26) + "CU"
    target = "((" + ("." * 26) + "))"
    assert len(x0) == len(target) == 30
    # Pair (0,29) has bases ('A','U') (retained compatible); pair (1,28) has ('G','C') with pos 28 locked.
    editable = {0, 1, 2, 29}
    locks = set(range(30)) - editable
    case = _make_simple_case(seq=x0, target=target, protected=locks, max_edits=2)

    # Ensure no folding occurs during generate_moves.
    monkeypatch.setattr(rs, "fold_mfe", lambda s: (_ for _ in ()).throw(AssertionError("should not fold")))

    moves_k2 = generate_moves(case["seed_entry"], case)
    # Single moves: 4 editable * 3 alts = 12.
    # Coordinated pair moves on (0,29) where x0[0]='A', x0[29]='U':
    # From (AU,UA,CG,GC,GU,UG), those changing BOTH bases are UA, CG, GC, UG -> 4 moves.
    # Pair (1,28) has locked pos 28 -> 0 pair moves.
    assert len(moves_k2) == 12 + 4 == 16
    seqs = [m["sequence"] for m in moves_k2]
    assert seqs == sorted(seqs)
    assert len(set(seqs)) == 16
    for m in moves_k2:
        diffs = tuple(idx for idx, (a, b) in enumerate(zip(x0, m["sequence"])) if a != b)
        assert diffs == m["changed_positions"]
        assert set(diffs).isdisjoint(locks)
        assert 1 <= len(diffs) <= 2

    # Verify K=1 excludes coordinated pair moves.
    moves_k1 = generate_moves(case["seed_entry"], {**case, "max_edits": 1})
    assert len(moves_k1) == 12

    # Parent with 1 existing edit at pos 0 -> pos 0 no longer editable, pair (0,29) blocked, 3 editable left -> 9 moves.
    parent_e1 = {**case["seed_entry"], "sequence": apply_mutations(x0, [(0, "C")]), "edit_count": 1}
    moves_e1 = generate_moves(parent_e1, case)
    assert len(moves_e1) == 9
    assert all(m["sequence"][0] == "C" for m in moves_e1)  # no re-edit or reversion of pos 0

    # Parent at edit_count == K has empty queue.
    parent_k2 = {**case["seed_entry"], "sequence": apply_mutations(x0, [(0, "C"), (1, "U")]), "edit_count": 2}
    assert generate_moves(parent_k2, case) == []


def test_illegal_move_fails_visibly_not_as_fold_error(monkeypatch):
    case = _make_simple_case(max_edits=2)
    monkeypatch.setattr(
        rs,
        "generate_moves",
        lambda state, c: [{"sequence": apply_mutations(c["modified_sequence"], [(0, "U")]), "changed_positions": (0,)}],
    )
    with pytest.raises(RuntimeError, match="protected position"):
        search(case, "greedy", folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})


# --- Random and Greedy baseline mechanics, caps, duplicates, errors, fake clock ---


def test_random_search_queue_reuse_revisits_exhaustion_and_no_exact_stop(monkeypatch):
    # Restrict editable positions to {1, 2, 3} -> total search space for K=2:
    # 3 positions, each 3 alts -> C(3,1)*3 + C(3,2)*9 = 9 + 27 = 36 distinct mutated sequences!
    # Put target stem at positions (12..15, 20..23) so edits in {1,2,3} keep target stem compatible!
    locks = set(range(30)) - {1, 2, 3}
    x0 = ("A" * 12) + "GGGGAAAACCCC" + ("A" * 6)
    target = ("." * 12) + "((((....))))" + ("." * 6)
    case = _make_simple_case(seq=x0, target=target, protected=locks, max_edits=2)

    gen_calls = 0
    orig_gen = rs.generate_moves

    def spy_gen(state, c):
        nonlocal gen_calls
        gen_calls += 1
        return orig_gen(state, c)

    monkeypatch.setattr(rs, "generate_moves", spy_gen)

    calls = 0

    def folder(s: str) -> dict:
        nonlocal calls
        calls += 1
        # One exact match and one failure to verify random continues past exact and counts error once.
        if s[1] == "G" and s[2] == "U":
            raise RuntimeError("transient fold error")
        if s[1] == "C":
            return {"structure": target, "mfe": -6.0}  # D = 0 exact match
        return {"structure": "." * 30, "mfe": 1.0}  # worse/unchanged

    # With BRANCH_LIMIT=2 and FOLD_BUDGET=100, random visits seed > 2 times (9 single moves)
    # and explores whole space of 36 mutants until space_exhausted!
    run = search(
        case,
        "random",
        settings={"FOLD_BUDGET": 100, "BRANCH_LIMIT": 2, "PROPOSAL_CAP": 500},
        seed=11,
        folder=folder,
    )
    assert run["stop_reason"] == "space_exhausted"
    assert run["fold_calls"] == calls == 36
    assert run["fold_errors"] >= 1
    assert isinstance(run["error"], str) and "fold error" in run["error"]
    assert len(run["archive"]) == 37 - run["fold_errors"]  # seed + unique valid children
    assert run["proposals"] >= run["fold_calls"]  # includes cross-parent duplicate proposals
    assert any(e["distance"] == 0 for e in run["archive"][1:])
    # Queue is generated at most once per valid archived sequence with edit_count < K.
    max_parents = sum(1 for e in run["archive"] if e["edit_count"] < 2)
    assert gen_calls <= max_parents

    # All-locked case marks seed exhausted immediately with 0 folds.
    locked_case = _make_simple_case(protected=set(range(30)))
    r_locked = search(locked_case, "random", folder=folder)
    assert r_locked["stop_reason"] == "space_exhausted"
    assert r_locked["fold_calls"] == 0


def test_greedy_mechanics_plateau_f1_pair_jump_and_tiebreak(monkeypatch):
    # Case 1: Strict D improvement only; equal D with higher F1 stops with 'plateau'.
    # Include compatible G-C at (14, 19) so unexpected pair (14,19) is chemically valid on x0.
    x0 = "GGGGAAAACCCCAA" + "GAAAAC" + ("A" * 10)
    target = "((((....))))" + ("." * 18)  # 4 pairs
    # Seed has 1 pair (3,8) -> D0 = 3, F1 = 2/5.
    seed_ss = "...(....)..." + ("." * 18)
    case = _make_simple_case(
        seq=x0,
        target=target,
        protected=set(range(30)) - {15, 16},
        max_edits=2,
        folder=lambda s: {"structure": seed_ss, "mfe": -1.0},
    )

    def same_d_higher_f1_folder(s: str) -> dict:
        # Target pairs {(0,11),(1,10),(2,9),(3,8)}; predict {(2,9),(3,8),(14,19)} -> D = 2 + 1 = 3, F1 = 4/7 > 2/5.
        ss = "..((....))....(....).........."
        return {"structure": ss, "mfe": -3.0}

    r_plat = search(case, "greedy", settings={"BRANCH_LIMIT": 20}, folder=same_d_higher_f1_folder)
    assert r_plat["stop_reason"] == "plateau"
    assert r_plat["archive"][0]["distance"] == 3
    # Retained rejected higher-F1 / same-D alternatives in archive without expanding them.
    assert len(r_plat["archive"]) > 1
    assert any(e["distance"] == 3 and e["f1"] > r_plat["archive"][0]["f1"] for e in r_plat["archive"][1:])
    assert r_plat["max_depth"] == 1 and all(e["edit_count"] <= 1 for e in r_plat["archive"])

    # Tie-breaker check on equal D using _search_key = (distance, -f1, edit_count, sequence):
    # Target pairs {(0,11),(1,10),(2,9),(3,8)}; editable={15}, K=1.
    # Candidate mut 15->C gives 2 target pairs -> D=2, F1=4/6=0.667.
    # Candidate mut 15->G gives 3 target pairs + (14,19) -> D=2, F1=6/8=0.75 (wins on -f1!).
    locks_tie = set(range(30)) - {15}
    case_tie = _make_simple_case(seq=x0, target=target, protected=locks_tie, max_edits=1)

    def tie_folder(s: str) -> dict:
        if s[15] == "C":
            return {"structure": "..((....)).." + ("." * 18), "mfe": -2.0}
        if s[15] == "G":
            return {"structure": ".(((....)))...(....)..........", "mfe": -1.0}
        return {"structure": "." * 30, "mfe": 0.0}

    r_tie = search(case_tie, "greedy", settings={"BRANCH_LIMIT": 10}, seed=42, folder=tie_folder)
    assert r_tie["stop_reason"] == "edit_limit"
    best_tie = min(r_tie["archive"][1:], key=lambda e: (e["distance"], -e["f1"], e["edit_count"], e["sequence"]))
    assert best_tie["sequence"][15] == "G"

    # Case 2: Pair jump adds 2 edits directly and hits edit_limit at K=2 with D>0; failures consume branch limit.
    # Fix editable {1, 2, 27} with target pair (1, 27) and seed distance 5.
    x0_p = "GGGGAAAACCCC" + ("A" * 18)
    t_p5 = "(((((...)))))" + ("." * 17)  # (0,12),(1,11),(2,10),(3,9),(4,8) -> 5 pairs, (1,11) editable!
    locks_p = set(range(30)) - {1, 11}
    case_p = _make_simple_case(seq=x0_p, target=t_p5, protected=locks_p, max_edits=2)

    calls = 0

    def pair_jump_folder(s: str) -> dict:
        nonlocal calls
        calls += 1
        # Failed 1-site edit when only pos 1 changed -> consumes branch limit!
        if s[1] != x0_p[1] and s[11] == x0_p[11]:
            return {"structure": "bad_len", "mfe": 0.0}  # invalid -> fold_error
        if s[1] != x0_p[1] and s[11] != x0_p[11]:
            # Coordinated 2-site move reaches D=2 < D0=5 with edit_count=2 == K!
            return {"structure": ".(((.....)))" + ("." * 18), "mfe": -4.0}
        return {"structure": "." * 30, "mfe": 0.0}

    r_jump = search(case_p, "greedy", settings={"BRANCH_LIMIT": 12}, seed=42, folder=pair_jump_folder)
    assert r_jump["stop_reason"] == "edit_limit"
    assert r_jump["max_depth"] == 2
    assert r_jump["fold_errors"] > 0
    assert any(e["edit_count"] == 2 and e["sequence"][1] != x0_p[1] and e["sequence"][11] != x0_p[11] for e in r_jump["archive"])

    # All-error greedy terminates cleanly with no_child_or_limit and seed-only archive.
    r_all_err = search(case, "greedy", settings={"BRANCH_LIMIT": 3}, folder=lambda s: (_ for _ in ()).throw(RuntimeError("boom")))
    assert r_all_err["stop_reason"] == "no_child_or_limit"
    assert len(r_all_err["archive"]) == 1 and r_all_err["fold_calls"] == 3 and r_all_err["fold_errors"] == 3

    # Greedy exact_found at edit_count=1 < K=3, plus BRANCH_LIMIT=2 cap and invalid fold return (no retry).
    locks_ex = set(range(30)) - {15, 16}
    case_ex = _make_simple_case(seq=x0, target=target, protected=locks_ex, max_edits=3)
    seen_seqs: list[str] = []

    def exact_or_invalid_folder(s: str) -> dict:
        seen_seqs.append(s)
        if s[15] == "C" and s[16] == "A":
            return {"structure": "((((....))))" + ("." * 18), "mfe": -5.0}
        if s[15] == "G" and s[16] == "A":
            return {"structure": "((((....)))" + ("." * 19), "mfe": float("nan")}  # invalid return -> fold_error
        return {"structure": "." * 30, "mfe": 0.0}

    r_ex = search(case_ex, "greedy", settings={"BRANCH_LIMIT": 12}, seed=42, folder=exact_or_invalid_folder)
    assert r_ex["stop_reason"] == "exact_found"
    assert r_ex["max_depth"] == 1
    assert r_ex["fold_errors"] == 1
    assert len(seen_seqs) == len(set(seen_seqs))  # invalid fold sequence not retried

    # Protected index insertion order does not affect search outcome or counters.
    case_a = _make_simple_case(seq=x0, target=target, protected=[20, 2, 19, 18, 0, 1], max_edits=2)  # type: ignore[arg-type]
    case_b = _make_simple_case(seq=x0, target=target, protected={1, 0, 18, 19, 2, 20}, max_edits=2)
    ra = search(case_a, "random", settings={"FOLD_BUDGET": 10}, seed=42, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    rb = search(case_b, "random", settings={"FOLD_BUDGET": 10}, seed=42, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    assert ra["archive"] == rb["archive"] and ra["fold_calls"] == rb["fold_calls"] and ra["proposals"] == rb["proposals"]


def test_deterministic_fake_clock_timeouts_and_stop_precedence(monkeypatch):
    # Protect target stem (0..11) so any move in editable positions keeps target pairs valid.
    case = _make_simple_case(protected=set(range(12)), max_edits=2)
    target = case["target_structure"]

    # 1. Timeout right after proposal generation -> 0 folds executed.
    t_now = 0.0

    def fake_clock():
        return t_now

    orig_gen = rs.generate_moves

    def slow_gen(state, c):
        nonlocal t_now
        t_now += 2.0  # exceeds OFFLINE_TIMEOUT_S=1.0 right after generation
        return orig_gen(state, c)

    monkeypatch.setattr(rs, "generate_moves", slow_gen)
    calls_0 = 0

    def zero_check(s: str) -> dict:
        nonlocal calls_0
        calls_0 += 1
        return {"structure": "." * len(s), "mfe": 0.0}

    r_after_gen = search(case, "greedy", settings={"OFFLINE_TIMEOUT_S": 1.0}, folder=zero_check, clock=fake_clock)
    assert r_after_gen["stop_reason"] == "timeout"
    assert calls_0 == 0 and r_after_gen["fold_calls"] == 0
    monkeypatch.undo()

    # 2. Timeout during a fold retains that completed valid fold (even D=0 exact!) and stops before starting another.
    # Also hits FOLD_BUDGET=1 and PROPOSAL_CAP=1 simultaneously -> timeout > fold_budget > proposal_budget > exact_found!
    clock_t = 0.0

    def step_clock():
        return clock_t

    fold_count = 0

    def slow_exact_folder(s: str) -> dict:
        nonlocal clock_t, fold_count
        fold_count += 1
        clock_t += 5.0  # crosses 2.0s deadline during first fold
        return {"structure": target, "mfe": -6.0}

    r_coincide = search(
        case,
        "greedy",
        settings={"OFFLINE_TIMEOUT_S": 2.0, "FOLD_BUDGET": 1, "PROPOSAL_CAP": 1},
        folder=slow_exact_folder,
        clock=step_clock,
    )
    assert fold_count == 1 and r_coincide["fold_calls"] == 1
    assert r_coincide["stop_reason"] == "timeout"  # timeout beats fold_budget, proposal_budget, and exact_found!
    assert len(r_coincide["archive"]) == 2 and r_coincide["archive"][1]["distance"] == 0

    # 3. Fold budget beats exact_found when timeout has not fired.
    clock_fast = lambda: 0.0  # noqa: E731
    r_fb = search(
        case,
        "greedy",
        settings={"OFFLINE_TIMEOUT_S": 30.0, "FOLD_BUDGET": 1, "PROPOSAL_CAP": 1},
        folder=lambda s: {"structure": target, "mfe": -6.0},
        clock=clock_fast,
    )
    assert r_fb["stop_reason"] == "fold_budget"

    # 4. Proposal budget checks: last proposal reaching PROPOSAL_CAP folds when time/fold budget permit,
    # while duplicates hitting exact PROPOSAL_CAP stop with proposal_budget before space_exhausted.
    locks_p = set(range(30)) - {1}
    case_prop = _make_simple_case(protected=locks_p, max_edits=1)
    r_prop = search(
        case_prop,
        "random",
        settings={"FOLD_BUDGET": 100, "PROPOSAL_CAP": 3},
        folder=lambda s: {"structure": "." * 30, "mfe": 0.0},
    )
    assert r_prop["proposals"] == 3 and r_prop["fold_calls"] == 3 and r_prop["stop_reason"] == "proposal_budget"

    # Non-trivial queue: 1-site unique proposals reaching PROPOSAL_CAP=2 fold completely.
    r_last_prop = search(
        _make_simple_case(protected=set(range(30)) - {15, 16}, max_edits=1),
        "greedy",
        settings={"FOLD_BUDGET": 10, "BRANCH_LIMIT": 10, "PROPOSAL_CAP": 2},
        folder=lambda s: {"structure": "." * 30, "mfe": 0.0},
    )
    assert r_last_prop["proposals"] == 2 and r_last_prop["fold_calls"] == 2 and r_last_prop["stop_reason"] == "proposal_budget"


def test_part1_corrections_a_b_c(monkeypatch):
    # A. Exception inside compare_pairs during candidate scoring propagates visibly (not caught as fold_errors).
    case = _make_simple_case(protected=set(range(30)) - {15}, max_edits=1)
    real_cmp = rs.compare_pairs
    call_idx = 0

    def broken_on_candidate(t, p):
        nonlocal call_idx
        call_idx += 1
        if call_idx >= 2:  # pass seed validation, fail on first candidate scoring
            raise RuntimeError("internal metric bug")
        return real_cmp(t, p)

    monkeypatch.setattr(rs, "compare_pairs", broken_on_candidate)
    with pytest.raises(RuntimeError, match="internal metric bug"):
        search(case, "greedy", folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    monkeypatch.undo()

    # B. Deadline expiring after duplicate/legality check stops BEFORE marking visited or calling folder, counting proposal.
    t_clock = 0.0

    def tick_on_visited_check():
        nonlocal t_clock
        return t_clock

    real_legal = rs._verify_monotone_legal_move

    def slow_legal(*args, **kwargs):
        nonlocal t_clock
        res = real_legal(*args, **kwargs)
        t_clock = 5.0  # cross deadline right during legality verification
        return res

    monkeypatch.setattr(rs, "_verify_monotone_legal_move", slow_legal)
    fold_calls = 0

    def spy_fold(s: str) -> dict:
        nonlocal fold_calls
        fold_calls += 1
        return {"structure": "." * 30, "mfe": 0.0}

    r_pre_fold_to = search(
        case,
        "beam",
        settings={"OFFLINE_TIMEOUT_S": 1.0},
        folder=spy_fold,
        clock=tick_on_visited_check,
    )
    assert r_pre_fold_to["stop_reason"] == "timeout"
    assert r_pre_fold_to["proposals"] == 1
    assert r_pre_fold_to["fold_calls"] == 0 and fold_calls == 0
    monkeypatch.undo()

    # C. Non-target 2-site proposal and target 2-site incompatible proposal fail loudly before folding.
    bad_non_target = apply_mutations(case["modified_sequence"], [(15, "C"), (16, "C")])
    monkeypatch.setattr(
        rs,
        "generate_moves",
        lambda state, c: [{"sequence": bad_non_target, "changed_positions": (15, 16)}],
    )
    with pytest.raises(RuntimeError, match="not a target pair"):
        search(_make_simple_case(protected=set(range(30)) - {15, 16}, max_edits=2), "guided_beam", folder=spy_fold)
    assert fold_calls == 0

    bad_incompat_pair = apply_mutations("GGGGAAAACCCC" + ("A" * 18), [(0, "A"), (11, "A")])  # (0,11) is target pair, A-A invalid
    monkeypatch.setattr(
        rs,
        "generate_moves",
        lambda state, c: [{"sequence": bad_incompat_pair, "changed_positions": (0, 11)}],
    )
    with pytest.raises(RuntimeError, match="incompatible pair"):
        search(_make_simple_case(protected={2}, max_edits=2), "beam", folder=spy_fold)
    assert fold_calls == 0


# --- Guided structural priority, beam layers, and mechanism tests ---


def test_guided_priority_terms_ordering_and_recomputation():
    # Target pairs: {(0,11), (1,10), (2,9), (3,8)}.
    # Current parent: G->A at 0 (incompat lost (0,11) A-C), compat lost (1,10) G-C and (3,8) G-C,
    # retained pair (2,9) G-C, unexpected nested pair (3,7) G-C (pos 7 is 'C', so pos 3 is BOTH lost and unexpected; pos 7 is unexpected-only).
    target = "((((....))))" + ("." * 18)
    seq = "AGGGAAACCCCC" + ("A" * 18)  # pos 0='A', pos 11='C'; pos 3='G', pos 7='C'; pos 2='G', pos 9='C'
    parent_ss = "..((...).)" + ("." * 20)  # pairs {(2,9), (3,7)}
    assert len(seq) == len(target) == len(parent_ss) == 30

    target_pairs = parse_pairs(target)
    g = _prepare_parent_guidance(seq, parent_ss, target_pairs)
    assert g["lost"] == {(0, 11), (1, 10), (3, 8)}
    assert g["unexpected"] == {(3, 7)}
    assert g["incompatible_lost"] == [(0, 11)]

    # Hand-calculated priority tuples (restored, lost_hits, unexpected_hits):
    # 1. Restore (0,11) via 1-site pos 0 A->G (G-C): (1, 1, 0)
    cand_r1 = apply_mutations(seq, [(0, "G")])
    assert _guided_priority_terms(cand_r1, (0,), g) == (1, 1, 0)

    # 2. Coordinated 2-site restore (0,11) -> (U, A): (1, 2, 0)
    cand_r2 = apply_mutations(seq, [(0, "U"), (11, "A")])
    assert _guided_priority_terms(cand_r2, (0, 11), g) == (1, 2, 0)

    # 3. Coordinated 2-site on compat-lost (1,10) -> (A, U) (compat-to-compat is NOT restoration!): (0, 2, 0)
    cand_compat = apply_mutations(seq, [(1, "A"), (10, "U")])
    assert _guided_priority_terms(cand_compat, (1, 10), g) == (0, 2, 0)

    # 4. 1-site edit on overlapping site 3 (in BOTH lost_endpoints and unexpected_endpoints): (0, 1, 1)
    cand_overlap = apply_mutations(seq, [(3, "U")])
    assert _guided_priority_terms(cand_overlap, (3,), g) == (0, 1, 1)

    # 5. 1-site edit on lost-only site 1 -> (0, 1, 0)
    cand_lost = apply_mutations(seq, [(1, "U")])
    assert _guided_priority_terms(cand_lost, (1,), g) == (0, 1, 0)

    # 6. 1-site edit on unexpected-only site 7 -> (0, 0, 1)
    cand_unexp = apply_mutations(seq, [(7, "G")])
    assert _guided_priority_terms(cand_unexp, (7,), g) == (0, 0, 1)

    # 7. 1-site edit on retained site 2 or unaffected site 25 -> (0, 0, 0)
    cand_ret = apply_mutations(seq, [(2, "A")])
    cand_unaff = apply_mutations(seq, [(25, "G")])
    assert _guided_priority_terms(cand_ret, (2,), g) == (0, 0, 0)
    assert _guided_priority_terms(cand_unaff, (25,), g) == (0, 0, 0)

    # Verify strict descending priority order and that unguided/guided preserve exact move set.
    case = _make_simple_case(seq=seq, target=target, protected=set(), max_edits=2, folder=lambda s: {"structure": parent_ss, "mfe": -3.0})
    queue = generate_moves(case["seed_entry"], case)
    q_ung = _order_beam_queue(queue, parent=case["seed_entry"], target_pairs=target_pairs, rng=random.Random(42), guided=False)
    q_gui = _order_beam_queue(queue, parent=case["seed_entry"], target_pairs=target_pairs, rng=random.Random(42), guided=True)
    assert {m["sequence"] for m in q_ung} == {m["sequence"] for m in queue}
    assert {m["sequence"] for m in q_gui} == {m["sequence"] for m in queue}

    terms_seq = [_guided_priority_terms(m["sequence"], m["changed_positions"], g) for m in q_gui]
    assert terms_seq == sorted(terms_seq, reverse=True)
    # Specifically verify (1,2,0) entries precede (1,1,0) entries precede (0,2,0) precede (0,1,1) precede (0,0,0).
    idx_r2 = q_gui.index({"sequence": cand_r2, "changed_positions": (0, 11)})
    idx_r1 = q_gui.index({"sequence": cand_r1, "changed_positions": (0,)})
    idx_compat = q_gui.index({"sequence": cand_compat, "changed_positions": (1, 10)})
    idx_over = q_gui.index({"sequence": cand_overlap, "changed_positions": (3,)})
    idx_unexp = q_gui.index({"sequence": cand_unexp, "changed_positions": (7,)})
    idx_unaff = q_gui.index({"sequence": cand_unaff, "changed_positions": (25,)})
    assert idx_r2 < idx_r1 < idx_compat < idx_over < idx_unexp < idx_unaff

    # Tied priority items break by seeded RNG and reproducibly with same seed.
    q_gui_2 = _order_beam_queue(queue, parent=case["seed_entry"], target_pairs=target_pairs, rng=random.Random(42), guided=True)
    assert q_gui == q_gui_2

    # When parent fold changes (e.g., (0,11) becomes paired in parent), features recompute for that new parent!
    g_new = _prepare_parent_guidance(seq, target, target_pairs)
    assert g_new["lost"] == set() and g_new["incompatible_lost"] == []
    assert _guided_priority_terms(cand_r1, (0,), g_new) == (0, 0, 0)


def test_beam_layers_merging_empty_layer_pruning_continuation_and_bounds():
    # Editable: {1, 10, 16} with target pairs {(0,11),(1,10),(2,9),(3,8)}; G-C at (1,10) so coordinated jump (1,10) is legal,
    # and pos 16 is unpaired in target so mutating pos 16 preserves all target pair compatibilities.
    x0 = "GGGGAAAACCCC" + ("A" * 18)
    target = "((((....))))" + ("." * 18)
    locks = set(range(30)) - {1, 10, 16}
    # Start at seed distance 4 (all dots).
    case = _make_simple_case(seq=x0, target=target, protected=locks, max_edits=3)

    # Case A: cost-1 children all fail (layers[1] empty!), while a cost-0 2-site move reaches cost=2,
    # and cost=2 expands cleanly to exact D=0 at cost=3 (never expanded further, continues past exact)!
    def jump_then_solve_folder(s: str) -> dict:
        edits = sum(a != b for a, b in zip(x0, s))
        if edits == 1:
            raise RuntimeError("all 1-edit folds fail")
        if edits == 2:
            if s[1] == "A" and s[10] == "U":
                return {"structure": ".(........)." + ("." * 18), "mfe": -2.0}
            return {"structure": "." * 30, "mfe": 0.0}
        if edits == 3:
            if s[1] == "A" and s[10] == "U" and s[16] == "U":
                return {"structure": "((((....))))" + ("." * 18), "mfe": -6.0}  # D=0 exact at cost 3!
            return {"structure": "." * 30, "mfe": 0.0}
        return {"structure": "." * 30, "mfe": 0.0}

    r_empty1 = search(
        case,
        "beam",
        settings={"BEAM_WIDTH": 2, "BRANCH_LIMIT": 50, "FOLD_BUDGET": 500},
        seed=42,
        folder=jump_then_solve_folder,
    )
    assert r_empty1["stop_reason"] == "beam_exhausted"
    assert r_empty1["max_depth"] == 3
    assert any(e["distance"] == 0 and e["edit_count"] == 3 for e in r_empty1["archive"])

    # Case B: Worse parent (D=5 > D0=4) kept in BEAM_WIDTH=2 beam still yields exact recovery at cost 2,
    # continues past exact match, and retains pruned D=6 entries in archive.
    x0_b = "AGGCAAAAGCCGAA" + "GAAAAC" + "AA" + "GAAAAC" + "AA"  # (0,11) C-G when s[0]='C'; (14,19)&(22,27) G-C
    assert len(x0_b) == 30
    locks_b = set(range(30)) - {0, 20}
    case_b = _make_simple_case(seq=x0_b, target=target, protected=locks_b, max_edits=2)

    def worse_parent_folder(s: str) -> dict:
        edits = sum(a != b for a, b in zip(x0_b, s))
        if edits == 1 and s[0] == "U":
            return {"structure": "((........))" + ("." * 18), "mfe": -2.0}  # D = 2 (Rank 1)
        if edits == 1 and s[0] == "C":
            return {"structure": "..............(....)..........", "mfe": -1.0}  # D = 5 > D0=4 (Rank 2)
        if edits == 1:
            return {"structure": "..............(....)..(....).." , "mfe": -0.5}  # D = 6 (Ranks 3-6, pruned at width=2)
        if edits == 2 and s[0] == "C" and s[20] == "U":
            return {"structure": target, "mfe": -7.0}  # exact at depth 2 via worse D=5 parent
        return {"structure": "." * 30, "mfe": 0.0}

    r_b = search(
        case_b,
        "beam",
        settings={"BEAM_WIDTH": 2, "BRANCH_LIMIT": 20, "FOLD_BUDGET": 500},
        seed=42,
        folder=worse_parent_folder,
    )
    assert r_b["stop_reason"] == "beam_exhausted"
    exact_idx = next(idx for idx, e in enumerate(r_b["archive"]) if e["distance"] == 0)
    assert exact_idx < len(r_b["archive"]) - 1  # beam continues after exact match!
    assert any(e["edit_count"] == 1 and e["distance"] == 5 for e in r_b["archive"])
    assert any(e["edit_count"] == 1 and e["distance"] == 6 for e in r_b["archive"])  # pruned children archived

    # Verify pruning excludes D=5 child from expansion when BEAM_WIDTH=1.
    r_pruned = search(
        case_b,
        "beam",
        settings={"BEAM_WIDTH": 1, "BRANCH_LIMIT": 20, "FOLD_BUDGET": 500},
        seed=42,
        folder=worse_parent_folder,
    )
    assert any(e["edit_count"] == 1 and e["distance"] == 5 for e in r_pruned["archive"])  # pruned but archived
    assert not any(e["distance"] == 0 for e in r_pruned["archive"])  # D=5 parent was pruned at width=1

    # Case C: Verify theoretical upper bound branch * (1 + (K - 1) * width) and full-lock termination.
    for width in (2, 4):
        for k_val in (1, 2, 3):
            bound = 3 * (1 + (k_val - 1) * width)
            spy_calls = 0

            def counting_folder(s: str) -> dict:
                nonlocal spy_calls
                spy_calls += 1
                return {"structure": "." * 30, "mfe": 0.0}

            r_bnd = search(
                _make_simple_case(protected={2}, max_edits=k_val),
                "guided_beam",
                settings={"BEAM_WIDTH": width, "BRANCH_LIMIT": 3, "FOLD_BUDGET": 500},
                seed=42,
                folder=counting_folder,
            )
            assert r_bnd["fold_calls"] == spy_calls <= bound

    r_lock_beam = search(_make_simple_case(protected=set(range(30))), "guided_beam", folder=lambda s: {"structure": "." * 30, "mfe": 0.0})
    assert r_lock_beam["stop_reason"] == "beam_exhausted" and r_lock_beam["fold_calls"] == 0


def test_guided_beam_mechanism_on_tiny_branch_cap():
    # Mechanism test (not a benchmark superiority claim): with BRANCH_LIMIT=1, K=1, guided_beam
    # prioritizes restoring incompatible lost pair (2, 27) over ~80 non-restoring edits.
    x0 = "GGACGCGC" + ("A" * 14) + "GCGCGCCC"  # G3A makes (2,27) A-C incompatible!
    target = ("(" * 8) + ("." * 14) + (")" * 8)
    seed_ss = "((.(((((" + ("." * 14) + ")))))))."
    c28u = apply_mutations(x0, [(27, "U")])  # restores (2, 27) to A-U!

    case = _make_simple_case(
        seq=x0,
        target=target,
        protected={2},
        max_edits=1,
        folder=lambda s: {"structure": seed_ss if s == x0 else (target if s == c28u else seed_ss), "mfe": -10.0},
    )
    r_mech = search(
        case,
        "guided_beam",
        settings={"BRANCH_LIMIT": 2, "BEAM_WIDTH": 1, "FOLD_BUDGET": 10},
        seed=42,
        folder=lambda s: {"structure": target if s == c28u else seed_ss, "mfe": -12.0 if s == c28u else -9.0},
    )
    assert r_mech["fold_calls"] == 2
    assert any(e["sequence"] == c28u and e["distance"] == 0 for e in r_mech["archive"])


def test_real_viennarna_30nt_synthetic_integration_and_reproducibility():
    # Build original target structure externally on the approved 30-nt synthetic sequence.
    orig_fold = fold_mfe(SYN_REF)
    target_ss = orig_fold["structure"]
    orig_pairs = parse_pairs(target_ss)
    assert len(orig_pairs) == 8

    # Mutate 1-based position 3 (0-based 2): G -> A; fold seed externally; lock position {2}.
    assert SYN_REF[2] == "G"
    x0 = apply_mutations(SYN_REF, [(2, "A")])
    seed_fold = fold_mfe(x0)
    seed_cmp = compare_pairs(orig_pairs, parse_pairs(seed_fold["structure"]))
    assert seed_cmp["distance"] == 5
    assert seed_cmp["f1"] == pytest.approx(2.0 / 3.0)

    case = {
        "case_id": "syn_30nt:G3A",
        "target_structure": target_ss,
        "modified_sequence": x0,
        "protected": {2},
        "max_edits": 3,
        "seed_entry": {
            "sequence": x0,
            "structure": seed_fold["structure"],
            "mfe": seed_fold["mfe"],
            "distance": seed_cmp["distance"],
            "f1": seed_cmp["f1"],
            "edit_count": 0,
        },
    }

    # Check compensatory candidate C28U (0-based 27: C -> U) exists in action space and restores target on restricted fixture.
    moves = generate_moves(case["seed_entry"], case)
    c28u_seq = apply_mutations(x0, [(27, "U")])
    assert any(m["sequence"] == c28u_seq and m["changed_positions"] == (27,) for m in moves)

    restricted_case = {**case, "protected": set(range(30)) - {27}, "max_edits": 1}
    for m in ("random", "greedy", "beam", "guided_beam"):
        r_comp = search(restricted_case, m, seed=42)
        assert any(e["sequence"] == c28u_seq and e["distance"] == 0 for e in r_comp["archive"])

    # Verify global RNG stays untouched across search calls and same-seed runs reproduce identically.
    random.seed(999)
    before_global_rng = random.random()
    random.seed(999)

    for method in ("random", "greedy", "beam", "guided_beam"):
        r1 = search(case, method, settings=None, seed=42)
        r2 = search(case, method, settings=None, seed=42)
        for key in ("archive", "fold_calls", "proposals", "fold_errors", "max_depth", "stop_reason", "config_hash"):
            assert r1[key] == r2[key]
        assert r1["archive"][0]["sequence"] == x0
        for entry in r1["archive"]:
            assert len(entry["sequence"]) == 30 and entry["sequence"][2] == "A"
            edits = sum(a != b for a, b in zip(x0, entry["sequence"]))
            assert edits == entry["edit_count"] <= 3
            assert RNA.bp_distance(target_ss, entry["structure"]) == entry["distance"]
            indep_cmp = compare_pairs(orig_pairs, parse_pairs(entry["structure"]))
            assert entry["f1"] == pytest.approx(indep_cmp["f1"])
        assert len({e["sequence"] for e in r1["archive"]}) == len(r1["archive"])

    after_global_rng = random.random()
    assert before_global_rng == after_global_rng

    # All-dot target generality check under real ViennaRNA folding across all four methods.
    dot_case = _make_simple_case(
        seq=SYN_REF,
        target="." * 30,
        protected={2},
        max_edits=1,
        folder=fold_mfe,
    )
    for m in ("greedy", "beam", "guided_beam"):
        r_dot = search(dot_case, m, settings={"FOLD_BUDGET": 6, "BRANCH_LIMIT": 3}, seed=42)
        assert r_dot["archive"][0]["distance"] == 8 and r_dot["fold_calls"] > 0


# --- Final cleanup tests: payload errors, deadline consistency, settings, and beam merge ---


def _assert_run_invariants(run: dict, case: dict, target_pairs: set[tuple[int, int]]) -> None:
    x0 = case["modified_sequence"]
    locks = set(case["protected"])
    max_edits = case["max_edits"]
    archive = run["archive"]
    assert len(archive) == 1 + run["fold_calls"] - run["fold_errors"]
    assert 0 <= run["fold_errors"] <= run["fold_calls"]
    assert run["fold_calls"] <= run["proposals"]
    assert len({e["sequence"] for e in archive}) == len(archive)
    assert archive[0]["sequence"] == x0 and archive[0]["edit_count"] == 0
    assert run["max_depth"] == max(e["edit_count"] for e in archive)
    for entry in archive:
        seq = entry["sequence"]
        assert len(seq) == len(x0) and set(seq).issubset({"A", "C", "G", "U"})
        diffs = {i for i, (a, b) in enumerate(zip(x0, seq)) if a != b}
        assert diffs.isdisjoint(locks)
        assert len(diffs) == entry["edit_count"] <= max_edits
        cmp_res = compare_pairs(target_pairs, parse_pairs(entry["structure"]))
        assert entry["distance"] == cmp_res["distance"]
        assert entry["f1"] == pytest.approx(cmp_res["f1"])


@pytest.mark.parametrize("method", ["random", "greedy", "beam", "guided_beam"])
def test_all_methods_fold_payload_errors_invariants_and_metric_propagation(method, monkeypatch):
    import numpy as np

    locks = set(range(30)) - {15, 16, 17, 18, 19, 20, 21}
    case = _make_simple_case(protected=locks, max_edits=2)
    target_pairs = parse_pairs(case["target_structure"])

    # 1. Mixed invalid folder payloads (None, non-mapping, missing keys, bad len/syntax/span/pair, bad energy, exception) + all-dot ok.
    bad_returns = [
        None,
        "bad",
        {"mfe": 0.0},
        {"structure": "." * 30},
        {"structure": "short", "mfe": 0.0},
        {"structure": "[...]" + "." * 25, "mfe": 0.0},
        {"structure": "(..)" + "." * 26, "mfe": 0.0},
        {"structure": ("." * 12) + "(" + ("." * 7) + ")" + ("." * 9), "mfe": 0.0},  # A-A at (12, 20) incompatible
        {"structure": "." * 30, "mfe": True},
        {"structure": "." * 30, "mfe": "bad"},
        {"structure": "." * 30, "mfe": np.array([0.0])},
        {"structure": "." * 30, "mfe": float("nan")},
        {"structure": "." * 30, "mfe": float("inf")},
        {"structure": "." * 30, "mfe": 10**400},
    ]
    called: list[str] = []

    def mixed_folder(seq: str):
        idx = len(called)
        called.append(seq)
        if idx == 0:
            return {"structure": "." * 30, "mfe": 0.0}
        if 1 <= idx <= len(bad_returns):
            return bad_returns[idx - 1]
        if idx == len(bad_returns) + 1:
            raise RuntimeError("transient error")
        if idx == len(bad_returns) + 2:
            raise ValueError("folder value error")
        if idx == len(bad_returns) + 3:
            raise RuntimeError("")
        return {"structure": "." * 30, "mfe": 0.0}

    run = search(case, method, settings={"FOLD_BUDGET": 22, "BRANCH_LIMIT": 22}, seed=42, folder=mixed_folder)
    assert len(called) == len(set(called))  # no retry
    assert run["fold_errors"] == len(bad_returns) + 3
    assert run["fold_calls"] == len(called)
    assert run["setup_status"] == "ok" and run["error"] == "17 fold error(s); last: RuntimeError"
    _assert_run_invariants(run, case, target_pairs)

    # 2. All failures keep seed-only archive and exact accounting.
    run_all_err = search(case, method, settings={"FOLD_BUDGET": 5, "BRANCH_LIMIT": 5}, seed=42, folder=lambda _s: None)
    assert run_all_err["fold_errors"] == run_all_err["fold_calls"] == 5
    assert len(run_all_err["archive"]) == 1 and run_all_err["max_depth"] == 0
    _assert_run_invariants(run_all_err, case, target_pairs)

    # 3. Validator internal errors (RuntimeError, TypeError), KeyboardInterrupt, and compare_pairs errors propagate visibly.
    import src.mutation_analysis as ma

    for exc_type, msg in ((RuntimeError, "validator bug"), (TypeError, "validator type bug")):
        val_calls = 0

        def ok_once(s: str) -> dict:
            nonlocal val_calls
            val_calls += 1
            return {"structure": "." * 30, "mfe": 0.0}

        with monkeypatch.context() as m:
            m.setattr(ma, "_validate_fold_payload", lambda _s, _p, et=exc_type, em=msg: (_ for _ in ()).throw(et(em)))
            with pytest.raises(exc_type, match=msg):
                search(case, method, settings={"FOLD_BUDGET": 4, "BRANCH_LIMIT": 4}, folder=ok_once)
        assert val_calls == 1

    with pytest.raises(KeyboardInterrupt):
        search(case, method, settings={"FOLD_BUDGET": 4, "BRANCH_LIMIT": 4}, folder=lambda _s: (_ for _ in ()).throw(KeyboardInterrupt()))

    real_cmp = rs.compare_pairs
    n_cmp = 0

    def fail_cand_cmp(t, p):
        nonlocal n_cmp
        n_cmp += 1
        if n_cmp >= 2:
            raise RuntimeError("internal metric failure")
        return real_cmp(t, p)

    monkeypatch.setattr(rs, "compare_pairs", fail_cand_cmp)
    with pytest.raises(RuntimeError, match="internal metric failure"):
        search(case, method, settings={"FOLD_BUDGET": 4, "BRANCH_LIMIT": 4}, folder=lambda s: {"structure": "." * 30, "mfe": 0.0})


def test_settings_seed_metadata_mixed_keys_and_numpy_scalars():
    import numpy as np

    case = _make_simple_case(protected=set(range(30)) - {15}, max_edits=3)
    no_fold = lambda s: {"structure": "." * 30, "mfe": 0.0}  # noqa: E731

    # Default K=3 seed=42 hash preserved across all 4 methods; non-search metadata ignored cleanly.
    meta_cfg = {
        **get_config(),
        "SPLIT_SEED": 999,
        "CASE_SEED": 17,
        "APP_TIMEOUT_S": 5.0,
        "SELECTED_METHOD": "beam",
    }
    expected_h = "3d529b67fb4aefe575f9d3f9b00fe8dc1d04324a5aa32dc0a310a43f3a3d62a1"
    for m in ("random", "greedy", "beam", "guided_beam"):
        r = search(case, m, settings=meta_cfg, seed=42, folder=no_fold)
        assert r["config_hash"] == expected_h and r["method"] == m

    # Explicit seed vs settings["SEED"] decision: mismatch rejected, match accepted.
    with pytest.raises(ValueError, match="conflicting SEED"):
        search(case, "greedy", settings={"SEED": 7}, folder=no_fold)
    r_seed7 = search(case, "greedy", settings={"SEED": 7}, seed=7, folder=no_fold)
    assert r_seed7["seed"] == 7 and r_seed7["config_hash"] != expected_h

    # NumPy integer/real scalars accepted where valid; arrays and bools rejected.
    r_np = search(
        case,
        "beam",
        settings={"BEAM_WIDTH": np.int64(2), "BRANCH_LIMIT": np.int64(3), "OFFLINE_TIMEOUT_S": np.float64(5.0)},
        seed=np.int64(42),  # type: ignore[arg-type]
        folder=no_fold,
    )
    assert r_np["effective_settings"]["BEAM_WIDTH"] == 2 and r_np["effective_settings"]["BRANCH_LIMIT"] == 3

    for bad_cfg in (
        {"VALID_BASES": "ACGU"},
        {"VALID_BASES": ["A", "A", "C", "G", "U"]},
        {"VALID_PAIRS": "AUUACGGC"},
        {"VALID_PAIRS": ["AU", "AU", "UA", "CG", "GC", "GU", "UG"]},
        {"PRIMARY_RANGE": (True, 120)},
        {"PRIMARY_RANGE": np.array([30, 120])},
        {"EDIT_BUDGETS": (1, 1, 2, 3)},
        {"EDIT_BUDGETS": "123"},
        {"SEED": -1},
        {"SEED": True},
        {"SPLIT_SEED": -1},
        {"APP_TIMEOUT_S": 0.0},
        {"SELECTED_METHOD": "unknown_method"},
        {1: "bad_mixed_key"},  # type: ignore[dict-item]
        {"OFFLINE_TIMEOUT_S": np.array([1.0])},
        {"FOLD_BUDGET": np.bool_(True)},
    ):
        with pytest.raises(ValueError):
            search(case, "random", settings=bad_cfg, folder=no_fold)

    for bad_method in (["random"], None, 123):
        with pytest.raises(ValueError, match="unsupported search method"):
            search(case, bad_method)  # type: ignore[arg-type]

    for bad_case in (
        {**case, "setup_status": ["ok"]},
        {**case, 1: "extra_int_key"},
        {**case, "seed_entry": {**case["seed_entry"], "sequence": np.array([case["modified_sequence"]])}},
    ):
        with pytest.raises(ValueError):
            search(bad_case, "greedy", folder=no_fold)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", ["random", "greedy", "beam", "guided_beam"])
def test_cooperative_deadline_all_checkpoints_across_methods(method, monkeypatch):
    case = _make_simple_case(protected=set(range(30)) - {15, 16}, max_edits=2)
    orig_gen = rs.generate_moves

    # 1. Expired before generation -> 0 generate_moves, 0 folds.
    t = 0.0
    reads = 0

    def expire_on_second_read():
        nonlocal reads, t
        reads += 1
        if reads >= 2:
            t = 10.0
        return t

    gen_calls = 0

    def spy_gen(state, c):
        nonlocal gen_calls
        gen_calls += 1
        return orig_gen(state, c)

    fold_calls = 0

    def spy_fold(s: str):
        nonlocal fold_calls
        fold_calls += 1
        return {"structure": "." * 30, "mfe": 0.0}

    monkeypatch.setattr(rs, "generate_moves", spy_gen)
    r_pre_gen = search(case, method, settings={"OFFLINE_TIMEOUT_S": 1.0}, folder=spy_fold, clock=expire_on_second_read)
    assert r_pre_gen["stop_reason"] == "timeout"
    assert gen_calls == 0 and fold_calls == 0
    monkeypatch.undo()

    # 2. Expired immediately AFTER generation -> stops BEFORE ordering/shuffle and 0 folds.
    t_after = 0.0
    ord_calls = 0
    shuf_calls = 0

    def tick_after_gen(state, c):
        nonlocal t_after
        res = orig_gen(state, c)
        t_after = 5.0
        return res

    orig_order = rs._order_beam_queue
    orig_shuffle = random.Random.shuffle

    def spy_order(*args, **kwargs):
        nonlocal ord_calls
        ord_calls += 1
        return orig_order(*args, **kwargs)

    def spy_shuffle(self, x):
        nonlocal shuf_calls
        shuf_calls += 1
        return orig_shuffle(self, x)

    monkeypatch.setattr(rs, "generate_moves", tick_after_gen)
    monkeypatch.setattr(rs, "_order_beam_queue", spy_order)
    monkeypatch.setattr(random.Random, "shuffle", spy_shuffle)
    r_post_gen = search(case, method, settings={"OFFLINE_TIMEOUT_S": 1.0}, folder=spy_fold, clock=lambda: t_after)
    assert r_post_gen["stop_reason"] == "timeout"
    assert fold_calls == 0 and ord_calls == 0 and shuf_calls == 0
    monkeypatch.undo()

    # 3. Failed fold crossing deadline counts once in fold_errors and stops immediately without a 2nd fold.
    t_fail = 0.0
    fail_calls = 0

    def fail_and_expire(_seq: str):
        nonlocal t_fail, fail_calls
        fail_calls += 1
        t_fail = 5.0
        raise RuntimeError("slow fail")

    r_slow_fail = search(case, method, settings={"OFFLINE_TIMEOUT_S": 1.0}, folder=fail_and_expire, clock=lambda: t_fail)
    assert r_slow_fail["stop_reason"] == "timeout"
    assert fail_calls == 1 and r_slow_fail["fold_calls"] == 1 and r_slow_fail["fold_errors"] == 1
    assert len(r_slow_fail["archive"]) == 1


def test_beam_cost2_merge_before_pruning_and_trace_mechanism(monkeypatch):
    # Construct fixture where cost=0 has a coordinated pair jump (0, 11) directly to cost=2 with D=1,
    # while editable unpaired pos 15 gives 3 cost=1 children with D=4, whose cost=2 children have D=2.
    # At BEAM_WIDTH=1, merging cost=2 arrivals from BOTH cost=0 pair-jump and cost=1 singles selects
    # the cost=0 pair-jump (D=1) for expansion at cost=2 -> reaching exact D=0 at cost=3!
    # Also force one duplicate move across branches to verify BRANCH_LIMIT counts only new attempts (including failures).
    x0 = "AGCGAAAACGCC" + ("A" * 18)
    # Pair (1,10)=G-C (compatible; pair jump (1,10)->('A','U') reaches cost=2 with D=1).
    # Editable: {1, 10, 15}, max_edits=3.
    target = "((((....))))" + ("." * 18)
    locks = set(range(30)) - {1, 10, 15}
    case = _make_simple_case(seq=x0, target=target, protected=locks, max_edits=3)
    pair_jump_seq = apply_mutations(x0, [(1, "A"), (10, "U")])
    expansions: list[tuple[int, str]] = []
    orig_eval = rs._evaluate_up_to

    def spy_eval(ctx, parent, ordered_queue, *, cursor=0, attempt_limit):
        expansions.append((int(parent["edit_count"]), parent["sequence"]))
        return orig_eval(ctx, parent, ordered_queue, cursor=cursor, attempt_limit=attempt_limit)

    monkeypatch.setattr(rs, "_evaluate_up_to", spy_eval)

    def clean_folder(s: str) -> dict:
        edits = {i for i, (a, b) in enumerate(zip(x0, s)) if a != b}
        if edits == {15}:
            return {"structure": "..((....)).." + ("." * 18), "mfe": -2.0}  # D=2 (wins cost=1 width=1)
        if s == pair_jump_seq:
            return {"structure": ".(((....)))." + ("." * 18), "mfe": -4.0}  # D=1 (beats cost=1->cost=2 D=2!)
        if edits == {1, 10, 15}:
            return {"structure": ".(((....)))." + ("." * 18), "mfe": -4.5}
        return {"structure": "." * 30, "mfe": 0.0}

    r = search(case, "guided_beam", settings={"BEAM_WIDTH": 1, "BRANCH_LIMIT": 10, "FOLD_BUDGET": 100}, seed=42, folder=clean_folder)
    assert r["stop_reason"] == "beam_exhausted"
    cost2_parents = [seq for c, seq in expansions if c == 2]
    assert cost2_parents == [pair_jump_seq]
    assert any(e["edit_count"] == 2 and e["distance"] == 4 for e in r["archive"])  # pruned cost=2 alternatives retained

    # Duplicate proposals in a child expansion must not consume branch attempts:
    # Editable {15, 16, 17}, max_edits=2. With BRANCH_LIMIT=2 and deterministic C-first ordering:
    # Seed tries 15->C (D=2) and 16->C (D=2). At cost=1, 15->C folds (15->C, 16->C) + (15->C, 17->C).
    # Then 16->C sees (15->C, 16->C) FIRST (already visited -> duplicate), yet STILL folds 2 new moves!
    dup_case = _make_simple_case(seq=x0, target=target, protected=set(range(30)) - {15, 16, 17}, max_edits=2)
    monkeypatch.setattr(
        rs,
        "_order_beam_queue",
        lambda q, **kw: sorted(
            q,
            key=lambda m: (
                0 if (len(m["changed_positions"]) == 1 and m["sequence"][m["changed_positions"][0]] == "C") else 1,
                m["changed_positions"],
                m["sequence"],
            ),
        ),
    )

    def dup_folder(s: str) -> dict:
        edits = {i for i, (a, b) in enumerate(zip(x0, s)) if a != b}
        if edits == {15} or edits == {16}:
            return {"structure": "..((....)).." + ("." * 18), "mfe": -2.0}
        return {"structure": "." * 30, "mfe": 0.0}

    r_dup = search(dup_case, "beam", settings={"BEAM_WIDTH": 2, "BRANCH_LIMIT": 2, "FOLD_BUDGET": 100}, seed=42, folder=dup_folder)
    assert r_dup["fold_calls"] == 6  # 2 at seed + 2 at 15->C + 2 at 16->C!
    assert r_dup["proposals"] == 7  # 1 duplicate proposal skipped cleanly without costing a branch attempt!


def test_random_exhausts_without_regeneration_and_bruteforce_moves():
    # Brute-force verify generate_moves against independent enumeration for K=1, 2, 3.
    x0 = "AGCUAAAAACGU" + ("A" * 18)  # (0,11)=A-U, (1,10)=G-G(incompat), (2,9)=C-C(incompat), (3,8)=U-A
    target = "((((....))))" + ("." * 18)
    editable = {0, 1, 2, 11}
    locks = set(range(30)) - editable
    for k in (1, 2, 3):
        case_k = _make_simple_case(seq=x0, target=target, protected=locks, max_edits=k)
        moves = generate_moves(case_k["seed_entry"], case_k)
        expected_seqs: set[str] = set()
        for pos in editable:
            for alt in "ACGU":
                if alt != x0[pos]:
                    expected_seqs.add(apply_mutations(x0, [(pos, alt)]))
        if k >= 2:
            for i, j in sorted(parse_pairs(target)):
                if i in editable and j in editable:
                    for b1, b2 in rs.ALLOWED_ORDERED_PAIRS:
                        if b1 != x0[i] and b2 != x0[j]:
                            expected_seqs.add(apply_mutations(x0, [(i, b1), (j, b2)]))
        assert [m["sequence"] for m in moves] == sorted(expected_seqs)


def test_guided_ordering_no_folds_and_pair_deduplication(monkeypatch):
    target = "((((....))))" + ("." * 18)
    seq = "AGGGAAACCCCC" + ("A" * 18)
    parent_ss = ".." + ("." * 28)  # all dots -> (0,11) A-C incompatible lost pair
    case = _make_simple_case(seq=seq, target=target, protected=set(), max_edits=2, folder=lambda s: {"structure": parent_ss, "mfe": 0.0})
    g = _prepare_parent_guidance(seq, parent_ss, parse_pairs(target))
    # Touching both endpoints of incompatible pair (0,11) counts restored=1 once, not 2!
    cand_two = apply_mutations(seq, [(0, "G"), (11, "U")])
    assert _guided_priority_terms(cand_two, (0, 11), g) == (1, 2, 0)

    monkeypatch.setattr(rs, "fold_mfe", lambda _s: (_ for _ in ()).throw(AssertionError("ordering must not fold")))
    queue = generate_moves(case["seed_entry"], case)
    ordered = _order_beam_queue(queue, parent=case["seed_entry"], target_pairs=parse_pairs(target), rng=random.Random(42), guided=True)
    assert len(ordered) == len(queue)
