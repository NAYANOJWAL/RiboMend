"""Unit and integration tests for shared recovery action space, evaluator, and baselines."""

import copy
import random

import pytest
import RNA

from src.config import get_config
from src.mutation_analysis import apply_mutations
import src.recovery_search as rs
from src.recovery_search import generate_moves, search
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

    with pytest.raises(ValueError, match="unsupported search method"):
        search(case, "beam")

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
    # Retained rejected higher-F1 / same-D alternatives in archive!
    assert len(r_plat["archive"]) > 1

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

    # 4. Proposal budget beats space_exhausted when queue hits exact cap on duplicates.
    locks_p = set(range(30)) - {1}
    case_prop = _make_simple_case(protected=locks_p, max_edits=1)
    r_prop = search(
        case_prop,
        "random",
        settings={"FOLD_BUDGET": 100, "PROPOSAL_CAP": 3},
        folder=lambda s: {"structure": "." * 30, "mfe": 0.0},
    )
    assert r_prop["proposals"] == 3 and r_prop["stop_reason"] == "proposal_budget"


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
    r_comp_greedy = search(restricted_case, "greedy", seed=42)
    r_comp_random = search(restricted_case, "random", seed=42)
    assert r_comp_greedy["stop_reason"] == "exact_found"
    assert any(e["sequence"] == c28u_seq and e["distance"] == 0 for e in r_comp_greedy["archive"])
    assert any(e["sequence"] == c28u_seq and e["distance"] == 0 for e in r_comp_random["archive"])

    # Verify global RNG stays untouched across search calls and same-seed runs reproduce identically.
    random.seed(999)
    before_global_rng = random.random()
    random.seed(999)

    for method in ("random", "greedy"):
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

    after_global_rng = random.random()
    assert before_global_rng == after_global_rng

    # All-dot target generality check under real ViennaRNA folding.
    dot_case = _make_simple_case(
        seq=SYN_REF,
        target="." * 30,
        protected={2},
        max_edits=1,
        folder=fold_mfe,
    )
    r_dot = search(dot_case, "greedy", settings={"FOLD_BUDGET": 6, "BRANCH_LIMIT": 3}, seed=42)
    assert r_dot["archive"][0]["distance"] == 8 and r_dot["fold_calls"] > 0
