"""Shared monotone mutation action space, bounded evaluator, and recovery search.

Public interfaces:
    generate_moves(state, case) -> list[dict]
    search(case, method, settings=None, seed=SEED, *, folder=None, clock=None) -> dict
    Supported methods: 'random', 'greedy', 'beam', 'guided_beam'.

Example:
    case = {
        "case_id": "syn_1:paired",
        "target_structure": "((((....))))" + "." * 18,
        "modified_sequence": "GAGCAAAACCCC" + "A" * 18,
        "protected": {1},
        "max_edits": 3,
        "seed_entry": {
            "sequence": "GAGCAAAACCCC" + "A" * 18,
            "structure": "." * 30,
            "mfe": 0.0,
            "distance": 4,
            "f1": 0.0,
            "edit_count": 0,
        },
    }
    moves = generate_moves(case["seed_entry"], case)
    run = search(case, "guided_beam", seed=42)
"""

from collections.abc import Callable, Mapping
import random
import time
from typing import Any

from src.config import (
    BEAM_WIDTH,
    BRANCH_LIMIT,
    DANGLES,
    EDIT_BUDGETS,
    FOLD_BUDGET,
    OFFLINE_TIMEOUT_S,
    PRIMARY_RANGE,
    PROPOSAL_CAP,
    SEED,
    TEMPERATURE,
    VALID_BASES,
    VALID_PAIRS,
    get_config,
    hash_config,
)
from src.mutation_analysis import (
    ALLOWED_ORDERED_PAIRS,
    _is_finite_real,
    _is_integral,
    _validate_fold_payload,
    _validate_fold_result,
)
from src.structure_analysis import (
    _validate_sequence,
    compare_pairs,
    fold_mfe,
    make_model,
    parse_pairs,
)

SUPPORTED_METHODS = frozenset({"random", "greedy", "beam", "guided_beam"})
ALLOWED_SETTINGS_KEYS = frozenset(get_config().keys())
ALLOWED_CASE_KEYS = frozenset(
    {
        "case_id",
        "target_structure",
        "modified_sequence",
        "protected",
        "seed_entry",
        "max_edits",
        "setup_status",
        "error",
    }
)
REQUIRED_CASE_KEYS = frozenset(
    {
        "case_id",
        "target_structure",
        "modified_sequence",
        "protected",
        "seed_entry",
        "max_edits",
    }
)
REQUIRED_ENTRY_KEYS = frozenset({"sequence", "structure", "mfe", "distance", "f1", "edit_count"})


def _search_key(entry: Mapping[str, Any]) -> tuple[int, float, int, str]:
    """V2 canonical ranking key: (distance, -f1, edit_count, sequence)."""
    return (
        int(entry["distance"]),
        -float(entry["f1"]),
        int(entry["edit_count"]),
        str(entry["sequence"]),
    )


def _model_settings_identity() -> dict[str, Any]:
    md = make_model()
    return {
        "temperature": float(md.temperature),
        "dangles": int(md.dangles),
        "circ": int(md.circ),
        "noGU": int(md.noGU),
        "noLP": int(md.noLP),
        "salt": float(md.salt) if hasattr(md, "salt") else None,
    }


def _validate_positive_int(value: Any, name: str) -> int:
    if not _is_integral(value) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_protected_positions(protected: Any, seq_len: int) -> frozenset[int]:
    if isinstance(protected, (str, bytes, Mapping)) or not isinstance(
        protected, (set, frozenset, list, tuple)
    ):
        raise ValueError("protected must be a set, frozenset, list, or tuple of zero-based integers")
    out: set[int] = set()
    for pos in protected:
        if not _is_integral(pos):
            raise ValueError(f"protected position must be an integer, got {pos!r}")
        pos_int = int(pos)
        if not (0 <= pos_int < seq_len):
            raise ValueError(f"protected position {pos_int} out of range [0, {seq_len - 1}]")
        out.add(pos_int)
    return frozenset(out)


def _validate_case_contract(case: Mapping[str, Any]) -> dict[str, Any]:
    """Validate search case contract without allowing reference sequence leakage."""
    if not isinstance(case, Mapping):
        raise ValueError("case must be a mapping")
    if "reference_sequence" in case:
        raise ValueError("case must not contain reference_sequence")

    keys = set(case.keys())
    missing = REQUIRED_CASE_KEYS - keys
    extra = keys - ALLOWED_CASE_KEYS
    if missing:
        raise ValueError(f"case missing required fields: {sorted(missing, key=repr)}")
    if extra:
        raise ValueError(f"case contains unsupported fields: {sorted(extra, key=repr)}")

    case_id = case["case_id"]
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a nonempty string")

    x0 = case["modified_sequence"]
    _validate_sequence(x0)

    target = case["target_structure"]
    if not isinstance(target, str) or len(target) != len(x0):
        raise ValueError("target_structure must be a string with equal length to modified_sequence")
    target_pairs = parse_pairs(target)
    if any((j - i) <= 3 for i, j in target_pairs):
        raise ValueError("target_structure contains pair with span <= 3")

    protected = _validate_protected_positions(case["protected"], len(x0))

    max_edits = case["max_edits"]
    if not _is_integral(max_edits) or int(max_edits) not in EDIT_BUDGETS:
        raise ValueError(f"max_edits must be in {EDIT_BUDGETS}, got {max_edits!r}")

    setup_status = case.get("setup_status", "ok")
    if not isinstance(setup_status, str) or setup_status not in {"ok", "setup_error"}:
        raise ValueError(f"unsupported setup_status {setup_status!r}")

    return {
        "case_id": case_id,
        "x0": x0,
        "target_structure": target,
        "target_pairs": target_pairs,
        "protected": protected,
        "max_edits": int(max_edits),
        "setup_status": setup_status,
        "error": case.get("error"),
        "seed_entry": case["seed_entry"],
    }


def _validate_seed_entry(
    seed_entry: Any,
    x0: str,
    target_pairs: set[tuple[int, int]],
) -> dict[str, Any]:
    if not isinstance(seed_entry, Mapping):
        raise ValueError("seed_entry must be a dictionary when setup_status is 'ok'")
    missing = REQUIRED_ENTRY_KEYS - set(seed_entry.keys())
    if missing:
        raise ValueError(f"seed_entry missing required fields: {sorted(missing, key=repr)}")
    if not isinstance(seed_entry["sequence"], str) or seed_entry["sequence"] != x0:
        raise ValueError("seed_entry sequence does not match modified_sequence")
    if not _is_integral(seed_entry["edit_count"]) or int(seed_entry["edit_count"]) != 0:
        raise ValueError("seed_entry edit_count must be 0")

    seed_pairs, seed_mfe = _validate_fold_result(x0, seed_entry["structure"], seed_entry["mfe"])
    cmp_res = compare_pairs(target_pairs, seed_pairs)

    dist = seed_entry["distance"]
    if not _is_integral(dist) or int(dist) != cmp_res["distance"]:
        raise ValueError(f"seed_entry distance mismatch: got {dist!r}, expected {cmp_res['distance']}")

    f1_val = seed_entry["f1"]
    if not _is_finite_real(f1_val) or abs(float(f1_val) - cmp_res["f1"]) > 1e-12:
        raise ValueError(f"seed_entry f1 mismatch: got {f1_val!r}, expected {cmp_res['f1']}")

    return {
        "sequence": x0,
        "structure": seed_entry["structure"],
        "mfe": float(seed_mfe),
        "distance": int(cmp_res["distance"]),
        "f1": float(cmp_res["f1"]),
        "edit_count": 0,
    }


def _validate_pinned_settings(cfg: Mapping[str, Any]) -> None:
    """Validate pinned scientific constants and full get_config() metadata fields."""
    if "PRIMARY_RANGE" in cfg:
        pr = cfg["PRIMARY_RANGE"]
        if (
            not isinstance(pr, (list, tuple))
            or len(pr) != 2
            or not (_is_integral(pr[0]) and _is_integral(pr[1]))
            or (int(pr[0]), int(pr[1])) != PRIMARY_RANGE
        ):
            raise ValueError("PRIMARY_RANGE in settings conflicts with pinned configuration")

    if "VALID_BASES" in cfg:
        vb = cfg["VALID_BASES"]
        if (
            not isinstance(vb, (list, tuple, set, frozenset))
            or len(vb) != len(VALID_BASES)
            or any(not isinstance(b, str) or len(b) != 1 for b in vb)
            or frozenset(vb) != VALID_BASES
        ):
            raise ValueError("VALID_BASES in settings conflicts with pinned configuration")

    if "VALID_PAIRS" in cfg:
        vp = cfg["VALID_PAIRS"]
        if (
            not isinstance(vp, (list, tuple, set, frozenset))
            or len(vp) != len(VALID_PAIRS)
            or any(not isinstance(p, str) or len(p) != 2 for p in vp)
            or set(vp) != VALID_PAIRS
        ):
            raise ValueError("VALID_PAIRS in settings conflicts with pinned configuration")

    if "EDIT_BUDGETS" in cfg:
        eb = cfg["EDIT_BUDGETS"]
        if not isinstance(eb, (list, tuple, set, frozenset)) or any(not _is_integral(x) for x in eb):
            raise ValueError("EDIT_BUDGETS in settings conflicts with pinned configuration")
        eb_ints = [int(x) for x in eb]
        if len(eb_ints) != len(EDIT_BUDGETS):
            raise ValueError("EDIT_BUDGETS in settings contains duplicate values")
        if isinstance(eb, (list, tuple)) and tuple(eb_ints) != EDIT_BUDGETS:
            raise ValueError("EDIT_BUDGETS in settings conflicts with pinned configuration")
        if isinstance(eb, (set, frozenset)) and set(eb_ints) != set(EDIT_BUDGETS):
            raise ValueError("EDIT_BUDGETS in settings conflicts with pinned configuration")

    if "TEMPERATURE" in cfg and (not _is_finite_real(cfg["TEMPERATURE"]) or float(cfg["TEMPERATURE"]) != TEMPERATURE):
        raise ValueError("TEMPERATURE in settings conflicts with pinned configuration")
    if "DANGLES" in cfg and (not _is_integral(cfg["DANGLES"]) or int(cfg["DANGLES"]) != DANGLES):
        raise ValueError("DANGLES in settings conflicts with pinned configuration")

    # Non-search get_config() metadata: type-check only; does not affect search or hash.
    for meta_seed_key in ("SPLIT_SEED", "CASE_SEED"):
        if meta_seed_key in cfg:
            ms = cfg[meta_seed_key]
            if not _is_integral(ms) or int(ms) < 0:
                raise ValueError(f"{meta_seed_key} must be a non-negative integer, got {ms!r}")
    if "APP_TIMEOUT_S" in cfg:
        app_t = cfg["APP_TIMEOUT_S"]
        if not _is_finite_real(app_t) or float(app_t) <= 0.0:
            raise ValueError(f"APP_TIMEOUT_S must be a positive finite number, got {app_t!r}")
    if "SELECTED_METHOD" in cfg:
        sel = cfg["SELECTED_METHOD"]
        if sel is not None and (not isinstance(sel, str) or sel not in SUPPORTED_METHODS):
            raise ValueError(f"SELECTED_METHOD must be None or a supported method, got {sel!r}")


def _resolve_search_settings(
    settings: Mapping[str, Any] | None,
    max_edits: int,
    seed: int,
) -> tuple[dict[str, Any], str]:
    """Validate search settings (uppercase keys or get_config()) and compute canonical hash."""
    if not _is_integral(seed) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    seed_int = int(seed)

    cfg: Mapping[str, Any] = {} if settings is None else settings
    if not isinstance(cfg, Mapping):
        raise ValueError("settings must be a mapping or None")

    unknown = set(cfg.keys()) - ALLOWED_SETTINGS_KEYS
    if unknown:
        raise ValueError(f"unknown setting keys: {sorted(unknown, key=repr)}")

    if "SEED" in cfg:
        cfg_seed = cfg["SEED"]
        if not _is_integral(cfg_seed) or int(cfg_seed) < 0:
            raise ValueError(f"SEED in settings must be a non-negative integer, got {cfg_seed!r}")
        if int(cfg_seed) != seed_int:
            raise ValueError(f"conflicting SEED={cfg_seed} in settings and seed argument={seed_int}")

    if "MAX_EDITS" in cfg:
        cfg_k = cfg["MAX_EDITS"]
        if not _is_integral(cfg_k) or int(cfg_k) not in EDIT_BUDGETS:
            raise ValueError(f"MAX_EDITS must be in {EDIT_BUDGETS}, got {cfg_k!r}")
        if int(cfg_k) != max_edits:
            raise ValueError(f"conflicting MAX_EDITS={cfg_k} and case max_edits={max_edits}")

    _validate_pinned_settings(cfg)

    fold_budget = _validate_positive_int(cfg.get("FOLD_BUDGET", FOLD_BUDGET), "FOLD_BUDGET")
    branch_limit = _validate_positive_int(cfg.get("BRANCH_LIMIT", BRANCH_LIMIT), "BRANCH_LIMIT")
    proposal_cap = _validate_positive_int(cfg.get("PROPOSAL_CAP", PROPOSAL_CAP), "PROPOSAL_CAP")
    beam_width = _validate_positive_int(cfg.get("BEAM_WIDTH", BEAM_WIDTH), "BEAM_WIDTH")

    timeout_raw = cfg.get("OFFLINE_TIMEOUT_S", OFFLINE_TIMEOUT_S)
    if not _is_finite_real(timeout_raw) or float(timeout_raw) <= 0.0:
        raise ValueError(f"OFFLINE_TIMEOUT_S must be a positive finite number, got {timeout_raw!r}")

    effective = {
        "MAX_EDITS": int(max_edits),
        "FOLD_BUDGET": fold_budget,
        "BRANCH_LIMIT": branch_limit,
        "PROPOSAL_CAP": proposal_cap,
        "BEAM_WIDTH": beam_width,
        "OFFLINE_TIMEOUT_S": float(timeout_raw),
        "SEED": seed_int,
        "MODEL_SETTINGS": _model_settings_identity(),
    }
    return effective, hash_config(effective)


def generate_moves(state: Mapping[str, Any], case: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Generate deterministic sorted monotone single- and pair-site proposals from state.

    Required state fields:
        sequence (str), optional edit_count (int verified against x0 Hamming distance).
    Required case fields:
        case_id, target_structure, modified_sequence, protected (zero-based ints),
        seed_entry, max_edits.

    Returns deduplicated dicts sorted lexically by sequence:
        [{"sequence": str, "changed_positions": tuple[int, ...]}, ...]
    """
    if not isinstance(state, Mapping) or "sequence" not in state:
        raise ValueError("state must be a mapping containing 'sequence'")
    parsed_case = _validate_case_contract(case)
    x0 = parsed_case["x0"]
    protected = parsed_case["protected"]
    max_edits = parsed_case["max_edits"]
    target_pairs = parsed_case["target_pairs"]

    parent_seq = state["sequence"]
    _validate_sequence(parent_seq)
    if len(parent_seq) != len(x0):
        raise ValueError("state sequence length mismatch with modified_sequence")

    edited_from_x0 = {i for i, (a, b) in enumerate(zip(x0, parent_seq)) if a != b}
    if not edited_from_x0.isdisjoint(protected):
        raise ValueError("state sequence violates protected positions")
    if "edit_count" in state:
        if not _is_integral(state["edit_count"]) or int(state["edit_count"]) != len(edited_from_x0):
            raise ValueError("state edit_count does not match Hamming distance from modified_sequence")
    if len(edited_from_x0) > max_edits:
        raise ValueError("state exceeds max_edits relative to modified_sequence")
    if len(edited_from_x0) == max_edits:
        return []

    editable = [i for i in range(len(x0)) if i not in protected and i not in edited_from_x0]
    editable_set = set(editable)
    remaining_edits = max_edits - len(edited_from_x0)
    proposals_by_seq: dict[str, tuple[int, ...]] = {}

    # 1. Single-nucleotide edits across all editable positions (parent_seq already validated).
    for pos in editable:
        orig_base = parent_seq[pos]
        prefix = parent_seq[:pos]
        suffix = parent_seq[pos + 1 :]
        for alt in ("A", "C", "G", "U"):
            if alt != orig_base:
                proposals_by_seq[f"{prefix}{alt}{suffix}"] = (pos,)

    # 2. Coordinated two-site edits for every target pair when budget >= 2 allows.
    if remaining_edits >= 2:
        for i, j in sorted(target_pairs):
            if i not in editable_set or j not in editable_set:
                continue
            b_i_cur, b_j_cur = parent_seq[i], parent_seq[j]
            prefix = parent_seq[:i]
            mid = parent_seq[i + 1 : j]
            suffix = parent_seq[j + 1 :]
            for b_i, b_j in ALLOWED_ORDERED_PAIRS:
                if b_i == b_i_cur or b_j == b_j_cur:
                    continue
                proposals_by_seq[f"{prefix}{b_i}{mid}{b_j}{suffix}"] = (i, j)

    return [{"sequence": seq, "changed_positions": proposals_by_seq[seq]} for seq in sorted(proposals_by_seq)]


def _verify_monotone_legal_move(
    parent_seq: str,
    cand_seq: Any,
    changed_positions: Any,
    x0: str,
    protected: frozenset[int],
    max_edits: int,
    target_pairs: set[tuple[int, int]],
) -> int:
    """Verify proposal legality relative to x0, target pairs, and monotone growth from parent."""
    _validate_sequence(cand_seq)
    if len(cand_seq) != len(x0):
        raise RuntimeError("illegal proposal length")

    if not isinstance(changed_positions, (tuple, list)):
        raise RuntimeError(f"illegal step changed_positions type: {changed_positions!r}")
    step_diffs = tuple(i for i, (a, b) in enumerate(zip(parent_seq, cand_seq)) if a != b)
    if len(step_diffs) not in (1, 2) or step_diffs != tuple(changed_positions):
        raise RuntimeError(f"illegal step change positions {changed_positions!r} vs {step_diffs!r}")

    if len(step_diffs) == 2:
        if step_diffs not in target_pairs:
            raise RuntimeError(f"illegal two-site proposal {step_diffs} is not a target pair")
        i, j = step_diffs
        if (cand_seq[i] + cand_seq[j]) not in VALID_PAIRS:
            raise RuntimeError(
                f"illegal two-site proposal at {step_diffs} has incompatible pair {cand_seq[i]}{cand_seq[j]}"
            )

    parent_edits = {i for i, (a, b) in enumerate(zip(x0, parent_seq)) if a != b}
    cand_edits = {i for i, (a, b) in enumerate(zip(x0, cand_seq)) if a != b}
    if not cand_edits.isdisjoint(protected):
        raise RuntimeError("illegal proposal modifies a protected position")
    if any(pos in parent_edits for pos in step_diffs):
        raise RuntimeError("illegal proposal re-edits or reverts an already edited site")
    if len(cand_edits) != len(parent_edits) + len(step_diffs) or len(cand_edits) > max_edits:
        raise RuntimeError("illegal proposal exceeds edit budget or violates monotonicity")
    return len(cand_edits)


def _deadline_expired(ctx: dict[str, Any]) -> bool:
    return (ctx["clock"]() - ctx["start_t"]) >= ctx["timeout_s"]


def _check_global_stop(ctx: dict[str, Any]) -> str | None:
    """Check global termination limits in V2 priority order."""
    if _deadline_expired(ctx):
        return "timeout"
    if ctx["fold_calls"] >= ctx["fold_budget"]:
        return "fold_budget"
    if ctx["proposals"] >= ctx["proposal_cap"]:
        return "proposal_budget"
    return None


def _final_stop_reason(ctx: dict[str, Any], method_reason: str) -> str:
    """Apply global stop priority (timeout > fold_budget > proposal_budget) over method stops."""
    gstop = _check_global_stop(ctx)
    return gstop if gstop is not None else method_reason


def _evaluate_up_to(
    ctx: dict[str, Any],
    parent: Mapping[str, Any],
    ordered_queue: list[dict[str, Any]],
    *,
    cursor: int = 0,
    attempt_limit: int,
) -> tuple[list[dict[str, Any]], int, str | None]:
    """Evaluate up to attempt_limit new unique sequences from ordered_queue[cursor:]."""
    valid_children: list[dict[str, Any]] = []
    attempts = 0
    parent_seq = parent["sequence"]

    while cursor < len(ordered_queue) and attempts < attempt_limit:
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return valid_children, cursor, gstop

        item = ordered_queue[cursor]
        cursor += 1
        ctx["proposals"] += 1

        cand_seq = item["sequence"]
        edit_count = _verify_monotone_legal_move(
            parent_seq,
            cand_seq,
            item["changed_positions"],
            ctx["x0"],
            ctx["protected"],
            ctx["max_edits"],
            ctx["target_pairs"],
        )

        if cand_seq in ctx["visited"]:
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return valid_children, cursor, gstop
            continue

        # Recheck deadline immediately before marking visited / invoking folder.
        if _deadline_expired(ctx):
            return valid_children, cursor, "timeout"

        ctx["visited"].add(cand_seq)
        ctx["fold_calls"] += 1
        attempts += 1

        # Only catch folding invocation exceptions or invalid returned fold payloads.
        try:
            pred = ctx["folder"](cand_seq)
            cand_ss, cand_pairs, cand_mfe = _validate_fold_payload(cand_seq, pred)
        except Exception as exc:
            ctx["fold_errors"] += 1
            ctx["last_fold_error"] = str(exc) or type(exc).__name__
        else:
            cmp_res = compare_pairs(ctx["target_pairs"], cand_pairs)
            entry = {
                "sequence": cand_seq,
                "structure": cand_ss,
                "mfe": cand_mfe,
                "distance": int(cmp_res["distance"]),
                "f1": float(cmp_res["f1"]),
                "edit_count": edit_count,
            }
            ctx["archive"].append(entry)
            ctx["max_depth"] = max(int(ctx["max_depth"]), edit_count)
            valid_children.append(entry)

        # Stop immediately after a fold if deadline or global cap was reached.
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return valid_children, cursor, gstop

    return valid_children, cursor, None


def _run_random_search(ctx: dict[str, Any], validated_case: dict[str, Any], rng: random.Random) -> str:
    """V2 Section 12.3 random exploration baseline (1 attempt per parent visit)."""
    max_edits = ctx["max_edits"]
    queues: dict[str, tuple[list[dict[str, Any]], int]] = {}
    exhausted: set[str] = set()

    while True:
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return gstop

        expandable = sorted(
            (e for e in ctx["archive"] if e["edit_count"] < max_edits and e["sequence"] not in exhausted),
            key=lambda e: e["sequence"],
        )
        if not expandable:
            return _final_stop_reason(ctx, "space_exhausted")

        parent = rng.choice(expandable)
        p_seq = parent["sequence"]
        if p_seq not in queues:
            queue = generate_moves(parent, validated_case)
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return gstop
            rng.shuffle(queue)
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return gstop
            queues[p_seq] = (queue, 0)

        queue, cursor = queues[p_seq]
        _, new_cursor, gstop = _evaluate_up_to(ctx, parent, queue, cursor=cursor, attempt_limit=1)
        if new_cursor >= len(queue):
            queues.pop(p_seq, None)
            exhausted.add(p_seq)
        else:
            queues[p_seq] = (queue, new_cursor)
        if gstop is not None:
            return gstop


def _run_greedy_search(ctx: dict[str, Any], validated_case: dict[str, Any], rng: random.Random) -> str:
    """V2 Section 12.4 bounded greedy local improvement baseline."""
    max_edits = ctx["max_edits"]
    branch_limit = ctx["branch_limit"]
    current = ctx["archive"][0]

    while current["edit_count"] < max_edits:
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return gstop

        queue = generate_moves(current, validated_case)
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return gstop
        rng.shuffle(queue)
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return gstop

        children, _, gstop = _evaluate_up_to(ctx, current, queue, cursor=0, attempt_limit=branch_limit)
        if gstop is not None:
            return gstop
        if not children:
            return _final_stop_reason(ctx, "no_child_or_limit")

        best = min(children, key=_search_key)
        if best["distance"] >= current["distance"]:
            return _final_stop_reason(ctx, "plateau")
        current = best
        if current["distance"] == 0:
            return _final_stop_reason(ctx, "exact_found")

    return _final_stop_reason(ctx, "edit_limit")


def _prepare_parent_guidance(
    parent_seq: str,
    parent_structure: str,
    target_pairs: set[tuple[int, int]],
) -> dict[str, Any]:
    """Compute parent-relative disrupted pairs, endpoints, and site-to-incompatible-pair lookup."""
    parent_pairs = parse_pairs(parent_structure)
    cmp_res = compare_pairs(target_pairs, parent_pairs)
    lost = cmp_res["lost"]
    unexpected = cmp_res["unexpected"]

    lost_endpoints = {i for i, _ in lost} | {j for _, j in lost}
    unexpected_endpoints = {i for i, _ in unexpected} | {j for _, j in unexpected}

    incompatible_lost: list[tuple[int, int]] = []
    incompat_by_site: dict[int, tuple[int, int]] = {}
    for pair in sorted(lost):
        i, j = pair
        if (parent_seq[i] + parent_seq[j]) not in VALID_PAIRS:
            incompatible_lost.append(pair)
            incompat_by_site[i] = pair
            incompat_by_site[j] = pair

    return {
        "lost": lost,
        "unexpected": unexpected,
        "lost_endpoints": lost_endpoints,
        "unexpected_endpoints": unexpected_endpoints,
        "incompatible_lost": incompatible_lost,
        "incompat_by_site": incompat_by_site,
    }


def _guided_priority_terms(
    cand_seq: str,
    changed_positions: tuple[int, ...],
    guidance: Mapping[str, Any],
) -> tuple[int, int, int]:
    """Compute V2 Section 12.5 structural priority tuple (restored, lost_hits, unexpected_hits)."""
    incompat_by_site = guidance["incompat_by_site"]
    lost_endpoints = guidance["lost_endpoints"]
    unexpected_endpoints = guidance["unexpected_endpoints"]

    if len(changed_positions) == 1:
        pos = changed_positions[0]
        pair = incompat_by_site.get(pos)
        restored = 1 if pair is not None and (cand_seq[pair[0]] + cand_seq[pair[1]]) in VALID_PAIRS else 0
        return (
            restored,
            1 if pos in lost_endpoints else 0,
            1 if pos in unexpected_endpoints else 0,
        )

    incident_pairs: set[tuple[int, int]] = set()
    for pos in changed_positions:
        pair = incompat_by_site.get(pos)
        if pair is not None:
            incident_pairs.add(pair)

    restored = sum(1 for i, j in incident_pairs if (cand_seq[i] + cand_seq[j]) in VALID_PAIRS)
    lost_hits = sum(1 for pos in changed_positions if pos in lost_endpoints)
    unexpected_hits = sum(1 for pos in changed_positions if pos in unexpected_endpoints)
    return restored, lost_hits, unexpected_hits


def _order_beam_queue(
    queue: list[dict[str, Any]],
    *,
    parent: Mapping[str, Any],
    target_pairs: set[tuple[int, int]],
    rng: random.Random,
    guided: bool,
) -> list[dict[str, Any]]:
    """Order common lexical proposal queue for unguided or structure-guided beam expansion."""
    if not guided:
        ordered = list(queue)
        rng.shuffle(ordered)
        return ordered

    guidance = _prepare_parent_guidance(parent["sequence"], parent["structure"], target_pairs)
    keyed: list[tuple[tuple[int, int, int, float, str], dict[str, Any]]] = []
    for item in queue:
        tie = rng.random()
        restored, lost_hits, unexpected_hits = _guided_priority_terms(
            item["sequence"], item["changed_positions"], guidance
        )
        keyed.append(((-restored, -lost_hits, -unexpected_hits, tie, item["sequence"]), item))
    keyed.sort(key=lambda pair: pair[0])
    return [pair[1] for pair in keyed]


def _run_beam_search(
    ctx: dict[str, Any],
    validated_case: dict[str, Any],
    rng: random.Random,
    *,
    guided: bool,
) -> str:
    """V2 Section 12.5 shared unguided and structure-guided beam search."""
    max_edits = ctx["max_edits"]
    width = ctx["beam_width"]
    branch_limit = ctx["branch_limit"]
    layers: dict[int, list[dict[str, Any]]] = {0: [ctx["archive"][0]]}

    for cost in range(max_edits):
        gstop = _check_global_stop(ctx)
        if gstop is not None:
            return gstop

        layer_entries = layers.get(cost, [])
        if not layer_entries:
            continue

        unique_by_seq: dict[str, dict[str, Any]] = {}
        for entry in layer_entries:
            unique_by_seq.setdefault(entry["sequence"], entry)
        parents = sorted(unique_by_seq.values(), key=_search_key)[:width]

        for parent in parents:
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return gstop

            queue = generate_moves(parent, validated_case)
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return gstop

            ordered_queue = _order_beam_queue(
                queue,
                parent=parent,
                target_pairs=ctx["target_pairs"],
                rng=rng,
                guided=guided,
            )
            gstop = _check_global_stop(ctx)
            if gstop is not None:
                return gstop

            children, _, gstop = _evaluate_up_to(
                ctx,
                parent,
                ordered_queue,
                cursor=0,
                attempt_limit=branch_limit,
            )
            for child in children:
                layers.setdefault(child["edit_count"], []).append(child)
            if gstop is not None:
                return gstop

    return _final_stop_reason(ctx, "beam_exhausted")


def _make_run_result(
    *,
    archive: list[dict[str, Any]],
    fold_calls: int,
    proposals: int,
    fold_errors: int,
    max_depth: int | None,
    elapsed_search_s: float,
    stop_reason: str,
    method: str,
    seed: int,
    config_hash: str,
    effective_settings: dict[str, Any],
    error: str | None,
    setup_status: str,
) -> dict[str, Any]:
    return {
        "archive": archive,
        "fold_calls": fold_calls,
        "proposals": proposals,
        "fold_errors": fold_errors,
        "max_depth": max_depth,
        "elapsed_search_s": elapsed_search_s,
        "stop_reason": stop_reason,
        "method": method,
        "seed": seed,
        "config_hash": config_hash,
        "effective_settings": effective_settings,
        "error": error,
        "setup_status": setup_status,
    }


def search(
    case: Mapping[str, Any],
    method: str,
    settings: Mapping[str, Any] | None = None,
    seed: int = SEED,
    *,
    folder: Callable[[str], Mapping[str, Any]] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Run bounded recovery search ('random', 'greedy', 'beam', or 'guided_beam') on a case.

    Required case fields:
        case_id, target_structure, modified_sequence, protected (zero-based ints),
        seed_entry, max_edits (1..3); setup_status optional ('ok' | 'setup_error').
    Candidate entry fields:
        sequence, structure, mfe, distance, f1, edit_count (0 for seed_entry).
    Seed rule:
        explicit 'seed' argument is the single RNG seed; if settings contains 'SEED', it must match.

    Returns run record dict:
        archive, fold_calls, proposals, fold_errors, max_depth, elapsed_search_s,
        stop_reason, method, seed, config_hash, effective_settings, error, setup_status.
    """
    if not isinstance(method, str) or method not in SUPPORTED_METHODS:
        raise ValueError(f"unsupported search method {method!r}; expected one of {sorted(SUPPORTED_METHODS)}")
    if folder is not None and not callable(folder):
        raise ValueError("folder must be callable or None")
    if clock is not None and not callable(clock):
        raise ValueError("clock must be callable or None")

    clock_fn = time.perf_counter if clock is None else clock
    start_t = clock_fn()

    parsed_case = _validate_case_contract(case)
    effective, cfg_hash = _resolve_search_settings(settings, parsed_case["max_edits"], seed)

    if parsed_case["setup_status"] == "setup_error":
        err_msg = parsed_case["error"]
        concise_err = str(err_msg) if isinstance(err_msg, str) and err_msg.strip() else "missing or failed seed setup"
        return _make_run_result(
            archive=[],
            fold_calls=0,
            proposals=0,
            fold_errors=0,
            max_depth=None,
            elapsed_search_s=max(0.0, float(clock_fn() - start_t)),
            stop_reason="error",
            method=method,
            seed=effective["SEED"],
            config_hash=cfg_hash,
            effective_settings=effective,
            error=concise_err,
            setup_status="setup_error",
        )

    seed_entry = _validate_seed_entry(
        parsed_case["seed_entry"],
        parsed_case["x0"],
        parsed_case["target_pairs"],
    )

    if seed_entry["distance"] == 0:
        return _make_run_result(
            archive=[seed_entry],
            fold_calls=0,
            proposals=0,
            fold_errors=0,
            max_depth=0,
            elapsed_search_s=max(0.0, float(clock_fn() - start_t)),
            stop_reason="already_matches",
            method=method,
            seed=effective["SEED"],
            config_hash=cfg_hash,
            effective_settings=effective,
            error=None,
            setup_status="ok",
        )

    # Reconstruct normalized minimal case passed to generate_moves().
    normalized_case = {
        "case_id": parsed_case["case_id"],
        "target_structure": parsed_case["target_structure"],
        "modified_sequence": parsed_case["x0"],
        "protected": parsed_case["protected"],
        "seed_entry": seed_entry,
        "max_edits": parsed_case["max_edits"],
        "setup_status": "ok",
    }

    ctx: dict[str, Any] = {
        "x0": parsed_case["x0"],
        "target_pairs": parsed_case["target_pairs"],
        "protected": parsed_case["protected"],
        "max_edits": parsed_case["max_edits"],
        "fold_budget": effective["FOLD_BUDGET"],
        "branch_limit": effective["BRANCH_LIMIT"],
        "proposal_cap": effective["PROPOSAL_CAP"],
        "beam_width": effective["BEAM_WIDTH"],
        "timeout_s": effective["OFFLINE_TIMEOUT_S"],
        "start_t": start_t,
        "clock": clock_fn,
        "folder": fold_mfe if folder is None else folder,
        "visited": {parsed_case["x0"]},
        "archive": [seed_entry],
        "fold_calls": 0,
        "proposals": 0,
        "fold_errors": 0,
        "max_depth": 0,
        "last_fold_error": None,
    }

    rng = random.Random(effective["SEED"])
    if method == "random":
        stop_reason = _run_random_search(ctx, normalized_case, rng)
    elif method == "greedy":
        stop_reason = _run_greedy_search(ctx, normalized_case, rng)
    else:
        stop_reason = _run_beam_search(ctx, normalized_case, rng, guided=(method == "guided_beam"))

    if len(ctx["archive"]) != 1 + ctx["fold_calls"] - ctx["fold_errors"]:
        raise AssertionError("search archive accounting invariant violated")

    err_summary = (
        f"{ctx['fold_errors']} fold error(s); last: {ctx['last_fold_error']}" if ctx["fold_errors"] > 0 else None
    )
    return _make_run_result(
        archive=ctx["archive"],
        fold_calls=ctx["fold_calls"],
        proposals=ctx["proposals"],
        fold_errors=ctx["fold_errors"],
        max_depth=ctx["max_depth"],
        elapsed_search_s=max(0.0, float(clock_fn() - start_t)),
        stop_reason=stop_reason,
        method=method,
        seed=effective["SEED"],
        config_hash=cfg_hash,
        effective_settings=effective,
        error=err_summary,
        setup_status="ok",
    )
