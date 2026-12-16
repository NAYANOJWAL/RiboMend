"""Common MFE-based archive evaluation, Pareto dominance, and budget recommendations.

Public interface:
    evaluate_candidates(case, run) -> dict

Indexing conventions:
    exact_cost: list of length max_edits + 1 where exact_cost[k] is the best validated
        candidate with edit_count == k, or None if absent. exact_cost[0] is the seed.
    at_most: list of length max_edits where at_most[b - 1] is the best validated
        candidate with edit_count <= b using canonical ranking (distance, -f1,
        edit_count, sequence), with strict fallback to seed when best distance >= D0.
    edits: list of zero-based dicts {'position', 'from_base', 'to_base'} relative to x0.
    candidate_id: SHA-256 hex digest of UTF-8 f"{case_id}\\0{sequence}".

Limitation:
    Candidate predicted MFE values are validated as finite numbers, not recomputed via
    ViennaRNA during evaluation; structural legality and target D/F1 are recomputed.
    Partition-function ensemble metrics are deferred and ignored during ranking.
"""

from collections.abc import Mapping
import hashlib
from typing import Any

from src.mutation_analysis import _is_finite_real, _is_integral, _validate_fold_result
from src.recovery_search import (
    REQUIRED_ENTRY_KEYS,
    _search_key,
    _validate_case_contract,
    _validate_seed_entry,
)
from src.structure_analysis import _validate_sequence, compare_pairs

_EMPTY_ARCHIVE_FALLBACK_STOPS = frozenset({"error", "worker_timeout"})


def _candidate_id(case_id: str, sequence: str) -> str:
    return hashlib.sha256(f"{case_id}\0{sequence}".encode("utf-8")).hexdigest()


def _compute_edits(x0: str, candidate_seq: str) -> list[dict[str, Any]]:
    return [
        {"position": int(i), "from_base": base_x0, "to_base": base_cand}
        for i, (base_x0, base_cand) in enumerate(zip(x0, candidate_seq))
        if base_x0 != base_cand
    ]


def _compute_recovery_pct(initial_distance: int, distance: int) -> float | None:
    if initial_distance <= 0:
        return None
    return float(100.0 * (initial_distance - distance) / initial_distance)


def _candidate_outcome(initial_distance: int, distance: int) -> str:
    if initial_distance == 0:
        return "already_matches"
    if distance == 0:
        return "exact_match"
    if distance < initial_distance:
        return "partial_recovery"
    return "no_improvement"


def _copy_enriched(entry: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(entry)
    copied["edits"] = [dict(edit) for edit in entry["edits"]]
    return copied


def _validate_run_contract(
    run: Any,
    parsed_case: Mapping[str, Any],
) -> tuple[list[Any], str, str | None]:
    if not isinstance(run, Mapping):
        raise ValueError("run must be a mapping")
    for req_key in ("archive", "setup_status", "stop_reason"):
        if req_key not in run:
            raise ValueError(f"run missing required field {req_key!r}")

    raw_archive = run["archive"]
    if not isinstance(raw_archive, (list, tuple)):
        raise ValueError("run['archive'] must be a list or tuple")

    run_setup = run["setup_status"]
    if not isinstance(run_setup, str) or run_setup not in {"ok", "setup_error"}:
        raise ValueError(f"unsupported run setup_status {run_setup!r}")
    if run_setup != parsed_case["setup_status"]:
        raise ValueError(
            f"case setup_status {parsed_case['setup_status']!r} disagrees with run setup_status {run_setup!r}"
        )

    stop_reason = run["stop_reason"]
    if not isinstance(stop_reason, str) or not stop_reason.strip():
        raise ValueError(f"run['stop_reason'] must be a nonempty string, got {stop_reason!r}")

    run_error = run.get("error")
    if run_error is not None and not isinstance(run_error, str):
        raise ValueError(f"run['error'] must be a string or None, got {type(run_error).__name__}")

    eff = run.get("effective_settings")
    if eff is not None:
        if not isinstance(eff, Mapping):
            raise ValueError("run['effective_settings'] must be a mapping when present")
        if "MAX_EDITS" in eff:
            eff_k = eff["MAX_EDITS"]
            if not _is_integral(eff_k) or int(eff_k) != parsed_case["max_edits"]:
                raise ValueError(
                    f"run effective_settings MAX_EDITS={eff_k!r} disagrees with case max_edits={parsed_case['max_edits']}"
                )

    return list(raw_archive), stop_reason, run_error


def _validate_archive_entry(
    entry: Any,
    *,
    case_id: str,
    x0: str,
    protected: frozenset[int],
    max_edits: int,
    target_pairs: set[tuple[int, int]],
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"case {case_id}: archive entry must be a mapping")
    missing = REQUIRED_ENTRY_KEYS - set(entry.keys())
    if missing:
        raise ValueError(f"case {case_id}: archive entry missing fields {sorted(missing, key=repr)}")

    seq = entry["sequence"]
    _validate_sequence(seq)
    if len(seq) != len(x0):
        raise ValueError(f"case {case_id}: candidate sequence length {len(seq)} != {len(x0)}")

    edits = _compute_edits(x0, seq)
    for edit in edits:
        if edit["position"] in protected:
            raise ValueError(f"case {case_id}: candidate {seq} modifies protected position {edit['position']}")

    actual_edit_count = len(edits)
    raw_edit_count = entry["edit_count"]
    if not _is_integral(raw_edit_count) or int(raw_edit_count) != actual_edit_count:
        raise ValueError(
            f"case {case_id}: candidate {seq} edit_count={raw_edit_count!r} != recomputed Hamming {actual_edit_count}"
        )
    if actual_edit_count > max_edits:
        raise ValueError(
            f"case {case_id}: candidate {seq} edit_count {actual_edit_count} exceeds max_edits {max_edits}"
        )

    cand_pairs, cand_mfe = _validate_fold_result(seq, entry["structure"], entry["mfe"])
    cmp_res = compare_pairs(target_pairs, cand_pairs)

    raw_dist = entry["distance"]
    if not _is_integral(raw_dist) or int(raw_dist) != cmp_res["distance"]:
        raise ValueError(
            f"case {case_id}: candidate {seq} distance={raw_dist!r} != recomputed {cmp_res['distance']}"
        )

    raw_f1 = entry["f1"]
    if (
        not _is_finite_real(raw_f1)
        or float(raw_f1) < 0.0
        or float(raw_f1) > 1.0
        or abs(float(raw_f1) - cmp_res["f1"]) > 1e-12
    ):
        raise ValueError(
            f"case {case_id}: candidate {seq} f1={raw_f1!r} disagrees with recomputed {cmp_res['f1']}"
        )

    return {
        "sequence": str(seq),
        "structure": str(entry["structure"]),
        "mfe": float(cand_mfe),
        "distance": int(cmp_res["distance"]),
        "f1": float(cmp_res["f1"]),
        "edit_count": int(actual_edit_count),
        "_edits": edits,
    }


def _enrich_validated_entries(
    entries: list[dict[str, Any]],
    *,
    case_id: str,
    initial_distance: int,
    max_edits: int,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    min_d_by_cost: dict[int, int] = {}
    for entry in entries:
        k = entry["edit_count"]
        d = entry["distance"]
        if k not in min_d_by_cost or d < min_d_by_cost[k]:
            min_d_by_cost[k] = d

    best_below_k: dict[int, int] = {}
    running_min: int | None = None
    for k in range(max_edits + 1):
        if running_min is not None:
            best_below_k[k] = running_min
        if k in min_d_by_cost:
            cand_min = min_d_by_cost[k]
            running_min = cand_min if running_min is None else min(running_min, cand_min)

    enriched_by_seq: dict[str, dict[str, Any]] = {}
    dominated_ids: list[str] = []
    for entry in entries:
        seq = entry["sequence"]
        k = entry["edit_count"]
        d = entry["distance"]
        is_dom = (d > min_d_by_cost[k]) or (k in best_below_k and best_below_k[k] <= d)
        cid = _candidate_id(case_id, seq)
        if is_dom:
            dominated_ids.append(cid)

        enriched_by_seq[seq] = {
            "sequence": seq,
            "structure": entry["structure"],
            "mfe": entry["mfe"],
            "distance": d,
            "f1": entry["f1"],
            "edit_count": k,
            "candidate_id": cid,
            "edits": entry["_edits"],
            "recovery_pct": _compute_recovery_pct(initial_distance, d),
            "legal": True,
            "dominated": bool(is_dom),
            "outcome": _candidate_outcome(initial_distance, d),
        }

    dominated_ids.sort()
    return enriched_by_seq, dominated_ids


def evaluate_candidates(case: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    """Validate search outputs and compute exact-cost, at-most, and Pareto recommendations."""
    parsed_case = _validate_case_contract(case)
    case_id = parsed_case["case_id"]
    max_edits = parsed_case["max_edits"]
    raw_archive, stop_reason, run_error = _validate_run_contract(run, parsed_case)

    if parsed_case["setup_status"] == "setup_error":
        if raw_archive:
            raise ValueError(f"case {case_id}: setup_error run must have an empty archive")
        if stop_reason != "error":
            raise ValueError(f"case {case_id}: setup_error run must have stop_reason='error', got {stop_reason!r}")
        preserved_err = run_error if "error" in run else parsed_case["error"]
        if preserved_err is not None and not isinstance(preserved_err, str):
            raise ValueError(
                f"case {case_id}: setup_error preserved error must be a string or None, got {type(preserved_err).__name__}"
            )
        return {
            "case_id": case_id,
            "max_edits": max_edits,
            "setup_status": "setup_error",
            "stop_reason": stop_reason,
            "error": preserved_err,
            "initial_distance": None,
            "seed": None,
            "exact_cost": [None] * (max_edits + 1),
            "at_most": [None] * max_edits,
            "recommendation": None,
            "recommendation_id": None,
            "pareto_frontier": [],
            "dominated_candidate_ids": [],
            "outcome": "error",
            "constraint_violations": None,
        }

    x0 = parsed_case["x0"]
    target_pairs = parsed_case["target_pairs"]
    validated_seed = _validate_seed_entry(parsed_case["seed_entry"], x0, target_pairs)
    d0 = validated_seed["distance"]

    if not raw_archive:
        if stop_reason not in _EMPTY_ARCHIVE_FALLBACK_STOPS or not (isinstance(run_error, str) and run_error.strip()):
            raise ValueError(
                f"case {case_id}: empty archive with setup_status='ok' requires stop_reason in "
                f"{sorted(_EMPTY_ARCHIVE_FALLBACK_STOPS)} and nonempty error"
            )
        validated_entries = [{**validated_seed, "_edits": []}]
    else:
        seen_seqs: set[str] = set()
        validated_entries = []
        entries_by_seq: dict[str, dict[str, Any]] = {}
        for entry in raw_archive:
            norm = _validate_archive_entry(
                entry,
                case_id=case_id,
                x0=x0,
                protected=parsed_case["protected"],
                max_edits=max_edits,
                target_pairs=target_pairs,
            )
            seq = norm["sequence"]
            if seq in seen_seqs:
                raise ValueError(f"case {case_id}: duplicate sequence {seq} in archive")
            seen_seqs.add(seq)
            validated_entries.append(norm)
            entries_by_seq[seq] = norm

        if x0 not in entries_by_seq:
            raise ValueError(f"case {case_id}: archive missing seed sequence {x0}")
        arch_seed = entries_by_seq[x0]
        if arch_seed["structure"] != validated_seed["structure"] or arch_seed["mfe"] != validated_seed["mfe"]:
            raise ValueError(f"case {case_id}: archive seed entry disagrees with case seed_entry")

    if stop_reason == "already_matches" and (d0 != 0 or len(validated_entries) != 1):
        raise ValueError(
            f"case {case_id}: stop_reason='already_matches' requires D0=0 and seed-only archive"
        )

    enriched_by_seq, dominated_ids = _enrich_validated_entries(
        validated_entries,
        case_id=case_id,
        initial_distance=d0,
        max_edits=max_edits,
    )
    enriched_list = list(enriched_by_seq.values())
    seed_enriched = enriched_by_seq[x0]

    exact_cost: list[dict[str, Any] | None] = []
    pareto_frontier: list[dict[str, Any]] = []
    for k in range(max_edits + 1):
        cost_pool = [e for e in enriched_list if e["edit_count"] == k]
        if not cost_pool:
            exact_cost.append(None)
            continue
        best_k = min(cost_pool, key=lambda e: (e["distance"], -e["f1"], e["sequence"]))
        exact_cost.append(_copy_enriched(best_k))
        if not best_k["dominated"]:
            pareto_frontier.append(_copy_enriched(best_k))

    at_most: list[dict[str, Any]] = []
    for b in range(1, max_edits + 1):
        budget_pool = [e for e in enriched_list if e["edit_count"] <= b]
        best_b = min(budget_pool, key=_search_key)
        chosen_b = seed_enriched if best_b["distance"] >= d0 else best_b
        at_most.append(_copy_enriched(chosen_b))

    recommendation = _copy_enriched(at_most[max_edits - 1])
    return {
        "case_id": case_id,
        "max_edits": max_edits,
        "setup_status": "ok",
        "stop_reason": stop_reason,
        "error": run_error,
        "initial_distance": d0,
        "seed": _copy_enriched(seed_enriched),
        "exact_cost": exact_cost,
        "at_most": at_most,
        "recommendation": recommendation,
        "recommendation_id": recommendation["candidate_id"],
        "pareto_frontier": pareto_frontier,
        "dominated_candidate_ids": dominated_ids,
        "outcome": recommendation["outcome"],
        "constraint_violations": 0,
    }
