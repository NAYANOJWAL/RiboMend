"""Structural dot-bracket parsing, pair comparison, and ViennaRNA folding."""

import math
import numbers
from typing import Any

import RNA

from src.config import DANGLES, PRIMARY_RANGE, TEMPERATURE, VALID_BASES, VALID_PAIRS

_TOL = 1e-9


def parse_pairs(structure: str) -> set[tuple[int, int]]:
    """Parse ordinary dot-bracket notation into zero-based (i, j) pair tuples."""
    if not isinstance(structure, str):
        raise ValueError("structure must be a string")
    stack: list[int] = []
    pairs: set[tuple[int, int]] = set()
    for i, c in enumerate(structure):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                raise ValueError("unmatched closing bracket")
            pairs.add((stack.pop(), i))
        elif c != ".":
            raise ValueError("unsupported structure symbol")
    if stack:
        raise ValueError("unmatched opening bracket")
    return pairs


def compare_pairs(
    target: set[tuple[int, int]],
    predicted: set[tuple[int, int]],
) -> dict[str, Any]:
    """Compare two base-pair sets from equal-length validated structures."""
    retained = target & predicted
    lost = target - predicted
    unexpected = predicted - target
    tp = len(retained)
    total = len(target) + len(predicted)
    return {
        "retained": retained,
        "lost": lost,
        "unexpected": unexpected,
        "distance": len(lost) + len(unexpected),
        "f1": (2 * tp / total) if total else 1.0,
        "precision": (tp / len(predicted)) if predicted else None,
        "recall": (tp / len(target)) if target else None,
    }


def make_model() -> RNA.md:
    """Create a fresh ViennaRNA model details object with pinned project settings."""
    md = RNA.md()
    md.temperature = TEMPERATURE
    md.dangles = DANGLES
    md.circ = 0
    md.noGU = 0
    md.noLP = 0
    return md


def _validate_sequence(sequence: str) -> None:
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("sequence must be a nonempty string")
    if not set(sequence).issubset(VALID_BASES):
        raise ValueError("sequence contains characters outside A, C, G, U")
    min_len, max_len = PRIMARY_RANGE
    if not (min_len <= len(sequence) <= max_len):
        raise ValueError(f"sequence length {len(sequence)} outside [{min_len}, {max_len}]")


def _validate_pairs(sequence: str, pairs: set[tuple[int, int]]) -> None:
    for i, j in pairs:
        if (j - i) <= 3:
            raise ValueError("pair span must exceed 3")
        if (sequence[i] + sequence[j]) not in VALID_PAIRS:
            raise ValueError(f"incompatible base pair {sequence[i]}{sequence[j]}")


def _inspect_target(sequence: str, target: str) -> tuple[bool, bool, set[tuple[int, int]]]:
    """Return (structurally_valid, pairs_compatible, parsed_pairs)."""
    if not isinstance(sequence, str) or not isinstance(target, str):
        return False, False, set()
    if not sequence or len(sequence) != len(target):
        return False, False, set()
    try:
        pairs = parse_pairs(target)
    except ValueError:
        return False, False, set()
    if any((j - i) <= 3 for i, j in pairs):
        return False, False, pairs
    if not set(sequence).issubset(VALID_BASES):
        return True, False, pairs
    compatible = all((sequence[i] + sequence[j]) in VALID_PAIRS for i, j in pairs)
    return True, compatible, pairs


def target_compatible(sequence: str, target: str) -> bool:
    """Return True if target is valid dot-bracket of matching length with compatible pairs."""
    struct_ok, pairs_ok, _ = _inspect_target(sequence, target)
    return struct_ok and pairs_ok


def _fold_validated_mfe(sequence: str) -> tuple[RNA.fold_compound, str, float]:
    _validate_sequence(sequence)
    fc = RNA.fold_compound(sequence, make_model())
    structure, energy = fc.mfe()
    if not isinstance(structure, str) or len(structure) != len(sequence):
        raise ValueError("predicted structure length does not match sequence")
    pairs = parse_pairs(structure)
    _validate_pairs(sequence, pairs)
    mfe = float(energy)
    if not math.isfinite(mfe):
        raise ValueError("predicted MFE is not finite")
    return fc, structure, mfe


def fold_mfe(sequence: str) -> dict[str, Any]:
    """Fold sequence with unconstrained ViennaRNA MFE and validate output."""
    _, structure, mfe = _fold_validated_mfe(sequence)
    return {"structure": structure, "mfe": mfe}


def _validate_unit_interval(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    if -_TOL <= num <= 1.0 + _TOL:
        return min(1.0, max(0.0, num))
    return None


def _validate_bpp_matrix(bpp: Any, length: int) -> list[float] | None:
    """Validate 1-based upper-triangular BPP matrix and return per-base pairing totals."""
    if length <= 0 or bpp is None:
        return None
    try:
        if len(bpp) < length + 1:
            return None
        for i in range(1, length + 1):
            if bpp[i] is None or len(bpp[i]) < length + 1:
                return None
    except TypeError:
        return None

    totals = [0.0] * (length + 1)
    for i in range(1, length + 1):
        row = bpp[i]
        for j in range(i + 1, length + 1):
            p = _validate_unit_interval(row[j])
            if p is None:
                return None
            totals[i] += p
            totals[j] += p

    for i in range(1, length + 1):
        if totals[i] > 1.0 + _TOL:
            return None
        totals[i] = min(1.0, totals[i])
    return totals


def compute_ensemble_defect_from_bpp(bpp: Any, target: str) -> float | None:
    """Compute ensemble defect from a validated 1-based upper-triangular BPP matrix."""
    if not isinstance(target, str) or not target:
        return None
    try:
        pairs = parse_pairs(target)
    except ValueError:
        return None

    length = len(target)
    totals = _validate_bpp_matrix(bpp, length)
    if totals is None:
        return None

    paired_sites = {i for i, _ in pairs} | {j for _, j in pairs}
    pair_sum = sum(min(1.0, max(0.0, float(bpp[i + 1][j + 1]))) for i, j in pairs)
    unpaired_sum = sum(1.0 - totals[i + 1] for i in range(length) if i not in paired_sites)
    defect = 1.0 - (2.0 * pair_sum + unpaired_sum) / length
    return _validate_unit_interval(defect)


def fold_ensemble(sequence: str, target: str) -> dict[str, Any]:
    """Compute MFE and partition-function ensemble metrics against target structure."""
    fc, mfe_structure, mfe = _fold_validated_mfe(sequence)
    result: dict[str, Any] = {
        "mfe_structure": mfe_structure,
        "mfe": mfe,
        "ensemble_energy": None,
        "ensemble_defect": None,
        "target_probability": None,
        "base_pair_probabilities": None,
        "ensemble_status": "missing",
    }

    struct_ok, pairs_ok, _ = _inspect_target(sequence, target)
    if not struct_ok:
        result["ensemble_status"] = "error"
        return result

    if not pairs_ok:
        result["target_probability"] = 0.0

    # Run partition function first; skip subsequent ensemble calls if it fails.
    try:
        fc.exp_params_rescale(mfe)
        _, ens_energy = fc.pf()
        ens_float = float(ens_energy)
        if not math.isfinite(ens_float):
            result["ensemble_status"] = "missing"
            return result
        result["ensemble_energy"] = ens_float
    except Exception:
        result["ensemble_status"] = "error"
        return result

    had_exception = False

    if pairs_ok:
        try:
            result["target_probability"] = _validate_unit_interval(fc.pr_structure(target))
        except Exception:
            had_exception = True

    bpp_valid = False
    bpp = None
    try:
        bpp = fc.bpp()
        if _validate_bpp_matrix(bpp, len(sequence)) is not None:
            result["base_pair_probabilities"] = bpp
            bpp_valid = True
    except Exception:
        had_exception = True

    defect = None
    native_defect_raised = False
    try:
        defect = _validate_unit_interval(fc.ensemble_defect(target))
    except Exception:
        native_defect_raised = True

    if pairs_ok:
        # Compatible target: do not mask invalid native defect or missing/invalid BPP as ok.
        if native_defect_raised:
            had_exception = True
        result["ensemble_defect"] = defect if bpp_valid else None
        if had_exception:
            result["ensemble_status"] = "error"
        elif result["target_probability"] is None or result["ensemble_defect"] is None or not bpp_valid:
            result["ensemble_status"] = "missing"
        else:
            result["ensemble_status"] = "ok"
    else:
        # Incompatible target: fall back to validated BPP formula if native defect is unavailable.
        if defect is None and bpp_valid:
            defect = compute_ensemble_defect_from_bpp(bpp, target)
        elif native_defect_raised and not bpp_valid:
            had_exception = True
        result["ensemble_defect"] = defect if bpp_valid else None
        if had_exception:
            result["ensemble_status"] = "error"
        elif not bpp_valid or result["ensemble_defect"] is None:
            result["ensemble_status"] = "missing"
        else:
            result["ensemble_status"] = "incompatible_target"

    return result
