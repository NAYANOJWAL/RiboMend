"""Reproducible, resumable offline MFE recovery benchmark orchestration."""

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import RNA

from src.candidate_evaluation import evaluate_candidates
from src.config import CASE_SEED, MAX_EDITS, SEED, SPLIT_SEED, VALID_BASES, get_config, hash_config
from src.mutation_analysis import (
    RECOVERY_CASE_COLUMNS,
    _is_finite_real,
    _is_integral,
    _is_integral_real,
    _normalize_optional,
    _validate_fold_result,
    apply_mutations,
    length_bin_label,
)
from src.recovery_search import (
    _resolve_search_settings,
    _validate_case_contract,
    _validate_seed_entry,
    search,
)
from src.structure_analysis import _validate_pairs, _validate_sequence, compare_pairs, make_model, parse_pairs

GUIDE_VERSION = "V2.0"
RECOVERY_SCHEMA_VERSION = "V2.0-recovery-1"
METHOD_ORDER = ("random", "greedy", "beam", "guided_beam")
ALLOWED_RECOVERY_OVERRIDES = frozenset({"FOLD_BUDGET", "BRANCH_LIMIT", "BEAM_WIDTH", "PROPOSAL_CAP", "OFFLINE_TIMEOUT_S"})
ALLOWED_SETTINGS_KEYS = frozenset(get_config().keys())
V2_STOP_REASONS = frozenset(
    {
        "already_matches",
        "exact_found",
        "plateau",
        "edit_limit",
        "fold_budget",
        "proposal_budget",
        "timeout",
        "worker_timeout",
        "beam_exhausted",
        "space_exhausted",
        "no_child_or_limit",
        "error",
    }
)
RECOVERY_SOURCE_FILES = (
    "src/config.py",
    "src/structure_analysis.py",
    "src/mutation_analysis.py",
    "src/recovery_search.py",
    "src/candidate_evaluation.py",
    "scripts/run_benchmark.py",
    "scripts/recovery_benchmark.py",
    "requirements.txt",
    "requirements_dev.txt",
)

RUN_SUMMARY_COLUMNS = [
    "run_id",
    "case_id",
    "rna_id",
    "split",
    "target_kind",
    "method",
    "seed",
    "config_hash",
    "model_version",
    "cases_sha256",
    "split_manifest_sha256",
    "source_hash",
    "run_config_hash",
    "max_edits",
    "fold_budget",
    "length",
    "paired_in_mfe",
    "initiating_position",
    "setup_status",
    "initial_distance",
    "initial_f1",
    "initial_mfe",
    "fold_calls",
    "proposals",
    "fold_errors",
    "max_depth",
    "search_seconds",
    "evaluation_seconds",
    "wall_seconds",
    "stop_reason",
    "error",
    "outcome",
    "recommendation_id",
    "constraint_violations",
    "lost_archive",
    "run_status",
]

FRONTIER_COLUMNS = [
    "run_id",
    "case_id",
    "rna_id",
    "split",
    "target_kind",
    "method",
    "seed",
    "config_hash",
    "model_version",
    "cases_sha256",
    "split_manifest_sha256",
    "source_hash",
    "run_config_hash",
    "row_kind",
    "budget",
    "candidate_id",
    "sequence",
    "structure",
    "edit_count",
    "edits_json",
    "distance",
    "f1",
    "mfe",
    "recovery_pct",
    "legal",
    "dominated",
    "outcome",
]

RUN_CONFIG_IDENTITY_KEYS = frozenset(
    {
        "schema_version",
        "task",
        "guide_version",
        "split",
        "target_kind",
        "methods",
        "cases_sha256",
        "split_manifest_sha256",
        "schedule_hash",
        "n_scheduled_cases",
        "n_scheduled_runs",
        "batch_size",
        "workers",
        "core_config_hash",
        "effective_settings",
        "model_settings",
        "python_version",
        "viennarna_version",
        "packages",
        "source_hashes",
        "source_hash",
        "producer",
    }
)

COMPLETION_META_KEYS = frozenset(
    {
        "schema_version",
        "run_config_hash",
        "core_config_hash",
        "source_hash",
        "schedule_hash",
        "batch_index",
        "case_ids",
        "run_ids",
        "n_cases",
        "n_runs",
        "status_counts",
        "run_summary_sha256",
        "frontier_sha256",
        "elapsed_seconds",
    }
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def _atomic_write_text(text: str, target: Path) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, target)


def _model_settings() -> dict[str, Any]:
    md = make_model()
    return {
        "temperature": float(md.temperature),
        "dangles": int(md.dangles),
        "circ": int(md.circ),
        "noGU": int(md.noGU),
        "noLP": int(md.noLP),
        "salt": float(md.salt) if hasattr(md, "salt") else None,
    }


def _git_producer_info() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip()
        )
    except Exception:
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


def _current_source_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in RECOVERY_SOURCE_FILES:
        p = _REPO_ROOT / rel
        if p.is_file():
            out[rel] = _sha256_file(p)
    if len(out) != len(RECOVERY_SOURCE_FILES):
        missing = sorted(set(RECOVERY_SOURCE_FILES) - set(out))
        raise FileNotFoundError(f"Missing expected source file(s): {missing}")
    return out


def _validate_out_dir_safe(out_dir: Path) -> None:
    resolved_out = out_dir.resolve()
    forbidden_roots = [
        _REPO_ROOT / "data",
        _REPO_ROOT / "results",
        _REPO_ROOT / "src",
        _REPO_ROOT / "scripts",
        _REPO_ROOT / "tests",
    ]
    logs_root = _REPO_ROOT / "internal" / "experiment_logs"
    for hist_name in (
        "profiling",
        "case_setup",
        "sensitivity",
        "sensitivity_diagnostic",
        "chapter11_cleanup",
        "recovery_part1",
        "recovery_part2",
        "recovery_part2_cleanup",
        "recovery_part2_closure",
        "recovery_part3",
    ):
        forbidden_roots.append(logs_root / hist_name)

    for forbidden in forbidden_roots:
        res_forb = forbidden.resolve()
        if resolved_out == res_forb or res_forb in resolved_out.parents or resolved_out in res_forb.parents:
            if resolved_out == _REPO_ROOT.resolve():
                raise ValueError(f"Refusing repo root as --out: {out_dir}")
            if resolved_out == res_forb or res_forb in resolved_out.parents:
                raise ValueError(f"Refusing protected/historical output path: {out_dir}")
    if resolved_out == _REPO_ROOT.resolve():
        raise ValueError(f"Refusing repository root as --out: {out_dir}")


def _resolve_methods(method: str) -> list[str]:
    if not isinstance(method, str):
        raise ValueError(f"Unsupported method {method!r}")
    if method == "all":
        return list(METHOD_ORDER)
    if method in METHOD_ORDER:
        return [method]
    raise ValueError(f"Unsupported recovery method {method!r}; expected 'all' or one of {METHOD_ORDER}")


def _validate_recovery_config(
    config_path: Path | None,
    *,
    split: str,
    target_kind: str,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any] | None]:
    """Load and validate optional --config JSON (plain settings dict or immutable run_config.json).

    Accepted config schemas:
      1) Plain settings JSON object with supported get_config() / uppercase search keys.
         Only FOLD_BUDGET, BRANCH_LIMIT, BEAM_WIDTH, PROPOSAL_CAP, OFFLINE_TIMEOUT_S may
         differ from frozen defaults; scientific constants, SPLIT_SEED, CASE_SEED, SEED=42,
         MAX_EDITS=3, and SELECTED_METHOD=None are locked.
      2) Immutable recovery run_config.json containing canonical run_config_hash and
         effective_settings (with identical immutable identity fields).

    Returns (search_settings, effective_settings, core_config_hash, raw_config_manifest_or_None).
    """
    if config_path is None:
        eff, core_hash = _resolve_search_settings(None, MAX_EDITS, SEED)
        return {}, eff, core_hash, None

    if not config_path.is_file():
        raise FileNotFoundError(f"Recovery config file not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Recovery config at {config_path} must be a JSON object")

    if "run_config_hash" in raw or "effective_settings" in raw:
        missing = (RUN_CONFIG_IDENTITY_KEYS | {"run_config_hash"}) - set(raw.keys())
        extra = set(raw.keys()) - (RUN_CONFIG_IDENTITY_KEYS | {"run_config_hash", "operational"})
        if missing or extra:
            raise ValueError(f"Immutable config schema invalid in {config_path}: missing={sorted(missing)}, extra={sorted(extra)}")
        recomputed = _canonical_hash({k: raw[k] for k in RUN_CONFIG_IDENTITY_KEYS})
        if raw["run_config_hash"] != recomputed:
            raise ValueError(f"Immutable config run_config_hash mismatch in {config_path}")
        if raw["task"] != "recovery" or raw["split"] != split or raw["target_kind"] != target_kind:
            raise ValueError(f"Immutable config task/split/target_kind mismatch in {config_path}")
        eff_in = raw["effective_settings"]
        if not isinstance(eff_in, dict):
            raise ValueError("Immutable config effective_settings must be a JSON object")
        override_keys = {k: eff_in[k] for k in ALLOWED_RECOVERY_OVERRIDES if k in eff_in}
        if not _is_integral(eff_in.get("MAX_EDITS")) or int(eff_in["MAX_EDITS"]) != MAX_EDITS:
            raise ValueError("Immutable config MAX_EDITS must equal 3")
        if not _is_integral(eff_in.get("SEED")) or int(eff_in["SEED"]) != SEED:
            raise ValueError("Immutable config SEED must equal 42")
        if eff_in.get("MODEL_SETTINGS") != _model_settings():
            raise ValueError("Immutable config MODEL_SETTINGS mismatch current ViennaRNA model")
        eff, core_hash = _resolve_search_settings(override_keys, MAX_EDITS, SEED)
        if raw["core_config_hash"] != core_hash or eff_in != eff:
            raise ValueError("Immutable config effective_settings/core_config_hash inconsistent")
        return override_keys, eff, core_hash, raw

    unknown = set(raw.keys()) - ALLOWED_SETTINGS_KEYS
    if unknown:
        raise ValueError(f"Unsupported key(s) in recovery config {config_path}: {sorted(unknown)}")

    defaults = get_config()
    for locked_key in ("PRIMARY_RANGE", "VALID_BASES", "VALID_PAIRS", "TEMPERATURE", "DANGLES", "SPLIT_SEED", "CASE_SEED", "SEED", "EDIT_BUDGETS", "MAX_EDITS", "SELECTED_METHOD", "APP_TIMEOUT_S"):
        if locked_key in raw and (isinstance(raw[locked_key], bool) or raw[locked_key] != defaults[locked_key]):
            raise ValueError(f"Recovery config cannot override pinned setting {locked_key!r}")

    search_settings = {k: raw[k] for k in ALLOWED_RECOVERY_OVERRIDES if k in raw}
    eff, core_hash = _resolve_search_settings(search_settings, MAX_EDITS, SEED)
    return search_settings, eff, core_hash, None


def _validate_split_manifest_csv(manifest_df: pd.DataFrame) -> pd.DataFrame:
    req = {"rna_id", "source_db", "length_bin", "split", "sequence_sha256"}
    if req - set(manifest_df.columns):
        raise ValueError(f"Split manifest missing required columns: {sorted(req - set(manifest_df.columns))}")
    if manifest_df.empty:
        raise ValueError("Split manifest is empty")
    for col in ("rna_id", "source_db", "length_bin", "split", "sequence_sha256"):
        if manifest_df[col].isna().any() or any(not isinstance(v, str) or not v.strip() for v in manifest_df[col]):
            raise ValueError(f"Split manifest column {col!r} has missing or non-string values")
    if not manifest_df["rna_id"].is_unique:
        raise ValueError("Split manifest contains duplicate rna_id values")

    bad_splits = set(manifest_df["split"]) - {"development", "evaluation"}
    if bad_splits:
        raise ValueError(f"Split manifest contains invalid split labels: {sorted(bad_splits)}")
    bad_bins = set(manifest_df["length_bin"]) - {"30-60", "61-90", "91-120"}
    if bad_bins:
        raise ValueError(f"Split manifest contains invalid length_bin labels: {sorted(bad_bins)}")
    for sh in manifest_df["sequence_sha256"]:
        if len(sh) != 64 or any(c not in "0123456789abcdef" for c in sh):
            raise ValueError(f"Invalid sequence_sha256 in split manifest: {sh!r}")

    dev_mask = manifest_df["split"] == "development"
    dev_ids = set(manifest_df.loc[dev_mask, "rna_id"])
    eval_ids = set(manifest_df.loc[~dev_mask, "rna_id"])
    if not dev_ids.isdisjoint(eval_ids):
        raise ValueError("Split manifest shares rna_id between development and evaluation")
    dev_hashes = set(manifest_df.loc[dev_mask, "sequence_sha256"])
    eval_hashes = set(manifest_df.loc[~dev_mask, "sequence_sha256"])
    if not dev_hashes.isdisjoint(eval_hashes):
        raise ValueError("Split manifest shares sequence_sha256 between development and evaluation")
    return manifest_df


def adapt_case_row(row: Mapping[str, Any], manifest_meta: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate one frozen case row and adapt it into a minimal search case + reporting metadata."""
    case_id = row.get("case_id")
    rna_id = row.get("rna_id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError(f"Invalid case_id: {case_id!r}")
    if not isinstance(rna_id, str) or not rna_id.strip():
        raise ValueError(f"Invalid rna_id for {case_id}: {rna_id!r}")

    if row.get("split") != "development":
        raise ValueError(f"Case {case_id} has invalid split {row.get('split')!r}")
    if row.get("target_kind") != "mfe_reference":
        raise ValueError(f"Case {case_id} has invalid target_kind {row.get('target_kind')!r}")

    ref_seq = row.get("reference_sequence")
    mod_seq = row.get("modified_sequence")
    target_ss = row.get("target_structure")
    _validate_sequence(ref_seq)
    _validate_sequence(mod_seq)
    if len(ref_seq) != len(mod_seq):
        raise ValueError(f"Case {case_id}: reference/modified length mismatch")
    seq_len = len(ref_seq)

    ref_hash = hashlib.sha256(ref_seq.encode("ascii")).hexdigest()
    if manifest_meta is not None:
        if manifest_meta["sequence_sha256"] != ref_hash:
            raise ValueError(f"Case {case_id}: reference_sequence SHA-256 disagrees with split_manifest")
        if manifest_meta["length_bin"] != length_bin_label(seq_len):
            raise ValueError(f"Case {case_id}: length_bin disagrees with split_manifest")

    if not isinstance(target_ss, str) or len(target_ss) != seq_len:
        raise ValueError(f"Case {case_id}: target_structure length mismatch")
    target_pairs = parse_pairs(target_ss)
    if not target_pairs:
        raise ValueError(f"Case {case_id}: empty target_structure not eligible for mfe_reference case")
    _validate_pairs(ref_seq, target_pairs)

    paired_in_mfe = row.get("paired_in_mfe")
    if not isinstance(paired_in_mfe, (bool, np.bool_)):
        raise ValueError(f"Case {case_id}: paired_in_mfe must be bool, got {paired_in_mfe!r}")
    paired_bool = bool(paired_in_mfe)
    expected_cid = f"{rna_id}:paired" if paired_bool else f"{rna_id}:unpaired"
    if case_id != expected_cid:
        raise ValueError(f"Case {case_id}: expected case_id {expected_cid!r} for paired_in_mfe={paired_bool}")

    raw_pos = row.get("initiating_position")
    if not _is_integral_real(raw_pos):
        raise ValueError(f"Case {case_id}: invalid initiating_position {raw_pos!r}")
    pos1 = int(raw_pos) if _is_integral(raw_pos) else int(float(raw_pos))
    if not (1 <= pos1 <= seq_len):
        raise ValueError(f"Case {case_id}: initiating_position {pos1} out of [1, {seq_len}]")
    pos0 = pos1 - 1

    paired_sites = {i for i, _ in target_pairs} | {j for _, j in target_pairs}
    if (pos0 in paired_sites) != paired_bool:
        raise ValueError(f"Case {case_id}: paired_in_mfe={paired_bool} contradicts target_structure pairing at {pos1}")

    ref_base = row.get("ref_base")
    alt_base = row.get("alt_base")
    if not isinstance(ref_base, str) or ref_base not in VALID_BASES:
        raise ValueError(f"Case {case_id}: invalid ref_base {ref_base!r}")
    if not isinstance(alt_base, str) or alt_base not in VALID_BASES or alt_base == ref_base:
        raise ValueError(f"Case {case_id}: invalid alt_base {alt_base!r}")
    if ref_seq[pos0] != ref_base:
        raise ValueError(f"Case {case_id}: ref_base {ref_base} != reference_sequence[{pos0}]={ref_seq[pos0]}")
    if apply_mutations(ref_seq, [(pos0, alt_base)]) != mod_seq:
        raise ValueError(f"Case {case_id}: modified_sequence disagrees with {ref_base}{pos1}{alt_base} on reference_sequence")

    raw_prot = row.get("protected_positions")
    if not isinstance(raw_prot, str):
        raise ValueError(f"Case {case_id}: protected_positions must be JSON string")
    try:
        prot_list = json.loads(raw_prot)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Case {case_id}: invalid protected_positions JSON: {exc}") from exc
    if not isinstance(prot_list, list) or not prot_list:
        raise ValueError(f"Case {case_id}: protected_positions must be a nonempty JSON list")
    prot_zero: set[int] = set()
    for p in prot_list:
        if not _is_integral(p):
            raise ValueError(f"Case {case_id}: protected position must be integer, got {p!r}")
        pi = int(p)
        if not (1 <= pi <= seq_len):
            raise ValueError(f"Case {case_id}: protected position {pi} out of range [1, {seq_len}]")
        if (pi - 1) in prot_zero:
            raise ValueError(f"Case {case_id}: duplicate protected position {pi}")
        prot_zero.add(pi - 1)
    if pos0 not in prot_zero:
        raise ValueError(f"Case {case_id}: protected_positions does not lock initiating position {pos1}")

    setup_status = row.get("setup_status")
    init_ss = _normalize_optional(row.get("initial_structure"))
    init_d = _normalize_optional(row.get("initial_distance"))
    init_f1 = _normalize_optional(row.get("initial_f1"))
    init_mfe = _normalize_optional(row.get("initial_mfe"))
    row_err = _normalize_optional(row.get("error")) if "error" in row else None

    if setup_status == "ok":
        if not isinstance(init_ss, str) or len(init_ss) != seq_len:
            raise ValueError(f"Case {case_id}: invalid initial_structure for ok setup")
        if not _is_integral_real(init_d):
            raise ValueError(f"Case {case_id}: invalid initial_distance {init_d!r} for ok setup")
        dist_int = int(init_d) if _is_integral(init_d) else int(float(init_d))
        if not _is_finite_real(init_f1) or not _is_finite_real(init_mfe):
            raise ValueError(f"Case {case_id}: invalid initial_f1/initial_mfe for ok setup")
        seed_entry = _validate_seed_entry(
            {
                "sequence": mod_seq,
                "structure": init_ss,
                "mfe": float(init_mfe),
                "distance": dist_int,
                "f1": float(init_f1),
                "edit_count": 0,
            },
            mod_seq,
            target_pairs,
        )
        search_case: dict[str, Any] = {
            "case_id": case_id,
            "target_structure": target_ss,
            "modified_sequence": mod_seq,
            "protected": prot_zero,
            "seed_entry": seed_entry,
            "max_edits": MAX_EDITS,
            "setup_status": "ok",
        }
    elif setup_status == "setup_error":
        if any(v is not None for v in (init_ss, init_d, init_f1, init_mfe)):
            raise ValueError(f"Case {case_id}: setup_error row has non-null initial fields")
        if row_err is not None and (not isinstance(row_err, str) or not row_err.strip()):
            raise ValueError(f"Case {case_id}: invalid non-string or blank setup error {row_err!r}")
        err_str = row_err if isinstance(row_err, str) else "missing or failed seed setup"
        search_case = {
            "case_id": case_id,
            "target_structure": target_ss,
            "modified_sequence": mod_seq,
            "protected": prot_zero,
            "seed_entry": None,
            "max_edits": MAX_EDITS,
            "setup_status": "setup_error",
            "error": err_str,
        }
    else:
        raise ValueError(f"Case {case_id}: unsupported setup_status {setup_status!r}")

    _validate_case_contract(search_case)
    return {
        "case_id": case_id,
        "rna_id": rna_id,
        "split": "development",
        "target_kind": "mfe_reference",
        "length": seq_len,
        "paired_in_mfe": paired_bool,
        "initiating_position": pos1,
        "ref_base": ref_base,
        "alt_base": alt_base,
        "reference_sequence": ref_seq,
        "reference_sha256": ref_hash,
        "protected_positions_json": json.dumps(sorted(i + 1 for i in prot_zero), separators=(",", ":")),
        "setup_status": setup_status,
        "search_case": search_case,
    }


def load_and_adapt_development_cases(
    cases_path: Path,
    split_manifest_path: Path,
    *,
    split: str = "development",
    target_kind: str = "mfe_reference",
) -> dict[str, Any]:
    """Read filtered development recovery cases cleanly, validate against split manifest, and return sorted schedule."""
    if split != "development":
        raise ValueError(f"Unsupported split {split!r}; only 'development' recovery execution is approved in this task")
    if target_kind != "mfe_reference":
        raise ValueError(f"Unsupported target_kind {target_kind!r}; only 'mfe_reference' is approved in this task")
    if not cases_path.is_file():
        raise FileNotFoundError(f"Recovery cases Parquet not found: {cases_path}")
    if not split_manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest CSV not found: {split_manifest_path}")

    pf_cols = set(pq.ParquetFile(cases_path).schema_arrow.names)
    missing_cols = set(RECOVERY_CASE_COLUMNS) - pf_cols
    if missing_cols:
        raise ValueError(f"Recovery cases Parquet missing required columns: {sorted(missing_cols)}")

    manifest_df = _validate_split_manifest_csv(pd.read_csv(split_manifest_path))
    dev_manifest = manifest_df[manifest_df["split"] == "development"].copy()
    if dev_manifest.empty:
        raise ValueError("Split manifest contains zero development RNAs")
    manifest_map = {
        r["rna_id"]: {
            "source_db": r["source_db"],
            "length_bin": r["length_bin"],
            "sequence_sha256": r["sequence_sha256"],
        }
        for _, r in dev_manifest.iterrows()
    }

    cases_df = pd.read_parquet(
        cases_path,
        filters=[("split", "==", split), ("target_kind", "==", target_kind)],
    )
    if cases_df.empty:
        raise ValueError(f"No recovery cases found for split={split!r}, target_kind={target_kind!r}")

    adapted: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    by_rna: dict[str, list[dict[str, Any]]] = {}

    for _, row in cases_df.iterrows():
        row_dict = row.to_dict()
        rid = row_dict.get("rna_id")
        if rid not in manifest_map:
            raise ValueError(f"Selected case {row_dict.get('case_id')!r} has rna_id {rid!r} outside development manifest")
        item = adapt_case_row(row_dict, manifest_map[rid])
        cid = item["case_id"]
        if cid in seen_case_ids:
            raise ValueError(f"Duplicate case_id {cid!r} in selected recovery cases")
        seen_case_ids.add(cid)
        adapted.append(item)
        by_rna.setdefault(rid, []).append(item)

    if set(by_rna.keys()) != set(manifest_map.keys()):
        missing_rnas = sorted(set(manifest_map.keys()) - set(by_rna.keys()))
        raise ValueError(f"Development cases missing manifest RNAs (count={len(missing_rnas)}, sample={missing_rnas[:3]})")

    for rid, items in by_rna.items():
        if len(items) != 2 or {it["paired_in_mfe"] for it in items} != {True, False}:
            raise ValueError(f"RNA {rid} must have exactly one paired and one unpaired case")
        if (
            items[0]["reference_sequence"] != items[1]["reference_sequence"]
            or items[0]["search_case"]["target_structure"] != items[1]["search_case"]["target_structure"]
        ):
            raise ValueError(f"Inconsistent reference_sequence/target_structure across cases for {rid}")

    adapted.sort(key=lambda item: item["case_id"])
    sched_payload = [
        [
            c["case_id"],
            c["rna_id"],
            c["initiating_position"],
            c["ref_base"],
            c["alt_base"],
            json.loads(c["protected_positions_json"]),
            c["setup_status"],
        ]
        for c in adapted
    ]
    return {
        "cases": adapted,
        "schedule_hash": _canonical_hash(sched_payload),
        "cases_sha256": _sha256_file(cases_path),
        "split_manifest_sha256": _sha256_file(split_manifest_path),
        "n_dev_rnas": len(manifest_map),
    }


def _audit_search_run_result(
    run_res: Any,
    *,
    expected_method: str,
    expected_seed: int,
    expected_config_hash: str,
    expected_effective: Mapping[str, Any],
    expected_setup_status: str,
) -> None:
    if not isinstance(run_res, Mapping):
        raise ValueError("search() must return a mapping")
    if run_res.get("method") != expected_method:
        raise ValueError(f"search method mismatch: {run_res.get('method')!r} != {expected_method!r}")
    if not _is_integral(run_res.get("seed")) or int(run_res["seed"]) != expected_seed:
        raise ValueError(f"search seed mismatch: {run_res.get('seed')!r} != {expected_seed}")
    if run_res.get("config_hash") != expected_config_hash:
        raise ValueError("search config_hash mismatch")
    if run_res.get("effective_settings") != expected_effective:
        raise ValueError("search effective_settings mismatch")
    if run_res.get("setup_status") != expected_setup_status:
        raise ValueError("search setup_status mismatch")

    elapsed = run_res.get("elapsed_search_s")
    if not _is_finite_real(elapsed) or float(elapsed) < 0.0:
        raise ValueError(f"Invalid search elapsed_search_s: {elapsed!r}")
    stop_reason = run_res.get("stop_reason")
    if stop_reason not in V2_STOP_REASONS:
        raise ValueError(f"Unsupported search stop_reason: {stop_reason!r}")

    arch = run_res.get("archive")
    if not isinstance(arch, list):
        raise ValueError("search archive must be a list")

    fold_calls = run_res.get("fold_calls")
    proposals = run_res.get("proposals")
    fold_errors = run_res.get("fold_errors")
    max_depth = run_res.get("max_depth")
    for name, val in (("fold_calls", fold_calls), ("proposals", proposals), ("fold_errors", fold_errors)):
        if not _is_integral(val) or int(val) < 0:
            raise ValueError(f"Invalid non-negative counter {name}={val!r}")

    fc_i, prop_i, fe_i = int(fold_calls), int(proposals), int(fold_errors)
    if expected_setup_status == "setup_error":
        if arch or fc_i != 0 or prop_i != 0 or fe_i != 0 or max_depth is not None or stop_reason != "error":
            raise ValueError("setup_error search return violates zero-counter/empty-archive contract")
        return

    if stop_reason == "already_matches":
        if len(arch) != 1 or fc_i != 0 or prop_i != 0 or fe_i != 0 or not _is_integral(max_depth) or int(max_depth) != 0:
            raise ValueError("already_matches search return violates seed-only contract")
        return

    fold_budget = int(expected_effective["FOLD_BUDGET"])
    prop_cap = int(expected_effective["PROPOSAL_CAP"])
    if not (0 <= fe_i <= fc_i <= fold_budget) or not (fc_i <= prop_i <= prop_cap):
        raise ValueError(f"Search budget invariant violated: fold_errors={fe_i}, fold_calls={fc_i}, proposals={prop_i}")
    if len(arch) != 1 + fc_i - fe_i:
        raise ValueError(f"Search archive invariant violated: len={len(arch)} vs 1+{fc_i}-{fe_i}")
    seqs = [e.get("sequence") for e in arch]
    if len(seqs) != len(set(seqs)):
        raise ValueError("Search archive contains duplicate sequences")
    expected_depth = max(int(e["edit_count"]) for e in arch)
    if not _is_integral(max_depth) or int(max_depth) != expected_depth:
        raise ValueError(f"Search max_depth mismatch: {max_depth!r} != {expected_depth}")


def _compute_run_id(key_fields: Mapping[str, Any]) -> str:
    return _canonical_hash(
        [
            key_fields["case_id"],
            key_fields["rna_id"],
            key_fields["split"],
            key_fields["target_kind"],
            key_fields["method"],
            int(key_fields["seed"]),
            key_fields["config_hash"],
            key_fields["model_version"],
            key_fields["cases_sha256"],
            key_fields["split_manifest_sha256"],
            key_fields["source_hash"],
        ]
    )


def _empty_candidate_slot() -> dict[str, Any]:
    return {
        "candidate_id": None,
        "sequence": None,
        "structure": None,
        "edit_count": None,
        "edits_json": None,
        "distance": None,
        "f1": None,
        "mfe": None,
        "recovery_pct": None,
        "legal": None,
        "dominated": None,
        "outcome": None,
    }


def _candidate_slot_from_enriched(cand: Mapping[str, Any] | None) -> dict[str, Any]:
    if cand is None:
        return _empty_candidate_slot()
    edits_1based = [
        {"position": int(ed["position"]) + 1, "from_base": ed["from_base"], "to_base": ed["to_base"]}
        for ed in cand["edits"]
    ]
    return {
        "candidate_id": str(cand["candidate_id"]),
        "sequence": str(cand["sequence"]),
        "structure": str(cand["structure"]),
        "edit_count": int(cand["edit_count"]),
        "edits_json": json.dumps(edits_1based, separators=(",", ":"), allow_nan=False),
        "distance": int(cand["distance"]),
        "f1": float(cand["f1"]),
        "mfe": float(cand["mfe"]),
        "recovery_pct": float(cand["recovery_pct"]) if cand["recovery_pct"] is not None else None,
        "legal": bool(cand["legal"]),
        "dominated": bool(cand["dominated"]),
        "outcome": str(cand["outcome"]),
    }


def execute_recovery_unit(
    task: Mapping[str, Any],
    *,
    folder: Callable[..., Any] | None = None,
    searcher: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute one (case, method) search + evaluation unit cleanly without refolding selected outputs."""
    search_fn = search if searcher is None else searcher
    case_item = task["case_item"]
    search_case = case_item["search_case"]
    method = task["method"]
    search_settings = task["search_settings"]
    eff = task["effective_settings"]
    core_hash = task["core_config_hash"]
    shared = task["shared_key_fields"]
    eff_seed = int(eff["SEED"])
    setup_status = search_case["setup_status"]

    run_key = {
        **shared,
        "case_id": case_item["case_id"],
        "rna_id": case_item["rna_id"],
        "method": method,
        "seed": eff_seed,
        "config_hash": core_hash,
    }
    run_id = _compute_run_id(run_key)
    key_with_ids = {**run_key, "run_id": run_id, "run_config_hash": task["run_config_hash"]}

    wall_start = time.perf_counter()
    lost_archive = False
    run_status = "normal"
    search_seconds: float | None = None
    fold_calls: int | None = None
    proposals: int | None = None
    fold_errors: int | None = None
    max_depth: int | None = None

    call_kwargs: dict[str, Any] = {"settings": search_settings, "seed": eff_seed}
    if folder is not None:
        call_kwargs["folder"] = folder

    try:
        run_res = search_fn(search_case, method, **call_kwargs)
    except BrokenProcessPool:
        raise
    except Exception as exc:
        if setup_status != "ok":
            raise
        lost_archive = True
        run_status = "terminal_error"
        err_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        fallback_run = {"archive": [], "setup_status": "ok", "stop_reason": "error", "error": err_detail}
        ev_start = time.perf_counter()
        ev = evaluate_candidates(search_case, fallback_run)
        eval_seconds = float(time.perf_counter() - ev_start)
    else:
        _audit_search_run_result(
            run_res,
            expected_method=method,
            expected_seed=eff_seed,
            expected_config_hash=core_hash,
            expected_effective=eff,
            expected_setup_status=setup_status,
        )
        fold_calls = int(run_res["fold_calls"])
        proposals = int(run_res["proposals"])
        fold_errors = int(run_res["fold_errors"])
        max_depth = int(run_res["max_depth"]) if run_res["max_depth"] is not None else None
        search_seconds = float(run_res["elapsed_search_s"])
        ev_start = time.perf_counter()
        ev = evaluate_candidates(search_case, run_res)
        eval_seconds = float(time.perf_counter() - ev_start)

    wall_seconds = float(time.perf_counter() - wall_start)
    seed_entry = search_case["seed_entry"]
    summary_row = {
        **key_with_ids,
        "max_edits": int(search_case["max_edits"]),
        "fold_budget": int(eff["FOLD_BUDGET"]),
        "length": int(case_item["length"]),
        "paired_in_mfe": bool(case_item["paired_in_mfe"]),
        "initiating_position": int(case_item["initiating_position"]),
        "setup_status": ev["setup_status"],
        "initial_distance": ev["initial_distance"],
        "initial_f1": float(seed_entry["f1"]) if seed_entry is not None else None,
        "initial_mfe": float(seed_entry["mfe"]) if seed_entry is not None else None,
        "fold_calls": fold_calls,
        "proposals": proposals,
        "fold_errors": fold_errors,
        "max_depth": max_depth,
        "search_seconds": search_seconds,
        "evaluation_seconds": eval_seconds,
        "wall_seconds": wall_seconds,
        "stop_reason": ev["stop_reason"],
        "error": ev["error"],
        "outcome": ev["outcome"],
        "recommendation_id": ev["recommendation_id"],
        "constraint_violations": ev["constraint_violations"],
        "lost_archive": bool(lost_archive),
        "run_status": run_status,
    }

    frontier_rows: list[dict[str, Any]] = []
    for k in range(MAX_EDITS + 1):
        frontier_rows.append(
            {
                **key_with_ids,
                "row_kind": "exact_cost",
                "budget": int(k),
                **_candidate_slot_from_enriched(ev["exact_cost"][k]),
            }
        )
    for b in range(1, MAX_EDITS + 1):
        frontier_rows.append(
            {
                **key_with_ids,
                "row_kind": "at_most",
                "budget": int(b),
                **_candidate_slot_from_enriched(ev["at_most"][b - 1]),
            }
        )
    return {"summary_row": summary_row, "frontier_rows": frontier_rows}


def _parallel_worker(task: dict[str, Any]) -> dict[str, Any]:
    return execute_recovery_unit(task)


def _typed_summary_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=RUN_SUMMARY_COLUMNS)
    for col in (
        "run_id",
        "case_id",
        "rna_id",
        "split",
        "target_kind",
        "method",
        "config_hash",
        "model_version",
        "cases_sha256",
        "split_manifest_sha256",
        "source_hash",
        "run_config_hash",
        "setup_status",
        "stop_reason",
        "error",
        "outcome",
        "recommendation_id",
        "run_status",
    ):
        df[col] = df[col].astype("string")
    for col in ("seed", "max_edits", "fold_budget", "length", "initiating_position"):
        df[col] = df[col].astype("int64")
    for col in ("paired_in_mfe", "lost_archive"):
        df[col] = df[col].astype("bool")
    for col in ("initial_distance", "fold_calls", "proposals", "fold_errors", "max_depth", "constraint_violations"):
        df[col] = df[col].astype("Int64")
    for col in ("initial_f1", "initial_mfe", "search_seconds", "evaluation_seconds", "wall_seconds"):
        df[col] = df[col].astype("Float64")
    return df


def _typed_frontier_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=FRONTIER_COLUMNS)
    for col in (
        "run_id",
        "case_id",
        "rna_id",
        "split",
        "target_kind",
        "method",
        "config_hash",
        "model_version",
        "cases_sha256",
        "split_manifest_sha256",
        "source_hash",
        "run_config_hash",
        "row_kind",
        "candidate_id",
        "sequence",
        "structure",
        "edits_json",
        "outcome",
    ):
        df[col] = df[col].astype("string")
    for col in ("seed", "budget"):
        df[col] = df[col].astype("int64")
    for col in ("edit_count", "distance"):
        df[col] = df[col].astype("Int64")
    for col in ("f1", "mfe", "recovery_pct"):
        df[col] = df[col].astype("Float64")
    for col in ("legal", "dominated"):
        df[col] = df[col].astype("boolean")
    return df


def _validate_candidate_against_case(
    slot_row: Mapping[str, Any],
    case_item: Mapping[str, Any],
    target_pairs: set[tuple[int, int]],
    d0: int,
) -> dict[str, Any]:
    cid = case_item["case_id"]
    search_case = case_item["search_case"]
    x0 = search_case["modified_sequence"]
    protected = search_case["protected"]

    cand_seq = slot_row["sequence"]
    cand_ss = slot_row["structure"]
    _validate_sequence(cand_seq)
    if len(cand_seq) != len(x0):
        raise ValueError(f"{cid}: saved candidate length mismatch")

    actual_edits = [
        {"position": i + 1, "from_base": a, "to_base": b}
        for i, (a, b) in enumerate(zip(x0, cand_seq))
        if a != b
    ]
    for ed in actual_edits:
        if (ed["position"] - 1) in protected:
            raise ValueError(f"{cid}: saved candidate violates protected position {ed['position']}")

    if not _is_integral(slot_row["edit_count"]) or int(slot_row["edit_count"]) != len(actual_edits):
        raise ValueError(f"{cid}: saved candidate edit_count disagrees with Hamming count")
    edit_count = int(slot_row["edit_count"])
    if edit_count > MAX_EDITS:
        raise ValueError(f"{cid}: saved candidate edit_count {edit_count} > {MAX_EDITS}")
    if slot_row["row_kind"] == "exact_cost" and edit_count != int(slot_row["budget"]):
        raise ValueError(f"{cid}: exact_cost candidate edit_count {edit_count} != budget {slot_row['budget']}")
    if slot_row["row_kind"] == "at_most" and edit_count > int(slot_row["budget"]):
        raise ValueError(f"{cid}: at_most candidate edit_count {edit_count} > budget {slot_row['budget']}")

    raw_ejs = slot_row["edits_json"]
    if not isinstance(raw_ejs, str):
        raise ValueError(f"{cid}: saved candidate missing edits_json")
    if json.loads(raw_ejs) != actual_edits:
        raise ValueError(f"{cid}: saved edits_json disagrees with sequence edits")

    pairs, mfe_val = _validate_fold_result(cand_seq, cand_ss, slot_row["mfe"])
    cmp_res = compare_pairs(target_pairs, pairs)
    if not _is_integral(slot_row["distance"]) or int(slot_row["distance"]) != cmp_res["distance"]:
        raise ValueError(f"{cid}: saved distance mismatch")
    dist_i = int(slot_row["distance"])
    if not _is_finite_real(slot_row["f1"]) or abs(float(slot_row["f1"]) - cmp_res["f1"]) > 1e-12:
        raise ValueError(f"{cid}: saved f1 mismatch")

    exp_rec = float(100.0 * (d0 - dist_i) / d0) if d0 > 0 else None
    saved_rec = _normalize_optional(slot_row["recovery_pct"])
    if exp_rec is None:
        if saved_rec is not None:
            raise ValueError(f"{cid}: expected null recovery_pct for D0=0")
    elif not _is_finite_real(saved_rec) or abs(float(saved_rec) - exp_rec) > 1e-12:
        raise ValueError(f"{cid}: saved recovery_pct mismatch")

    exp_outcome = (
        "already_matches"
        if d0 == 0
        else ("exact_match" if dist_i == 0 else ("partial_recovery" if dist_i < d0 else "no_improvement"))
    )
    if slot_row["outcome"] != exp_outcome:
        raise ValueError(f"{cid}: saved outcome {slot_row['outcome']!r} != {exp_outcome!r}")

    exp_id = hashlib.sha256(f"{cid}\0{cand_seq}".encode("utf-8")).hexdigest()
    if slot_row["candidate_id"] != exp_id:
        raise ValueError(f"{cid}: saved candidate_id mismatch")
    if slot_row["legal"] is not True:
        raise ValueError(f"{cid}: saved candidate legal flag must be True")
    if slot_row["dominated"] not in (True, False):
        raise ValueError(f"{cid}: saved candidate dominated flag invalid")

    return {
        "candidate_id": exp_id,
        "sequence": cand_seq,
        "structure": cand_ss,
        "edit_count": edit_count,
        "distance": dist_i,
        "f1": float(slot_row["f1"]),
        "mfe": mfe_val,
        "recovery_pct": exp_rec,
        "outcome": slot_row["outcome"],
    }


def validate_recovery_batch_data(
    summary_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    *,
    expected_batch_cases: list[dict[str, Any]],
    methods: list[str],
    run_cfg: Mapping[str, Any],
) -> None:
    """Independently verify schema, keys, invariants, candidate legality, and frontier rules for one batch."""
    if list(summary_df.columns) != RUN_SUMMARY_COLUMNS or list(frontier_df.columns) != FRONTIER_COLUMNS:
        raise ValueError("Saved batch Parquet schema columns mismatch expected order")

    case_by_id = {c["case_id"]: c for c in expected_batch_cases}
    eff = run_cfg["effective_settings"]
    expected_pairs = [(c["case_id"], m) for c in expected_batch_cases for m in methods]
    expected_run_ids = [
        _compute_run_id(
            {
                "case_id": cid,
                "rna_id": case_by_id[cid]["rna_id"],
                "split": run_cfg["split"],
                "target_kind": run_cfg["target_kind"],
                "method": m,
                "seed": int(eff["SEED"]),
                "config_hash": run_cfg["core_config_hash"],
                "model_version": run_cfg["viennarna_version"],
                "cases_sha256": run_cfg["cases_sha256"],
                "split_manifest_sha256": run_cfg["split_manifest_sha256"],
                "source_hash": run_cfg["source_hash"],
            }
        )
        for cid, m in expected_pairs
    ]
    if len(summary_df) != len(expected_run_ids) or summary_df["run_id"].tolist() != expected_run_ids:
        raise ValueError("Saved run_summary rows/run_id order mismatch expected batch schedule")
    if len(frontier_df) != 7 * len(expected_run_ids):
        raise ValueError(f"Saved frontier rows {len(frontier_df)} != {7 * len(expected_run_ids)}")

    grouped_f = {rid: grp for rid, grp in frontier_df.groupby("run_id", sort=False)}
    for _, srow_raw in summary_df.iterrows():
        srow = srow_raw.to_dict()
        rid = srow["run_id"]
        cid = srow["case_id"]
        case_item = case_by_id[cid]
        search_case = case_item["search_case"]
        if (
            srow["rna_id"] != case_item["rna_id"]
            or srow["split"] != run_cfg["split"]
            or srow["target_kind"] != run_cfg["target_kind"]
            or srow["config_hash"] != run_cfg["core_config_hash"]
            or srow["run_config_hash"] != run_cfg["run_config_hash"]
            or srow["model_version"] != run_cfg["viennarna_version"]
            or srow["cases_sha256"] != run_cfg["cases_sha256"]
            or srow["split_manifest_sha256"] != run_cfg["split_manifest_sha256"]
            or srow["source_hash"] != run_cfg["source_hash"]
        ):
            raise ValueError(f"Saved run_summary key fields mismatch for {rid}")

        f_grp = grouped_f.get(rid)
        if f_grp is None or len(f_grp) != 7:
            raise ValueError(f"Missing or incomplete 7-slot frontier rows for {rid}")
        slots = [(r["row_kind"], int(r["budget"])) for _, r in f_grp.iterrows()]
        expected_slots = [("exact_cost", k) for k in range(MAX_EDITS + 1)] + [("at_most", b) for b in range(1, MAX_EDITS + 1)]
        if slots != expected_slots:
            raise ValueError(f"Frontier slot ordering mismatch for {rid}: {slots}")

        f_records = [r.to_dict() for _, r in f_grp.iterrows()]
        for fr in f_records:
            for k in ("case_id", "rna_id", "split", "target_kind", "method", "config_hash", "run_config_hash", "cases_sha256", "split_manifest_sha256", "source_hash"):
                if fr[k] != srow[k]:
                    raise ValueError(f"Frontier/summary key mismatch on {k} for {rid}")

        if srow["setup_status"] == "setup_error":
            if (
                _normalize_optional(srow["initial_distance"]) is not None
                or _normalize_optional(srow["recommendation_id"]) is not None
                or _normalize_optional(srow["constraint_violations"]) is not None
                or srow["outcome"] != "error"
            ):
                raise ValueError(f"setup_error summary row has non-null recovery fields for {rid}")
            for fr in f_records:
                if any(_normalize_optional(fr[k]) is not None for k in ("candidate_id", "sequence", "structure", "edits_json", "edit_count", "distance", "f1", "mfe", "recovery_pct", "legal", "dominated", "outcome")):
                    raise ValueError(f"setup_error frontier row has non-null candidate field for {rid}")
            continue

        # setup_status == 'ok'
        seed_entry = search_case["seed_entry"]
        d0 = int(seed_entry["distance"])
        target_pairs = parse_pairs(search_case["target_structure"])
        if not _is_integral(srow["initial_distance"]) or int(srow["initial_distance"]) != d0:
            raise ValueError(f"Saved initial_distance mismatch for {rid}")
        if int(srow["constraint_violations"]) != 0:
            raise ValueError(f"Saved constraint_violations != 0 for {rid}")

        # Seed in exact_cost[0] must match validated case seed
        seen_cands: dict[str, dict[str, Any]] = {}
        at_most_ds: list[int] = []
        at_most_cids: list[str] = []
        for fr in f_records:
            cid_slot = _normalize_optional(fr["candidate_id"])
            if cid_slot is None:
                if fr["row_kind"] != "exact_cost" or int(fr["budget"]) == 0:
                    raise ValueError(f"Null candidate slot disallowed for {fr['row_kind']}[{fr['budget']}] on {rid}")
                if any(_normalize_optional(fr[k]) is not None for k in ("sequence", "structure", "edits_json", "edit_count", "distance", "f1", "mfe", "recovery_pct", "legal", "dominated", "outcome")):
                    raise ValueError(f"Missing exact_cost slot has non-null fields for {rid}")
                continue

            norm_c = _validate_candidate_against_case(
                {k: _normalize_optional(v) for k, v in fr.items()}, case_item, target_pairs, d0
            )
            if cid_slot in seen_cands and seen_cands[cid_slot] != norm_c:
                raise ValueError(f"Inconsistent repeated candidate {cid_slot} across frontier slots for {rid}")
            seen_cands[cid_slot] = norm_c

            if fr["row_kind"] == "exact_cost" and int(fr["budget"]) == 0:
                if norm_c["sequence"] != seed_entry["sequence"] or norm_c["structure"] != seed_entry["structure"]:
                    raise ValueError(f"exact_cost[0] is not case seed for {rid}")
            if fr["row_kind"] == "at_most":
                if norm_c["distance"] > d0 or (norm_c["distance"] == d0 and norm_c["sequence"] != seed_entry["sequence"]):
                    raise ValueError(f"Strict seed fallback violated in at_most[{fr['budget']}] for {rid}")
                at_most_ds.append(norm_c["distance"])
                at_most_cids.append(norm_c["candidate_id"])

        if len(at_most_ds) != MAX_EDITS or any(at_most_ds[i] < at_most_ds[i + 1] for i in range(len(at_most_ds) - 1)):
            raise ValueError(f"Non-increasing at_most distance violated for {rid}: {at_most_ds}")
        if srow["recommendation_id"] != at_most_cids[-1]:
            raise ValueError(f"recommendation_id mismatch vs at_most[{MAX_EDITS}] for {rid}")
        last_at_most = [r for r in f_records if r["row_kind"] == "at_most" and int(r["budget"]) == MAX_EDITS][0]
        if srow["outcome"] != last_at_most["outcome"]:
            raise ValueError(f"summary outcome {srow['outcome']!r} != frontier recommendation outcome for {rid}")


def validate_completed_batch_dir(
    batch_dir: Path,
    *,
    batch_index: int,
    expected_batch_cases: list[dict[str, Any]],
    methods: list[str],
    run_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate completion.json, hashes, no stale temps, and full Parquet contents for one batch."""
    expected_files = {"completion.json", "run_summary.parquet", "frontier.parquet"}
    actual_files = {p.name for p in batch_dir.iterdir()} if batch_dir.is_dir() else set()
    if actual_files != expected_files:
        raise ValueError(f"Batch {batch_index} unexpected/missing files at {batch_dir}: {sorted(actual_files)}")

    meta_path = batch_dir / "completion.json"
    summary_path = batch_dir / "run_summary.parquet"
    frontier_path = batch_dir / "frontier.parquet"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or (COMPLETION_META_KEYS - set(meta.keys())):
        raise ValueError(f"Batch {batch_index} completion.json missing keys at {meta_path}")
    if (
        meta.get("schema_version") != RECOVERY_SCHEMA_VERSION
        or meta.get("run_config_hash") != run_cfg["run_config_hash"]
        or meta.get("core_config_hash") != run_cfg["core_config_hash"]
        or meta.get("source_hash") != run_cfg["source_hash"]
        or meta.get("schedule_hash") != run_cfg["schedule_hash"]
        or not _is_integral(meta.get("batch_index"))
        or int(meta["batch_index"]) != batch_index
    ):
        raise ValueError(f"Batch {batch_index} completion.json identity mismatch at {meta_path}")

    exp_cids = [c["case_id"] for c in expected_batch_cases]
    if meta.get("case_ids") != exp_cids or meta.get("n_cases") != len(exp_cids) or meta.get("n_runs") != len(exp_cids) * len(methods):
        raise ValueError(f"Batch {batch_index} case_ids/count mismatch at {meta_path}")
    if _sha256_file(summary_path) != meta.get("run_summary_sha256") or _sha256_file(frontier_path) != meta.get("frontier_sha256"):
        raise ValueError(f"Batch {batch_index} Parquet SHA-256 mismatch at {batch_dir}")

    s_df = pd.read_parquet(summary_path)
    f_df = pd.read_parquet(frontier_path)
    if meta.get("run_ids") != s_df["run_id"].tolist():
        raise ValueError(f"Batch {batch_index} run_ids order mismatch at {meta_path}")
    validate_recovery_batch_data(
        s_df,
        f_df,
        expected_batch_cases=expected_batch_cases,
        methods=methods,
        run_cfg=run_cfg,
    )
    return meta


def _build_recovery_run_config(
    *,
    split: str,
    target_kind: str,
    methods: list[str],
    sched: Mapping[str, Any],
    batch_size: int,
    workers: int,
    core_hash: str,
    eff_settings: Mapping[str, Any],
    out_dir: Path,
    command_str: str,
) -> dict[str, Any]:
    src_hashes = _current_source_hashes()
    identity = {
        "schema_version": RECOVERY_SCHEMA_VERSION,
        "task": "recovery",
        "guide_version": GUIDE_VERSION,
        "split": split,
        "target_kind": target_kind,
        "methods": list(methods),
        "cases_sha256": sched["cases_sha256"],
        "split_manifest_sha256": sched["split_manifest_sha256"],
        "schedule_hash": sched["schedule_hash"],
        "n_scheduled_cases": len(sched["cases"]),
        "n_scheduled_runs": len(sched["cases"]) * len(methods),
        "batch_size": int(batch_size),
        "workers": int(workers),
        "core_config_hash": core_hash,
        "effective_settings": dict(eff_settings),
        "model_settings": _model_settings(),
        "python_version": platform.python_version(),
        "viennarna_version": RNA.__version__,
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
            "scipy": __import__("scipy").__version__,
        },
        "source_hashes": src_hashes,
        "source_hash": _canonical_hash(src_hashes),
        "producer": _git_producer_info(),
    }
    return {
        **identity,
        "run_config_hash": _canonical_hash(identity),
        "operational": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "cpu_count_available": os.cpu_count(),
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "output_dir": str(out_dir),
            "command": command_str,
        },
    }


def _validate_existing_run_config(existing_path: Path, expected_cfg: Mapping[str, Any]) -> None:
    existing = json.loads(existing_path.read_text(encoding="utf-8"))
    if not isinstance(existing, dict) or existing.get("run_config_hash") != expected_cfg["run_config_hash"]:
        raise ValueError(
            f"Existing recovery run_config.json at {existing_path} does not match current inputs/config/sources; "
            "use a separate --out directory."
        )
    for k in RUN_CONFIG_IDENTITY_KEYS:
        if existing.get(k) != expected_cfg[k]:
            raise ValueError(f"Existing run_config.json mismatch on {k!r} at {existing_path}")


def _cleanup_uncommitted_batch(batch_dir: Path, batch_idx: int) -> dict[str, Any]:
    allowed_partial = {
        "run_summary.parquet",
        "frontier.parquet",
        ".run_summary.parquet.tmp",
        ".frontier.parquet.tmp",
        ".completion.json.tmp",
    }
    present = {p.name for p in batch_dir.iterdir()}
    unexpected = present - allowed_partial
    if unexpected:
        raise ValueError(f"Unexpected file(s) inside uncommitted batch_{batch_idx:04d}: {sorted(unexpected)}")
    removed: list[str] = []
    for p in sorted(batch_dir.iterdir()):
        p.unlink()
        removed.append(p.name)
    return {"batch_index": batch_idx, "removed_partial_files": removed}


def run_recovery(
    cases_path: Path,
    out_dir: Path,
    *,
    split: str = "development",
    method: str = "all",
    target_kind: str = "mfe_reference",
    config_path: Path | None = None,
    split_manifest_path: Path | None = None,
    workers: int = 1,
    batch_size: int = 25,
    batch_index: int | None = None,
    resume: bool = False,
    folder: Callable[..., Any] | None = None,
    searcher: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run resumable offline recovery search and evaluation in sorted case batches."""
    if split != "development":
        raise ValueError(f"Unsupported split {split!r}; only 'development' recovery execution is approved in this task")
    if target_kind != "mfe_reference":
        raise ValueError(f"Unsupported target_kind {target_kind!r}; only 'mfe_reference' is approved in this task")
    if not _is_integral(workers) or int(workers) < 1:
        raise ValueError(f"workers must be a positive integer, got {workers!r}")
    if not _is_integral(batch_size) or int(batch_size) < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if batch_index is not None and (not _is_integral(batch_index) or int(batch_index) < 0):
        raise ValueError(f"batch_index must be a non-negative integer, got {batch_index!r}")
    workers_i = int(workers)
    batch_size_i = int(batch_size)
    if workers_i > 1 and (folder is not None or searcher is not None):
        raise ValueError("Custom folder/searcher injection is permitted only with workers=1")

    _validate_out_dir_safe(out_dir)
    methods = _resolve_methods(method)
    search_settings, eff_settings, core_hash, _ = _validate_recovery_config(
        config_path, split=split, target_kind=target_kind
    )
    resolved_manifest = cases_path.parent / "split_manifest.csv" if split_manifest_path is None else split_manifest_path
    sched = load_and_adapt_development_cases(
        cases_path, resolved_manifest, split=split, target_kind=target_kind
    )

    cases = sched["cases"]
    n_batches = math.ceil(len(cases) / batch_size_i)
    if batch_index is not None and int(batch_index) >= n_batches:
        raise ValueError(f"batch_index {int(batch_index)} out of range [0, {n_batches - 1}]")

    run_cfg = _build_recovery_run_config(
        split=split,
        target_kind=target_kind,
        methods=methods,
        sched=sched,
        batch_size=batch_size_i,
        workers=workers_i,
        core_hash=core_hash,
        eff_settings=eff_settings,
        out_dir=out_dir,
        command_str=" ".join(sys.argv),
    )

    run_config_path = out_dir / "run_config.json"
    batches_dir = out_dir / "batches"
    if run_config_path.exists():
        _validate_existing_run_config(run_config_path, run_cfg)
        if not resume and batches_dir.exists() and any(batches_dir.iterdir()):
            raise ValueError(f"Existing batches in {batches_dir} without --resume")
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError(f"Non-empty --out {out_dir} lacks matching run_config.json; refusing to overwrite")

    expected_batch_names = {f"batch_{idx:04d}": idx for idx in range(n_batches)}
    completed_elsewhere = 0
    if batches_dir.exists():
        for child in sorted(batches_dir.iterdir()):
            if not child.is_dir() or child.name not in expected_batch_names:
                raise ValueError(f"Unexpected entry in {batches_dir}: {child.name}")
            if not resume:
                raise ValueError(f"Existing batch {child.name} found without --resume")
            c_idx = expected_batch_names[child.name]
            c_cases = cases[c_idx * batch_size_i : (c_idx + 1) * batch_size_i]
            if (child / "completion.json").exists():
                validate_completed_batch_dir(
                    child, batch_index=c_idx, expected_batch_cases=c_cases, methods=methods, run_cfg=run_cfg
                )
                completed_elsewhere += 1

    # Safe to create directories / write run_config only after all validation passes
    out_dir.mkdir(parents=True, exist_ok=True)
    batches_dir.mkdir(parents=True, exist_ok=True)
    if not run_config_path.exists():
        _atomic_write_text(json.dumps(run_cfg, indent=2, allow_nan=False), run_config_path)

    target_batches = [int(batch_index)] if batch_index is not None else list(range(n_batches))
    shared_key_fields = {
        "split": split,
        "target_kind": target_kind,
        "model_version": RNA.__version__,
        "cases_sha256": sched["cases_sha256"],
        "split_manifest_sha256": sched["split_manifest_sha256"],
        "source_hash": run_cfg["source_hash"],
    }

    completed_batches = 0
    skipped_batches = 0
    recovered_incomplete: list[dict[str, Any]] = []
    outcome_counts: Counter[str] = Counter()
    stop_counts: Counter[str] = Counter()
    run_status_counts: Counter[str] = Counter()
    total_written_runs = 0
    start_total = time.perf_counter()

    pool = ProcessPoolExecutor(max_workers=workers_i) if workers_i > 1 else None
    try:
        for b_idx in target_batches:
            b_cases = cases[b_idx * batch_size_i : (b_idx + 1) * batch_size_i]
            b_dir = batches_dir / f"batch_{b_idx:04d}"
            meta_path = b_dir / "completion.json"
            if resume and meta_path.exists():
                skipped_batches += 1
                continue
            if b_dir.exists() and any(b_dir.iterdir()):
                if not resume:
                    raise ValueError(f"Batch directory {b_dir} exists without --resume")
                recovered_incomplete.append(_cleanup_uncommitted_batch(b_dir, b_idx))
            b_dir.mkdir(parents=True, exist_ok=True)

            b_start = time.perf_counter()
            tasks = [
                {
                    "case_item": c_item,
                    "method": m,
                    "search_settings": search_settings,
                    "effective_settings": eff_settings,
                    "core_config_hash": core_hash,
                    "run_config_hash": run_cfg["run_config_hash"],
                    "shared_key_fields": shared_key_fields,
                }
                for c_item in b_cases
                for m in methods
            ]

            if pool is not None:
                unit_results = list(pool.map(_parallel_worker, tasks))
            else:
                unit_results = [execute_recovery_unit(t, folder=folder, searcher=searcher) for t in tasks]

            summary_rows = [u["summary_row"] for u in unit_results]
            frontier_rows = [r for u in unit_results for r in u["frontier_rows"]]
            s_df = _typed_summary_df(summary_rows)
            f_df = _typed_frontier_df(frontier_rows)
            validate_recovery_batch_data(s_df, f_df, expected_batch_cases=b_cases, methods=methods, run_cfg=run_cfg)

            sum_path = b_dir / "run_summary.parquet"
            fr_path = b_dir / "frontier.parquet"
            tmp_sum = sum_path.with_name(f".{sum_path.name}.tmp")
            tmp_fr = fr_path.with_name(f".{fr_path.name}.tmp")
            s_df.to_parquet(tmp_sum, index=False)
            f_df.to_parquet(tmp_fr, index=False)
            validate_recovery_batch_data(
                pd.read_parquet(tmp_sum),
                pd.read_parquet(tmp_fr),
                expected_batch_cases=b_cases,
                methods=methods,
                run_cfg=run_cfg,
            )
            os.replace(tmp_sum, sum_path)
            os.replace(tmp_fr, fr_path)

            b_elapsed = float(time.perf_counter() - b_start)
            b_status_counts = {
                "outcome": dict(Counter(s_df["outcome"].tolist())),
                "stop_reason": dict(Counter(s_df["stop_reason"].tolist())),
                "run_status": dict(Counter(s_df["run_status"].tolist())),
            }
            comp_doc = {
                "schema_version": RECOVERY_SCHEMA_VERSION,
                "run_config_hash": run_cfg["run_config_hash"],
                "core_config_hash": core_hash,
                "source_hash": run_cfg["source_hash"],
                "schedule_hash": sched["schedule_hash"],
                "batch_index": int(b_idx),
                "case_ids": [c["case_id"] for c in b_cases],
                "run_ids": s_df["run_id"].tolist(),
                "n_cases": int(len(b_cases)),
                "n_runs": int(len(s_df)),
                "status_counts": b_status_counts,
                "run_summary_sha256": _sha256_file(sum_path),
                "frontier_sha256": _sha256_file(fr_path),
                "elapsed_seconds": b_elapsed,
            }
            _atomic_write_text(json.dumps(comp_doc, indent=2, allow_nan=False), meta_path)

            completed_batches += 1
            total_written_runs += len(s_df)
            outcome_counts.update(s_df["outcome"].tolist())
            stop_counts.update(s_df["stop_reason"].tolist())
            run_status_counts.update(s_df["run_status"].tolist())
    finally:
        if pool is not None:
            pool.shutdown()

    completed_total = 0
    for idx in range(n_batches):
        if (batches_dir / f"batch_{idx:04d}" / "completion.json").is_file():
            completed_total += 1
    all_complete = completed_total == n_batches

    union_verified = False
    if all_complete:
        all_run_ids: list[str] = []
        for idx in range(n_batches):
            b_cases = cases[idx * batch_size_i : (idx + 1) * batch_size_i]
            m = validate_completed_batch_dir(
                batches_dir / f"batch_{idx:04d}",
                batch_index=idx,
                expected_batch_cases=b_cases,
                methods=methods,
                run_cfg=run_cfg,
            )
            all_run_ids.extend(m["run_ids"])
        if len(all_run_ids) != len(set(all_run_ids)) or len(all_run_ids) != len(cases) * len(methods):
            raise ValueError("Final completed batch union key check failed")
        union_verified = True

    return {
        "out_dir": str(out_dir),
        "run_config_path": str(run_config_path),
        "run_config_hash": run_cfg["run_config_hash"],
        "core_config_hash": core_hash,
        "schedule_hash": sched["schedule_hash"],
        "split": split,
        "target_kind": target_kind,
        "methods": methods,
        "n_dev_rnas": sched["n_dev_rnas"],
        "n_scheduled_cases": len(cases),
        "n_scheduled_runs": len(cases) * len(methods),
        "n_batches": n_batches,
        "completed_batches": completed_batches,
        "skipped_batches": skipped_batches,
        "pending_batches": n_batches - completed_total,
        "all_batches_complete": all_complete,
        "union_keys_verified": union_verified,
        "recovered_incomplete_batches": recovered_incomplete,
        "written_runs": total_written_runs,
        "status_counts": {
            "outcome": dict(outcome_counts),
            "stop_reason": dict(stop_counts),
            "run_status": dict(run_status_counts),
        },
        "elapsed_seconds": float(time.perf_counter() - start_total),
    }
