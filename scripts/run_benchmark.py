"""Run RiboMend reference folding profile, case setup, and sensitivity scan tasks."""

import os

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env_var, "1")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import numbers
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import tracemalloc
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import RNA

from scripts.recovery_benchmark import run_recovery
from src.config import CASE_SEED, SPLIT_SEED, get_config, hash_config
from src.dataset_processing import compute_numeric_summary
from src.mutation_analysis import (
    MUTATION_SCAN_COLUMNS,
    RECOVERY_CASE_COLUMNS,
    _FoldFailure,
    _fold_checked,
    _is_finite_real,
    _is_integral,
    _is_integral_real,
    _normalize_optional,
    _validate_fold_result,
    assign_cohort_split,
    build_case_schedule,
    build_cases,
    length_bin_label,
    scan_mutations,
    validate_and_join_profiles,
    validate_scan_rows,
    validate_split_manifest,
)
from src.structure_analysis import (
    _validate_sequence,
    compare_pairs,
    fold_mfe,
    make_model,
    parse_pairs,
    target_compatible,
)

PROFILE_COLUMNS = [
    "rna_id",
    "reference_mfe_structure",
    "reference_mfe_energy",
    "annotated_distance",
    "annotated_f1",
    "fold_status",
    "error",
]

NAVY = "#1B365D"
TEAL = "#008080"
GUIDE_VERSION = "V2.0"
SENSITIVITY_SOURCE_FILES = (
    "src/config.py",
    "src/structure_analysis.py",
    "src/mutation_analysis.py",
    "scripts/run_benchmark.py",
)
SENSITIVITY_SCIENTIFIC_KEYS = ("PRIMARY_RANGE", "VALID_BASES", "VALID_PAIRS", "TEMPERATURE", "DANGLES")
CASE_SCIENTIFIC_KEYS = SENSITIVITY_SCIENTIFIC_KEYS + ("SPLIT_SEED", "CASE_SEED")
SENSITIVITY_IDENTITY_KEYS = frozenset(
    {
        "task",
        "guide_version",
        "input_dataset_sha256",
        "reference_profile_sha256",
        "split_manifest_sha256",
        "recovery_cases_sha256",
        "schedule_hash",
        "n_scheduled_rnas",
        "total_expected_rows",
        "batch_size",
        "scan_schema",
        "python_version",
        "viennarna_version",
        "packages",
        "config",
        "model_settings",
        "source_hashes",
    }
)
BATCH_META_KEYS = frozenset(
    {
        "config_hash",
        "batch_index",
        "rna_ids",
        "n_rnas",
        "n_rows",
        "n_success",
        "n_error",
        "n_disruptive",
        "parquet_sha256",
        "elapsed_seconds",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def get_model_settings() -> dict[str, Any]:
    """Read effective ViennaRNA model settings from make_model()."""
    md = make_model()
    return {
        "temperature": float(md.temperature),
        "dangles": int(md.dangles),
        "circ": int(md.circ),
        "noGU": int(md.noGU),
        "noLP": int(md.noLP),
        "salt": float(md.salt) if hasattr(md, "salt") else None,
    }


def _current_sensitivity_source_hashes() -> dict[str, str]:
    return {p: _sha256_file(Path(p)) for p in SENSITIVITY_SOURCE_FILES if Path(p).is_file()}


def _is_valid_integral_length(value: Any, expected_len: int) -> bool:
    if not _is_integral_real(value):
        return False
    val_int = int(value) if isinstance(value, numbers.Integral) else int(float(value))
    return val_int == expected_len


def _validate_curated_input(df: pd.DataFrame) -> None:
    required = {"rna_id", "sequence", "annotated_structure"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Input dataset is empty")

    for rna_id in df["rna_id"]:
        if not isinstance(rna_id, str) or not rna_id.strip():
            raise ValueError("Invalid blank or null rna_id")
    if not df["rna_id"].is_unique:
        raise ValueError("Duplicate rna_id values in input dataset")

    for rna_id, seq in zip(df["rna_id"], df["sequence"]):
        try:
            _validate_sequence(seq)
        except ValueError as exc:
            raise ValueError(f"Invalid sequence for {rna_id}: {exc}") from exc
    if not df["sequence"].is_unique:
        raise ValueError("Duplicate sequences in input dataset")

    for rna_id, seq, ss in zip(df["rna_id"], df["sequence"], df["annotated_structure"]):
        if not isinstance(ss, str) or len(ss) != len(seq):
            raise ValueError(f"Annotated structure length mismatch for {rna_id}")
        pairs = parse_pairs(ss)
        if not pairs:
            raise ValueError(f"All-dot annotated structure (no pairs) for {rna_id}")
        if any((j - i) <= 3 for i, j in pairs):
            raise ValueError(f"Annotated pair span <= 3 for {rna_id}")
        if not target_compatible(seq, ss):
            raise ValueError(f"Incompatible annotated base pair for {rna_id}")

    if "structural_annotation" in df.columns:
        for rna_id, seq, sa in zip(df["rna_id"], df["sequence"], df["structural_annotation"]):
            if not isinstance(sa, str) or len(sa) != len(seq):
                raise ValueError(f"structural_annotation length mismatch for {rna_id}")

    if "functional_annotation" in df.columns:
        for rna_id, seq, fa in zip(df["rna_id"], df["sequence"], df["functional_annotation"]):
            fa_norm = _normalize_optional(fa)
            if fa_norm is not None:
                if not isinstance(fa_norm, str) or len(fa_norm) != len(seq):
                    raise ValueError(f"functional_annotation length mismatch for {rna_id}")

    if "length" in df.columns:
        for rna_id, seq, val in zip(df["rna_id"], df["sequence"], df["length"]):
            if not _is_valid_integral_length(val, len(seq)):
                raise ValueError(f"length column invalid or mismatch for {rna_id}: {val!r}")


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def _atomic_write_text(text: str, target: Path) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, target)


def _plot_reference_agreement(norm_distances: pd.Series, f1_values: pd.Series, out_path: Path) -> None:
    n_ok = len(f1_values)
    fig, (ax_dist, ax_f1) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    for ax in (ax_dist, ax_f1):
        ax.set_facecolor("white")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#E2E8F0", linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)

    max_d = float(norm_distances.max()) if n_ok else 1.0
    dist_bins = np.linspace(0.0, max(max_d, 0.05), 21)
    ax_dist.hist(norm_distances, bins=dist_bins, color=NAVY, edgecolor="white", linewidth=0.8)
    med_d = float(norm_distances.median())
    ax_dist.axvline(med_d, color=TEAL, linestyle="--", linewidth=1.8, label=f"Median: {med_d:.3f}")
    ax_dist.set_xlabel("Normalized base-pair distance (D/L)", fontsize=11, fontweight="bold")
    ax_dist.set_ylabel("RNA count", fontsize=11, fontweight="bold")
    ax_dist.set_title(f"Normalized Distance (n = {n_ok:,})", fontsize=12, fontweight="bold", color=NAVY)
    ax_dist.legend(frameon=False, fontsize=10)

    f1_bins = np.linspace(0.0, 1.0, 21)
    ax_f1.hist(f1_values, bins=f1_bins, color=TEAL, edgecolor="white", linewidth=0.8)
    med_f1 = float(f1_values.median())
    ax_f1.axvline(med_f1, color=NAVY, linestyle="--", linewidth=1.8, label=f"Median: {med_f1:.3f}")
    ax_f1.set_xlim(0.0, 1.0)
    ax_f1.set_xlabel("Annotated F1", fontsize=11, fontweight="bold")
    ax_f1.set_ylabel("RNA count", fontsize=11, fontweight="bold")
    ax_f1.set_title(f"Annotated F1 (n = {n_ok:,})", fontsize=12, fontweight="bold", color=NAVY)
    ax_f1.legend(frameon=False, fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def run_profile(data_path: Path, out_dir: Path, report_dir: Path, folder=None) -> dict:
    """Fold every curated RNA sequentially, compare with annotation, and save outputs."""
    if folder is None:
        folder = fold_mfe
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")

    dataset_sha256 = _sha256_file(data_path)
    curated_df = pd.read_parquet(data_path)
    _validate_curated_input(curated_df)
    curated_df = curated_df.reset_index(drop=True)

    rows = []
    failure_reasons: Counter[str] = Counter()
    start_t = time.perf_counter()

    for rna_id, seq, ann_ss in zip(curated_df["rna_id"], curated_df["sequence"], curated_df["annotated_structure"]):
        ann_pairs = parse_pairs(ann_ss)
        try:
            pred_ss, pred_pairs, pred_mfe = _fold_checked(seq, folder)
        except _FoldFailure as exc:
            err_msg = str(exc) or type(exc).__name__
            failure_reasons[err_msg] += 1
            rows.append(
                {
                    "rna_id": rna_id,
                    "reference_mfe_structure": None,
                    "reference_mfe_energy": None,
                    "annotated_distance": None,
                    "annotated_f1": None,
                    "fold_status": "error",
                    "error": err_msg,
                }
            )
            continue

        cmp_res = compare_pairs(ann_pairs, pred_pairs)
        rows.append(
            {
                "rna_id": rna_id,
                "reference_mfe_structure": pred_ss,
                "reference_mfe_energy": pred_mfe,
                "annotated_distance": int(cmp_res["distance"]),
                "annotated_f1": float(cmp_res["f1"]),
                "fold_status": "ok",
                "error": None,
            }
        )

    runtime_seconds = time.perf_counter() - start_t
    profile_df = pd.DataFrame(rows, columns=PROFILE_COLUMNS)
    for col in ("rna_id", "reference_mfe_structure", "fold_status", "error"):
        profile_df[col] = profile_df[col].astype("string")
    profile_df["annotated_distance"] = profile_df["annotated_distance"].astype("Int64")
    profile_df["reference_mfe_energy"] = profile_df["reference_mfe_energy"].astype("float64")
    profile_df["annotated_f1"] = profile_df["annotated_f1"].astype("float64")

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    profile_path = out_dir / "reference_folds.parquet"
    _atomic_write_parquet(profile_df, profile_path)

    saved_df = pd.read_parquet(profile_path)
    ok_df = saved_df[saved_df["fold_status"] == "ok"]
    n_scheduled = int(len(saved_df))
    n_ok = int(len(ok_df))
    n_error = n_scheduled - n_ok
    model_settings = get_model_settings()

    summary_path = report_dir / "reference_fold_summary.json"
    figure_path = report_dir / "reference_agreement.png"

    if n_ok == 0:
        if figure_path.exists():
            figure_path.unlink()
        summary = {
            "input_dataset_sha256": dataset_sha256,
            "viennarna_version": RNA.__version__,
            "model_settings": model_settings,
            "n_scheduled": n_scheduled,
            "n_ok": 0,
            "n_error": n_error,
            "n_all_dot_mfe": 0,
            "n_paired_mfe": 0,
            "n_exact_annotation_match": 0,
            "exact_annotation_match_pct": None,
            "annotated_distance": compute_numeric_summary([]),
            "normalized_distance": compute_numeric_summary([]),
            "annotated_f1": compute_numeric_summary([]),
            "reference_mfe_energy": compute_numeric_summary([]),
            "runtime_seconds": float(runtime_seconds),
            "failure_reasons": dict(failure_reasons),
        }
        _atomic_write_text(json.dumps(summary, indent=2, allow_nan=False), summary_path)
        raise RuntimeError("Every reference fold failed; saved failure records and summary")

    lengths_by_id = dict(zip(curated_df["rna_id"], curated_df["sequence"].str.len().astype(float)))
    ok_lengths = ok_df["rna_id"].map(lengths_by_id)
    norm_dist = ok_df["annotated_distance"].astype(float) / ok_lengths

    n_all_dot = int(ok_df["reference_mfe_structure"].str.contains(r"^\.+$", regex=True).sum())
    n_paired = n_ok - n_all_dot
    n_exact = int((ok_df["annotated_distance"] == 0).sum())

    summary = {
        "input_dataset_sha256": dataset_sha256,
        "viennarna_version": RNA.__version__,
        "model_settings": model_settings,
        "n_scheduled": n_scheduled,
        "n_ok": n_ok,
        "n_error": n_error,
        "n_all_dot_mfe": n_all_dot,
        "n_paired_mfe": n_paired,
        "n_exact_annotation_match": n_exact,
        "exact_annotation_match_pct": float(100.0 * n_exact / n_ok),
        "annotated_distance": compute_numeric_summary(ok_df["annotated_distance"]),
        "normalized_distance": compute_numeric_summary(norm_dist),
        "annotated_f1": compute_numeric_summary(ok_df["annotated_f1"]),
        "reference_mfe_energy": compute_numeric_summary(ok_df["reference_mfe_energy"]),
        "runtime_seconds": float(runtime_seconds),
        "failure_reasons": dict(failure_reasons),
    }

    _atomic_write_text(json.dumps(summary, indent=2, allow_nan=False), summary_path)
    _plot_reference_agreement(norm_dist, ok_df["annotated_f1"], figure_path)

    return {
        "profile_path": str(profile_path),
        "summary_path": str(summary_path),
        "figure_path": str(figure_path),
        "summary": summary,
    }


def _case_setup_config(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    source = cfg if cfg is not None else get_config()
    return {k: source.get(k) for k in CASE_SCIENTIFIC_KEYS}


def _compute_case_provenance_hash(
    *,
    guide_version: str,
    viennarna_version: str,
    curated_sha256: str,
    profile_sha256: str,
    manifest_sha256: str,
    cases_sha256: str,
    schedule_hash: str,
    split_seed: int,
    case_seed: int,
    model_settings: dict[str, Any],
    case_config: dict[str, Any],
) -> str:
    return _canonical_hash(
        {
            "guide_version": guide_version,
            "viennarna_version": viennarna_version,
            "input_dataset_sha256": curated_sha256,
            "reference_profile_sha256": profile_sha256,
            "split_manifest_sha256": manifest_sha256,
            "recovery_cases_sha256": cases_sha256,
            "schedule_hash": schedule_hash,
            "split_seed": split_seed,
            "case_seed": case_seed,
            "model_settings": model_settings,
            "case_config": case_config,
        }
    )


def _git_head_or_none() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _git_parent_or_none(commit_sha: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", f"{commit_sha}^"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _git_blob_sha256(commit_sha: str, rel_path: str) -> str:
    try:
        subprocess.run(
            ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        blob = subprocess.check_output(["git", "cat-file", "blob", f"{commit_sha}:{rel_path}"])
    except Exception as exc:
        raise ValueError(f"Failed to verify historical Git blob {commit_sha}:{rel_path}: {exc}") from exc
    return hashlib.sha256(blob).hexdigest()


def _verify_legacy_case_provenance(
    cfg_path: Path,
    *,
    curated_sha256: str,
    profile_sha256: str,
    manifest_sha256: str,
    cases_sha256: str,
    schedule_hash: str,
    current_model_settings: dict[str, Any],
    current_case_config: dict[str, Any],
) -> dict[str, Any]:
    """Verify legacy private case_setup/run_config.json and commit_validation.json provenance."""
    if not cfg_path.is_file():
        raise ValueError(f"Missing legacy case provenance config: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "run_config_sha256" not in cfg:
        raise ValueError(f"Invalid legacy case provenance config (missing run_config_sha256): {cfg_path}")

    canonical_sha = _canonical_hash({k: v for k, v in cfg.items() if k != "run_config_sha256"})
    if cfg.get("run_config_sha256") != canonical_sha:
        raise ValueError(f"Legacy case provenance canonical SHA-256 mismatch in {cfg_path}")

    commit_val_path = cfg_path.parent / "commit_validation.json"
    if not commit_val_path.is_file():
        raise ValueError(f"Missing legacy commit_validation.json next to {cfg_path}")
    commit_val = json.loads(commit_val_path.read_text(encoding="utf-8"))
    if commit_val.get("run_config_sha256") != canonical_sha:
        raise ValueError(f"Legacy commit_validation.json run_config_sha256 mismatch at {commit_val_path}")

    commit_sha = commit_val.get("commit_sha")
    if not isinstance(commit_sha, str) or not commit_sha.strip():
        raise ValueError(f"Legacy commit_validation.json missing commit_sha at {commit_val_path}")

    src_hashes = cfg.get("source_hashes")
    if not isinstance(src_hashes, dict) or set(SENSITIVITY_SOURCE_FILES[:3]) - set(src_hashes.keys()):
        raise ValueError(f"Legacy case config missing source_hashes in {cfg_path}")
    for rel_path, expected_hash in src_hashes.items():
        if _git_blob_sha256(commit_sha, rel_path) != expected_hash:
            raise ValueError(f"Legacy case source blob mismatch for {rel_path} at commit {commit_sha}")

    if (
        cfg.get("guide_version") != GUIDE_VERSION
        or cfg.get("viennarna_version") != RNA.__version__
        or cfg.get("model_settings") != current_model_settings
        or not isinstance(cfg.get("config"), dict)
        or _case_setup_config(cfg["config"]) != current_case_config
        or cfg.get("config_hash") != hash_config(cfg["config"])
        or cfg.get("input_dataset_sha256") != curated_sha256
        or cfg.get("reference_profile_sha256") != profile_sha256
        or cfg.get("split_manifest_sha256") != manifest_sha256
        or cfg.get("recovery_cases_sha256") != cases_sha256
        or cfg.get("schedule_hash") != schedule_hash
    ):
        raise ValueError(
            f"Legacy case provenance at {cfg_path} does not match current settings or case artifacts; "
            "use a separate --out / --report-dir directory."
        )

    return {
        "mode": "legacy_case_config",
        "case_config_path": str(cfg_path),
        "commit_validation_path": str(commit_val_path),
        "producer_commit": commit_sha,
        "run_config_sha256": canonical_sha,
        "config_hash": cfg["config_hash"],
    }


def _try_reuse_frozen_cases(
    out_dir: Path,
    report_dir: Path,
    curated_sha256: str,
    profile_sha256: str,
    manifest_df: pd.DataFrame,
    expected_sched: pd.DataFrame,
    expected_sched_hash: str,
    *,
    case_config_path: Path | None = None,
) -> dict | None:
    manifest_path = out_dir / "split_manifest.csv"
    cases_path = out_dir / "recovery_cases.parquet"
    summary_path = report_dir / "case_setup_summary.json"

    has_manifest = manifest_path.exists()
    has_cases = cases_path.exists()
    if not has_manifest and not has_cases:
        return None
    if has_manifest != has_cases:
        raise ValueError(
            f"Incomplete existing case artifacts in {out_dir}; use a separate --out directory."
        )
    if not summary_path.is_file():
        raise ValueError(
            f"Missing provenance file {summary_path} for existing cases in {out_dir}; use a separate --out / --report-dir."
        )

    existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual_manifest_sha = _sha256_file(manifest_path)
    actual_cases_sha = _sha256_file(cases_path)
    current_model = get_model_settings()
    current_case_cfg = _case_setup_config()

    if (
        existing_summary.get("input_dataset_sha256") != curated_sha256
        or existing_summary.get("reference_profile_sha256") != profile_sha256
        or existing_summary.get("viennarna_version") != RNA.__version__
        or existing_summary.get("split_manifest_sha256") != actual_manifest_sha
        or existing_summary.get("recovery_cases_sha256") != actual_cases_sha
        or existing_summary.get("split", {}).get("split_seed") != SPLIT_SEED
        or existing_summary.get("setup", {}).get("case_seed") != CASE_SEED
        or existing_summary.get("setup", {}).get("schedule_hash") != expected_sched_hash
    ):
        raise ValueError(
            f"Existing frozen case artifacts in {out_dir} do not match current inputs/provenance; "
            "use a separate --out / --report-dir directory."
        )

    provenance_info: dict[str, Any]
    if "provenance_hash" in existing_summary:
        if (
            existing_summary.get("guide_version") != GUIDE_VERSION
            or existing_summary.get("model_settings") != current_model
            or existing_summary.get("case_config") != current_case_cfg
        ):
            raise ValueError(
                f"Existing frozen case configuration/model_settings in {summary_path} mismatch current settings; "
                "use a separate --out / --report-dir directory."
            )
        expected_prov_hash = _compute_case_provenance_hash(
            guide_version=GUIDE_VERSION,
            viennarna_version=RNA.__version__,
            curated_sha256=curated_sha256,
            profile_sha256=profile_sha256,
            manifest_sha256=actual_manifest_sha,
            cases_sha256=actual_cases_sha,
            schedule_hash=expected_sched_hash,
            split_seed=SPLIT_SEED,
            case_seed=CASE_SEED,
            model_settings=current_model,
            case_config=current_case_cfg,
        )
        if existing_summary.get("provenance_hash") != expected_prov_hash:
            raise ValueError(
                f"Existing frozen case provenance_hash mismatch in {summary_path}; "
                "use a separate --out / --report-dir directory."
            )
        provenance_info = {"mode": "case_setup_summary", "provenance_hash": expected_prov_hash}
    else:
        if "model_settings" in existing_summary and existing_summary["model_settings"] != current_model:
            raise ValueError(
                f"Existing frozen case model_settings in {summary_path} mismatch current settings; "
                "use a separate --out / --report-dir directory."
            )
        if "case_config" in existing_summary and existing_summary["case_config"] != current_case_cfg:
            raise ValueError(
                f"Existing frozen case_config in {summary_path} mismatch current settings; "
                "use a separate --out / --report-dir directory."
            )
        resolved_cfg_path = case_config_path
        if resolved_cfg_path is None:
            sibling_cfg = report_dir.parent / "case_setup" / "run_config.json"
            if sibling_cfg.is_file():
                resolved_cfg_path = sibling_cfg
        if resolved_cfg_path is None:
            raise ValueError(
                f"Legacy case_setup_summary.json at {summary_path} lacks provenance_hash/case_config; "
                "pass --case-config to verify legacy provenance or use a separate --out / --report-dir."
            )
        provenance_info = _verify_legacy_case_provenance(
            resolved_cfg_path,
            curated_sha256=curated_sha256,
            profile_sha256=profile_sha256,
            manifest_sha256=actual_manifest_sha,
            cases_sha256=actual_cases_sha,
            schedule_hash=expected_sched_hash,
            current_model_settings=current_model,
            current_case_config=current_case_cfg,
        )

    existing_m = pd.read_csv(manifest_path)
    if not existing_m.equals(manifest_df):
        raise ValueError(f"Existing split_manifest.csv in {out_dir} differs; use a separate --out directory.")

    existing_c = pd.read_parquet(cases_path)
    if list(existing_c.columns) != RECOVERY_CASE_COLUMNS or len(existing_c) != len(expected_sched):
        raise ValueError(
            f"Existing recovery_cases.parquet in {out_dir} has invalid schema or row count; use a separate --out directory."
        )

    for col in expected_sched.columns:
        if list(existing_c[col]) != list(expected_sched[col]):
            raise ValueError(f"Existing recovery_cases.parquet column {col!r} differs; use a separate --out directory.")

    n_ok = 0
    n_err = 0
    n_d0_zero = 0
    for _, row in existing_c.iterrows():
        status = row["setup_status"]
        if status == "ok":
            n_ok += 1
            mod_seq = row["modified_sequence"]
            ss = row["initial_structure"]
            seed_pairs, _ = _validate_fold_result(mod_seq, ss, row["initial_mfe"])
            target_pairs = parse_pairs(row["target_structure"])
            cmp_res = compare_pairs(target_pairs, seed_pairs)
            dist_val = row["initial_distance"]
            if not _is_integral_real(dist_val) or int(float(dist_val)) != cmp_res["distance"]:
                raise ValueError(f"Mismatched or non-integral initial_distance in existing case {row['case_id']}")
            f1_val = row["initial_f1"]
            if not _is_finite_real(f1_val) or abs(float(f1_val) - cmp_res["f1"]) > 1e-12:
                raise ValueError(f"Mismatched initial_f1 in existing case {row['case_id']}")
            if int(float(dist_val)) == 0:
                n_d0_zero += 1
        elif status == "setup_error":
            n_err += 1
            if any(not pd.isna(row[c]) for c in ("initial_structure", "initial_distance", "initial_f1", "initial_mfe")):
                raise ValueError(f"Non-null metrics on setup_error in existing case {row['case_id']}")
        else:
            raise ValueError(f"Invalid setup_status {status!r} in existing case {row['case_id']}")

    setup_sec = existing_summary.get("setup", {})
    if (
        setup_sec.get("n_scheduled_cases") != len(existing_c)
        or setup_sec.get("n_setup_ok") != n_ok
        or setup_sec.get("n_setup_error") != n_err
        or setup_sec.get("n_already_matches") != n_d0_zero
        or setup_sec.get("n_needs_recovery") != (n_ok - n_d0_zero)
    ):
        raise ValueError(f"Summary counts in {summary_path} do not match saved recovery_cases.parquet")

    return {
        "manifest_path": str(manifest_path),
        "cases_path": str(cases_path),
        "summary_path": str(summary_path),
        "summary": existing_summary,
        "provenance": provenance_info,
        "reused": True,
    }


def run_cases(
    data_path: Path,
    out_dir: Path,
    report_dir: Path,
    *,
    case_config_path: Path | None = None,
    folder=None,
) -> dict:
    """Freeze stratified split and paired/unpaired initiating mutations, and fold seeds."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    profile_path = data_path.parent / "reference_folds.parquet"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Reference profile file not found next to --data: {profile_path}")

    curated_sha256 = _sha256_file(data_path)
    profile_sha256 = _sha256_file(profile_path)
    curated_df = pd.read_parquet(data_path)
    _validate_curated_input(curated_df)
    profiles_df = pd.read_parquet(profile_path)

    start_t = time.perf_counter()
    joined, eligibility = validate_and_join_profiles(curated_df, profiles_df)
    eligible = joined[joined["recovery_eligible"]].sort_values("rna_id").reset_index(drop=True)
    manifest_df, split_summary = assign_cohort_split(eligible)
    expected_sched, expected_sched_hash = build_case_schedule(eligible, manifest_df, case_seed=CASE_SEED)

    reused = _try_reuse_frozen_cases(
        out_dir,
        report_dir,
        curated_sha256,
        profile_sha256,
        manifest_df,
        expected_sched,
        expected_sched_hash,
        case_config_path=case_config_path,
    )
    if reused is not None:
        if reused["summary"]["setup"]["n_scheduled_cases"] > 0 and reused["summary"]["setup"]["n_setup_ok"] == 0:
            raise RuntimeError("Existing frozen case records all have setup_error")
        return reused

    cases_df, setup_summary = build_cases(curated_df, profiles_df, manifest_df, folder=folder)
    runtime_seconds = time.perf_counter() - start_t

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "split_manifest.csv"
    cases_path = out_dir / "recovery_cases.parquet"
    _atomic_write_text(manifest_df.to_csv(index=False, lineterminator="\n"), manifest_path)
    _atomic_write_parquet(cases_df, cases_path)

    manifest_sha = _sha256_file(manifest_path)
    cases_sha = _sha256_file(cases_path)
    model_settings = get_model_settings()
    case_config = _case_setup_config()
    provenance_hash = _compute_case_provenance_hash(
        guide_version=GUIDE_VERSION,
        viennarna_version=RNA.__version__,
        curated_sha256=curated_sha256,
        profile_sha256=profile_sha256,
        manifest_sha256=manifest_sha,
        cases_sha256=cases_sha,
        schedule_hash=expected_sched_hash,
        split_seed=SPLIT_SEED,
        case_seed=CASE_SEED,
        model_settings=model_settings,
        case_config=case_config,
    )

    summary = {
        "guide_version": GUIDE_VERSION,
        "input_dataset_sha256": curated_sha256,
        "reference_profile_sha256": profile_sha256,
        "viennarna_version": RNA.__version__,
        "model_settings": model_settings,
        "case_config": case_config,
        "split_manifest_sha256": manifest_sha,
        "recovery_cases_sha256": cases_sha,
        "provenance_hash": provenance_hash,
        "eligibility": eligibility,
        "split": split_summary,
        "setup": setup_summary,
        "runtime_seconds": float(runtime_seconds),
    }
    summary_path = report_dir / "case_setup_summary.json"
    _atomic_write_text(json.dumps(summary, indent=2, allow_nan=False), summary_path)

    if setup_summary["n_scheduled_cases"] > 0 and setup_summary["n_setup_ok"] == 0:
        raise RuntimeError("All scheduled recovery case seeds failed; saved setup_error records")

    return {
        "manifest_path": str(manifest_path),
        "cases_path": str(cases_path),
        "summary_path": str(summary_path),
        "summary": summary,
        "provenance": {"mode": "created", "provenance_hash": provenance_hash},
        "reused": False,
    }


def _scan_worker(task: tuple[str, str, str, float, str | None]) -> tuple[str, list[dict]]:
    rna_id, seq, ref_ss, ref_e, sa = task
    rows = scan_mutations(
        seq,
        rna_id=rna_id,
        reference_structure=ref_ss,
        reference_energy=ref_e,
        structural_annotation=sa,
    )
    return rna_id, rows


def _typed_scan_dataframe(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=MUTATION_SCAN_COLUMNS)
    for col in ("rna_id", "ref_base", "alt_base", "region_label", "mutated_structure", "fold_status", "error"):
        df[col] = df[col].astype("string")
    df["position"] = df["position"].astype("int64")
    df["paired_in_mfe"] = df["paired_in_mfe"].astype("bool")
    df["distance"] = df["distance"].astype("Int64")
    for col in ("mutated_mfe", "f1", "delta_mfe"):
        df[col] = df[col].astype("float64")
    return df


def build_sensitivity_schedule(data_path: Path) -> dict[str, Any]:
    """Load and validate curated records and reference folds and construct the sorted scan schedule."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    profile_path = data_path.parent / "reference_folds.parquet"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Reference profile file not found next to --data: {profile_path}")

    curated_df = pd.read_parquet(data_path)
    _validate_curated_input(curated_df)
    profiles_df = pd.read_parquet(profile_path)
    joined, eligibility = validate_and_join_profiles(curated_df, profiles_df)

    failed_refs = joined[joined["fold_status"] != "ok"]["rna_id"].tolist()
    scheduled_df = joined[joined["fold_status"] == "ok"].sort_values("rna_id").reset_index(drop=True)
    if scheduled_df.empty:
        raise RuntimeError("No successful reference folds available for sensitivity scan")

    sched_payload = [
        [
            r["rna_id"],
            len(r["sequence"]),
            hashlib.sha256(r["sequence"].encode("ascii")).hexdigest(),
            r["reference_mfe_structure"],
            float(r["reference_mfe_energy"]),
        ]
        for _, r in scheduled_df.iterrows()
    ]
    schedule_hash = hashlib.sha256(json.dumps(sched_payload, separators=(",", ":")).encode("utf-8")).hexdigest()
    split_path = data_path.parent / "split_manifest.csv"
    cases_path = data_path.parent / "recovery_cases.parquet"

    return {
        "curated_df": curated_df,
        "profiles_df": profiles_df,
        "joined_df": joined,
        "eligibility": eligibility,
        "failed_refs": failed_refs,
        "scheduled_df": scheduled_df,
        "schedule_hash": schedule_hash,
        "n_scheduled_rnas": int(len(scheduled_df)),
        "total_expected_rows": int((scheduled_df["sequence"].str.len() * 3).sum()),
        "input_dataset_sha256": _sha256_file(data_path),
        "reference_profile_sha256": _sha256_file(profile_path),
        "split_manifest_sha256": _sha256_file(split_path) if split_path.is_file() else None,
        "recovery_cases_sha256": _sha256_file(cases_path) if cases_path.is_file() else None,
    }


def _build_sensitivity_run_config(
    *,
    sched_info: dict[str, Any],
    batch_size: int,
    workers: int,
    scan_dir: Path,
    command_str: str,
) -> tuple[dict[str, Any], str]:
    identity = {
        "task": "sensitivity",
        "guide_version": GUIDE_VERSION,
        "input_dataset_sha256": sched_info["input_dataset_sha256"],
        "reference_profile_sha256": sched_info["reference_profile_sha256"],
        "split_manifest_sha256": sched_info["split_manifest_sha256"],
        "recovery_cases_sha256": sched_info["recovery_cases_sha256"],
        "schedule_hash": sched_info["schedule_hash"],
        "n_scheduled_rnas": sched_info["n_scheduled_rnas"],
        "total_expected_rows": sched_info["total_expected_rows"],
        "batch_size": int(batch_size),
        "scan_schema": MUTATION_SCAN_COLUMNS,
        "python_version": platform.python_version(),
        "viennarna_version": RNA.__version__,
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": __import__("pyarrow").__version__,
            "scipy": __import__("scipy").__version__,
        },
        "config": get_config(),
        "model_settings": get_model_settings(),
        "source_hashes": _current_sensitivity_source_hashes(),
    }
    config_hash = _canonical_hash(identity)
    full_config = {
        **identity,
        "config_hash": config_hash,
        "operational": {
            "parent_commit": _git_head_or_none(),
            "workers": int(workers),
            "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
            "output_scan_dir": str(scan_dir),
            "command": command_str,
        },
    }
    return full_config, config_hash


def validate_sensitivity_run_config(
    run_cfg: dict[str, Any],
    sched_info: dict[str, Any],
    *,
    allow_historical: bool = False,
    input_dir: Path | None = None,
    producer_commit: str | None = None,
) -> dict[str, Any]:
    """Validate sensitivity run_config.json identity, canonical hash, settings, and source provenance."""
    if not isinstance(run_cfg, dict):
        raise ValueError("Sensitivity run_config.json must be a JSON object")
    keys = set(run_cfg.keys())
    missing = SENSITIVITY_IDENTITY_KEYS - keys
    extra = keys - (SENSITIVITY_IDENTITY_KEYS | {"config_hash", "operational"})
    if missing or extra or "config_hash" not in keys:
        raise ValueError(f"Sensitivity run_config.json schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}")

    identity = {k: run_cfg[k] for k in SENSITIVITY_IDENTITY_KEYS}
    canonical_hash = _canonical_hash(identity)
    if run_cfg.get("config_hash") != canonical_hash:
        raise ValueError("Sensitivity run_config.json config_hash does not match canonical identity")

    if (
        run_cfg.get("task") != "sensitivity"
        or run_cfg.get("guide_version") != GUIDE_VERSION
        or run_cfg.get("scan_schema") != MUTATION_SCAN_COLUMNS
        or run_cfg.get("viennarna_version") != RNA.__version__
    ):
        raise ValueError("Sensitivity run_config.json task, guide_version, schema, or ViennaRNA version mismatch")

    batch_size = run_cfg.get("batch_size")
    if not _is_integral(batch_size) or int(batch_size) < 1:
        raise ValueError(f"Invalid batch_size in run_config.json: {batch_size!r}")

    if (
        run_cfg.get("input_dataset_sha256") != sched_info["input_dataset_sha256"]
        or run_cfg.get("reference_profile_sha256") != sched_info["reference_profile_sha256"]
        or run_cfg.get("split_manifest_sha256") != sched_info["split_manifest_sha256"]
        or run_cfg.get("recovery_cases_sha256") != sched_info["recovery_cases_sha256"]
        or run_cfg.get("schedule_hash") != sched_info["schedule_hash"]
        or run_cfg.get("n_scheduled_rnas") != sched_info["n_scheduled_rnas"]
        or run_cfg.get("total_expected_rows") != sched_info["total_expected_rows"]
    ):
        raise ValueError("Sensitivity run_config.json dataset/profile/split/case/schedule identity mismatch")

    current_model = get_model_settings()
    if run_cfg.get("model_settings") != current_model:
        raise ValueError("Sensitivity run_config.json model_settings mismatch")

    stored_cfg = run_cfg.get("config")
    current_cfg = get_config()
    if not isinstance(stored_cfg, dict) or any(stored_cfg.get(k) != current_cfg[k] for k in SENSITIVITY_SCIENTIFIC_KEYS):
        raise ValueError("Sensitivity run_config.json scientific settings mismatch")

    stored_sources = run_cfg.get("source_hashes")
    if not isinstance(stored_sources, dict) or set(SENSITIVITY_SOURCE_FILES) - set(stored_sources.keys()):
        raise ValueError("Sensitivity run_config.json missing required source_hashes")

    current_sources = _current_sensitivity_source_hashes()
    resolved_commit: str | None = None
    resolved_parent: str | None = None
    provenance_mode = "current_sources"

    if not allow_historical:
        if stored_cfg != current_cfg or stored_sources != current_sources or run_cfg.get("python_version") != platform.python_version():
            raise ValueError("Sensitivity run_config.json source_hashes or config mismatch current codebase for live run/resume")
    elif stored_sources != current_sources or stored_cfg != current_cfg:
        if producer_commit is None and input_dir is not None:
            cv_path = input_dir / "commit_validation.json"
            if cv_path.is_file():
                commit_val_info = json.loads(cv_path.read_text(encoding="utf-8"))
                if commit_val_info.get("config_hash") != canonical_hash or commit_val_info.get("source_hashes_match") is not True:
                    raise ValueError(f"Historical commit_validation.json inconsistent with {input_dir / 'run_config.json'}")
                producer_commit = commit_val_info.get("commit_sha")

        if not isinstance(producer_commit, str) or not producer_commit.strip():
            raise ValueError(
                "Historical run_config.json source_hashes differ from current files and no producer commit provenance was supplied"
            )
        for rel_path, expected_hash in stored_sources.items():
            if _git_blob_sha256(producer_commit, rel_path) != expected_hash:
                raise ValueError(
                    f"Historical source hash mismatch for {rel_path} at commit {producer_commit}: expected {expected_hash}"
                )
        resolved_commit = producer_commit
        resolved_parent = _git_parent_or_none(producer_commit)
        provenance_mode = "historical_git_commit"

    return {
        "config_hash": canonical_hash,
        "provenance_mode": provenance_mode,
        "producer_commit": resolved_commit,
        "producer_parent_commit": resolved_parent,
        "producer_source_hashes": dict(stored_sources),
        "validator_commit": _git_head_or_none(),
        "validator_source_hashes": current_sources,
    }


def validate_sensitivity_batch(
    batch_parquet: Path,
    meta_path: Path,
    batch_df_expected: pd.DataFrame,
    batch_idx: int,
    config_hash: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Validate batch completion JSON, SHA-256, schema, RNA order, and every 3L key/metric."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing batch completion record: {meta_path}")
    if not batch_parquet.is_file():
        raise FileNotFoundError(f"Missing batch Parquet file: {batch_parquet}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or (BATCH_META_KEYS - set(meta.keys())):
        raise ValueError(f"Batch {batch_idx} metadata missing required keys at {meta_path}")

    expected_ids = batch_df_expected["rna_id"].tolist()
    expected_rows = int((batch_df_expected["sequence"].str.len() * 3).sum())

    if meta.get("config_hash") != config_hash:
        raise ValueError(f"Batch {batch_idx} metadata config_hash mismatch at {meta_path}")
    if (
        not _is_integral(meta.get("batch_index"))
        or int(meta["batch_index"]) != batch_idx
        or meta.get("rna_ids") != expected_ids
        or not _is_integral(meta.get("n_rnas"))
        or int(meta["n_rnas"]) != len(expected_ids)
        or not _is_integral(meta.get("n_rows"))
        or int(meta["n_rows"]) != expected_rows
        or not _is_finite_real(meta.get("elapsed_seconds"))
        or float(meta["elapsed_seconds"]) < 0.0
    ):
        raise ValueError(f"Batch {batch_idx} metadata membership or count mismatch at {meta_path}")

    actual_sha = _sha256_file(batch_parquet)
    if actual_sha != meta.get("parquet_sha256"):
        raise ValueError(f"Corrupted batch file {batch_parquet}: SHA-256 mismatch")

    df = pd.read_parquet(batch_parquet)
    if list(df.columns) != MUTATION_SCAN_COLUMNS or len(df) != expected_rows:
        raise ValueError(f"Corrupted batch schema/row count at {batch_parquet}")
    if df["rna_id"].isna().any():
        raise ValueError(f"Batch {batch_idx} contains null rna_id rows at {batch_parquet}")
    if set(df["rna_id"]) != set(expected_ids):
        raise ValueError(f"Batch {batch_idx} RNA ID set mismatch at {batch_parquet}")

    grouped = {rid: grp for rid, grp in df.groupby("rna_id", sort=False)}
    for _, rna_row in batch_df_expected.iterrows():
        rid = rna_row["rna_id"]
        sa = rna_row["structural_annotation"] if "structural_annotation" in rna_row and not pd.isna(rna_row["structural_annotation"]) else None
        validate_scan_rows(
            grouped[rid],
            rna_row["sequence"],
            rna_row["reference_mfe_structure"],
            rna_id=rid,
            structural_annotation=sa,
            reference_energy=float(rna_row["reference_mfe_energy"]),
            require_reference_energy=True,
        )

    actual_ok = int((df["fold_status"] == "ok").sum())
    actual_err = int((df["fold_status"] == "error").sum())
    actual_dis = int(((df["fold_status"] == "ok") & (df["distance"] > 0)).sum())
    if (
        not _is_integral(meta.get("n_success"))
        or not _is_integral(meta.get("n_error"))
        or not _is_integral(meta.get("n_disruptive"))
        or int(meta["n_success"]) != actual_ok
        or int(meta["n_error"]) != actual_err
        or int(meta["n_disruptive"]) != actual_dis
        or (actual_ok + actual_err) != expected_rows
    ):
        raise ValueError(f"Batch {batch_idx} metadata summary count mismatch at {meta_path}")

    return meta, df


def _validate_completed_batch(
    batch_parquet: Path,
    meta_path: Path,
    batch_df_expected: pd.DataFrame,
    batch_idx: int,
    config_hash: str,
) -> dict:
    meta, _ = validate_sensitivity_batch(batch_parquet, meta_path, batch_df_expected, batch_idx, config_hash)
    return meta


def run_sensitivity(
    data_path: Path,
    out_dir: Path,
    run_dir: Path,
    *,
    workers: int = 1,
    batch_size: int = 100,
    batch_index: int | None = None,
    resume: bool = False,
    folder=None,
) -> dict:
    """Run resumable full-cohort 3L mutation scan in deterministic sorted-ID batches."""
    if workers < 1 or batch_size < 1:
        raise ValueError("workers and batch_size must be positive integers")
    if batch_index is not None and batch_index < 0:
        raise ValueError("batch_index must be >= 0")
    if workers > 1 and folder is not None:
        raise ValueError("Custom unpicklable folder injection requires workers=1")

    sched_info = build_sensitivity_schedule(data_path)
    failed_refs = sched_info["failed_refs"]
    scheduled_df = sched_info["scheduled_df"]

    n_batches = math.ceil(len(scheduled_df) / batch_size)
    if batch_index is not None and batch_index >= n_batches:
        raise ValueError(f"batch_index {batch_index} out of range [0, {n_batches - 1}]")

    scan_dir = out_dir / "mutation_scan.parquet"
    batches_dir = run_dir / "batches"
    run_config_path = run_dir / "run_config.json"

    cmd_str = " ".join(sys.argv)
    run_config, config_hash = _build_sensitivity_run_config(
        sched_info=sched_info,
        batch_size=batch_size,
        workers=workers,
        scan_dir=scan_dir,
        command_str=cmd_str,
    )

    if run_config_path.exists():
        existing_cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
        validate_sensitivity_run_config(existing_cfg, sched_info, allow_historical=False)
        if existing_cfg.get("config_hash") != config_hash:
            raise ValueError(
                f"Existing sensitivity run_config.json at {run_config_path} has mismatching config_hash; "
                "use separate --out and --run-dir."
            )
        if not resume and scan_dir.exists() and any(scan_dir.glob("*.parquet")):
            raise ValueError(f"Existing scan batches found in {scan_dir} without --resume.")
    else:
        if scan_dir.exists() and any(scan_dir.iterdir()):
            raise ValueError(f"Existing non-empty {scan_dir} has no matching run_config.json; refusing to mix.")
        out_dir.mkdir(parents=True, exist_ok=True)
        run_dir.mkdir(parents=True, exist_ok=True)
        scan_dir.mkdir(parents=True, exist_ok=True)
        batches_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(json.dumps(run_config, indent=2, allow_nan=False), run_config_path)

    scan_dir.mkdir(parents=True, exist_ok=True)
    batches_dir.mkdir(parents=True, exist_ok=True)

    # Reject unexpected or unrecognized parquet files inside scan_dir.
    expected_names = {f"batch_{idx:04d}.parquet" for idx in range(n_batches)}
    for p in scan_dir.glob("*.parquet"):
        if p.name not in expected_names:
            raise ValueError(f"Unexpected parquet file in {scan_dir}: {p.name}")

    target_batches = [batch_index] if batch_index is not None else list(range(n_batches))
    completed_batches = 0
    skipped_batches = 0
    quarantined: list[dict] = []
    start_total = time.perf_counter()

    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for b_idx in target_batches:
            batch_df = scheduled_df.iloc[b_idx * batch_size : (b_idx + 1) * batch_size].reset_index(drop=True)
            batch_parquet = scan_dir / f"batch_{b_idx:04d}.parquet"
            meta_path = batches_dir / f"batch_{b_idx:04d}.json"

            if resume and meta_path.exists():
                _validate_completed_batch(batch_parquet, meta_path, batch_df, b_idx, config_hash)
                skipped_batches += 1
                continue

            if resume and batch_parquet.exists() and not meta_path.exists():
                q_dir = run_dir / "quarantine"
                q_dir.mkdir(parents=True, exist_ok=True)
                q_target = q_dir / f"{batch_parquet.stem}_orphan_{int(time.time())}.parquet"
                os.replace(batch_parquet, q_target)
                event = {"batch_index": b_idx, "quarantined_to": str(q_target), "reason": "missing_completion_record"}
                quarantined.append(event)
                q_log = run_dir / "quarantine_log.json"
                prev_q = json.loads(q_log.read_text(encoding="utf-8")) if q_log.exists() else []
                prev_q.append(event)
                _atomic_write_text(json.dumps(prev_q, indent=2), q_log)
            elif not resume and (batch_parquet.exists() or meta_path.exists()):
                raise ValueError(f"Batch {b_idx} already exists without --resume: {batch_parquet}")

            b_start = time.perf_counter()
            tasks = []
            for _, row in batch_df.iterrows():
                sa = row["structural_annotation"] if "structural_annotation" in row and not pd.isna(row["structural_annotation"]) else None
                tasks.append(
                    (
                        row["rna_id"],
                        row["sequence"],
                        row["reference_mfe_structure"],
                        float(row["reference_mfe_energy"]),
                        sa,
                    )
                )

            results_by_id: dict[str, list[dict]] = {}
            if pool is not None:
                for rid, r_rows in pool.map(_scan_worker, tasks):
                    results_by_id[rid] = r_rows
            else:
                for rid, seq, ref_ss, ref_e, sa in tasks:
                    results_by_id[rid] = scan_mutations(
                        seq,
                        rna_id=rid,
                        reference_structure=ref_ss,
                        reference_energy=ref_e,
                        structural_annotation=sa,
                        folder=folder,
                    )

            ordered_rows: list[dict] = []
            for _, row in batch_df.iterrows():
                rid = row["rna_id"]
                sa = row["structural_annotation"] if "structural_annotation" in row and not pd.isna(row["structural_annotation"]) else None
                validated = validate_scan_rows(
                    results_by_id[rid],
                    row["sequence"],
                    row["reference_mfe_structure"],
                    rna_id=rid,
                    structural_annotation=sa,
                    reference_energy=float(row["reference_mfe_energy"]),
                    require_reference_energy=True,
                )
                ordered_rows.extend(validated)

            out_df = _typed_scan_dataframe(ordered_rows)
            _atomic_write_parquet(out_df, batch_parquet)
            parquet_sha = _sha256_file(batch_parquet)
            b_elapsed = time.perf_counter() - b_start

            n_ok = int((out_df["fold_status"] == "ok").sum())
            n_err = int(len(out_df) - n_ok)
            n_dis = int(((out_df["fold_status"] == "ok") & (out_df["distance"] > 0)).sum())
            meta = {
                "config_hash": config_hash,
                "batch_index": b_idx,
                "rna_ids": batch_df["rna_id"].tolist(),
                "n_rnas": int(len(batch_df)),
                "n_rows": int(len(out_df)),
                "n_success": n_ok,
                "n_error": n_err,
                "n_disruptive": n_dis,
                "parquet_sha256": parquet_sha,
                "elapsed_seconds": float(b_elapsed),
            }
            _atomic_write_text(json.dumps(meta, indent=2, allow_nan=False), meta_path)
            completed_batches += 1
    finally:
        if pool is not None:
            pool.shutdown()

    total_elapsed = time.perf_counter() - start_total
    return {
        "config_hash": config_hash,
        "n_scheduled_rnas": int(len(scheduled_df)),
        "excluded_failed_reference_rnas": failed_refs,
        "n_batches": n_batches,
        "completed_batches": completed_batches,
        "skipped_batches": skipped_batches,
        "quarantined": quarantined,
        "scan_dir": str(scan_dir),
        "run_config_path": str(run_config_path),
        "elapsed_seconds": float(total_elapsed),
    }


def select_diagnostic_rnas(
    curated_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    split_df: pd.DataFrame,
    *,
    per_bin: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Deterministically select up to per_bin development RNAs per length bin across length ranks."""
    if per_bin < 1:
        raise ValueError("per_bin must be >= 1")
    joined, _ = validate_and_join_profiles(curated_df, profiles_df)
    eligible = joined[joined["recovery_eligible"]].sort_values("rna_id").reset_index(drop=True)
    validate_split_manifest(split_df, eligible)

    dev_ids = set(split_df.loc[split_df["split"] == "development", "rna_id"])
    dev_df = eligible[eligible["rna_id"].isin(dev_ids)].copy()
    if dev_df.empty:
        raise ValueError("No development RNAs available for sensitivity diagnostic")
    dev_df["length"] = dev_df["sequence"].str.len().astype(int)
    dev_df["length_bin"] = [length_bin_label(int(x)) for x in dev_df["length"]]

    picked_ids: list[str] = []
    bin_details: dict[str, Any] = {}
    for lbin in ("30-60", "61-90", "91-120"):
        sub = dev_df[dev_df["length_bin"] == lbin].sort_values(["length", "rna_id"]).reset_index(drop=True)
        n = len(sub)
        if n == 0:
            continue
        k = min(per_bin, n)
        indices = [0] if k == 1 else sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})
        chosen = sub.iloc[indices]
        picked_ids.extend(chosen["rna_id"].tolist())
        bin_details[lbin] = {
            "pool_size": n,
            "selected_count": len(chosen),
            "indices": indices,
            "rna_ids": chosen["rna_id"].tolist(),
        }

    picked_set = set(picked_ids)
    diag_curated = curated_df[curated_df["rna_id"].isin(picked_set)].sort_values("rna_id").reset_index(drop=True)
    diag_profiles = profiles_df[profiles_df["rna_id"].isin(picked_set)].sort_values("rna_id").reset_index(drop=True)
    return diag_curated, diag_profiles, {
        "rule": (
            f"Development split only; within each nonempty length bin (30-60, 61-90, 91-120), "
            f"sort by (length, rna_id) and select up to {per_bin} evenly spaced distinct ranks "
            "including extremes via round(i * (n - 1) / (k - 1))."
        ),
        "per_bin": per_bin,
        "n_selected": len(diag_curated),
        "selected_rna_ids": diag_curated["rna_id"].tolist(),
        "bins": bin_details,
    }


def run_sensitivity_diagnostic(
    data_path: Path,
    out_dir: Path,
    *,
    per_bin: int = 10,
    batch_size: int = 100,
    folder=None,
) -> dict[str, Any]:
    """Run a bounded development-only 1-vs-2 worker diagnostic using the existing scan runner."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    profile_path = data_path.parent / "reference_folds.parquet"
    split_path = data_path.parent / "split_manifest.csv"
    if not profile_path.is_file() or not split_path.is_file():
        raise FileNotFoundError("reference_folds.parquet and split_manifest.csv must exist next to --data")
    if out_dir.resolve() == data_path.parent.resolve():
        raise ValueError("Diagnostic --out must be a dedicated private directory separate from production data")

    curated_df = pd.read_parquet(data_path)
    _validate_curated_input(curated_df)
    profiles_df = pd.read_parquet(profile_path)
    split_df = pd.read_csv(split_path)
    joined_full, _ = validate_and_join_profiles(curated_df, profiles_df)
    ok_full = joined_full[joined_full["fold_status"] == "ok"]
    cohort_total_rows = int((ok_full["sequence"].str.len() * 3).sum())

    diag_curated, diag_profiles, selection_meta = select_diagnostic_rnas(
        curated_df, profiles_df, split_df, per_bin=per_bin
    )
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"Diagnostic output directory is non-empty; provide a fresh --out directory: {out_dir}")

    input_sub = out_dir / "input"
    input_sub.mkdir(parents=True, exist_ok=True)
    sub_cur_path = input_sub / "curated_rna.parquet"
    sub_prof_path = input_sub / "reference_folds.parquet"
    _atomic_write_parquet(diag_curated, sub_cur_path)
    _atomic_write_parquet(diag_profiles, sub_prof_path)

    tracemalloc.start()
    try:
        w1_res = run_sensitivity(sub_cur_path, out_dir / "out_w1", out_dir / "run_w1", workers=1, batch_size=batch_size, folder=folder)
        w1_df = pd.concat(
            [pd.read_parquet(p) for p in sorted((out_dir / "out_w1" / "mutation_scan.parquet").glob("*.parquet"))],
            ignore_index=True,
        )
        w2_workers = 1 if folder is not None else 2
        w2_res = run_sensitivity(sub_cur_path, out_dir / "out_w2", out_dir / "run_w2", workers=w2_workers, batch_size=batch_size, folder=folder)
        _, peak_py_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    w2_df = pd.concat(
        [pd.read_parquet(p) for p in sorted((out_dir / "out_w2" / "mutation_scan.parquet").glob("*.parquet"))],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(w1_df, w2_df)

    total_attempts = int(len(w1_df))
    n_success = int((w1_df["fold_status"] == "ok").sum())
    n_error = total_attempts - n_success
    disk_bytes = sum(p.stat().st_size for p in (out_dir / "out_w2" / "mutation_scan.parquet").glob("*.parquet"))
    est_scale = cohort_total_rows / total_attempts if total_attempts > 0 else 1.0
    est_w2_s = w2_res["elapsed_seconds"] * est_scale
    est_disk_mb = (disk_bytes * est_scale) / (1024 * 1024)
    free_disk_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)

    report = {
        "selection": selection_meta,
        "workers_tested": [1, w2_workers],
        "cpu_count_available": os.cpu_count(),
        "total_attempts": total_attempts,
        "n_success": n_success,
        "n_error": n_error,
        "exact_row_equivalence": True,
        "w1_elapsed_s": float(w1_res["elapsed_seconds"]),
        "w2_elapsed_s": float(w2_res["elapsed_seconds"]),
        "w1_folds_per_s": float(total_attempts / w1_res["elapsed_seconds"]) if w1_res["elapsed_seconds"] > 0 else None,
        "w2_folds_per_s": float(total_attempts / w2_res["elapsed_seconds"]) if w2_res["elapsed_seconds"] > 0 else None,
        "peak_python_heap_mb": float(peak_py_bytes / (1024 * 1024)),
        "memory_measurement_scope": "tracemalloc on parent Python process (worker subprocess heap not summed)",
        "disk_bytes": int(disk_bytes),
        "cohort_expected_rows": cohort_total_rows,
        "est_w2_s": float(est_w2_s),
        "est_w2_with_25pct_margin_s": float(est_w2_s * 1.25),
        "est_disk_mb": float(est_disk_mb),
        "est_disk_with_25pct_margin_mb": float(est_disk_mb * 1.25),
        "free_disk_gb": float(free_disk_gb),
    }
    report_path = out_dir / "diagnostic_report.json"
    _atomic_write_text(json.dumps(report, indent=2, allow_nan=False), report_path)
    return {
        "report_path": str(report_path),
        "report": report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run RiboMend profile, case setup, sensitivity scan, and recovery tasks."
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["profile", "cases", "sensitivity", "sensitivity-diagnostic", "recovery"],
        help="Benchmark task to run.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to curated_rna.parquet (required for profile, cases, sensitivity, sensitivity-diagnostic).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=None,
        help="Path to recovery_cases.parquet (required for recovery task).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["development", "evaluation"],
        help="Cohort split for recovery task ('development' only; 'evaluation' rejected in this version).",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        choices=["all", "random", "greedy", "beam", "guided_beam"],
        help="Search method for recovery task (default 'all').",
    )
    parser.add_argument(
        "--target-kind",
        type=str,
        default=None,
        choices=["mfe_reference", "annotated"],
        help="Target kind for recovery task (default 'mfe_reference'; 'annotated' rejected in this version).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional settings JSON or immutable recovery run_config.json path (recovery task).",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=None,
        help="Optional split_manifest.csv path for recovery task (defaults to sibling next to --cases).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory for processed, recovery, or diagnostic files.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Directory for profile/cases internal summaries and figures (default internal/experiment_logs/profiling).",
    )
    parser.add_argument(
        "--case-config",
        type=Path,
        default=None,
        help="Optional legacy case_setup/run_config.json path for verifying legacy frozen cases.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Directory for sensitivity run_config.json and batch metadata (default internal/experiment_logs/sensitivity).",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for sensitivity or recovery task (>= 1).")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="RNAs per batch for sensitivity (default 100) or cases per batch for recovery (default 25) (>= 1).",
    )
    parser.add_argument("--batch-index", type=int, default=None, help="Optional zero-based batch index to execute.")
    parser.add_argument("--per-bin", type=int, default=None, help="Max development RNAs per length bin for diagnostic (default 10).")
    parser.add_argument("--resume", action="store_true", help="Resume sensitivity or recovery task skipping verified batches.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.task == "recovery":
            for flag_name, val in (
                ("--data", args.data),
                ("--case-config", args.case_config),
                ("--report-dir", args.report_dir),
                ("--run-dir", args.run_dir),
                ("--per-bin", args.per_bin),
            ):
                if val is not None:
                    raise ValueError(f"{flag_name} is not valid with --task recovery")
            if args.cases is None:
                raise ValueError("--cases is required for --task recovery")
            if args.split is None:
                raise ValueError("--split is required for --task recovery")
            res = run_recovery(
                args.cases,
                args.out,
                split=args.split,
                method="all" if args.method is None else args.method,
                target_kind="mfe_reference" if args.target_kind is None else args.target_kind,
                config_path=args.config,
                split_manifest_path=args.split_manifest,
                workers=args.workers,
                batch_size=25 if args.batch_size is None else args.batch_size,
                batch_index=args.batch_index,
                resume=args.resume,
            )
            sc = res["status_counts"]
            print(
                f"Recovery benchmark: cases={res['n_scheduled_cases']}, runs={res['n_scheduled_runs']}, "
                f"completed_batches={res['completed_batches']}, skipped_batches={res['skipped_batches']}, "
                f"pending_batches={res['pending_batches']}, outcomes={sc['outcome']}, "
                f"run_statuses={sc['run_status']}, out={res['out_dir']}, elapsed={res['elapsed_seconds']:.2f}s"
            )
            return 0

        for flag_name, val in (
            ("--cases", args.cases),
            ("--split", args.split),
            ("--method", args.method),
            ("--target-kind", args.target_kind),
            ("--config", args.config),
            ("--split-manifest", args.split_manifest),
        ):
            if val is not None:
                raise ValueError(f"{flag_name} is only valid with --task recovery")
        if args.data is None:
            raise ValueError(f"--data is required for --task {args.task}")

        report_dir = Path("internal/experiment_logs/profiling") if args.report_dir is None else args.report_dir
        run_dir = Path("internal/experiment_logs/sensitivity") if args.run_dir is None else args.run_dir
        batch_size = 100 if args.batch_size is None else args.batch_size
        per_bin = 10 if args.per_bin is None else args.per_bin

        if args.task == "profile":
            res = run_profile(args.data, args.out, report_dir)
            s = res["summary"]
            print(
                f"Profiled {s['n_scheduled']} RNAs: ok={s['n_ok']}, error={s['n_error']}, "
                f"all_dot={s['n_all_dot_mfe']}, runtime={s['runtime_seconds']:.2f}s"
            )
        elif args.task == "cases":
            res = run_cases(args.data, args.out, report_dir, case_config_path=args.case_config)
            s = res["summary"]["setup"]
            sp = res["summary"]["split"]
            tag = "Reused" if res.get("reused") else "Built"
            print(
                f"{tag} {s['n_scheduled_cases']} cases ({sp['actual_development']} dev / {sp['actual_evaluation']} eval RNAs): "
                f"ok={s['n_setup_ok']}, error={s['n_setup_error']}, d0_zero={s['n_already_matches']}, "
                f"needs_recovery={s['n_needs_recovery']}, runtime={res['summary']['runtime_seconds']:.2f}s"
            )
        elif args.task == "sensitivity":
            res = run_sensitivity(
                args.data,
                args.out,
                run_dir,
                workers=args.workers,
                batch_size=batch_size,
                batch_index=args.batch_index,
                resume=args.resume,
            )
            print(
                f"Sensitivity scan: scheduled={res['n_scheduled_rnas']} RNAs, batches={res['n_batches']}, "
                f"completed={res['completed_batches']}, skipped={res['skipped_batches']}, "
                f"elapsed={res['elapsed_seconds']:.2f}s"
            )
        elif args.task == "sensitivity-diagnostic":
            res = run_sensitivity_diagnostic(
                args.data,
                args.out,
                per_bin=per_bin,
                batch_size=batch_size,
            )
            r = res["report"]
            print(
                f"Sensitivity diagnostic: selected={r['selection']['n_selected']} dev RNAs, "
                f"attempts={r['total_attempts']}, w1={r['w1_elapsed_s']:.2f}s, w2={r['w2_elapsed_s']:.2f}s"
            )
    except Exception as exc:
        print(f"Error running {args.task} task: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
