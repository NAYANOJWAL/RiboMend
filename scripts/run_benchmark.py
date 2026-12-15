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
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import RNA

from src.config import CASE_SEED, SPLIT_SEED, get_config
from src.dataset_processing import compute_numeric_summary
from src.mutation_analysis import (
    MUTATION_SCAN_COLUMNS,
    RECOVERY_CASE_COLUMNS,
    apply_mutations,
    assign_cohort_split,
    build_cases,
    scan_mutations,
    select_initiating_mutations,
    validate_and_join_profiles,
    validate_scan_rows,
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_integral_length(value, expected_len: int) -> bool:
    if value is None or pd.isna(value) or isinstance(value, (bool, str, bytes)):
        return False
    if not isinstance(value, numbers.Real):
        return False
    num = float(value)
    if not math.isfinite(num) or not num.is_integer():
        return False
    return int(num) == expected_len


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
            if fa is not None and not pd.isna(fa):
                if not isinstance(fa, str) or len(fa) != len(seq):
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
    tmp.write_text(text, encoding="utf-8")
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
        try:
            pred = folder(seq)
            ann_pairs = parse_pairs(ann_ss)
            pred_pairs = parse_pairs(pred["structure"])
            cmp_res = compare_pairs(ann_pairs, pred_pairs)
            rows.append(
                {
                    "rna_id": rna_id,
                    "reference_mfe_structure": pred["structure"],
                    "reference_mfe_energy": float(pred["mfe"]),
                    "annotated_distance": int(cmp_res["distance"]),
                    "annotated_f1": float(cmp_res["f1"]),
                    "fold_status": "ok",
                    "error": None,
                }
            )
        except Exception as exc:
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

    md = make_model()
    model_settings = {
        "temperature": float(md.temperature),
        "dangles": int(md.dangles),
        "circ": int(md.circ),
        "noGU": int(md.noGU),
        "noLP": int(md.noLP),
        "salt": float(md.salt) if hasattr(md, "salt") else None,
    }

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


def _build_expected_case_schedule(eligible_df: pd.DataFrame, manifest_df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    split_map = dict(zip(manifest_df["rna_id"], manifest_df["split"]))
    rows = []
    for _, row in eligible_df.sort_values("rna_id").iterrows():
        rid = row["rna_id"]
        seq = row["sequence"]
        target_ss = row["reference_mfe_structure"]
        (p_pos, p_alt), (u_pos, u_alt) = select_initiating_mutations(rid, seq, target_ss, CASE_SEED)
        for label, pos0, alt_base, is_paired in (
            ("paired", p_pos, p_alt, True),
            ("unpaired", u_pos, u_alt, False),
        ):
            rows.append(
                {
                    "case_id": f"{rid}:{label}",
                    "rna_id": rid,
                    "split": split_map[rid],
                    "target_kind": "mfe_reference",
                    "reference_sequence": seq,
                    "target_structure": target_ss,
                    "initiating_position": pos0 + 1,
                    "ref_base": seq[pos0],
                    "alt_base": alt_base,
                    "modified_sequence": apply_mutations(seq, [(pos0, alt_base)]),
                    "protected_positions": json.dumps([pos0 + 1]),
                    "paired_in_mfe": is_paired,
                }
            )
    sched_df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    payload = [
        [r["case_id"], int(r["initiating_position"]), r["ref_base"], r["alt_base"]]
        for _, r in sched_df.iterrows()
    ]
    sched_hash = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()
    return sched_df, sched_hash


def _try_reuse_frozen_cases(
    out_dir: Path,
    report_dir: Path,
    curated_sha256: str,
    profile_sha256: str,
    manifest_df: pd.DataFrame,
    expected_sched: pd.DataFrame,
    expected_sched_hash: str,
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
    if (
        existing_summary.get("input_dataset_sha256") != curated_sha256
        or existing_summary.get("reference_profile_sha256") != profile_sha256
        or existing_summary.get("viennarna_version") != RNA.__version__
        or existing_summary.get("split_manifest_sha256") != _sha256_file(manifest_path)
        or existing_summary.get("recovery_cases_sha256") != _sha256_file(cases_path)
        or existing_summary.get("split", {}).get("split_seed") != SPLIT_SEED
        or existing_summary.get("setup", {}).get("case_seed") != CASE_SEED
        or existing_summary.get("setup", {}).get("schedule_hash") != expected_sched_hash
    ):
        raise ValueError(
            f"Existing frozen case artifacts in {out_dir} do not match current inputs/provenance; "
            "use a separate --out / --report-dir directory."
        )

    existing_m = pd.read_csv(manifest_path)
    if not existing_m.equals(manifest_df):
        raise ValueError(f"Existing split_manifest.csv in {out_dir} differs; use a separate --out directory.")

    existing_c = pd.read_parquet(cases_path)
    if list(existing_c.columns) != RECOVERY_CASE_COLUMNS or len(existing_c) != len(expected_sched):
        raise ValueError(f"Existing recovery_cases.parquet in {out_dir} has invalid schema or row count; use a separate --out directory.")

    sched_cols = list(expected_sched.columns)
    for col in sched_cols:
        if list(existing_c[col]) != list(expected_sched[col]):
            raise ValueError(f"Existing recovery_cases.parquet column {col!r} differs; use a separate --out directory.")

    for idx, row in existing_c.iterrows():
        status = row["setup_status"]
        if status == "ok":
            ss = row["initial_structure"]
            if not isinstance(ss, str) or len(ss) != len(row["modified_sequence"]):
                raise ValueError(f"Invalid initial_structure in existing case {row['case_id']}")
            target_pairs = parse_pairs(row["target_structure"])
            seed_pairs = parse_pairs(ss)
            cmp_res = compare_pairs(target_pairs, seed_pairs)
            if pd.isna(row["initial_distance"]) or int(row["initial_distance"]) != cmp_res["distance"]:
                raise ValueError(f"Mismatched initial_distance in existing case {row['case_id']}")
            if pd.isna(row["initial_f1"]) or abs(float(row["initial_f1"]) - cmp_res["f1"]) > 1e-12:
                raise ValueError(f"Mismatched initial_f1 in existing case {row['case_id']}")
            if pd.isna(row["initial_mfe"]) or not math.isfinite(float(row["initial_mfe"])):
                raise ValueError(f"Invalid initial_mfe in existing case {row['case_id']}")
        elif status == "setup_error":
            if any(not pd.isna(row[c]) for c in ("initial_structure", "initial_distance", "initial_f1", "initial_mfe")):
                raise ValueError(f"Non-null metrics on setup_error in existing case {row['case_id']}")
        else:
            raise ValueError(f"Invalid setup_status {status!r} in existing case {row['case_id']}")

    return {
        "manifest_path": str(manifest_path),
        "cases_path": str(cases_path),
        "summary_path": str(summary_path),
        "summary": existing_summary,
        "reused": True,
    }


def run_cases(data_path: Path, out_dir: Path, report_dir: Path, folder=None) -> dict:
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
    eligible = joined[joined["recovery_eligible"]].reset_index(drop=True)
    manifest_df, split_summary = assign_cohort_split(eligible)
    expected_sched, expected_sched_hash = _build_expected_case_schedule(eligible, manifest_df)

    reused = _try_reuse_frozen_cases(
        out_dir, report_dir, curated_sha256, profile_sha256, manifest_df, expected_sched, expected_sched_hash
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
    _atomic_write_text(manifest_df.to_csv(index=False), manifest_path)
    _atomic_write_parquet(cases_df, cases_path)

    summary = {
        "input_dataset_sha256": curated_sha256,
        "reference_profile_sha256": profile_sha256,
        "viennarna_version": RNA.__version__,
        "split_manifest_sha256": _sha256_file(manifest_path),
        "recovery_cases_sha256": _sha256_file(cases_path),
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


def _git_head_or_none() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _build_sensitivity_run_config(
    *,
    data_path: Path,
    profile_path: Path,
    scheduled_df: pd.DataFrame,
    batch_size: int,
    workers: int,
    scan_dir: Path,
    command_str: str,
) -> tuple[dict, str]:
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

    md = make_model()
    model_settings = {
        "temperature": float(md.temperature),
        "dangles": int(md.dangles),
        "circ": int(md.circ),
        "noGU": int(md.noGU),
        "noLP": int(md.noLP),
        "salt": float(md.salt) if hasattr(md, "salt") else None,
    }
    source_files = ["src/config.py", "src/structure_analysis.py", "src/mutation_analysis.py", "scripts/run_benchmark.py"]
    source_hashes = {p: _sha256_file(Path(p)) for p in source_files if Path(p).is_file()}

    split_path = data_path.parent / "split_manifest.csv"
    cases_path = data_path.parent / "recovery_cases.parquet"
    identity = {
        "task": "sensitivity",
        "guide_version": "V2.0",
        "input_dataset_sha256": _sha256_file(data_path),
        "reference_profile_sha256": _sha256_file(profile_path),
        "split_manifest_sha256": _sha256_file(split_path) if split_path.is_file() else None,
        "recovery_cases_sha256": _sha256_file(cases_path) if cases_path.is_file() else None,
        "schedule_hash": schedule_hash,
        "n_scheduled_rnas": int(len(scheduled_df)),
        "total_expected_rows": int((scheduled_df["sequence"].str.len() * 3).sum()),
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
        "model_settings": model_settings,
        "source_hashes": source_hashes,
    }
    config_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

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


def _validate_completed_batch(
    batch_parquet: Path,
    meta_path: Path,
    batch_df_expected: pd.DataFrame,
    batch_idx: int,
    config_hash: str,
) -> dict:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_rows = int((batch_df_expected["sequence"].str.len() * 3).sum())
    if meta.get("config_hash") != config_hash:
        raise ValueError(f"Batch {batch_idx} metadata config_hash mismatch at {meta_path}")
    if meta.get("batch_index") != batch_idx or meta.get("n_rnas") != len(batch_df_expected) or meta.get("n_rows") != expected_rows:
        raise ValueError(f"Batch {batch_idx} metadata count mismatch at {meta_path}")
    if not batch_parquet.is_file():
        raise ValueError(f"Completed batch metadata {meta_path} missing Parquet file {batch_parquet}")
    actual_sha = _sha256_file(batch_parquet)
    if actual_sha != meta.get("parquet_sha256"):
        raise ValueError(f"Corrupted batch file {batch_parquet}: SHA-256 mismatch")

    df = pd.read_parquet(batch_parquet)
    if list(df.columns) != MUTATION_SCAN_COLUMNS or len(df) != expected_rows:
        raise ValueError(f"Corrupted batch schema/row count at {batch_parquet}")

    grouped = {rid: grp for rid, grp in df.groupby("rna_id", sort=False)}
    for _, rna_row in batch_df_expected.iterrows():
        rid = rna_row["rna_id"]
        if rid not in grouped:
            raise ValueError(f"Missing RNA {rid} in completed batch {batch_parquet}")
        sa = rna_row["structural_annotation"] if "structural_annotation" in rna_row and not pd.isna(rna_row["structural_annotation"]) else None
        validate_scan_rows(
            grouped[rid],
            rna_row["sequence"],
            rna_row["reference_mfe_structure"],
            rna_id=rid,
            structural_annotation=sa,
        )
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
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    profile_path = data_path.parent / "reference_folds.parquet"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Reference profile file not found next to --data: {profile_path}")

    curated_df = pd.read_parquet(data_path)
    _validate_curated_input(curated_df)
    profiles_df = pd.read_parquet(profile_path)
    joined, _ = validate_and_join_profiles(curated_df, profiles_df)

    failed_refs = joined[joined["fold_status"] != "ok"]["rna_id"].tolist()
    scheduled_df = joined[joined["fold_status"] == "ok"].sort_values("rna_id").reset_index(drop=True)
    if scheduled_df.empty:
        raise RuntimeError("No successful reference folds available for sensitivity scan")

    n_batches = math.ceil(len(scheduled_df) / batch_size)
    if batch_index is not None and batch_index >= n_batches:
        raise ValueError(f"batch_index {batch_index} out of range [0, {n_batches - 1}]")

    scan_dir = out_dir / "mutation_scan.parquet"
    batches_dir = run_dir / "batches"
    run_config_path = run_dir / "run_config.json"

    cmd_str = " ".join(sys.argv)
    run_config, config_hash = _build_sensitivity_run_config(
        data_path=data_path,
        profile_path=profile_path,
        scheduled_df=scheduled_df,
        batch_size=batch_size,
        workers=workers,
        scan_dir=scan_dir,
        command_str=cmd_str,
    )

    if run_config_path.exists():
        existing_cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RiboMend profile, case setup, and sensitivity scan tasks.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["profile", "cases", "sensitivity"],
        help="Benchmark task to run.",
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for processed files.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("internal/experiment_logs/profiling"),
        help="Directory for profile/cases internal summaries and figures.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("internal/experiment_logs/sensitivity"),
        help="Directory for sensitivity run_config.json and batch metadata.",
    )
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for sensitivity task (>= 1).")
    parser.add_argument("--batch-size", type=int, default=100, help="RNAs per batch for sensitivity task (>= 1).")
    parser.add_argument("--batch-index", type=int, default=None, help="Optional zero-based batch index to execute.")
    parser.add_argument("--resume", action="store_true", help="Resume sensitivity scan skipping verified batches.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.task == "profile":
            res = run_profile(args.data, args.out, args.report_dir)
            s = res["summary"]
            print(
                f"Profiled {s['n_scheduled']} RNAs: ok={s['n_ok']}, error={s['n_error']}, "
                f"all_dot={s['n_all_dot_mfe']}, runtime={s['runtime_seconds']:.2f}s"
            )
        elif args.task == "cases":
            res = run_cases(args.data, args.out, args.report_dir)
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
                args.run_dir,
                workers=args.workers,
                batch_size=args.batch_size,
                batch_index=args.batch_index,
                resume=args.resume,
            )
            print(
                f"Sensitivity scan: scheduled={res['n_scheduled_rnas']} RNAs, batches={res['n_batches']}, "
                f"completed={res['completed_batches']}, skipped={res['skipped_batches']}, "
                f"elapsed={res['elapsed_seconds']:.2f}s"
            )
    except Exception as exc:
        print(f"Error running {args.task} task: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
