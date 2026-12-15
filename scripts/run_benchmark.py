"""Run RiboMend reference folding profile and recovery case setup tasks."""

import argparse
from collections import Counter
import hashlib
import json
import math
import numbers
import os
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import RNA

from src.dataset_processing import compute_numeric_summary
from src.mutation_analysis import assign_cohort_split, build_cases, validate_and_join_profiles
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


def _plot_reference_agreement(
    norm_distances: pd.Series,
    f1_values: pd.Series,
    out_path: Path,
) -> None:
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


def run_profile(
    data_path: Path,
    out_dir: Path,
    report_dir: Path,
    folder=None,
) -> dict:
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

    for rna_id, seq, ann_ss in zip(
        curated_df["rna_id"],
        curated_df["sequence"],
        curated_df["annotated_structure"],
    ):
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


def _check_existing_manifests(out_dir: Path, manifest_df: pd.DataFrame, cases_df: pd.DataFrame) -> None:
    manifest_path = out_dir / "split_manifest.csv"
    cases_path = out_dir / "recovery_cases.parquet"
    if manifest_path.exists():
        existing_m = pd.read_csv(manifest_path)
        if not existing_m.equals(manifest_df):
            raise ValueError(f"Existing split_manifest.csv at {manifest_path} differs from new split")
    if cases_path.exists():
        existing_c = pd.read_parquet(cases_path)
        cols = ["case_id", "rna_id", "split", "target_kind", "target_structure", "initiating_position", "ref_base", "alt_base"]
        if list(existing_c.columns) != list(cases_df.columns) or not existing_c[cols].astype(str).equals(cases_df[cols].astype(str)):
            raise ValueError(f"Existing recovery_cases.parquet at {cases_path} differs from frozen schedule")


def run_cases(
    data_path: Path,
    out_dir: Path,
    report_dir: Path,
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
    eligible = joined[joined["recovery_eligible"]].reset_index(drop=True)
    manifest_df, split_summary = assign_cohort_split(eligible)
    cases_df, setup_summary = build_cases(curated_df, profiles_df, manifest_df, folder=folder)
    runtime_seconds = time.perf_counter() - start_t

    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    _check_existing_manifests(out_dir, manifest_df, cases_df)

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
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run RiboMend reference folding and recovery case setup.")
    parser.add_argument("--task", type=str, required=True, choices=["profile", "cases"], help="Benchmark task to run.")
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for processed files.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=Path("internal/experiment_logs/profiling"),
        help="Directory for internal summary JSON and figures.",
    )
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
            print(
                f"Built {s['n_scheduled_cases']} cases ({sp['actual_development']} dev / {sp['actual_evaluation']} eval RNAs): "
                f"ok={s['n_setup_ok']}, error={s['n_setup_error']}, d0_zero={s['n_already_matches']}, "
                f"needs_recovery={s['n_needs_recovery']}, runtime={res['summary']['runtime_seconds']:.2f}s"
            )
    except Exception as exc:
        print(f"Error running {args.task} task: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
