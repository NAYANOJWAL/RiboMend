"""Generate dataset and mutation sensitivity statistics and figures."""

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import RNA

from scripts.run_benchmark import (
    _atomic_write_parquet,
    _atomic_write_text,
    _sha256_file,
    build_sensitivity_schedule,
    get_model_settings,
    run_cases,
    validate_sensitivity_batch,
    validate_sensitivity_run_config,
)
from src.dataset_processing import KNOWN_REGION_LABELS, compute_dataset_statistics
from src.mutation_analysis import (
    _is_finite_real,
    apply_mutations,
    compute_per_rna_scan_summary,
    compute_sensitivity_aggregates,
    length_bin_label,
    scan_mutations,
    validate_scan_rows,
    validate_split_manifest,
)
from src.structure_analysis import fold_mfe, parse_pairs

NAVY = "#1B365D"
TEAL = "#008080"
BASES = ("A", "C", "G", "U")
SYN_HEATMAP_SEQ = "GGGCGCGC" + ("A" * 14) + "GCGCGCCC"

FILTER_LABELS = {
    "raw_dataset": "Raw dataset",
    "missing_required_fields": "Required fields",
    "invalid_sequence_alphabet": "ACGU alphabet",
    "unequal_annotation_lengths": "Equal lengths",
    "invalid_structure_syntax": "Dot-bracket syntax",
    "invalid_pairs_or_unpaired": "Valid pairs & span",
    "length_out_of_range": "Length 30–120 nt",
    "exact_duplicate": "Exact duplicates",
    "conflicting_id": "Conflicting IDs",
    "conflicting_structure_for_sequence": "Conflicting structures",
    "repeated_sequence_deduplication": "Unique sequence",
}


def _clean_axes(ax: plt.Axes, grid_axis: str) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color="#E2E8F0", linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)


def plot_curation_retention(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot remaining RNA records after each ordered curation filter."""
    if summary_df.empty:
        raise ValueError("dataset_summary.csv is empty")

    raw_count = int(summary_df.iloc[0]["n_before"])
    names = ["raw_dataset"] + summary_df["filter_name"].tolist()
    counts = [raw_count] + summary_df["n_after"].astype(int).tolist()
    labels = [FILTER_LABELS.get(n, n) for n in names]

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    _clean_axes(ax, "x")

    y_pos = list(range(len(counts)))
    colors = [NAVY] * (len(counts) - 1) + [TEAL]
    bars = ax.barh(y_pos, counts, color=colors, height=0.62)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, raw_count * 1.15)
    ax.set_xlabel("Remaining RNA records", fontsize=11, fontweight="bold")
    ax.set_title("Dataset Curation", fontsize=13, fontweight="bold", color=NAVY, pad=10)

    for idx, (bar, count) in enumerate(zip(bars, counts)):
        ax.text(
            bar.get_width() + raw_count * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold" if idx in (0, len(counts) - 1) else "normal",
            color="#1A202C",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_dataset_distribution(curated_df: pd.DataFrame, stats: dict, out_path: Path) -> None:
    """Plot sequence length (10-nt bins) and GC content (%) distributions."""
    n_curated = len(curated_df)
    if n_curated == 0:
        raise ValueError("Curated dataset is empty")

    fig, (ax_len, ax_gc) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    _clean_axes(ax_len, "y")
    ax_len.hist(curated_df["length"], bins=range(30, 121, 10), color=NAVY, edgecolor="white", linewidth=0.8)
    med_len = stats["length"]["median"]
    ax_len.axvline(med_len, color=TEAL, linestyle="--", linewidth=1.8, label=f"Median: {med_len:.0f} nt")
    ax_len.set_xticks(range(30, 121, 10))
    ax_len.set_xlabel("Sequence length (nt)", fontsize=11, fontweight="bold")
    ax_len.set_ylabel("RNA count", fontsize=11, fontweight="bold")
    ax_len.set_title(f"Sequence Length (n = {n_curated:,})", fontsize=12, fontweight="bold", color=NAVY)
    ax_len.legend(frameon=False, fontsize=10)

    _clean_axes(ax_gc, "y")
    gc_pct = curated_df["gc_fraction"] * 100.0
    ax_gc.hist(gc_pct, bins=range(0, 101, 5), color=TEAL, edgecolor="white", linewidth=0.8)
    med_gc_pct = stats["gc_fraction"]["median"] * 100.0
    ax_gc.axvline(med_gc_pct, color=NAVY, linestyle="--", linewidth=1.8, label=f"Median: {med_gc_pct:.1f}%")
    ax_gc.set_xlim(0, 100)
    ax_gc.set_xticks(range(0, 101, 20))
    ax_gc.set_xlabel("GC content (%)", fontsize=11, fontweight="bold")
    ax_gc.set_ylabel("RNA count", fontsize=11, fontweight="bold")
    ax_gc.set_title(f"GC Content (n = {n_curated:,})", fontsize=12, fontweight="bold", color=NAVY)
    ax_gc.legend(frameon=False, fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_dataset_results(data_path: Path, summary_path: Path, out_dir: Path, stats_path: Path) -> dict:
    """Compute exploratory statistics and write the two dataset figures."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Dataset summary CSV not found: {summary_path}")

    curated_df = pd.read_parquet(data_path)
    summary_df = pd.read_csv(summary_path)
    stats = compute_dataset_statistics(curated_df)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(json.dumps(stats, indent=2), stats_path)

    figures_dir = out_dir / "figures"
    retention_fig = figures_dir / "curation_retention.png"
    dist_fig = figures_dir / "dataset_distribution.png"
    plot_curation_retention(summary_df, retention_fig)
    plot_dataset_distribution(curated_df, stats, dist_fig)

    return {
        "n_curated": stats["n_curated"],
        "retention_figure": str(retention_fig),
        "distribution_figure": str(dist_fig),
    }


def build_heatmap_matrix(
    scan_rows: list[dict] | pd.DataFrame,
    sequence: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 4 x L D/L matrix (rows A,C,G,U) plus original-base and failed-cell masks."""
    seq_len = len(sequence)
    matrix = np.full((4, seq_len), np.nan, dtype=float)
    orig_mask = np.zeros((4, seq_len), dtype=bool)
    fail_mask = np.zeros((4, seq_len), dtype=bool)
    base_to_row = {b: idx for idx, b in enumerate(BASES)}

    for col_idx, ref_base in enumerate(sequence):
        orig_mask[base_to_row[ref_base], col_idx] = True

    rows = scan_rows.to_dict(orient="records") if isinstance(scan_rows, pd.DataFrame) else list(scan_rows)
    for row in rows:
        pos = int(row["position"])
        col_idx = pos - 1
        row_idx = base_to_row[row["alt_base"]]
        if row["fold_status"] == "ok":
            matrix[row_idx, col_idx] = float(row["distance"]) / seq_len
        else:
            fail_mask[row_idx, col_idx] = True

    return matrix, orig_mask, fail_mask


def plot_mutation_sensitivity(
    heatmap_rows: list[dict],
    heatmap_seq: str,
    per_rna_df: pd.DataFrame,
    agg_details: dict,
    out_path: Path,
) -> None:
    """Plot 2-panel figure: synthetic 4 x L heatmap (left) and paired vs unpaired sensitivity (right)."""
    matrix, orig_mask, _ = build_heatmap_matrix(heatmap_rows, heatmap_seq)
    both_df = per_rna_df.dropna(subset=["within_rna_diff"])
    n_both = len(both_df)
    if n_both == 0:
        raise ValueError("No RNAs with valid paired and unpaired mutations for sensitivity figure")

    fig, (ax_hm, ax_box) = plt.subplots(
        1,
        2,
        figsize=(13.5, 4.9),
        dpi=300,
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )
    fig.patch.set_facecolor("white")

    # Left: 4 x L heatmap on the approved 30-nt synthetic sequence.
    ax_hm.set_facecolor("white")
    seq_len = len(heatmap_seq)
    vmax = float(np.nanmax(matrix)) if np.isfinite(matrix).any() else 1.0
    vmax = max(vmax, 0.1)

    cmap = plt.get_cmap("YlGnBu").with_extremes(bad="white")
    valid_masked = np.ma.masked_where(np.isnan(matrix), matrix)
    im = ax_hm.imshow(valid_masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")

    # Overlay original base cells in grey; failed cells remain white (background).
    grey_overlay = np.ma.masked_where(~orig_mask, np.ones_like(matrix))
    ax_hm.imshow(grey_overlay, aspect="auto", cmap=ListedColormap(["#CBD5E1"]), vmin=0, vmax=1, interpolation="nearest")

    ax_hm.set_yticks(range(4))
    ax_hm.set_yticklabels(list(BASES), fontsize=10.5, fontweight="bold")
    xticks = [0] + [p - 1 for p in range(5, seq_len + 1, 5)]
    ax_hm.set_xticks(xticks)
    ax_hm.set_xticklabels([str(x + 1) for x in xticks], fontsize=9.5)
    ax_hm.set_xlabel("Position (1-based)", fontsize=11, fontweight="bold")
    ax_hm.set_ylabel("Mutant base", fontsize=11, fontweight="bold")
    ax_hm.set_title(
        f"30-nt Synthetic Illustrative Heatmap (n = {len(heatmap_rows)} edits)",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.04, pad=0.03)
    cbar.set_label("Normalized distance (D/L)", fontsize=10)
    ax_hm.legend(
        handles=[
            Patch(facecolor="#CBD5E1", edgecolor="#94A3B8", label="Original base"),
            Patch(facecolor="white", edgecolor="#94A3B8", label="Failed fold (blank)"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=False,
        fontsize=9,
    )

    # Right: Cohort paired vs unpaired RNA-level mean D/L (RNAs with both groups valid).
    _clean_axes(ax_box, "y")
    paired_vals = both_df["paired_mean_norm_distance"].to_numpy(dtype=float)
    unpaired_vals = both_df["unpaired_mean_norm_distance"].to_numpy(dtype=float)
    bp = ax_box.boxplot(
        [paired_vals, unpaired_vals],
        tick_labels=["Paired sites\n(MFE)", "Unpaired sites\n(MFE)"],
        patch_artist=True,
        widths=0.45,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#1A202C", "markersize": 5.5},
        medianprops={"color": "white", "linewidth": 1.8},
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.25, "markeredgecolor": "#64748B"},
    )
    bp["boxes"][0].set_facecolor(NAVY)
    bp["boxes"][1].set_facecolor(TEAL)
    for box in bp["boxes"]:
        box.set_edgecolor("#1A202C")
        box.set_linewidth(1.0)

    eff = agg_details["within_rna_paired_effect"]
    diff_m = eff["mean_difference"]
    ci_l, ci_h = eff["ci_95_low"], eff["ci_95_high"]
    subtitle = f"mean \u0394 = {diff_m:+.4f}" if diff_m is not None else ""
    if ci_l is not None and ci_h is not None:
        subtitle += f" (95% CI [{ci_l:+.4f}, {ci_h:+.4f}])"
    ax_box.set_ylabel("Per-RNA mean D/L", fontsize=11, fontweight="bold")
    ax_box.set_title(
        f"Cohort Paired vs. Unpaired (n = {n_both:,} RNAs)\n{subtitle}",
        fontsize=11,
        fontweight="bold",
        color=NAVY,
        pad=8,
    )
    ax_box.tick_params(axis="x", labelsize=10.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _load_verified_sensitivity_bundle(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
    *,
    allow_historical: bool = True,
    producer_commit: str | None = None,
) -> dict[str, Any]:
    """Validate schedule, provenance, batch completeness, hashes, and every 3L key/metric."""
    sched_info = build_sensitivity_schedule(data_path)
    run_cfg_path = input_dir / "run_config.json"
    if not run_cfg_path.is_file():
        raise FileNotFoundError(f"Sensitivity run_config.json not found: {run_cfg_path}")
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))

    provenance = validate_sensitivity_run_config(
        run_cfg,
        sched_info,
        allow_historical=allow_historical,
        input_dir=input_dir,
        producer_commit=producer_commit,
    )

    scheduled_df = sched_info["scheduled_df"]
    n_rnas = sched_info["n_scheduled_rnas"]
    batch_size = int(run_cfg["batch_size"])
    n_batches = math.ceil(n_rnas / batch_size)
    config_hash = provenance["config_hash"]

    scan_dir = data_dir / "mutation_scan.parquet"
    batches_dir = input_dir / "batches"
    if not scan_dir.is_dir():
        raise FileNotFoundError(f"Scan directory not found: {scan_dir}")
    if not batches_dir.is_dir():
        raise FileNotFoundError(f"Batches metadata directory not found: {batches_dir}")

    expected_parquets = {f"batch_{i:04d}.parquet" for i in range(n_batches)}
    actual_parquets = {p.name for p in scan_dir.glob("*.parquet")}
    if actual_parquets != expected_parquets:
        raise ValueError(
            f"Incomplete or unexpected batches in {scan_dir}: "
            f"missing={sorted(expected_parquets - actual_parquets)[:5]}, "
            f"extra={sorted(actual_parquets - expected_parquets)[:5]}"
        )

    expected_metas = {f"batch_{i:04d}.json" for i in range(n_batches)}
    actual_metas = {p.name for p in batches_dir.glob("*.json")}
    if actual_metas != expected_metas:
        raise ValueError(
            f"Incomplete or unexpected batch metadata in {batches_dir}: "
            f"missing={sorted(expected_metas - actual_metas)[:5]}, "
            f"extra={sorted(actual_metas - expected_metas)[:5]}"
        )

    frames: list[pd.DataFrame] = []
    batch_metas: list[dict[str, Any]] = []
    batch_hashes: dict[str, dict[str, str]] = {}
    for idx in range(n_batches):
        batch_df_expected = scheduled_df.iloc[idx * batch_size : (idx + 1) * batch_size].reset_index(drop=True)
        meta_path = batches_dir / f"batch_{idx:04d}.json"
        pq_path = scan_dir / f"batch_{idx:04d}.parquet"
        meta, df = validate_sensitivity_batch(pq_path, meta_path, batch_df_expected, idx, config_hash)
        frames.append(df)
        batch_metas.append(meta)
        batch_hashes[f"batch_{idx:04d}"] = {
            "parquet_sha256": meta["parquet_sha256"],
            "metadata_sha256": _sha256_file(meta_path),
        }

    scan_df = pd.concat(frames, ignore_index=True)
    if len(scan_df) != sched_info["total_expected_rows"]:
        raise ValueError(f"Expected {sched_info['total_expected_rows']} total scan rows, got {len(scan_df)}")

    return {
        "sched_info": sched_info,
        "provenance": provenance,
        "run_cfg": run_cfg,
        "run_config_sha256": _sha256_file(run_cfg_path),
        "batch_metas": batch_metas,
        "batch_hashes": batch_hashes,
        "scan_df": scan_df,
    }


def load_verified_sensitivity_batches(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
    *,
    allow_historical: bool = True,
    producer_commit: str | None = None,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Validate schedule, provenance, hashes, and every 3L key/metric for sensitivity batches."""
    bundle = _load_verified_sensitivity_bundle(
        data_path,
        input_dir,
        data_dir,
        allow_historical=allow_historical,
        producer_commit=producer_commit,
    )
    return bundle["scan_df"], bundle["run_cfg"], bundle["batch_metas"]


def generate_sensitivity_results(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    allow_historical: bool = True,
    producer_commit: str | None = None,
) -> dict:
    """Aggregate verified sensitivity batches into per-RNA Parquet, public CSV, figure, and JSON."""
    t0 = time.perf_counter()
    bundle = _load_verified_sensitivity_bundle(
        data_path,
        input_dir,
        data_dir,
        allow_historical=allow_historical,
        producer_commit=producer_commit,
    )
    sched_info = bundle["sched_info"]
    provenance = bundle["provenance"]
    run_cfg = bundle["run_cfg"]
    batch_metas = bundle["batch_metas"]
    scan_df = bundle["scan_df"]
    curated_df = sched_info["curated_df"]
    profiles_df = sched_info["profiles_df"]

    per_rna_df, group_counts = compute_per_rna_scan_summary(scan_df, curated_df, profiles_df)
    per_rna_path = data_dir / "mutation_scan_summary.parquet"
    _atomic_write_parquet(per_rna_df, per_rna_path)

    summary_df, agg_details = compute_sensitivity_aggregates(scan_df, per_rna_df, curated_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "mutation_impact_summary.csv"
    _atomic_write_text(summary_df.to_csv(index=False, lineterminator="\n"), csv_path)

    # Compute independent approved 30-nt synthetic illustrative heatmap under pinned model.
    heatmap_rows = scan_mutations(SYN_HEATMAP_SEQ, rna_id="synthetic_30nt")
    heatmap_path = input_dir / "synthetic_heatmap_scan.json"
    _atomic_write_text(json.dumps(heatmap_rows, indent=2, allow_nan=False), heatmap_path)

    fig_path = out_dir / "figures" / "mutation_sensitivity.png"
    plot_mutation_sensitivity(heatmap_rows, SYN_HEATMAP_SEQ, per_rna_df, agg_details, fig_path)

    total_scan_runtime = sum(float(m.get("elapsed_seconds", 0.0)) for m in batch_metas)
    agg_elapsed = time.perf_counter() - t0

    n_valid = int(agg_details["overall_micro"]["n_valid"])
    n_dis = int(agg_details["overall_micro"]["n_disruptive"])
    n_unchanged = n_valid - n_dis

    sens_summary = {
        "config_hash": run_cfg["config_hash"],
        "schedule_hash": run_cfg["schedule_hash"],
        "viennarna_version": run_cfg["viennarna_version"],
        "python_version": run_cfg["python_version"],
        "model_settings": run_cfg["model_settings"],
        "provenance": provenance,
        "input_hashes": {
            "curated_rna_parquet": run_cfg["input_dataset_sha256"],
            "reference_folds_parquet": run_cfg["reference_profile_sha256"],
            "split_manifest_csv": run_cfg.get("split_manifest_sha256"),
            "recovery_cases_parquet": run_cfg.get("recovery_cases_sha256"),
        },
        "counts": {
            "total_curated_rnas": int(len(curated_df)),
            "scheduled_rnas": int(run_cfg["n_scheduled_rnas"]),
            "excluded_failed_reference_rnas": int(len(curated_df) - run_cfg["n_scheduled_rnas"]),
            "n_batches": len(batch_metas),
            "expected_mutations": int(run_cfg["total_expected_rows"]),
            "actual_rows": int(len(scan_df)),
            "successful_mutations": n_valid,
            "failed_mutations": int(agg_details["overall_micro"]["n_failed"]),
            "disruptive_mutations": n_dis,
            "unchanged_mutations": n_unchanged,
            "rna_paired_group_counts": group_counts,
        },
        "scan_batch_sum_seconds": float(total_scan_runtime),
        "aggregation_seconds": float(agg_elapsed),
        "aggregates": agg_details,
        "outputs": {
            "per_rna_summary_parquet": str(per_rna_path),
            "public_summary_csv": str(csv_path),
            "public_summary_csv_sha256": _sha256_file(csv_path),
            "public_figure_png": str(fig_path),
            "public_figure_png_sha256": _sha256_file(fig_path),
            "synthetic_heatmap_json": str(heatmap_path),
        },
        "limitations": [
            "Single-substitution MFE sensitivity under ViennaRNA 2.7.2 (37 C, dangles=2, linear, noGU=0, noLP=0); not biological function.",
            "Supported RNA scope restricted to 30-120 nt A/C/G/U nested structures; no pseudoknots.",
            "Left figure panel displays the independent 30-nt synthetic sequence to avoid redistributing dataset records.",
        ],
    }
    sens_summary_path = input_dir / "sensitivity_summary.json"
    _atomic_write_text(json.dumps(sens_summary, indent=2, allow_nan=False), sens_summary_path)

    return {
        "n_rows": int(len(scan_df)),
        "csv_path": str(csv_path),
        "figure_path": str(fig_path),
        "summary_path": str(sens_summary_path),
    }


def _compare_dataframes_strict(actual: pd.DataFrame, saved: pd.DataFrame, name: str, tol: float = 1e-12) -> float:
    """Compare recomputed and saved DataFrames strictly with floating-point tolerance."""
    if list(actual.columns) != list(saved.columns):
        raise ValueError(f"{name} columns mismatch: {list(actual.columns)} vs {list(saved.columns)}")
    if len(actual) != len(saved):
        raise ValueError(f"{name} row count mismatch: {len(actual)} vs {len(saved)}")

    max_float_diff = 0.0
    for col in actual.columns:
        s1 = actual[col].reset_index(drop=True)
        s2 = saved[col].reset_index(drop=True)
        if pd.api.types.is_float_dtype(s1) or pd.api.types.is_float_dtype(s2):
            for idx, (v1, v2) in enumerate(zip(s1, s2)):
                n1, n2 = pd.isna(v1), pd.isna(v2)
                if n1 != n2:
                    raise ValueError(f"{name} null mismatch in column {col!r} at row {idx}: {v1!r} vs {v2!r}")
                if not n1:
                    diff = abs(float(v1) - float(v2))
                    if diff > tol:
                        raise ValueError(f"{name} numeric mismatch in {col!r} row {idx}: {v1} vs {v2} (diff={diff})")
                    max_float_diff = max(max_float_diff, diff)
        else:
            for idx, (v1, v2) in enumerate(zip(s1, s2)):
                n1, n2 = pd.isna(v1), pd.isna(v2)
                if n1 != n2:
                    raise ValueError(f"{name} null mismatch in column {col!r} at row {idx}: {v1!r} vs {v2!r}")
                if not n1 and v1 != v2:
                    raise ValueError(f"{name} value mismatch in column {col!r} row {idx}: {v1!r} vs {v2!r}")
    return max_float_diff


def _compare_json_trees_strict(a: Any, b: Any, path: str = "root", tol: float = 1e-12) -> float:
    max_diff = 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            raise ValueError(f"JSON key mismatch at {path}: {sorted(set(a.keys()) ^ set(b.keys()))}")
        for k in a:
            max_diff = max(max_diff, _compare_json_trees_strict(a[k], b[k], f"{path}.{k}", tol=tol))
        return max_diff
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"JSON list length mismatch at {path}")
        for idx, (x, y) in enumerate(zip(a, b)):
            max_diff = max(max_diff, _compare_json_trees_strict(x, y, f"{path}[{idx}]", tol=tol))
        return max_diff
    if a is None or b is None:
        if a is not b:
            raise ValueError(f"JSON null mismatch at {path}: {a!r} vs {b!r}")
        return 0.0
    if isinstance(a, bool) or isinstance(b, bool):
        if a is not b:
            raise ValueError(f"JSON bool mismatch at {path}: {a!r} vs {b!r}")
        return 0.0
    if _is_finite_real(a) and _is_finite_real(b):
        diff = abs(float(a) - float(b))
        if diff > tol:
            raise ValueError(f"JSON float mismatch at {path}: {a!r} vs {b!r} (diff={diff})")
        return diff
    if a != b:
        raise ValueError(f"JSON value mismatch at {path}: {a!r} vs {b!r}")
    return 0.0


def validate_sensitivity_results(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    results_dir: Path = Path("results"),
    report_dir: Path = Path("internal/experiment_logs/profiling"),
    case_config_path: Path | None = None,
    producer_commit: str | None = None,
    refold_sample: int = 0,
) -> dict[str, Any]:
    """Read-only independent audit of a completed sensitivity experiment and public outputs."""
    if refold_sample < 0 or refold_sample > 15:
        raise ValueError("refold_sample must be between 0 and 15 inclusive")
    if out_dir.resolve() in (input_dir.resolve(), data_dir.resolve(), results_dir.resolve()):
        raise ValueError("Audit --out must be a separate private directory (never overwrite inputs or results)")

    t0 = time.perf_counter()
    bundle = _load_verified_sensitivity_bundle(
        data_path,
        input_dir,
        data_dir,
        allow_historical=True,
        producer_commit=producer_commit,
    )
    sched_info = bundle["sched_info"]
    provenance = bundle["provenance"]
    run_cfg = bundle["run_cfg"]
    batch_metas = bundle["batch_metas"]
    scan_df = bundle["scan_df"]
    curated_df = sched_info["curated_df"]
    profiles_df = sched_info["profiles_df"]
    scheduled_df = sched_info["scheduled_df"]

    # 1. Independent cross-check with RNA.bp_distance(), pair-set F1, delta_mfe, flags, and region labels.
    ref_lookup: dict[str, tuple[str, str, float, set[tuple[int, int]], set[int], str | None]] = {}
    for _, row in scheduled_df.iterrows():
        ref_ss = row["reference_mfe_structure"]
        ref_pairs = parse_pairs(ref_ss)
        paired_sites = {i for i, _ in ref_pairs} | {j for _, j in ref_pairs}
        sa = row["structural_annotation"] if "structural_annotation" in row and not pd.isna(row["structural_annotation"]) else None
        ref_lookup[row["rna_id"]] = (row["sequence"], ref_ss, float(row["reference_mfe_energy"]), ref_pairs, paired_sites, sa)

    bp_disc = 0
    f1_disc = 0
    delta_disc = 0
    paired_disc = 0
    region_disc = 0
    max_f1_diff = 0.0
    max_delta_diff = 0.0
    n_ok_rows = 0
    n_err_rows = 0
    failure_reasons: dict[str, int] = {}

    for rid, pos, alt_base, paired_flag, reg_lbl, mut_ss, mut_mfe, dist, f1_val, delta_val, status, err_msg in zip(
        scan_df["rna_id"],
        scan_df["position"],
        scan_df["alt_base"],
        scan_df["paired_in_mfe"],
        scan_df["region_label"],
        scan_df["mutated_structure"],
        scan_df["mutated_mfe"],
        scan_df["distance"],
        scan_df["f1"],
        scan_df["delta_mfe"],
        scan_df["fold_status"],
        scan_df["error"],
    ):
        seq, ref_ss, ref_e, ref_pairs, paired_sites, sa = ref_lookup[rid]
        pos_int = int(pos)
        if bool(paired_flag) != ((pos_int - 1) in paired_sites):
            paired_disc += 1
        exp_reg = sa[pos_int - 1] if (sa is not None and sa[pos_int - 1] in KNOWN_REGION_LABELS) else "unknown"
        if reg_lbl != exp_reg:
            region_disc += 1

        if status == "ok":
            n_ok_rows += 1
            if RNA.bp_distance(ref_ss, mut_ss) != int(dist):
                bp_disc += 1
            mut_pairs = parse_pairs(mut_ss)
            tp = len(ref_pairs & mut_pairs)
            total_p = len(ref_pairs) + len(mut_pairs)
            indep_f1 = (2.0 * tp / total_p) if total_p > 0 else 1.0
            f1_diff = abs(indep_f1 - float(f1_val))
            max_f1_diff = max(max_f1_diff, f1_diff)
            if f1_diff > 1e-12:
                f1_disc += 1
            delta_diff = abs((float(mut_mfe) - ref_e) - float(delta_val))
            max_delta_diff = max(max_delta_diff, delta_diff)
            if delta_diff > 1e-12:
                delta_disc += 1
        else:
            n_err_rows += 1
            msg = str(err_msg)
            failure_reasons[msg] = failure_reasons.get(msg, 0) + 1

    if any(c > 0 for c in (bp_disc, f1_disc, delta_disc, paired_disc, region_disc)):
        raise ValueError(
            f"Independent row audit discrepancies: bp={bp_disc}, f1={f1_disc}, "
            f"delta={delta_disc}, paired={paired_disc}, region={region_disc}"
        )

    # 2. Verify frozen split_manifest.csv and recovery_cases.parquet provenance (zero seed folds) and compare all case keys.
    split_path = data_dir / "split_manifest.csv"
    cases_path = data_dir / "recovery_cases.parquet"
    if not split_path.is_file() or not cases_path.is_file():
        raise FileNotFoundError(f"Expected split_manifest.csv and recovery_cases.parquet in {data_dir}")

    def _forbid_fold(_seq: str) -> dict:
        raise AssertionError("Zero new recovery seed folds are permitted during read-only audit")

    reused_cases = run_cases(
        data_path,
        data_dir,
        report_dir,
        case_config_path=case_config_path,
        folder=_forbid_fold,
    )
    if not reused_cases.get("reused"):
        raise AssertionError("Audit unexpectedly triggered case creation instead of read-only reuse")

    eligible_df = sched_info["joined_df"][sched_info["joined_df"]["recovery_eligible"]].reset_index(drop=True)
    split_df = validate_split_manifest(pd.read_csv(split_path), eligible_df)
    cases_df = pd.read_parquet(cases_path)

    scan_index: dict[tuple[str, int, str], tuple[str, bool, Any, Any, Any, Any, Any]] = {}
    for rid, pos, ref_b, alt_b, p_flag, mut_ss, mut_mfe, dist, f1_val, status in zip(
        scan_df["rna_id"],
        scan_df["position"],
        scan_df["ref_base"],
        scan_df["alt_base"],
        scan_df["paired_in_mfe"],
        scan_df["mutated_structure"],
        scan_df["mutated_mfe"],
        scan_df["distance"],
        scan_df["f1"],
        scan_df["fold_status"],
    ):
        scan_index[(rid, int(pos), alt_b)] = (ref_b, bool(p_flag), mut_ss, mut_mfe, dist, f1_val, status)

    case_missing_keys = 0
    case_mismatches = 0
    case_ok_compared = 0
    case_setup_errors = 0
    case_max_mfe_diff = 0.0
    case_max_f1_diff = 0.0

    for _, crow in cases_df.iterrows():
        key = (crow["rna_id"], int(crow["initiating_position"]), crow["alt_base"])
        rec = scan_index.get(key)
        if rec is None:
            case_missing_keys += 1
            continue
        s_ref, s_paired, s_ss, s_mfe, s_dist, s_f1, s_status = rec
        expected_mod = apply_mutations(crow["reference_sequence"], [(int(crow["initiating_position"]) - 1, crow["alt_base"])])
        if crow["modified_sequence"] != expected_mod or crow["ref_base"] != s_ref or bool(crow["paired_in_mfe"]) != s_paired:
            case_mismatches += 1
            continue
        if crow["setup_status"] == "setup_error":
            case_setup_errors += 1
            if s_status == "ok":
                case_mismatches += 1
        elif crow["setup_status"] == "ok":
            case_ok_compared += 1
            if s_status != "ok" or crow["initial_structure"] != s_ss or int(crow["initial_distance"]) != int(s_dist):
                case_mismatches += 1
                continue
            mfe_d = abs(float(crow["initial_mfe"]) - float(s_mfe))
            f1_d = abs(float(crow["initial_f1"]) - float(s_f1))
            case_max_mfe_diff = max(case_max_mfe_diff, mfe_d)
            case_max_f1_diff = max(case_max_f1_diff, f1_d)
            if mfe_d > 1e-12 or f1_d > 1e-12:
                case_mismatches += 1
        else:
            case_mismatches += 1

    if case_missing_keys > 0 or case_mismatches > 0:
        raise ValueError(f"Case-vs-scan cross-check failed: missing={case_missing_keys}, mismatches={case_mismatches}")

    # 3. Recompute per-RNA summary and public aggregates into memory and compare against saved files.
    per_rna_df, group_counts = compute_per_rna_scan_summary(scan_df, curated_df, profiles_df)
    summary_df, agg_details = compute_sensitivity_aggregates(scan_df, per_rna_df, curated_df)

    # Check partition totals across summary groups.
    if agg_details["paired_in_mfe"]["n_valid"] + agg_details["unpaired_in_mfe"]["n_valid"] != n_ok_rows:
        raise ValueError("Paired + unpaired valid mutation count does not equal total valid mutations")
    if sum(g["n_valid"] for g in agg_details["substitutions"].values()) != n_ok_rows:
        raise ValueError("Substitution valid mutation counts do not sum to total valid mutations")
    if sum(g["n_valid"] for g in agg_details["annotation_regions"].values()) != n_ok_rows:
        raise ValueError("Annotation region valid mutation counts do not sum to total valid mutations")
    if sum(g["n_valid"] for g in agg_details["length_bins"].values()) != n_ok_rows:
        raise ValueError("Length bin valid mutation counts do not sum to total valid mutations")

    per_rna_saved_path = data_dir / "mutation_scan_summary.parquet"
    csv_saved_path = results_dir / "mutation_impact_summary.csv"
    fig_saved_path = results_dir / "figures" / "mutation_sensitivity.png"
    sens_sum_path = input_dir / "sensitivity_summary.json"
    heatmap_path = input_dir / "synthetic_heatmap_scan.json"

    per_rna_diff = _compare_dataframes_strict(per_rna_df, pd.read_parquet(per_rna_saved_path), "mutation_scan_summary.parquet")
    csv_saved_df = pd.read_csv(csv_saved_path, keep_default_na=True)
    # Normalize empty notes column back to empty string as produced by summary_df.
    csv_saved_df["notes"] = csv_saved_df["notes"].fillna("")
    csv_diff = _compare_dataframes_strict(summary_df, csv_saved_df, "mutation_impact_summary.csv")

    sens_sum_saved = json.loads(sens_sum_path.read_text(encoding="utf-8"))
    agg_json_diff = _compare_json_trees_strict(agg_details, sens_sum_saved["aggregates"], "sensitivity_summary.aggregates")
    expected_counts_section = {
        "total_curated_rnas": int(len(curated_df)),
        "scheduled_rnas": int(run_cfg["n_scheduled_rnas"]),
        "excluded_failed_reference_rnas": int(len(curated_df) - run_cfg["n_scheduled_rnas"]),
        "n_batches": len(batch_metas),
        "expected_mutations": int(run_cfg["total_expected_rows"]),
        "actual_rows": int(len(scan_df)),
        "successful_mutations": n_ok_rows,
        "failed_mutations": n_err_rows,
        "disruptive_mutations": int(agg_details["overall_micro"]["n_disruptive"]),
        "unchanged_mutations": int(n_ok_rows - agg_details["overall_micro"]["n_disruptive"]),
        "rna_paired_group_counts": group_counts,
    }
    _compare_json_trees_strict(expected_counts_section, sens_sum_saved["counts"], "sensitivity_summary.counts")

    actual_csv_sha = _sha256_file(csv_saved_path)
    actual_fig_sha = _sha256_file(fig_saved_path)
    if sens_sum_saved["outputs"].get("public_summary_csv_sha256") != actual_csv_sha:
        raise ValueError("Saved sensitivity_summary.json CSV SHA-256 differs from results/mutation_impact_summary.csv")
    if sens_sum_saved["outputs"].get("public_figure_png_sha256") != actual_fig_sha:
        raise ValueError("Saved sensitivity_summary.json PNG SHA-256 differs from results/figures/mutation_sensitivity.png")

    # 4. Validate saved synthetic heatmap rows against 1 fold of SYN_HEATMAP_SEQ (zero mutant refolds).
    syn_rows = json.loads(heatmap_path.read_text(encoding="utf-8"))
    syn_ref = fold_mfe(SYN_HEATMAP_SEQ)
    validate_scan_rows(
        syn_rows,
        SYN_HEATMAP_SEQ,
        syn_ref["structure"],
        rna_id="synthetic_30nt",
        reference_energy=syn_ref["mfe"],
        require_reference_energy=True,
    )
    hm_mat, hm_orig, hm_fail = build_heatmap_matrix(syn_rows, SYN_HEATMAP_SEQ)
    if hm_mat.shape != (4, len(SYN_HEATMAP_SEQ)) or int(hm_orig.sum()) != len(SYN_HEATMAP_SEQ) or int(hm_fail.sum()) != 0:
        raise ValueError("Synthetic heatmap matrix dimension or mask validation failed")

    # 5. Optional bounded deterministic refold check (default 0 -> zero new mutant folds).
    refold_report: dict[str, Any] = {"executed": False, "n_refolds": 0, "mismatches": 0, "items": [], "elapsed_seconds": 0.0}
    if refold_sample > 0:
        t_ref = time.perf_counter()
        dev_ids = set(split_df.loc[split_df["split"] == "development", "rna_id"])
        dev_sched = scheduled_df[scheduled_df["rna_id"].isin(dev_ids)].copy()
        dev_sched["length"] = dev_sched["sequence"].str.len().astype(int)
        dev_sched["length_bin"] = [length_bin_label(int(x)) for x in dev_sched["length"]]
        chosen_rows = []
        per_bin_cap = min(5, max(1, refold_sample // 3))
        for lbin in ("30-60", "61-90", "91-120"):
            sub = dev_sched[dev_sched["length_bin"] == lbin].sort_values("rna_id").head(per_bin_cap)
            chosen_rows.extend(sub.to_dict(orient="records"))
        chosen_rows = chosen_rows[:refold_sample]

        refold_items = []
        refold_mismatches = 0
        for r in chosen_rows:
            rid = r["rna_id"]
            seq = r["sequence"]
            pos1 = (len(seq) // 3) + 1
            ref_b = seq[pos1 - 1]
            alt_b = next(b for b in BASES if b != ref_b)
            mod_seq = apply_mutations(seq, [(pos1 - 1, alt_b)])
            folded = fold_mfe(mod_seq)
            s_ref, s_paired, s_ss, s_mfe, s_dist, s_f1, s_status = scan_index[(rid, pos1, alt_b)]
            matched = (
                s_status == "ok"
                and folded["structure"] == s_ss
                and abs(float(folded["mfe"]) - float(s_mfe)) <= 1e-12
            )
            if not matched:
                refold_mismatches += 1
            refold_items.append(
                {
                    "rna_id": rid,
                    "position": pos1,
                    "alt_base": alt_b,
                    "matched": matched,
                    "mfe_diff": abs(float(folded["mfe"]) - float(s_mfe)) if s_status == "ok" else None,
                }
            )
        if refold_mismatches > 0:
            raise ValueError(f"Bounded deterministic refold check failed with {refold_mismatches} mismatches")
        refold_report = {
            "executed": True,
            "n_refolds": len(refold_items),
            "mismatches": refold_mismatches,
            "items": refold_items,
            "elapsed_seconds": float(time.perf_counter() - t_ref),
        }

    validation_runtime = time.perf_counter() - t0
    diag_report_path = input_dir.parent / "sensitivity_diagnostic" / "diagnostic_report.json"
    historical_scan_sum = sum(float(m.get("elapsed_seconds", 0.0)) for m in batch_metas)

    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "guide_version": "V2.0",
        "model_settings": get_model_settings(),
        "viennarna_version": RNA.__version__,
        "provenance": provenance,
        "historical_records": {
            "run_config_path": str(input_dir / "run_config.json"),
            "run_config_sha256": bundle["run_config_sha256"],
            "sensitivity_summary_path": str(sens_sum_path),
            "sensitivity_summary_sha256": _sha256_file(sens_sum_path),
            "synthetic_heatmap_json_sha256": _sha256_file(heatmap_path),
            "diagnostic_report_path": str(diag_report_path) if diag_report_path.is_file() else None,
            "diagnostic_report_sha256": _sha256_file(diag_report_path) if diag_report_path.is_file() else None,
            "case_provenance": reused_cases.get("provenance"),
            "historical_scan_batch_sum_seconds": float(historical_scan_sum),
            "historical_aggregation_seconds": float(sens_sum_saved.get("aggregation_seconds")),
        },
        "input_and_output_hashes": {
            "curated_rna_parquet": sched_info["input_dataset_sha256"],
            "reference_folds_parquet": sched_info["reference_profile_sha256"],
            "split_manifest_csv": sched_info["split_manifest_sha256"],
            "recovery_cases_parquet": sched_info["recovery_cases_sha256"],
            "mutation_scan_summary_parquet": _sha256_file(per_rna_saved_path),
            "mutation_impact_summary_csv": actual_csv_sha,
            "mutation_sensitivity_png": actual_fig_sha,
            "sensitivity_schedule_hash": sched_info["schedule_hash"],
        },
        "cohort_and_split": {
            "total_curated_rnas": int(len(curated_df)),
            "scheduled_scan_rnas": sched_info["n_scheduled_rnas"],
            "excluded_failed_reference_rnas": len(sched_info["failed_refs"]),
            "eligibility": sched_info["eligibility"],
            "development_rnas": int((split_df["split"] == "development").sum()),
            "evaluation_rnas": int((split_df["split"] == "evaluation").sum()),
            "scheduled_cases": int(len(cases_df)),
        },
        "scan_audit": {
            "n_batches": len(batch_metas),
            "total_rows_validated": int(len(scan_df)),
            "unique_keys_validated": len(scan_index),
            "n_success": n_ok_rows,
            "n_error": n_err_rows,
            "failure_reasons": failure_reasons,
            "bp_distance_discrepancies": bp_disc,
            "f1_discrepancies": f1_disc,
            "delta_mfe_discrepancies": delta_disc,
            "paired_flag_discrepancies": paired_disc,
            "region_label_discrepancies": region_disc,
            "max_f1_diff": float(max_f1_diff),
            "max_delta_mfe_diff": float(max_delta_diff),
            "batch_hashes": bundle["batch_hashes"],
        },
        "case_cross_check": {
            "case_ok_compared": case_ok_compared,
            "case_setup_errors": case_setup_errors,
            "missing_case_keys": case_missing_keys,
            "case_seed_mismatches": case_mismatches,
            "case_seed_max_mfe_diff": float(case_max_mfe_diff),
            "case_seed_max_f1_diff": float(case_max_f1_diff),
            "reused_zero_seed_folds": True,
        },
        "recomputed_output_comparison": {
            "per_rna_summary_max_diff": float(per_rna_diff),
            "public_csv_max_diff": float(csv_diff),
            "aggregates_json_max_diff": float(agg_json_diff),
            "synthetic_heatmap_rows_validated": len(syn_rows),
        },
        "new_folds_executed": {
            "bulk_cohort_refolds": 0,
            "case_seed_folds": 0,
            "synthetic_heatmap_reference_folds": 1,
            "optional_bounded_refolds": refold_report,
        },
        "validation_runtime_seconds": float(validation_runtime),
        "limitations": list(sens_sum_saved.get("limitations", []))
        + [
            "Read-only audit verified existing 58 batch Parquet files against historical producer commit ba1c3eb9d209c2e25f38b9b2973a50b12133b665 without re-folding the 1,365,372 cohort mutants.",
        ],
    }

    report_path = out_dir / "chapter11_cleanup_report.json"
    _atomic_write_text(json.dumps(report, indent=2, allow_nan=False), report_path)
    return {
        "report_path": str(report_path),
        "report": report,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and validate RiboMend dataset and sensitivity results.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["dataset", "sensitivity", "validate-sensitivity"],
        help="Task to run.",
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument("--summary", type=Path, default=Path("results/dataset_summary.csv"), help="Path to dataset_summary.csv.")
    parser.add_argument("--input", type=Path, default=Path("internal/experiment_logs/sensitivity"), help="Sensitivity metadata dir.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"), help="Directory containing mutation_scan.parquet.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output results or audit directory.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Public results directory for read-only audit comparison.")
    parser.add_argument("--report-dir", type=Path, default=Path("internal/experiment_logs/profiling"), help="Profiling directory with case_setup_summary.json.")
    parser.add_argument("--case-config", type=Path, default=None, help="Optional legacy case_setup/run_config.json path.")
    parser.add_argument("--producer-commit", type=str, default=None, help="Optional historical producer commit SHA for read-only validation.")
    parser.add_argument("--refold-sample", type=int, default=0, help="Optional bounded deterministic dev refold count (0..15) for audit.")
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("internal/experiment_logs/profiling/dataset_statistics.json"),
        help="Output path for dataset_statistics.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.task == "dataset":
            result = generate_dataset_results(args.data, args.summary, args.out, args.stats_out)
            print(f"Generated dataset results for n={result['n_curated']}: {result['retention_figure']}, {result['distribution_figure']}")
        elif args.task == "sensitivity":
            result = generate_sensitivity_results(
                args.data,
                args.input,
                args.data_dir,
                args.out,
                producer_commit=args.producer_commit,
            )
            print(f"Generated sensitivity results for {result['n_rows']} rows: {result['csv_path']}, {result['figure_path']}")
        elif args.task == "validate-sensitivity":
            result = validate_sensitivity_results(
                args.data,
                args.input,
                args.data_dir,
                args.out,
                results_dir=args.results_dir,
                report_dir=args.report_dir,
                case_config_path=args.case_config,
                producer_commit=args.producer_commit,
                refold_sample=args.refold_sample,
            )
            r = result["report"]
            print(
                f"Validated {r['scan_audit']['total_rows_validated']} scan rows, "
                f"{r['case_cross_check']['case_ok_compared'] + r['case_cross_check']['case_setup_errors']} cases, "
                f"discrepancies=0, report={result['report_path']}"
            )
    except Exception as exc:
        print(f"Error running {args.task}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
