"""Generate dataset and mutation sensitivity statistics and figures."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_processing import compute_dataset_statistics
from src.mutation_analysis import (
    MUTATION_SCAN_COLUMNS,
    compute_per_rna_scan_summary,
    compute_sensitivity_aggregates,
    scan_mutations,
)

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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(text: str, target: Path) -> None:
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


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
    matrix, orig_mask, fail_mask = build_heatmap_matrix(heatmap_rows, heatmap_seq)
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


def load_verified_sensitivity_batches(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
) -> tuple[pd.DataFrame, dict, list[dict]]:
    """Validate completeness and SHA-256 integrity of all sensitivity scan batches."""
    run_cfg_path = input_dir / "run_config.json"
    if not run_cfg_path.is_file():
        raise FileNotFoundError(f"Sensitivity run_config.json not found: {run_cfg_path}")
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8"))

    profile_path = data_path.parent / "reference_folds.parquet"
    if _sha256_file(data_path) != run_cfg.get("input_dataset_sha256"):
        raise ValueError("curated_rna.parquet SHA-256 does not match sensitivity run_config.json")
    if _sha256_file(profile_path) != run_cfg.get("reference_profile_sha256"):
        raise ValueError("reference_folds.parquet SHA-256 does not match sensitivity run_config.json")

    n_rnas = int(run_cfg["n_scheduled_rnas"])
    batch_size = int(run_cfg["batch_size"])
    n_batches = math.ceil(n_rnas / batch_size)
    config_hash = run_cfg["config_hash"]

    scan_dir = data_dir / "mutation_scan.parquet"
    batches_dir = input_dir / "batches"
    if not scan_dir.is_dir():
        raise FileNotFoundError(f"Scan directory not found: {scan_dir}")

    expected_names = {f"batch_{i:04d}.parquet" for i in range(n_batches)}
    actual_names = {p.name for p in scan_dir.glob("*.parquet")}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ValueError(f"Incomplete or unexpected batches in {scan_dir}: missing={missing[:5]}, extra={extra[:5]}")

    frames = []
    batch_metas = []
    for idx in range(n_batches):
        meta_path = batches_dir / f"batch_{idx:04d}.json"
        pq_path = scan_dir / f"batch_{idx:04d}.parquet"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing batch completion record: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") != config_hash or meta.get("batch_index") != idx:
            raise ValueError(f"Batch {idx} completion metadata mismatch: {meta_path}")
        if _sha256_file(pq_path) != meta.get("parquet_sha256"):
            raise ValueError(f"Batch {idx} parquet SHA-256 mismatch: {pq_path}")
        df = pd.read_parquet(pq_path)
        if list(df.columns) != MUTATION_SCAN_COLUMNS or len(df) != meta.get("n_rows"):
            raise ValueError(f"Batch {idx} schema or row count mismatch: {pq_path}")
        frames.append(df)
        batch_metas.append(meta)

    scan_df = pd.concat(frames, ignore_index=True)
    if len(scan_df) != int(run_cfg["total_expected_rows"]):
        raise ValueError(f"Expected {run_cfg['total_expected_rows']} total scan rows, got {len(scan_df)}")
    return scan_df, run_cfg, batch_metas


def generate_sensitivity_results(
    data_path: Path,
    input_dir: Path,
    data_dir: Path,
    out_dir: Path,
) -> dict:
    """Aggregate verified sensitivity batches into per-RNA Parquet, public CSV, figure, and JSON."""
    t0 = time.perf_counter()
    curated_df = pd.read_parquet(data_path)
    profiles_df = pd.read_parquet(data_path.parent / "reference_folds.parquet")
    scan_df, run_cfg, batch_metas = load_verified_sensitivity_batches(data_path, input_dir, data_dir)

    per_rna_df, group_counts = compute_per_rna_scan_summary(scan_df, curated_df, profiles_df)
    per_rna_path = data_dir / "mutation_scan_summary.parquet"
    per_rna_tmp = per_rna_path.with_name(f".{per_rna_path.name}.tmp")
    per_rna_df.to_parquet(per_rna_tmp, index=False)
    os.replace(per_rna_tmp, per_rna_path)

    summary_df, agg_details = compute_sensitivity_aggregates(scan_df, per_rna_df, curated_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "mutation_impact_summary.csv"
    _atomic_write_text(summary_df.to_csv(index=False), csv_path)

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
        "viennarna_version": run_cfg["viennarna_version"],
        "python_version": run_cfg["python_version"],
        "model_settings": run_cfg["model_settings"],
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RiboMend dataset and sensitivity results.")
    parser.add_argument("--task", type=str, required=True, choices=["dataset", "sensitivity"], help="Task to run.")
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument("--summary", type=Path, default=Path("results/dataset_summary.csv"), help="Path to dataset_summary.csv.")
    parser.add_argument("--input", type=Path, default=Path("internal/experiment_logs/sensitivity"), help="Sensitivity metadata dir.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"), help="Directory containing mutation_scan.parquet.")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output results directory.")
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
            result = generate_sensitivity_results(args.data, args.input, args.data_dir, args.out)
            print(f"Generated sensitivity results for {result['n_rows']} rows: {result['csv_path']}, {result['figure_path']}")
    except Exception as exc:
        print(f"Error generating results: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
