"""Generate exploratory dataset statistics and publication figures from curated data."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset_processing import compute_dataset_statistics

NAVY = "#1B365D"
TEAL = "#008080"
SLATE = "#4A5568"
LIGHT_GRID = "#E2E8F0"


def _style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.tick_params(colors="#1A202C", labelsize=10)


def plot_curation_retention(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Plot cohort retention across ordered curation filters."""
    if summary_df.empty:
        raise ValueError("dataset_summary.csv is empty; cannot plot curation retention")

    raw_count = int(summary_df.iloc[0]["n_before"])
    labels = ["raw_dataset"] + summary_df["filter_name"].tolist()
    counts = [raw_count] + summary_df["n_after"].astype(int).tolist()
    removed = [0] + summary_df["n_removed"].astype(int).tolist()

    display_names = {
        "raw_dataset": "Raw dataset",
        "missing_required_fields": "1. Required fields",
        "invalid_sequence_alphabet": "2. ACGU alphabet",
        "unequal_annotation_lengths": "3. Equal lengths",
        "invalid_structure_syntax": "4. Dot-bracket syntax",
        "invalid_pairs_or_unpaired": "5. Valid pairs & span",
        "length_out_of_range": "6. Length 30–120 nt",
        "exact_duplicate": "7a. Exact duplicates",
        "conflicting_id": "7b. Conflicting IDs",
        "conflicting_structure_for_sequence": "7c. Conflicting structures",
        "repeated_sequence_deduplication": "8. Unique sequence",
    }
    y_labels = [display_names.get(lbl, lbl) for lbl in labels]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    _style_axis(ax)

    y_pos = list(range(len(counts)))
    colors = [NAVY] * (len(counts) - 1) + [TEAL]
    bars = ax.barh(y_pos, counts, color=colors, height=0.66, edgecolor="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Remaining RNA records", fontsize=11, fontweight="bold", color="#1A202C")
    ax.set_xlim(0, raw_count * 1.24)
    ax.grid(axis="x", color=LIGHT_GRID, linestyle="--", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    for idx, (bar, count, rem) in enumerate(zip(bars, counts, removed)):
        pct = (100.0 * count / raw_count) if raw_count else 0.0
        if idx == 0:
            text = f"{count:,} (100.0%)"
        else:
            text = f"{count:,} ({pct:.1f}%)  [-{rem:,}]"
        ax.text(
            bar.get_width() + raw_count * 0.015,
            bar.get_y() + bar.get_height() / 2,
            text,
            va="center",
            ha="left",
            fontsize=9.2,
            color="#1A202C",
            fontweight="bold" if idx in (0, len(counts) - 1) else "normal",
        )

    final_count = counts[-1]
    final_pct = (100.0 * final_count / raw_count) if raw_count else 0.0
    ax.set_title(
        f"bpRNA-1m(90) Ordered Curation Retention (raw n={raw_count:,} -> curated n={final_count:,}, {final_pct:.1f}%)",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        pad=14,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_dataset_distribution(curated_df: pd.DataFrame, stats: dict, out_path: Path) -> None:
    """Plot sequence length and GC fraction distributions for the curated cohort."""
    n_curated = len(curated_df)
    if n_curated == 0:
        raise ValueError("Curated dataset is empty; cannot plot distributions")

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Sequence length distribution
    ax_len = axes[0]
    _style_axis(ax_len)
    len_bins = range(30, 121, 5)
    ax_len.hist(
        curated_df["length"],
        bins=len_bins,
        color=NAVY,
        edgecolor="white",
        linewidth=0.7,
        alpha=0.92,
    )
    med_len = stats["length"]["median"]
    iqr_len = stats["length"]["iqr"]
    ax_len.axvline(med_len, color=TEAL, linestyle="--", linewidth=2.0, label=f"Median = {med_len:.1f} nt")
    ax_len.set_title(
        f"Sequence Length Distribution (n={n_curated:,})",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax_len.set_xlabel("Sequence length (nucleotides)", fontsize=10.5, color="#1A202C")
    ax_len.set_ylabel("RNA count", fontsize=10.5, color="#1A202C")
    ax_len.set_xlim(28, 122)
    ax_len.grid(axis="y", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax_len.set_axisbelow(True)
    ax_len.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=9.5)
    ax_len.text(
        0.97,
        0.84,
        f"IQR: {iqr_len:.1f} nt\nRange: {int(stats['length']['min'])}–{int(stats['length']['max'])} nt",
        transform=ax_len.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        color="#1A202C",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": LIGHT_GRID},
    )

    # Right: GC fraction distribution
    ax_gc = axes[1]
    _style_axis(ax_gc)
    gc_bins = [i / 20.0 for i in range(0, 21)]
    ax_gc.hist(
        curated_df["gc_fraction"],
        bins=gc_bins,
        color=TEAL,
        edgecolor="white",
        linewidth=0.7,
        alpha=0.92,
    )
    med_gc = stats["gc_fraction"]["median"]
    iqr_gc = stats["gc_fraction"]["iqr"]
    ax_gc.axvline(med_gc, color=NAVY, linestyle="--", linewidth=2.0, label=f"Median = {med_gc:.3f}")
    ax_gc.set_title(
        f"GC Content Distribution (n={n_curated:,})",
        fontsize=11.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax_gc.set_xlabel("GC fraction", fontsize=10.5, color="#1A202C")
    ax_gc.set_ylabel("RNA count", fontsize=10.5, color="#1A202C")
    ax_gc.set_xlim(0.0, 1.0)
    ax_gc.grid(axis="y", color=LIGHT_GRID, linestyle="--", linewidth=0.8)
    ax_gc.set_axisbelow(True)
    ax_gc.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRID, fontsize=9.5)
    ax_gc.text(
        0.97,
        0.84,
        f"IQR: {iqr_gc:.3f}\nRange: {stats['gc_fraction']['min']:.3f}–{stats['gc_fraction']['max']:.3f}",
        transform=ax_gc.transAxes,
        ha="right",
        va="top",
        fontsize=9.0,
        color="#1A202C",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7FAFC", "edgecolor": LIGHT_GRID},
    )

    fig.suptitle(
        f"Curated RNA Cohort Distributions (n={n_curated:,}, 30–120 nt)",
        fontsize=13,
        fontweight="bold",
        color="#1A202C",
        y=0.99,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def generate_dataset_results(
    data_path: Path,
    summary_path: Path,
    out_dir: Path,
    stats_path: Path,
) -> dict:
    """Compute EDA statistics and write dataset figures."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Curated parquet file not found: {data_path}")
    if not summary_path.is_file():
        raise FileNotFoundError(f"Dataset summary CSV not found: {summary_path}")

    curated_df = pd.read_parquet(data_path)
    summary_df = pd.read_csv(summary_path)

    stats = compute_dataset_statistics(curated_df)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    figures_dir = out_dir / "figures"
    retention_fig = figures_dir / "curation_retention.png"
    dist_fig = figures_dir / "dataset_distribution.png"

    plot_curation_retention(summary_df, retention_fig)
    plot_dataset_distribution(curated_df, stats, dist_fig)

    return {
        "n_curated": stats["n_curated"],
        "stats_path": str(stats_path),
        "retention_figure": str(retention_fig),
        "distribution_figure": str(dist_fig),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RiboMend dataset statistics and figures.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["dataset"],
        help="Result generation task to run.",
    )
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/dataset_summary.csv"),
        help="Path to dataset_summary.csv.",
    )
    parser.add_argument("--out", type=Path, default=Path("results"), help="Output results directory.")
    parser.add_argument(
        "--stats-out",
        type=Path,
        default=Path("internal/experiment_logs/profiling/dataset_statistics.json"),
        help="Output path for dataset_statistics.json.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.task == "dataset":
            result = generate_dataset_results(
                data_path=args.data,
                summary_path=args.summary,
                out_dir=args.out,
                stats_path=args.stats_out,
            )
            print(
                f"Generated dataset results for n={result['n_curated']} records: "
                f"{result['retention_figure']}, {result['distribution_figure']}"
            )
    except Exception as exc:
        print(f"Error generating results: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
