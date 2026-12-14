"""Generate dataset statistics and figures from curated data."""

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

    # Left: Sequence length in 10-nt bins across 30-120 nt (matplotlib includes 120 in final bin).
    _clean_axes(ax_len, "y")
    ax_len.hist(curated_df["length"], bins=range(30, 121, 10), color=NAVY, edgecolor="white", linewidth=0.8)
    med_len = stats["length"]["median"]
    ax_len.axvline(med_len, color=TEAL, linestyle="--", linewidth=1.8, label=f"Median: {med_len:.0f} nt")
    ax_len.set_xticks(range(30, 121, 10))
    ax_len.set_xlabel("Sequence length (nt)", fontsize=11, fontweight="bold")
    ax_len.set_ylabel("RNA count", fontsize=11, fontweight="bold")
    ax_len.set_title(f"Sequence Length (n = {n_curated:,})", fontsize=12, fontweight="bold", color=NAVY)
    ax_len.legend(frameon=False, fontsize=10)

    # Right: GC percentage in 5% bins across 0-100%.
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
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate RiboMend dataset statistics and figures.")
    parser.add_argument("--task", type=str, required=True, choices=["dataset"], help="Task to run.")
    parser.add_argument("--data", type=Path, required=True, help="Path to curated_rna.parquet.")
    parser.add_argument("--summary", type=Path, default=Path("results/dataset_summary.csv"), help="Path to dataset_summary.csv.")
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
        result = generate_dataset_results(args.data, args.summary, args.out, args.stats_out)
        print(f"Generated dataset results for n={result['n_curated']}: {result['retention_figure']}, {result['distribution_figure']}")
    except Exception as exc:
        print(f"Error generating results: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
