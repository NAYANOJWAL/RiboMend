"""Prepare dataset: verify checksum, audit raw data, curate records, and save outputs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

from src.dataset_processing import audit_raw_dataset, curate_dataset

DATASET_SOURCE_URL = "https://huggingface.co/datasets/multimolecule/bprna-90/resolve/main/data.parquet"
EXPECTED_BPRNA90_SHA256 = "9866dff9d7174aa8a825b45a06f25056e4f7ccec7cf7ccab1d8c837344f84105"


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_hf_revision() -> str | None:
    try:
        import requests

        resp = requests.get("https://huggingface.co/api/datasets/multimolecule/bprna-90", timeout=5)
        if resp.ok:
            return resp.json().get("sha")
    except Exception:
        return None
    return None


def prepare_dataset(
    input_path: Path,
    out_dir: Path,
    profiling_dir: Path,
    results_dir: Path,
    expected_sha256: str | None = None,
    source_revision: str | None = None,
) -> dict:
    """Run raw audit, ordered curation, and write curated, rejected, and summary outputs."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_path}")

    actual_sha256 = _compute_sha256(input_path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {input_path}: expected {expected_sha256}, got {actual_sha256}"
        )

    stat = input_path.stat()
    download_date = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    parquet_file = pq.ParquetFile(input_path)
    arrow_schema = {field.name: str(field.type) for field in parquet_file.schema_arrow}
    raw_df = pd.read_parquet(input_path)

    revision = source_revision if source_revision is not None else _fetch_hf_revision()

    raw_audit = audit_raw_dataset(
        raw_df,
        source_url=DATASET_SOURCE_URL,
        download_date=download_date,
        source_revision=revision,
        file_size_bytes=stat.st_size,
        sha256=actual_sha256,
        arrow_schema=arrow_schema,
    )

    curated_df, curation_audit, rejected_df = curate_dataset(raw_df)

    if len(raw_df) != len(curated_df) + len(rejected_df):
        raise ValueError("Raw count does not equal curated + rejected count")
    if curated_df["rna_id"].duplicated().any():
        raise ValueError("Curated dataset contains duplicate rna_id values")
    if curated_df["sequence"].duplicated().any():
        raise ValueError("Curated dataset contains duplicate sequences")

    out_dir.mkdir(parents=True, exist_ok=True)
    profiling_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    curated_path = out_dir / "curated_rna.parquet"
    rejected_path = profiling_dir / "rejected_records.parquet"
    raw_audit_path = profiling_dir / "raw_audit.json"
    curation_audit_path = profiling_dir / "curation_audit.json"
    summary_path = results_dir / "dataset_summary.csv"

    curated_df.to_parquet(curated_path, index=False)
    rejected_df.to_parquet(rejected_path, index=False)

    raw_audit_path.write_text(json.dumps(raw_audit, indent=2), encoding="utf-8")
    curation_audit_path.write_text(json.dumps(curation_audit, indent=2), encoding="utf-8")

    summary_df = pd.DataFrame(
        curation_audit["summary_rows"],
        columns=["filter_name", "n_before", "n_removed", "n_after"],
    )
    summary_df.to_csv(summary_path, index=False)

    return {
        "raw_count": len(raw_df),
        "curated_count": len(curated_df),
        "rejected_count": len(rejected_df),
        "sha256": actual_sha256,
        "curated_path": str(curated_path),
        "summary_path": str(summary_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit raw bpRNA-90 parquet dataset and produce curated cohort."
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to raw parquet dataset.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for processed parquet.")
    parser.add_argument(
        "--profiling-dir",
        type=Path,
        default=Path("internal/experiment_logs/profiling"),
        help="Directory for raw audit and rejected records.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory for dataset_summary.csv.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest (enforced automatically for bprna_90.parquet).",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip default checksum verification for bprna_90.parquet.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    expected = args.expected_sha256
    if expected is None and not args.skip_checksum and args.input.name == "bprna_90.parquet":
        expected = EXPECTED_BPRNA90_SHA256

    try:
        result = prepare_dataset(
            input_path=args.input,
            out_dir=args.out,
            profiling_dir=args.profiling_dir,
            results_dir=args.results_dir,
            expected_sha256=expected,
        )
    except Exception as exc:
        print(f"Error preparing dataset: {exc}", file=sys.stderr)
        return 1

    print(
        f"Prepared dataset: raw={result['raw_count']}, "
        f"curated={result['curated_count']}, rejected={result['rejected_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
