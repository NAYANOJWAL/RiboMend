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

ORIGINAL_PROVIDER = "Oregon State University bpRNA database"
ORIGINAL_PUBLICATION = "https://doi.org/10.1093/nar/gky285"
CONVERSION_SOURCE = "https://huggingface.co/datasets/multimolecule/bprna-90"
REPORTED_REVISION = "7e2c29756e57f2e3837f1eaaee343002d2c6930d"
REVISION_DOWNLOAD_URL = f"{CONVERSION_SOURCE}/resolve/{REPORTED_REVISION}/data.parquet"
EXPECTED_BPRNA90_SHA256 = "9866dff9d7174aa8a825b45a06f25056e4f7ccec7cf7ccab1d8c837344f84105"


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_dataset(
    input_path: Path,
    out_dir: Path,
    profiling_dir: Path,
    results_dir: Path,
    expected_sha256: str | None = None,
) -> dict:
    """Audit raw parquet data, curate records, and save outputs."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input parquet file not found: {input_path}")

    actual_sha256 = _compute_sha256(input_path)
    if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {input_path}: expected {expected_sha256}, got {actual_sha256}")

    stat = input_path.stat()
    file_modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    processed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    matches_known_bprna = actual_sha256.lower() == EXPECTED_BPRNA90_SHA256
    provenance = {
        "original_provider": ORIGINAL_PROVIDER,
        "original_publication": ORIGINAL_PUBLICATION,
        "conversion_source": CONVERSION_SOURCE,
        "source_revision": REPORTED_REVISION if matches_known_bprna else None,
        "revision_download_url": REVISION_DOWNLOAD_URL if matches_known_bprna else None,
        "revision_verification": (
            "Matched recorded bpRNA-90 SHA-256 checksum."
            if matches_known_bprna
            else "Local file revision could not be verified from file contents alone."
        ),
        "file_size_bytes": stat.st_size,
        "sha256": actual_sha256,
        "file_modified_at": file_modified_at,
        "processed_at": processed_at,
    }

    arrow_schema = {f.name: str(f.type) for f in pq.ParquetFile(input_path).schema_arrow}
    raw_df = pd.read_parquet(input_path)
    raw_audit = audit_raw_dataset(raw_df, provenance=provenance, arrow_schema=arrow_schema)

    curated_df, curation_audit, rejected_df = curate_dataset(raw_df)
    if curated_df["rna_id"].duplicated().any() or curated_df["sequence"].duplicated().any():
        raise ValueError("Curated dataset contains duplicate IDs or sequences")

    out_dir.mkdir(parents=True, exist_ok=True)
    profiling_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    curated_path = out_dir / "curated_rna.parquet"
    summary_path = results_dir / "dataset_summary.csv"

    curated_df.to_parquet(curated_path, index=False)
    rejected_df.to_parquet(profiling_dir / "rejected_records.parquet", index=False)
    (profiling_dir / "raw_audit.json").write_text(json.dumps(raw_audit, indent=2), encoding="utf-8")
    (profiling_dir / "curation_audit.json").write_text(json.dumps(curation_audit, indent=2), encoding="utf-8")
    summary_csv = pd.DataFrame(curation_audit["summary_rows"]).to_csv(index=False, lineterminator="\n")
    summary_path.write_bytes(summary_csv.encode("utf-8"))

    return {
        "raw_count": len(raw_df),
        "curated_count": len(curated_df),
        "rejected_count": len(rejected_df),
        "sha256": actual_sha256,
        "curated_path": str(curated_path),
        "summary_path": str(summary_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit raw bpRNA-90 parquet dataset and produce curated cohort.")
    parser.add_argument("--input", type=Path, required=True, help="Path to raw parquet dataset.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for processed parquet.")
    parser.add_argument("--profiling-dir", type=Path, default=Path("internal/experiment_logs/profiling"), help="Audit output directory.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory for dataset_summary.csv.")
    parser.add_argument("--expected-sha256", type=str, default=None, help="Optional expected SHA-256 hex digest.")
    parser.add_argument("--skip-checksum", action="store_true", help="Skip default checksum verification for bprna_90.parquet.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    expected = args.expected_sha256
    if expected is None and not args.skip_checksum and args.input.name == "bprna_90.parquet":
        expected = EXPECTED_BPRNA90_SHA256

    try:
        result = prepare_dataset(args.input, args.out, args.profiling_dir, args.results_dir, expected)
    except Exception as exc:
        print(f"Error preparing dataset: {exc}", file=sys.stderr)
        return 1

    print(f"Prepared dataset: raw={result['raw_count']}, curated={result['curated_count']}, rejected={result['rejected_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
