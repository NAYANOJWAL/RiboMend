"""Tests for offline recovery benchmark scheduling, batch atomicity, resume, and CLI."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

import scripts.recovery_benchmark as rec_bm
import scripts.run_benchmark as rb
from scripts.recovery_benchmark import (
    FRONTIER_COLUMNS,
    METHOD_ORDER,
    RUN_SUMMARY_COLUMNS,
    load_and_adapt_development_cases,
    run_recovery,
)
from src.config import CASE_SEED, get_config
from src.mutation_analysis import apply_mutations, length_bin_label, select_initiating_mutations
from src.structure_analysis import compare_pairs, fold_mfe, parse_pairs


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_paired_target(length: int) -> tuple[str, str]:
    # Stem of 4 GC pairs on a minimal valid 30..34 nt sequence with paired & unpaired positions.
    ref = "GGGG" + ("A" * (length - 8)) + "CCCC"
    ss = "((((" + ("." * (length - 8)) + "))))"
    return ref, ss


def _build_synthetic_bundle(
    base_dir: Path,
    *,
    include_setup_error: bool = True,
    include_unchanged: bool = True,
    shuffle_rows: bool = False,
) -> tuple[Path, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("syn_dev_1", 30, "development", "RFAM", False, False),
        ("syn_dev_2", 32, "development", "CRW", include_unchanged, include_setup_error),
        ("syn_eval_sentinel", 34, "evaluation", "SRP", False, False),
    ]

    manifest_rows = []
    case_rows = []
    for rid, length, split, src_db, force_unchanged, force_err in specs:
        ref_seq, target_ss = _make_paired_target(length)
        target_pairs = parse_pairs(target_ss)
        manifest_rows.append(
            {
                "rna_id": rid,
                "source_db": src_db,
                "length_bin": length_bin_label(length),
                "split": split,
                "sequence_sha256": hashlib.sha256(ref_seq.encode("ascii")).hexdigest(),
            }
        )
        (p_pos, p_alt), (u_pos, u_alt) = select_initiating_mutations(rid, ref_seq, target_ss, CASE_SEED)
        for label, pos0, alt, is_paired in (("paired", p_pos, p_alt, True), ("unpaired", u_pos, u_alt, False)):
            mod_seq = apply_mutations(ref_seq, [(pos0, alt)])
            cid = f"{rid}:{label}"
            is_err = force_err and not is_paired
            if is_err:
                init_ss, init_d, init_f1, init_mfe, status = None, None, None, None, "setup_error"
            elif force_unchanged and is_paired:
                # Valid structure equal to target on modified sequence? Keep all-dot or partial except when compatible:
                # Make an incompatible pair at pos0 so paired stays disrupted cleanly; if unpaired, all-pairs compatible!
                init_ss, init_d, init_f1, init_mfe, status = target_ss, 0, 1.0, -5.0, "setup_error"  # handled below
                if is_paired:
                    init_ss = "." * length
                    cmp_r = compare_pairs(target_pairs, set())
                    init_d, init_f1, init_mfe, status = int(cmp_r["distance"]), float(cmp_r["f1"]), 0.0, "ok"
            elif force_unchanged and not is_paired:
                # Unpaired edit leaves stem intact -> exact target_ss is compatible and D0=0!
                cmp_r = compare_pairs(target_pairs, target_pairs)
                init_ss, init_d, init_f1, init_mfe, status = target_ss, 0, 1.0, -4.5, "ok"
            else:
                # Compatible weak outer pair (1, length-2) in modified seed while leaving target pairs lost or partial
                # Even simpler: all dots "." * length gives finite MFE=0.0, valid legal structure, D0=4!
                init_ss = "." * length
                cmp_r = compare_pairs(target_pairs, set())
                init_d, init_f1, init_mfe, status = int(cmp_r["distance"]), float(cmp_r["f1"]), 0.0, "ok"

            case_rows.append(
                {
                    "case_id": cid,
                    "rna_id": rid,
                    "split": split,
                    "target_kind": "mfe_reference",
                    "reference_sequence": ref_seq,
                    "target_structure": target_ss,
                    "initiating_position": int(pos0 + 1),
                    "ref_base": ref_seq[pos0],
                    "alt_base": alt,
                    "modified_sequence": mod_seq,
                    "protected_positions": json.dumps([int(pos0 + 1)]),
                    "paired_in_mfe": bool(is_paired),
                    "initial_structure": init_ss,
                    "initial_distance": init_d,
                    "initial_f1": init_f1,
                    "initial_mfe": init_mfe,
                    "setup_status": status,
                }
            )

    if shuffle_rows:
        manifest_rows = list(reversed(manifest_rows))
        case_rows = list(reversed(case_rows))

    man_df = pd.DataFrame(manifest_rows)
    case_df = pd.DataFrame(case_rows)
    case_df["initial_distance"] = case_df["initial_distance"].astype("Int64")
    for col in ("initial_f1", "initial_mfe"):
        case_df[col] = case_df[col].astype("Float64")
    for col in ("case_id", "rna_id", "split", "target_kind", "reference_sequence", "target_structure", "ref_base", "alt_base", "modified_sequence", "protected_positions", "initial_structure", "setup_status"):
        case_df[col] = case_df[col].astype("string")

    man_path = base_dir / "split_manifest.csv"
    cases_path = base_dir / "recovery_cases.parquet"
    man_df.to_csv(man_path, index=False, lineterminator="\n")
    case_df.to_parquet(cases_path, index=False)
    return cases_path, man_path


def test_cli_restrictions_rejections_and_defaults(tmp_path):
    missing_cases = tmp_path / "does_not_exist.parquet"
    bad_out = tmp_path / "should_not_be_created"

    # Evaluation split & annotated target_kind fail BEFORE reading cases or creating output!
    assert rb.main(["--task", "recovery", "--cases", str(missing_cases), "--split", "evaluation", "--out", str(bad_out)]) == 1
    assert not bad_out.exists()
    assert rb.main(["--task", "recovery", "--cases", str(missing_cases), "--split", "development", "--target-kind", "annotated", "--out", str(bad_out)]) == 1
    assert not bad_out.exists()

    # Inappropriate flag combinations & missing required arguments
    cases_path, _ = _build_synthetic_bundle(tmp_path / "inputs")
    for bad_argv in (
        ["--task", "recovery", "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--data", str(cases_path), "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--report-dir", str(bad_out), "--out", str(bad_out)],
        ["--task", "profile", "--out", str(bad_out)],
        ["--task", "profile", "--data", str(cases_path), "--cases", str(cases_path), "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--workers", "0", "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--batch-size", "0", "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--batch-index", "-1", "--out", str(bad_out)],
        ["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--batch-index", "5", "--out", str(bad_out)],
    ):
        assert rb.main(bad_argv) == 1
        assert not bad_out.exists()

    # Task default batch sizes remain distinct in parser/runner (recovery=25, sensitivity=100)
    parsed_def = rb.build_parser().parse_args(["--task", "recovery", "--cases", str(cases_path), "--split", "development", "--out", str(bad_out)])
    assert parsed_def.batch_size is None and parsed_def.data is None

    # Protected frozen path rejection & malformed config rejection
    with pytest.raises(ValueError, match="protected"):
        run_recovery(cases_path, Path("data/processed/tmp_out"))

    for bad_cfg in (
        {"UNKNOWN_KEY": 1},
        {"MAX_EDITS": 2},
        {"SEED": 7},
        {"SELECTED_METHOD": "beam"},
        {"TEMPERATURE": True},
        {"run_config_hash": "0" * 64, "effective_settings": {}},
    ):
        cfg_p = tmp_path / "bad_cfg.json"
        cfg_p.write_text(json.dumps(bad_cfg), encoding="utf-8")
        with pytest.raises(ValueError):
            run_recovery(cases_path, bad_out, config_path=cfg_p)
        assert not bad_out.exists()

    # Valid override config preserves core constants cleanly
    ok_cfg = tmp_path / "ok_cfg.json"
    ok_cfg.write_text(json.dumps({"FOLD_BUDGET": 8, "BRANCH_LIMIT": 4, "BEAM_WIDTH": 2}), encoding="utf-8")
    res = run_recovery(
        cases_path,
        tmp_path / "ok_out",
        method="greedy",
        config_path=ok_cfg,
        folder=lambda s: {"structure": "." * len(s), "mfe": 0.0},
    )
    assert res["n_scheduled_cases"] == 4 and res["n_scheduled_runs"] == 4

    # Passing immutable run_config.json back as --config validates cleanly and never overwrites input config
    imm_cfg = Path(res["run_config_path"])
    imm_before = imm_cfg.read_bytes()
    res2 = run_recovery(
        cases_path,
        tmp_path / "ok_out_2",
        method="greedy",
        config_path=imm_cfg,
        folder=lambda s: {"structure": "." * len(s), "mfe": 0.0},
    )
    assert imm_cfg.read_bytes() == imm_before
    assert res2["core_config_hash"] == res["core_config_hash"]


def test_case_adapter_validation_manifest_and_schedule_stability(tmp_path):
    cases_path, man_path = _build_synthetic_bundle(tmp_path / "ord")
    shuf_cases_path, shuf_man_path = _build_synthetic_bundle(tmp_path / "shuf", shuffle_rows=True)

    s1 = load_and_adapt_development_cases(cases_path, man_path)
    s2 = load_and_adapt_development_cases(shuf_cases_path, shuf_man_path)
    assert s1["schedule_hash"] == s2["schedule_hash"]
    assert [c["case_id"] for c in s1["cases"]] == sorted(c["case_id"] for c in s1["cases"])
    assert all("eval" not in c["case_id"] for c in s1["cases"])

    # Verify corrupt manifest/case rejections
    man_df = pd.read_csv(man_path)
    bad_dup = pd.concat([man_df, man_df.iloc[[0]]], ignore_index=True)
    bad_man_p = tmp_path / "bad_man.csv"
    bad_dup.to_csv(bad_man_p, index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_and_adapt_development_cases(cases_path, bad_man_p)

    # Sequence hash overlap between dev and eval rejected
    bad_overlap = man_df.copy()
    bad_overlap.loc[bad_overlap["split"] == "evaluation", "sequence_sha256"] = bad_overlap.loc[0, "sequence_sha256"]
    bad_overlap.to_csv(bad_man_p, index=False)
    with pytest.raises(ValueError, match="sequence_sha256"):
        load_and_adapt_development_cases(cases_path, bad_man_p)

    base_row = pd.read_parquet(cases_path).iloc[0].to_dict()
    for field, bad_val in (
        ("initiating_position", 2.5),
        ("initiating_position", True),
        ("protected_positions", "[99]"),
        ("protected_positions", "not_json"),
        ("protected_positions", "[false]"),
        ("initial_distance", 1.5),
        ("initial_f1", float("nan")),
        ("setup_status", "unknown"),
    ):
        corrupt = dict(base_row)
        corrupt[field] = bad_val
        with pytest.raises(ValueError):
            rec_bm.adapt_case_row(corrupt)

    err_row = pd.read_parquet(cases_path).loc[lambda d: d["setup_status"] == "setup_error"].iloc[0].to_dict()
    err_bad = dict(err_row)
    err_bad["initial_distance"] = 2
    with pytest.raises(ValueError, match="non-null"):
        rec_bm.adapt_case_row(err_bad)

    # Search isolation: capture actual search cases & fold counts; sentinel/reference absent; already_matches/setup_error=0 folds!
    seen_cases = []
    fold_calls = []

    def tracking_folder(seq: str) -> dict:
        fold_calls.append(seq)
        return {"structure": "." * len(seq), "mfe": 0.0}

    def capturing_search(case, method, settings=None, seed=42, folder=None):
        seen_cases.append((case, method))
        return rec_bm.search(case, method, settings=settings, seed=seed, folder=folder)

    cfg_p = tmp_path / "fast.json"
    cfg_p.write_text(json.dumps({"FOLD_BUDGET": 6, "BRANCH_LIMIT": 4, "BEAM_WIDTH": 2}), encoding="utf-8")
    out_all = tmp_path / "track_out"
    res = run_recovery(cases_path, out_all, config_path=cfg_p, folder=tracking_folder, searcher=capturing_search)
    assert res["n_scheduled_cases"] == 4 and res["n_scheduled_runs"] == 16
    assert len(seen_cases) == 16
    for c_arg, _ in seen_cases:
        assert "reference_sequence" not in c_arg and "eval" not in c_arg["case_id"]
        assert set(c_arg.keys()).issubset({"case_id", "target_structure", "modified_sequence", "protected", "seed_entry", "max_edits", "setup_status", "error"})
    # Seed never refolded, setup_error never folds; total folder invocations equal exact sum of reported fold_calls!
    sdf = pd.concat(
        [pd.read_parquet(out_all / "batches" / "batch_0000" / "run_summary.parquet")],
        ignore_index=True,
    )
    assert len(fold_calls) == int(sdf["fold_calls"].sum()) == 66
    err_runs = sdf[sdf["case_id"] == "syn_dev_2:unpaired"]
    assert set(err_runs["outcome"]) == {"error"} and (err_runs["fold_calls"] == 0).all()

    # Matching seed (D0=0) triggers 0 folder invocations
    cases_match, _ = _build_synthetic_bundle(tmp_path / "match_in", include_setup_error=False, include_unchanged=True)
    match_folds = []
    res_match = run_recovery(cases_match, tmp_path / "match_out", config_path=cfg_p, folder=lambda s: (match_folds.append(s) or {"structure": "." * len(s), "mfe": 0.0}))
    match_df = pd.read_parquet(tmp_path / "match_out" / "batches" / "batch_0000" / "run_summary.parquet")
    already_df = match_df[match_df["case_id"] == "syn_dev_2:unpaired"]
    assert set(already_df["outcome"]) == {"already_matches"} and (already_df["fold_calls"] == 0).all()
    assert len(match_folds) == int(match_df["fold_calls"].sum()) == 66


def test_execution_error_fallback_timeout_invariants_and_all_null_parquet_types(tmp_path):
    # 1. Batch with ONLY setup_error cases proves typed Parquet columns without Arrow null/object fallback
    man_err = pd.DataFrame([
        {
            "rna_id": "err_rna",
            "source_db": "RFAM",
            "length_bin": "30-60",
            "split": "development",
            "sequence_sha256": hashlib.sha256(("GGGG" + "A" * 22 + "CCCC").encode("ascii")).hexdigest(),
        }
    ])
    ref, ss = _make_paired_target(30)
    (p0, pa_), (u0, ua_) = select_initiating_mutations("err_rna", ref, ss, CASE_SEED)
    err_df = pd.DataFrame([
        {
            "case_id": f"err_rna:{lbl}",
            "rna_id": "err_rna",
            "split": "development",
            "target_kind": "mfe_reference",
            "reference_sequence": ref,
            "target_structure": ss,
            "initiating_position": pos0 + 1,
            "ref_base": ref[pos0],
            "alt_base": alt,
            "modified_sequence": apply_mutations(ref, [(pos0, alt)]),
            "protected_positions": json.dumps([pos0 + 1]),
            "paired_in_mfe": lbl == "paired",
            "initial_structure": None,
            "initial_distance": None,
            "initial_f1": None,
            "initial_mfe": None,
            "setup_status": "setup_error",
        }
        for lbl, pos0, alt in (("paired", p0, pa_), ("unpaired", u0, ua_))
    ])
    err_dir = tmp_path / "only_err"
    err_dir.mkdir()
    man_err.to_csv(err_dir / "split_manifest.csv", index=False)
    err_df.to_parquet(err_dir / "recovery_cases.parquet", index=False)
    res_err = run_recovery(err_dir / "recovery_cases.parquet", tmp_path / "only_err_out", method="greedy")
    assert res_err["status_counts"]["outcome"] == {"error": 2}
    s_schema = pq.ParquetFile(tmp_path / "only_err_out" / "batches" / "batch_0000" / "run_summary.parquet").schema_arrow
    assert str(s_schema.field("initial_distance").type) == "int64" and str(s_schema.field("recommendation_id").type) == "string"
    f_schema = pq.ParquetFile(tmp_path / "only_err_out" / "batches" / "batch_0000" / "frontier.parquet").schema_arrow
    assert str(f_schema.field("legal").type) == "bool" and str(f_schema.field("recovery_pct").type) == "double"

    # 2. Known-seed search RuntimeError exception fallback (lost_archive=True, terminal_error, null counters)
    cases_path, _ = _build_synthetic_bundle(tmp_path / "fb_in", include_setup_error=False, include_unchanged=False)
    cfg_p = tmp_path / "tiny_cfg.json"
    cfg_p.write_text(json.dumps({"FOLD_BUDGET": 6, "BRANCH_LIMIT": 4, "BEAM_WIDTH": 2}), encoding="utf-8")

    def crash_on_paired(case, method, settings=None, seed=42, folder=None):
        if case["case_id"].endswith(":paired"):
            raise RuntimeError("search crashed cleanly")
        return rec_bm.search(case, method, settings=settings, seed=seed, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})

    out_fb = tmp_path / "fb_out"
    res_fb = run_recovery(cases_path, out_fb, method="greedy", config_path=cfg_p, searcher=crash_on_paired)
    assert res_fb["status_counts"]["run_status"] == {"terminal_error": 2, "normal": 2}
    sdf = pd.read_parquet(out_fb / "batches" / "batch_0000" / "run_summary.parquet")
    crashed_rows = sdf[sdf["lost_archive"]]
    assert len(crashed_rows) == 2
    assert set(crashed_rows["stop_reason"]) == {"error"} and set(crashed_rows["outcome"]) == {"no_improvement"}
    assert crashed_rows["fold_calls"].isna().all() and crashed_rows["search_seconds"].isna().all()
    assert all(crashed_rows["error"].str.contains("RuntimeError: search crashed cleanly"))

    # Resuming with terminal error rows skips cleanly without retrying
    calls_after = 0
    def fail_if_called(*_a, **_kw):
        nonlocal calls_after
        calls_after += 1
        raise AssertionError("should not retry completed terminal_error batch")
    res_resume = run_recovery(cases_path, out_fb, method="greedy", config_path=cfg_p, resume=True, searcher=fail_if_called)
    assert res_resume["skipped_batches"] == 1 and calls_after == 0

    # 3. Malformed search contract (bad D/archive) fails visibly without writing completion.json
    def corrupt_search(case, method, settings=None, seed=42, folder=None):
        r = rec_bm.search(case, method, settings=settings, seed=seed, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
        r["archive"][0]["distance"] = 999
        return r

    bad_out = tmp_path / "corrupt_search_out"
    with pytest.raises(ValueError, match="distance=999"):
        run_recovery(cases_path, bad_out, method="greedy", config_path=cfg_p, searcher=corrupt_search)
    assert not (bad_out / "batches" / "batch_0000" / "completion.json").exists()

    # KeyboardInterrupt propagates cleanly rather than becoming terminal_error
    with pytest.raises(KeyboardInterrupt):
        run_recovery(cases_path, tmp_path / "kb_out", method="greedy", config_path=cfg_p, searcher=lambda *_a, **_k: (_ for _ in ()).throw(KeyboardInterrupt()))


def test_batching_atomic_resume_corruption_and_quarantine_recovery(tmp_path):
    cases_path, _ = _build_synthetic_bundle(tmp_path / "in")
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text(json.dumps({"FOLD_BUDGET": 6, "BRANCH_LIMIT": 4, "BEAM_WIDTH": 2}), encoding="utf-8")
    out_dir = tmp_path / "batched"

    # Batch 0 only (batch_size=2 cases -> 2 batches total)
    r0 = run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, batch_index=0, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    assert r0["n_batches"] == 2 and r0["completed_batches"] == 1 and r0["pending_batches"] == 1 and not r0["all_batches_complete"]

    b0_dir = out_dir / "batches" / "batch_0000"
    pre_hashes = {name: _sha256_bytes(b0_dir / name) for name in ("run_summary.parquet", "frontier.parquet", "completion.json")}

    # Resume same batch 0 -> zero search calls, byte-identical files
    r0_res = run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, batch_index=0, resume=True, searcher=lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("should skip")))
    assert r0_res["skipped_batches"] == 1 and r0_res["completed_batches"] == 0
    assert {name: _sha256_bytes(b0_dir / name) for name in pre_hashes} == pre_hashes

    # Simulate uncommitted partial batch 1 (temp + parquet without completion.json) -> resume rebuilds only batch 1
    b1_dir = out_dir / "batches" / "batch_0001"
    b1_dir.mkdir(parents=True)
    (b1_dir / ".run_summary.parquet.tmp").write_bytes(b"partial")
    (b1_dir / "frontier.parquet").write_bytes(b"partial")
    r_all = run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, resume=True, folder=lambda s: {"structure": "." * len(s), "mfe": 0.0})
    assert r_all["skipped_batches"] == 1 and r_all["completed_batches"] == 1 and r_all["all_batches_complete"] and r_all["union_keys_verified"]
    assert len(r_all["recovered_incomplete_batches"]) == 1 and r_all["recovered_incomplete_batches"][0]["batch_index"] == 1

    # Mismatch checks on resume (batch_size, workers, method, missing --resume)
    with pytest.raises(ValueError):
        run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=1, resume=True)
    with pytest.raises(ValueError):
        run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, workers=2, resume=True)
    with pytest.raises(ValueError):
        run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, resume=False)

    # Unexpected batch directory & semantic Parquet corruption with recomputed hash rejected
    (out_dir / "batches" / "batch_9999").mkdir()
    with pytest.raises(ValueError, match="Unexpected"):
        run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, resume=True)
    (out_dir / "batches" / "batch_9999").rmdir()

    # Semantic tamper on batch_0001 frontier distance WITH updated sha256 in completion.json must STILL fail read-back!
    f1_p = b1_dir / "frontier.parquet"
    c1_p = b1_dir / "completion.json"
    orig_f1_bytes, orig_c1_bytes = f1_p.read_bytes(), c1_p.read_bytes()
    try:
        fdf = pd.read_parquet(f1_p)
        idx = fdf[fdf["sequence"].notna()].index[0]
        fdf.loc[idx, "distance"] = 99
        fdf.to_parquet(f1_p, index=False)
        cmeta = json.loads(c1_p.read_text(encoding="utf-8"))
        cmeta["frontier_sha256"] = _sha256_bytes(f1_p)
        c1_p.write_text(json.dumps(cmeta), encoding="utf-8")
        with pytest.raises(ValueError, match="distance"):
            run_recovery(cases_path, out_dir, method="greedy", config_path=cfg_p, batch_size=2, resume=True)
    finally:
        f1_p.write_bytes(orig_f1_bytes)
        c1_p.write_bytes(orig_c1_bytes)


def test_real_viennarna_cli_smoke_serial_vs_parallel_equivalence(tmp_path):
    cases_path, _ = _build_synthetic_bundle(tmp_path / "syn_cli", include_setup_error=False, include_unchanged=True)
    cfg_p = tmp_path / "cli_cfg.json"
    cfg_p.write_text(json.dumps({"FOLD_BUDGET": 6, "BRANCH_LIMIT": 3, "BEAM_WIDTH": 2}), encoding="utf-8")

    out_w1 = tmp_path / "out_w1"
    out_w2 = tmp_path / "out_w2"
    cmd_base = [
        sys.executable,
        "-m",
        "scripts.run_benchmark",
        "--task",
        "recovery",
        "--cases",
        str(cases_path),
        "--split",
        "development",
        "--method",
        "all",
        "--config",
        str(cfg_p),
        "--batch-size",
        "2",
    ]
    p1 = subprocess.run([*cmd_base, "--workers", "1", "--out", str(out_w1)], capture_output=True, text=True, check=True)
    p2_b0 = subprocess.run([*cmd_base, "--workers", "2", "--batch-index", "0", "--out", str(out_w2)], capture_output=True, text=True, check=True)
    p2_res = subprocess.run([*cmd_base, "--workers", "2", "--resume", "--out", str(out_w2)], capture_output=True, text=True, check=True)
    assert "completed_batches=2" in p1.stdout and "pending_batches=1" in p2_b0.stdout and "skipped_batches=1" in p2_res.stdout

    s1 = pd.concat([pd.read_parquet(out_w1 / "batches" / f"batch_{i:04d}" / "run_summary.parquet") for i in (0, 1)], ignore_index=True)
    s2 = pd.concat([pd.read_parquet(out_w2 / "batches" / f"batch_{i:04d}" / "run_summary.parquet") for i in (0, 1)], ignore_index=True)
    f1 = pd.concat([pd.read_parquet(out_w1 / "batches" / f"batch_{i:04d}" / "frontier.parquet") for i in (0, 1)], ignore_index=True)
    f2 = pd.concat([pd.read_parquet(out_w2 / "batches" / f"batch_{i:04d}" / "frontier.parquet") for i in (0, 1)], ignore_index=True)

    assert list(s1.columns) == RUN_SUMMARY_COLUMNS and list(f1.columns) == FRONTIER_COLUMNS
    assert len(s1) == 16 and len(f1) == 112
    assert s1["run_id"].tolist() == s2["run_id"].tolist()  # scientific run_id identical across workers=1 vs workers=2!
    drop_s = ["run_config_hash", "search_seconds", "evaluation_seconds", "wall_seconds"]
    pd.testing.assert_frame_equal(s1.drop(columns=drop_s), s2.drop(columns=drop_s))
    pd.testing.assert_frame_equal(f1.drop(columns=["run_config_hash"]), f2.drop(columns=["run_config_hash"]))
