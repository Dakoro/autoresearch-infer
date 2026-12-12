from __future__ import annotations

import csv
import json
from pathlib import Path
import stat
import subprocess
import sys
import textwrap
from typing import Any

import pytest
import yaml

from harness.adapters import MiniOracleAdapter
from harness.bench import (
    check_regression_veto,
    compute_composite_score,
    evaluate_ab_pairs,
    run_benchmark,
)
from harness.calibrate import calibrate_target, format_calibration_plan
from harness.config import ConfigError, load_config
from harness.hygiene import HygieneReport, evaluate_hygiene_json
from harness.parity import verify_llamacpp_parity, verify_mini_oracle_parity


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


def _init_git_repo(repo: Path, files: dict[str, str], branch: str = "main") -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", branch)
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test Runner")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "init")


def _make_fake_oracle_repo(repo: Path, branch: str = "autoresearch/test") -> None:
    """Create a fake mini-oracle git repo whose Makefile generates a Python-backed binary."""
    makefile = (
        ".PHONY: all build/mini-oracle\n"
        "all: build/mini-oracle\n"
        "build/mini-oracle:\n"
        "\tmkdir -p build\n"
        f'\t"{sys.executable}" tools/gen_bin.py src/kernels.cuh build/mini-oracle\n'
    )
    fake_bin_template = textwrap.dedent(
        """\
        #!__PYTHON__
        import json, os, sys
        cfg = __CFG__
        args = sys.argv[1:]
        regime = args[args.index("--regime") + 1] if "--regime" in args else "n1"
        json_out = args[args.index("--json-out") + 1] if "--json-out" in args else None
        skip_parity = "--skip-parity" in args
        if not skip_parity and cfg.get("inject_bug"):
            payload = {"parity_status": "FAIL", "parity_cos": 0.2833, "checksum": 1.0, "nonfinite": 0}
            if json_out:
                open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
            print("METRIC_PARITY: FAIL (cos=0.283300, nonfinite=0)")
            sys.exit(2)
        seq_key = f"FAKE_ORACLE_SEQ_{cfg.get('id', 'base')}_{regime}"
        seq_file = os.environ.get(seq_key)
        if skip_parity and seq_file and os.path.exists(seq_file):
            vals = json.loads(open(seq_file, encoding="utf-8").read())
            tok_s = vals.pop(0) if len(vals) > 1 else vals[0]
            open(seq_file, "w", encoding="utf-8").write(json.dumps(vals))
        else:
            tok_s = float(cfg["tok_s"][regime])
        payload = {
            "parity_status": "PASS",
            "parity_cos": 0.9999,
            "checksum": 123.45,
            "tok_s": tok_s,
            "eff_bw_gbs": tok_s * 2.0,
            "mbu_pct": 80.0,
            "sol_memcpy_gbs": float(cfg.get("sol_memcpy_gbs", 247.5)),
        }
        if json_out:
            open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
        print("METRIC_PARITY: PASS (cos=0.999900)")
        print(f"METRIC_SOL_MEMCPY_GBS: {payload['sol_memcpy_gbs']:.2f}")
        print(f"METRIC_TOK_S: {tok_s:.2f}")
        print("METRIC_CHECKSUM: 123.450000")
        """
    )
    gen_bin = (
        "import json, stat, sys\n"
        "from pathlib import Path\n"
        f"TEMPLATE = {fake_bin_template!r}\n"
        "cfg = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "out = Path(sys.argv[2])\n"
        "script = TEMPLATE.replace('__PYTHON__', sys.executable).replace('__CFG__', repr(cfg))\n"
        "out.write_text(script, encoding='utf-8')\n"
        "out.chmod(out.stat().st_mode | stat.S_IEXEC)\n"
    )
    base_kernel = json.dumps(
        {"id": "base", "tok_s": {"n1": 80.0, "n16": 700.0, "pp2048": 600.0}, "sol_memcpy_gbs": 247.5}
    )
    _init_git_repo(
        repo,
        {
            "Makefile": makefile,
            "tools/gen_bin.py": gen_bin,
            "src/kernels.cuh": base_kernel,
            "README.md": "fake oracle\n",
        },
        branch=branch,
    )

def _write_campaign_yaml(
    path: Path,
    *,
    infer_eval_dir: Path,
    mini_oracle_dir: Path,
    engine_workdir: Path,
    results_dir: Path,
    adapter: str = "mini_oracle",
    gguf_path: Path | None = None,
    unified_memory: bool = False,
    min_gain_pct: float = 1.5,
) -> Path:
    cfg = {
        "campaign": "test-camp",
        "machine": {
            "name": "mock_gpu",
            "arch": "sm_89",
            "peak_bw_gbs": 256.0,
            "unified_memory": unified_memory,
            "clock_lock_mhz": None,
            "cool_c": 60.0,
            "record_hz": 20.0,
        },
        "paths": {
            "infer_eval_dir": str(infer_eval_dir),
            "mini_oracle_dir": str(mini_oracle_dir),
            "engine_workdir": str(engine_workdir),
            "results_dir": str(results_dir),
        },
        "engine": {
            "adapter": adapter,
            "model_profile": "qwen3-4b",
            "quant": "q4_0",
            "gguf_path": str(gguf_path) if gguf_path else None,
        },
        "scope": {"allowed_file": "src/kernels.cuh"},
        "regimes": {
            "active": ["n1", "n16", "pp2048"],
            "weights": {"n1": 1.0, "n16": 1.0, "pp2048": 1.0},
            "targets_tok_s": {"n1": 100.0, "n16": 800.0, "pp2048": 800.0},
            "sol_memcpy_gbs": 247.5,
        },
        "parity": {"min_cos": 0.995, "greedy_tokens": 32, "seed": 42, "prompts": ["p1", "p2"]},
        "hygiene": {"max_mem_drop_pct": 2.0, "max_non_p0_pct": 2.0, "cooldown_timeout_s": 5},
        "validation": {
            "min_gain_pct": min_gain_pct,
            "max_regime_regression_pct": 1.5,
            "confirm_pairs": 3,
            "build_timeout_s": 30,
            "parity_timeout_s": 30,
            "regime_timeout_s": 30,
        },
        "profiling": {"enabled": True, "regime": "n1", "ncu_skip": 0, "ncu_count": 5, "ncu_timeout_s": 30},
    }
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def test_weighted_composite_score_and_regression_veto() -> None:
    targets = {"n1": 100.0, "n16": 800.0, "pp2048": 800.0}
    weights = {"n1": 2.0, "n16": 1.0, "pp2048": 1.0}
    regimes = {"n1": 100.0, "n16": 400.0, "pp2048": 800.0}
    # (1.0^2 * 0.5^1 * 1.0^1)^(1/4) = 0.5^0.25
    score = compute_composite_score(regimes, targets, weights, ["n1", "n16", "pp2048"])
    assert score == pytest.approx(0.5**0.25, rel=1e-6)

    best = {"n1": 100.0, "n16": 800.0, "pp2048": 800.0}
    cand_bad = {"n1": 110.0, "n16": 780.0, "pp2048": 850.0}  # n16 regresses -2.5%
    vetoed, reasons = check_regression_veto(cand_bad, best, ["n1", "n16", "pp2048"], max_regression_pct=1.5)
    assert vetoed is True
    assert any("n16" in r for r in reasons)

    cand_ok = {"n1": 105.0, "n16": 792.0, "pp2048": 800.0}  # n16 -1.0% within 1.5%
    vetoed_ok, _ = check_regression_veto(cand_ok, best, ["n1", "n16", "pp2048"], max_regression_pct=1.5)
    assert vetoed_ok is False


def test_hygiene_rules_dedicated_and_unified_memory() -> None:
    # Dedicated GPU fails on mem_mhz drop > 2%
    rep_mem = evaluate_hygiene_json(
        {"sw_thermal_s": 0.0, "hw_thermal_s": 0.0, "mem_mhz_drop_pct": 15.0, "pstate_non_p0_pct": 0.0},
        unified_memory=False,
    )
    assert rep_mem.passed is False
    assert any("mem_drop" in r for r in rep_mem.reasons)

    # Thermal throttling fails regardless of memory architecture
    rep_therm = evaluate_hygiene_json(
        {"sw_thermal_s": 0.5, "hw_thermal_s": 0.0, "mem_mhz_drop_pct": None, "pstate_non_p0_pct": 0.0},
        unified_memory=True,
    )
    assert rep_therm.passed is False
    assert any("sw_thermal" in r for r in rep_therm.reasons)

    # DGX Spark GB10 (unified_memory=True): missing mem_mhz is tolerated cleanly
    rep_spark = evaluate_hygiene_json(
        {"sw_thermal_s": 0.0, "hw_thermal_s": 0.0, "mem_mhz_drop_pct": None, "pstate_non_p0_pct": 0.0},
        unified_memory=True,
    )
    assert rep_spark.passed is True
    assert rep_spark.mem_drop_pct is None


def test_parity_llamacpp_greedy_divergence(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ref_dir = tmp_path / "ref"
    log_dir = tmp_path / "logs"
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")

    fake_cli = bin_dir / "llama-completion"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("good", encoding="utf-8")
    fake_cli.write_text(
        f"#!{sys.executable}\n"
        f"import pathlib, sys\n"
        f"mode = pathlib.Path({str(mode_file)!r}).read_text().strip()\n"
        f"prompt = sys.argv[sys.argv.index('-p') + 1]\n"
        f"print(f'ok:{{prompt}}' if mode == 'good' else f'diverged:{{prompt}}')\n",
        encoding="utf-8",
    )
    fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)

    yaml_path = _write_campaign_yaml(
        tmp_path / "llama.yaml",
        infer_eval_dir=tmp_path,
        mini_oracle_dir=tmp_path,
        engine_workdir=tmp_path,
        results_dir=tmp_path / "res",
        adapter="llama_cpp",
        gguf_path=gguf,
    )
    cfg = load_config(yaml_path)

    base = verify_llamacpp_parity(bin_dir, ref_dir, cfg, log_dir, init_baseline=True)
    assert base.passed is True
    assert base.greedy_match_pct == 100.0

    ok_res = verify_llamacpp_parity(bin_dir, ref_dir, cfg, log_dir, init_baseline=False)
    assert ok_res.passed is True

    mode_file.write_text("bad", encoding="utf-8")
    bad_res = verify_llamacpp_parity(bin_dir, ref_dir, cfg, log_dir, init_baseline=False)
    assert bad_res.passed is False
    assert bad_res.greedy_match_pct == 0.0


def test_scope_violation_and_parity_invalid_and_two_stage_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_fake_oracle_repo(oracle_repo, branch="autoresearch/rtx4070")

    results_dir = tmp_path / "results"
    cfg_path = _write_campaign_yaml(
        tmp_path / "camp.yaml",
        infer_eval_dir=infer_repo,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=results_dir,
        min_gain_pct=1.5,
    )
    cfg = load_config(cfg_path)

    profile_calls: list[bool] = []

    def _fake_profile_hook(adapter, bin_dir, cfg, campaign_dir, log_dir, *, is_baseline=False):
        profile_calls.append(is_baseline)
        (campaign_dir / "ref.ncu-rep").write_text("rep", encoding="utf-8")
        (campaign_dir / "latest_diag.txt").write_text("diag", encoding="utf-8")
        return campaign_dir / "latest_diag.json", campaign_dir / "latest_diag.txt"

    monkeypatch.setattr("harness.bench.run_profile_hook", _fake_profile_hook)

    # 1. Init baseline
    base = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        harness_root=tmp_path,
    )
    assert base["decision"] == "KEEP"
    assert profile_calls == [True]
    assert (results_dir / "test-camp" / "best_bin" / "mini-oracle").is_file()

    # 2. Scope violation (second file modified)
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "scope", "tok_s": {"n1": 90.0, "n16": 750.0, "pp2048": 650.0}}), encoding="utf-8"
    )
    (oracle_repo / "README.md").write_text("illegal edit\n", encoding="utf-8")
    _git(oracle_repo, "add", ".")
    _git(oracle_repo, "commit", "-m", "exp: out of scope")
    res_scope = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_scope["decision"] == "SCOPE_VIOLATION"
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # 3. Parity failure (simulated --inject-bug)
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "bug", "inject_bug": True, "tok_s": {"n1": 99.0, "n16": 790.0, "pp2048": 790.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: broken dequant")
    res_par = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_par["decision"] == "INVALID"
    assert res_par["metrics"]["METRIC_PARITY"].startswith("FAIL")
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # 4. Fast DISCARD (Stage 1 below min_gain_pct -> Stage 2 NOT called)
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "slow", "tok_s": {"n1": 80.2, "n16": 700.0, "pp2048": 600.0}}), encoding="utf-8"
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: negligible gain")
    res_disc = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_disc["decision"] == "DISCARD"
    assert res_disc["metrics"]["METRIC_CONFIRM_AB"].startswith("SKIPPED")
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # 5. NOISE_DISCARD (Stage 1 beats record, but Stage 2 A/B fails)
    for r, seq in [("n1", [90.0, 80.0, 79.5, 80.1]), ("n16", [760.0, 700.0, 698.0, 701.0]), ("pp2048", [650.0, 600.0, 599.0, 600.0])]:
        sf = tmp_path / f"noise_{r}.json"
        sf.write_text(json.dumps(seq), encoding="utf-8")
        monkeypatch.setenv(f"FAKE_ORACLE_SEQ_noisy_{r}", str(sf))
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "noisy", "tok_s": {"n1": 90.0, "n16": 760.0, "pp2048": 650.0}}), encoding="utf-8"
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: noisy spike")
    res_noise = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_noise["decision"] == "NOISE_DISCARD"
    assert res_noise["metrics"]["METRIC_CONFIRM_AB"].startswith("FAIL")
    assert len(profile_calls) == 1  # not called on noise_discard
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # 6. Confirmed KEEP (Stage 1 + A/B 3/3 win -> updates best_bin + calls profile_hook + logs 3 SHAs)
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "fast", "tok_s": {"n1": 92.0, "n16": 770.0, "pp2048": 650.0}}), encoding="utf-8"
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: real optimization")
    res_keep = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_keep["decision"] == "KEEP"
    assert res_keep["metrics"]["METRIC_CONFIRM_AB"].startswith("PASS (3/3 pairs won")
    assert profile_calls == [True, False]

    # Verify results.tsv has atomic rows with all 3 Git SHAs
    tsv_path = results_dir / "test-camp" / "results.tsv"
    with tsv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    decisions = [r["decision"] for r in rows]
    assert decisions == ["baseline", "scope_violation", "invalid", "discard", "noise_discard", "keep"]
    for row in rows:
        assert row["infer_eval_sha"] and row["infer_eval_sha"] != "nogit"
        assert row["oracle_sha"] and row["oracle_sha"] != "nogit"
        assert row["engine_sha"] and row["engine_sha"] != "nogit"


def test_hygiene_fail_with_single_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_fake_oracle_repo(oracle_repo, branch="autoresearch/hygiene")

    cfg_path = _write_campaign_yaml(
        tmp_path / "hyg.yaml",
        infer_eval_dir=infer_repo,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=tmp_path / "results",
    )
    cfg = load_config(cfg_path)

    attempts = 0

    def _always_throttled(cmd, cfg, csv_path, log_path, timeout_s, *, no_nvml=False):
        nonlocal attempts
        attempts += 1
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return proc, HygieneReport(False, 12.0, 5.0, 1.2, ["sw_thermal_s=1.20"])

    monkeypatch.setattr("harness.bench.run_with_record", _always_throttled)
    monkeypatch.setattr("harness.bench.run_preflight", lambda cfg, log_dir: (True, {}))

    res = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=False,
        skip_cooldown=True,
        harness_root=tmp_path,
    )
    assert res["decision"] == "HYGIENE_FAIL"
    assert attempts == 2  # initial run + exactly 1 retry


def test_calibrate_dry_run_and_yaml_update(tmp_path: Path) -> None:
    oracle_repo = tmp_path / "mini-oracle"
    _make_fake_oracle_repo(oracle_repo, branch="main")
    target_yaml = _write_campaign_yaml(
        tmp_path / "target.yaml",
        infer_eval_dir=tmp_path,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=tmp_path / "results",
    )

    cfg = load_config(target_yaml)
    plan = format_calibration_plan(cfg)
    assert "make -C" in plan and "--regime n1" in plan and "--regime pp2048" in plan

    out = calibrate_target(
        target_yaml,
        dry_run=False,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
    )
    assert out is not None
    assert out.targets_tok_s == {"n1": 80.0, "n16": 700.0, "pp2048": 600.0}
    assert out.sol_memcpy_gbs == pytest.approx(247.5)

    reloaded = load_config(target_yaml)
    assert reloaded.regimes.targets_tok_s["n1"] == 80.0
    assert reloaded.regimes.targets_tok_s["n16"] == 700.0
    assert reloaded.regimes.targets_tok_s["pp2048"] == 600.0
    assert reloaded.regimes.sol_memcpy_gbs == pytest.approx(247.5)


def test_ab_quorum_logic() -> None:
    targets = {"n1": 100.0}
    weights = {"n1": 1.0}
    # 2/3 pairs won with +3% median gain -> PASS (quorum ceil(2/3 * 3) = 2)
    ab_pass = evaluate_ab_pairs(
        [{"n1": 80.0}, {"n1": 80.0}, {"n1": 80.0}],
        [{"n1": 83.0}, {"n1": 79.8}, {"n1": 82.8}],
        targets,
        weights,
        ["n1"],
        min_gain_pct=1.5,
        max_regression_pct=1.5,
    )
    assert ab_pass.passed is True
    assert ab_pass.pairs_won == 2

    # Only 1/3 pairs won -> FAIL
    ab_fail = evaluate_ab_pairs(
        [{"n1": 80.0}, {"n1": 80.0}, {"n1": 80.0}],
        [{"n1": 85.0}, {"n1": 79.9}, {"n1": 79.8}],
        targets,
        weights,
        ["n1"],
        min_gain_pct=1.5,
        max_regression_pct=1.5,
    )
    assert ab_fail.passed is False
    assert ab_fail.pairs_won == 1


def test_scope_allowed_files_compat_goal_and_extra_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_fake_oracle_repo(oracle_repo, branch="autoresearch/multi-scope")
    (oracle_repo / "src/layer_graph.cuh").write_text("// initial graph\n", encoding="utf-8")
    (oracle_repo / "src/parity.cuh").write_text("// immutable parity\n", encoding="utf-8")
    (oracle_repo / "src/main.cu").write_text("// immutable main\n", encoding="utf-8")
    _git(oracle_repo, "add", ".")
    _git(oracle_repo, "commit", "-m", "add graph, parity, and main files")

    results_dir = tmp_path / "results"
    cfg_path = _write_campaign_yaml(
        tmp_path / "multi_scope.yaml",
        infer_eval_dir=infer_repo,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=results_dir,
    )

    # 1. Backward compatibility with legacy single scope.allowed_file
    legacy_cfg = load_config(cfg_path)
    assert legacy_cfg.scope.allowed_file == "src/kernels.cuh"
    assert legacy_cfg.scope.allowed_files == ("src/kernels.cuh",)

    # 2. Switch to multi-file scope.allowed_files + explicit/PDL/multistream extra_args
    raw_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_yaml["scope"] = {"allowed_files": ["src/kernels.cuh", "src/layer_graph.cuh"]}
    extra_flags = ["--graph-mode", "explicit", "--pdl", "1", "--multistream", "1"]
    raw_yaml["engine"]["extra_args"] = extra_flags
    cfg_path.write_text(yaml.safe_dump(raw_yaml, sort_keys=False), encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.scope.allowed_files == ("src/kernels.cuh", "src/layer_graph.cuh")
    assert cfg.scope.allowed_file == "src/kernels.cuh"

    # Reject empty or unsafe scope.allowed_files
    bad_yaml = tmp_path / "bad_scope.yaml"
    bad_raw = dict(raw_yaml)
    bad_raw["scope"] = {"allowed_files": []}
    bad_yaml.write_text(yaml.safe_dump(bad_raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_yaml)
    bad_raw["scope"] = {"allowed_files": ["src/kernels.cuh", "../escape.cuh"]}
    bad_yaml.write_text(yaml.safe_dump(bad_raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_yaml)

    # 3. Verify MiniOracleAdapter forwards extra_args without collision
    adapter = MiniOracleAdapter(cfg)
    regime_cmd = adapter.regime_command(tmp_path / "bin", "n1", out_json=tmp_path / "out.json")
    ncu_cmd = adapter.ncu_command(tmp_path / "bin", "n1")
    for cmd in (regime_cmd, ncu_cmd):
        assert cmd[-len(extra_flags) :] == extra_flags
        assert cmd.count("--graph-mode") == 1
        assert cmd.count("--pdl") == 1
        assert cmd.count("--multistream") == 1

    # Mock profile hook for end-to-end scope + GOAL.md checks
    def _fake_profile_hook(adp, bin_dir, c, campaign_dir, log_dir, *, is_baseline=False):
        del adp, bin_dir, c, log_dir, is_baseline
        (campaign_dir / "latest_diag.txt").write_text("diag\n", encoding="utf-8")
        return campaign_dir / "latest_diag.json", campaign_dir / "latest_diag.txt"

    monkeypatch.setattr("harness.bench.run_profile_hook", _fake_profile_hook)

    # Baseline creates GOAL.md listing all allowed_files
    base = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        harness_root=tmp_path,
    )
    assert base["decision"] == "KEEP"
    goal_text = (results_dir / "test-camp" / "GOAL.md").read_text(encoding="utf-8")
    assert "`src/kernels.cuh`" in goal_text
    assert "`src/layer_graph.cuh`" in goal_text
    parity_logs = list((results_dir / "test-camp" / "iters").glob("*/parity_mini_oracle.log"))
    assert parity_logs
    assert "--graph-mode explicit --pdl 1 --multistream 1" in parity_logs[0].read_text(encoding="utf-8")

    # 4. Edit to second allowed file (src/layer_graph.cuh) is accepted
    (oracle_repo / "src/layer_graph.cuh").write_text("// explicit PDL edge\n", encoding="utf-8")
    _git(oracle_repo, "add", "src/layer_graph.cuh")
    _git(oracle_repo, "commit", "-m", "exp: tune layer graph")
    res_ok = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_ok["metrics"]["METRIC_SCOPE"].startswith("PASS")
    assert res_ok["decision"] != "SCOPE_VIOLATION"
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # 5. Edit touching locked file outside allowed_files (src/parity.cuh) is rejected
    (oracle_repo / "src/layer_graph.cuh").write_text("// legal edit\n", encoding="utf-8")
    (oracle_repo / "src/parity.cuh").write_text("// tampered parity\n", encoding="utf-8")
    _git(oracle_repo, "add", "src/layer_graph.cuh", "src/parity.cuh")
    _git(oracle_repo, "commit", "-m", "exp: illegal parity edit")
    res_bad = run_benchmark(cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, harness_root=tmp_path)
    assert res_bad["decision"] == "SCOPE_VIOLATION"
    assert res_bad["metrics"]["METRIC_SCOPE"].startswith("FAIL")
    assert "src/parity.cuh" in res_bad["metrics"]["METRIC_SCOPE"]
    _git(oracle_repo, "reset", "--hard", "HEAD~1")
