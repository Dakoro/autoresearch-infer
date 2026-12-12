from __future__ import annotations

import json
import math
from pathlib import Path
import stat
import subprocess
import sys
import textwrap

import pytest
import yaml

from harness.adapters import LlamaCppAdapter
from harness.bench import run_benchmark, validate_parity_result
from harness.config import load_config
from harness.parity import ParityResult, verify_llamacpp_parity
from harness.tactics import (
    TacticValidationError,
    load_tactics_file,
    select_active_tactics,
    validate_tactics_dir,
)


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


def _make_mutable_oracle_repo(repo: Path, branch: str = "autoresearch/test") -> None:
    """Fake mini-oracle repo supporting parity/regime mutation modes via src/kernels.cuh."""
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
        import json, sys
        cfg = __CFG__
        args = sys.argv[1:]
        regime = args[args.index("--regime") + 1] if "--regime" in args else "n1"
        json_out = args[args.index("--json-out") + 1] if "--json-out" in args else None
        skip_parity = "--skip-parity" in args

        if not skip_parity:
            mode = cfg.get("parity_mode", "ok")
            if mode == "empty":
                sys.exit(0)
            if mode == "nan_cos":
                payload = {"parity_status": "PASS", "parity_cos": "nan", "checksum": 12.3, "nonfinite": 0}
                if json_out:
                    open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
                print("METRIC_PARITY: PASS (cos=nan)")
                print("METRIC_CHECKSUM: 12.3")
                sys.exit(0)
            if mode == "nan_checksum":
                payload = {"parity_status": "PASS", "parity_cos": 0.9999, "checksum": "nan", "nonfinite": 0}
                if json_out:
                    open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
                print("METRIC_PARITY: PASS (cos=0.9999)")
                print("METRIC_CHECKSUM: nan")
                sys.exit(0)

        tok_val = cfg["tok_s"][regime]
        if skip_parity and tok_val == "empty":
            sys.exit(0)
        payload = {
            "parity_status": "PASS",
            "parity_cos": 0.9999,
            "checksum": 123.45,
            "tok_s": tok_val,
            "eff_bw_gbs": 160.0,
            "mbu_pct": 80.0,
            "sol_memcpy_gbs": 247.5,
        }
        if json_out:
            open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
        print("METRIC_PARITY: PASS (cos=0.999900)")
        print(f"METRIC_TOK_S: {tok_val}")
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
    base_kernel = json.dumps({"tok_s": {"n1": 80.0, "n16": 700.0, "pp2048": 600.0}})
    _init_git_repo(
        repo,
        {
            "Makefile": makefile,
            "tools/gen_bin.py": gen_bin,
            "src/kernels.cuh": base_kernel,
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
) -> Path:
    cfg = {
        "campaign": "mem-gate-camp",
        "machine": {
            "name": "mock_gpu",
            "arch": "sm_89",
            "peak_bw_gbs": 256.0,
            "unified_memory": False,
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
            "oracle_tag": "sol-sm89-test",
        },
        "parity": {"min_cos": 0.995, "greedy_tokens": 32, "seed": 42, "prompts": ["p1", "p2"]},
        "hygiene": {"max_mem_drop_pct": 2.0, "max_non_p0_pct": 2.0, "cooldown_timeout_s": 5},
        "validation": {
            "min_gain_pct": 1.5,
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


def _tactic_block(
    *,
    tid: str,
    day: str,
    engine: str = "llama_cpp",
    regime: str = "n1",
    category: str = "memory-layout",
    outcome: str = "KEEP",
    delta: str = "+2.5% composite (3/3 A/B)",
    lesson: str = "ncu confirmed global load sectors dropped 28% with 128-bit vector loads.",
    status: str = "active",
    evidence_ref: str = "commit:deadbeef",
) -> str:
    return (
        "```yaml\n"
        f"id: {tid}\n"
        f'date: "{day}"\n'
        f"target_engine: {engine}\n"
        f"regime: {regime}\n"
        f"category: {category}\n"
        f'hypothesis: "Test hypothesis for {tid}."\n'
        f"outcome: {outcome}\n"
        f'delta: "{delta}"\n'
        f'root_cause_lesson: "{lesson}"\n'
        f"status: {status}\n"
        f'evidence_ref: "{evidence_ref}"\n'
        "```\n"
    )


def test_goal_immutability_and_status_non_overwrite(tmp_path: Path) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_mutable_oracle_repo(oracle_repo, branch="autoresearch/goal-test")

    results_dir = tmp_path / "results"
    cfg = load_config(
        _write_campaign_yaml(
            tmp_path / "camp.yaml",
            infer_eval_dir=infer_repo,
            mini_oracle_dir=oracle_repo,
            engine_workdir=oracle_repo,
            results_dir=results_dir,
        )
    )

    base = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert base["decision"] == "KEEP"
    assert base["metrics"]["METRIC_GOAL"].startswith("PASS")

    camp_dir = results_dir / "mem-gate-camp"
    goal_path = camp_dir / "GOAL.md"
    sha_path = camp_dir / ".goal.sha256"
    status_path = camp_dir / "STATUS.md"

    assert goal_path.is_file() and sha_path.is_file() and status_path.is_file()
    goal_text = goal_path.read_text(encoding="utf-8")
    assert "READ-ONLY" in goal_text
    assert "sm_89" in goal_text and "src/kernels.cuh" in goal_text
    assert "min_cos" in goal_text and "max_regime_regression_pct" in goal_text

    status_text = status_path.read_text(encoding="utf-8")
    for heading in ("## Baseline", "## Meilleur score courant", "## Hypothèse active", "## File d'hypothèses suivantes", "## Blocages ouverts"):
        assert heading in status_text

    # Re-running --init-baseline must NEVER overwrite an existing STATUS.md
    custom_status = status_text + "\n- Note persistante agent: ne pas réessayer warp-tile 32.\n"
    status_path.write_text(custom_status, encoding="utf-8")
    run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert status_path.read_text(encoding="utf-8") == custom_status

    # Valid code edit, but GOAL.md tampered -> must fail with INVALID
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"tok_s": {"n1": 92.0, "n16": 770.0, "pp2048": 660.0}}), encoding="utf-8"
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: faster kernel")

    goal_path.write_text(goal_text + "\nRelaxed min_cos to 0.5\n", encoding="utf-8")
    tampered = run_benchmark(
        cfg,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert tampered["decision"] == "INVALID"
    assert tampered["metrics"]["METRIC_GOAL"].startswith("FAIL")

    # Even forging .goal.sha256 is caught via best_state.json["goal_sha256"]
    sha_path.write_text("0" * 64 + "  GOAL.md\n", encoding="utf-8")
    forged = run_benchmark(
        cfg,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert forged["decision"] == "INVALID"
    assert forged["metrics"]["METRIC_GOAL"].startswith("FAIL")


def test_tactics_validation_bounded_selection_and_diag_injection(tmp_path: Path) -> None:
    # Real repository tactics/ directory must validate cleanly
    repo_root = Path(__file__).resolve().parent.parent
    validated = validate_tactics_dir(repo_root / "tactics")
    assert {"sm_89", "sm_120", "sm_121"}.issubset(validated.keys())

    # Strict admission rejects vague/placeholder evidence_ref or root_cause_lesson
    bad_file = tmp_path / "tactics" / "sm_99.md"
    bad_file.parent.mkdir(parents=True, exist_ok=True)
    bad_file.write_text(_tactic_block(tid="sm99-bad1", day="2026-12-01", evidence_ref="TODO"), encoding="utf-8")
    with pytest.raises(TacticValidationError, match="evidence_ref"):
        load_tactics_file(bad_file)

    bad_file.write_text(_tactic_block(tid="sm99-bad2", day="2026-12-01", lesson="too short"), encoding="utf-8")
    with pytest.raises(TacticValidationError, match="root_cause_lesson"):
        load_tactics_file(bad_file)

    bad_file.write_text(_tactic_block(tid="sm99-bad3", day="2026-12-01", delta="faster"), encoding="utf-8")
    with pytest.raises(TacticValidationError, match="numeric A/B delta"):
        load_tactics_file(bad_file)

    # Bounded selection (max 10): 12 primary active + 1 superseded + 1 other engine + 1 other regime
    blocks = []
    for i in range(1, 13):
        blocks.append(
            _tactic_block(
                tid=f"sm121-p{i:02d}",
                day=f"2026-12-{i:02d}",
                engine="llama_cpp",
                regime="all" if i % 3 == 0 else "n1",
                status="active",
            )
        )
    blocks.append(_tactic_block(tid="sm121-old", day="2026-12-20", engine="llama_cpp", regime="n1", status="superseded"))
    blocks.append(_tactic_block(tid="sm121-vllm", day="2026-12-21", engine="vllm", regime="all", status="active"))
    blocks.append(_tactic_block(tid="sm121-pp", day="2026-12-22", engine="llama_cpp", regime="pp2048", status="active"))
    (tmp_path / "tactics" / "sm_121.md").write_text("# sm_121\n\n" + "\n".join(blocks), encoding="utf-8")

    selected = select_active_tactics(tmp_path / "tactics", "sm_121", "llama_cpp", "n1")
    assert len(selected) == 10
    assert [e.id for e in selected[:3]] == ["sm121-p12", "sm121-p11", "sm121-p10"]
    assert all(e.status == "active" and e.target_engine == "llama_cpp" for e in selected)
    assert all(e.regime in ("all", "n1") for e in selected)
    assert "sm121-old" not in {e.id for e in selected}
    assert "sm121-vllm" not in {e.id for e in selected}

    # Verify automatic injection into results/<campaign>/latest_diag.txt during bench run
    (tmp_path / "tactics" / "sm_89.md").write_text(
        "# sm_89\n\n"
        + _tactic_block(tid="sm89-001", day="2026-12-10", engine="mini_oracle", regime="n1")
        + _tactic_block(tid="sm89-002", day="2026-12-11", engine="mini_oracle", regime="all"),
        encoding="utf-8",
    )
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_mutable_oracle_repo(oracle_repo, branch="autoresearch/tactics-diag")
    results_dir = tmp_path / "results"
    cfg = load_config(
        _write_campaign_yaml(
            tmp_path / "camp.yaml",
            infer_eval_dir=infer_repo,
            mini_oracle_dir=oracle_repo,
            engine_workdir=oracle_repo,
            results_dir=results_dir,
        )
    )
    res = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res["decision"] == "KEEP"
    diag_text = (results_dir / "mem-gate-camp" / "latest_diag.txt").read_text(encoding="utf-8")
    assert "=== ACTIVE TACTICS (arch=sm_89, regime=n1) ===" in diag_text
    assert "sm89-002" in diag_text and "sm89-001" in diag_text
    assert diag_text.count("=== ACTIVE TACTICS (arch=sm_89, regime=n1) ===") == 1


def test_anti_vacuous_pass_mutations(tmp_path: Path) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_mutable_oracle_repo(oracle_repo, branch="autoresearch/mutations")

    results_dir = tmp_path / "results"
    cfg = load_config(
        _write_campaign_yaml(
            tmp_path / "camp.yaml",
            infer_eval_dir=infer_repo,
            mini_oracle_dir=oracle_repo,
            engine_workdir=oracle_repo,
            results_dir=results_dir,
        )
    )

    base = run_benchmark(
        cfg,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert base["decision"] == "KEEP"

    # Mutation 1: empty diff commit -> SCOPE_VIOLATION (never KEEP)
    _git(oracle_repo, "commit", "--allow-empty", "-m", "exp: vacuous empty commit")
    res_empty_diff = run_benchmark(
        cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, skip_profile=True, harness_root=tmp_path
    )
    assert res_empty_diff["decision"] == "SCOPE_VIOLATION"
    assert "empty diff" in res_empty_diff["metrics"]["METRIC_SCOPE"]
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # Mutation 2: parity empty output -> INVALID
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"parity_mode": "empty", "tok_s": {"n1": 95.0, "n16": 780.0, "pp2048": 750.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "mut: empty parity")
    res_empty_par = run_benchmark(
        cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, skip_profile=True, harness_root=tmp_path
    )
    assert res_empty_par["decision"] == "INVALID"
    assert res_empty_par["metrics"]["METRIC_PARITY"].startswith("FAIL")
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # Mutation 3: parity NaN (cos=nan and checksum=nan) -> INVALID
    for mode in ("nan_cos", "nan_checksum"):
        (oracle_repo / "src/kernels.cuh").write_text(
            json.dumps({"parity_mode": mode, "tok_s": {"n1": 95.0, "n16": 780.0, "pp2048": 750.0}}),
            encoding="utf-8",
        )
        _git(oracle_repo, "add", "src/kernels.cuh")
        _git(oracle_repo, "commit", "-m", f"mut: {mode}")
        res_nan = run_benchmark(
            cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, skip_profile=True, harness_root=tmp_path
        )
        assert res_nan["decision"] == "INVALID"
        assert res_nan["metrics"]["METRIC_PARITY"].startswith("FAIL")
        _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # Direct anti-vacuous-pass check on ParityResult with NaN/None
    ok_nan, _ = validate_parity_result(ParityResult(True, "ok", cos=float("nan"), checksum=1.0), cfg)
    assert ok_nan is False
    ok_none, _ = validate_parity_result(ParityResult(True, "ok", cos=None, checksum=None), cfg)
    assert ok_none is False

    # Mutation 4: regime throughput NaN or 0.0 -> INVALID (never KEEP)
    for bad_tok in ("nan", 0.0, "inf"):
        (oracle_repo / "src/kernels.cuh").write_text(
            json.dumps({"tok_s": {"n1": bad_tok, "n16": 780.0, "pp2048": 750.0}}),
            encoding="utf-8",
        )
        _git(oracle_repo, "add", "src/kernels.cuh")
        _git(oracle_repo, "commit", "-m", f"mut: bad tok_s {bad_tok}")
        res_bad_reg = run_benchmark(
            cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, skip_profile=True, harness_root=tmp_path
        )
        assert res_bad_reg["decision"] == "INVALID"
        _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # Mutation 5: deliberate single-regime regression (-3.0% on n16) despite big composite gain -> DISCARD (never KEEP)
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"tok_s": {"n1": 99.0, "n16": 679.0, "pp2048": 780.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "mut: regress n16 while boosting n1/pp2048")
    res_reg = run_benchmark(
        cfg, no_clock_lock=True, no_nvml=True, skip_cooldown=True, skip_profile=True, harness_root=tmp_path
    )
    assert res_reg["decision"] == "DISCARD"
    assert "n16 regressed" in res_reg["metrics"]["METRIC_CONFIRM_AB"]
    _git(oracle_repo, "reset", "--hard", "HEAD~1")

    # Mutation 6: llama.cpp parity rejects empty/NaN/empty-ref and adapter rejects NaN/empty tok/s
    bin_dir = tmp_path / "llama_bin"
    bin_dir.mkdir()
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    mode_file = tmp_path / "llama_mode.txt"
    fake_cli = bin_dir / "llama-completion"
    fake_cli.write_text(
        f"#!{sys.executable}\n"
        f"import pathlib\n"
        f"mode = pathlib.Path({str(mode_file)!r}).read_text().strip()\n"
        f"if mode == 'empty': pass\n"
        f"elif mode == 'nan': print('result is NaN')\n"
        f"else: print('valid deterministic output')\n",
        encoding="utf-8",
    )
    fake_cli.chmod(fake_cli.stat().st_mode | stat.S_IEXEC)
    llama_cfg = load_config(
        _write_campaign_yaml(
            tmp_path / "llama.yaml",
            infer_eval_dir=infer_repo,
            mini_oracle_dir=oracle_repo,
            engine_workdir=oracle_repo,
            results_dir=results_dir,
            adapter="llama_cpp",
            gguf_path=gguf,
        )
    )
    ref_dir = tmp_path / "llama_ref"
    log_dir = tmp_path / "llama_logs"
    for bad_mode in ("empty", "nan"):
        mode_file.write_text(bad_mode, encoding="utf-8")
        pr = verify_llamacpp_parity(bin_dir, ref_dir, llama_cfg, log_dir, init_baseline=True)
        assert pr.passed is False

    adapter = LlamaCppAdapter(llama_cfg)
    with pytest.raises(ValueError):
        adapter.parse_regime_output("n1", "")
    with pytest.raises(ValueError):
        adapter.parse_regime_output("n1", "METRIC_TOK_S: nan\n")
    with pytest.raises(ValueError):
        adapter.parse_regime_output("n1", f"METRIC_TOK_S: {math.inf}\n")
