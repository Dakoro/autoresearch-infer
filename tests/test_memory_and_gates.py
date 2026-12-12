from __future__ import annotations

import csv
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
from harness.bench import evaluate_ab_pairs, run_benchmark, validate_parity_result
from harness.config import ConfigError, load_config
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


def _make_sequenced_oracle_repo(repo: Path, branch: str = "autoresearch/abba") -> None:
    """Fake mini-oracle repo supporting per-(id, regime) value sequences and call tracing."""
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
        bin_id = cfg.get("id", "base")

        trace_file = os.environ.get("FAKE_ORACLE_TRACE_FILE")
        if skip_parity and trace_file:
            with open(trace_file, "a", encoding="utf-8") as tf:
                tf.write(json.dumps({"id": bin_id, "regime": regime, "json_out": json_out}) + "\\n")

        seq_file = os.environ.get(f"FAKE_ORACLE_SEQ_{bin_id}_{regime}")
        if skip_parity and seq_file and os.path.exists(seq_file):
            vals = json.loads(open(seq_file, encoding="utf-8").read())
            tok_s = float(vals.pop(0) if len(vals) > 1 else vals[0])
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
            "sol_memcpy_gbs": 247.5,
        }
        if json_out:
            open(json_out, "w", encoding="utf-8").write(json.dumps(payload))
        print("METRIC_PARITY: PASS (cos=0.999900)")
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
    base_kernel = json.dumps({"id": "base", "tok_s": {"n1": 100.0, "n16": 850.0, "pp2048": 700.0}})
    _init_git_repo(
        repo,
        {
            "Makefile": makefile,
            "tools/gen_bin.py": gen_bin,
            "src/kernels.cuh": base_kernel,
        },
        branch=branch,
    )


def test_abba_execution_order_and_paired_deltas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_sequenced_oracle_repo(oracle_repo, branch="autoresearch/abba-order")

    results_dir = tmp_path / "results"
    cfg_path = _write_campaign_yaml(
        tmp_path / "abba.yaml",
        infer_eval_dir=infer_repo,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=results_dir,
    )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["regimes"]["active"] = ["n1", "n16"]
    raw["validation"]["confirm_pairs"] = 4
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = load_config(cfg_path)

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

    # Candidate with solid gain -> enters 4-pair ABBA confirmation
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "cand", "tok_s": {"n1": 101.0, "n16": 935.0, "pp2048": 700.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: faster n16 kernel")

    trace_file = tmp_path / "trace.jsonl"
    monkeypatch.setenv("FAKE_ORACLE_TRACE_FILE", str(trace_file))

    res = run_benchmark(
        cfg,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res["decision"] == "KEEP"
    assert "regimes=[n1=+1.00%, n16=+10.00%]" in res["metrics"]["METRIC_CONFIRM_AB"]

    events = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ab_events = [e for e in events if e["json_out"] and "ab_p" in Path(e["json_out"]).name]

    # Interleaved per-regime ABBA across 4 pairs:
    # pair 0: (base, cand), pair 1: (cand, base), pair 2: (base, cand), pair 3: (cand, base)
    expected_full = [
        ("base", "n1"), ("cand", "n1"), ("base", "n16"), ("cand", "n16"),
        ("cand", "n1"), ("base", "n1"), ("cand", "n16"), ("base", "n16"),
        ("base", "n1"), ("cand", "n1"), ("base", "n16"), ("cand", "n16"),
        ("cand", "n1"), ("base", "n1"), ("cand", "n16"), ("base", "n16"),
    ]
    assert [(e["id"], e["regime"]) for e in ab_events] == expected_full

    for regime in ("n1", "n16"):
        per_regime_order = [e["id"] for e in ab_events if e["regime"] == regime]
        assert per_regime_order == ["base", "cand", "cand", "base", "base", "cand", "cand", "base"]

    # Unit check on paired per-regime deltas under strong pair-to-pair thermal shift
    ab = evaluate_ab_pairs(
        pairs_a=[
            {"n1": 100.0, "n16": 850.0},
            {"n1": 90.0, "n16": 800.0},
            {"n1": 85.0, "n16": 760.0},
        ],
        pairs_b=[
            {"n1": 98.0, "n16": 918.0},   # pair 0: n1=-2.0% (one-off dip), n16=+8.0%
            {"n1": 89.8, "n16": 864.0},   # pair 1: n1=-0.22%, n16=+8.0%
            {"n1": 85.0, "n16": 820.8},   # pair 2: n1=0.0%, n16=+8.0%
        ],
        targets={"n1": 100.0, "n16": 850.0},
        weights={"n1": 1.0, "n16": 1.0},
        active=["n1", "n16"],
        min_gain_pct=1.5,
        max_regression_pct=1.5,
    )
    assert ab.passed is True
    assert ab.veto_reasons == []
    assert ab.regime_median_deltas_pct["n1"] == pytest.approx((89.8 - 90.0) / 90.0 * 100.0, rel=1e-4)
    assert ab.regime_median_deltas_pct["n16"] == pytest.approx(8.0, rel=1e-4)


def test_baseline_warmup_runs_and_target_configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parent.parent

    # Backward compatibility: existing targets without warmup_runs default to 0
    spark_cfg = load_config(repo_root / "targets" / "dgx_spark_gb10.yaml")
    assert spark_cfg.validation.warmup_runs == 0

    # Laptop target has portable hygiene defaults
    laptop_cfg = load_config(repo_root / "targets" / "rtx4070_laptop.yaml")
    assert laptop_cfg.machine.cool_c == 70.0
    assert laptop_cfg.machine.clock_lock_mhz is None
    assert laptop_cfg.validation.warmup_runs == 1

    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_sequenced_oracle_repo(oracle_repo, branch="autoresearch/warmup-test")

    results_dir = tmp_path / "results"
    cfg_path = _write_campaign_yaml(
        tmp_path / "warmup.yaml",
        infer_eval_dir=infer_repo,
        mini_oracle_dir=oracle_repo,
        engine_workdir=oracle_repo,
        results_dir=results_dir,
    )

    # Negative warmup_runs rejected by strict config validation
    bad_path = tmp_path / "bad_warmup.yaml"
    bad_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bad_raw["validation"]["warmup_runs"] = -1
    bad_path.write_text(yaml.safe_dump(bad_raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ConfigError, match="warmup_runs"):
        load_config(bad_path)

    trace_file = tmp_path / "warmup_trace.jsonl"
    monkeypatch.setenv("FAKE_ORACLE_TRACE_FILE", str(trace_file))

    # 1. warmup_runs == 0 -> NO warmup executions before baseline
    cfg_zero = load_config(cfg_path)
    assert cfg_zero.validation.warmup_runs == 0
    res_zero = run_benchmark(
        cfg_zero,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res_zero["decision"] == "KEEP"
    assert res_zero["metrics"]["METRIC_CONFIRM_AB"] == "SKIPPED (baseline)"
    zero_events = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert not any("warmup" in Path(e["json_out"]).name for e in zero_events)
    assert len(zero_events) == 3  # only n1, n16, pp2048 stage-1

    # 2. warmup_runs == 2 -> 2 unscored warmup passes run BEFORE scored baseline measurement
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["validation"]["warmup_runs"] = 2
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg_warm = load_config(cfg_path)

    # Cold first two runs (105.0, 102.0), then steady warm third run (98.0) -> baseline must record 98.0
    seq_n1 = tmp_path / "base_n1_seq.json"
    seq_n1.write_text(json.dumps([105.0, 102.0, 98.0]), encoding="utf-8")
    monkeypatch.setenv("FAKE_ORACLE_SEQ_base_n1", str(seq_n1))
    trace_file.write_text("", encoding="utf-8")

    res_warm = run_benchmark(
        cfg_warm,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res_warm["decision"] == "KEEP"
    assert res_warm["metrics"]["METRIC_CONFIRM_AB"] == "SKIPPED (baseline, warmup_runs=2)"
    warm_events = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = [Path(e["json_out"]).name for e in warm_events]
    assert names[:6] == [
        "warmup0_n1.json",
        "warmup0_n16.json",
        "warmup0_pp2048.json",
        "warmup1_n1.json",
        "warmup1_n16.json",
        "warmup1_pp2048.json",
    ]
    assert all(n.startswith("s1_") for n in names[6:])

    state = json.loads((results_dir / "mem-gate-camp" / "best_state.json").read_text(encoding="utf-8"))
    assert state["regimes"]["n1"] == pytest.approx(98.0)

    # Warmup runs must not add extra rows to results.tsv (2 baseline runs total so far)
    with (results_dir / "mem-gate-camp" / "results.tsv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert len(rows) == 2

    # 3. --no-warmup (no_warmup=True) suppresses warmup even when warmup_runs > 0
    monkeypatch.delenv("FAKE_ORACLE_SEQ_base_n1", raising=False)
    trace_file.write_text("", encoding="utf-8")
    res_nowarm = run_benchmark(
        cfg_warm,
        init_baseline=True,
        no_clock_lock=True,
        no_nvml=True,
        no_warmup=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res_nowarm["decision"] == "KEEP"
    assert res_nowarm["metrics"]["METRIC_CONFIRM_AB"] == "SKIPPED (baseline)"
    nowarm_events = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert not any("warmup" in Path(e["json_out"]).name for e in nowarm_events)


def test_stage1_thermal_noise_keep_vs_persistent_ab_regression_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    infer_repo = tmp_path / "infer-eval"
    oracle_repo = tmp_path / "mini-oracle"
    _init_git_repo(infer_repo, {"README.md": "infer-eval\n"}, branch="main")
    _make_sequenced_oracle_repo(oracle_repo, branch="autoresearch/veto-arbitration")

    results_dir = tmp_path / "results"
    cfg = load_config(
        _write_campaign_yaml(
            tmp_path / "veto.yaml",
            infer_eval_dir=infer_repo,
            mini_oracle_dir=oracle_repo,
            engine_workdir=oracle_repo,
            results_dir=results_dir,
        )
    )

    # Cold baseline recorded at n1=102.6, n16=850.0, pp2048=700.0
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "base", "tok_s": {"n1": 102.6, "n16": 850.0, "pp2048": 700.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "baseline cold snapshot")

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

    # Case A: Candidate has real +9.5% n16 gain, but warm stage-1 shows -3.5% on untouched n1
    # vs cold baseline (exceeds max_regime_regression_pct=1.5%). During warm A/B, both base
    # and cand run warm (~98.5 vs ~98.2 on n1, -0.3% median delta) -> must KEEP.
    seq_base_n1 = tmp_path / "base_warm_n1.json"
    seq_base_n1.write_text(json.dumps([98.5, 98.4, 98.5]), encoding="utf-8")
    seq_cand_n1 = tmp_path / "cand_warm_n1.json"
    # Stage-1: 99.0 (-3.5% vs cold 102.6); Pair 0: 96.4 (-2.13% transient), Pair 1: 98.2 (-0.20%), Pair 2: 98.2 (-0.30%)
    seq_cand_n1.write_text(json.dumps([99.0, 96.4, 98.2, 98.2]), encoding="utf-8")
    monkeypatch.setenv("FAKE_ORACLE_SEQ_base_n1", str(seq_base_n1))
    monkeypatch.setenv("FAKE_ORACLE_SEQ_cand_n1", str(seq_cand_n1))

    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "cand", "tok_s": {"n1": 98.2, "n16": 931.0, "pp2048": 705.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: real n16 tensor core gain with stage-1 thermal dip on n1")

    res_keep = run_benchmark(
        cfg,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res_keep["decision"] == "KEEP"
    assert res_keep["metrics"]["METRIC_CONFIRM_AB"].startswith("PASS (3/3 pairs won")
    assert "regimes=[" in res_keep["metrics"]["METRIC_CONFIRM_AB"]
    assert "n1=-0.30%" in res_keep["metrics"]["METRIC_CONFIRM_AB"]

    monkeypatch.delenv("FAKE_ORACLE_SEQ_base_n1", raising=False)
    monkeypatch.delenv("FAKE_ORACLE_SEQ_cand_n1", raising=False)
    state_after_keep = json.loads((results_dir / "mem-gate-camp" / "best_state.json").read_text(encoding="utf-8"))

    # Case B: Candidate has huge composite gain (+15% n16, +15% pp2048) but a REAL persistent
    # -3.0% regression on active regime n1 across A/B pairs -> must DISCARD (never KEEP).
    (oracle_repo / "src/kernels.cuh").write_text(
        json.dumps({"id": "regressed", "tok_s": {"n1": 95.0, "n16": 1070.0, "pp2048": 810.0}}),
        encoding="utf-8",
    )
    _git(oracle_repo, "add", "src/kernels.cuh")
    _git(oracle_repo, "commit", "-m", "exp: genuine n1 regression masked by n16/pp2048 gain")

    res_discard = run_benchmark(
        cfg,
        no_clock_lock=True,
        no_nvml=True,
        skip_cooldown=True,
        skip_profile=True,
        harness_root=tmp_path,
    )
    assert res_discard["decision"] == "DISCARD"
    assert res_discard["metrics"]["METRIC_CONFIRM_AB"].startswith("FAIL (")
    assert "n1 regressed" in res_discard["metrics"]["METRIC_CONFIRM_AB"]
    assert "regimes=[" in res_discard["metrics"]["METRIC_CONFIRM_AB"]

    # Best state must remain untouched after DISCARD
    state_after_discard = json.loads((results_dir / "mem-gate-camp" / "best_state.json").read_text(encoding="utf-8"))
    assert state_after_discard == state_after_keep
