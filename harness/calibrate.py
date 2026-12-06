from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import statistics
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.adapters import MiniOracleAdapter, RegimeResult
from harness.config import CampaignConfig, load_config, save_target_calibration
from harness.hygiene import ClockLock, run_with_record, wait_cooldown


@dataclass(frozen=True)
class CalibrationOutput:
    targets_tok_s: dict[str, float]
    sol_memcpy_gbs: float
    oracle_tag: str


def _git_describe_or_sha(repo_dir: Path) -> str:
    for args in (["describe", "--tags", "--always"], ["rev-parse", "--short", "HEAD"]):
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_dir), *args],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            continue
    return "unknown"


def format_calibration_plan(cfg: CampaignConfig) -> str:
    oracle_cfg = replace(cfg, engine=replace(cfg.engine, adapter="mini_oracle"))
    adapter = MiniOracleAdapter(oracle_cfg)
    bin_dir = cfg.paths.mini_oracle_dir / "build"
    lines = [
        f"Calibration target : {cfg.source_path}",
        f"Machine            : {cfg.machine.name} ({cfg.machine.arch}, peak_bw={cfg.machine.peak_bw_gbs} GB/s, unified={cfg.machine.unified_memory})",
        f"Clock lock / cool  : lgc={cfg.machine.clock_lock_mhz or 'none'}, cool_c={cfg.machine.cool_c}",
        f"Mini-oracle repo   : {cfg.paths.mini_oracle_dir}",
        f"Build command      : make -C {cfg.paths.mini_oracle_dir} ARCH={cfg.machine.arch}",
        "Regimes to measure :",
    ]
    for regime in cfg.regimes.active:
        cmd = adapter.regime_command(bin_dir, regime, out_json=Path(f"<log_dir>/cal_{regime}.json"))
        lines.append(f"  - {regime}: {' '.join(cmd)}")
    return "\n".join(lines)


def calibrate_target(
    target_path: Path,
    *,
    dry_run: bool = False,
    no_clock_lock: bool = False,
    no_nvml: bool = False,
    skip_cooldown: bool = False,
    skip_build: bool = False,
    log_dir: Path | None = None,
) -> CalibrationOutput | None:
    cfg = load_config(target_path)
    if dry_run:
        print(format_calibration_plan(cfg))
        return None

    oracle_cfg = replace(cfg, engine=replace(cfg.engine, adapter="mini_oracle"))
    adapter = MiniOracleAdapter(oracle_cfg)
    workdir = cfg.paths.mini_oracle_dir
    out_logs = log_dir or (cfg.paths.results_dir / cfg.campaign / "calibration")
    out_logs.mkdir(parents=True, exist_ok=True)

    if not skip_build:
        build_res = adapter.build(workdir, out_logs)
        if not build_res.ok:
            raise RuntimeError(f"mini-oracle build failed: {build_res.error} (see {build_res.log_path})")

    bin_dir = workdir / "build"
    parity = adapter.run_parity(bin_dir, out_logs, out_logs)
    if not parity.passed:
        raise RuntimeError(f"mini-oracle parity failed during calibration: {parity.details}")

    measured: dict[str, float] = {}
    sol_samples: list[float] = []

    with ClockLock(cfg.machine.clock_lock_mhz, enabled=not no_clock_lock):
        for regime in cfg.regimes.active:
            ok_cool, temp = wait_cooldown(
                cfg.machine.cool_c,
                timeout_s=cfg.hygiene.cooldown_timeout_s,
                skip=skip_cooldown,
            )
            if not ok_cool:
                raise RuntimeError(f"Cooldown timeout before calibration regime {regime} (temp={temp}C)")

            def _runner(cmd: list[str], log_path: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
                csv_path = out_logs / f"cal_{regime}.csv"
                proc, hyg = run_with_record(cmd, cfg, csv_path, log_path, timeout_s, no_nvml=no_nvml)
                if not hyg.passed:
                    raise RuntimeError(f"Calibration hygiene failed for {regime}: {hyg.summary_str()}")
                return proc

            res: RegimeResult = adapter.run_regime(bin_dir, regime, out_logs, runner=_runner, tag="cal")
            measured[regime] = res.tok_s
            if res.sol_memcpy_gbs and res.sol_memcpy_gbs > 0:
                sol_samples.append(res.sol_memcpy_gbs)

    sol_memcpy = statistics.median(sol_samples) if sol_samples else cfg.regimes.sol_memcpy_gbs
    tag = _git_describe_or_sha(workdir)
    save_target_calibration(cfg.source_path, measured, sol_memcpy, oracle_tag=tag)
    return CalibrationOutput(targets_tok_s=measured, sol_memcpy_gbs=sol_memcpy, oracle_tag=tag)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate target YAML Speed-of-Light values from mini-oracle.")
    parser.add_argument("--target", required=True, type=Path, help="Path to target YAML file.")
    parser.add_argument("--dry-run", action="store_true", help="Validate YAML and print calibration plan only.")
    parser.add_argument("--no-clock-lock", action="store_true", help="Disable nvidia-smi -lgc clock locking.")
    parser.add_argument("--no-nvml", action="store_true", help="Run without infer-gpu record/analyze.")
    parser.add_argument("--skip-cooldown", action="store_true", help="Skip GPU temperature cooldown waits.")
    args = parser.parse_args(argv)

    result = calibrate_target(
        args.target,
        dry_run=args.dry_run,
        no_clock_lock=args.no_clock_lock,
        no_nvml=args.no_nvml,
        skip_cooldown=args.skip_cooldown,
    )
    if result is not None:
        parts = ", ".join(f"{k}={v:.2f}" for k, v in result.targets_tok_s.items())
        print(f"CALIBRATED: {parts}, sol_memcpy_gbs={result.sol_memcpy_gbs:.2f}, oracle_tag={result.oracle_tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
