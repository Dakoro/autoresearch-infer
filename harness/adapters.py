from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Callable

from harness.config import CampaignConfig
from harness.parity import ParityResult, verify_llamacpp_parity, verify_mini_oracle_parity

_METRIC_FLOAT_RE = {
    "tok_s": re.compile(r"^METRIC_TOK_S:\s*([^\s]+)", re.MULTILINE),
    "eff_bw_gbs": re.compile(r"^METRIC_EFF_BW_GBS:\s*([^\s]+)", re.MULTILINE),
    "mbu_pct": re.compile(r"^METRIC_MBU_PCT:\s*([^\s]+)", re.MULTILINE),
    "sol_memcpy_gbs": re.compile(r"^METRIC_SOL_MEMCPY_GBS:\s*([^\s]+)", re.MULTILINE),
}
_LLAMA_BENCH_ROW_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|(.+)\|$")


def _validate_positive_finite(value: Any, name: str, regime: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"Missing or non-numeric {name} for regime {regime}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {name}={value!r} for regime {regime}") from exc
    if not math.isfinite(num) or num <= 0.0:
        raise ValueError(f"Non-positive or non-finite {name}={num} for regime {regime}")
    return num


def _validate_optional_finite(value: Any, name: str, regime: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Invalid boolean {name} for regime {regime}")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Non-numeric {name}={value!r} for regime {regime}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite {name}={num} for regime {regime}")
    return num


@dataclass(frozen=True)
class BuildResult:
    ok: bool
    duration_s: float
    log_path: Path
    error: str = ""


@dataclass(frozen=True)
class RegimeResult:
    regime: str
    tok_s: float
    eff_bw_gbs: float | None = None
    mbu_pct: float | None = None
    sol_memcpy_gbs: float | None = None
    raw_metrics: dict[str, Any] = field(default_factory=dict)
    log_path: Path | None = None


CmdRunner = Callable[[list[str], Path, float], subprocess.CompletedProcess[str]]


def default_cmd_runner(cmd: list[str], log_path: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    log_path.write_text(
        f"$ {' '.join(cmd)}\n[returncode={proc.returncode}]\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    return proc


class EngineAdapter(ABC):
    def __init__(self, cfg: CampaignConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def build(self, workdir: Path, log_dir: Path) -> BuildResult:
        """Incremental build of the target engine binary."""

    @abstractmethod
    def snapshot_binary(self, workdir: Path, dst_dir: Path) -> Path:
        """Copy freshly built binaries into an isolated directory for A/B confirmation."""

    @abstractmethod
    def run_parity(
        self,
        bin_dir: Path,
        ref_dir: Path,
        log_dir: Path,
        *,
        init_baseline: bool = False,
    ) -> ParityResult:
        """Run numerical parity gate before any timing."""

    @abstractmethod
    def regime_command(self, bin_dir: Path, regime: str, out_json: Path | None = None) -> list[str]:
        """Build the exact CLI command for one benchmark regime."""

    @abstractmethod
    def parse_regime_output(self, regime: str, stdout: str, out_json: Path | None = None) -> RegimeResult:
        """Parse tok/s and auxiliary throughput metrics from command output."""

    def run_regime(
        self,
        bin_dir: Path,
        regime: str,
        log_dir: Path,
        *,
        runner: CmdRunner | None = None,
        tag: str = "run",
    ) -> RegimeResult:
        log_dir.mkdir(parents=True, exist_ok=True)
        out_json = log_dir / f"{tag}_{regime}.json"
        if out_json.exists():
            out_json.unlink()
        log_path = log_dir / f"{tag}_{regime}.log"
        cmd = self.regime_command(bin_dir, regime, out_json=out_json)
        exec_fn = runner or default_cmd_runner
        proc = exec_fn(cmd, log_path, self.cfg.validation.regime_timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"Regime {regime} failed (exit={proc.returncode}); see {log_path}")
        if not proc.stdout.strip() and not out_json.is_file():
            raise ValueError(f"Regime {regime} produced empty output (no stdout and no JSON); see {log_path}")
        res = self.parse_regime_output(regime, proc.stdout, out_json=out_json)
        tok_s = _validate_positive_finite(res.tok_s, "tok_s", regime)
        eff_bw = _validate_optional_finite(res.eff_bw_gbs, "eff_bw_gbs", regime)
        mbu_pct = _validate_optional_finite(res.mbu_pct, "mbu_pct", regime)
        sol_bw = _validate_optional_finite(res.sol_memcpy_gbs, "sol_memcpy_gbs", regime)
        return RegimeResult(
            regime=res.regime,
            tok_s=tok_s,
            eff_bw_gbs=eff_bw,
            mbu_pct=mbu_pct,
            sol_memcpy_gbs=sol_bw,
            raw_metrics=res.raw_metrics,
            log_path=log_path,
        )

    @abstractmethod
    def ncu_command(self, bin_dir: Path, regime: str) -> list[str]:
        """Return a short deterministic command suitable for infer-gpu ncu run."""


class MiniOracleAdapter(EngineAdapter):
    def build(self, workdir: Path, log_dir: Path) -> BuildResult:
        log_path = log_dir / "build_mini_oracle.log"
        cmd = ["make", "-C", str(workdir), f"ARCH={self.cfg.machine.arch}"]
        t0 = time.monotonic()
        try:
            proc = default_cmd_runner(cmd, log_path, self.cfg.validation.build_timeout_s)
        except subprocess.TimeoutExpired:
            return BuildResult(False, time.monotonic() - t0, log_path, "build timeout")
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            return BuildResult(False, elapsed, log_path, f"make exited with {proc.returncode}")
        return BuildResult(True, elapsed, log_path)

    def snapshot_binary(self, workdir: Path, dst_dir: Path) -> Path:
        src = workdir / "build" / "mini-oracle"
        if not src.is_file():
            raise FileNotFoundError(f"Built mini-oracle binary not found: {src}")
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst_dir / "mini-oracle")
        return dst_dir

    def run_parity(
        self,
        bin_dir: Path,
        ref_dir: Path,
        log_dir: Path,
        *,
        init_baseline: bool = False,
    ) -> ParityResult:
        del ref_dir, init_baseline
        return verify_mini_oracle_parity(bin_dir, self.cfg, log_dir)

    def _base_args(self, bin_dir: Path, regime: str) -> list[str]:
        cmd = [str(bin_dir / "mini-oracle")]
        if self.cfg.engine.gguf_path is not None:
            cmd.extend(["--gguf", str(self.cfg.engine.gguf_path)])
        else:
            cmd.extend(["--profile", self.cfg.engine.model_profile])
        cmd.extend(
            [
                "--quant",
                self.cfg.engine.quant,
                "--regime",
                regime,
                "--peak-bw-gbs",
                str(self.cfg.machine.peak_bw_gbs),
            ]
        )
        return cmd

    def regime_command(self, bin_dir: Path, regime: str, out_json: Path | None = None) -> list[str]:
        cmd = self._base_args(bin_dir, regime)
        # Parity is gated separately before timing; skipping it here prevents
        # CPU FP32 warmup from causing transient NVML P5/810MHz idle dips.
        cmd.append("--skip-parity")
        r_params = self.cfg.regimes.params.get(regime, {})
        if "ctx" in r_params:
            cmd.extend(["--ctx", str(r_params["ctx"])])
        if "steps" in r_params:
            cmd.extend(["--steps", str(r_params["steps"])])
        if "batch" in r_params and regime == "n16":
            cmd.extend(["--batch", str(r_params["batch"])])
        if out_json is not None:
            cmd.extend(["--json-out", str(out_json)])
        cmd.extend(self.cfg.engine.extra_args)
        return cmd

    def parse_regime_output(self, regime: str, stdout: str, out_json: Path | None = None) -> RegimeResult:
        data: dict[str, Any] = {}
        has_json = out_json is not None and out_json.is_file()
        if not stdout.strip() and not has_json:
            raise ValueError(f"Empty output for mini-oracle regime {regime}")
        if has_json and out_json is not None:
            try:
                loaded = json.loads(out_json.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except json.JSONDecodeError:
                pass

        for key, pattern in _METRIC_FLOAT_RE.items():
            if key not in data:
                m = pattern.search(stdout)
                if m:
                    data[key] = m.group(1)

        tok_s = _validate_positive_finite(data.get("tok_s"), "tok_s", regime)
        return RegimeResult(
            regime=regime,
            tok_s=tok_s,
            eff_bw_gbs=_validate_optional_finite(data.get("eff_bw_gbs"), "eff_bw_gbs", regime),
            mbu_pct=_validate_optional_finite(data.get("mbu_pct"), "mbu_pct", regime),
            sol_memcpy_gbs=_validate_optional_finite(data.get("sol_memcpy_gbs"), "sol_memcpy_gbs", regime),
            raw_metrics=data,
        )

    def ncu_command(self, bin_dir: Path, regime: str) -> list[str]:
        cmd = self._base_args(bin_dir, regime)
        cmd.extend(["--skip-parity", "--skip-sol", "--steps", "2"])
        cmd.extend(self.cfg.engine.extra_args)
        return cmd


class LlamaCppAdapter(EngineAdapter):
    _REGIME_FLAGS: dict[str, list[str]] = {
        "n1": ["-npl", "1", "-npp", "32", "-ntg", "256"],
        "n16": ["-npl", "16", "-npp", "32", "-ntg", "256"],
        "pp2048": ["-npl", "1", "-npp", "2048", "-ntg", "1"],
    }

    def _build_dir(self, workdir: Path) -> Path:
        return self.cfg.engine.build_dir or (workdir / "build")

    def build(self, workdir: Path, log_dir: Path) -> BuildResult:
        log_path = log_dir / "build_llama_cpp.log"
        bdir = self._build_dir(workdir)
        cmd = [
            "cmake",
            "--build",
            str(bdir),
            "--target",
            "llama-batched-bench",
            "llama-completion",
            "-j",
        ]
        t0 = time.monotonic()
        try:
            proc = default_cmd_runner(cmd, log_path, self.cfg.validation.build_timeout_s)
        except subprocess.TimeoutExpired:
            return BuildResult(False, time.monotonic() - t0, log_path, "cmake build timeout")
        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            return BuildResult(False, elapsed, log_path, f"cmake exited with {proc.returncode}")
        return BuildResult(True, elapsed, log_path)

    def snapshot_binary(self, workdir: Path, dst_dir: Path) -> Path:
        bdir = self._build_dir(workdir)
        search_dirs = [bdir / "bin", bdir]
        dst_dir.mkdir(parents=True, exist_ok=True)
        copied_bench = False
        for name in ("llama-batched-bench", "llama-completion", "llama-cli"):
            for sdir in search_dirs:
                cand = sdir / name
                if cand.is_file():
                    shutil.copy2(cand, dst_dir / name)
                    if name == "llama-batched-bench":
                        copied_bench = True
                    break
        if not copied_bench:
            raise FileNotFoundError(f"llama-batched-bench not found under {bdir}")
        for sdir in search_dirs:
            if sdir.is_dir():
                for lib in sdir.glob("lib*.so*"):
                    if lib.is_file():
                        shutil.copy2(lib, dst_dir / lib.name)
        return dst_dir

    def run_parity(
        self,
        bin_dir: Path,
        ref_dir: Path,
        log_dir: Path,
        *,
        init_baseline: bool = False,
    ) -> ParityResult:
        return verify_llamacpp_parity(bin_dir, ref_dir, self.cfg, log_dir, init_baseline=init_baseline)

    def regime_command(self, bin_dir: Path, regime: str, out_json: Path | None = None) -> list[str]:
        del out_json
        if self.cfg.engine.gguf_path is None:
            raise ValueError("engine.gguf_path is required for LlamaCppAdapter")
        flags = self._REGIME_FLAGS[regime]
        cmd = [
            str(bin_dir / "llama-batched-bench"),
            "-m",
            str(self.cfg.engine.gguf_path),
            "-ngl",
            "999",
            "-c",
            "4096",
            *flags,
            *self.cfg.engine.extra_args,
        ]
        return cmd

    def parse_regime_output(self, regime: str, stdout: str, out_json: Path | None = None) -> RegimeResult:
        del out_json
        if not stdout.strip():
            raise ValueError(f"Empty llama-batched-bench output for regime {regime}")
        # 1. Explicit METRIC_TOK_S override if present
        m_explicit = _METRIC_FLOAT_RE["tok_s"].search(stdout)
        if m_explicit:
            tok_s = _validate_positive_finite(m_explicit.group(1), "tok_s", regime)
            return RegimeResult(regime=regime, tok_s=tok_s)

        # 2. Standard llama-batched-bench markdown table:
        # | PP | TG | PL | N_KV | T_PP s | S_PP t/s | T_TG s | S_TG t/s | T s | S t/s |
        for line in stdout.splitlines():
            m = _LLAMA_BENCH_ROW_RE.match(line.strip())
            if not m:
                continue
            rest_cells = [c.strip() for c in m.group(4).split("|")]
            nums: list[float] = []
            for cell in rest_cells:
                try:
                    nums.append(float(cell.split()[0]))
                except (ValueError, IndexError):
                    continue
            # Expected numeric tail: [N_KV, T_PP, S_PP, T_TG, S_TG, T_TOT, S_TOT]
            if len(nums) >= 5:
                s_pp = nums[2]
                s_tg = nums[4]
                tok_s = s_pp if regime == "pp2048" else s_tg
                if math.isfinite(tok_s) and tok_s > 0.0:
                    return RegimeResult(
                        regime=regime,
                        tok_s=tok_s,
                        raw_metrics={"s_pp": s_pp, "s_tg": s_tg},
                    )

        # 3. Generic fallback: "<val> tok/s" or "<val> t/s"
        m_gen = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|t/s)", stdout, re.IGNORECASE)
        if m_gen:
            val = float(m_gen[-1])
            if math.isfinite(val) and val > 0.0:
                return RegimeResult(regime=regime, tok_s=val)
        raise ValueError(f"Could not parse positive finite tok/s from llama-batched-bench output for regime {regime}")

    def ncu_command(self, bin_dir: Path, regime: str) -> list[str]:
        if self.cfg.engine.gguf_path is None:
            raise ValueError("engine.gguf_path is required for LlamaCppAdapter")
        flags = {
            "n1": ["-npl", "1", "-npp", "32", "-ntg", "4"],
            "n16": ["-npl", "16", "-npp", "32", "-ntg", "4"],
            "pp2048": ["-npl", "1", "-npp", "512", "-ntg", "1"],
        }[regime]
        return [
            str(bin_dir / "llama-batched-bench"),
            "-m",
            str(self.cfg.engine.gguf_path),
            "-ngl",
            "999",
            "-c",
            "4096",
            *flags,
        ]


class VllmAdapter(EngineAdapter):
    """Phase 3 placeholder for vLLM / SGLang offline kernel and serving benchmarks."""

    def build(self, workdir: Path, log_dir: Path) -> BuildResult:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")

    def snapshot_binary(self, workdir: Path, dst_dir: Path) -> Path:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")

    def run_parity(
        self,
        bin_dir: Path,
        ref_dir: Path,
        log_dir: Path,
        *,
        init_baseline: bool = False,
    ) -> ParityResult:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")

    def regime_command(self, bin_dir: Path, regime: str, out_json: Path | None = None) -> list[str]:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")

    def parse_regime_output(self, regime: str, stdout: str, out_json: Path | None = None) -> RegimeResult:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")

    def ncu_command(self, bin_dir: Path, regime: str) -> list[str]:
        raise NotImplementedError("VllmAdapter is scheduled for Phase 3")


ADAPTER_REGISTRY: dict[str, type[EngineAdapter]] = {
    "mini_oracle": MiniOracleAdapter,
    "llama_cpp": LlamaCppAdapter,
    "vllm": VllmAdapter,
}


def register_adapter(name: str, adapter_cls: type[EngineAdapter]) -> None:
    ADAPTER_REGISTRY[name] = adapter_cls


def get_adapter(cfg: CampaignConfig) -> EngineAdapter:
    cls = ADAPTER_REGISTRY.get(cfg.engine.adapter)
    if cls is None:
        raise KeyError(f"Unknown adapter {cfg.engine.adapter!r}; registered: {sorted(ADAPTER_REGISTRY)}")
    return cls(cfg)
