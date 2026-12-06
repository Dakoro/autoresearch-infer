from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import time
from typing import Any

from harness.config import CampaignConfig


@dataclass(frozen=True)
class HygieneReport:
    passed: bool
    mem_drop_pct: float | None
    non_p0_pct: float | None
    thermal_s: float
    reasons: list[str] = field(default_factory=list)
    raw_json: dict[str, Any] = field(default_factory=dict)

    def summary_str(self) -> str:
        mem = "n/a" if self.mem_drop_pct is None else f"{self.mem_drop_pct:.1f}%"
        p0 = "n/a" if self.non_p0_pct is None else f"{self.non_p0_pct:.1f}%"
        base = f"mem_drop={mem}, non_p0={p0}, thermal_s={self.thermal_s:.2f}"
        if self.reasons:
            return f"{base}, reasons={'; '.join(self.reasons)}"
        return base


def infer_gpu_cmd(infer_eval_dir: Path, *args: str) -> list[str]:
    return ["uv", "run", "--project", str(infer_eval_dir), "infer-gpu", *args]


def run_preflight(cfg: CampaignConfig, log_dir: Path, timeout_s: float = 30.0) -> tuple[bool, dict[str, Any]]:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "preflight_doctor.log"
    cmd = infer_gpu_cmd(cfg.paths.infer_eval_dir, "doctor", "--probe-s", "1.0", "--json")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired:
        log_path.write_text(f"$ {' '.join(cmd)}\n[TIMEOUT after {timeout_s}s]\n", encoding="utf-8")
        return False, {"error": "doctor timeout"}

    log_path.write_text(
        f"$ {' '.join(cmd)}\n[returncode={proc.returncode}]\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    payload: dict[str, Any] = {}
    try:
        loaded = json.loads(proc.stdout)
        if isinstance(loaded, dict):
            payload = loaded
    except json.JSONDecodeError:
        payload = {"raw": proc.stdout.strip()}
    return proc.returncode == 0, payload


def query_gpu_temp_c(timeout_s: float = 10.0) -> float | None:
    cmd = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line:
            try:
                return float(line)
            except ValueError:
                continue
    return None


def wait_cooldown(
    cool_c: float,
    timeout_s: float = 600.0,
    poll_s: float = 2.0,
    *,
    skip: bool = False,
) -> tuple[bool, float | None]:
    if skip:
        return True, None
    deadline = time.monotonic() + timeout_s
    last_temp: float | None = None
    while True:
        temp = query_gpu_temp_c()
        last_temp = temp
        if temp is None or temp <= cool_c:
            return True, temp
        if time.monotonic() >= deadline:
            return False, last_temp
        time.sleep(poll_s)


class ClockLock:
    """Opt-in SM clock lock via nvidia-smi -lgc with guaranteed -rgc restore."""

    def __init__(self, mhz: int | None, *, enabled: bool = True, timeout_s: float = 15.0) -> None:
        self.mhz = mhz
        self.enabled = enabled and (mhz is not None)
        self.timeout_s = timeout_s
        self._locked = False

    def __enter__(self) -> ClockLock:
        if not self.enabled or self.mhz is None:
            return self
        cmd = ["nvidia-smi", "-lgc", f"{self.mhz},{self.mhz}"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to lock GPU clock to {self.mhz} MHz: {proc.stderr.strip()}")
        self._locked = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._locked:
            return
        try:
            subprocess.run(
                ["nvidia-smi", "-rgc"],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
            )
        finally:
            self._locked = False


def _pick_float(data: dict[str, Any], *paths: tuple[str, ...]) -> float | None:
    for path in paths:
        cur: Any = data
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                cur = None
                break
        if cur is not None:
            try:
                return float(cur)
            except (TypeError, ValueError):
                continue
    return None


def evaluate_hygiene_json(
    data: dict[str, Any],
    *,
    unified_memory: bool,
    max_mem_drop_pct: float = 2.0,
    max_non_p0_pct: float = 2.0,
) -> HygieneReport:
    sw_thermal = _pick_float(data, ("sw_thermal_s",), ("limits", "sw_thermal_s"), ("throttle", "sw_thermal_s")) or 0.0
    hw_thermal = _pick_float(data, ("hw_thermal_s",), ("limits", "hw_thermal_s"), ("throttle", "hw_thermal_s")) or 0.0
    thermal_s = sw_thermal + hw_thermal

    mem_drop = _pick_float(
        data,
        ("mem_mhz_drop_pct",),
        ("mem_drop_pct",),
        ("memory", "mem_mhz_drop_pct"),
        ("memory", "drop_pct"),
    )
    non_p0 = _pick_float(
        data,
        ("pstate_non_p0_pct",),
        ("non_p0_pct",),
        ("memory", "pstate_non_p0_pct"),
        ("pstate", "non_p0_pct"),
    )

    reasons: list[str] = []
    if sw_thermal > 0.0:
        reasons.append(f"sw_thermal_s={sw_thermal:.2f}")
    if hw_thermal > 0.0:
        reasons.append(f"hw_thermal_s={hw_thermal:.2f}")

    if not unified_memory:
        if mem_drop is not None and mem_drop > max_mem_drop_pct:
            reasons.append(f"mem_drop={mem_drop:.1f}%>{max_mem_drop_pct:.1f}%")
        if non_p0 is not None and non_p0 > max_non_p0_pct:
            reasons.append(f"non_p0={non_p0:.1f}%>{max_non_p0_pct:.1f}%")
    else:
        # Unified-memory targets (e.g. DGX Spark GB10) do not expose mem_mhz via NVML.
        if non_p0 is not None and non_p0 > max_non_p0_pct:
            reasons.append(f"non_p0={non_p0:.1f}%>{max_non_p0_pct:.1f}%")

    return HygieneReport(
        passed=not reasons,
        mem_drop_pct=mem_drop,
        non_p0_pct=non_p0,
        thermal_s=thermal_s,
        reasons=reasons,
        raw_json=data,
    )


def run_with_record(
    cmd: list[str],
    cfg: CampaignConfig,
    csv_path: Path,
    log_path: Path,
    timeout_s: float,
    *,
    no_nvml: bool = False,
) -> tuple[subprocess.CompletedProcess[str], HygieneReport]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    if no_nvml:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
        log_path.write_text(
            f"$ {' '.join(cmd)}\n[returncode={proc.returncode}]\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return proc, HygieneReport(True, 0.0 if not cfg.machine.unified_memory else None, 0.0, 0.0)

    rec_cmd = infer_gpu_cmd(
        cfg.paths.infer_eval_dir,
        "record",
        "-o",
        str(csv_path),
        "--hz",
        str(cfg.machine.record_hz),
        "--",
        *cmd,
    )
    proc = subprocess.run(rec_cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    log_path.write_text(
        f"$ {' '.join(rec_cmd)}\n[returncode={proc.returncode}]\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )

    an_cmd = infer_gpu_cmd(
        cfg.paths.infer_eval_dir,
        "analyze",
        str(csv_path),
        "--peak-bw-gbs",
        str(cfg.machine.peak_bw_gbs),
        "--json",
    )
    an_log = log_path.with_suffix(".analyze.log")
    an_proc = subprocess.run(an_cmd, capture_output=True, text=True, timeout=60.0, check=False)
    an_log.write_text(
        f"$ {' '.join(an_cmd)}\n[returncode={an_proc.returncode}]\n"
        f"--- STDOUT ---\n{an_proc.stdout}\n--- STDERR ---\n{an_proc.stderr}\n",
        encoding="utf-8",
    )
    if an_proc.returncode != 0:
        report = HygieneReport(
            passed=False,
            mem_drop_pct=None,
            non_p0_pct=None,
            thermal_s=0.0,
            reasons=[f"infer-gpu analyze exit={an_proc.returncode}"],
        )
        return proc, report

    try:
        data = json.loads(an_proc.stdout)
        if not isinstance(data, dict):
            raise ValueError("analyze output is not a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        report = HygieneReport(
            passed=False,
            mem_drop_pct=None,
            non_p0_pct=None,
            thermal_s=0.0,
            reasons=[f"analyze JSON parse error: {exc}"],
        )
        return proc, report

    report = evaluate_hygiene_json(
        data,
        unified_memory=cfg.machine.unified_memory,
        max_mem_drop_pct=cfg.hygiene.max_mem_drop_pct,
        max_non_p0_pct=cfg.hygiene.max_non_p0_pct,
    )
    return proc, report
