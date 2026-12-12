from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from typing import Any

import yaml

VALID_REGIMES = ("n1", "n16", "pp2048")
VALID_ADAPTERS = ("mini_oracle", "llama_cpp", "vllm")
ARCH_RE = re.compile(r"^sm_\d+$")


class ConfigError(ValueError):
    """Raised when a target or campaign YAML fails strict validation."""


@dataclass(frozen=True)
class MachineConfig:
    name: str
    arch: str
    peak_bw_gbs: float
    unified_memory: bool = False
    nsys_set: str | None = None
    clock_lock_mhz: int | None = None
    cool_c: float = 60.0
    record_hz: float = 20.0


@dataclass(frozen=True)
class PathsConfig:
    infer_eval_dir: Path
    mini_oracle_dir: Path
    engine_workdir: Path
    results_dir: Path


@dataclass(frozen=True)
class EngineConfig:
    adapter: str
    model_profile: str = "qwen3-4b"
    quant: str = "q4_0"
    gguf_path: Path | None = None
    build_dir: Path | None = None
    extra_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScopeConfig:
    allowed_file: str
    allowed_files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.allowed_files:
            object.__setattr__(self, "allowed_files", (self.allowed_file,))


@dataclass(frozen=True)
class RegimesConfig:
    active: list[str]
    weights: dict[str, float]
    targets_tok_s: dict[str, float]
    sol_memcpy_gbs: float = 0.0
    oracle_tag: str = "uncalibrated"
    params: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ParityConfig:
    min_cos: float = 0.995
    greedy_tokens: int = 64
    seed: int = 42
    prompts: list[str] = field(default_factory=list)
    check_perplexity: bool = False
    max_ppl_drift_pct: float = 0.5


@dataclass(frozen=True)
class HygieneConfig:
    max_mem_drop_pct: float = 2.0
    max_non_p0_pct: float = 2.0
    cooldown_timeout_s: float = 600.0


@dataclass(frozen=True)
class ValidationConfig:
    min_gain_pct: float = 1.5
    max_regime_regression_pct: float = 1.5
    confirm_pairs: int = 3
    warmup_runs: int = 0
    build_timeout_s: float = 180.0
    parity_timeout_s: float = 120.0
    regime_timeout_s: float = 180.0


@dataclass(frozen=True)
class ProfilingConfig:
    enabled: bool = True
    regime: str = "n1"
    ncu_skip: int = 0
    ncu_count: int = 25
    ncu_timeout_s: float = 300.0


@dataclass(frozen=True)
class CampaignConfig:
    campaign: str
    source_path: Path
    machine: MachineConfig
    paths: PathsConfig
    engine: EngineConfig
    scope: ScopeConfig
    regimes: RegimesConfig
    parity: ParityConfig
    hygiene: HygieneConfig
    validation: ValidationConfig
    profiling: ProfilingConfig


def _expand(value: str | Path | None) -> Path | None:
    if value is None:
        return None
    return Path(os.path.expanduser(str(value)))


def _require_dict(data: dict[str, Any], key: str) -> dict[str, Any]:
    val = data.get(key)
    if not isinstance(val, dict):
        raise ConfigError(f"Missing or invalid mapping section '{key}'")
    return val


def _validate_allowed_file(raw: Any, field_name: str = "scope.allowed_file") -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"{field_name} must be a non-empty relative path")
    p = PurePosixPath(raw.strip())
    if p.is_absolute() or ".." in p.parts:
        raise ConfigError(f"{field_name} must be a safe relative path: {raw!r}")
    return p.as_posix()


def _parse_scope_config(s_raw: dict[str, Any]) -> ScopeConfig:
    has_single = "allowed_file" in s_raw and s_raw.get("allowed_file") is not None
    has_multi = "allowed_files" in s_raw and s_raw.get("allowed_files") is not None

    if not has_single and not has_multi:
        raise ConfigError("scope must specify 'allowed_file' or a non-empty list 'allowed_files'")

    ordered: list[str] = []
    if has_multi:
        raw_list = s_raw.get("allowed_files")
        if not isinstance(raw_list, list) or not raw_list:
            raise ConfigError("scope.allowed_files must be a non-empty list of relative paths")
        for item in raw_list:
            norm = _validate_allowed_file(item, field_name="scope.allowed_files")
            if norm not in ordered:
                ordered.append(norm)

    if has_single:
        single_norm = _validate_allowed_file(s_raw.get("allowed_file"), field_name="scope.allowed_file")
        if single_norm not in ordered:
            ordered.insert(0, single_norm)

    return ScopeConfig(allowed_file=ordered[0], allowed_files=tuple(ordered))


def load_config(path: str | Path) -> CampaignConfig:
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level YAML must be a mapping: {cfg_path}")

    campaign = str(raw.get("campaign") or cfg_path.stem).strip()
    if not campaign:
        raise ConfigError("campaign name must not be empty")

    m_raw = _require_dict(raw, "machine")
    arch = str(m_raw.get("arch", "")).strip()
    if not ARCH_RE.match(arch):
        raise ConfigError(f"Invalid machine.arch {arch!r} (expected e.g. sm_89)")
    peak_bw = float(m_raw.get("peak_bw_gbs", 0.0))
    if peak_bw <= 0:
        raise ConfigError("machine.peak_bw_gbs must be > 0")
    clock_lock = m_raw.get("clock_lock_mhz")
    if clock_lock is not None:
        clock_lock = int(clock_lock)
        if clock_lock <= 0:
            raise ConfigError("machine.clock_lock_mhz must be > 0 or null")

    machine = MachineConfig(
        name=str(m_raw.get("name", campaign)),
        arch=arch,
        peak_bw_gbs=peak_bw,
        unified_memory=bool(m_raw.get("unified_memory", False)),
        nsys_set=m_raw.get("nsys_set"),
        clock_lock_mhz=clock_lock,
        cool_c=float(m_raw.get("cool_c", 60.0)),
        record_hz=float(m_raw.get("record_hz", 20.0)),
    )

    p_raw = _require_dict(raw, "paths")
    paths = PathsConfig(
        infer_eval_dir=_expand(p_raw.get("infer_eval_dir", "~/projects/infer-eval")),  # type: ignore[arg-type]
        mini_oracle_dir=_expand(p_raw.get("mini_oracle_dir", "~/projects/mini-oracle")),  # type: ignore[arg-type]
        engine_workdir=_expand(p_raw.get("engine_workdir", "~/projects/mini-oracle")),  # type: ignore[arg-type]
        results_dir=_expand(p_raw.get("results_dir", "results")),  # type: ignore[arg-type]
    )

    e_raw = _require_dict(raw, "engine")
    adapter = str(e_raw.get("adapter", "")).strip()
    if adapter not in VALID_ADAPTERS:
        raise ConfigError(f"Invalid engine.adapter {adapter!r}; expected one of {VALID_ADAPTERS}")
    engine = EngineConfig(
        adapter=adapter,
        model_profile=str(e_raw.get("model_profile", "qwen3-4b")),
        quant=str(e_raw.get("quant", "q4_0")),
        gguf_path=_expand(e_raw.get("gguf_path")),
        build_dir=_expand(e_raw.get("build_dir")),
        extra_args=[str(x) for x in e_raw.get("extra_args", [])],
    )

    s_raw = _require_dict(raw, "scope")
    scope = _parse_scope_config(s_raw)

    r_raw = _require_dict(raw, "regimes")
    active = [str(r) for r in r_raw.get("active", [])]
    if not active or any(r not in VALID_REGIMES for r in active):
        raise ConfigError(f"regimes.active must be a non-empty subset of {VALID_REGIMES}")

    weights_in = r_raw.get("weights") or {}
    targets_in = r_raw.get("targets_tok_s") or {}
    weights: dict[str, float] = {}
    targets: dict[str, float] = {}
    for r in active:
        w = float(weights_in.get(r, 1.0))
        t = float(targets_in.get(r, 0.0))
        if w <= 0:
            raise ConfigError(f"Weight for regime {r!r} must be > 0")
        if t <= 0:
            raise ConfigError(f"Target tok/s for regime {r!r} must be > 0")
        weights[r] = w
        targets[r] = t
    for r, t in targets_in.items():
        if r not in targets and float(t) > 0:
            targets[str(r)] = float(t)

    regimes = RegimesConfig(
        active=active,
        weights=weights,
        targets_tok_s=targets,
        sol_memcpy_gbs=float(r_raw.get("sol_memcpy_gbs", 0.0)),
        oracle_tag=str(r_raw.get("oracle_tag", "uncalibrated")),
        params=dict(r_raw.get("params") or {}),
    )

    par_raw = raw.get("parity") or {}
    parity = ParityConfig(
        min_cos=float(par_raw.get("min_cos", 0.995)),
        greedy_tokens=int(par_raw.get("greedy_tokens", 64)),
        seed=int(par_raw.get("seed", 42)),
        prompts=[str(x) for x in par_raw.get("prompts", [])],
        check_perplexity=bool(par_raw.get("check_perplexity", False)),
        max_ppl_drift_pct=float(par_raw.get("max_ppl_drift_pct", 0.5)),
    )

    hyg_raw = raw.get("hygiene") or {}
    hygiene = HygieneConfig(
        max_mem_drop_pct=float(hyg_raw.get("max_mem_drop_pct", 2.0)),
        max_non_p0_pct=float(hyg_raw.get("max_non_p0_pct", 2.0)),
        cooldown_timeout_s=float(hyg_raw.get("cooldown_timeout_s", 600.0)),
    )

    val_raw = raw.get("validation") or {}
    validation = ValidationConfig(
        min_gain_pct=float(val_raw.get("min_gain_pct", 1.5)),
        max_regime_regression_pct=float(val_raw.get("max_regime_regression_pct", 1.5)),
        confirm_pairs=int(val_raw.get("confirm_pairs", 3)),
        warmup_runs=int(val_raw.get("warmup_runs", 0)),
        build_timeout_s=float(val_raw.get("build_timeout_s", 180.0)),
        parity_timeout_s=float(val_raw.get("parity_timeout_s", 120.0)),
        regime_timeout_s=float(val_raw.get("regime_timeout_s", 180.0)),
    )
    if validation.confirm_pairs < 1:
        raise ConfigError("validation.confirm_pairs must be >= 1")
    if validation.warmup_runs < 0:
        raise ConfigError("validation.warmup_runs must be >= 0")
    if validation.min_gain_pct < 0 or validation.max_regime_regression_pct < 0:
        raise ConfigError("validation thresholds must be >= 0")

    prof_raw = raw.get("profiling") or {}
    prof_regime = str(prof_raw.get("regime", active[0]))
    if prof_regime not in VALID_REGIMES:
        raise ConfigError(f"Invalid profiling.regime {prof_regime!r}")
    profiling = ProfilingConfig(
        enabled=bool(prof_raw.get("enabled", True)),
        regime=prof_regime,
        ncu_skip=int(prof_raw.get("ncu_skip", 0)),
        ncu_count=int(prof_raw.get("ncu_count", 25)),
        ncu_timeout_s=float(prof_raw.get("ncu_timeout_s", 300.0)),
    )

    return CampaignConfig(
        campaign=campaign,
        source_path=cfg_path,
        machine=machine,
        paths=paths,
        engine=engine,
        scope=scope,
        regimes=regimes,
        parity=parity,
        hygiene=hygiene,
        validation=validation,
        profiling=profiling,
    )


def save_target_calibration(
    path: str | Path,
    targets_tok_s: dict[str, float],
    sol_memcpy_gbs: float,
    oracle_tag: str | None = None,
) -> None:
    """Atomically update calibrated target metrics in a target YAML file."""
    cfg_path = Path(path).expanduser().resolve()
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"Invalid YAML structure in {cfg_path}")

    regimes = data.setdefault("regimes", {})
    existing_targets = dict(regimes.get("targets_tok_s") or {})
    for regime, val in targets_tok_s.items():
        existing_targets[regime] = round(float(val), 2)
    regimes["targets_tok_s"] = existing_targets
    regimes["sol_memcpy_gbs"] = round(float(sol_memcpy_gbs), 2)
    if oracle_tag is not None:
        regimes["oracle_tag"] = oracle_tag

    text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".target-", suffix=".yaml", dir=cfg_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, cfg_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
