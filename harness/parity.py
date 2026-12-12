from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import subprocess
from typing import Any

from harness.config import CampaignConfig

_METRIC_PARITY_RE = re.compile(
    r"^METRIC_PARITY:\s*(PASS|FAIL)\s*(?:\(([^)]*)\))?",
    re.MULTILINE,
)
_METRIC_CHECKSUM_RE = re.compile(r"^METRIC_CHECKSUM:\s*([^\s]+)", re.MULTILINE)
_NAN_INF_RE = re.compile(r"\b(?:nan|inf|-inf|infinity)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParityResult:
    passed: bool
    details: str
    cos: float | None = None
    greedy_match_pct: float | None = None
    checksum: float | None = None
    log_path: Path | None = None
    output_count: int | None = None
    expected_count: int | None = None


def _safe_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _run_and_log(
    cmd: list[str],
    timeout_s: float,
    log_path: Path,
) -> subprocess.CompletedProcess[str] | None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        log_path.write_text(
            f"$ {' '.join(cmd)}\n[returncode={proc.returncode}]\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return proc
    except subprocess.TimeoutExpired as exc:
        log_path.write_text(
            f"$ {' '.join(cmd)}\n[TIMEOUT after {timeout_s}s]\n"
            f"--- STDOUT ---\n{exc.stdout or ''}\n--- STDERR ---\n{exc.stderr or ''}\n",
            encoding="utf-8",
        )
        return None


def _parse_oracle_parity(stdout: str, json_path: Path) -> dict[str, Any]:
    if json_path.is_file():
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass

    parsed: dict[str, Any] = {}
    m = _METRIC_PARITY_RE.search(stdout)
    if m:
        parsed["parity_status"] = m.group(1)
        extras = m.group(2) or ""
        for kv in extras.split(","):
            if "=" in kv:
                k, v = kv.strip().split("=", 1)
                try:
                    parsed[f"parity_{k.strip()}" if not k.strip().startswith("parity_") else k.strip()] = float(v)
                except ValueError:
                    parsed[k.strip()] = v.strip()
    cm = _METRIC_CHECKSUM_RE.search(stdout)
    if cm:
        try:
            parsed["checksum"] = float(cm.group(1))
        except ValueError:
            parsed["checksum"] = float("nan")
    return parsed


def verify_mini_oracle_parity(
    bin_dir: Path,
    cfg: CampaignConfig,
    log_dir: Path,
) -> ParityResult:
    binary = bin_dir / "mini-oracle"
    if not binary.is_file():
        return ParityResult(False, f"missing binary: {binary}")

    json_out = log_dir / "parity_mini_oracle.json"
    log_path = log_dir / "parity_mini_oracle.log"
    if json_out.exists():
        json_out.unlink()
    cmd = [str(binary)]
    if cfg.engine.gguf_path is not None:
        cmd.extend(["--gguf", str(cfg.engine.gguf_path)])
    else:
        cmd.extend(["--profile", cfg.engine.model_profile])
    cmd.extend(
        [
            "--quant",
            cfg.engine.quant,
            "--regime",
            cfg.regimes.active[0],
            "--steps",
            "2",
            "--skip-sol",
            "--json-out",
            str(json_out),
        ]
    )
    cmd.extend(arg for arg in cfg.engine.extra_args if arg != "--skip-parity")
    proc = _run_and_log(cmd, timeout_s=cfg.validation.parity_timeout_s, log_path=log_path)
    if proc is None:
        return ParityResult(False, f"timeout after {cfg.validation.parity_timeout_s}s", log_path=log_path)

    if not proc.stdout.strip() and not json_out.is_file():
        return ParityResult(False, "empty parity output (no stdout and no JSON payload)", log_path=log_path, output_count=0, expected_count=1)

    data = _parse_oracle_parity(proc.stdout, json_out)
    status = str(data.get("parity_status", "FAIL")).upper()
    cos = _safe_float(data.get("parity_cos"))
    checksum = _safe_float(data.get("checksum"))
    nonfinite_raw = data.get("parity_nonfinite", data.get("nonfinite", 0))
    try:
        nonfinite = int(nonfinite_raw) if nonfinite_raw is not None else 0
    except (TypeError, ValueError):
        nonfinite = -1

    output_len = data.get("parity_len", data.get("n_outputs", data.get("logits_len")))
    expected_len = data.get("expected_len", output_len)
    out_count: int | None = None
    exp_count: int | None = None

    failures: list[str] = []
    if proc.returncode != 0:
        failures.append(f"exit={proc.returncode}")
    if _NAN_INF_RE.search(proc.stdout):
        failures.append("non-finite token (NaN/Inf) in parity stdout")
    if status != "PASS":
        failures.append(f"status={status}")
    if cos is None or not math.isfinite(cos) or cos < cfg.parity.min_cos or cos > 1.0 + 1e-4:
        failures.append(f"cos={cos} (required finite in [{cfg.parity.min_cos}, 1.0])")
    if nonfinite != 0:
        failures.append(f"nonfinite={nonfinite}")
    if checksum is None or not math.isfinite(checksum):
        failures.append(f"checksum={checksum} (must be finite)")
    if output_len is not None:
        try:
            out_count = int(output_len)
            exp_count = int(expected_len) if expected_len is not None else out_count
        except (TypeError, ValueError):
            failures.append(f"invalid parity length metadata: {output_len!r}")
        else:
            if out_count <= 0 or exp_count <= 0 or out_count != exp_count:
                failures.append(f"length mismatch (got={out_count}, expected={exp_count})")
    else:
        out_count = 1
        exp_count = 1

    if failures:
        return ParityResult(
            False,
            ", ".join(failures),
            cos=cos,
            checksum=checksum,
            log_path=log_path,
            output_count=out_count,
            expected_count=exp_count,
        )
    return ParityResult(
        True,
        f"cos={cos:.6f}, checksum={checksum:.4f}",
        cos=cos,
        checksum=checksum,
        log_path=log_path,
        output_count=out_count,
        expected_count=exp_count,
    )


def verify_llamacpp_parity(
    bin_dir: Path,
    ref_dir: Path,
    cfg: CampaignConfig,
    log_dir: Path,
    *,
    init_baseline: bool = False,
) -> ParityResult:
    if cfg.engine.gguf_path is None:
        return ParityResult(False, "engine.gguf_path is required for llama.cpp parity")

    binary = bin_dir / "llama-completion"
    if not binary.is_file():
        binary = bin_dir / "llama-cli"
    if not binary.is_file():
        return ParityResult(False, f"missing llama-completion/llama-cli in {bin_dir}")

    prompts = cfg.parity.prompts or [
        "Explain in two sentences why LLM decoding is bandwidth bound.",
        "Return the first 8 Fibonacci numbers separated by commas.",
    ]
    if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        return ParityResult(False, "parity prompts must be a non-empty list of non-empty strings", output_count=0, expected_count=len(prompts))

    outputs: list[str] = []
    last_log: Path | None = None

    for idx, prompt in enumerate(prompts):
        log_path = log_dir / f"parity_llama_p{idx}.log"
        last_log = log_path
        cmd = [
            str(binary),
            "-m",
            str(cfg.engine.gguf_path),
            "-ngl",
            "999",
            "--temp",
            "0",
            "--seed",
            str(cfg.parity.seed),
            "-n",
            str(cfg.parity.greedy_tokens),
            "--no-display-prompt",
            "-p",
            prompt,
        ]
        proc = _run_and_log(cmd, timeout_s=cfg.validation.parity_timeout_s, log_path=log_path)
        if proc is None:
            return ParityResult(False, f"prompt {idx} timeout", log_path=log_path, output_count=len(outputs), expected_count=len(prompts))
        if proc.returncode != 0:
            return ParityResult(False, f"prompt {idx} exit={proc.returncode}", log_path=log_path, output_count=len(outputs), expected_count=len(prompts))
        text = proc.stdout.strip()
        if not text:
            return ParityResult(False, f"prompt {idx} empty output", log_path=log_path, output_count=len(outputs), expected_count=len(prompts))
        if _NAN_INF_RE.search(text):
            return ParityResult(False, f"prompt {idx} NaN/Inf detected", log_path=log_path, output_count=len(outputs), expected_count=len(prompts))
        outputs.append(text)

    if len(outputs) != len(prompts):
        return ParityResult(
            False,
            f"output count mismatch ({len(outputs)}/{len(prompts)})",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )

    ref_dir.mkdir(parents=True, exist_ok=True)
    ref_file = ref_dir / "parity_ref.json"
    if init_baseline:
        ref_file.write_text(
            json.dumps(
                {"prompts": prompts, "outputs": outputs, "lengths": [len(o) for o in outputs]},
                indent=2,
            ),
            encoding="utf-8",
        )
        return ParityResult(
            True,
            f"baseline_saved ({len(outputs)}/{len(outputs)} prompts)",
            greedy_match_pct=100.0,
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )

    if not ref_file.is_file():
        return ParityResult(
            False,
            f"missing baseline parity reference: {ref_file}",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )

    try:
        ref_data = json.loads(ref_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return ParityResult(
            False,
            f"corrupt baseline parity reference: {exc}",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )
    if not isinstance(ref_data, dict):
        return ParityResult(
            False,
            "corrupt baseline parity reference: not a JSON object",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )

    ref_prompts = ref_data.get("prompts")
    if ref_prompts != prompts:
        return ParityResult(
            False,
            "parity prompts differ from baseline reference",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(prompts),
        )

    ref_outputs: list[Any] = list(ref_data.get("outputs", []))
    if not ref_outputs or len(ref_outputs) != len(outputs):
        return ParityResult(
            False,
            f"prompt count mismatch vs baseline reference (got={len(outputs)}, expected={len(ref_outputs)})",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(ref_outputs),
        )
    if any(not isinstance(r, str) or not r.strip() for r in ref_outputs):
        return ParityResult(
            False,
            "baseline parity reference contains empty output(s)",
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(ref_outputs),
        )

    length_mismatches = [
        idx for idx, (ref, got) in enumerate(zip(ref_outputs, outputs)) if len(got) != len(ref)
    ]
    matched = sum(1 for ref, got in zip(ref_outputs, outputs) if ref == got)
    match_pct = 100.0 * matched / len(ref_outputs)
    if matched != len(ref_outputs):
        extra = f", length_mismatch_prompts={length_mismatches}" if length_mismatches else ""
        return ParityResult(
            False,
            f"greedy_match={match_pct:.1f}% ({matched}/{len(ref_outputs)} prompts exact{extra})",
            greedy_match_pct=match_pct,
            log_path=last_log,
            output_count=len(outputs),
            expected_count=len(ref_outputs),
        )
    return ParityResult(
        True,
        f"greedy_match=100.0% ({matched}/{len(ref_outputs)} prompts)",
        greedy_match_pct=100.0,
        log_path=last_log,
        output_count=len(outputs),
        expected_count=len(ref_outputs),
    )
