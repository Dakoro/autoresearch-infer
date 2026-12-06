from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from harness.adapters import EngineAdapter
from harness.config import CampaignConfig
from harness.hygiene import infer_gpu_cmd


def _run_logged(cmd: list[str], log_path: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    log_path.write_text(
        f"$ {' '.join(cmd)}\n[returncode={proc.returncode}]\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}\n",
        encoding="utf-8",
    )
    return proc


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def run_profile_hook(
    adapter: EngineAdapter,
    bin_dir: Path,
    cfg: CampaignConfig,
    campaign_dir: Path,
    log_dir: Path,
    *,
    is_baseline: bool = False,
) -> tuple[Path | None, Path | None]:
    """Run infer-gpu ncu run --stalls and compute ncu diff against ref.ncu-rep."""
    if not cfg.profiling.enabled:
        return None, None

    campaign_dir.mkdir(parents=True, exist_ok=True)
    ref_rep = campaign_dir / "ref.ncu-rep"
    cand_prefix = log_dir / "cand"
    cand_rep = log_dir / "cand.ncu-rep"
    diag_json_path = campaign_dir / "latest_diag.json"
    diag_txt_path = campaign_dir / "latest_diag.txt"

    ncu_target_cmd = adapter.ncu_command(bin_dir, cfg.profiling.regime)
    run_cmd = infer_gpu_cmd(
        cfg.paths.infer_eval_dir,
        "ncu",
        "run",
        "--stalls",
        "-o",
        str(cand_prefix),
        "--skip",
        str(cfg.profiling.ncu_skip),
        "--count",
        str(cfg.profiling.ncu_count),
        "--",
        *ncu_target_cmd,
    )
    run_proc = _run_logged(run_cmd, log_dir / "ncu_run.log", cfg.profiling.ncu_timeout_s)
    if run_proc.returncode != 0 or not cand_rep.is_file():
        err_msg = f"ncu run failed (exit={run_proc.returncode}, report_exists={cand_rep.is_file()})\n"
        _atomic_write_text(diag_txt_path, err_msg + run_proc.stderr)
        _atomic_write_text(diag_json_path, json.dumps({"status": "error", "error": err_msg}, indent=2))
        return diag_json_path, diag_txt_path

    # Always capture readable ncu show for the new reference report
    show_cmd = infer_gpu_cmd(cfg.paths.infer_eval_dir, "ncu", "show", str(cand_rep))
    show_proc = _run_logged(show_cmd, log_dir / "ncu_show.log", 60.0)

    diag_payload: dict[str, Any] = {
        "mode": "baseline" if (is_baseline or not ref_rep.is_file()) else "diff",
        "regime": cfg.profiling.regime,
        "arch": cfg.machine.arch,
        "unified_memory": cfg.machine.unified_memory,
        "show_text": show_proc.stdout,
    }
    txt_sections = [
        f"=== infer-gpu ncu show ({cfg.profiling.regime}, {cfg.machine.arch}) ===\n{show_proc.stdout.strip()}"
    ]

    if not is_baseline and ref_rep.is_file():
        diff_json_cmd = infer_gpu_cmd(
            cfg.paths.infer_eval_dir,
            "ncu",
            "diff",
            str(ref_rep),
            str(cand_rep),
            "--json",
        )
        diff_json_proc = _run_logged(diff_json_cmd, log_dir / "ncu_diff_json.log", 60.0)
        if diff_json_proc.returncode == 0:
            try:
                diag_payload["diff"] = json.loads(diff_json_proc.stdout)
            except json.JSONDecodeError:
                diag_payload["diff_raw"] = diff_json_proc.stdout

        diff_txt_cmd = infer_gpu_cmd(
            cfg.paths.infer_eval_dir,
            "ncu",
            "diff",
            str(ref_rep),
            str(cand_rep),
        )
        diff_txt_proc = _run_logged(diff_txt_cmd, log_dir / "ncu_diff_txt.log", 60.0)
        if diff_txt_proc.returncode == 0 and diff_txt_proc.stdout.strip():
            txt_sections.insert(
                0,
                f"=== infer-gpu ncu diff (prev ref -> new keep) ===\n{diff_txt_proc.stdout.strip()}",
            )

    # Atomically promote cand.ncu-rep -> ref.ncu-rep
    tmp_ref = campaign_dir / ".ref.ncu-rep.tmp"
    shutil.copy2(cand_rep, tmp_ref)
    os.replace(tmp_ref, ref_rep)

    _atomic_write_text(diag_json_path, json.dumps(diag_payload, indent=2))
    _atomic_write_text(diag_txt_path, "\n\n".join(txt_sections) + "\n")
    return diag_json_path, diag_txt_path
