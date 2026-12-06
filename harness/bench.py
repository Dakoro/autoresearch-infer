from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import statistics
import subprocess
import sys
import tempfile
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.adapters import EngineAdapter, RegimeResult, get_adapter
from harness.config import CampaignConfig, load_config
from harness.hygiene import ClockLock, HygieneReport, run_preflight, run_with_record, wait_cooldown
from harness.profile_hook import run_profile_hook

TSV_COLUMNS = [
    "timestamp",
    "commit",
    "infer_eval_sha",
    "oracle_sha",
    "engine_sha",
    "score",
    "best_score",
    "delta_pct",
    "gap_pct",
    "n1",
    "n16",
    "pp2048",
    "parity",
    "hygiene",
    "confirm_ab",
    "decision",
    "desc",
]


@dataclass(frozen=True)
class GitInfo:
    sha: str
    branch: str
    dirty: bool

    def stamp(self) -> str:
        return f"{self.sha}-dirty" if self.dirty else self.sha


@dataclass(frozen=True)
class ABConfirmResult:
    passed: bool
    median_gain_pct: float
    spread_pct: float
    pairs_won: int
    total_pairs: int
    quorum: int
    median_a: dict[str, float]
    median_b: dict[str, float]
    veto_reasons: list[str]


def compute_composite_score(
    regimes_tok_s: dict[str, float],
    targets_tok_s: dict[str, float],
    weights: dict[str, float],
    active: list[str],
) -> float:
    log_sum = 0.0
    w_sum = 0.0
    for r in active:
        val = float(regimes_tok_s[r])
        tgt = float(targets_tok_s[r])
        w = float(weights.get(r, 1.0))
        if val <= 0 or tgt <= 0 or w <= 0:
            raise ValueError(f"Non-positive score input for regime {r}: val={val}, tgt={tgt}, w={w}")
        log_sum += w * math.log(val / tgt)
        w_sum += w
    return math.exp(log_sum / w_sum)


def check_regression_veto(
    cand: dict[str, float],
    best: dict[str, float],
    active: list[str],
    max_regression_pct: float,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    for r in active:
        b = best.get(r)
        c = cand.get(r)
        if b is None or b <= 0 or c is None:
            continue
        delta_pct = (c - b) / b * 100.0
        if delta_pct < -max_regression_pct:
            reasons.append(f"{r} regressed {delta_pct:.2f}% (limit -{max_regression_pct:.2f}%)")
    return bool(reasons), reasons


def evaluate_ab_pairs(
    pairs_a: list[dict[str, float]],
    pairs_b: list[dict[str, float]],
    targets: dict[str, float],
    weights: dict[str, float],
    active: list[str],
    min_gain_pct: float,
    max_regression_pct: float,
) -> ABConfirmResult:
    if len(pairs_a) != len(pairs_b) or not pairs_a:
        raise ValueError("pairs_a and pairs_b must be non-empty and of equal length")

    n_pairs = len(pairs_a)
    quorum = math.ceil(2.0 * n_pairs / 3.0)
    scores_a = [compute_composite_score(a, targets, weights, active) for a in pairs_a]
    scores_b = [compute_composite_score(b, targets, weights, active) for b in pairs_b]
    rel_deltas = [(sb - sa) / sa * 100.0 for sa, sb in zip(scores_a, scores_b)]

    pairs_won = sum(1 for d in rel_deltas if d > 0.0)
    median_gain = statistics.median(rel_deltas)
    med_sb = statistics.median(scores_b)
    spread_pct = ((max(scores_b) - min(scores_b)) / med_sb * 100.0) if med_sb > 0 else 0.0

    median_a = {r: statistics.median([p[r] for p in pairs_a]) for r in active}
    median_b = {r: statistics.median([p[r] for p in pairs_b]) for r in active}
    vetoed, veto_reasons = check_regression_veto(median_b, median_a, active, max_regression_pct)

    passed = (median_gain >= min_gain_pct) and (pairs_won >= quorum) and (not vetoed)
    return ABConfirmResult(
        passed=passed,
        median_gain_pct=median_gain,
        spread_pct=spread_pct,
        pairs_won=pairs_won,
        total_pairs=n_pairs,
        quorum=quorum,
        median_a=median_a,
        median_b=median_b,
        veto_reasons=veto_reasons,
    )


def _git(repo_dir: Path, *args: str, timeout_s: float = 10.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )


def git_repo_info(repo_dir: Path) -> GitInfo:
    if not repo_dir.exists():
        return GitInfo("missing", "unknown", False)
    sha_p = _git(repo_dir, "rev-parse", "--short", "HEAD")
    br_p = _git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    st_p = _git(repo_dir, "status", "--porcelain")
    if sha_p.returncode != 0:
        return GitInfo("nogit", "unknown", False)
    return GitInfo(
        sha=sha_p.stdout.strip() or "unknown",
        branch=br_p.stdout.strip() or "HEAD",
        dirty=bool(st_p.stdout.strip()),
    )


def git_commit_subject(repo_dir: Path) -> str:
    p = _git(repo_dir, "log", "-1", "--pretty=%s")
    return p.stdout.strip().replace("\t", " ") if p.returncode == 0 else ""


def check_scope_and_branch(
    engine_dir: Path,
    harness_root: Path,
    allowed_file: str,
    *,
    allow_main: bool,
    check_dirty: bool,
    is_baseline: bool,
) -> tuple[bool, str]:
    info = git_repo_info(engine_dir)
    if info.sha in ("missing", "nogit"):
        return False, f"engine workdir is not a valid git repository: {engine_dir}"
    if info.branch in ("main", "master") and not (allow_main or is_baseline):
        return False, f"refusing to run on protected branch '{info.branch}' (use a git worktree or --allow-main)"

    # Protect harness/ against unauthorized agent edits when tracked by git
    if (harness_root / ".git").exists():
        h_st = _git(harness_root, "status", "--porcelain", "--", "harness")
        if h_st.returncode == 0 and h_st.stdout.strip():
            return False, "unauthorized modification detected inside read-only harness/"

    if is_baseline:
        return True, f"baseline on branch={info.branch}"

    allowed_norm = PurePosixPath(allowed_file).as_posix()
    changed: list[str] = []
    if check_dirty:
        st = _git(engine_dir, "status", "--porcelain")
        if st.returncode != 0:
            return False, f"git status failed: {st.stderr.strip()}"
        for line in st.stdout.splitlines():
            if len(line) > 3:
                path_part = line[3:].strip().split(" -> ")[-1].strip('"')
                changed.append(PurePosixPath(path_part).as_posix())
    else:
        diff = _git(engine_dir, "diff", "--name-only", "HEAD~1", "HEAD")
        if diff.returncode != 0:
            return False, f"git diff HEAD~1 HEAD failed: {diff.stderr.strip()}"
        changed = [PurePosixPath(ln.strip()).as_posix() for ln in diff.stdout.splitlines() if ln.strip()]

    violations = [f for f in changed if f != allowed_norm]
    if violations:
        return False, f"out-of-scope files modified: {', '.join(violations)} (allowed: {allowed_norm})"
    if not changed:
        return True, f"neutral (0 files modified, allowed={allowed_norm})"
    return True, f"allowed_file={allowed_norm}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".json-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def append_results_tsv(tsv_path: Path, row: dict[str, Any]) -> None:
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_lines: list[str] = []
    if tsv_path.is_file():
        existing_lines = tsv_path.read_text(encoding="utf-8").splitlines()
    if not existing_lines:
        existing_lines = ["\t".join(TSV_COLUMNS)]

    fd, tmp_name = tempfile.mkstemp(prefix=".tsv-", suffix=".tmp", dir=tsv_path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            for line in existing_lines:
                fh.write(line + "\n")
            writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
            writer.writerow([row.get(col, "") for col in TSV_COLUMNS])
        os.replace(tmp_name, tsv_path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _swap_best_bin(src_bin_dir: Path, best_bin_dir: Path) -> None:
    staging = best_bin_dir.parent / ".best_bin_staging"
    backup = best_bin_dir.parent / ".best_bin_old"
    if staging.exists():
        shutil.rmtree(staging)
    if backup.exists():
        shutil.rmtree(backup)
    shutil.copytree(src_bin_dir, staging)
    if best_bin_dir.exists():
        os.replace(best_bin_dir, backup)
    os.replace(staging, best_bin_dir)
    if backup.exists():
        shutil.rmtree(backup)


def _run_regime_checked(
    adapter: EngineAdapter,
    bin_dir: Path,
    regime: str,
    cfg: CampaignConfig,
    log_dir: Path,
    *,
    tag: str,
    no_nvml: bool,
    skip_cooldown: bool,
) -> tuple[RegimeResult | None, HygieneReport]:
    last_report = HygieneReport(False, None, None, 0.0, ["unexecuted"])
    for attempt in range(2):
        ok_cool, temp = wait_cooldown(
            cfg.machine.cool_c,
            timeout_s=cfg.hygiene.cooldown_timeout_s,
            skip=skip_cooldown,
        )
        if not ok_cool:
            last_report = HygieneReport(False, None, None, 0.0, [f"cooldown_timeout(temp={temp}C)"])
            continue

        captured: list[HygieneReport] = []

        def _runner(cmd: list[str], log_path: Path, timeout_s: float) -> subprocess.CompletedProcess[str]:
            csv_path = log_dir / f"{tag}_{regime}_try{attempt}.csv"
            proc, rep = run_with_record(cmd, cfg, csv_path, log_path, timeout_s, no_nvml=no_nvml)
            captured.append(rep)
            return proc

        res = adapter.run_regime(bin_dir, regime, log_dir, runner=_runner, tag=f"{tag}_try{attempt}")
        last_report = captured[-1] if captured else HygieneReport(True, None, None, 0.0)
        if last_report.passed:
            return res, last_report
    return None, last_report


def _merge_hygiene(reports: list[HygieneReport]) -> HygieneReport:
    if not reports:
        return HygieneReport(True, None, None, 0.0)
    passed = all(r.passed for r in reports)
    mem_vals = [r.mem_drop_pct for r in reports if r.mem_drop_pct is not None]
    p0_vals = [r.non_p0_pct for r in reports if r.non_p0_pct is not None]
    reasons = [reason for r in reports for reason in r.reasons]
    return HygieneReport(
        passed=passed,
        mem_drop_pct=max(mem_vals) if mem_vals else None,
        non_p0_pct=max(p0_vals) if p0_vals else None,
        thermal_s=sum(r.thermal_s for r in reports),
        reasons=reasons,
    )


def _format_regimes_line(
    regimes: dict[str, float],
    ref_regimes: dict[str, float] | None,
    active: list[str],
) -> str:
    parts: list[str] = []
    for r in active:
        val = regimes.get(r)
        if val is None:
            parts.append(f"{r}=n/a")
            continue
        if ref_regimes and ref_regimes.get(r):
            d = (val - ref_regimes[r]) / ref_regimes[r] * 100.0
            parts.append(f"{r}={val:.1f} ({d:+.1f}%)")
        else:
            parts.append(f"{r}={val:.1f} (+0.0%)")
    return ", ".join(parts)


def run_benchmark(
    cfg: CampaignConfig,
    *,
    init_baseline: bool = False,
    allow_main: bool = False,
    check_dirty: bool = False,
    no_clock_lock: bool = False,
    no_nvml: bool = False,
    skip_cooldown: bool = False,
    skip_preflight: bool = False,
    skip_profile: bool = False,
    harness_root: Path | None = None,
) -> dict[str, Any]:
    root = harness_root or Path(__file__).resolve().parent.parent
    results_base = cfg.paths.results_dir if cfg.paths.results_dir.is_absolute() else (root / cfg.paths.results_dir)
    campaign_dir = results_base / cfg.campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    iter_dir = campaign_dir / "iters" / ts
    iter_dir.mkdir(parents=True, exist_ok=True)

    infer_git = git_repo_info(cfg.paths.infer_eval_dir)
    oracle_git = git_repo_info(cfg.paths.mini_oracle_dir)
    engine_git = git_repo_info(cfg.paths.engine_workdir)
    desc = "baseline" if init_baseline else git_commit_subject(cfg.paths.engine_workdir)

    _atomic_write_json(
        campaign_dir / "manifest.json",
        {
            "campaign": cfg.campaign,
            "updated_utc": ts,
            "config_path": str(cfg.source_path),
            "machine": cfg.machine.name,
            "arch": cfg.machine.arch,
            "infer_eval_sha": infer_git.stamp(),
            "oracle_sha": oracle_git.stamp(),
            "engine_sha": engine_git.stamp(),
        },
    )

    state_file = campaign_dir / "best_state.json"
    best_bin_dir = campaign_dir / "best_bin"
    tsv_path = campaign_dir / "results.tsv"
    diag_txt_rel = f"{cfg.paths.results_dir.as_posix()}/{cfg.campaign}/latest_diag.txt"
    best_state: dict[str, Any] = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    best_score: float | None = float(best_state["score"]) if "score" in best_state else None
    best_regimes: dict[str, float] | None = best_state.get("regimes")

    metrics: dict[str, str] = {
        "METRIC_SCOPE": "SKIPPED",
        "METRIC_BUILD": "SKIPPED",
        "METRIC_PARITY": "SKIPPED",
        "METRIC_HYGIENE": "SKIPPED",
        "METRIC_SCORE": "0.0000 (best=n/a, delta=+0.00%, gap_to_target=100.00%)",
        "METRIC_REGIMES": "n/a",
        "METRIC_CONFIRM_AB": "SKIPPED",
        "METRIC_DECISION": "CRASH",
        "METRIC_DIAG_PATH": diag_txt_rel,
    }

    def _finalize(
        decision: str,
        *,
        score: float | None = None,
        regimes: dict[str, float] | None = None,
        parity_status: str = "SKIPPED",
        hygiene_status: str = "SKIPPED",
        confirm_status: str = "SKIPPED",
        tsv_status: str | None = None,
    ) -> dict[str, Any]:
        metrics["METRIC_DECISION"] = decision
        delta_pct = 0.0
        gap_pct = 100.0
        if score is not None:
            gap_pct = (1.0 - score) * 100.0
            if best_score and best_score > 0:
                delta_pct = (score - best_score) / best_score * 100.0
                best_str = f"{best_score:.4f}"
            else:
                best_str = f"{score:.4f}"
            metrics["METRIC_SCORE"] = (
                f"{score:.4f} (best={best_str}, delta={delta_pct:+.2f}%, gap_to_target={gap_pct:.2f}%)"
            )
        if regimes:
            metrics["METRIC_REGIMES"] = _format_regimes_line(regimes, best_regimes, cfg.regimes.active)

        row = {
            "timestamp": ts,
            "commit": engine_git.sha,
            "infer_eval_sha": infer_git.stamp(),
            "oracle_sha": oracle_git.stamp(),
            "engine_sha": engine_git.stamp(),
            "score": f"{score:.4f}" if score is not None else "",
            "best_score": f"{best_score:.4f}" if best_score is not None else (f"{score:.4f}" if score else ""),
            "delta_pct": f"{delta_pct:+.2f}" if score is not None else "",
            "gap_pct": f"{gap_pct:.2f}" if score is not None else "",
            "n1": f"{regimes['n1']:.2f}" if regimes and "n1" in regimes else "",
            "n16": f"{regimes['n16']:.2f}" if regimes and "n16" in regimes else "",
            "pp2048": f"{regimes['pp2048']:.2f}" if regimes and "pp2048" in regimes else "",
            "parity": parity_status,
            "hygiene": hygiene_status,
            "confirm_ab": confirm_status,
            "decision": tsv_status or decision.lower(),
            "desc": desc,
        }
        append_results_tsv(tsv_path, row)
        for key, val in metrics.items():
            print(f"{key}:{' ' * max(1, 18 - len(key))}{val}")
        return {"decision": decision, "metrics": metrics, "row": row}

    # 1. Scope & branch guard
    scope_ok, scope_msg = check_scope_and_branch(
        cfg.paths.engine_workdir,
        root,
        cfg.scope.allowed_file,
        allow_main=allow_main,
        check_dirty=check_dirty,
        is_baseline=init_baseline,
    )
    metrics["METRIC_SCOPE"] = f"{'PASS' if scope_ok else 'FAIL'} ({scope_msg})"
    if not scope_ok:
        return _finalize("SCOPE_VIOLATION")

    if not init_baseline and (best_score is None or not best_bin_dir.is_dir()):
        metrics["METRIC_BUILD"] = "FAIL (missing baseline; run with --init-baseline first)"
        return _finalize("CRASH")

    # 2. Preflight check
    if not (no_nvml or skip_preflight):
        ok_pre, _ = run_preflight(cfg, iter_dir)
        if not ok_pre:
            metrics["METRIC_HYGIENE"] = "FAIL (infer-gpu doctor preflight failed)"
            return _finalize("HYGIENE_FAIL", hygiene_status="FAIL")

    # 3. Incremental build & snapshot
    adapter = get_adapter(cfg)
    build_res = adapter.build(cfg.paths.engine_workdir, iter_dir)
    if not build_res.ok:
        metrics["METRIC_BUILD"] = f"FAIL (sec={build_res.duration_s:.1f}, {build_res.error})"
        return _finalize("CRASH")
    metrics["METRIC_BUILD"] = f"PASS (sec={build_res.duration_s:.1f})"

    cand_bin_dir = iter_dir / "cand_bin"
    try:
        adapter.snapshot_binary(cfg.paths.engine_workdir, cand_bin_dir)
    except Exception as exc:
        metrics["METRIC_BUILD"] = f"FAIL (snapshot: {exc})"
        return _finalize("CRASH")

    # 4. Numerical parity gate BEFORE any timing
    parity_res = adapter.run_parity(cand_bin_dir, campaign_dir, iter_dir, init_baseline=init_baseline)
    metrics["METRIC_PARITY"] = f"{'PASS' if parity_res.passed else 'FAIL'} ({parity_res.details})"
    if not parity_res.passed:
        return _finalize("INVALID", parity_status="FAIL")

    # 5. Stage 1 timing + optional Stage 2 A/B confirmation under opt-in ClockLock
    try:
        with ClockLock(cfg.machine.clock_lock_mhz, enabled=not no_clock_lock):
            stage1_regimes: dict[str, float] = {}
            stage1_hyg: list[HygieneReport] = []
            for regime in cfg.regimes.active:
                res, hyg = _run_regime_checked(
                    adapter,
                    cand_bin_dir,
                    regime,
                    cfg,
                    iter_dir,
                    tag="s1",
                    no_nvml=no_nvml,
                    skip_cooldown=skip_cooldown,
                )
                stage1_hyg.append(hyg)
                if res is None or not hyg.passed:
                    merged = _merge_hygiene(stage1_hyg)
                    metrics["METRIC_HYGIENE"] = f"FAIL ({merged.summary_str()})"
                    return _finalize("HYGIENE_FAIL", parity_status="PASS", hygiene_status="FAIL")
                stage1_regimes[regime] = res.tok_s

            merged_s1 = _merge_hygiene(stage1_hyg)
            metrics["METRIC_HYGIENE"] = f"PASS ({merged_s1.summary_str()})"
            s1_score = compute_composite_score(
                stage1_regimes, cfg.regimes.targets_tok_s, cfg.regimes.weights, cfg.regimes.active
            )

            if init_baseline:
                _swap_best_bin(cand_bin_dir, best_bin_dir)
                _atomic_write_json(
                    state_file,
                    {
                        "score": s1_score,
                        "regimes": stage1_regimes,
                        "commit": engine_git.sha,
                        "updated_utc": ts,
                    },
                )
                if not skip_profile:
                    run_profile_hook(adapter, best_bin_dir, cfg, campaign_dir, iter_dir, is_baseline=True)
                metrics["METRIC_CONFIRM_AB"] = "SKIPPED (baseline)"
                return _finalize(
                    "KEEP",
                    score=s1_score,
                    regimes=stage1_regimes,
                    parity_status="PASS",
                    hygiene_status="PASS",
                    confirm_status="SKIPPED",
                    tsv_status="baseline",
                )

            assert best_score is not None and best_regimes is not None
            vetoed_s1, veto_s1_reasons = check_regression_veto(
                stage1_regimes, best_regimes, cfg.regimes.active, cfg.validation.max_regime_regression_pct
            )
            threshold = best_score * (1.0 + cfg.validation.min_gain_pct / 100.0)
            if vetoed_s1 or s1_score <= threshold:
                reason = "; ".join(veto_s1_reasons) if vetoed_s1 else "below min_gain_pct"
                metrics["METRIC_CONFIRM_AB"] = f"SKIPPED ({reason})"
                return _finalize(
                    "DISCARD",
                    score=s1_score,
                    regimes=stage1_regimes,
                    parity_status="PASS",
                    hygiene_status="PASS",
                    confirm_status="SKIPPED",
                )

            # Stage 2: alternating A/B, B/A, A/B confirmation
            pairs_a: list[dict[str, float]] = []
            pairs_b: list[dict[str, float]] = []
            ab_hyg: list[HygieneReport] = list(stage1_hyg)

            for pair_idx in range(cfg.validation.confirm_pairs):
                order = ("A", "B") if (pair_idx % 2 == 0) else ("B", "A")
                shot_vals: dict[str, dict[str, float]] = {"A": {}, "B": {}}
                for side in order:
                    target_bin = best_bin_dir if side == "A" else cand_bin_dir
                    for regime in cfg.regimes.active:
                        res, hyg = _run_regime_checked(
                            adapter,
                            target_bin,
                            regime,
                            cfg,
                            iter_dir,
                            tag=f"ab_p{pair_idx}_{side}",
                            no_nvml=no_nvml,
                            skip_cooldown=skip_cooldown,
                        )
                        ab_hyg.append(hyg)
                        if res is None or not hyg.passed:
                            merged = _merge_hygiene(ab_hyg)
                            metrics["METRIC_HYGIENE"] = f"FAIL ({merged.summary_str()})"
                            return _finalize(
                                "HYGIENE_FAIL",
                                score=s1_score,
                                regimes=stage1_regimes,
                                parity_status="PASS",
                                hygiene_status="FAIL",
                                confirm_status="ABORTED",
                            )
                        shot_vals[side][regime] = res.tok_s
                pairs_a.append(shot_vals["A"])
                pairs_b.append(shot_vals["B"])

            merged_all = _merge_hygiene(ab_hyg)
            metrics["METRIC_HYGIENE"] = f"PASS ({merged_all.summary_str()})"
            ab = evaluate_ab_pairs(
                pairs_a,
                pairs_b,
                cfg.regimes.targets_tok_s,
                cfg.regimes.weights,
                cfg.regimes.active,
                cfg.validation.min_gain_pct,
                cfg.validation.max_regime_regression_pct,
            )
            confirmed_score = compute_composite_score(
                ab.median_b, cfg.regimes.targets_tok_s, cfg.regimes.weights, cfg.regimes.active
            )
            ab_detail = (
                f"{ab.pairs_won}/{ab.total_pairs} pairs won, "
                f"med_gain={ab.median_gain_pct:+.2f}%, spread={ab.spread_pct:.1f}%"
            )
            if ab.veto_reasons:
                ab_detail += f", veto={'; '.join(ab.veto_reasons)}"
            metrics["METRIC_CONFIRM_AB"] = f"{'PASS' if ab.passed else 'FAIL'} ({ab_detail})"

            if ab.passed:
                _swap_best_bin(cand_bin_dir, best_bin_dir)
                _atomic_write_json(
                    state_file,
                    {
                        "score": confirmed_score,
                        "regimes": ab.median_b,
                        "commit": engine_git.sha,
                        "updated_utc": ts,
                    },
                )
                if not skip_profile:
                    run_profile_hook(adapter, best_bin_dir, cfg, campaign_dir, iter_dir, is_baseline=False)
                return _finalize(
                    "KEEP",
                    score=confirmed_score,
                    regimes=ab.median_b,
                    parity_status="PASS",
                    hygiene_status="PASS",
                    confirm_status="PASS",
                )

            return _finalize(
                "NOISE_DISCARD",
                score=confirmed_score,
                regimes=ab.median_b,
                parity_status="PASS",
                hygiene_status="PASS",
                confirm_status="FAIL",
            )
    except Exception as exc:
        metrics["METRIC_BUILD"] = f"{metrics['METRIC_BUILD']} (runtime error: {exc})"
        return _finalize("CRASH", parity_status="PASS")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one autoresearch-infer evaluation iteration.")
    parser.add_argument("--campaign", "--target", dest="campaign", required=True, type=Path, help="Campaign/target YAML.")
    parser.add_argument("--init-baseline", action="store_true", help="Record baseline binary, score and ref.ncu-rep.")
    parser.add_argument("--allow-main", action="store_true", help="Allow running on main/master branch.")
    parser.add_argument("--check-dirty", action="store_true", help="Validate scope against working tree instead of HEAD~1..HEAD.")
    parser.add_argument("--no-clock-lock", action="store_true", help="Disable opt-in nvidia-smi -lgc clock locking.")
    parser.add_argument("--no-nvml", action="store_true", help="Skip infer-gpu doctor/record/analyze (offline/mock mode).")
    parser.add_argument("--skip-cooldown", action="store_true", help="Skip GPU temperature cooldown polling.")
    parser.add_argument("--skip-preflight", action="store_true", help="Skip infer-gpu doctor preflight.")
    parser.add_argument("--skip-profile", action="store_true", help="Skip infer-gpu ncu profile hook.")
    args = parser.parse_args(argv)

    cfg = load_config(args.campaign)
    res = run_benchmark(
        cfg,
        init_baseline=args.init_baseline,
        allow_main=args.allow_main,
        check_dirty=args.check_dirty,
        no_clock_lock=args.no_clock_lock,
        no_nvml=args.no_nvml,
        skip_cooldown=args.skip_cooldown,
        skip_preflight=args.skip_preflight,
        skip_profile=args.skip_profile,
    )
    return 0 if res["decision"] in ("KEEP", "DISCARD", "NOISE_DISCARD") else 1


if __name__ == "__main__":
    raise SystemExit(main())
