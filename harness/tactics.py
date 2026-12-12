from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

VALID_ENGINES = ("mini_oracle", "llama_cpp", "vllm")
VALID_REGIMES = ("n1", "n16", "pp2048", "all")
VALID_CATEGORIES = (
    "intra-kernel",
    "inter-kernel-fusion",
    "pdl-overlap",
    "multistream",
    "memory-layout",
    "scheduling",
)
VALID_OUTCOMES = ("KEEP", "DISCARD", "NOISE_DISCARD", "INVALID")
VALID_STATUSES = ("active", "superseded")

REQUIRED_FIELDS = frozenset(
    {
        "id",
        "date",
        "target_engine",
        "regime",
        "category",
        "hypothesis",
        "outcome",
        "delta",
        "root_cause_lesson",
        "status",
        "evidence_ref",
    }
)

DEFAULT_MIN_RULES = 5
DEFAULT_MAX_RULES = 10

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_YAML_BLOCK_RE = re.compile(r"^```yaml(?:\s+tactic)?[ \t]*\n(.*?)\n```[ \t]*$", re.MULTILINE | re.DOTALL)
_TACTICS_SECTION_RE = re.compile(
    r"=== ACTIVE TACTICS \([^)]*\) ===\n.*?=== END ACTIVE TACTICS ===\n*",
    re.DOTALL,
)
_PLACEHOLDER_VALUES = frozenset(
    {
        "todo",
        "tbd",
        "n/a",
        "na",
        "none",
        "null",
        "unknown",
        "wip",
        "pending",
        "placeholder",
        "...",
        "-",
    }
)
_TEMPLATE_BRACKET_RE = re.compile(r"^<[^>]+>$")
_DIGIT_RE = re.compile(r"\d")


class TacticValidationError(ValueError):
    """Raised when a tactics/<arch>.md file violates the strict schema or admission criteria."""


@dataclass(frozen=True)
class TacticEntry:
    id: str
    date: date
    target_engine: str
    regime: str
    category: str
    hypothesis: str
    outcome: str
    delta: str
    root_cause_lesson: str
    status: str
    evidence_ref: str
    source_file: Path | None = None


def _is_placeholder(text: str) -> bool:
    norm = " ".join(text.strip().lower().split())
    if not norm:
        return True
    if norm in _PLACEHOLDER_VALUES:
        return True
    if _TEMPLATE_BRACKET_RE.match(norm):
        return True
    return False


def _require_nonempty_str(raw: Any, field: str, ctx: str) -> str:
    if raw is None or isinstance(raw, (bool, list, dict)):
        raise TacticValidationError(f"{ctx}: field '{field}' must be a non-empty string")
    val = str(raw).strip()
    if _is_placeholder(val):
        raise TacticValidationError(f"{ctx}: field '{field}' must be concrete and non-empty (got {raw!r})")
    return val


def _parse_iso_date(raw: Any, ctx: str) -> date:
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        try:
            return date.fromisoformat(raw.strip())
        except ValueError as exc:
            raise TacticValidationError(f"{ctx}: invalid ISO date {raw!r} (expected YYYY-MM-DD)") from exc
    raise TacticValidationError(f"{ctx}: invalid date type {type(raw).__name__} (expected YYYY-MM-DD)")


def validate_tactic_dict(data: Any, *, ctx: str = "tactic", source_file: Path | None = None) -> TacticEntry:
    if not isinstance(data, dict):
        raise TacticValidationError(f"{ctx}: YAML block must decode to a mapping")

    keys = set(data.keys())
    missing = sorted(REQUIRED_FIELDS - keys)
    extra = sorted(keys - REQUIRED_FIELDS)
    if missing:
        raise TacticValidationError(f"{ctx}: missing required field(s): {', '.join(missing)}")
    if extra:
        raise TacticValidationError(f"{ctx}: unknown field(s): {', '.join(extra)}")

    entry_id = _require_nonempty_str(data["id"], "id", ctx)
    if any(ch.isspace() for ch in entry_id):
        raise TacticValidationError(f"{ctx}: id must not contain whitespace: {entry_id!r}")
    entry_ctx = f"{ctx}[{entry_id}]"

    entry_date = _parse_iso_date(data["date"], entry_ctx)

    target_engine = _require_nonempty_str(data["target_engine"], "target_engine", entry_ctx)
    if target_engine not in VALID_ENGINES:
        raise TacticValidationError(
            f"{entry_ctx}: invalid target_engine {target_engine!r}; expected one of {VALID_ENGINES}"
        )

    regime = _require_nonempty_str(data["regime"], "regime", entry_ctx)
    if regime not in VALID_REGIMES:
        raise TacticValidationError(f"{entry_ctx}: invalid regime {regime!r}; expected one of {VALID_REGIMES}")

    category = _require_nonempty_str(data["category"], "category", entry_ctx)
    if category not in VALID_CATEGORIES:
        raise TacticValidationError(f"{entry_ctx}: invalid category {category!r}; expected one of {VALID_CATEGORIES}")

    hypothesis = _require_nonempty_str(data["hypothesis"], "hypothesis", entry_ctx)
    hyp_lines = [ln.strip() for ln in hypothesis.splitlines() if ln.strip()]
    if len(hyp_lines) > 2:
        raise TacticValidationError(f"{entry_ctx}: hypothesis must be 1-2 lines (got {len(hyp_lines)})")

    outcome = _require_nonempty_str(data["outcome"], "outcome", entry_ctx)
    if outcome not in VALID_OUTCOMES:
        raise TacticValidationError(f"{entry_ctx}: invalid outcome {outcome!r}; expected one of {VALID_OUTCOMES}")

    delta = _require_nonempty_str(data["delta"], "delta", entry_ctx)
    if outcome in ("KEEP", "DISCARD", "NOISE_DISCARD") and not _DIGIT_RE.search(delta):
        raise TacticValidationError(
            f"{entry_ctx}: outcome={outcome} requires a concrete numeric A/B delta (got {delta!r})"
        )

    root_cause_lesson = _require_nonempty_str(data["root_cause_lesson"], "root_cause_lesson", entry_ctx)
    if len("".join(root_cause_lesson.split())) < 12:
        raise TacticValidationError(
            f"{entry_ctx}: root_cause_lesson is too short/vague to document a verified physical cause"
        )

    status = _require_nonempty_str(data["status"], "status", entry_ctx)
    if status not in VALID_STATUSES:
        raise TacticValidationError(f"{entry_ctx}: invalid status {status!r}; expected one of {VALID_STATUSES}")

    evidence_ref = _require_nonempty_str(data["evidence_ref"], "evidence_ref", entry_ctx)

    return TacticEntry(
        id=entry_id,
        date=entry_date,
        target_engine=target_engine,
        regime=regime,
        category=category,
        hypothesis=" ".join(hyp_lines),
        outcome=outcome,
        delta=delta,
        root_cause_lesson=" ".join(root_cause_lesson.split()),
        status=status,
        evidence_ref=evidence_ref,
        source_file=source_file,
    )


def load_tactics_file(path: Path) -> list[TacticEntry]:
    """Parse and strictly validate all tactic entries from a tactics/<arch>.md file."""
    if not path.is_file():
        return []

    raw_text = path.read_text(encoding="utf-8")
    stripped = _HTML_COMMENT_RE.sub("", raw_text)
    blocks = _YAML_BLOCK_RE.findall(stripped)

    entries: list[TacticEntry] = []
    seen_ids: set[str] = set()
    for idx, block in enumerate(blocks, start=1):
        ctx = f"{path.name}:block#{idx}"
        try:
            loaded = yaml.safe_load(block)
        except yaml.YAMLError as exc:
            raise TacticValidationError(f"{ctx}: invalid YAML: {exc}") from exc
        entry = validate_tactic_dict(loaded, ctx=ctx, source_file=path)
        if entry.id in seen_ids:
            raise TacticValidationError(f"{ctx}: duplicate tactic id {entry.id!r}")
        seen_ids.add(entry.id)
        entries.append(entry)
    return entries


def validate_tactics_dir(tactics_dir: Path) -> dict[str, list[TacticEntry]]:
    """Validate all sm_*.md files in tactics_dir and return parsed entries per arch."""
    if not tactics_dir.is_dir():
        return {}
    result: dict[str, list[TacticEntry]] = {}
    for md_path in sorted(tactics_dir.glob("sm_*.md")):
        result[md_path.stem] = load_tactics_file(md_path)
    return result


def select_active_tactics(
    tactics_dir: Path,
    arch: str,
    target_engine: str,
    regime: str,
    *,
    min_rules: int = DEFAULT_MIN_RULES,
    max_rules: int = DEFAULT_MAX_RULES,
) -> list[TacticEntry]:
    """Select the 5 to 10 most relevant active tactics for (arch, target_engine, regime).

    Prioritizes entries with regime in ('all', regime), newest first. If fewer than
    min_rules match the primary regimes, backfills up to min_rules from other regimes
    of the same (arch, target_engine), newest first. Never returns more than max_rules.
    """
    if max_rules < 1 or max_rules > DEFAULT_MAX_RULES:
        raise ValueError(f"max_rules must be in [1, {DEFAULT_MAX_RULES}] (got {max_rules})")
    if min_rules < 0 or min_rules > max_rules:
        raise ValueError(f"min_rules must be in [0, {max_rules}] (got {min_rules})")

    entries = load_tactics_file(tactics_dir / f"{arch}.md")
    indexed = [
        (idx, e)
        for idx, e in enumerate(entries)
        if e.status == "active" and e.target_engine == target_engine
    ]

    primary = [(idx, e) for idx, e in indexed if e.regime in ("all", regime)]
    secondary = [(idx, e) for idx, e in indexed if e.regime not in ("all", regime)]

    primary.sort(key=lambda pair: (pair[1].date, pair[0]), reverse=True)
    secondary.sort(key=lambda pair: (pair[1].date, pair[0]), reverse=True)

    selected = [e for _, e in primary[:max_rules]]
    if len(selected) < min_rules:
        needed = min_rules - len(selected)
        selected.extend(e for _, e in secondary[:needed])
    return selected[:max_rules]


def format_active_tactics_block(
    arch: str,
    target_engine: str,
    regime: str,
    entries: list[TacticEntry],
) -> str:
    header = f"=== ACTIVE TACTICS (arch={arch}, regime={regime}) ==="
    lines = [header]
    if not entries:
        lines.append(f"(no active verified tactics yet for arch={arch}, engine={target_engine}, regime={regime})")
    else:
        for rank, e in enumerate(entries, start=1):
            lines.append(
                f"[{rank}] {e.id} ({e.date.isoformat()} | {e.target_engine} | {e.regime} | "
                f"{e.category} | {e.outcome} | {e.delta})"
            )
            lines.append(f"    Hypothesis: {e.hypothesis}")
            lines.append(f"    Lesson: {e.root_cause_lesson} [ref: {e.evidence_ref}]")
    lines.append("=== END ACTIVE TACTICS ===")
    return "\n".join(lines)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def inject_active_tactics_into_diag(
    diag_txt_path: Path,
    *,
    tactics_dir: Path,
    arch: str,
    target_engine: str,
    regime: str,
    min_rules: int = DEFAULT_MIN_RULES,
    max_rules: int = DEFAULT_MAX_RULES,
) -> list[TacticEntry]:
    """Idempotently prepend/refresh the ACTIVE TACTICS block in latest_diag.txt."""
    selected = select_active_tactics(
        tactics_dir,
        arch,
        target_engine,
        regime,
        min_rules=min_rules,
        max_rules=max_rules,
    )
    block = format_active_tactics_block(arch, target_engine, regime, selected)

    existing_body = ""
    if diag_txt_path.is_file():
        existing_body = _TACTICS_SECTION_RE.sub("", diag_txt_path.read_text(encoding="utf-8")).strip()

    if existing_body:
        content = f"{block}\n\n{existing_body}\n"
    else:
        content = f"{block}\n"

    _atomic_write_text(diag_txt_path, content)
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate or query versioned micro-architectural tactics.")
    parser.add_argument(
        "--tactics-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "tactics",
        help="Path to tactics/ directory.",
    )
    parser.add_argument("--validate", action="store_true", help="Validate all tactics/sm_*.md files.")
    parser.add_argument("--arch", type=str, default=None, help="Target SM arch (e.g. sm_121).")
    parser.add_argument("--engine", type=str, default=None, help="Target engine (mini_oracle | llama_cpp | vllm).")
    parser.add_argument("--regime", type=str, default="n1", help="Current regime (n1 | n16 | pp2048 | all).")
    args = parser.parse_args(argv)

    if args.validate or not (args.arch and args.engine):
        validated = validate_tactics_dir(args.tactics_dir)
        for arch, entries in validated.items():
            active_n = sum(1 for e in entries if e.status == "active")
            print(f"{arch}: {len(entries)} entries ({active_n} active)")
        return 0

    selected = select_active_tactics(args.tactics_dir, args.arch, args.engine, args.regime)
    print(format_active_tactics_block(args.arch, args.engine, args.regime, selected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
