# Micro-Architectural Tactics Knowledge Base (`tactics/`)

Versioned, evidence-backed memory of verified CUDA / inference optimization lessons, organized per GPU SM architecture (`tactics/sm_<cc>.md`).

To prevent *routing misses* on long campaigns, `harness/bench.py` automatically selects the **5 to 10 most relevant `active` entries** for `(arch, target_engine, regime)` and injects them into `results/<campaign>/latest_diag.txt` under `=== ACTIVE TACTICS (arch=..., regime=...) ===`.

## Files

- [`sm_89.md`](sm_89.md) — RTX 4070 / Ada Lovelace (`sm_89`, dedicated GDDR6, L2 cache)
- [`sm_121.md`](sm_121.md) — DGX Spark GB10 (`sm_121`, 48 SM, unified LPDDR5X memory, 273 GB/s)
- [`sm_120.md`](sm_120.md) — RTX PRO 6000 / Blackwell (`sm_120`, dedicated GDDR7)

## Entry Format

Every entry in `tactics/<arch>.md` MUST be written as a fenced `yaml` block containing a single YAML mapping with **all** of the following required keys:

```yaml
id: sm121-001
date: "2026-12-12"
target_engine: llama_cpp          # mini_oracle | llama_cpp | vllm
regime: n1                        # n1 | n16 | pp2048 | all
category: memory-layout           # intra-kernel | inter-kernel-fusion | pdl-overlap | multistream | memory-layout | scheduling
hypothesis: "Vectorized 128-bit weight loads reduce LPDDR5X transaction fragmentation during n1 decode."
outcome: KEEP                     # KEEP | DISCARD | NOISE_DISCARD | INVALID
delta: "+2.8% composite (n1 +4.1%, n16 +2.3%, pp2048 +2.0%, 3/3 A/B)"
root_cause_lesson: "ncu shows l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum dropped 31% and dram__throughput rose from 78% to 84%."
status: active                    # active | superseded
evidence_ref: "commit:1a2b3c4 | results/dgx-spark-gb10-qwen3-4b/results.tsv:L18"
```

## Strict Admission Criteria

An entry is **rejected** by `harness/tactics.py` unless ALL of the following hold:

1. **Exact schema**: all required fields present, no unknown fields, unique `id` within the file, valid ISO date (`YYYY-MM-DD`), and valid enum values for `target_engine`, `regime`, `category`, `outcome`, and `status`.
2. **Concrete measured delta**: `delta` is non-empty; for `KEEP`, `DISCARD`, and `NOISE_DISCARD`, it must cite a numeric A/B measurement (e.g. `+2.4%`, `-0.8%`).
3. **Concrete physical root cause (`root_cause_lesson`)**: non-empty, non-placeholder (`TODO`, `TBD`, `N/A`, `unknown`, etc.), verified by `ncu`/`nsys` counters or an isolated controlled measurement. Vague opinions are forbidden.
4. **Traceable evidence (`evidence_ref`)**: non-empty, non-placeholder reference to a Git commit SHA or a `results.tsv` line.
5. **Lifecycle hygiene**: when a newer finding invalidates or replaces an older rule, flip the older rule's `status` to `superseded` rather than deleting history.

## Validation

```bash
uv run python -m harness.tactics --validate
```
