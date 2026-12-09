"""
CLI entry point for `ppu-opt` (installed as console script `ppu-opt = ppu_opt.cli:main`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .doctor import format_report_text, run_doctor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppu-opt",
        description="Zhenwu PPU (810E / M890) diagnostics, profiling, and training-audit CLI.",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. `ppu-opt doctor` (preserved intact)
    doc = sub.add_parser(
        "doctor",
        help="Run zero-side-effect diagnostics for PPU-ZW810E / M890 environment & silicon quirks.",
    )
    doc.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON report.",
    )
    doc.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code if any check reports 'warn' (default: non-zero only on 'fail').",
    )

    # 2. `ppu-opt profile`
    prof = sub.add_parser(
        "profile",
        help="Profile a Python script on Zhenwu PPU (torch.profiler or optional Asight `asys`) with automated diagnostics.",
    )
    prof.add_argument(
        "--top",
        type=int,
        default=20,
        help="Maximum number of top kernels/operators to display in text output (default: 20).",
    )
    prof.add_argument(
        "--asys",
        action="store_true",
        help="Use Alibaba Asight `asys profile` instead of torch.profiler (gracefully reports unavailable if missing).",
    )
    prof.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Write full JSON profile report to FILE.",
    )
    prof.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Cap profiled steps via PPU_OPT_PROFILE_MAX_STEPS / profiler_step() hook.",
    )
    prof.add_argument(
        "target",
        nargs=argparse.REMAINDER,
        help="Target Python script and arguments (e.g. `-- script.py [args...]`).",
    )

    # 3. `ppu-opt train-audit`
    ta = sub.add_parser(
        "train-audit",
        help="Multinode Zhenwu PPU training readiness, memory, timing, and checkpoint audits.",
    )
    ta_sub = ta.add_subparsers(dest="audit_command")

    # 3a. `train-audit env`
    ta_env = ta_sub.add_parser(
        "env",
        help="Audit shared-FS/CPFS cache traps, DataLoader concurrency amplification, VMM/RDMA hazards, and PPU_SDK/hgcc.",
    )
    ta_env.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON report.")
    ta_env.add_argument("--strict", action="store_true", help="Return non-zero exit code on 'warn' as well as 'fail'.")
    ta_env.add_argument("--world-size", type=int, default=None, help="Override local world size for concurrency audit.")
    ta_env.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers per rank.")
    ta_env.add_argument("--prefetch-factor", type=int, default=None, help="Override DataLoader prefetch_factor.")

    # 3b. `train-audit memory`
    ta_mem = ta_sub.add_parser(
        "memory",
        help="Capture portable 3-resource memory snapshot (Host RAM, cgroup v1/v2, process RSS, clamped PPU HBM).",
    )
    ta_mem.add_argument("--pid", type=int, default=None, help="Target process PID (default: current process).")
    ta_mem.add_argument("--device", type=int, default=None, help="PPU device index (default: LOCAL_RANK or 0).")
    ta_mem.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON snapshot.")

    # 3c. `train-audit timing`
    ta_time = ta_sub.add_parser(
        "timing",
        help="Summarize flat per-rank or nested rank_max JSONL timing logs with percentiles and straggler attribution.",
    )
    ta_time.add_argument("jsonl_paths", nargs="+", help="Path(s) to JSONL timing file(s).")
    ta_time.add_argument(
        "--root",
        action="append",
        default=[],
        help="Dotted path to nested rank_max mapping (repeatable; defaults to auto-discovery / flat per-rank mode).",
    )
    ta_time.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Number of initial warmup steps/records to exclude (default: 0).",
    )
    ta_time.add_argument(
        "--field",
        action="append",
        default=[],
        help="Restrict summary to specific numeric metric field(s) (repeatable).",
    )
    ta_time.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON summary.")

    # 3d. `train-audit checkpoint`
    ta_ckpt = ta_sub.add_parser(
        "checkpoint",
        help="Validate atomic checkpoint completeness (manifest, rank shards, RNG/sampler metadata).",
    )
    ta_ckpt.add_argument("ckpt_dir", help="Path to checkpoint directory to audit.")
    ta_ckpt.add_argument(
        "--expected-world-size",
        "--world-size",
        dest="expected_world_size",
        type=int,
        default=None,
        help="Expected world size for rank shard completeness check.",
    )
    ta_ckpt.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON verdict.")
    ta_ckpt.add_argument(
        "--strict",
        action="store_true",
        help="Return non-zero exit code unless verdict is STRICT_RESUME_READY.",
    )

    return parser


def _handle_profile(args: argparse.Namespace) -> int:
    from .profiler import format_profile_text, profile_script, profile_with_asys  # noqa: PLC0415

    target = list(args.target or [])
    if target and target[0] == "--":
        target = target[1:]
    if not target:
        print("error: ppu-opt profile requires a target script (`ppu-opt profile [opts] -- script.py [args...]`)", file=sys.stderr)
        return 2

    script, script_args = target[0], target[1:]
    top_limit = max(1, args.top)
    if args.asys:
        report = profile_with_asys(script, script_args=script_args, max_steps=args.max_steps, top=top_limit)
    else:
        if not Path(script).is_file():
            print(f"error: target script not found: {script}", file=sys.stderr)
            return 2
        report = profile_script(script, script_args=script_args, max_steps=args.max_steps, top=top_limit)

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(format_profile_text(report, top=top_limit))
    target_rc = report.get("target_returncode", 0)
    if isinstance(target_rc, int) and target_rc != 0:
        return target_rc
    if report.get("status") == "error":
        rc = report.get("returncode")
        return int(rc) if isinstance(rc, int) and rc != 0 else 2
    return 0


def _handle_train_audit(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from .train_audit import (  # noqa: PLC0415
        VERDICT_INCOMPLETE,
        VERDICT_STRICT_RESUME,
        audit_checkpoint,
        audit_env,
        audit_timing,
        collect_memory_snapshot,
        format_checkpoint_audit_text,
        format_env_audit_text,
        format_memory_snapshot_text,
        format_timing_audit_text,
    )

    if args.audit_command == "env":
        report = audit_env(
            world_size=args.world_size,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor,
        )
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=False))
        else:
            print(format_env_audit_text(report))
        if report["overall_status"] == "fail":
            return 2
        if args.strict and report["overall_status"] == "warn":
            return 1
        return 0

    if args.audit_command == "memory":
        snapshot = collect_memory_snapshot(pid=args.pid, device=args.device)
        if args.as_json:
            print(json.dumps(snapshot, indent=2, sort_keys=False))
        else:
            print(format_memory_snapshot_text(snapshot))
        return 0

    if args.audit_command == "timing":
        try:
            report = audit_timing(
                paths=args.jsonl_paths,
                roots=args.root,
                warmup=args.warmup,
                fields=set(args.field) if args.field else None,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=False))
        else:
            print(format_timing_audit_text(report))
        return 0

    if args.audit_command == "checkpoint":
        report = audit_checkpoint(
            ckpt_dir=args.ckpt_dir,
            expected_world_size=args.expected_world_size,
        )
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=False))
        else:
            print(format_checkpoint_audit_text(report))
        verdict = report["verdict"]
        if verdict == VERDICT_INCOMPLETE:
            return 2
        if args.strict and verdict != VERDICT_STRICT_RESUME:
            return 1
        return 0

    parser.parse_args(["train-audit", "--help"])
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "doctor":
        report = run_doctor()
        if args.as_json:
            print(json.dumps(report, indent=2, sort_keys=False))
        else:
            print(format_report_text(report))
        if report["overall_status"] == "fail":
            return 2
        if args.strict and report["overall_status"] == "warn":
            return 1
        return 0

    if args.command == "profile":
        return _handle_profile(args)

    if args.command == "train-audit":
        return _handle_train_audit(args, parser)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
