"""
Exhaustive Track 6 test suite for `ppu-opt profile` and `ppu-opt train-audit`,
including regression tests for all 11 Codex review items:
  1. Lazy import & `ppu-opt doctor` regression (WITH and WITHOUT envsetup.sh;
     accepts valid exit codes {0, 1, 2} depending on host SDK availability)
  2. `ppu-opt profile` synthetic + real PPU-ZW810E tests:
     - Eager launch cliff, non-GEMM glue > 10%, blocking sync/copy stalls
     - Window-clamped device busy time & CPU-only `no_device_activity` guard
     - `--top N` truncation metadata (`truncated`, `shown_rows`, `total_unique_kernels`, `total_kernel_calls`)
     - Exact target script exit code preservation (e.g., `sys.exit(17)` -> `17`)
     - `--max-steps` enforcement in both Torch mode and child-process (`--asys`) mode
     - `--asys` graceful unavailable + `asys stats` non-zero error & timeout handling
  3. `ppu-opt train-audit memory`:
     - Idle PPU-ZW810E `free > total` (+19.29 MiB) underflow clamping
     - Unavailable counters never fake `0`
     - Cgroup root fallback marked `status="fallback_root"` (never `"ok"`)
  4. `ppu-opt train-audit env`:
     - Clean `/tmp` -> ok; CPFS/FUSE & dangling symlink to CPFS/FUSE -> fail
     - `expandable_segments:True` -> fail; DataLoader amplification -> warn
     - Invalid concurrency/thread settings (`<= 0`, negative workers, non-int) -> fail
  5. `ppu-opt train-audit timing`:
     - Flat per-rank with injected rank 5 straggler + null/invalid step filtering +
       `(step, rank)` deduplication + partial-rank `incomplete_steps` exclusion
     - Nested `rank_max` JSONL deduplication + full dotted keys preventing
       multi-subtree leaf collision
  6. `ppu-opt train-audit checkpoint`:
     - `STRICT_RESUME_READY`, `WEIGHTS_ONLY_CONTINUATION`, `INCOMPLETE_REJECTED`
     - Manifest-only dir with 0 shard files -> `INCOMPLETE_REJECTED`
     - Symlink escaping `ckpt_dir` -> `INCOMPLETE_REJECTED`
     - Manifest `world_size` vs CLI `--world-size` mismatch -> `INCOMPLETE_REJECTED`
  7. Purely generic open-source hygiene scan (zero internal fragments!)
"""

from __future__ import annotations

import json
import os
import re
import stat
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ppu_opt.profiler import (
    find_asys_binary,
    format_profile_text,
    profile_with_asys,
    summarize_trace_events,
)
from ppu_opt.train_audit import (
    VERDICT_INCOMPLETE,
    VERDICT_STRICT_RESUME,
    VERDICT_WEIGHTS_ONLY,
    audit_checkpoint,
    audit_env,
    audit_timing,
    audit_timing_records,
    clamp_ppu_mem_info,
    collect_cgroup_memory,
    collect_memory_snapshot,
    format_checkpoint_audit_text,
    format_env_audit_text,
    format_memory_snapshot_text,
    format_timing_audit_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _has_cuda() -> bool:
    try:
        import torch  # noqa: PLC0415

        return bool(torch.cuda.is_available())
    except Exception:
        return False


requires_cuda = pytest.mark.skipif(not _has_cuda(), reason="CUDA/PPU required")


# =============================================================================
# 1. Lazy Import & `ppu-opt doctor` Regression Tests
# =============================================================================

def test_cli_lazy_imports_never_pull_torch():
    """Importing ppu_opt.cli, profiler, train_audit or running `--help` must never import torch."""
    code = (
        "import sys; "
        "import ppu_opt, ppu_opt.cli, ppu_opt.profiler, ppu_opt.train_audit; "
        "assert 'torch' not in sys.modules, f'torch eagerly imported: {list(sys.modules)}'; "
        "print('LAZY_TRACK6_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_TRACK6_OK" in proc.stdout

    for help_args in (
        ["--help"],
        ["profile", "--help"],
        ["train-audit", "--help"],
        ["train-audit", "env", "--help"],
        ["train-audit", "memory", "--help"],
        ["train-audit", "timing", "--help"],
        ["train-audit", "checkpoint", "--help"],
    ):
        hp = subprocess.run(
            [sys.executable, "-m", "ppu_opt.cli", *help_args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert hp.returncode == 0, f"help failed for {help_args}: {hp.stderr}"


def test_doctor_regression_with_and_without_envsetup():
    """
    [Regression #10] Ensure `ppu-opt doctor --json` remains 100% intact WITH and
    WITHOUT envsetup.sh, accepting valid exit codes {0, 1, 2} depending on host
    SDK availability while asserting valid JSON schema and non-empty checks.
    """
    env_cur = os.environ.copy()
    env_cur["PYTHONPATH"] = str(REPO_ROOT)
    proc_with = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "doctor", "--json"],
        env=env_cur,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_with.returncode in (0, 1, 2), f"unexpected doctor rc={proc_with.returncode}: {proc_with.stderr}"
    rep_with = json.loads(proc_with.stdout)
    assert rep_with["schema_version"] == "1.0"
    assert rep_with["overall_status"] in ("ok", "warn", "fail")
    assert len(rep_with["checks"]) >= 8

    # Without envsetup.sh
    env_stripped = os.environ.copy()
    for var in ("LD_LIBRARY_PATH", "PPU_SDK", "CUDA_HOME", "CUDA_PATH", "CUDA_TOOLKIT_ROOT"):
        env_stripped.pop(var, None)
    env_stripped["PYTHONPATH"] = str(REPO_ROOT)
    proc_without = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "doctor", "--json"],
        env=env_stripped,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_without.returncode in (0, 1, 2), f"doctor without envsetup crashed: {proc_without.stderr}"
    rep_without = json.loads(proc_without.stdout)
    assert rep_without["schema_version"] == "1.0"
    assert len(rep_without["checks"]) >= 8
    by_name = {c["name"]: c for c in rep_without["checks"]}
    assert by_name["envsetup"]["status"] == "warn"
    assert by_name["vmm_and_meminfo"]["status"] == "warn"


# =============================================================================
# 2. `ppu-opt profile` Unit, Regression & Real Silicon Tests
# =============================================================================

def test_profiler_synthetic_trace_all_three_findings_and_top_truncation():
    """
    Synthetic Chrome trace verifies exact detection of all 3 diagnostic classes
    AND [Regression #11] explicit truncation metadata (`truncated`, `shown_rows`,
    `total_unique_kernels`, `total_kernel_calls`).
    """
    events: List[Dict[str, Any]] = [
        {"ph": "X", "cat": "user_annotation", "name": "__ppu_opt_profile_target__", "ts": 0.0, "dur": 20000.0},
    ]
    ts = 100.0
    for i in range(100):
        corr = i + 1
        events.append(
            {
                "ph": "X",
                "cat": "cuda_runtime",
                "name": "cudaLaunchKernel",
                "ts": ts,
                "dur": 8.0,
                "args": {"correlation": corr},
            }
        )
        events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": f"void at::native::vectorized_elementwise_kernel<silu_functor_{i % 3}>(int)",
                "ts": ts + 10.0,
                "dur": 4.0,
                "args": {"correlation": corr},
            }
        )
        ts += 100.0

    # Add 2 distinct GEMMs (500 us each = 1000 us total -> glue is 400 / 1400 = 28.6%)
    events.append(
        {"ph": "X", "cat": "kernel", "name": "acblas_gemm_bf16_128x128", "ts": 11000.0, "dur": 500.0, "args": {"correlation": 998}}
    )
    events.append(
        {"ph": "X", "cat": "kernel", "name": "acblas_gemm_bf16_256x256", "ts": 11600.0, "dur": 500.0, "args": {"correlation": 999}}
    )

    for j in range(5):
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::item", "ts": 13000.0 + j * 200, "dur": 40.0})
        events.append({"ph": "X", "cat": "cpu_op", "name": "aten::copy_", "ts": 13050.0 + j * 200, "dur": 120.0})
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaStreamSynchronize", "ts": 13060.0 + j * 200, "dur": 80.0})
        events.append({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoH (Device -> Pageable)", "ts": 13070.0 + j * 200, "dur": 30.0})

    report = summarize_trace_events(events, activities=["CPU", "CUDA"], device_name="PPU-ZW810E", top=2)
    finding_ids = {f["id"] for f in report["findings"]}
    assert "eager_launch_cliff" in finding_ids
    assert "non_gemm_glue_hotspots" in finding_ids
    assert "blocking_host_sync_stalls" in finding_ids
    assert report["device_activity"] == "active"
    assert report["summary"]["glue_device_pct"] > 10.0

    # [Regression #11] Truncation metadata
    assert report["truncated"] is True
    assert report["shown_rows"] == 2
    assert len(report["kernels"]) == 2
    assert report["total_unique_kernels"] == 5
    assert report["total_kernel_calls"] == 102

    rendered = format_profile_text(report, top=2)
    assert "truncated from 5 unique" in rendered
    assert "Eager Launch Cliff" in rendered


def test_profiler_window_clamping_and_cpu_only_no_device_activity():
    """
    [Regression #4]
      1. Device kernels extending beyond the target window are clamped so
         device_busy_ms <= wall_span_ms and utilization never exceeds 100%.
      2. CPU-only runs (0 device kernels/memcpy) emit `device_activity="no_device_activity"`,
         do NOT report 100% host-device gap, and do NOT flag CPU `.item()` as GPU sync stalls.
    """
    # 1. Kernel extends well beyond [1000, 2000] wall window
    overflow_events = [
        {"ph": "X", "cat": "user_annotation", "name": "__ppu_opt_profile_target__", "ts": 1000.0, "dur": 1000.0},
        {"ph": "X", "cat": "kernel", "name": "cutlass_gemm_bf16", "ts": 500.0, "dur": 3000.0, "args": {"correlation": 1}},
        {"ph": "X", "cat": "kernel", "name": "cutlass_gemm_bf16", "ts": 2500.0, "dur": 1000.0, "args": {"correlation": 2}},
    ]
    rep_ov = summarize_trace_events(overflow_events, activities=["CPU", "CUDA"], device_name="PPU-ZW810E")
    assert rep_ov["summary"]["wall_span_ms"] == pytest.approx(1.0, abs=1e-4)
    assert rep_ov["summary"]["device_busy_ms"] == pytest.approx(1.0, abs=1e-4)
    assert rep_ov["summary"]["device_utilization_pct"] == 100.0
    assert rep_ov["summary"]["host_device_gap_pct"] == 0.0

    # 2. CPU-only run with repeated .item() and aten::copy_ calls -> zero device kernels
    cpu_only_events = [
        {"ph": "X", "cat": "user_annotation", "name": "__ppu_opt_profile_target__", "ts": 0.0, "dur": 5000.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::item", "ts": 100.0, "dur": 50.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::item", "ts": 200.0, "dur": 50.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::item", "ts": 300.0, "dur": 50.0},
        {"ph": "X", "cat": "cpu_op", "name": "aten::copy_", "ts": 400.0, "dur": 100.0},
    ]
    rep_cpu = summarize_trace_events(cpu_only_events, activities=["CPU"], device_name="cpu")
    assert rep_cpu["device_activity"] == "no_device_activity"
    assert rep_cpu["summary"]["device_activity"] == "no_device_activity"
    assert rep_cpu["summary"]["host_device_gap_pct"] is None
    assert rep_cpu["summary"]["device_utilization_pct"] is None
    assert rep_cpu["findings"] == []
    assert "no_device_activity" in format_profile_text(rep_cpu)


def test_profiler_preserves_target_exit_code(tmp_path: Path):
    """[Regression #6] `ppu-opt profile` preserves the target script's actual exit code (e.g. 17, not 2)."""
    pytest.importorskip("torch")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    exit17_script = tmp_path / "exit17.py"
    exit17_script.write_text("import sys\nprint('exiting 17')\nsys.exit(17)\n", encoding="utf-8")
    out_json = tmp_path / "exit17.json"
    proc = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "profile", "--json-out", str(out_json), "--", str(exit17_script)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 17, f"Expected exit code 17, got {proc.returncode}: {proc.stderr}"
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["target_returncode"] == 17


def test_profiler_max_steps_in_child_process(tmp_path: Path):
    """[Regression #6] `profiler_step()` honors `PPU_OPT_PROFILE_MAX_STEPS` in child processes (`--asys`)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    step_script = tmp_path / "step_loop.py"
    step_script.write_text(
        "from ppu_opt.profiler import profiler_step\n"
        "for i in range(1, 20):\n"
        "    print(f'STEP={i}', flush=True)\n"
        "    profiler_step()\n",
        encoding="utf-8",
    )
    child_env = dict(env)
    child_env["PPU_OPT_PROFILE_MAX_STEPS"] = "3"
    sp = subprocess.run(
        [sys.executable, str(step_script)],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert sp.returncode == 0
    steps_ran = [ln for ln in sp.stdout.splitlines() if ln.startswith("STEP=")]
    assert steps_ran == ["STEP=1", "STEP=2", "STEP=3"]


def test_profiler_asys_missing_and_stats_error_and_timeout(tmp_path: Path):
    """
    [Regression #3]
      1. Missing `asys` binary reports `status="unavailable"` gracefully (exit code 0).
      2. Non-zero `asys stats` exit returns `status="error"` (NEVER `status="ok"` with 0 kernels!).
      3. `asys stats` timeout is caught cleanly and returns `status="error"` (rc=124).
    """
    dummy = tmp_path / "noop.py"
    dummy.write_text("print('hi')\n", encoding="utf-8")

    # 1. Missing binary via API and CLI
    report = profile_with_asys(str(dummy), asys_bin=str(tmp_path / "no_such_asys"))
    assert report["mode"] == "asys"
    assert report["available"] is False
    assert report["status"] == "unavailable"
    assert "UNAVAILABLE" in format_profile_text(report)

    env = os.environ.copy()
    for var in ("LD_LIBRARY_PATH", "PPU_SDK", "CUDA_HOME", "CUDA_PATH"):
        env.pop(var, None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PPU_OPT_ASYS_BIN"] = str(tmp_path / "no_such_asys")
    out_json = tmp_path / "asys_missing.json"
    proc = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "profile", "--asys", "--json-out", str(out_json), "--", str(dummy)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["status"] == "unavailable"

    # 2. Fake `asys` where `profile` creates `.asysrep` but `stats` fails with rc=7
    fake_asys_fail = tmp_path / "fake_asys_stats_fail.sh"
    fake_asys_fail.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"profile\" ]; then\n"
        "  out=\"$3\"\n"
        "  touch \"${out}.asysrep\"\n"
        "  exit 0\n"
        "fi\n"
        "echo 'corrupt asysrep' >&2\n"
        "exit 7\n",
        encoding="utf-8",
    )
    fake_asys_fail.chmod(fake_asys_fail.stat().st_mode | stat.S_IEXEC)
    rep_fail = profile_with_asys(str(dummy), asys_bin=str(fake_asys_fail))
    assert rep_fail["status"] == "error"
    assert rep_fail["returncode"] == 7
    assert "asys stats" in rep_fail["error"]

    # 3. Fake `asys` where `stats` hangs past `stats_timeout`
    fake_asys_timeout = tmp_path / "fake_asys_stats_timeout.sh"
    fake_asys_timeout.write_text(
        "#!/bin/sh\n"
        "if [ \"$1\" = \"profile\" ]; then\n"
        "  out=\"$3\"\n"
        "  touch \"${out}.asysrep\"\n"
        "  exit 0\n"
        "fi\n"
        "sleep 5\n",
        encoding="utf-8",
    )
    fake_asys_timeout.chmod(fake_asys_timeout.stat().st_mode | stat.S_IEXEC)
    rep_to = profile_with_asys(str(dummy), asys_bin=str(fake_asys_timeout), stats_timeout=0.3)
    assert rep_to["status"] == "error"
    assert rep_to["returncode"] == 124
    assert "timed out" in rep_to["error"]


@requires_cuda
def test_profiler_real_silicon_demo_cli(tmp_path: Path):
    """Run `ppu-opt profile` on real PPU-ZW810E against `bench_track6_profile_demo.py`."""
    demo_script = REPO_ROOT / "benchmarks" / "bench_track6_profile_demo.py"
    out_json = tmp_path / "profile_demo.json"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ppu_opt.cli",
            "profile",
            "--top",
            "5",
            "--max-steps",
            "6",
            "--json-out",
            str(out_json),
            "--",
            str(demo_script),
            "--steps",
            "10",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ppu-opt profile failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    report = json.loads(out_json.read_text(encoding="utf-8"))

    assert report["status"] == "ok"
    assert report["mode"] == "torch_profiler"
    assert report["target_returncode"] == 0
    assert report["device_activity"] == "active"
    assert report["max_steps"] == 6
    assert report["shown_rows"] <= 5
    assert report["total_unique_kernels"] >= report["shown_rows"]
    assert report["total_kernel_calls"] > 100
    assert report["summary"]["total_device_kernel_ms"] > 0.0

    finding_ids = {f["id"] for f in report["findings"]}
    assert "eager_launch_cliff" in finding_ids
    assert "non_gemm_glue_hotspots" in finding_ids
    assert "blocking_host_sync_stalls" in finding_ids


@requires_cuda
def test_profiler_real_asys_when_available():
    """If Asight `asys` is installed on this PPU host, prove `--asys` captures clean stats & honors `--max-steps`."""
    asys_bin = find_asys_binary()
    if not asys_bin:
        pytest.skip("asys binary not installed on this host")
    demo_script = REPO_ROOT / "benchmarks" / "bench_track6_profile_demo.py"
    report = profile_with_asys(str(demo_script), script_args=["--mode", "clean", "--steps", "10"], max_steps=2, top=5)
    assert report["status"] == "ok", f"asys profile failed: {report}"
    assert report["available"] is True
    assert report["total_kernel_calls"] > 0
    assert report["shown_rows"] <= 5
    # [Round 2 Polish] Clean GEMM demo must not trigger false glue hotspot warnings under Asight
    assert report["summary"]["glue_device_pct"] < 5.0
    assert report["findings"] == [], f"Unexpected findings on clean workload: {report['findings']}"


# =============================================================================
# 3. `ppu-opt train-audit memory` Tests
# =============================================================================

def test_train_audit_memory_underflow_clamp_math():
    """Verify exact clamping when idle PPU reports free > total (+19.29 MiB quirk)."""
    total_b = 103_079_215_104
    free_b = total_b + 20_230_128
    res = clamp_ppu_mem_info(free_b, total_b)
    assert res["free_gt_total_quirk"] is True
    assert res["clamped_free_bytes"] == total_b
    assert res["used_bytes"] == 0
    assert res["free_minus_total_mib"] == pytest.approx(19.29, abs=0.05)


def test_train_audit_memory_unavailable_and_cgroup_fallback_root(tmp_path: Path):
    """
    [Regression #8]
      1. Missing counters emit 'unavailable', never fake 0.
      2. Exact cgroup subpath reports status='ok', while fallback to controller root
         reports status='fallback_root' (NEVER 'ok'!).
    """
    fake_proc = tmp_path / "proc"
    fake_cg = tmp_path / "cgroup"
    fake_proc.mkdir()
    fake_cg.mkdir()
    snap = collect_memory_snapshot(pid=999999, device=0, proc_root=fake_proc, cgroup_root=fake_cg)
    assert snap["host_ram"]["status"] == "unavailable"
    assert snap["cgroup"]["status"] == "unavailable"
    assert snap["process"]["rss_bytes"] == "unavailable"

    # Exact v2 cgroup match -> status == "ok"
    pid_exact = fake_proc / "1234"
    pid_exact.mkdir()
    (pid_exact / "cgroup").write_text("0::/train.slice\n", encoding="utf-8")
    cg_exact = fake_cg / "train.slice"
    cg_exact.mkdir(parents=True)
    (cg_exact / "memory.current").write_text("104857600\n", encoding="utf-8")
    (cg_exact / "memory.max").write_text("max\n", encoding="utf-8")
    res_exact = collect_cgroup_memory(1234, cgroup_root=fake_cg, proc_root=fake_proc)
    assert res_exact["status"] == "ok"
    assert res_exact["path_resolution"] == "exact"
    assert res_exact["limit_bytes"] == "unlimited"
    assert res_exact["peak_bytes"] == "unavailable"

    # Missing subpath falling back to v1 memory root -> status == "fallback_root" (NEVER "ok"!)
    pid_fb = fake_proc / "5678"
    pid_fb.mkdir()
    (pid_fb / "cgroup").write_text("7:memory:/kubepods/burstable/pod-missing/ctr-1\n", encoding="utf-8")
    cg_v1_root = fake_cg / "memory"
    cg_v1_root.mkdir(parents=True)
    (cg_v1_root / "memory.usage_in_bytes").write_text("209715200\n", encoding="utf-8")
    (cg_v1_root / "memory.limit_in_bytes").write_text("1073741824\n", encoding="utf-8")
    res_fb = collect_cgroup_memory(5678, cgroup_root=fake_cg, proc_root=fake_proc)
    assert res_fb["status"] == "fallback_root"
    assert res_fb["path_resolution"] == "fallback_root"
    assert res_fb["version"] == "v1"
    assert res_fb["current_bytes"] == 209715200


def test_train_audit_memory_cli_on_host():
    """Run `ppu-opt train-audit memory --json` on live host (verifying clamped HBM on 1023)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "train-audit", "memory", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"train-audit memory failed: {proc.stderr}"
    snap = json.loads(proc.stdout)
    assert snap["host_ram"]["status"] == "ok"
    assert snap["cgroup"]["status"] in ("ok", "fallback_root", "unavailable")
    if _has_cuda():
        assert snap["ppu_hbm"]["status"] == "ok"
        assert snap["ppu_hbm"]["used_bytes"] >= 0
        assert snap["ppu_hbm"]["clamped_free_bytes"] <= snap["ppu_hbm"]["total_bytes"]
    assert "ppu-opt train-audit memory" in format_memory_snapshot_text(snap)


# =============================================================================
# 4. `ppu-opt train-audit env` Tests
# =============================================================================

def test_train_audit_env_clean_cpfs_dangling_symlink_and_invalid_concurrency(tmp_path: Path):
    """
    [Regression #7] Verify:
      1. Clean local /tmp config -> ok
      2. CPFS TRITON_CACHE_DIR -> fail
      3. Dangling symlink pointing into CPFS/FUSE mount -> fail!
      4. `expandable_segments:True` -> fail
      5. Invalid concurrency/thread settings (num_workers=-1, prefetch_factor=0,
         OMP_NUM_THREADS=0, non-int) -> fail (NEVER silently coerced to ok!)
      6. High multimodal DataLoader concurrency -> warn
    """
    fake_mounts = (
        "overlay / overlay rw 0 0\n"
        "tmpfs /tmp tmpfs rw 0 0\n"
        "cpfs-endpoint:/vol /mnt/shared fuse.aliyun-alinas-efc rw 0 0\n"
    )
    sdk_root = "/usr/local/PPU_SDK" if Path("/usr/local/PPU_SDK").exists() else "/tmp"

    clean_env = {
        "HOME": "/tmp",
        "USER": "tester",
        "TMPDIR": "/tmp",
        "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
        "TORCH_EXTENSIONS_DIR": "/tmp/torch_extensions",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
        "PPU_SDK": sdk_root,
        "LD_LIBRARY_PATH": f"{sdk_root}/lib:{sdk_root}/CUDA_SDK/lib64",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    rep_clean = audit_env(env=clean_env, mounts_text=fake_mounts, world_size=1, num_workers=0)
    assert rep_clean["overall_status"] == "ok"

    # Direct CPFS cache path -> fail
    cpfs_env = dict(clean_env, TRITON_CACHE_DIR="/mnt/shared/triton_cache")
    rep_cpfs = audit_env(env=cpfs_env, mounts_text=fake_mounts)
    assert {c["name"]: c["status"] for c in rep_cpfs["checks"]}["shared_fs_cache_safety"] == "fail"

    # Dangling symlink inside local tmp_path pointing into non-existent /mnt/shared/dangling_cache -> fail!
    dangling_link = tmp_path / "triton_dangling_link"
    os.symlink("/mnt/shared/nonexistent_triton_cache", dangling_link)
    assert not dangling_link.exists() and dangling_link.is_symlink()
    link_env = dict(clean_env, TRITON_CACHE_DIR=str(dangling_link))
    rep_link = audit_env(env=link_env, mounts_text=fake_mounts)
    chk_link = {c["name"]: c for c in rep_link["checks"]}["shared_fs_cache_safety"]
    assert chk_link["status"] == "fail", f"Dangling symlink to CPFS was missed: {chk_link}"
    assert chk_link["details"]["paths"]["TRITON_CACHE_DIR"]["resolved_path"] == "/mnt/shared/nonexistent_triton_cache"

    # expandable_segments:True -> fail
    exp_env = dict(clean_env, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    rep_exp = audit_env(env=exp_env, mounts_text=fake_mounts)
    assert {c["name"]: c["status"] for c in rep_exp["checks"]}["vmm_rdma_ipc_hazards"] == "fail"

    # Invalid concurrency / thread settings -> fail (NOT silently coerced!)
    rep_bad_nw = audit_env(env=clean_env, mounts_text=fake_mounts, world_size=1, num_workers=-2)
    assert {c["name"]: c["status"] for c in rep_bad_nw["checks"]}["dataloader_concurrency"] == "fail"

    rep_bad_pf = audit_env(env=clean_env, mounts_text=fake_mounts, world_size=1, num_workers=2, prefetch_factor=0)
    assert {c["name"]: c["status"] for c in rep_bad_pf["checks"]}["dataloader_concurrency"] == "fail"

    bad_omp_env = dict(clean_env, OMP_NUM_THREADS="0")
    rep_bad_omp = audit_env(env=bad_omp_env, mounts_text=fake_mounts)
    assert {c["name"]: c["status"] for c in rep_bad_omp["checks"]}["dataloader_concurrency"] == "fail"

    bad_str_env = dict(clean_env, OPENBLAS_NUM_THREADS="notanint")
    rep_bad_str = audit_env(env=bad_str_env, mounts_text=fake_mounts)
    assert {c["name"]: c["status"] for c in rep_bad_str["checks"]}["dataloader_concurrency"] == "fail"

    # High multimodal DataLoader concurrency amplification -> warn
    amp_env = dict(clean_env)
    amp_env.pop("OMP_NUM_THREADS", None)
    amp_env.pop("OPENBLAS_NUM_THREADS", None)
    rep_amp = audit_env(env=amp_env, mounts_text=fake_mounts, world_size=8, num_workers=8, prefetch_factor=4, cpu_count=32)
    assert {c["name"]: c["status"] for c in rep_amp["checks"]}["dataloader_concurrency"] == "warn"
    assert "WARN" in format_env_audit_text(rep_amp)


# =============================================================================
# 5. `ppu-opt train-audit timing` Tests
# =============================================================================

def test_train_audit_timing_flat_straggler_dedup_null_step_and_incomplete_steps(tmp_path: Path):
    """
    [Regression #2] Verify:
      1. Exact rank_max percentiles & rank 5 straggler attribution
      2. Null/invalid step IDs are dropped cleanly (never TypeError on sort)
      3. Duplicate (step, rank) rows are deduplicated (slowest_step_pct <= 100%)
      4. Partial-rank steps are counted in `incomplete_step_count` and excluded from `rank_max`
    """
    jsonl_path = tmp_path / "flat_timing.jsonl"
    lines: List[str] = []

    # Inject invalid/null step rows (must not crash sorting!)
    lines.append(json.dumps({"step": None, "rank": 0, "step_ms": 9999.0}))
    lines.append(json.dumps({"step": "bad_step", "rank": 1, "step_ms": 9999.0}))

    expected_step_max: List[float] = []
    for step in range(22):  # 0..1 warmup, 2..21 complete (20 steps)
        step_vals = []
        for rank in range(8):
            host = f"node-{rank // 4 + 1}"
            if step < 2:
                data_ms, fwd_ms, bwd_ms, opt_ms = 500.0, 200.0, 400.0, 100.0
            else:
                idx = step - 2
                base_data = 10.0 + (idx % 3)
                data_ms = base_data + ((120.0 if idx == 19 else 35.0) if rank == 5 else 0.5 * rank)
                fwd_ms, bwd_ms, opt_ms = 40.0, 80.0, 15.0
            step_ms = data_ms + fwd_ms + bwd_ms + opt_ms
            step_vals.append(step_ms)
            rec = {
                "step": step,
                "rank": rank,
                "host": host,
                "data_ms": data_ms,
                "forward_ms": fwd_ms,
                "backward_ms": bwd_ms,
                "optimizer_ms": opt_ms,
                "step_ms": step_ms,
            }
            lines.append(json.dumps(rec))
            # Inject duplicate (step, rank) rows for step=5, rank=5!
            if step == 5 and rank == 5:
                lines.append(json.dumps(rec))
        if step >= 2:
            expected_step_max.append(max(step_vals))

    # Inject a partial-rank step (step 22 missing ranks 4..7!) -> must be excluded from rank_max
    for rank in range(4):
        lines.append(json.dumps({"step": 22, "rank": rank, "host": "node-1", "data_ms": 1.0, "step_ms": 1.0}))

    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "train-audit", "timing", str(jsonl_path), "--warmup", "2", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"timing CLI failed: {proc.stderr}"
    rep = json.loads(proc.stdout)

    assert rep["invalid_step_records"] == 2
    assert rep["duplicate_step_rank_records"] == 1
    assert rep["incomplete_step_count"] == 1
    assert rep["incomplete_steps"] == [22]
    assert rep["evaluated_steps"] == 20
    assert rep["unique_ranks"] == 8

    ordered = sorted(expected_step_max)
    step_stat = rep["metrics"]["step_ms"]
    assert step_stat["count"] == 20
    assert step_stat["mean"] == pytest.approx(statistics.fmean(ordered), abs=1e-3)
    assert step_stat["max"] == pytest.approx(ordered[-1], abs=1e-3)
    exp_p50 = (ordered[9] + ordered[10]) / 2.0
    exp_p90 = ordered[17] + 0.1 * (ordered[18] - ordered[17])
    exp_p99 = ordered[18] + 0.81 * (ordered[19] - ordered[18])
    assert step_stat["p50"] == pytest.approx(exp_p50, abs=1e-3)
    assert step_stat["p90"] == pytest.approx(exp_p90, abs=1e-3)
    assert step_stat["p99"] == pytest.approx(exp_p99, abs=1e-3)

    primary = rep["primary_straggler"]
    assert primary["rank"] == 5
    assert primary["host"] == "node-2"
    assert primary["slowest_steps"] == 20
    assert primary["slowest_step_pct"] == 100.0  # NEVER > 100% despite duplicate row!
    assert "rank=5" in format_timing_audit_text(rep)


    # [Round 2 P1 #2] Per-metric partial-rank completeness:
    # Step 1 has both rank rows, but rank 1 has `step_ms: null`; step 2 has valid values for both ranks.
    # Step 1 MUST be excluded from `step_ms` stats so p50/max/mean reflect only complete step 2 (20.0 ms)!
    partial_metric_records = [
        {"step": 1, "rank": 0, "host": "node-1", "step_ms": 11.0, "fwd_ms": 5.0},
        {"step": 1, "rank": 1, "host": "node-2", "step_ms": None, "fwd_ms": 7.0},
        {"step": 2, "rank": 0, "host": "node-1", "step_ms": 15.0, "fwd_ms": 6.0},
        {"step": 2, "rank": 1, "host": "node-2", "step_ms": 20.0, "fwd_ms": 8.0},
    ]
    rep_pm = audit_timing_records(partial_metric_records, warmup=0)
    assert rep_pm["evaluated_steps"] == 1
    assert rep_pm["incomplete_step_count"] == 1
    assert rep_pm["incomplete_steps"] == [1]
    assert rep_pm["metrics"]["step_ms"]["count"] == 1
    assert rep_pm["metrics"]["step_ms"]["p50"] == pytest.approx(20.0, abs=1e-4)
    assert rep_pm["metrics"]["step_ms"]["max"] == pytest.approx(20.0, abs=1e-4)
    assert rep_pm["metrics"]["step_ms"]["incomplete_step_count"] == 1
    # Meanwhile fwd_ms had valid values from BOTH ranks on both steps!
    assert rep_pm["metrics"]["fwd_ms"]["count"] == 2
    assert rep_pm["metrics"]["fwd_ms"]["max"] == pytest.approx(8.0, abs=1e-4)
    assert rep_pm["primary_straggler"]["rank"] == 1
    assert rep_pm["primary_straggler"]["slowest_steps"] == 1
    assert rep_pm["primary_straggler"]["slowest_step_pct"] == 100.0

    # [Round 3 P1 #2] Out-of-range rank (rank=2 or rank=-1) MUST NOT mask a missing/null expected rank (rank=1)
    # when world_size=2!
    oor_records = [
        {"step": 1, "rank": 0, "world_size": 2, "step_ms": 11.0},
        {"step": 1, "rank": 1, "world_size": 2, "step_ms": None},
        {"step": 1, "rank": 2, "world_size": 2, "step_ms": 99.0},
        {"step": 1, "rank": -1, "world_size": 2, "step_ms": 88.0},
        {"step": 2, "rank": 0, "world_size": 2, "step_ms": 15.0},
        {"step": 2, "rank": 1, "world_size": 2, "step_ms": 20.0},
    ]
    rep_oor = audit_timing_records(oor_records, warmup=0)
    assert rep_oor["out_of_range_rank_records"] == 2
    assert rep_oor["out_of_range_ranks"] == [-1, 2]
    assert rep_oor["evaluated_steps"] == 1
    assert rep_oor["incomplete_step_count"] == 1
    assert rep_oor["incomplete_steps"] == [1]
    assert rep_oor["metrics"]["step_ms"]["count"] == 1
    assert rep_oor["metrics"]["step_ms"]["p50"] == pytest.approx(20.0, abs=1e-4)
    assert rep_oor["metrics"]["step_ms"]["max"] == pytest.approx(20.0, abs=1e-4)

    # [Round 4 P1 #1a] Single-rank (world_size=1): a rankless/None-rank row MUST NOT fill in
    # for rank 0 when rank 0 has step_ms=null!
    single_rank_records = [
        {"step": 1, "rank": 0, "world_size": 1, "step_ms": None},
        {"step": 1, "world_size": 1, "step_ms": 110.0},
        {"step": 1, "rank": None, "world_size": 1, "step_ms": 120.0},
        {"step": 2, "rank": 0, "world_size": 1, "step_ms": 25.0},
    ]
    rep_sr = audit_timing_records(single_rank_records, warmup=0)
    assert rep_sr["invalid_rank_records"] == 2
    assert rep_sr["evaluated_steps"] == 1
    assert rep_sr["incomplete_step_count"] == 1
    assert rep_sr["incomplete_steps"] == [1]
    assert rep_sr["metrics"]["step_ms"]["count"] == 1
    assert rep_sr["metrics"]["step_ms"]["p50"] == pytest.approx(25.0, abs=1e-4)

    # [Round 4 P1 #1b] Genuinely unranked single-stream timing: duplicate step rows with one null
    # still mark that step incomplete!
    unranked_records = [
        {"step": 1, "step_ms": 110.0},
        {"step": 1, "step_ms": None},
        {"step": 2, "step_ms": 30.0},
    ]
    rep_ur = audit_timing_records(unranked_records, warmup=0)
    assert rep_ur["evaluated_steps"] == 1
    assert rep_ur["incomplete_step_count"] == 1
    assert rep_ur["incomplete_steps"] == [1]
    assert rep_ur["metrics"]["step_ms"]["p50"] == pytest.approx(30.0, abs=1e-4)

    # [Round 4 P1 #2] Row-level world_size self-consistency & cross-row world_size conflict:
    # A row with rank=2, world_size=2 is self-contradictory and MUST NOT fill rank 2 for world_size=3;
    # and rows declaring a conflicting world_size=2 MUST NOT fill steps for world_size=3!
    ws_conflict_records = [
        {"step": 1, "rank": 0, "world_size": 3, "step_ms": 10.0},
        {"step": 1, "rank": 1, "world_size": 3, "step_ms": 12.0},
        {"step": 1, "rank": 2, "world_size": 2, "step_ms": 110.0},  # self-contradictory (rank >= row_ws)
        {"step": 2, "rank": 0, "world_size": 3, "step_ms": 14.0},
        {"step": 2, "rank": 1, "world_size": 2, "step_ms": 99.0},   # conflicting world_size
        {"step": 2, "rank": 2, "world_size": 3, "step_ms": 16.0},
        {"step": 3, "rank": 0, "world_size": 3, "step_ms": 18.0},
        {"step": 3, "rank": 1, "world_size": 3, "step_ms": 22.0},
        {"step": 3, "rank": 2, "world_size": 3, "step_ms": 25.0},
    ]
    rep_wsc = audit_timing_records(ws_conflict_records, warmup=0)
    assert rep_wsc["world_size_conflict"] is True
    assert rep_wsc["declared_world_sizes"] == [2, 3]
    assert rep_wsc["out_of_range_rank_records"] == 1
    assert rep_wsc["conflicting_world_size_records"] == 1
    assert rep_wsc["evaluated_steps"] == 1
    assert rep_wsc["incomplete_step_count"] == 2
    assert rep_wsc["incomplete_steps"] == [1, 2]
    assert rep_wsc["metrics"]["step_ms"]["count"] == 1
    assert rep_wsc["metrics"]["step_ms"]["p50"] == pytest.approx(25.0, abs=1e-4)

    # [Round 5 P1 #1] Structurally invalid rows (rankless, null-step, out-of-range rank) carrying
    # world_size=2 MUST NOT poison expected_world_size for a valid world_size=1 log (p50 = 25 ms)!
    poison_records = [
        {"step": 1, "rank": 0, "world_size": 1, "step_ms": 25.0},
        {"step": 2, "rank": 0, "world_size": 1, "step_ms": 25.0},
        {"step": 1, "world_size": 2, "step_ms": 99.0},               # rankless invalid row
        {"step": None, "rank": 0, "world_size": 2, "step_ms": 99.0}, # null-step invalid row
        {"step": 1, "rank": 5, "world_size": 2, "step_ms": 99.0},    # out-of-range rank >= row_ws
    ]
    rep_poison = audit_timing_records(poison_records, warmup=0)
    assert rep_poison["expected_ranks_per_step"] == 1
    assert rep_poison["world_size_conflict"] is False
    assert rep_poison["declared_world_sizes"] == [1]
    assert rep_poison["invalid_rank_records"] == 1
    assert rep_poison["invalid_step_records"] == 1
    assert rep_poison["out_of_range_rank_records"] == 1
    assert rep_poison["evaluated_steps"] == 2
    assert rep_poison["metrics"]["step_ms"]["p50"] == pytest.approx(25.0, abs=1e-4)


def test_train_audit_timing_nested_dedup_and_full_dotted_keys(tmp_path: Path):
    """
    [Regression #9] Verify nested timing JSONL:
      1. Deduplicates repeated step rows (`duplicate_step_records`) and drops null steps
      2. Keys metrics by full dotted path so identical leaf names under different
         subtrees/roots are NEVER pooled together!
    """
    jsonl_path = tmp_path / "nested_multiroot.jsonl"
    records = [
        {"step": None, "train": {"rank_max": {"step_ms": 9999.0}}},
        {"step": 0, "train": {"rank_max": {"step_ms": 500.0}}, "eval": {"rank_max": {"step_ms": 50.0}}},
        # Duplicate step 1 (old value 999 should be replaced by 100)
        {"step": 1, "train": {"rank_max": {"step_ms": 999.0}}, "eval": {"rank_max": {"step_ms": 99.0}}},
        {"step": 1, "train": {"rank_max": {"step_ms": 100.0}}, "eval": {"rank_max": {"step_ms": 10.0}}},
        {"step": 2, "train": {"rank_max": {"step_ms": 200.0}}, "eval": {"rank_max": {"step_ms": 20.0}}},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    rep = audit_timing([jsonl_path], roots=["train.rank_max", "eval.rank_max"], warmup=1)
    assert rep["invalid_step_records"] == 1
    assert rep["duplicate_step_records"] == 1
    assert rep["evaluated_steps"] == 2
    # Must NOT pool into a single "step_ms" key!
    assert "step_ms" not in rep["metrics"]
    assert rep["metrics"]["train.rank_max.step_ms"]["mean"] == pytest.approx(150.0, abs=1e-3)
    assert rep["metrics"]["eval.rank_max.step_ms"]["mean"] == pytest.approx(15.0, abs=1e-3)


# =============================================================================
# 6. `ppu-opt train-audit checkpoint` Tests
# =============================================================================

def _make_base_checkpoint(ckpt_dir: Path, world_size: int = 4) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for r in range(world_size):
        fname = f"model_rank_{r:02d}.safetensors"
        (ckpt_dir / fname).write_bytes(b"WEIGHT_BYTES_NONEMPTY" * 4)
        files.append(fname)
    manifest = {
        "step": 1000,
        "world_size": world_size,
        "complete": True,
        "status": "committed",
        "files": files,
    }
    (ckpt_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_train_audit_checkpoint_all_verdicts_and_security_regressions(tmp_path: Path):
    """
    [Regression #1] Test all 3 verdicts PLUS:
      - Manifest-only directory with 0 shard files -> INCOMPLETE_REJECTED (NEVER STRICT_RESUME_READY!)
      - Symlink escaping `ckpt_dir` -> INCOMPLETE_REJECTED!
      - Manifest `world_size=4` vs CLI `--world-size 2` mismatch -> INCOMPLETE_REJECTED!
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)

    # 1. STRICT_RESUME_READY
    strict_dir = tmp_path / "ckpt_strict"
    _make_base_checkpoint(strict_dir, world_size=4)
    for r in range(4):
        (strict_dir / f"rng_state_rank_{r:02d}.pt").write_bytes(b"RNG_STATE")
        (strict_dir / f"optimizer_rank_{r:02d}.pt").write_bytes(b"OPTIM_STATE")
    (strict_dir / "sampler_exposure_state.json").write_text(json.dumps({"seen_samples": 64000}), encoding="utf-8")
    assert audit_checkpoint(strict_dir)["verdict"] == VERDICT_STRICT_RESUME
    assert "STRICT_RESUME_READY" in format_checkpoint_audit_text(audit_checkpoint(strict_dir))

    # 2. WEIGHTS_ONLY_CONTINUATION
    weights_dir = tmp_path / "ckpt_weights_only"
    _make_base_checkpoint(weights_dir, world_size=4)
    assert audit_checkpoint(weights_dir)["verdict"] == VERDICT_WEIGHTS_ONLY

    # 3a. [Regression #1] Manifest-only directory with 0 real shard files -> INCOMPLETE_REJECTED!
    manifest_only = tmp_path / "ckpt_manifest_only"
    manifest_only.mkdir()
    (manifest_only / "manifest.json").write_text(
        json.dumps(
            {
                "step": 1000,
                "world_size": 1,
                "complete": True,
                "has_rng_state": True,
                "has_sampler_state": True,
            }
        ),
        encoding="utf-8",
    )
    rep_mo = audit_checkpoint(manifest_only)
    assert rep_mo["verdict"] == VERDICT_INCOMPLETE
    assert rep_mo["verified_weight_files_count"] == 0

    # 3b. [Regression #1] Symlink escaping ckpt_dir -> INCOMPLETE_REJECTED!
    outside_file = tmp_path / "outside_secret.safetensors"
    outside_file.write_bytes(b"OUTSIDE_PAYLOAD")
    escape_dir = tmp_path / "ckpt_symlink_escape"
    _make_base_checkpoint(escape_dir, world_size=2)
    (escape_dir / "model_rank_01.safetensors").unlink()
    os.symlink(outside_file, escape_dir / "model_rank_01.safetensors")
    rep_esc = audit_checkpoint(escape_dir)
    assert rep_esc["verdict"] == VERDICT_INCOMPLETE
    assert len(rep_esc["escaped_symlinks"]) >= 1

    # 3c. [Regression #1] Smaller CLI `--world-size 2` cannot hide missing shards when manifest declares 4!
    mismatch_dir = tmp_path / "ckpt_ws_mismatch"
    _make_base_checkpoint(mismatch_dir, world_size=4)
    (mismatch_dir / "model_rank_02.safetensors").unlink()
    (mismatch_dir / "model_rank_03.safetensors").unlink()
    proc_mm = subprocess.run(
        [sys.executable, "-m", "ppu_opt.cli", "train-audit", "checkpoint", str(mismatch_dir), "--world-size", "2", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_mm.returncode == 2
    rep_mm = json.loads(proc_mm.stdout)
    assert rep_mm["verdict"] == VERDICT_INCOMPLETE
    assert any("mismatch" in r.lower() for r in rep_mm["reasons"])
    assert 2 in rep_mm["missing_weight_ranks"] and 3 in rep_mm["missing_weight_ranks"]

    # 3d. Temp artifact & zero-byte shard -> INCOMPLETE_REJECTED
    tmp_art_dir = tmp_path / "ckpt_temp"
    _make_base_checkpoint(tmp_art_dir, world_size=2)
    (tmp_art_dir / "model_rank_01.safetensors.tmp").write_bytes(b"PARTIAL")
    assert audit_checkpoint(tmp_art_dir)["verdict"] == VERDICT_INCOMPLETE

    zero_dir = tmp_path / "ckpt_zero"
    _make_base_checkpoint(zero_dir, world_size=2)
    (zero_dir / "model_rank_01.safetensors").write_bytes(b"")
    assert audit_checkpoint(zero_dir)["verdict"] == VERDICT_INCOMPLETE


    # 3e. [Round 2 P1 #1a] In-directory symlink pointing to the manifest itself CANNOT forge a shard!
    alias_manifest_dir = tmp_path / "ckpt_alias_manifest"
    alias_manifest_dir.mkdir()
    (alias_manifest_dir / "checkpoint_manifest.json").write_text(
        json.dumps(
            {
                "step": 1000,
                "world_size": 1,
                "complete": True,
                "has_rng_state": True,
                "has_sampler_state": True,
            }
        ),
        encoding="utf-8",
    )
    os.symlink("checkpoint_manifest.json", alias_manifest_dir / "model_rank0.pt")
    rep_alias = audit_checkpoint(alias_manifest_dir)
    assert rep_alias["verdict"] == VERDICT_INCOMPLETE
    assert rep_alias["verified_weight_files_count"] == 0
    assert any("aliases manifest" in r.lower() for r in rep_alias["reasons"])

    # 3f. [Round 2 P1 #1b] Duplicate shard symlink pointing to another shard CANNOT forge distinct shards!
    dup_shard_dir = tmp_path / "ckpt_dup_shard"
    dup_shard_dir.mkdir()
    (dup_shard_dir / "manifest.json").write_text(
        json.dumps({"step": 1000, "world_size": 2, "complete": True}),
        encoding="utf-8",
    )
    (dup_shard_dir / "model_rank_00.safetensors").write_bytes(b"REAL_RANK0_PAYLOAD")
    os.symlink("model_rank_00.safetensors", dup_shard_dir / "model_rank_01.safetensors")
    rep_dup = audit_checkpoint(dup_shard_dir)
    assert rep_dup["verdict"] == VERDICT_INCOMPLETE
    assert rep_dup["verified_weight_files_count"] == 1
    assert any("duplicate weight shard alias" in r.lower() for r in rep_dup["reasons"])

    # 3g. [Round 2 P1 #1c] Stringified manifest `"world_size": "2"` parsed strictly (blocks --expected-world-size 1)
    #     AND unparseable manifest `"world_size": "two"` fails closed!
    str_ws_dir = tmp_path / "ckpt_str_world_size"
    str_ws_dir.mkdir()
    (str_ws_dir / "model_rank_00.safetensors").write_bytes(b"RANK0_WEIGHTS")
    (str_ws_dir / "rng_state_rank_00.pt").write_bytes(b"RNG0")
    (str_ws_dir / "sampler_state.json").write_text(json.dumps({"seen": 10}), encoding="utf-8")
    (str_ws_dir / "manifest.json").write_text(
        json.dumps({"step": 1000, "world_size": "2", "complete": True}),
        encoding="utf-8",
    )
    rep_str_ws = audit_checkpoint(str_ws_dir, expected_world_size=1)
    assert rep_str_ws["verdict"] == VERDICT_INCOMPLETE
    assert rep_str_ws["manifest_world_size"] == 2
    assert any("mismatch" in r.lower() for r in rep_str_ws["reasons"])
    assert 1 in rep_str_ws["missing_weight_ranks"]

    bad_ws_dir = tmp_path / "ckpt_bad_world_size"
    bad_ws_dir.mkdir()
    (bad_ws_dir / "model_rank_00.safetensors").write_bytes(b"RANK0_WEIGHTS")
    (bad_ws_dir / "manifest.json").write_text(
        json.dumps({"step": 1000, "world_size": "two", "complete": True}),
        encoding="utf-8",
    )
    rep_bad_ws = audit_checkpoint(bad_ws_dir, expected_world_size=1)
    assert rep_bad_ws["verdict"] == VERDICT_INCOMPLETE
    assert rep_bad_ws["manifest_valid"] is False

    # 3h. [Round 3 P1 #1] Explicit `"world_size": null` in manifest MUST fail closed (INCOMPLETE_REJECTED)!
    null_ws_dir = tmp_path / "ckpt_null_world_size"
    null_ws_dir.mkdir()
    (null_ws_dir / "model_rank_00.safetensors").write_bytes(b"RANK0_WEIGHTS")
    (null_ws_dir / "rng_state_rank_00.pt").write_bytes(b"RNG0")
    (null_ws_dir / "sampler_state.json").write_text(json.dumps({"seen": 10}), encoding="utf-8")
    (null_ws_dir / "manifest.json").write_text(
        json.dumps({"step": 1000, "world_size": None, "complete": True}),
        encoding="utf-8",
    )
    rep_null_ws = audit_checkpoint(null_ws_dir, expected_world_size=1)
    assert rep_null_ws["verdict"] == VERDICT_INCOMPLETE
    assert rep_null_ws["manifest_valid"] is False
    assert any("null" in r.lower() for r in rep_null_ws["reasons"])


# =============================================================================
# 7. Purely Generic Open-Source Hygiene Scan (ZERO internal fragments!)
# =============================================================================

def test_opensource_hygiene_no_hardcoded_ips_homes_or_credentials():
    """
    [Regression #5] Scan ALL Track 6 files (including this test file itself!)
    using purely generic hygiene regexes — zero internal fragments anywhere.
    """
    ipv4_re = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
    generic_patterns = [
        ("hardcoded_user_home", re.compile(r"(?:/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)")),
        ("private_mount_path", re.compile(r"/mnt/(?:cpfs/|workspace\b)")),
        ("cloud_access_key", re.compile(r"\b(?:LTAI|AKIA)[A-Za-z0-9]{12,}\b")),
        ("api_secret_token", re.compile(r"\b(?:sk-|ghp_|xox[baprs]-)[A-Za-z0-9-]{12,}\b")),
    ]

    scan_paths = sorted((REPO_ROOT / "ppu_opt").rglob("*.py")) + [
        REPO_ROOT / "benchmarks" / "bench_track6_profile_demo.py",
        REPO_ROOT / "tests" / "test_track6_profile_audit.py",
    ]
    results_file = REPO_ROOT / "results" / "track6_profile_audit.json"
    if results_file.exists():
        scan_paths.append(results_file)

    violations: List[str] = []
    for path in scan_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        rel = path.relative_to(REPO_ROOT)

        # Check for non-loopback hardcoded IPv4 addresses
        for m in ipv4_re.finditer(text):
            ip = m.group(1)
            octets = [int(p) for p in ip.split(".")]
            if any(o > 255 for o in octets):
                continue
            if ip in ("127.0.0.1", "0.0.0.0"):
                continue
            violations.append(f"{rel}: hardcoded IPv4 address {ip!r}")

        for label, rx in generic_patterns:
            m = rx.search(text)
            if m:
                violations.append(f"{rel}: matched {label} ({m.group(0)!r})")

    assert not violations, "Open-source hygiene violations found:\n" + "\n".join(violations)
