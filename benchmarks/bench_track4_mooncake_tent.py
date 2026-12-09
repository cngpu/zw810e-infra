#!/usr/bin/env python3
"""Track 4 loopback benchmark for TENT BarexTransport on PPU-ZW810E + vsolar_0.

Measures real GPU-Direct RDMA (VRAM-to-VRAM) and Pinned Host RAM (DRAM-to-DRAM)
WriteBatch & ReadBatch latency (us) and bandwidth (GB/s & Gbps) across
4 KiB, 64 KiB, 1 MiB, 4 MiB, 16 MiB, 64 MiB, and 128 MiB (auto 2x64 MiB MR chunks).

NOTE: All measurements here are single-node vsolar_0 loopback numbers; 2-node
cross-node PAI-DLC measurements are explicitly marked as pending coordinator run.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from integrations.mooncake_tent_ppu import (
    DEFAULT_MAX_VRAM_MR_CHUNK_BYTES,
    OP_READ,
    OP_WRITE,
    TentBarexBridge,
    get_primary_ipv4,
)

BENCH_SIZES = [
    4 * 1024,
    64 * 1024,
    1 * 1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
    64 * 1024 * 1024,
    128 * 1024 * 1024,
]


def _label(n: int) -> str:
    if n >= 1024**2 and n % 1024**2 == 0:
        return f"{n // 1024**2}MiB"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}KiB"
    return f"{n}B"


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _bench_domain(
    eng: TentBarexBridge,
    is_gpu: bool,
    sizes: List[int],
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    max_sz = max(sizes)
    if is_gpu:
        src = torch.empty(max_sz, dtype=torch.uint8, device="cuda")
        g = torch.Generator(device="cuda").manual_seed(2026)
        src.random_(0, 256, generator=g)
        dst = torch.zeros(max_sz, dtype=torch.uint8, device="cuda")
        rd = torch.zeros(max_sz, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
    else:
        g = torch.Generator().manual_seed(2026)
        src = torch.randint(0, 256, (max_sz,), dtype=torch.uint8, generator=g).pin_memory()
        dst = torch.zeros(max_sz, dtype=torch.uint8, pin_memory=True)
        rd = torch.zeros(max_sz, dtype=torch.uint8, pin_memory=True)

    h_src = eng.register_tensor(src)
    h_dst = eng.register_tensor(dst)
    h_rd = eng.register_tensor(rd)
    eng.register_remote_meta(1, h_dst.to_remote_meta())

    write_rows: List[Dict[str, Any]] = []
    read_rows: List[Dict[str, Any]] = []

    try:
        for sz in sizes:
            # Verify 0-byte-mismatch before timing
            dst[:sz].zero_()
            rd[:sz].zero_()
            if is_gpu:
                torch.cuda.synchronize()

            w_spans, w_bytes = eng.transfer_sync(
                1, OP_WRITE, h_src.base_addr, h_dst.base_addr, sz
            )
            if is_gpu:
                torch.cuda.synchronize()
                w_diff = int((src[:sz] != dst[:sz]).sum().item())
            else:
                w_diff = 0 if torch.equal(src[:sz], dst[:sz]) else -1
            assert w_bytes == sz and w_diff == 0

            r_spans, r_bytes = eng.transfer_sync(
                1, OP_READ, h_rd.base_addr, h_dst.base_addr, sz
            )
            if is_gpu:
                torch.cuda.synchronize()
                r_diff = int((src[:sz] != rd[:sz]).sum().item())
            else:
                r_diff = 0 if torch.equal(src[:sz], rd[:sz]) else -1
            assert r_bytes == sz and r_diff == 0

            # Adaptive iterations: more iterations for small payloads, fewer for 64-128 MiB
            n_iters = iters if sz <= 16 * 1024 * 1024 else max(10, iters // 2)

            for op_name, opcode, loc_addr, rows, diff_val in [
                ("WriteBatch", OP_WRITE, h_src.base_addr, write_rows, w_diff),
                ("ReadBatch", OP_READ, h_rd.base_addr, read_rows, r_diff),
            ]:
                for _ in range(warmup):
                    eng.transfer_sync(1, opcode, loc_addr, h_dst.base_addr, sz)
                lats: List[float] = []
                spans_seen = 0
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    sp, xb = eng.transfer_sync(1, opcode, loc_addr, h_dst.base_addr, sz)
                    t1 = time.perf_counter()
                    assert xb == sz
                    spans_seen = sp
                    lats.append((t1 - t0) * 1e6)
                p50 = _pct(lats, 50.0)
                p95 = _pct(lats, 95.0)
                mean = sum(lats) / len(lats)
                mn = min(lats)
                bw_gbs = (sz / (p50 * 1e-6)) / 1e9 if p50 > 0 else 0.0
                rows.append(
                    {
                        "op": op_name,
                        "size_bytes": sz,
                        "size_label": _label(sz),
                        "mr_spans": spans_seen,
                        "iters": n_iters,
                        "diff_bytes": diff_val,
                        "p50_us": round(p50, 3),
                        "p95_us": round(p95, 3),
                        "mean_us": round(mean, 3),
                        "min_us": round(mn, 3),
                        "bw_GB_s": round(bw_gbs, 3),
                        "bw_Gbps": round(bw_gbs * 8.0, 3),
                    }
                )
    finally:
        eng.unregister_remote_buffer(1, h_dst.buf_id)
        eng.unregister_buffer(h_rd.buf_id)
        eng.unregister_buffer(h_dst.buf_id)
        eng.unregister_buffer(h_src.buf_id)

    return {
        "memory_domain": "vram_gpu_direct" if is_gpu else "pinned_host_dram",
        "chunks_for_max_size": len(h_src.chunks),
        "write_batch": write_rows,
        "read_batch": read_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4: TENT BarexTransport loopback benchmark on PPU-ZW810E + vsolar_0"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(REPO_ROOT / "results" / "track4_mooncake_tent.json"),
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--channels", type=int, default=1)
    args = parser.parse_args()

    os.environ.setdefault("ACCL_LOG_LEVEL", "WARN")
    ip = get_primary_ipv4()

    with TentBarexBridge() as eng:
        dev_name = eng.device_name
        listen_port = eng.listen_port
        eng.connect_peer(1, ip, listen_port, num_channels=args.channels)

        # Prove raw 128 MiB VRAM MR cap empirically in the recorded JSON
        probe_t = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        raw_rc, raw_msg = eng.raw_reg_probe(
            probe_t.data_ptr(), probe_t.numel(), is_gpu=True
        )
        del probe_t
        torch.cuda.empty_cache()

        vram_res = _bench_domain(
            eng, is_gpu=True, sizes=BENCH_SIZES, warmup=args.warmup, iters=args.iters
        )
        host_res = _bench_domain(
            eng, is_gpu=False, sizes=BENCH_SIZES, warmup=args.warmup, iters=args.iters
        )

    payload = {
        "track": "track4_mooncake_tent",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "measurement_scope": "single_node_loopback_vsolar_0",
        "cross_node_2node_dlc_status": "pending_coordinator_dlc_run",
        "upstream_mooncake_pinned_sha": "adde1b8a6aea3c4b2a230d373b9942d26a61e799",
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "rdma_device": dev_name,
            "rdma_transport": "SolarRDMA (vsolar_0, 12X x 50 Gbps = 600 Gbps)",
            "accl_barex_version": "1.5.2",
            "peermem_module": "alixpu_peermem",
            "bind_ip": ip,
            "listen_port": listen_port,
            "channels": args.channels,
        },
        "hardware_invariants": {
            "max_vram_mr_chunk_bytes": DEFAULT_MAX_VRAM_MR_CHUNK_BYTES,
            "raw_128MiB_vram_reg_user_mr_rc": raw_rc,
            "raw_128MiB_vram_reg_user_mr_msg": raw_msg,
            "chunked_128MiB_vram_chunks": vram_res["chunks_for_max_size"],
            "vmm_expandable_segments_guard": "fail_closed_via_cuMemRetainAllocationHandle_and_BAREX_ERR_MR",
        },
        "loopback_benchmarks": {
            "vram_to_vram": vram_res,
            "host_to_host": host_res,
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Saved Track 4 loopback benchmark to {out_path}")
    print("\n=== VRAM-to-VRAM Loopback (PPU-ZW810E + vsolar_0) ===")
    print(f"{'Size':>8} | {'Spans':>5} | {'Write p50 (us)':>14} | {'Write GB/s':>10} | {'Read p50 (us)':>13} | {'Read GB/s':>9}")
    for w, r in zip(vram_res["write_batch"], vram_res["read_batch"]):
        print(
            f"{w['size_label']:>8} | {w['mr_spans']:>5} | {w['p50_us']:>14.2f} | {w['bw_GB_s']:>10.3f} | "
            f"{r['p50_us']:>13.2f} | {r['bw_GB_s']:>9.3f}"
        )
    print("\n=== Pinned Host-to-Host Loopback (vsolar_0) ===")
    print(f"{'Size':>8} | {'Spans':>5} | {'Write p50 (us)':>14} | {'Write GB/s':>10} | {'Read p50 (us)':>13} | {'Read GB/s':>9}")
    for w, r in zip(host_res["write_batch"], host_res["read_batch"]):
        print(
            f"{w['size_label']:>8} | {w['mr_spans']:>5} | {w['p50_us']:>14.2f} | {w['bw_GB_s']:>10.3f} | "
            f"{r['p50_us']:>13.2f} | {r['bw_GB_s']:>9.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
