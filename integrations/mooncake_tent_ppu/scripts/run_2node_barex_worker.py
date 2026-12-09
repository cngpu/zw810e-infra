#!/usr/bin/env python3
"""2-node (PAI-DLC PyTorchJob) & local loopback Barex SolarRDMA worker.

Environment variables (standard PAI-DLC PyTorchJob):
  - MASTER_ADDR: Rank 0 reachable IP/hostname
  - MASTER_PORT: Control TCP port for metadata/barrier exchange (default: 29500)
  - RANK:        Global rank (0 = listener/target, 1 = connector/initiator)
  - WORLD_SIZE:  World size (2 for cross-node, or use --loopback for single-node)

Safety: This script NEVER submits DLC jobs; it only executes the worker role
on the node(s) where it is launched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only hosts without torch
    torch = None  # type: ignore[assignment]

from integrations.mooncake_tent_ppu import (
    OP_READ,
    OP_WRITE,
    TentBarexBridge,
    get_primary_ipv4,
)

DEFAULT_SIZES = [
    4 * 1024,
    64 * 1024,
    1 * 1024 * 1024,
    4 * 1024 * 1024,
    16 * 1024 * 1024,
    64 * 1024 * 1024,
    128 * 1024 * 1024,
]


def _parse_sizes(spec: str) -> List[int]:
    out: List[int] = []
    for tok in spec.split(","):
        s = tok.strip().lower()
        if not s:
            continue
        if s.endswith("gib"):
            out.append(int(s[:-3]) * 1024**3)
        elif s.endswith("mib"):
            out.append(int(s[:-3]) * 1024**2)
        elif s.endswith("kib"):
            out.append(int(s[:-3]) * 1024)
        elif s.endswith("m"):
            out.append(int(s[:-1]) * 1024**2)
        elif s.endswith("k"):
            out.append(int(s[:-1]) * 1024)
        else:
            out.append(int(s))
    return out


def _human_size(n: int) -> str:
    if n >= 1024**2 and n % 1024**2 == 0:
        return f"{n // 1024**2}MiB"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}KiB"
    return f"{n}B"


def _deterministic_gpu_pattern(nbytes: int, seed: int) -> torch.Tensor:
    t = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(seed)
    t.random_(0, 256, generator=g)
    torch.cuda.synchronize()
    return t


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def _send_json(conn: socket.socket, payload: Dict[str, Any]) -> None:
    raw = json.dumps(payload).encode("utf-8")
    conn.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("Control socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_json(conn: socket.socket) -> Dict[str, Any]:
    (length,) = struct.unpack("!I", _recv_exact(conn, 4))
    raw = _recv_exact(conn, length)
    return json.loads(raw.decode("utf-8"))


def _percentile(values: List[float], pct: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return s[idx]


def _bench_op(
    eng: TentBarexBridge,
    peer_id: int,
    opcode: int,
    local_addr: int,
    remote_addr: int,
    size_bytes: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    for _ in range(warmup):
        eng.transfer_sync(peer_id, opcode, local_addr, remote_addr, size_bytes)
    lat_us: List[float] = []
    last_spans = 0
    for _ in range(iters):
        t0 = time.perf_counter()
        spans, xfer = eng.transfer_sync(
            peer_id, opcode, local_addr, remote_addr, size_bytes
        )
        t1 = time.perf_counter()
        assert xfer == size_bytes
        last_spans = spans
        lat_us.append((t1 - t0) * 1e6)
    p50_us = _percentile(lat_us, 50.0)
    p95_us = _percentile(lat_us, 95.0)
    mean_us = sum(lat_us) / len(lat_us)
    min_us = min(lat_us)
    bw_gbps_bytes = (size_bytes / (p50_us * 1e-6)) / 1e9 if p50_us > 0 else 0.0
    bw_gbps_bits = bw_gbps_bytes * 8.0
    return {
        "size_bytes": size_bytes,
        "size_label": _human_size(size_bytes),
        "spans": last_spans,
        "iters": iters,
        "p50_us": round(p50_us, 3),
        "p95_us": round(p95_us, 3),
        "mean_us": round(mean_us, 3),
        "min_us": round(min_us, 3),
        "bw_GB_s": round(bw_gbps_bytes, 3),
        "bw_Gbps": round(bw_gbps_bits, 3),
    }


def run_loopback(
    sizes: List[int], warmup: int, iters: int, channels: int
) -> Dict[str, Any]:
    max_size = max(max(sizes), 128 * 1024 * 1024)
    ip = get_primary_ipv4()

    with TentBarexBridge() as eng:
        dev_name = eng.device_name
        listen_port = eng.listen_port
        eng.connect_peer(1, ip, listen_port, num_channels=channels)

        src = _deterministic_gpu_pattern(max_size, seed=20261207)
        dst = torch.zeros(max_size, dtype=torch.uint8, device="cuda")
        rd_buf = torch.zeros(max_size, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()

        h_src = eng.register_tensor(src)
        h_dst = eng.register_tensor(dst)
        h_rd = eng.register_tensor(rd_buf)
        eng.register_remote_meta(1, h_dst.to_remote_meta())

        write_results: List[Dict[str, Any]] = []
        read_results: List[Dict[str, Any]] = []

        for sz in sizes:
            # Correctness check on distinct zero-initialized buffers
            dst[:sz].zero_()
            rd_buf[:sz].zero_()
            torch.cuda.synchronize()

            w_spans, w_bytes = eng.transfer_sync(
                1, OP_WRITE, h_src.base_addr, h_dst.base_addr, sz
            )
            torch.cuda.synchronize()
            w_diff = int((src[:sz] != dst[:sz]).sum().item())
            assert w_bytes == sz and w_diff == 0, (
                f"WriteBatch mismatch at {sz}: diff={w_diff}"
            )

            r_spans, r_bytes = eng.transfer_sync(
                1, OP_READ, h_rd.base_addr, h_dst.base_addr, sz
            )
            torch.cuda.synchronize()
            r_diff = int((src[:sz] != rd_buf[:sz]).sum().item())
            assert r_bytes == sz and r_diff == 0, (
                f"ReadBatch mismatch at {sz}: diff={r_diff}"
            )

            w_bench = _bench_op(
                eng, 1, OP_WRITE, h_src.base_addr, h_dst.base_addr, sz, warmup, iters
            )
            w_bench["diff_bytes"] = w_diff
            write_results.append(w_bench)

            r_bench = _bench_op(
                eng, 1, OP_READ, h_rd.base_addr, h_dst.base_addr, sz, warmup, iters
            )
            r_bench["diff_bytes"] = r_diff
            read_results.append(r_bench)

        # Boundary-crossing 63 MiB + 4 MiB check across chunk 0 and chunk 1
        off = 63 * 1024 * 1024
        blen = 4 * 1024 * 1024
        dst.zero_()
        rd_buf.zero_()
        torch.cuda.synchronize()
        bw_spans, bw_bytes = eng.transfer_sync(
            1, OP_WRITE, h_src.base_addr + off, h_dst.base_addr + off, blen
        )
        torch.cuda.synchronize()
        bw_diff = int((src[off : off + blen] != dst[off : off + blen]).sum().item())
        br_spans, br_bytes = eng.transfer_sync(
            1, OP_READ, h_rd.base_addr + off, h_dst.base_addr + off, blen
        )
        torch.cuda.synchronize()
        br_diff = int((src[off : off + blen] != rd_buf[off : off + blen]).sum().item())
        assert bw_spans == 2 and bw_bytes == blen and bw_diff == 0
        assert br_spans == 2 and br_bytes == blen and br_diff == 0

        eng.unregister_buffer(h_rd.buf_id)
        eng.unregister_buffer(h_dst.buf_id)
        eng.unregister_buffer(h_src.buf_id)

    return {
        "mode": "single_node_loopback",
        "device_name": dev_name,
        "gpu_name": torch.cuda.get_device_name(0),
        "bind_ip": ip,
        "listen_port": listen_port,
        "channels": channels,
        "max_vram_mr_chunk_bytes": 64 * 1024 * 1024,
        "registered_chunks_128MiB": len(h_src.chunks),
        "boundary_63MiB_plus_4MiB": {
            "write_spans": bw_spans,
            "write_diff_bytes": bw_diff,
            "read_spans": br_spans,
            "read_diff_bytes": br_diff,
        },
        "write_batch": write_results,
        "read_batch": read_results,
    }


CONTROL_ACCEPT_TIMEOUT_S = 120.0
CONTROL_CONNECT_RETRY_TIMEOUT_S = 120.0
CONTROL_CONNECT_ATTEMPT_TIMEOUT_S = 5.0
CONTROL_IO_TIMEOUT_S = 60.0


def validate_slice_bounds(offset: int, size_bytes: int, total_bytes: int) -> None:
    """Validate peer-supplied slice bounds before indexing recv_buf."""
    if offset < 0 or size_bytes < 0 or offset + size_bytes > total_bytes:
        raise ValueError(
            f"Out-of-bounds slice request: offset={offset}, "
            f"size_bytes={size_bytes}, total_bytes={total_bytes}"
        )


def classify_2node_mode(
    rank0_hostname: str,
    rank1_hostname: str,
    rank0_ip: str = "",
    rank1_ip: str = "",
) -> str:
    """Label mode 'cross_node_2node' ONLY when peers are on distinct hosts."""
    if rank0_hostname and rank1_hostname and rank0_hostname != rank1_hostname:
        if not (rank0_ip and rank1_ip and rank0_ip == rank1_ip):
            return "cross_node_2node"
    return "same_host_2proc"


def run_rank0(
    master_port: int, sizes: List[int], channels: int
) -> Dict[str, Any]:
    max_size = max(max(sizes), 128 * 1024 * 1024)
    ip = get_primary_ipv4(allow_loopback_fallback=False)
    r0_hostname = socket.gethostname()

    with TentBarexBridge() as eng:
        dev_name = eng.device_name
        listen_port = eng.listen_port

        # Distinct zero-initialized receive buffer for WriteBatch + PRNG buffer for ReadBatch
        recv_buf = torch.zeros(max_size, dtype=torch.uint8, device="cuda")
        read_src = _deterministic_gpu_pattern(max_size, seed=70216202)
        torch.cuda.synchronize()

        h_recv = eng.register_tensor(recv_buf)
        h_rsrc = eng.register_tensor(read_src)

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", master_port))
        srv.listen(1)
        srv.settimeout(CONTROL_ACCEPT_TIMEOUT_S)
        print(
            f"[rank0:{r0_hostname}] Listening control TCP on 0.0.0.0:{master_port}, "
            f"Barex XListener on {ip}:{listen_port} ({dev_name})",
            flush=True,
        )
        try:
            conn, peer_addr = srv.accept()
            conn.settimeout(CONTROL_IO_TIMEOUT_S)
            with conn:
                print(f"[rank0] Accepted rank1 from {peer_addr}", flush=True)
                _send_json(
                    conn,
                    {
                        "ip": ip,
                        "hostname": r0_hostname,
                        "barex_port": listen_port,
                        "device_name": dev_name,
                        "gpu_name": torch.cuda.get_device_name(0),
                        "recv_meta": h_recv.to_remote_meta(),
                        "read_src_meta": h_rsrc.to_remote_meta(),
                        "read_src_seed": 70216202,
                    },
                )
                hello = _recv_json(conn)
                r1_hostname = str(hello.get("hostname", ""))
                r1_ip = str(hello.get("ip", ""))
                mode = classify_2node_mode(r0_hostname, r1_hostname, ip, r1_ip)

                verified_writes: List[Dict[str, Any]] = []
                while True:
                    msg = _recv_json(conn)
                    cmd = msg.get("cmd")
                    if cmd == "zero_recv":
                        sz = int(msg["size_bytes"])
                        off = int(msg.get("offset", 0))
                        try:
                            validate_slice_bounds(off, sz, int(recv_buf.numel()))
                        except ValueError as exc:
                            _send_json(conn, {"ok": False, "error": str(exc)})
                            raise
                        recv_buf[off : off + sz].zero_()
                        torch.cuda.synchronize()
                        _send_json(conn, {"ok": True})
                    elif cmd == "verify_write":
                        sz = int(msg["size_bytes"])
                        off = int(msg.get("offset", 0))
                        try:
                            validate_slice_bounds(off, sz, int(recv_buf.numel()))
                        except ValueError as exc:
                            _send_json(conn, {"ok": False, "error": str(exc)})
                            raise
                        expected_sha = str(msg["expected_sha256"])
                        torch.cuda.synchronize()
                        got_sha = _tensor_sha256(recv_buf[off : off + sz])
                        ok = got_sha == expected_sha
                        verified_writes.append(
                            {"offset": off, "size_bytes": sz, "match": ok}
                        )
                        _send_json(
                            conn,
                            {
                                "ok": ok,
                                "got_sha256": got_sha,
                                "expected_sha256": expected_sha,
                            },
                        )
                    elif cmd == "done":
                        summary = msg.get("summary", {})
                        _send_json(conn, {"ok": True})
                        return {
                            "role": "rank0_target",
                            "mode": mode,
                            "rank0_hostname": r0_hostname,
                            "rank1_hostname": r1_hostname,
                            "rank0_ip": ip,
                            "rank1_ip": r1_ip,
                            "device_name": dev_name,
                            "verified_writes": verified_writes,
                            "rank1_summary": summary,
                        }
                    else:
                        raise RuntimeError(f"Unknown control cmd: {cmd}")
        finally:
            srv.close()
            eng.unregister_buffer(h_rsrc.buf_id)
            eng.unregister_buffer(h_recv.buf_id)


def run_rank1(
    master_addr: str,
    master_port: int,
    sizes: List[int],
    warmup: int,
    iters: int,
    channels: int,
) -> Dict[str, Any]:
    max_size = max(max(sizes), 128 * 1024 * 1024)
    r1_ip = get_primary_ipv4(allow_loopback_fallback=False)
    r1_hostname = socket.gethostname()

    conn = None
    deadline = time.time() + CONTROL_CONNECT_RETRY_TIMEOUT_S
    while time.time() < deadline:
        try:
            conn = socket.create_connection(
                (master_addr, master_port),
                timeout=CONTROL_CONNECT_ATTEMPT_TIMEOUT_S,
            )
            break
        except OSError:
            time.sleep(0.5)
    if conn is None:
        raise TimeoutError(
            f"Rank 1 could not connect to control {master_addr}:{master_port}"
        )

    conn.settimeout(CONTROL_IO_TIMEOUT_S)
    with conn, TentBarexBridge() as eng:
        meta = _recv_json(conn)
        r0_ip = str(meta["ip"])
        r0_hostname = str(meta.get("hostname", ""))
        r0_port = int(meta["barex_port"])
        r0_dev = str(meta["device_name"])
        r0_seed = int(meta["read_src_seed"])
        if r0_ip.startswith("127."):
            raise RuntimeError(
                f"Rank 0 advertised loopback IP {r0_ip!r} in 2-node mode"
            )
        _send_json(conn, {"hostname": r1_hostname, "ip": r1_ip})
        mode = classify_2node_mode(r0_hostname, r1_hostname, r0_ip, r1_ip)
        print(
            f"[rank1:{r1_hostname}] Connected control (mode={mode}); "
            f"dialing Barex {r0_ip}:{r0_port} ({r0_dev})",
            flush=True,
        )

        eng.connect_peer(1, r0_ip, r0_port, num_channels=channels)
        eng.register_remote_meta(1, meta["recv_meta"])
        eng.register_remote_meta(1, meta["read_src_meta"])

        r0_recv_base = int(meta["recv_meta"]["base_addr"])
        r0_rsrc_base = int(meta["read_src_meta"]["base_addr"])

        w_src = _deterministic_gpu_pattern(max_size, seed=20261207)
        r_dst = torch.zeros(max_size, dtype=torch.uint8, device="cuda")
        expected_r_src = _deterministic_gpu_pattern(max_size, seed=r0_seed)
        torch.cuda.synchronize()

        h_wsrc = eng.register_tensor(w_src)
        h_rdst = eng.register_tensor(r_dst)

        write_results: List[Dict[str, Any]] = []
        read_results: List[Dict[str, Any]] = []

        for sz in sizes:
            # Verify WriteBatch 0-byte-mismatch via SHA-256 on Rank 0
            _send_json(conn, {"cmd": "zero_recv", "offset": 0, "size_bytes": sz})
            assert _recv_json(conn)["ok"]

            w_spans, w_bytes = eng.transfer_sync(
                1, OP_WRITE, h_wsrc.base_addr, r0_recv_base, sz
            )
            assert w_bytes == sz
            expected_sha = _tensor_sha256(w_src[:sz])
            _send_json(
                conn,
                {
                    "cmd": "verify_write",
                    "offset": 0,
                    "size_bytes": sz,
                    "expected_sha256": expected_sha,
                },
            )
            vresp = _recv_json(conn)
            assert vresp["ok"], f"Cross-node WriteBatch mismatch at {sz}: {vresp}"

            # Verify ReadBatch 0-byte-mismatch locally against deterministic Rank 0 seed
            r_dst[:sz].zero_()
            torch.cuda.synchronize()
            r_spans, r_bytes = eng.transfer_sync(
                1, OP_READ, h_rdst.base_addr, r0_rsrc_base, sz
            )
            torch.cuda.synchronize()
            r_diff = int((r_dst[:sz] != expected_r_src[:sz]).sum().item())
            assert r_bytes == sz and r_diff == 0, (
                f"Cross-node ReadBatch mismatch at {sz}: diff={r_diff}"
            )

            w_bench = _bench_op(
                eng, 1, OP_WRITE, h_wsrc.base_addr, r0_recv_base, sz, warmup, iters
            )
            w_bench["verified_sha256_match"] = True
            write_results.append(w_bench)

            r_bench = _bench_op(
                eng, 1, OP_READ, h_rdst.base_addr, r0_rsrc_base, sz, warmup, iters
            )
            r_bench["diff_bytes"] = r_diff
            read_results.append(r_bench)

        # Cross-node boundary-crossing 63 MiB + 4 MiB
        off = 63 * 1024 * 1024
        blen = 4 * 1024 * 1024
        _send_json(conn, {"cmd": "zero_recv", "offset": off, "size_bytes": blen})
        assert _recv_json(conn)["ok"]
        bw_spans, bw_bytes = eng.transfer_sync(
            1, OP_WRITE, h_wsrc.base_addr + off, r0_recv_base + off, blen
        )
        assert bw_spans == 2 and bw_bytes == blen
        _send_json(
            conn,
            {
                "cmd": "verify_write",
                "offset": off,
                "size_bytes": blen,
                "expected_sha256": _tensor_sha256(w_src[off : off + blen]),
            },
        )
        assert _recv_json(conn)["ok"]

        r_dst[off : off + blen].zero_()
        torch.cuda.synchronize()
        br_spans, br_bytes = eng.transfer_sync(
            1, OP_READ, h_rdst.base_addr + off, r0_rsrc_base + off, blen
        )
        torch.cuda.synchronize()
        br_diff = int(
            (r_dst[off : off + blen] != expected_r_src[off : off + blen]).sum().item()
        )
        assert br_spans == 2 and br_bytes == blen and br_diff == 0

        summary = {
            "mode": mode,
            "rank0_hostname": r0_hostname,
            "rank1_hostname": r1_hostname,
            "rank0_ip": r0_ip,
            "rank1_ip": r1_ip,
            "rank0_port": r0_port,
            "rank0_device": r0_dev,
            "rank1_device": eng.device_name,
            "gpu_name": torch.cuda.get_device_name(0),
            "channels": channels,
            "max_vram_mr_chunk_bytes": 64 * 1024 * 1024,
            "registered_chunks_128MiB": len(h_wsrc.chunks),
            "boundary_63MiB_plus_4MiB": {
                "write_spans": bw_spans,
                "write_sha256_match": True,
                "read_spans": br_spans,
                "read_diff_bytes": br_diff,
            },
            "write_batch": write_results,
            "read_batch": read_results,
        }
        _send_json(conn, {"cmd": "done", "summary": summary})
        _recv_json(conn)

        eng.unregister_buffer(h_rdst.buf_id)
        eng.unregister_buffer(h_wsrc.buf_id)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Track 4: 2-node PAI-DLC & loopback Barex SolarRDMA worker"
    )
    parser.add_argument(
        "--loopback",
        action="store_true",
        help="Run single-node vsolar_0 loopback verification + benchmark",
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default="4KiB,64KiB,1MiB,4MiB,16MiB,64MiB,128MiB",
        help="Comma-separated payload sizes",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--channels", type=int, default=1)
    parser.add_argument("--output", type=str, default="")
    args = parser.parse_args()

    sizes = _parse_sizes(args.sizes)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
    master_port = int(os.environ.get("MASTER_PORT", "29500"))

    if args.loopback or world_size <= 1:
        result = run_loopback(sizes, args.warmup, args.iters, args.channels)
    elif rank == 0:
        result = run_rank0(master_port, sizes, args.channels)
    elif rank == 1:
        result = run_rank1(
            master_addr, master_port, sizes, args.warmup, args.iters, args.channels
        )
    else:
        raise ValueError(f"Expected RANK in {{0, 1}}, got {rank}")

    print(json.dumps(result, indent=2), flush=True)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
