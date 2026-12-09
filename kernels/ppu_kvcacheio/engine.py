"""
Native PPU-ZW810E KV Cache DMA & LMCache Transfer Engine (`ppu_kvcacheio`).

Exposes:
  - Content + toolchain SHA-256 digest out-of-tree compilation & ctypes loader
  - `StagingPool` & 4-slot stream-synchronized `StagingSlotPool` (race-free bidirectional D2H + H2D,
    exception-safe event recording with drain-on-error)
  - Event-guarded temporary buffer retention (`AsyncBufferRetainer`) and explicit cross-stream
    producer->transfer ordering (`order_streams`)
  - `PPUKVCacheEngine`:
      * Mode A: Direct / Contiguous-Run Coalesced PCIe DMA (`transfer_pages_coalesced`)
      * Mode B: Vectorized uint4 GPU Staging Gather/Scatter + Bulk PCIe Gen5 x8 DMA (`transfer_pages_staged`)
      * LMCache-native `multi_layer_kv_transfer` & `single_layer_kv_transfer` with strict
        slot bounds checking (`0 <= slot < page_buffer_size`), `-1` hole preservation on staged D2H,
        and per-layer shape/stride/dtype/device validation
  - `AsyncLayerwiseKVPrefetcher` (Mode C: double-buffered async DMA-compute overlap pipeline with
    persistent cross-call compute-stream slot fences)
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import subprocess
import threading
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

# ============================================================================
# Constants matching csrc/ppu_kvcacheio.h
# ============================================================================
DIR_H2D = 0
DIR_D2H = 1
DIR_D2D = 2

COALESCE_NONE = 0
COALESCE_IN_ORDER = 1
COALESCE_SORT = 2

LAYOUT_2_NB_BS_NH_HS = 1            # vLLM FlashAttention NHD: [2, NB, BS, NH, HS]
LAYOUT_NB_2_BS_NH_HS = 2            # vLLM FlashInfer NHD:     [NB, 2, BS, NH, HS]
LAYOUT_MLA_NB_BS_HS = 3             # MLA:                     [NB, BS, HS]
LAYOUT_2_NB_NH_BS_HS = 6            # vLLM FlashAttention HND: [2, NB, NH, BS, HS]
LAYOUT_NB_2_NH_BS_HS = 7            # vLLM FlashInfer HND:     [NB, 2, NH, BS, HS]
LAYOUT_SEPARATE_KV_NB_BS_NH_HS = 100  # Separate K & V tensors: [NB, BS, NH, HS] each

LMC_LAYOUT_2LTD = 0  # [kv_dim, num_layers, num_tokens, hidden_dim]
LMC_LAYOUT_L2TD = 1  # [num_layers, kv_dim, num_tokens, hidden_dim]

LMC_FLAG_NONE = 0
LMC_FLAG_SKIP_HOST_SLOT_FETCH = 1 << 0


@dataclass(frozen=True)
class PPUDeviceInfo:
    device_id: int
    major: int
    minor: int
    mp_count: int
    async_engine_count: int
    l2_bytes: int
    total_mem_bytes: int


# ============================================================================
# Out-of-tree Library Compilation & Loader (with full SHA-256 cache digest)
# ============================================================================
_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def get_build_cache_dir() -> Path:
    base = os.environ.get("ZW810E_BUILD_CACHE")
    if base:
        return Path(base)
    return Path.home() / ".cache" / "zw810e_infra" / "ppu_kvcacheio"


def compute_build_digest(pkg_dir: Optional[Path] = None) -> str:
    """Compute SHA-256 digest of build.sh, .cu, .h, compiler version, and PPU_SDK release.yaml.

    Uses the exact same digest function as `build.sh --print-digest` so Python and shell
    cache keys are guaranteed identical.
    """
    root = pkg_dir if pkg_dir is not None else Path(__file__).resolve().parent
    build_sh = root / "build.sh"
    if build_sh.is_file():
        res = subprocess.run(
            ["bash", str(build_sh), "--print-digest"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            digest = res.stdout.strip()
            if len(digest) == 64:
                return digest

    # Pure-Python exact equivalent of build.sh digest if compiler is absent
    ppu_sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    cuda_sdk = Path(os.environ.get("CUDA_PATH", str(ppu_sdk / "CUDA_SDK")))
    nvcc_bin = Path(os.environ.get("NVCC", str(cuda_sdk / "bin" / "nvcc")))
    hgcc_bin = Path(os.environ.get("HGCC", str(ppu_sdk / "bin" / "hgcc")))
    release_yaml = ppu_sdk / "release.yaml"

    if os.access(nvcc_bin, os.X_OK):
        kind, cbin = "nvcc", str(nvcc_bin)
    elif os.access(hgcc_bin, os.X_OK):
        kind, cbin = "hgcc", str(hgcc_bin)
    else:
        kind, cbin = "missing", ""

    cver = ""
    if cbin:
        try:
            out = subprocess.run([cbin, "--version"], capture_output=True, text=True, check=False)
            cver = (out.stdout + out.stderr).strip()
        except Exception:
            cver = ""

    rel_text = release_yaml.read_text(errors="replace").rstrip("\n") if release_yaml.is_file() else ""
    parts = [f"compiler={kind}\npath={cbin}\nver={cver}\nsdk_release={rel_text}\n"]
    for rel_name in ("build.sh", "csrc/ppu_kvcacheio.cu", "csrc/ppu_kvcacheio.h"):
        fp = root / rel_name
        file_hash = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else ""
        parts.append(f"{file_hash}  {fp}\n")
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_size_p = ctypes.POINTER(ctypes.c_size_t)

    lib.ppu_kv_alloc_pinned.argtypes = [ctypes.c_size_t]
    lib.ppu_kv_alloc_pinned.restype = ctypes.c_void_p

    lib.ppu_kv_free_pinned.argtypes = [ctypes.c_void_p]
    lib.ppu_kv_free_pinned.restype = ctypes.c_int

    lib.ppu_kv_register_host.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.ppu_kv_register_host.restype = ctypes.c_int

    lib.ppu_kv_unregister_host.argtypes = [ctypes.c_void_p]
    lib.ppu_kv_unregister_host.restype = ctypes.c_int

    lib.ppu_kv_is_pinned_host.argtypes = [ctypes.c_void_p]
    lib.ppu_kv_is_pinned_host.restype = ctypes.c_int

    lib.ppu_kv_get_error_string.argtypes = [ctypes.c_int]
    lib.ppu_kv_get_error_string.restype = ctypes.c_char_p

    lib.ppu_kv_release_scratch.argtypes = [ctypes.c_int]
    lib.ppu_kv_release_scratch.restype = ctypes.c_int

    lib.ppu_kv_consume_oob_error.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.ppu_kv_consume_oob_error.restype = ctypes.c_int

    lib.ppu_kv_get_device_info.argtypes = [
        ctypes.c_int, c_int_p, c_int_p, c_int_p, c_int_p, c_int_p, c_size_p,
    ]
    lib.ppu_kv_get_device_info.restype = ctypes.c_int

    lib.ppu_kv_transfer_coalesced.argtypes = [
        c_u64_p, c_u64_p, ctypes.c_int,
        c_i64_p, c_i64_p, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, c_int_p,
    ]
    lib.ppu_kv_transfer_coalesced.restype = ctypes.c_int

    lib.ppu_kv_gather_gpu_only.argtypes = [
        ctypes.c_void_p, c_u64_p, ctypes.c_int,
        c_i64_p, c_i64_p, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ppu_kv_gather_gpu_only.restype = ctypes.c_int

    lib.ppu_kv_scatter_gpu_only.argtypes = [
        c_u64_p, ctypes.c_void_p, ctypes.c_int,
        c_i64_p, c_i64_p, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ppu_kv_scatter_gpu_only.restype = ctypes.c_int

    lib.ppu_kv_transfer_staged.argtypes = [
        c_u64_p, c_u64_p, ctypes.c_int,
        c_i64_p, c_i64_p, c_i64_p, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.ppu_kv_transfer_staged.restype = ctypes.c_int

    lib.ppu_lmcache_multi_layer_kv_transfer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        c_u64_p, c_u64_p, ctypes.c_int,
        c_i64_p, c_i64_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.ppu_lmcache_multi_layer_kv_transfer.restype = ctypes.c_int

    lib.ppu_lmcache_single_layer_kv_transfer.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64,
        c_i64_p, c_i64_p, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_int, ctypes.c_void_p,
    ]
    lib.ppu_lmcache_single_layer_kv_transfer.restype = ctypes.c_int


def load_library(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if cache digest stale or missing) out-of-tree and load `libppu_kvcacheio.so`."""
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB

    with _LIB_LOCK:
        if _LIB is not None and not force_rebuild:
            return _LIB

        pkg_dir = Path(__file__).resolve().parent
        build_sh = pkg_dir / "build.sh"

        cache_dir = get_build_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / "libppu_kvcacheio.so"
        digest_file = cache_dir / "libppu_kvcacheio.so.sha256"
        lock_path = cache_dir / ".build.lock"

        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if force_rebuild:
                    for p in (so_path, digest_file):
                        if p.exists():
                            p.unlink()
                # Delegate digest check & atomic rebuild directly to build.sh (single source of truth)
                res = subprocess.run(
                    ["bash", str(build_sh), str(so_path)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"Failed to build libppu_kvcacheio.so (exit {res.returncode}):\n"
                        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                    )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

        lib = ctypes.CDLL(str(so_path))
        _bind_signatures(lib)
        _LIB = lib
        return lib


def check_ppu_err(err: int, op_name: str) -> None:
    if err != 0:
        msg = f"code {err}"
        try:
            lib = load_library()
            raw = lib.ppu_kv_get_error_string(int(err))
            if raw:
                msg = f"{raw.decode('utf-8', errors='replace')} (code {err})"
        except Exception:
            pass
        raise RuntimeError(f"ppu_kvcacheio.{op_name} failed: {msg}")


# ============================================================================
# Device, Stream Ordering, & Temporary Buffer Lifetime Helpers (Fix #5)
# ============================================================================
def resolve_device(device: Union[int, torch.device, None] = None) -> torch.device:
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    if isinstance(device, torch.device):
        if device.type != "cuda":
            raise ValueError(f"Expected CUDA/PPU device, got {device}")
        idx = device.index if device.index is not None else torch.cuda.current_device()
        return torch.device("cuda", idx)
    raise TypeError(f"Unsupported device specifier: {device!r}")


def resolve_stream(
    stream: Optional[torch.cuda.Stream],
    device: Union[int, torch.device],
) -> torch.cuda.Stream:
    dev = resolve_device(device)
    if stream is not None:
        return stream
    return torch.cuda.current_stream(dev)


def get_stream_ptr(
    stream: Optional[torch.cuda.Stream],
    device: Union[int, torch.device],
) -> ctypes.c_void_p:
    s = resolve_stream(stream, device)
    return ctypes.c_void_p(int(s.cuda_stream))


def order_producer_to_transfer_stream(
    transfer_stream: torch.cuda.Stream,
    device: torch.device,
) -> None:
    """Insert GPU-side event dependency from caller's current stream -> transfer_stream.

    Guarantees any preceding writes to KV caches / slot_mapping on the caller's stream
    are visible before `transfer_stream` executes DMA or gather/scatter kernels.
    Zero overhead when `transfer_stream` IS the caller's current stream.
    """
    caller_stream = torch.cuda.current_stream(device)
    if int(caller_stream.cuda_stream) != int(transfer_stream.cuda_stream):
        with torch.cuda.device(device):
            ev = torch.cuda.Event(enable_timing=False)
            ev.record(caller_stream)
            transfer_stream.wait_event(ev)


_GLOBAL_QUARANTINED_BUFFERS: List[Any] = []
_GLOBAL_QUARANTINE_LOCK = threading.Lock()


def _quarantine_buffer_global(obj: Any) -> None:
    """Retain a buffer permanently at module scope so it survives instance GC when DMA completion is unknown."""
    if obj is None:
        return
    with _GLOBAL_QUARANTINE_LOCK:
        if not any(x is obj for x in _GLOBAL_QUARANTINED_BUFFERS):
            _GLOBAL_QUARANTINED_BUFFERS.append(obj)


class AsyncBufferRetainer:
    """Retains temporary/caller host buffers alive until their async CUDA stream event completes.

    If BOTH event recording AND fallback stream synchronization fail (completion unknown),
    the buffer is permanently moved into `_GLOBAL_QUARANTINED_BUFFERS` (and instance
    `_quarantined_buffers`) so its reference survives even after this instance is GC'd.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self._lock = threading.Lock()
        self._pending: Deque[Tuple[torch.cuda.Event, Any]] = deque()
        self._quarantined_buffers: List[Any] = []

    def retain(self, stream: torch.cuda.Stream, obj: Any) -> None:
        try:
            with torch.cuda.device(self.device):
                ev = torch.cuda.Event(enable_timing=False)
                ev.record(stream)
        except BaseException:
            # Fallback drain; if synchronize ALSO fails, quarantine buffer permanently at module scope!
            try:
                stream.synchronize()
            except BaseException:
                with self._lock:
                    if not any(x is obj for x in self._quarantined_buffers):
                        self._quarantined_buffers.append(obj)
                _quarantine_buffer_global(obj)
            raise
        with self._lock:
            self._prune_unlocked()
            self._pending.append((ev, obj))

    def _prune_unlocked(self) -> None:
        while self._pending and self._pending[0][0].query():
            self._pending.popleft()

    def drain(self) -> None:
        with self._lock:
            while self._pending:
                ev, obj = self._pending.popleft()
                try:
                    ev.synchronize()
                except BaseException:
                    if not any(x is obj for x in self._quarantined_buffers):
                        self._quarantined_buffers.append(obj)
                    _quarantine_buffer_global(obj)
                    raise


# ============================================================================
# Stream-Synchronized StagingPool & 4-Slot StagingSlotPool (Fix #7)
# ============================================================================
class StagingPool:
    """Thread-safe, stream-synchronized per-device GPU + Pinned Host staging buffer."""

    def __init__(
        self,
        device: Union[int, torch.device] = 0,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        host_staging_bytes: int = 32 * 1024 * 1024,
    ):
        self.device = resolve_device(device)
        self._gpu_buf: Optional[torch.Tensor] = None
        self._host_buf: Optional[torch.Tensor] = None
        self.gpu_staging_bytes = int(gpu_staging_bytes)
        self.host_staging_bytes = int(host_staging_bytes)
        self._lock = threading.Lock()
        self._done_event: Optional[torch.cuda.Event] = None
        self._last_stream: Optional[torch.cuda.Stream] = None
        self._last_stream_ptr: int = 0
        self._retired: bool = False
        self._quarantined_buffers: List[Any] = []

    def _sync_before_realloc(self) -> None:
        if self._done_event is not None and not self._done_event.query():
            self._done_event.synchronize()

    def get_gpu_buf(self, min_bytes: int = 0) -> torch.Tensor:
        need = max(self.gpu_staging_bytes, int(min_bytes))
        if self._gpu_buf is None or self._gpu_buf.numel() < need:
            if self._gpu_buf is not None:
                self._sync_before_realloc()
            with torch.cuda.device(self.device):
                self._gpu_buf = torch.empty((need,), dtype=torch.uint8, device=self.device)
            self.gpu_staging_bytes = need
        return self._gpu_buf

    def get_host_buf(self, min_bytes: int = 0) -> torch.Tensor:
        need = max(self.host_staging_bytes, int(min_bytes))
        if self._host_buf is None or self._host_buf.numel() < need:
            if self._host_buf is not None:
                self._sync_before_realloc()
            with torch.cuda.device(self.device):
                self._host_buf = torch.empty((need,), dtype=torch.uint8, pin_memory=True)
            self.host_staging_bytes = need
        return self._host_buf

    @contextmanager
    def lease(self, stream: Optional[torch.cuda.Stream] = None):
        cur_stream = resolve_stream(stream, self.device)
        cur_ptr = int(cur_stream.cuda_stream)
        with self._lock:
            if self._retired:
                raise RuntimeError("StagingPool is permanently retired after unrecoverable stream/event failure.")
            if (
                self._done_event is not None
                and self._last_stream_ptr != cur_ptr
                and not self._done_event.query()
            ):
                cur_stream.wait_event(self._done_event)
            try:
                yield self
            finally:
                try:
                    with torch.cuda.device(self.device):
                        ev = torch.cuda.Event(enable_timing=False)
                        ev.record(cur_stream)
                    self._done_event = ev
                    self._last_stream = cur_stream
                    self._last_stream_ptr = cur_ptr
                except Exception:
                    # Fallback drain; if synchronize ALSO fails, permanently retire & quarantine buffers!
                    try:
                        cur_stream.synchronize()
                    except Exception:
                        self._retired = True
                        if self._gpu_buf is not None:
                            self._quarantined_buffers.append(self._gpu_buf)
                            _quarantine_buffer_global(self._gpu_buf)
                        if self._host_buf is not None:
                            self._quarantined_buffers.append(self._host_buf)
                            _quarantine_buffer_global(self._host_buf)
                    self._done_event = None
                    self._last_stream = None
                    self._last_stream_ptr = 0
                    raise

    def release(self) -> None:
        with self._lock:
            if self._retired:
                # Never drop quarantined buffers whose DMA completion is unknown!
                if self._gpu_buf is not None:
                    if not any(x is self._gpu_buf for x in self._quarantined_buffers):
                        self._quarantined_buffers.append(self._gpu_buf)
                    _quarantine_buffer_global(self._gpu_buf)
                if self._host_buf is not None:
                    if not any(x is self._host_buf for x in self._quarantined_buffers):
                        self._quarantined_buffers.append(self._host_buf)
                    _quarantine_buffer_global(self._host_buf)
                self._gpu_buf = None
                self._host_buf = None
                self._done_event = None
                self._last_stream = None
                self._last_stream_ptr = 0
                return
            if self._done_event is not None:
                self._done_event.synchronize()
            self._gpu_buf = None
            self._host_buf = None
            self._done_event = None
            self._last_stream = None
            self._last_stream_ptr = 0


class StagingSlotPool:
    """4-slot stream-synchronized per-device staging pool (zero race under concurrent D2H + H2D).

    Exception-safe: if event recording fails during `finish()`, the stream is drained
    best-effort and the slot is ALWAYS released so no caller can ever deadlock.
    """

    def __init__(
        self,
        device: Union[int, torch.device] = 0,
        num_slots: int = 4,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        host_staging_bytes: int = 32 * 1024 * 1024,
    ):
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        self.device = resolve_device(device)
        self.num_slots = int(num_slots)
        self._slots: List[StagingPool] = [
            StagingPool(
                device=self.device,
                gpu_staging_bytes=gpu_staging_bytes,
                host_staging_bytes=host_staging_bytes,
            )
            for _ in range(self.num_slots)
        ]
        self._done_events: List[Optional[torch.cuda.Event]] = [None] * self.num_slots
        self._last_streams: List[Optional[torch.cuda.Stream]] = [None] * self.num_slots
        self._last_stream_ptr: List[int] = [0] * self.num_slots
        self._in_use: List[bool] = [False] * self.num_slots
        self._retired: List[bool] = [False] * self.num_slots
        self._quarantined_buffers: List[Any] = []
        self._rr_cursor: int = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    def acquire(
        self, stream: Optional[torch.cuda.Stream] = None
    ) -> Tuple[int, StagingPool, torch.cuda.Stream]:
        cur_stream = resolve_stream(stream, self.device)
        cur_ptr = int(cur_stream.cuda_stream)
        with self._cond:
            while True:
                if all(self._retired):
                    raise RuntimeError(
                        "All StagingSlotPool slots are permanently retired after unrecoverable stream/event failures."
                    )

                # 1. Idle non-retired slot already affine to this stream
                for i in range(self.num_slots):
                    if not self._retired[i] and not self._in_use[i] and self._last_stream_ptr[i] == cur_ptr:
                        ev = self._done_events[i]
                        if ev is None or ev.query():
                            self._in_use[i] = True
                            self._last_streams[i] = cur_stream
                            return i, self._slots[i], cur_stream

                # 2. Any completely idle non-retired slot (full bidirectional overlap)
                for i in range(self.num_slots):
                    if not self._retired[i] and not self._in_use[i]:
                        ev = self._done_events[i]
                        if ev is None or ev.query():
                            self._in_use[i] = True
                            self._last_streams[i] = cur_stream
                            self._last_stream_ptr[i] = cur_ptr
                            return i, self._slots[i], cur_stream

                # 3. Any non-retired slot whose last op was on the SAME stream (FIFO-ordered)
                for i in range(self.num_slots):
                    if not self._retired[i] and not self._in_use[i] and self._last_stream_ptr[i] == cur_ptr:
                        self._in_use[i] = True
                        self._last_streams[i] = cur_stream
                        return i, self._slots[i], cur_stream

                # 4. All active slots busy on other streams -> insert GPU-side wait_event barrier
                for step in range(self.num_slots):
                    idx = (self._rr_cursor + step) % self.num_slots
                    if not self._retired[idx] and not self._in_use[idx]:
                        self._rr_cursor = (idx + 1) % self.num_slots
                        ev = self._done_events[idx]
                        if ev is not None:
                            cur_stream.wait_event(ev)
                        self._in_use[idx] = True
                        self._last_streams[idx] = cur_stream
                        self._last_stream_ptr[idx] = cur_ptr
                        return idx, self._slots[idx], cur_stream

                # 5. All non-retired slots currently in host-side enqueue on other threads -> wait
                self._cond.wait()

    def finish(self, slot_idx: int, cur_stream: torch.cuda.Stream) -> None:
        ev: Optional[torch.cuda.Event] = None
        record_exc: Optional[BaseException] = None
        retire_slot = False
        try:
            with torch.cuda.device(self.device):
                ev = torch.cuda.Event(enable_timing=False)
                ev.record(cur_stream)
        except BaseException as exc:
            record_exc = exc
            # Fallback drain; if synchronize ALSO fails, permanently retire this slot (Fix #5)!
            try:
                cur_stream.synchronize()
            except BaseException:
                retire_slot = True
            ev = None
        finally:
            with self._cond:
                self._done_events[slot_idx] = ev
                self._slots[slot_idx]._done_event = ev
                if retire_slot:
                    self._retired[slot_idx] = True
                    slot_obj = self._slots[slot_idx]
                    slot_obj._retired = True
                    if slot_obj._gpu_buf is not None:
                        slot_obj._quarantined_buffers.append(slot_obj._gpu_buf)
                        self._quarantined_buffers.append(slot_obj._gpu_buf)
                        _quarantine_buffer_global(slot_obj._gpu_buf)
                    if slot_obj._host_buf is not None:
                        slot_obj._quarantined_buffers.append(slot_obj._host_buf)
                        self._quarantined_buffers.append(slot_obj._host_buf)
                        _quarantine_buffer_global(slot_obj._host_buf)
                if ev is not None:
                    self._slots[slot_idx]._last_stream = cur_stream
                    self._slots[slot_idx]._last_stream_ptr = int(cur_stream.cuda_stream)
                else:
                    self._slots[slot_idx]._last_stream = None
                    self._slots[slot_idx]._last_stream_ptr = 0
                    self._last_streams[slot_idx] = None
                    self._last_stream_ptr[slot_idx] = 0
                self._in_use[slot_idx] = False
                self._cond.notify_all()
        if record_exc is not None:
            raise record_exc

    @contextmanager
    def lease(self, stream: Optional[torch.cuda.Stream] = None):
        slot_idx, pool, cur_stream = self.acquire(stream)
        try:
            yield pool
        finally:
            self.finish(slot_idx, cur_stream)

    def release(self) -> None:
        with self._cond:
            self._cond.wait_for(lambda: not any(self._in_use))
            for idx, ev in enumerate(self._done_events):
                if not self._retired[idx] and ev is not None:
                    ev.synchronize()
            for idx, slot in enumerate(self._slots):
                slot.release()
                if self._retired[idx]:
                    for qb in slot._quarantined_buffers:
                        if not any(x is qb for x in self._quarantined_buffers):
                            self._quarantined_buffers.append(qb)
                        _quarantine_buffer_global(qb)
            self._done_events = [None] * self.num_slots
            self._last_streams = [None] * self.num_slots
            self._last_stream_ptr = [0] * self.num_slots


_GLOBAL_SLOT_POOLS: Dict[int, StagingSlotPool] = {}
_GLOBAL_POOL_LOCK = threading.Lock()


def get_staging_slot_pool(
    device_index: int = 0,
    num_slots: int = 4,
    gpu_staging_bytes: int = 64 * 1024 * 1024,
    host_staging_bytes: int = 32 * 1024 * 1024,
) -> StagingSlotPool:
    with _GLOBAL_POOL_LOCK:
        sp = _GLOBAL_SLOT_POOLS.get(device_index)
        if sp is None:
            sp = StagingSlotPool(
                device=device_index,
                num_slots=num_slots,
                gpu_staging_bytes=gpu_staging_bytes,
                host_staging_bytes=host_staging_bytes,
            )
            _GLOBAL_SLOT_POOLS[device_index] = sp
        return sp


def release_global_staging_pools() -> None:
    with _GLOBAL_POOL_LOCK:
        for sp in _GLOBAL_SLOT_POOLS.values():
            sp.release()
        _GLOBAL_SLOT_POOLS.clear()


# ============================================================================
# Internal Tensor & Index Validation Helpers (Fixes #4 & #5)
# ============================================================================
def _infer_direction_and_device(
    src_tensor: torch.Tensor, dst_tensor: torch.Tensor
) -> Tuple[int, int]:
    src_is_gpu = src_tensor.device.type == "cuda"
    dst_is_gpu = dst_tensor.device.type == "cuda"
    if (not src_is_gpu) and dst_is_gpu:
        return DIR_H2D, (dst_tensor.device.index or 0)
    if src_is_gpu and (not dst_is_gpu):
        return DIR_D2H, (src_tensor.device.index or 0)
    if src_is_gpu and dst_is_gpu:
        return DIR_D2D, (dst_tensor.device.index or 0)
    raise ValueError("At least one of src or dst must be on a PPU/CUDA device.")


def _prepare_i64_indices(
    ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
    *,
    device: torch.device,
    transfer_stream: torch.cuda.Stream,
    need_host: bool,
) -> Tuple[Optional[np.ndarray], Optional[torch.Tensor], int]:
    """Prepare int64 index buffer without unnecessary `.cpu()` blocking syncs!

    Returns `(host_np, gpu_tensor, length)`:
      - When `ids` is on GPU and `need_host=False`: keeps `ids` on GPU with ZERO `.cpu()` sync!
        Any temporary cast/contiguous GPU tensor is executed on `transfer_stream` and marked
        with `record_stream(transfer_stream)`.
      - When `ids` is on CPU/numpy/list: converts to contiguous `np.int64` on CPU (ZERO GPU sync).
    """
    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1:
            ids = ids.reshape(-1)
        length = int(ids.numel())
        if ids.device.type == "cuda":
            if ids.device != device:
                raise ValueError(f"Index tensor device {ids.device} != transfer device {device}")
            if ids.dtype == torch.int64 and ids.is_contiguous():
                gpu_t = ids
            else:
                with torch.cuda.device(device), torch.cuda.stream(transfer_stream):
                    gpu_t = ids.to(dtype=torch.int64).contiguous()
                gpu_t.record_stream(transfer_stream)
            if need_host:
                # Only sync on the explicit transfer_stream if caller truly requires host array
                transfer_stream.synchronize()
                host_np = gpu_t.cpu().numpy()
                return host_np, gpu_t, length
            return None, gpu_t, length
        cpu_t = ids.contiguous() if ids.dtype == torch.int64 else ids.to(dtype=torch.int64).contiguous()
        return cpu_t.numpy(), None, length

    arr = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
    return arr, None, int(arr.size)


def _page_geometry(t: torch.Tensor) -> Tuple[int, int]:
    if t.ndim < 1:
        raise ValueError(f"Expected KV tensor with ndim >= 1, got shape {tuple(t.shape)}")
    if t.shape[0] > 0 and not t[0].is_contiguous():
        raise ValueError(f"Each page slice t[0] must be contiguous, got shape={tuple(t.shape)} stride={tuple(t.stride())}")
    elem_size = t.element_size()
    page_elems = int(t[0].numel()) if t.shape[0] > 0 else int(np.prod(t.shape[1:]))
    page_bytes = page_elems * elem_size
    page_stride_bytes = int(t.stride(0)) * elem_size
    return page_bytes, page_stride_bytes


def _validate_page_tensor_list(
    tensors: Sequence[torch.Tensor], role: str
) -> Tuple[int, int, int]:
    """Validate EVERY tensor in a page list has consistent device, dtype, page_bytes, and stride."""
    t0 = tensors[0]
    page_bytes, page_stride = _page_geometry(t0)
    min_pages = int(t0.shape[0])
    for idx, t in enumerate(tensors[1:], start=1):
        if t.device != t0.device:
            raise ValueError(f"{role}[{idx}] device {t.device} != {role}[0] device {t0.device}")
        if t.dtype != t0.dtype:
            raise ValueError(f"{role}[{idx}] dtype {t.dtype} != {role}[0] dtype {t0.dtype}")
        pb, ps = _page_geometry(t)
        if pb != page_bytes or ps != page_stride:
            raise ValueError(
                f"{role}[{idx}] geometry (page_bytes={pb}, stride={ps}) != "
                f"{role}[0] (page_bytes={page_bytes}, stride={page_stride})"
            )
        min_pages = min(min_pages, int(t.shape[0]))
    return page_bytes, page_stride, min_pages


def _validate_page_ids_host(
    ids: np.ndarray,
    num_total_pages: int,
    role: str,
    *,
    reject_duplicates: bool = False,
) -> None:
    if ids.size == 0:
        return
    valid = ids[ids >= 0]
    if valid.size == 0:
        return
    max_id = int(valid.max())
    if max_id >= num_total_pages:
        raise ValueError(
            f"{role} contains out-of-bounds page_id {max_id} >= num_pages {num_total_pages}"
        )
    if reject_duplicates and int(np.unique(valid).size) != int(valid.size):
        raise ValueError(f"{role} contains duplicate destination page IDs (non-deterministic race).")


def _record_stream_cuda_tensors(
    tensors: Sequence[Optional[torch.Tensor]],
    stream: torch.cuda.Stream,
) -> None:
    """Call `.record_stream(stream)` on every CUDA tensor passed across raw-pointer C APIs."""
    for t in tensors:
        if t is not None and t.device.type == "cuda":
            t.record_stream(stream)


def _validate_paged_kv_layers(
    paged_kv_caches: Sequence[torch.Tensor],
    kv_layout: int,
    page_buffer_size: int,
    block_size: int,
    expected_dtype: torch.dtype,
    expected_token_bytes: int,
    head_size: int,
    block_stride_bytes: int = 0,
) -> Tuple[torch.device, int]:
    """Validate EVERY layer tensor's device, dtype, shape, contiguity/stride, and exact capacity."""
    if len(paged_kv_caches) == 0:
        raise ValueError("paged_kv_caches cannot be empty.")
    if block_stride_bytes < 0:
        raise ValueError(f"block_stride_bytes must be >= 0, got {block_stride_bytes}")
    t0 = paged_kv_caches[0]
    dev = t0.device
    if dev.type != "cuda":
        raise ValueError(f"paged_kv_caches must reside on PPU/CUDA device, got {dev}")
    if t0.dtype != expected_dtype:
        raise ValueError(
            f"paged_kv_caches[0] dtype {t0.dtype} != key_value dtype {expected_dtype}"
        )
    if not t0.is_contiguous():
        raise ValueError(
            f"paged_kv_caches[0] must be contiguous (physical layout), got shape={tuple(t0.shape)} stride={tuple(t0.stride())}"
        )

    ref_shape = tuple(t0.shape)
    ref_stride = tuple(t0.stride())
    for idx, t in enumerate(paged_kv_caches[1:], start=1):
        if t.device != dev:
            raise ValueError(f"paged_kv_caches[{idx}] device {t.device} != {dev}")
        if t.dtype != expected_dtype:
            raise ValueError(f"paged_kv_caches[{idx}] dtype {t.dtype} != {expected_dtype}")
        if tuple(t.shape) != ref_shape or tuple(t.stride()) != ref_stride:
            raise ValueError(
                f"paged_kv_caches[{idx}] shape/stride {tuple(t.shape)}/{tuple(t.stride())} "
                f"!= layer 0 {ref_shape}/{ref_stride}"
            )

    # Verify geometry, physical block stride, and exact capacity against page_buffer_size
    elem_size = t0.element_size()
    if kv_layout == LAYOUT_2_NB_BS_NH_HS:
        if t0.ndim != 5 or t0.shape[0] != 2:
            raise ValueError(f"LAYOUT_2_NB_BS_NH_HS expects [2, NB, BS, NH, HS], got {ref_shape}")
        nb, bs, nh, hs = int(t0.shape[1]), int(t0.shape[2]), int(t0.shape[3]), int(t0.shape[4])
        actual_tok_bytes = nh * hs * elem_size
        actual_block_stride_bytes = int(t0.stride(1)) * elem_size
    elif kv_layout == LAYOUT_NB_2_BS_NH_HS:
        if t0.ndim != 5 or t0.shape[1] != 2:
            raise ValueError(f"LAYOUT_NB_2_BS_NH_HS expects [NB, 2, BS, NH, HS], got {ref_shape}")
        nb, bs, nh, hs = int(t0.shape[0]), int(t0.shape[2]), int(t0.shape[3]), int(t0.shape[4])
        actual_tok_bytes = nh * hs * elem_size
        actual_block_stride_bytes = int(t0.stride(0)) * elem_size
    elif kv_layout == LAYOUT_2_NB_NH_BS_HS:
        if t0.ndim != 5 or t0.shape[0] != 2:
            raise ValueError(f"LAYOUT_2_NB_NH_BS_HS expects [2, NB, NH, BS, HS], got {ref_shape}")
        nb, nh, bs, hs = int(t0.shape[1]), int(t0.shape[2]), int(t0.shape[3]), int(t0.shape[4])
        actual_tok_bytes = nh * hs * elem_size
        actual_block_stride_bytes = int(t0.stride(1)) * elem_size
        if head_size > 0 and head_size != hs:
            raise ValueError(f"HND head_size={head_size} != tensor head_dim={hs}")
    elif kv_layout == LAYOUT_NB_2_NH_BS_HS:
        if t0.ndim != 5 or t0.shape[1] != 2:
            raise ValueError(f"LAYOUT_NB_2_NH_BS_HS expects [NB, 2, NH, BS, HS], got {ref_shape}")
        nb, nh, bs, hs = int(t0.shape[0]), int(t0.shape[2]), int(t0.shape[3]), int(t0.shape[4])
        actual_tok_bytes = nh * hs * elem_size
        actual_block_stride_bytes = int(t0.stride(0)) * elem_size
        if head_size > 0 and head_size != hs:
            raise ValueError(f"HND head_size={head_size} != tensor head_dim={hs}")
    elif kv_layout == LAYOUT_MLA_NB_BS_HS:
        if t0.ndim != 3:
            raise ValueError(f"LAYOUT_MLA_NB_BS_HS expects [NB, BS, HS], got {ref_shape}")
        nb, bs, hs = int(t0.shape[0]), int(t0.shape[1]), int(t0.shape[2])
        actual_tok_bytes = hs * elem_size
        actual_block_stride_bytes = int(t0.stride(0)) * elem_size
    elif kv_layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
        if t0.ndim < 3:
            raise ValueError(f"LAYOUT_SEPARATE_KV_NB_BS_NH_HS expects [NB, BS, ...], got {ref_shape}")
        nb, bs = int(t0.shape[0]), int(t0.shape[1])
        actual_tok_bytes = int(np.prod(t0.shape[2:])) * elem_size
        actual_block_stride_bytes = int(t0.stride(0)) * elem_size
    else:
        raise ValueError(f"Unsupported kv_layout={kv_layout}")

    if bs != block_size:
        raise ValueError(f"block_size={block_size} != tensor block_size={bs}")
    if actual_tok_bytes != expected_token_bytes:
        raise ValueError(
            f"Paged KV token_bytes={actual_tok_bytes} != key_value token_bytes={expected_token_bytes}"
        )
    if block_stride_bytes > 0 and block_stride_bytes != actual_block_stride_bytes:
        raise ValueError(
            f"block_stride_bytes={block_stride_bytes} != physical tensor block stride {actual_block_stride_bytes}"
        )
    max_slots = nb * bs
    if page_buffer_size != max_slots:
        raise ValueError(
            f"page_buffer_size={page_buffer_size} must equal physical capacity {max_slots} ({nb}*{bs}) "
            f"so K/V plane offsets match tensor storage."
        )
    return dev, max_slots


def _validate_slots_gpu(
    slots_gpu: torch.Tensor,
    skip_prefix_n_tokens: int,
    page_buffer_size: int,
    *,
    reject_duplicates: bool,
    stream: torch.cuda.Stream,
) -> None:
    """Validate GPU slot_mapping directly on device (zero D2H readback of slot_mapping array!)."""
    with torch.cuda.device(slots_gpu.device), torch.cuda.stream(stream):
        active = slots_gpu[skip_prefix_n_tokens:]
        if active.numel() == 0:
            return
        valid = active[active >= 0]
        if valid.numel() == 0:
            return
        oob = bool((valid >= page_buffer_size).any().item())
        if oob:
            raise ValueError(
                f"slot_mapping contains out-of-bounds slot >= page_buffer_size {page_buffer_size}"
            )
        if reject_duplicates:
            if int(torch.unique(valid).numel()) != int(valid.numel()):
                raise ValueError(
                    "slot_mapping contains duplicate positive H2D destination slots (non-deterministic race)."
                )


def _validate_slots_host(
    slots_np: np.ndarray,
    skip_prefix_n_tokens: int,
    page_buffer_size: int,
    *,
    reject_duplicates: bool,
) -> None:
    active = slots_np[skip_prefix_n_tokens:]
    if active.size == 0:
        return
    valid = active[active >= 0]
    if valid.size == 0:
        return
    max_slot = int(valid.max())
    if max_slot >= page_buffer_size:
        raise ValueError(
            f"slot_mapping contains out-of-bounds slot {max_slot} >= page_buffer_size {page_buffer_size}"
        )
    if reject_duplicates and int(np.unique(valid).size) != int(valid.size):
        raise ValueError(
            "slot_mapping contains duplicate positive H2D destination slots (non-deterministic race)."
        )


def _make_ptr_array(tensors: Sequence[torch.Tensor]) -> ctypes.Array:
    arr_t = ctypes.c_uint64 * len(tensors)
    return arr_t(*(int(t.data_ptr()) for t in tensors))


def _is_contiguous_np(arr: np.ndarray) -> bool:
    if arr.size <= 1:
        return arr.size == 0 or int(arr[0]) >= 0
    if int(arr[0]) < 0:
        return False
    diffs = np.diff(arr)
    return bool(np.all(diffs == 1))


def alloc_pinned_tensor(
    shape: Sequence[int], dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Allocate a PPU-pinned host tensor for full PCIe Gen5 x8 DMA throughput."""
    return torch.empty(tuple(shape), dtype=dtype, pin_memory=True)


# ============================================================================
# PPUKVCacheEngine (High-Level + Low-Level Native Engine)
# ============================================================================
class PPUKVCacheEngine:
    """High-performance PPU-ZW810E KV Cache Offload & LMCache Packing Engine."""

    def __init__(
        self,
        device: Union[int, torch.device] = 0,
        num_staging_slots: int = 4,
        gpu_staging_bytes: int = 64 * 1024 * 1024,
        host_staging_bytes: int = 32 * 1024 * 1024,
    ):
        self.device = resolve_device(device)
        self.lib = load_library()
        self.slot_pool = StagingSlotPool(
            device=self.device,
            num_slots=num_staging_slots,
            gpu_staging_bytes=gpu_staging_bytes,
            host_staging_bytes=host_staging_bytes,
        )
        self.retainer = AsyncBufferRetainer(self.device)

    def release(self) -> None:
        self.retainer.drain()
        self.slot_pool.release()

    def release_native_scratch(self) -> None:
        err = self.lib.ppu_kv_release_scratch(self.device.index or 0)
        check_ppu_err(err, "release_scratch")

    def check_async_errors(self, stream: Optional[torch.cuda.Stream] = None) -> None:
        """Synchronize `stream` (or current stream) and consume ONLY that stream's async OOB error flag."""
        cur_stream = resolve_stream(stream, self.device)
        err = self.lib.ppu_kv_consume_oob_error(
            self.device.index or 0, get_stream_ptr(cur_stream, self.device)
        )
        check_ppu_err(err, "check_async_errors")

    def get_device_info(self) -> PPUDeviceInfo:
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        mp_count = ctypes.c_int(0)
        async_engines = ctypes.c_int(0)
        l2_bytes = ctypes.c_int(0)
        total_mem = ctypes.c_size_t(0)
        err = self.lib.ppu_kv_get_device_info(
            self.device.index or 0,
            ctypes.byref(major),
            ctypes.byref(minor),
            ctypes.byref(mp_count),
            ctypes.byref(async_engines),
            ctypes.byref(l2_bytes),
            ctypes.byref(total_mem),
        )
        check_ppu_err(err, "get_device_info")
        return PPUDeviceInfo(
            device_id=self.device.index or 0,
            major=int(major.value),
            minor=int(minor.value),
            mp_count=int(mp_count.value),
            async_engine_count=int(async_engines.value),
            l2_bytes=int(l2_bytes.value),
            total_mem_bytes=int(total_mem.value),
        )

    def is_pinned(self, tensor: torch.Tensor) -> bool:
        if tensor.device.type != "cpu" or tensor.numel() == 0:
            return False
        if tensor.is_pinned():
            return True
        return self.lib.ppu_kv_is_pinned_host(ctypes.c_void_p(int(tensor.data_ptr()))) == 1

    # ------------------------------------------------------------------
    # Mode A: Direct / Contiguous-Run Coalesced PCIe DMA
    # ------------------------------------------------------------------
    def transfer_pages_coalesced(
        self,
        src_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        dst_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        src_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        dst_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        coalesce_mode: int = COALESCE_SORT,
        stream: Optional[torch.cuda.Stream] = None,
        return_num_runs: bool = False,
    ) -> Optional[int]:
        src_list = [src_tensors] if isinstance(src_tensors, torch.Tensor) else list(src_tensors)
        dst_list = [dst_tensors] if isinstance(dst_tensors, torch.Tensor) else list(dst_tensors)
        if len(src_list) != len(dst_list) or len(src_list) == 0:
            raise ValueError("src_tensors and dst_tensors must be non-empty and have equal length.")

        direction, dev_idx = _infer_direction_and_device(src_list[0], dst_list[0])
        device = torch.device("cuda", dev_idx)
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        src_ids_np, _, num_pages = _prepare_i64_indices(
            src_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        dst_ids_np, _, dst_num = _prepare_i64_indices(
            dst_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        assert src_ids_np is not None and dst_ids_np is not None
        if num_pages != dst_num:
            raise ValueError(f"Page ID count mismatch: {num_pages} vs {dst_num}")
        if num_pages == 0:
            return 0 if return_num_runs else None

        page_bytes, src_stride, src_cap = _validate_page_tensor_list(src_list, "src_tensors")
        dst_page_bytes, dst_stride, dst_cap = _validate_page_tensor_list(dst_list, "dst_tensors")
        if page_bytes != dst_page_bytes:
            raise ValueError(f"Page byte mismatch: {page_bytes} vs {dst_page_bytes}")

        _validate_page_ids_host(src_ids_np, src_cap, "src_page_ids", reject_duplicates=False)
        _validate_page_ids_host(dst_ids_np, dst_cap, "dst_page_ids", reject_duplicates=True)

        _record_stream_cuda_tensors(src_list, cur_stream)
        _record_stream_cuda_tensors(dst_list, cur_stream)

        src_ptrs = _make_ptr_array(src_list)
        dst_ptrs = _make_ptr_array(dst_list)
        out_runs = ctypes.c_int(0)
        host_refs = [t for t in (*src_list, *dst_list) if t.device.type == "cpu"]

        try:
            err = self.lib.ppu_kv_transfer_coalesced(
                src_ptrs,
                dst_ptrs,
                len(src_list),
                src_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                dst_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                num_pages,
                page_bytes,
                src_stride,
                dst_stride,
                direction,
                int(coalesce_mode),
                dev_idx,
                get_stream_ptr(cur_stream, device),
                ctypes.byref(out_runs),
            )
            check_ppu_err(err, "transfer_pages_coalesced")
        finally:
            if host_refs:
                self.retainer.retain(cur_stream, host_refs)
        return int(out_runs.value) if return_num_runs else None

    # ------------------------------------------------------------------
    # GPU-only Vectorized uint4 Gather / Scatter
    # ------------------------------------------------------------------
    def gpu_gather_pages(
        self,
        staging_dst: torch.Tensor,
        src_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        src_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        src_page_ids_device: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        src_list = [src_tensors] if isinstance(src_tensors, torch.Tensor) else list(src_tensors)
        if not src_list:
            return

        device = src_list[0].device
        if device.type != "cuda":
            raise ValueError(f"src_tensors must reside on PPU/CUDA device, got {device}")
        dev_idx = device.index or 0
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        page_bytes, src_stride, src_cap = _validate_page_tensor_list(src_list, "src_tensors")

        if src_page_ids_device is not None:
            _, gpu_ids_t, num_pages = _prepare_i64_indices(
                src_page_ids_device, device=device, transfer_stream=cur_stream, need_host=False
            )
            src_ids_np = None
        else:
            src_ids_np, gpu_ids_t, num_pages = _prepare_i64_indices(
                src_page_ids, device=device, transfer_stream=cur_stream, need_host=False
            )
        if num_pages == 0:
            return
        if src_ids_np is not None:
            _validate_page_ids_host(src_ids_np, src_cap, "src_page_ids", reject_duplicates=False)

        required_bytes = len(src_list) * num_pages * page_bytes
        if staging_dst.nbytes < required_bytes:
            raise ValueError(
                f"staging_dst too small: {staging_dst.nbytes} < {required_bytes} bytes"
            )

        if gpu_ids_t is not None:
            d_ids_ptr = ctypes.cast(ctypes.c_void_p(int(gpu_ids_t.data_ptr())), ctypes.POINTER(ctypes.c_int64))
            h_ids_ptr = ctypes.POINTER(ctypes.c_int64)()
        else:
            assert src_ids_np is not None
            d_ids_ptr = ctypes.POINTER(ctypes.c_int64)()
            h_ids_ptr = src_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        _record_stream_cuda_tensors([staging_dst, *src_list, gpu_ids_t], cur_stream)
        src_ptrs = _make_ptr_array(src_list)
        err = self.lib.ppu_kv_gather_gpu_only(
            ctypes.c_void_p(int(staging_dst.data_ptr())),
            src_ptrs,
            len(src_list),
            h_ids_ptr,
            d_ids_ptr,
            num_pages,
            page_bytes,
            src_stride,
            dev_idx,
            get_stream_ptr(cur_stream, device),
        )
        check_ppu_err(err, "gpu_gather_pages")

    def gpu_scatter_pages(
        self,
        dst_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        staging_src: torch.Tensor,
        dst_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        dst_page_ids_device: Optional[torch.Tensor] = None,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        dst_list = [dst_tensors] if isinstance(dst_tensors, torch.Tensor) else list(dst_tensors)
        if not dst_list:
            return

        device = dst_list[0].device
        if device.type != "cuda":
            raise ValueError(f"dst_tensors must reside on PPU/CUDA device, got {device}")
        dev_idx = device.index or 0
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        page_bytes, dst_stride, dst_cap = _validate_page_tensor_list(dst_list, "dst_tensors")

        if dst_page_ids_device is not None:
            _, gpu_ids_t, num_pages = _prepare_i64_indices(
                dst_page_ids_device, device=device, transfer_stream=cur_stream, need_host=False
            )
            dst_ids_np = None
        else:
            dst_ids_np, gpu_ids_t, num_pages = _prepare_i64_indices(
                dst_page_ids, device=device, transfer_stream=cur_stream, need_host=False
            )
        if num_pages == 0:
            return
        if dst_ids_np is not None:
            _validate_page_ids_host(dst_ids_np, dst_cap, "dst_page_ids", reject_duplicates=True)

        required_bytes = len(dst_list) * num_pages * page_bytes
        if staging_src.nbytes < required_bytes:
            raise ValueError(
                f"staging_src too small: {staging_src.nbytes} < {required_bytes} bytes"
            )

        if gpu_ids_t is not None:
            d_ids_ptr = ctypes.cast(ctypes.c_void_p(int(gpu_ids_t.data_ptr())), ctypes.POINTER(ctypes.c_int64))
            h_ids_ptr = ctypes.POINTER(ctypes.c_int64)()
        else:
            assert dst_ids_np is not None
            d_ids_ptr = ctypes.POINTER(ctypes.c_int64)()
            h_ids_ptr = dst_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        _record_stream_cuda_tensors([staging_src, *dst_list, gpu_ids_t], cur_stream)
        dst_ptrs = _make_ptr_array(dst_list)
        err = self.lib.ppu_kv_scatter_gpu_only(
            dst_ptrs,
            ctypes.c_void_p(int(staging_src.data_ptr())),
            len(dst_list),
            h_ids_ptr,
            d_ids_ptr,
            num_pages,
            page_bytes,
            dst_stride,
            dev_idx,
            get_stream_ptr(cur_stream, device),
        )
        check_ppu_err(err, "gpu_scatter_pages")

    # ------------------------------------------------------------------
    # Mode B: Vectorized uint4 GPU Staging + Bulk PCIe Gen5 x8 DMA
    # ------------------------------------------------------------------
    def transfer_pages_staged(
        self,
        src_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        dst_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        src_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        dst_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        gpu_page_ids_device: Optional[torch.Tensor] = None,
        staging_pool: Optional[StagingPool] = None,
        host_is_contiguous: Optional[bool] = None,
        num_host_threads: int = 0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        src_list = [src_tensors] if isinstance(src_tensors, torch.Tensor) else list(src_tensors)
        dst_list = [dst_tensors] if isinstance(dst_tensors, torch.Tensor) else list(dst_tensors)
        if len(src_list) != len(dst_list) or len(src_list) == 0:
            raise ValueError("src_tensors and dst_tensors must be non-empty and have equal length.")

        direction, dev_idx = _infer_direction_and_device(src_list[0], dst_list[0])
        device = torch.device("cuda", dev_idx)
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        src_ids_np, src_ids_gpu, num_pages = _prepare_i64_indices(
            src_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        dst_ids_np, dst_ids_gpu, dst_num = _prepare_i64_indices(
            dst_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        assert src_ids_np is not None and dst_ids_np is not None
        if num_pages != dst_num:
            raise ValueError(f"Page ID count mismatch: {num_pages} vs {dst_num}")
        if num_pages == 0:
            return

        if direction == DIR_D2D:
            self.transfer_pages_coalesced(
                src_list, dst_list, src_ids_np, dst_ids_np, stream=cur_stream
            )
            return

        page_bytes, src_stride, src_cap = _validate_page_tensor_list(src_list, "src_tensors")
        dst_page_bytes, dst_stride, dst_cap = _validate_page_tensor_list(dst_list, "dst_tensors")
        if page_bytes != dst_page_bytes:
            raise ValueError(f"Page byte mismatch: {page_bytes} vs {dst_page_bytes}")

        _validate_page_ids_host(src_ids_np, src_cap, "src_page_ids", reject_duplicates=False)
        _validate_page_ids_host(dst_ids_np, dst_cap, "dst_page_ids", reject_duplicates=True)

        gpu_ids_t = gpu_page_ids_device
        if gpu_ids_t is None:
            gpu_ids_t = dst_ids_gpu if direction == DIR_H2D else src_ids_gpu
        if gpu_ids_t is not None:
            if gpu_ids_t.device != device:
                raise ValueError(f"GPU page IDs device {gpu_ids_t.device} != {device}")
            if gpu_ids_t.dtype != torch.int64 or not gpu_ids_t.is_contiguous():
                with torch.cuda.device(device), torch.cuda.stream(cur_stream):
                    gpu_ids_t = gpu_ids_t.to(dtype=torch.int64).contiguous()
                gpu_ids_t.record_stream(cur_stream)
            gpu_ids_ptr = ctypes.cast(
                ctypes.c_void_p(int(gpu_ids_t.data_ptr())), ctypes.POINTER(ctypes.c_int64)
            )
        else:
            gpu_ids_ptr = ctypes.POINTER(ctypes.c_int64)()

        min_chunk_bytes = len(src_list) * page_bytes
        if host_is_contiguous is None:
            host_ids = src_ids_np if direction == DIR_H2D else dst_ids_np
            host_stride = src_stride if direction == DIR_H2D else dst_stride
            inferred_host_contig = (host_stride == page_bytes) and _is_contiguous_np(host_ids)
            host_contig_flag = 1 if inferred_host_contig else 0
        else:
            host_contig_flag = 1 if host_is_contiguous else 0

        _record_stream_cuda_tensors([*src_list, *dst_list, gpu_ids_t], cur_stream)
        src_ptrs = _make_ptr_array(src_list)
        dst_ptrs = _make_ptr_array(dst_list)
        stream_ptr = get_stream_ptr(cur_stream, device)
        host_refs = [t for t in (*src_list, *dst_list) if t.device.type == "cpu"]

        def _exec(pool: StagingPool) -> None:
            gpu_buf = pool.get_gpu_buf(min_bytes=min_chunk_bytes)
            gpu_buf.record_stream(cur_stream)
            if host_contig_flag == 1:
                host_buf_ptr = ctypes.c_void_p(0)
                host_buf_bytes = 0
            else:
                host_buf = pool.get_host_buf(min_bytes=min_chunk_bytes)
                host_buf_ptr = ctypes.c_void_p(int(host_buf.data_ptr()))
                host_buf_bytes = int(host_buf.numel())

            err = self.lib.ppu_kv_transfer_staged(
                src_ptrs,
                dst_ptrs,
                len(src_list),
                src_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                dst_ids_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                gpu_ids_ptr,
                num_pages,
                page_bytes,
                src_stride,
                dst_stride,
                direction,
                ctypes.c_void_p(int(gpu_buf.data_ptr())),
                int(gpu_buf.numel()),
                host_buf_ptr,
                host_buf_bytes,
                host_contig_flag,
                int(num_host_threads),
                dev_idx,
                stream_ptr,
            )
            check_ppu_err(err, "transfer_pages_staged")

        try:
            if staging_pool is not None:
                with staging_pool.lease(cur_stream) as leased:
                    _exec(leased)
            else:
                slot_pool = self.slot_pool if dev_idx == (self.device.index or 0) else get_staging_slot_pool(dev_idx)
                with slot_pool.lease(cur_stream) as leased:
                    _exec(leased)
        finally:
            if host_refs:
                self.retainer.retain(cur_stream, host_refs)

    def transfer_pages(
        self,
        src_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        dst_tensors: Union[torch.Tensor, Sequence[torch.Tensor]],
        src_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        dst_page_ids: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        mode: str = "auto",
        stream: Optional[torch.cuda.Stream] = None,
        staging_pool: Optional[StagingPool] = None,
    ) -> None:
        if mode == "direct":
            self.transfer_pages_coalesced(
                src_tensors, dst_tensors, src_page_ids, dst_page_ids,
                coalesce_mode=COALESCE_NONE, stream=stream,
            )
            return
        if mode == "coalesced":
            self.transfer_pages_coalesced(
                src_tensors, dst_tensors, src_page_ids, dst_page_ids,
                coalesce_mode=COALESCE_SORT, stream=stream,
            )
            return
        if mode == "staged":
            self.transfer_pages_staged(
                src_tensors, dst_tensors, src_page_ids, dst_page_ids,
                staging_pool=staging_pool, stream=stream,
            )
            return
        if mode != "auto":
            raise ValueError(f"Unknown transfer mode: {mode!r}")

        src_list = [src_tensors] if isinstance(src_tensors, torch.Tensor) else list(src_tensors)
        dst_list = [dst_tensors] if isinstance(dst_tensors, torch.Tensor) else list(dst_tensors)
        _, dev_idx = _infer_direction_and_device(src_list[0], dst_list[0])
        device = torch.device("cuda", dev_idx)
        cur_stream = resolve_stream(stream, device)
        src_ids_np, _, num_p = _prepare_i64_indices(
            src_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        dst_ids_np, _, _ = _prepare_i64_indices(
            dst_page_ids, device=device, transfer_stream=cur_stream, need_host=True
        )
        if num_p == 0:
            return
        assert src_ids_np is not None and dst_ids_np is not None
        if _is_contiguous_np(src_ids_np) and _is_contiguous_np(dst_ids_np):
            self.transfer_pages_coalesced(
                src_list, dst_list, src_ids_np, dst_ids_np,
                coalesce_mode=COALESCE_IN_ORDER, stream=cur_stream,
            )
        else:
            self.transfer_pages_staged(
                src_list, dst_list, src_ids_np, dst_ids_np,
                staging_pool=staging_pool, stream=cur_stream,
            )

    # ------------------------------------------------------------------
    # LMCache-Native multi_layer_kv_transfer & single_layer_kv_transfer
    # ------------------------------------------------------------------
    def multi_layer_kv_transfer(
        self,
        key_value: torch.Tensor,
        paged_kv_caches: Sequence[torch.Tensor],
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        page_buffer_size: int,
        block_size: int,
        direction: int,
        kv_layout: int = LAYOUT_2_NB_BS_NH_HS,
        lmc_layout: int = LMC_LAYOUT_2LTD,
        head_size: int = 0,
        skip_prefix_n_tokens: int = 0,
        block_stride_bytes: int = 0,
        paged_kv_ptrs_device: Optional[torch.Tensor] = None,
        staging_pool: Optional[StagingPool] = None,
        stream: Optional[torch.cuda.Stream] = None,
        validate_slots: bool = True,
        _trusted_prevalidated_slots: bool = False,
    ) -> None:
        """LMCache-native multi-layer KV transfer (KV_2LTD / L2TD <-> paged GPU KV).

        Enforces:
          - Per-layer validation of shape, stride, dtype, device, and page_buffer_size capacity
          - Bounds check `0 <= slot < page_buffer_size` & H2D duplicate slot rejection
          - Exact preservation of `-1` hole positions in host buffers during staged D2H
          - Cross-stream producer->transfer event ordering & zero unnecessary `.cpu()` syncs
        """
        if not key_value.is_contiguous():
            raise ValueError("key_value buffer must be contiguous.")
        if len(paged_kv_caches) == 0:
            return

        if kv_layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            if len(paged_kv_caches) % 2 != 0:
                raise ValueError("SEPARATE_KV layout requires 2 * num_layers tensors [K..., V...].")
            num_layers = len(paged_kv_caches) // 2
        else:
            num_layers = len(paged_kv_caches)

        kv_dim = 1 if kv_layout == LAYOUT_MLA_NB_BS_HS else 2
        if key_value.ndim < 4:
            raise ValueError(
                f"Expected key_value shape [kv_dim, L, T, D] or [L, kv_dim, T, D], got {tuple(key_value.shape)}"
            )
        if lmc_layout == LMC_LAYOUT_2LTD:
            if key_value.shape[0] != kv_dim or key_value.shape[1] != num_layers:
                raise ValueError(
                    f"key_value shape {tuple(key_value.shape)} incompatible with 2LTD (kv_dim={kv_dim}, L={num_layers})"
                )
            num_tokens = int(key_value.shape[2])
        else:
            if key_value.shape[0] != num_layers or key_value.shape[1] != kv_dim:
                raise ValueError(
                    f"key_value shape {tuple(key_value.shape)} incompatible with L2TD (L={num_layers}, kv_dim={kv_dim})"
                )
            num_tokens = int(key_value.shape[2])

        if skip_prefix_n_tokens < 0 or skip_prefix_n_tokens > num_tokens:
            raise ValueError(f"Invalid skip_prefix_n_tokens={skip_prefix_n_tokens} for num_tokens={num_tokens}")
        if num_tokens == 0 or skip_prefix_n_tokens == num_tokens:
            return

        token_elems = int(np.prod(key_value.shape[3:]))
        elem_size = key_value.element_size()
        token_bytes = token_elems * elem_size
        head_bytes = int(head_size) * elem_size

        device, _ = _validate_paged_kv_layers(
            paged_kv_caches,
            kv_layout=kv_layout,
            page_buffer_size=page_buffer_size,
            block_size=block_size,
            expected_dtype=key_value.dtype,
            expected_token_bytes=token_bytes,
            head_size=head_size,
            block_stride_bytes=block_stride_bytes,
        )
        dev_idx = device.index or 0
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        # Keep GPU slot_mapping on GPU (NO unconditional `.cpu()` blocking sync!)
        slots_np, slots_gpu, n_slots = _prepare_i64_indices(
            slot_mapping, device=device, transfer_stream=cur_stream, need_host=False
        )
        if n_slots != num_tokens:
            raise ValueError(f"slot_mapping length {n_slots} != num_tokens {num_tokens}")

        # Always enforce H2D duplicate-slot & OOB validation on public calls!
        # Only internal pre-validated callers (`_trusted_prevalidated_slots=True`) may skip.
        should_validate = (not _trusted_prevalidated_slots) and (
            validate_slots or direction == DIR_H2D
        )
        if should_validate:
            if slots_np is not None:
                _validate_slots_host(
                    slots_np,
                    skip_prefix_n_tokens,
                    page_buffer_size,
                    reject_duplicates=(direction == DIR_H2D),
                )
            elif slots_gpu is not None:
                # Validate directly on GPU (no D2H readback of slot_mapping array!)
                _validate_slots_gpu(
                    slots_gpu,
                    skip_prefix_n_tokens,
                    page_buffer_size,
                    reject_duplicates=(direction == DIR_H2D),
                    stream=cur_stream,
                )

        if slots_gpu is not None:
            d_slots_ptr = ctypes.cast(
                ctypes.c_void_p(int(slots_gpu.data_ptr())), ctypes.POINTER(ctypes.c_int64)
            )
            h_slots_ptr = ctypes.POINTER(ctypes.c_int64)()
        else:
            assert slots_np is not None
            d_slots_ptr = ctypes.POINTER(ctypes.c_int64)()
            h_slots_ptr = slots_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        if paged_kv_ptrs_device is not None:
            if paged_kv_ptrs_device.device != device:
                raise ValueError(f"paged_kv_ptrs_device {paged_kv_ptrs_device.device} != {device}")
            d_ptrs_ptr = ctypes.cast(
                ctypes.c_void_p(int(paged_kv_ptrs_device.data_ptr())),
                ctypes.POINTER(ctypes.c_uint64),
            )
            h_ptrs_arr = None
            h_ptrs_ptr = ctypes.POINTER(ctypes.c_uint64)()
        else:
            h_ptrs_arr = _make_ptr_array(paged_kv_caches)
            h_ptrs_ptr = h_ptrs_arr
            d_ptrs_ptr = ctypes.POINTER(ctypes.c_uint64)()

        _record_stream_cuda_tensors(
            [key_value, *paged_kv_caches, slots_gpu, paged_kv_ptrs_device], cur_stream
        )

        kv_on_device = 1 if key_value.device.type == "cuda" else 0
        # Always skip blocking C++ host-fetch on H2D / direct-GPU (GPU validation or atomic OOB flag guards it!)
        flags = LMC_FLAG_SKIP_HOST_SLOT_FETCH
        stream_ptr = get_stream_ptr(cur_stream, device)

        if kv_on_device:
            err = self.lib.ppu_lmcache_multi_layer_kv_transfer(
                ctypes.c_void_p(int(key_value.data_ptr())),
                1,
                h_ptrs_ptr,
                d_ptrs_ptr,
                num_layers,
                h_slots_ptr,
                d_slots_ptr,
                num_tokens,
                int(skip_prefix_n_tokens),
                token_bytes,
                int(page_buffer_size),
                int(block_size),
                head_bytes,
                int(block_stride_bytes),
                int(direction),
                int(kv_layout),
                int(lmc_layout),
                int(flags),
                ctypes.c_void_p(0),
                0,
                dev_idx,
                stream_ptr,
            )
            check_ppu_err(err, "multi_layer_kv_transfer")
            return

        def _exec_staged(pool: StagingPool) -> None:
            gpu_buf = pool.get_gpu_buf(min_bytes=max(token_bytes, 16))
            gpu_buf.record_stream(cur_stream)
            err = self.lib.ppu_lmcache_multi_layer_kv_transfer(
                ctypes.c_void_p(int(key_value.data_ptr())),
                0,
                h_ptrs_ptr,
                d_ptrs_ptr,
                num_layers,
                h_slots_ptr,
                d_slots_ptr,
                num_tokens,
                int(skip_prefix_n_tokens),
                token_bytes,
                int(page_buffer_size),
                int(block_size),
                head_bytes,
                int(block_stride_bytes),
                int(direction),
                int(kv_layout),
                int(lmc_layout),
                int(flags),
                ctypes.c_void_p(int(gpu_buf.data_ptr())),
                int(gpu_buf.numel()),
                dev_idx,
                stream_ptr,
            )
            check_ppu_err(err, "multi_layer_kv_transfer")

        try:
            if staging_pool is not None:
                with staging_pool.lease(cur_stream) as leased:
                    _exec_staged(leased)
            else:
                slot_pool = self.slot_pool if dev_idx == (self.device.index or 0) else get_staging_slot_pool(dev_idx)
                with slot_pool.lease(cur_stream) as leased:
                    _exec_staged(leased)
        finally:
            self.retainer.retain(cur_stream, key_value)

    def single_layer_kv_transfer(
        self,
        lmc_layer_kv: torch.Tensor,
        paged_kv_layer: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        slot_mapping: Union[torch.Tensor, np.ndarray, Sequence[int]],
        *,
        page_buffer_size: int,
        block_size: int,
        direction: int,
        kv_layout: int = LAYOUT_2_NB_BS_NH_HS,
        head_size: int = 0,
        token_major: bool = False,
        block_stride_bytes: int = 0,
        staging_pool: Optional[StagingPool] = None,
        stream: Optional[torch.cuda.Stream] = None,
        validate_slots: bool = True,
        _trusted_prevalidated_slots: bool = False,
    ) -> None:
        """LMCache-native single-layer KV transfer ([kv_dim, T, D] or [T, kv_dim, D] <-> paged KV)."""
        if not lmc_layer_kv.is_contiguous():
            raise ValueError("lmc_layer_kv must be contiguous.")

        kv_dim = 1 if kv_layout == LAYOUT_MLA_NB_BS_HS else 2
        if isinstance(paged_kv_layer, tuple):
            p0, p1 = paged_kv_layer
            layer_list = [p0, p1]
            ptr0, ptr1 = int(p0.data_ptr()), int(p1.data_ptr())
        else:
            layer_list = [paged_kv_layer]
            ptr0, ptr1 = int(paged_kv_layer.data_ptr()), 0

        if token_major:
            num_tokens = int(lmc_layer_kv.shape[0])
            if int(lmc_layer_kv.shape[1]) != kv_dim:
                raise ValueError(f"token_major expects shape [T, {kv_dim}, ...], got {tuple(lmc_layer_kv.shape)}")
        else:
            if int(lmc_layer_kv.shape[0]) != kv_dim:
                raise ValueError(f"kv_major expects shape [{kv_dim}, T, ...], got {tuple(lmc_layer_kv.shape)}")
            num_tokens = int(lmc_layer_kv.shape[1])

        if num_tokens == 0:
            return

        token_elems = int(np.prod(lmc_layer_kv.shape[2:]))
        elem_size = lmc_layer_kv.element_size()
        token_bytes = token_elems * elem_size
        head_bytes = int(head_size) * elem_size

        device, _ = _validate_paged_kv_layers(
            layer_list,
            kv_layout=kv_layout,
            page_buffer_size=page_buffer_size,
            block_size=block_size,
            expected_dtype=lmc_layer_kv.dtype,
            expected_token_bytes=token_bytes,
            head_size=head_size,
            block_stride_bytes=block_stride_bytes,
        )
        dev_idx = device.index or 0
        cur_stream = resolve_stream(stream, device)
        order_producer_to_transfer_stream(cur_stream, device)

        slots_np, slots_gpu, n_slots = _prepare_i64_indices(
            slot_mapping, device=device, transfer_stream=cur_stream, need_host=False
        )
        if n_slots != num_tokens:
            raise ValueError(f"slot_mapping length {n_slots} != num_tokens {num_tokens}")

        should_validate = (not _trusted_prevalidated_slots) and (
            validate_slots or direction == DIR_H2D
        )
        if should_validate:
            if slots_np is not None:
                _validate_slots_host(
                    slots_np, 0, page_buffer_size, reject_duplicates=(direction == DIR_H2D)
                )
            elif slots_gpu is not None:
                _validate_slots_gpu(
                    slots_gpu,
                    0,
                    page_buffer_size,
                    reject_duplicates=(direction == DIR_H2D),
                    stream=cur_stream,
                )

        if slots_gpu is not None:
            d_slots_ptr = ctypes.cast(
                ctypes.c_void_p(int(slots_gpu.data_ptr())), ctypes.POINTER(ctypes.c_int64)
            )
            h_slots_ptr = ctypes.POINTER(ctypes.c_int64)()
        else:
            assert slots_np is not None
            d_slots_ptr = ctypes.POINTER(ctypes.c_int64)()
            h_slots_ptr = slots_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))

        _record_stream_cuda_tensors([lmc_layer_kv, *layer_list, slots_gpu], cur_stream)

        kv_on_device = 1 if lmc_layer_kv.device.type == "cuda" else 0
        flags = LMC_FLAG_SKIP_HOST_SLOT_FETCH
        stream_ptr = get_stream_ptr(cur_stream, device)

        if kv_on_device:
            err = self.lib.ppu_lmcache_single_layer_kv_transfer(
                ctypes.c_void_p(int(lmc_layer_kv.data_ptr())),
                1,
                ptr0,
                ptr1,
                h_slots_ptr,
                d_slots_ptr,
                num_tokens,
                token_bytes,
                int(page_buffer_size),
                int(block_size),
                head_bytes,
                int(block_stride_bytes),
                int(direction),
                int(kv_layout),
                1 if token_major else 0,
                int(flags),
                ctypes.c_void_p(0),
                0,
                dev_idx,
                stream_ptr,
            )
            check_ppu_err(err, "single_layer_kv_transfer")
            return

        def _exec_staged(pool: StagingPool) -> None:
            min_bytes = (kv_dim * token_bytes) if token_major else token_bytes
            gpu_buf = pool.get_gpu_buf(min_bytes=max(min_bytes, 16))
            gpu_buf.record_stream(cur_stream)
            err = self.lib.ppu_lmcache_single_layer_kv_transfer(
                ctypes.c_void_p(int(lmc_layer_kv.data_ptr())),
                0,
                ptr0,
                ptr1,
                h_slots_ptr,
                d_slots_ptr,
                num_tokens,
                token_bytes,
                int(page_buffer_size),
                int(block_size),
                head_bytes,
                int(block_stride_bytes),
                int(direction),
                int(kv_layout),
                1 if token_major else 0,
                int(flags),
                ctypes.c_void_p(int(gpu_buf.data_ptr())),
                int(gpu_buf.numel()),
                dev_idx,
                stream_ptr,
            )
            check_ppu_err(err, "single_layer_kv_transfer")

        try:
            if staging_pool is not None:
                with staging_pool.lease(cur_stream) as leased:
                    _exec_staged(leased)
            else:
                slot_pool = self.slot_pool if dev_idx == (self.device.index or 0) else get_staging_slot_pool(dev_idx)
                with slot_pool.lease(cur_stream) as leased:
                    _exec_staged(leased)
        finally:
            self.retainer.retain(cur_stream, lmc_layer_kv)


# ============================================================================
# Mode C: AsyncLayerwiseKVPrefetcher (Persistent Cross-Call Slot Fences!)
# ============================================================================
class AsyncLayerwiseKVPrefetcher:
    """
    Double-buffered layer-wise H2D Prefetch & D2H Offload pipeline for PPU-ZW810E.

    Preserves compute-stream and DMA-stream slot fences (`_slot_fence_pending`) across
    consecutive `run_prefetch_pipeline` / `run_offload_pipeline` calls so a back-to-back
    prefetch can NEVER overwrite a ping-pong staging slot while the previous call's
    compute stream is still reading it!
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks_per_req: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: Union[int, torch.device] = 0,
        dma_stream: Optional[torch.cuda.Stream] = None,
        engine: Optional[PPUKVCacheEngine] = None,
    ):
        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks_per_req)
        self.block_size = int(block_size)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = resolve_device(device)
        self.engine = engine if engine is not None else PPUKVCacheEngine(device=self.device)

        with torch.cuda.device(self.device):
            self.dma_stream = (
                resolve_stream(dma_stream, self.device)
                if dma_stream is not None
                else torch.cuda.Stream(device=self.device)
            )
            slot_shape = (2, self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim)
            self.gpu_staging: List[torch.Tensor] = [
                torch.empty(slot_shape, dtype=dtype, device=self.device),
                torch.empty(slot_shape, dtype=dtype, device=self.device),
            ]
            self.dma_ready_events: List[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_layers)
            ]
            self.slot_free_events: List[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False) for _ in range(2)
            ]
            self.kv_produced_events: List[torch.cuda.Event] = [
                torch.cuda.Event(enable_timing=False) for _ in range(self.num_layers)
            ]
        # Persistent fences: NEVER blindly cleared between consecutive calls (Fix #7)!
        self._slot_fence_pending: List[bool] = [False, False]

    def synchronize(self) -> None:
        """Synchronize DMA stream and all pending slot fences."""
        with torch.cuda.device(self.device):
            self.dma_stream.synchronize()
            for slot in range(2):
                if self._slot_fence_pending[slot]:
                    self.slot_free_events[slot].synchronize()
                    self._slot_fence_pending[slot] = False

    def reset(self) -> None:
        """No-op for fence safety: live slot fences are preserved across calls.
        Call `synchronize()` if you explicitly want to drain and reset fences.
        """
        return

    def release(self) -> None:
        self.synchronize()
        self.gpu_staging.clear()

    def prefetch_layer_async(
        self,
        layer_idx: int,
        host_kv_layer: torch.Tensor,
        host_block_start: int = 0,
    ) -> None:
        slot = layer_idx & 1
        with torch.cuda.device(self.device), torch.cuda.stream(self.dma_stream):
            if self._slot_fence_pending[slot]:
                self.dma_stream.wait_event(self.slot_free_events[slot])
            if host_block_start == 0 and host_kv_layer.shape[1] == self.num_blocks:
                self.gpu_staging[slot].copy_(host_kv_layer, non_blocking=True)
            else:
                src_slice = host_kv_layer[:, host_block_start : host_block_start + self.num_blocks]
                self.gpu_staging[slot][0].copy_(src_slice[0], non_blocking=True)
                self.gpu_staging[slot][1].copy_(src_slice[1], non_blocking=True)
            self.dma_ready_events[layer_idx].record(self.dma_stream)

    def wait_layer_ready(
        self,
        layer_idx: int,
        compute_stream: Optional[torch.cuda.Stream] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cs = resolve_stream(compute_stream, self.device)
        cs.wait_event(self.dma_ready_events[layer_idx])
        slot = layer_idx & 1
        return self.gpu_staging[slot][0], self.gpu_staging[slot][1]

    def release_slot(
        self,
        layer_idx: int,
        compute_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        cs = resolve_stream(compute_stream, self.device)
        slot = layer_idx & 1
        with torch.cuda.device(self.device):
            self.slot_free_events[slot].record(cs)
            self._slot_fence_pending[slot] = True

    def run_prefetch_pipeline(
        self,
        host_kv_layers: Sequence[torch.Tensor],
        layer_compute_fn: Callable[[int, torch.Tensor, torch.Tensor], None],
        *,
        gpu_paged_kv_layers: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        dst_page_ids_h: Optional[Union[np.ndarray, Sequence[int], torch.Tensor]] = None,
        dst_page_ids_d: Optional[torch.Tensor] = None,
        compute_stream: Optional[torch.cuda.Stream] = None,
        overlap: bool = True,
    ) -> None:
        if len(host_kv_layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} host KV layers, got {len(host_kv_layers)}")
        cs = resolve_stream(compute_stream, self.device)
        scatter_mode = gpu_paged_kv_layers is not None
        if scatter_mode and dst_page_ids_h is None and dst_page_ids_d is None:
            raise ValueError("dst_page_ids_h or dst_page_ids_d required when gpu_paged_kv_layers is set")

        if not overlap:
            for layer_idx in range(self.num_layers):
                slot = layer_idx & 1
                with torch.cuda.device(self.device), torch.cuda.stream(cs):
                    if self._slot_fence_pending[slot]:
                        cs.wait_event(self.slot_free_events[slot])
                    self.gpu_staging[slot].copy_(host_kv_layers[layer_idx], non_blocking=True)
                    if scatter_mode:
                        k_dst, v_dst = gpu_paged_kv_layers[layer_idx]
                        self.engine.gpu_scatter_pages(
                            [k_dst, v_dst],
                            self.gpu_staging[slot],
                            dst_page_ids_h if dst_page_ids_h is not None else dst_page_ids_d,
                            dst_page_ids_device=dst_page_ids_d,
                            stream=cs,
                        )
                        self.release_slot(layer_idx, compute_stream=cs)
                        layer_compute_fn(layer_idx, k_dst, v_dst)
                    else:
                        layer_compute_fn(
                            layer_idx, self.gpu_staging[slot][0], self.gpu_staging[slot][1]
                        )
                        self.release_slot(layer_idx, compute_stream=cs)
            return

        # Double-buffered async H2D overlap pipeline (preserves fences across consecutive calls!)
        self.prefetch_layer_async(0, host_kv_layers[0])

        for layer_idx in range(self.num_layers):
            if layer_idx + 1 < self.num_layers:
                self.prefetch_layer_async(layer_idx + 1, host_kv_layers[layer_idx + 1])

            with torch.cuda.device(self.device), torch.cuda.stream(cs):
                k_slot, v_slot = self.wait_layer_ready(layer_idx, compute_stream=cs)
                if scatter_mode:
                    k_dst, v_dst = gpu_paged_kv_layers[layer_idx]
                    self.engine.gpu_scatter_pages(
                        [k_dst, v_dst],
                        self.gpu_staging[layer_idx & 1],
                        dst_page_ids_h if dst_page_ids_h is not None else dst_page_ids_d,
                        dst_page_ids_device=dst_page_ids_d,
                        stream=cs,
                    )
                    self.release_slot(layer_idx, compute_stream=cs)
                    layer_compute_fn(layer_idx, k_dst, v_dst)
                else:
                    layer_compute_fn(layer_idx, k_slot, v_slot)
                    self.release_slot(layer_idx, compute_stream=cs)

    def run_offload_pipeline(
        self,
        gpu_kv_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        host_kv_layers: Sequence[torch.Tensor],
        layer_compute_fn: Callable[[int, torch.Tensor, torch.Tensor], None],
        *,
        src_page_ids_h: Optional[Union[np.ndarray, Sequence[int], torch.Tensor]] = None,
        src_page_ids_d: Optional[torch.Tensor] = None,
        compute_stream: Optional[torch.cuda.Stream] = None,
        overlap: bool = True,
    ) -> None:
        if len(gpu_kv_layers) != self.num_layers or len(host_kv_layers) != self.num_layers:
            raise ValueError("gpu_kv_layers and host_kv_layers must have length num_layers")
        cs = resolve_stream(compute_stream, self.device)
        scattered = (src_page_ids_h is not None) or (src_page_ids_d is not None)

        if not overlap:
            for layer_idx in range(self.num_layers):
                slot = layer_idx & 1
                k_src, v_src = gpu_kv_layers[layer_idx]
                with torch.cuda.device(self.device), torch.cuda.stream(cs):
                    layer_compute_fn(layer_idx, k_src, v_src)
                    if scattered:
                        if self._slot_fence_pending[slot]:
                            cs.wait_event(self.slot_free_events[slot])
                        self.engine.gpu_gather_pages(
                            self.gpu_staging[slot],
                            [k_src, v_src],
                            src_page_ids_h if src_page_ids_h is not None else src_page_ids_d,
                            src_page_ids_device=src_page_ids_d,
                            stream=cs,
                        )
                        host_kv_layers[layer_idx].copy_(self.gpu_staging[slot], non_blocking=True)
                        self.release_slot(layer_idx, compute_stream=cs)
                    else:
                        host_kv_layers[layer_idx][0].copy_(k_src, non_blocking=True)
                        host_kv_layers[layer_idx][1].copy_(v_src, non_blocking=True)
            return

        for layer_idx in range(self.num_layers):
            slot = layer_idx & 1
            k_src, v_src = gpu_kv_layers[layer_idx]
            with torch.cuda.device(self.device), torch.cuda.stream(cs):
                layer_compute_fn(layer_idx, k_src, v_src)
                if scattered:
                    if self._slot_fence_pending[slot]:
                        cs.wait_event(self.slot_free_events[slot])
                    self.engine.gpu_gather_pages(
                        self.gpu_staging[slot],
                        [k_src, v_src],
                        src_page_ids_h if src_page_ids_h is not None else src_page_ids_d,
                        src_page_ids_device=src_page_ids_d,
                        stream=cs,
                    )
                self.kv_produced_events[layer_idx].record(cs)

            with torch.cuda.device(self.device), torch.cuda.stream(self.dma_stream):
                self.dma_stream.wait_event(self.kv_produced_events[layer_idx])
                if scattered:
                    host_kv_layers[layer_idx].copy_(self.gpu_staging[slot], non_blocking=True)
                    self.slot_free_events[slot].record(self.dma_stream)
                    self._slot_fence_pending[slot] = True
                else:
                    host_kv_layers[layer_idx][0].copy_(k_src, non_blocking=True)
                    host_kv_layers[layer_idx][1].copy_(v_src, non_blocking=True)

        cs.wait_stream(self.dma_stream)
