"""Python ctypes bridge to standalone libtent_barex_ppu.so (TENT BarexTransport core)."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import itertools
import os
import queue
import socket
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

DEFAULT_MAX_VRAM_MR_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB vsolar_0 cap
DEFAULT_MAX_CPU_MR_CHUNK_BYTES = 64 * 1024 * 1024

OP_READ = 0
OP_WRITE = 1


class TentBarexError(RuntimeError):
    """Raised when a Barex RDMA / MR operation fails cleanly."""


class TentBarexQuarantinedError(TentBarexError):
    """Raised when a failed registration rollback leaves a live quarantined MR.

    Callers passing raw pointers via register_buffer() MUST NOT free the
    backing memory while its MR remains quarantined.
    """

    def __init__(
        self,
        message: str,
        *,
        addr: int,
        length: int,
        quarantined: bool = True,
    ) -> None:
        super().__init__(message)
        self.addr = int(addr)
        self.length = int(length)
        self.quarantined = bool(quarantined)


class _TentBarexChunkC(ctypes.Structure):
    _fields_ = [
        ("addr", ctypes.c_uint64),
        ("length", ctypes.c_uint64),
        ("lkey", ctypes.c_uint32),
        ("rkey", ctypes.c_uint32),
        ("nic_id", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class MrChunkInfo:
    addr: int
    length: int
    lkey: int
    rkey: int
    nic_id: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "addr": self.addr,
            "length": self.length,
            "lkey": self.lkey,
            "rkey": self.rkey,
            "nic_id": self.nic_id,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, int]) -> "MrChunkInfo":
        return cls(
            addr=int(d["addr"]),
            length=int(d["length"]),
            lkey=int(d.get("lkey", 0)),
            rkey=int(d["rkey"]),
            nic_id=int(d.get("nic_id", 0)),
        )


@dataclass(frozen=True)
class BufferHandle:
    buf_id: int
    base_addr: int
    total_length: int
    is_gpu: bool
    device_id: int
    chunks: Tuple[MrChunkInfo, ...]

    def to_remote_meta(self) -> Dict[str, object]:
        return {
            "buf_id": self.buf_id,
            "base_addr": self.base_addr,
            "total_length": self.total_length,
            "is_gpu": self.is_gpu,
            "chunks": [
                {
                    "addr": c.addr,
                    "length": c.length,
                    "rkey": c.rkey,
                    "nic_id": c.nic_id,
                }
                for c in self.chunks
            ],
        }


def _digest_so_filename(digest: Optional[str] = None) -> str:
    d = digest if digest is not None else _compute_source_digest()
    return f"libtent_barex_ppu_{d[:16]}.so"


def default_so_path(digest: Optional[str] = None) -> Path:
    env_path = os.environ.get("TENT_BAREX_SO")
    if env_path:
        return Path(env_path)
    pkg_dir = Path(__file__).resolve().parent
    return pkg_dir / _digest_so_filename(digest)


def _source_files() -> List[Path]:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "csrc" / "tent_barex_engine.h",
        pkg_dir / "csrc" / "tent_barex_engine.cpp",
        pkg_dir / "scripts" / "build_and_test.sh",
    ]
    return [p for p in candidates if p.is_file()]


def _compute_source_digest() -> str:
    h = hashlib.sha256()
    for src in _source_files():
        h.update(src.name.encode("utf-8"))
        h.update(b"\0")
        h.update(src.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _is_so_stale(so_path: Path, digest: Optional[str] = None) -> bool:
    """Return True if C++ sources are newer than so_path or filename is untagged."""
    try:
        so_mtime = so_path.stat().st_mtime
    except OSError:
        return True
    for src in _source_files():
        try:
            if src.stat().st_mtime > so_mtime:
                return True
        except OSError:
            continue
    cur_digest = digest if digest is not None else _compute_source_digest()
    if not so_path.name.startswith(f"libtent_barex_ppu_{cur_digest[:16]}"):
        return True
    return False


def build_shared_library(out_path: Optional[Path] = None) -> Path:
    """Atomically build digest-tagged libtent_barex_ppu_<sha16>.so with embedded SHA-256."""
    pkg_dir = Path(__file__).resolve().parent
    csrc_dir = pkg_dir / "csrc"
    src_cpp = csrc_dir / "tent_barex_engine.cpp"
    digest = _compute_source_digest()
    target = Path(out_path) if out_path else (pkg_dir / _digest_so_filename(digest))
    target.parent.mkdir(parents=True, exist_ok=True)

    cuda_inc = os.environ.get("CUDA_HOME", "/usr/local/PPU_SDK/CUDA_SDK") + "/include"
    cuda_lib = os.environ.get("CUDA_HOME", "/usr/local/PPU_SDK/CUDA_SDK") + "/lib64"

    cmd = [
        "g++",
        "-O2",
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-DCMAKE_INCLUDE=1",
        f'-DTENT_BAREX_SOURCE_SHA256="{digest}"',
        f"-I{csrc_dir}",
        "-I/usr/include",
        f"-I{cuda_inc}",
        str(src_cpp),
        "-L/usr/lib",
        "-L/usr/lib64",
        f"-L{cuda_lib}",
        f"-Wl,-rpath,{cuda_lib}:/usr/lib:/usr/lib64",
        "-laccl_barex",
        "-libverbs",
        "-lcudart",
        "-lcuda",
        "-lpthread",
        "-o",
    ]
    nonce = f"{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
    tmp_so = target.with_name(f".{target.name}.tmp.{nonce}")
    try:
        subprocess.run(cmd + [str(tmp_so)], check=True)
        os.replace(tmp_so, target)
    except BaseException:
        try:
            tmp_so.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def get_primary_ipv4(allow_loopback_fallback: bool = True) -> str:
    """Return a non-loopback local IPv4 address (matching Barex/vsolar_0 GID1).

    In 2-node mode (allow_loopback_fallback=False), never silently fall back to
    127.0.0.1 — raise TentBarexError so cross-node launches fail clearly.
    """
    env_ip = os.environ.get("BAREX_BIND_IP", "").strip()
    if env_ip:
        if not allow_loopback_fallback and env_ip.startswith("127."):
            raise TentBarexError(
                f"BAREX_BIND_IP={env_ip!r} is a loopback address and cannot be "
                "used in 2-node Barex mode"
            )
        return env_ip

    for cmd in (
        ["ip", "-4", "-o", "addr", "show", "dev", "eth0"],
        ["ip", "-4", "-o", "addr", "show", "scope", "global"],
    ):
        try:
            out = subprocess.check_output(
                cmd,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for token in out.split():
                if "/" in token and token[0].isdigit():
                    cand = token.split("/")[0]
                    if not cand.startswith("127."):
                        return cand
        except Exception:
            pass

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            cand = s.getsockname()[0]
            if cand and not cand.startswith("127."):
                return cand
    except Exception:
        pass

    if allow_loopback_fallback:
        return "127.0.0.1"
    raise TentBarexError(
        "No non-loopback IPv4 address found for 2-node Barex RDMA; "
        "set BAREX_BIND_IP to the node's routable NIC IP"
    )


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.tent_barex_create.argtypes = [
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_create.restype = ctypes.c_void_p

    lib.tent_barex_destroy.argtypes = [ctypes.c_void_p]
    lib.tent_barex_destroy.restype = ctypes.c_int

    lib.tent_barex_build_sha256.argtypes = []
    lib.tent_barex_build_sha256.restype = ctypes.c_char_p

    lib.tent_barex_listen_port.argtypes = [ctypes.c_void_p]
    lib.tent_barex_listen_port.restype = ctypes.c_int

    lib.tent_barex_device_name.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_device_name.restype = ctypes.c_int

    lib.tent_barex_is_vmm_ptr.argtypes = [ctypes.c_uint64]
    lib.tent_barex_is_vmm_ptr.restype = ctypes.c_int

    lib.tent_barex_register_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_register_buffer.restype = ctypes.c_int

    lib.tent_barex_is_range_quarantined.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.tent_barex_is_range_quarantined.restype = ctypes.c_int

    lib.tent_barex_get_buffer_chunks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.POINTER(_TentBarexChunkC),
        ctypes.c_size_t,
    ]
    lib.tent_barex_get_buffer_chunks.restype = ctypes.c_int

    lib.tent_barex_unregister_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_unregister_buffer.restype = ctypes.c_int

    lib.tent_barex_raw_reg_probe.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_raw_reg_probe.restype = ctypes.c_int

    lib.tent_barex_connect_peer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_connect_peer.restype = ctypes.c_int

    lib.tent_barex_disconnect_peer.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.tent_barex_disconnect_peer.restype = None

    lib.tent_barex_register_remote_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(_TentBarexChunkC),
        ctypes.c_size_t,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_register_remote_buffer.restype = ctypes.c_int

    lib.tent_barex_unregister_remote_buffer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    ]
    lib.tent_barex_unregister_remote_buffer.restype = None

    lib.tent_barex_transfer_sync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_transfer_sync.restype = ctypes.c_int

    lib.tent_barex_transfer_batch_sync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.tent_barex_transfer_batch_sync.restype = ctypes.c_int

    return lib


_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_LIB_DIGEST: Optional[str] = None
_CACHED_LIB_PATH: Optional[Path] = None
_LOADED_SO_PATHS: set[str] = set()
_REBUILD_NONCE: int = 0
_LIB_LOAD_LOCK = threading.Lock()

# Zero-allocation module-level root holding each active bridge's
# `_registered_tensors` dict keyed by a monotonic sequence number (never
# `id(self)`, so GC address reuse can never overwrite an undrained bridge's
# tensor root). Entries are removed ONLY after `tent_barex_destroy()` strictly
# confirms `rc == 0`.
_BRIDGE_SEQ = itertools.count(1)
_ACTIVE_BRIDGE_TENSORS_LOCK = threading.Lock()
_ACTIVE_BRIDGE_TENSORS: Dict[int, Dict[Tuple[int, int], object]] = {}

# Module-level quarantine holding strong references to rollback-failed tensors
# and (best-effort) tensors from undrained close() for backward-compatible
# inspection alongside `_ACTIVE_BRIDGE_TENSORS`.
_GLOBAL_QUARANTINED_TENSORS_LOCK = threading.Lock()
_GLOBAL_QUARANTINED_TENSORS: List[object] = []

# Single pre-started module-level daemon teardown thread consuming a C-level
# queue.SimpleQueue so close() performs an atomic C enqueue instead of spawning
# a per-close() Thread (immune to process SIGINT and Thread.start() races).
_TEARDOWN_QUEUE: "queue.SimpleQueue[Tuple[object, object]]" = (
    queue.SimpleQueue()
)
_TEARDOWN_INIT_LOCK = threading.Lock()
_TEARDOWN_THREAD: Optional[threading.Thread] = None
# Single-element mutable box updated alongside _TEARDOWN_THREAD and bound onto
# every TentBarexBridge instance so close() always observes the live singleton
# worker (even after recovery) with ZERO module-global lookups.
_TEARDOWN_THREAD_BOX: List[Optional[threading.Thread]] = [None]
_CREATE_OP = object()
_DESTROY_HANDLE_OP = object()


def _as_exact_int(val: object) -> int:
    """Coerce val to exact built-in int (never a subclass with _as_parameter_)."""
    v = int(val)  # type: ignore[arg-type]
    return v if type(v) is int else int.__new__(int, v)


def _as_exact_utf8_bytes(val: object) -> bytes:
    """Coerce val to exact built-in UTF-8 bytes (never a subclass with _as_parameter_)."""
    raw = val.encode("utf-8")  # type: ignore[attr-defined]
    return raw if type(raw) is bytes else bytes(memoryview(raw))


def _destroy_create_state_handle(state: Dict[str, object]) -> None:
    """Atomically claim and destroy any handle still stored in create_state/bridge."""
    bridge = state["bridge"]
    h = None
    with state["lock"]:  # type: ignore[union-attr]
        state["cancelled"] = True
        with bridge._lifecycle_cond:  # type: ignore[attr-defined]
            if bridge._closed_done or bridge._destroying:  # type: ignore[attr-defined]
                state["handle"] = None
                return
            h = state["handle"]
            if h is None:
                h = bridge._handle  # type: ignore[attr-defined]
            state["handle"] = None
            if h:
                bridge._handle = None  # type: ignore[attr-defined]
                bridge._closing = True  # type: ignore[attr-defined]
                bridge._closed = True  # type: ignore[attr-defined]
                bridge._teardown_committed = True  # type: ignore[attr-defined]
                bridge._destroying = True  # type: ignore[attr-defined]
    if h:
        rc = None
        try:
            rc = bridge._int_fn(state["destroy_fn"](h))  # type: ignore[attr-defined, operator]
        except BaseException:
            pass
        finally:
            if rc == 0:
                with bridge._active_tensors_lock:  # type: ignore[attr-defined]
                    bridge._active_tensors_map.pop(bridge._bridge_seq, None)  # type: ignore[attr-defined]
            with bridge._lifecycle_cond:  # type: ignore[attr-defined]
                bridge._destroying = False  # type: ignore[attr-defined]
                if rc != 0:
                    bridge._close_error = bridge._timeout_error  # type: ignore[attr-defined]
                bridge._closed_done = True  # type: ignore[attr-defined]
                bridge._lifecycle_cond.notify_all()  # type: ignore[attr-defined]


def _run_worker_create(state: Dict[str, object]) -> None:
    """Execute native tent_barex_create() on the non-main worker thread (immune to SIGINT)."""
    bridge = state.get("bridge")
    with state["lock"]:  # type: ignore[union-attr]
        if state["cancelled"]:
            state["done"].set()  # type: ignore[union-attr]
            return
    inserted_active = False
    h = None
    exc_obj: Optional[BaseException] = None
    try:
        if bridge is not None:
            with bridge._active_tensors_lock:  # type: ignore[attr-defined]
                bridge._active_tensors_map[bridge._bridge_seq] = (  # type: ignore[attr-defined]
                    bridge._registered_tensors  # type: ignore[attr-defined]
                )
            inserted_active = True
        h = state["create_fn"](*state["args"])  # type: ignore[operator]
    except BaseException as exc:
        exc_obj = exc
    destroy_handle = None
    pop_before_done = False
    with state["lock"]:  # type: ignore[union-attr]
        if state["cancelled"]:
            destroy_handle = h
            if not h and inserted_active:
                pop_before_done = True
        else:
            state["handle"] = h
            state["exc"] = exc_obj
            if h:
                if bridge is not None:
                    # Attach directly onto bridge on the non-main worker so even
                    # if a second SIGINT aborts __init__ before _DESTROY_HANDLE_OP
                    # is enqueued, bridge.__del__() still destroys bridge._handle!
                    with bridge._lifecycle_cond:  # type: ignore[attr-defined]
                        bridge._handle = h  # type: ignore[attr-defined]
                        bridge._closed = False  # type: ignore[attr-defined]
                        bridge._closed_done = False  # type: ignore[attr-defined]
            elif inserted_active:
                pop_before_done = True
    if pop_before_done and bridge is not None:
        with bridge._active_tensors_lock:  # type: ignore[attr-defined]
            bridge._active_tensors_map.pop(bridge._bridge_seq, None)  # type: ignore[attr-defined]
    state["done"].set()  # type: ignore[union-attr]
    if destroy_handle:
        rc = None
        try:
            raw_rc = state["destroy_fn"](destroy_handle)  # type: ignore[operator]
            rc = bridge._int_fn(raw_rc) if bridge is not None else int(raw_rc)  # type: ignore[attr-defined]
        except BaseException:
            pass
        if rc == 0 and inserted_active and bridge is not None:
            with bridge._active_tensors_lock:  # type: ignore[attr-defined]
                bridge._active_tensors_map.pop(bridge._bridge_seq, None)  # type: ignore[attr-defined]


def _teardown_worker_loop(
    q: "queue.SimpleQueue[Tuple[object, object]]",
) -> None:
    my_thread = threading.current_thread()
    with _TEARDOWN_INIT_LOCK:
        if _TEARDOWN_THREAD is not my_thread:
            return
    del my_thread
    while True:
        item = q.get()
        if item is None:
            return
        first, second = item
        try:
            if first is _CREATE_OP:
                _run_worker_create(second)  # type: ignore[arg-type]
            elif first is _DESTROY_HANDLE_OP:
                _destroy_create_state_handle(second)  # type: ignore[arg-type]
            else:
                first._run_teardown(second)  # type: ignore[attr-defined]
        except BaseException:
            pass
        finally:
            # Release all references before blocking on q.get() so the idle
            # worker never retains the last closed bridge or create state.
            first = None
            second = None
            item = None


def _ensure_teardown_thread() -> threading.Thread:
    global _TEARDOWN_THREAD
    with _TEARDOWN_INIT_LOCK:
        if _TEARDOWN_THREAD is not None and _TEARDOWN_THREAD.is_alive():
            _TEARDOWN_THREAD_BOX[0] = _TEARDOWN_THREAD
            return _TEARDOWN_THREAD
        t = threading.Thread(
            target=_teardown_worker_loop,
            args=(_TEARDOWN_QUEUE,),
            daemon=True,
            name="tent-barex-teardown",
        )
        _TEARDOWN_THREAD = t
        _TEARDOWN_THREAD_BOX[0] = t
        try:
            t.start()
        except RuntimeError:
            # Only clear if the OS refused to start the thread; never clear on
            # KeyboardInterrupt because the thread may already be running.
            if t.ident is None and _TEARDOWN_THREAD is t:
                _TEARDOWN_THREAD = None
                _TEARDOWN_THREAD_BOX[0] = None
            raise
        return t


def _record_loaded_so_path(path: Path) -> None:
    _LOADED_SO_PATHS.add(str(path))
    try:
        _LOADED_SO_PATHS.add(str(path.resolve()))
    except OSError:
        pass


def _is_already_loaded(path: Path) -> bool:
    if str(path) in _LOADED_SO_PATHS:
        return True
    try:
        return str(path.resolve()) in _LOADED_SO_PATHS
    except OSError:
        return False


def _pick_fresh_so_path(base_path: Path, digest: str) -> Path:
    """Return a digest-tagged path that has never been dlopen'd in this process."""
    global _REBUILD_NONCE
    cand = base_path.with_name(_digest_so_filename(digest))
    while _is_already_loaded(cand):
        _REBUILD_NONCE += 1
        cand = base_path.with_name(
            f"libtent_barex_ppu_{digest[:16]}_r{_REBUILD_NONCE}.so"
        )
    return cand


def _check_embedded_sha256(lib: object, expected_sha: str) -> Tuple[bool, str]:
    """Verify lib.tent_barex_build_sha256() matches expected_sha."""
    fn = getattr(lib, "tent_barex_build_sha256", None)
    if fn is None:
        return False, "<missing>"
    raw_sha = fn()
    embedded = (
        raw_sha.decode("utf-8", "replace")
        if isinstance(raw_sha, (bytes, bytearray))
        else str(raw_sha or "")
    )
    return embedded == expected_sha, embedded


def load_library(so_path: Optional[Path] = None, auto_build: bool = True) -> ctypes.CDLL:
    global _CACHED_LIB, _CACHED_LIB_DIGEST, _CACHED_LIB_PATH
    with _LIB_LOAD_LOCK:
        digest = _compute_source_digest()
        if so_path is None:
            target = default_so_path(digest)
            if (
                _CACHED_LIB is not None
                and _CACHED_LIB_DIGEST == digest
                and _CACHED_LIB_PATH is not None
                and _CACHED_LIB_PATH.is_file()
                and not _is_so_stale(_CACHED_LIB_PATH, digest)
                and (
                    _CACHED_LIB_PATH == target
                    or _CACHED_LIB_PATH.name.startswith(
                        f"libtent_barex_ppu_{digest[:16]}"
                    )
                )
            ):
                ok_cached, _ = _check_embedded_sha256(_CACHED_LIB, digest)
                if ok_cached:
                    return _CACHED_LIB
            path = target
        else:
            path = Path(so_path)

        if not path.is_file():
            if not auto_build:
                # Fallback to untagged libtent_barex_ppu.so when auto_build=False.
                legacy = Path(__file__).resolve().parent / "libtent_barex_ppu.so"
                if so_path is None and legacy.is_file():
                    path = legacy
                else:
                    raise FileNotFoundError(
                        f"libtent_barex_ppu.so not found at {path}"
                    )
            else:
                path = build_shared_library(_pick_fresh_so_path(path, digest))
        elif auto_build and _is_so_stale(path, digest):
            # Never rebuild to an already-dlopen'd filename so dlopen always
            # loads the newly built binary instead of an old cached image.
            path = build_shared_library(_pick_fresh_so_path(path, digest))

        _record_loaded_so_path(path)
        need_embedded_rebuild = False
        mismatch_detail = ""
        lib = None
        try:
            lib = _configure_cdll(ctypes.CDLL(str(path)))
            ok_sha, embedded_sha = _check_embedded_sha256(lib, digest)
            if not ok_sha:
                need_embedded_rebuild = True
                mismatch_detail = (
                    f"embedded SHA-256 mismatch for {path}: "
                    f"got {embedded_sha!r}, expected {digest!r}"
                )
        except AttributeError as exc:
            need_embedded_rebuild = True
            mismatch_detail = f"missing required C ABI symbol in {path}: {exc}"

        if need_embedded_rebuild:
            if not auto_build:
                raise TentBarexError(
                    f"Loaded Barex shared library failed verification "
                    f"(auto_build=False): {mismatch_detail}"
                )
            fresh_path = build_shared_library(_pick_fresh_so_path(path, digest))
            path = fresh_path
            _record_loaded_so_path(path)
            try:
                lib = _configure_cdll(ctypes.CDLL(str(fresh_path)))
            except AttributeError as exc:
                raise TentBarexError(
                    f"Rebuilt Barex shared library {fresh_path} missing C ABI "
                    f"symbol: {exc}"
                ) from exc
            ok_rebuilt, rebuilt_sha = _check_embedded_sha256(lib, digest)
            if not ok_rebuilt:
                raise TentBarexError(
                    f"Rebuilt Barex shared library {fresh_path} embedded "
                    f"SHA-256 mismatch: got {rebuilt_sha!r}, expected {digest!r}"
                )

        if so_path is None:
            _CACHED_LIB = lib
            _CACHED_LIB_DIGEST = digest
            _CACHED_LIB_PATH = path
        return lib


class TentBarexBridge:
    """High-level Python wrapper over TentBarexEngine (libtent_barex_ppu.so)."""

    def __init__(
        self,
        listen_port: int = 0,
        max_vram_mr_chunk_bytes: int = DEFAULT_MAX_VRAM_MR_CHUNK_BYTES,
        max_cpu_mr_chunk_bytes: int = DEFAULT_MAX_CPU_MR_CHUNK_BYTES,
        reject_vmm: bool = True,
        so_path: Optional[Path] = None,
    ) -> None:
        # Initialize safe closed lifecycle state FIRST so a failed constructor
        # (e.g. invalid listen_port or load_library failure) is always a safe
        # no-op in __del__() and close() and can never hang.
        self._handle = None
        self._closed = True
        self._closing = False
        self._teardown_committed = False
        self._destroying = False
        self._closed_done = True
        self._close_error: Optional[BaseException] = None
        self._lifecycle_cond: Optional[threading.Condition] = None

        listen_port_i = _as_exact_int(listen_port)
        max_vram_i = _as_exact_int(max_vram_mr_chunk_bytes)
        max_cpu_i = _as_exact_int(max_cpu_mr_chunk_bytes)
        reject_vmm_i = 1 if bool(reject_vmm) else 0
        self._lib = load_library(so_path=so_path)
        # Dedicated control-plane lock serializing native register/unregister
        # calls together with _registered_tensors ownership updates. Lock order
        # everywhere is strictly _reg_lock -> _lifecycle_cond.
        self._reg_lock = threading.Lock()
        self._next_reg_token = 0
        self._lifecycle_cond = threading.Condition(threading.Lock())
        self._active_calls = 0
        # Retain strong references to registered caller-owned tensors until
        # unregister_buffer/unregister_tensor succeeds cleanly (or quarantine on
        # rollback/undrained close()).
        self._registered_tensors: Dict[Tuple[int, int], object] = {}
        self._registered_tokens: Dict[Tuple[int, int], int] = {}
        self._buf_id_to_entry: Dict[int, Tuple[Tuple[int, int], int]] = {}
        # Bind all shutdown dependencies & pre-allocate _timeout_error on `self`
        # so close()/_run_teardown()/__del__() need ZERO module-global lookups
        # and ZERO exception allocations even under OOM or late CPython shutdown.
        self._sys_is_finalizing = sys.is_finalizing
        self._get_ident_fn = threading.get_ident
        self._destroy_fn = self._lib.tent_barex_destroy
        self._ensure_teardown_thread_fn = _ensure_teardown_thread
        self._active_tensors_lock = _ACTIVE_BRIDGE_TENSORS_LOCK
        self._active_tensors_map = _ACTIVE_BRIDGE_TENSORS
        self._quarantined_lock = _GLOBAL_QUARANTINED_TENSORS_LOCK
        self._quarantined_list = _GLOBAL_QUARANTINED_TENSORS
        self._teardown_queue = _TEARDOWN_QUEUE
        self._teardown_thread_box = _TEARDOWN_THREAD_BOX
        self._int_fn = int
        self._list_fn = list
        self._timeout_error = RuntimeError(
            "BarexBridge.close() returned before RDMA drained; "
            "backing tensors quarantined"
        )
        # Allocate err buffer and ensure the singleton worker thread BEFORE
        # inserting into _ACTIVE_BRIDGE_TENSORS and BEFORE calling native
        # tent_barex_create(). Never construct a new native engine during
        # interpreter finalization or if the lifecycle worker cannot start
        # (eliminates main-thread inline create SIGINT leaks by construction).
        err = ctypes.create_string_buffer(1024)
        if self._sys_is_finalizing():
            raise RuntimeError(
                "Cannot create TentBarexBridge during interpreter finalization"
            )
        worker = self._ensure_teardown_thread_fn()
        if worker is None or not worker.is_alive():
            raise RuntimeError(
                "Barex lifecycle worker thread failed to start"
            )
        create_args = (
            listen_port_i,
            max_vram_i,
            max_cpu_i,
            reject_vmm_i,
            err,
            len(err),
        )
        # Only run tent_barex_create() directly when already executing on the
        # non-main lifecycle worker thread itself (which is immune to OS SIGINT).
        on_worker = self._get_ident_fn() == worker.ident
        create_state: Optional[Dict[str, object]] = None
        if not on_worker:
            create_state = {
                "bridge": self,
                "done": threading.Event(),
                "cancelled": False,
                "lock": threading.Lock(),
                "handle": None,
                "exc": None,
                "create_fn": self._lib.tent_barex_create,
                "destroy_fn": self._destroy_fn,
                "args": create_args,
            }
        self._bridge_seq = next(_BRIDGE_SEQ)
        inserted_direct = False
        try:
            if create_state is not None:
                self._teardown_queue.put((_CREATE_OP, create_state))
                create_state["done"].wait()  # type: ignore[union-attr]
                with create_state["lock"]:  # type: ignore[union-attr]
                    create_state["handle"] = None
                    create_exc = create_state["exc"]
                if create_exc is not None:
                    raise create_exc  # type: ignore[misc]
            else:
                # Direct on-worker path (non-main thread, immune to OS SIGINT):
                # insert into _ACTIVE_BRIDGE_TENSORS right before native create.
                with self._active_tensors_lock:
                    self._active_tensors_map[self._bridge_seq] = (
                        self._registered_tensors
                    )
                inserted_direct = True
                handle = self._lib.tent_barex_create(*create_args)
                if handle:
                    with self._lifecycle_cond:
                        self._handle = handle
                        self._closed = False
                        self._closed_done = False
            if not self._handle:
                raise TentBarexError(
                    f"tent_barex_create failed: {err.value.decode('utf-8', 'replace')}"
                )
        except BaseException:
            if create_state is not None:
                has_handle = False
                with create_state["lock"]:  # type: ignore[union-attr]
                    create_state["cancelled"] = True
                    has_handle = bool(
                        create_state["handle"] or self._handle is not None
                    )
                if has_handle:
                    # Pass the shared create_state dict (NOT a raw handle copy)
                    # so BOTH _DESTROY_HANDLE_OP and the inline fallback
                    # atomically claim state["handle"]/bridge._handle under
                    # state["lock"] + bridge._lifecycle_cond. Even if a second
                    # SIGINT aborts before put(), bridge._handle is already set
                    # so bridge.__del__() destroys it without leaking.
                    t = self._teardown_thread_box[0]
                    if (
                        not self._sys_is_finalizing()
                        and t is not None
                        and t.is_alive()
                        and self._get_ident_fn() != t.ident
                    ):
                        try:
                            self._teardown_queue.put(
                                (_DESTROY_HANDLE_OP, create_state)
                            )
                        except BaseException:
                            _destroy_create_state_handle(create_state)
                    else:
                        _destroy_create_state_handle(create_state)
                # Note: _ACTIVE_BRIDGE_TENSORS is inserted/popped strictly
                # inside _run_worker_create() (never before put()), so SIGINT
                # or MemoryError on put() leaves ZERO leaked entries!
            else:
                if self._handle is not None:
                    self._closed = False
                    self._closed_done = False
                    try:
                        self.close()
                    except BaseException:
                        pass
                elif inserted_direct:
                    with self._active_tensors_lock:
                        self._active_tensors_map.pop(self._bridge_seq, None)
            raise

    @contextlib.contextmanager
    def _acquire_handle(self) -> Iterator[ctypes.c_void_p]:
        """Serialize native ctypes calls (which release the GIL) against close()."""
        with self._lifecycle_cond:
            if self._closed or not self._handle:
                raise TentBarexError("TentBarexBridge is closed")
            handle = self._handle
            self._active_calls += 1
        try:
            yield handle
        finally:
            with self._lifecycle_cond:
                self._active_calls -= 1
                if self._active_calls == 0:
                    self._lifecycle_cond.notify_all()

    def _run_teardown(self, timeout_err: Optional[BaseException] = None) -> None:
        err_obj = self._timeout_error if timeout_err is None else timeout_err
        claimed = False
        rc: Optional[int] = None
        to_drop = None
        close_err: Optional[BaseException] = None
        try:
            try:
                with self._lifecycle_cond:
                    if (
                        not self._closing
                        or self._active_calls > 0
                        or self._closed_done
                        or self._destroying
                        or self._handle is None
                    ):
                        return
                    self._destroying = True
                    claimed = True
                    h = self._handle
                    self._handle = None
                raw_rc = self._destroy_fn(h)
                rc = self._int_fn(raw_rc)
                if rc == 0:
                    with self._reg_lock:
                        with self._lifecycle_cond:
                            to_drop = self._list_fn(
                                self._registered_tensors.values()
                            )
                            self._registered_tensors.clear()
                            self._registered_tokens.clear()
                            self._buf_id_to_entry.clear()
                    with self._active_tensors_lock:
                        self._active_tensors_map.pop(self._bridge_seq, None)
                else:
                    # Keep _active_tensors_map[self._bridge_seq] permanently
                    # rooted (zero allocation) and set pre-allocated err_obj
                    # FIRST; best-effort mirror to _quarantined_list.
                    close_err = err_obj
                    try:
                        with self._reg_lock:
                            with self._lifecycle_cond:
                                remaining = self._list_fn(
                                    self._registered_tensors.values()
                                )
                        if remaining:
                            with self._quarantined_lock:
                                self._quarantined_list.extend(remaining)
                    except BaseException:
                        pass
            except KeyboardInterrupt:
                # In CPython, SIGINT during a ctypes call raises
                # KeyboardInterrupt AFTER C tent_barex_destroy() already ran
                # and BEFORE rc is assigned. Never restore self._handle or
                # reopen self._closed (which would double-destroy!); keep
                # _ACTIVE_BRIDGE_TENSORS[self._bridge_seq] rooted conservatively
                # and record pre-allocated err_obj if rc == 0 was unconfirmed.
                if rc != 0:
                    close_err = err_obj
                raise
            except BaseException as exc:
                close_err = exc
            finally:
                if claimed:
                    with self._lifecycle_cond:
                        self._destroying = False
                        if close_err is None and rc != 0:
                            close_err = err_obj
                        self._close_error = close_err
                        self._closed_done = True
                        self._lifecycle_cond.notify_all()
            # Drop tensor refs strictly AFTER _closed_done=True & notify_all()
            # so any tensor __del__ (even one closing another bridge) runs
            # after this bridge's close() is already complete.
            to_drop = None
        except BaseException:
            if claimed:
                with self._lifecycle_cond:
                    self._destroying = False
                    if not self._closed_done:
                        if close_err is None and rc != 0:
                            close_err = err_obj
                        self._close_error = close_err
                        self._closed_done = True
                    self._lifecycle_cond.notify_all()
            raise

    def close(self) -> None:
        try:
            cond = self._lifecycle_cond
        except AttributeError:
            return
        if cond is None:
            return
        while True:
            claimed_closing = False
            run_inline = False
            try:
                with cond:
                    t = self._teardown_thread_box[0]
                    on_worker = (
                        not self._sys_is_finalizing()
                        and t is not None
                        and t.is_alive()
                        and self._get_ident_fn() == t.ident
                    )
                    while True:
                        if self._closed_done:
                            if self._close_error is not None:
                                raise self._close_error
                            return
                        if not self._closing:
                            claimed_closing = True
                            self._closing = True
                            self._closed = True
                            break
                        if on_worker and not self._destroying:
                            # Re-entrant close() on the shared teardown worker
                            # when this bridge is already closing/queued behind
                            # us: drain active calls and run teardown inline
                            # immediately so we never deadlock waiting on ourselves.
                            run_inline = True
                            break
                        if not self._destroying and self._active_calls == 0:
                            # Another closer already marked self._closing=True
                            # and drained active calls, but may have been
                            # aborted by consecutive SIGINTs before put()
                            # reached _TEARDOWN_QUEUE. Idempotently re-enqueue
                            # (or run inline if finalizing/worker dead) before
                            # waiting on cond.wait()!
                            break
                        # Concurrent close() waiter: block until teardown
                        # completes (or take over cleanly if active closer is
                        # interrupted before active calls drain).
                        cond.wait()
                    # Interruptible wait for in-flight native calls (restores
                    # _closing=False cleanly if Ctrl-C arrives before drain).
                    while self._active_calls > 0:
                        cond.wait()
                    if self._closed_done:
                        if self._close_error is not None:
                            raise self._close_error
                        return
                    self._closing = True
                    self._closed = True
                    self._teardown_committed = True
                # If the singleton worker thread is missing or dead while the
                # interpreter is still live, try re-ensuring it before falling
                # back to inline teardown. Catch Exception (including MemoryError)
                # so cold-start OOM cleanly falls back to inline teardown.
                t = self._teardown_thread_box[0]
                if (
                    not run_inline
                    and not self._sys_is_finalizing()
                    and (t is None or not t.is_alive())
                ):
                    try:
                        t = self._ensure_teardown_thread_fn()
                    except Exception:
                        t = None
                if (
                    run_inline
                    or self._sys_is_finalizing()
                    or t is None
                    or not t.is_alive()
                    or self._get_ident_fn() == t.ident
                ):
                    run_inline = True
                    self._run_teardown(self._timeout_error)
                else:
                    self._teardown_queue.put((self, self._timeout_error))
            except BaseException:
                need_ensure = False
                with cond:
                    if (
                        (claimed_closing or run_inline)
                        and not self._teardown_committed
                        and not self._destroying
                        and not self._closed_done
                        and self._handle is not None
                    ):
                        self._closing = False
                        self._closed = False
                        cond.notify_all()
                    elif self._teardown_committed and not self._closed_done:
                        need_ensure = True
                if need_ensure:
                    # Teardown was committed under _lifecycle_cond: NEVER reopen
                    # self._closed = False. Idempotently guarantee teardown is
                    # scheduled or executed.
                    t = self._teardown_thread_box[0]
                    if (
                        not self._sys_is_finalizing()
                        and t is not None
                        and t.is_alive()
                        and self._get_ident_fn() != t.ident
                    ):
                        try:
                            self._teardown_queue.put((self, self._timeout_error))
                        except BaseException:
                            self._run_teardown(self._timeout_error)
                    else:
                        self._run_teardown(self._timeout_error)
                raise

            with cond:
                if self._closed_done:
                    if self._close_error is not None:
                        raise self._close_error
                    return
                if run_inline or not self._closing:
                    # Either inline _run_teardown() returned without completing
                    # (e.g. an interrupted closer reopened self._closing=False
                    # right before claim) or nobody is closing. Loop to re-claim
                    # and drive teardown to completion instead of deadlocking!
                    continue
                while not self._closed_done and self._closing:
                    cond.wait()
                if self._closed_done:
                    if self._close_error is not None:
                        raise self._close_error
                    return

    def __enter__(self) -> "TentBarexBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if self._handle is None:
                return
            self.close()
        except Exception:
            pass

    @property
    def listen_port(self) -> int:
        with self._acquire_handle() as handle:
            return int(self._lib.tent_barex_listen_port(handle))

    @property
    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(128)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_device_name(handle, buf, len(buf))
        if rc != 0:
            return ""
        return buf.value.decode("utf-8", "replace")

    @staticmethod
    def probe_vmm_ptr(addr: int, so_path: Optional[Path] = None) -> int:
        """Return 1 if VMM, 0 if confirmed non-VMM (cudaMalloc), -1 on driver probe error."""
        lib = load_library(so_path=so_path, auto_build=False)
        return int(lib.tent_barex_is_vmm_ptr(int(addr)))

    @staticmethod
    def is_vmm_ptr(addr: int, so_path: Optional[Path] = None) -> bool:
        return TentBarexBridge.probe_vmm_ptr(addr, so_path=so_path) == 1

    def register_buffer(
        self,
        addr: int,
        length: int,
        is_gpu: bool,
        device_id: int = 0,
        _backing_tensor: object = None,
    ) -> BufferHandle:
        # Coerce all user Python arguments to exact built-in primitives BEFORE
        # acquiring _reg_lock or _acquire_handle() so custom __int__/__index__/
        # __bool__/_as_parameter_ hooks can never run while _active_calls > 0.
        addr_i = _as_exact_int(addr)
        length_i = _as_exact_int(length)
        is_gpu_b = bool(is_gpu)
        is_gpu_i = 1 if is_gpu_b else 0
        dev_id_i = _as_exact_int(device_id)
        out_id = ctypes.c_uint64(0)
        out_n = ctypes.c_size_t(0)
        err = ctypes.create_string_buffer(1024)
        evicted_tensor: object = None
        with self._reg_lock:
            with self._acquire_handle() as handle:
                rc = int(
                    self._lib.tent_barex_register_buffer(
                        handle,
                        addr_i,
                        length_i,
                        is_gpu_i,
                        dev_id_i,
                        ctypes.byref(out_id),
                        ctypes.byref(out_n),
                        err,
                        len(err),
                    )
                )
                if rc != 0:
                    # If partial registration rollback left a quarantined live
                    # MR behind, retain any backing tensor globally AND raise
                    # distinct TentBarexQuarantinedError for BOTH raw
                    # register_buffer() and register_tensor() callers so raw
                    # pointer callers know NOT to free memory with a live MR.
                    msg = err.value.decode("utf-8", "replace")
                    rollback_quarantined = (rc == -2) or (
                        hasattr(self._lib, "tent_barex_is_range_quarantined")
                        and int(
                            self._lib.tent_barex_is_range_quarantined(
                                handle, addr_i, length_i
                            )
                        )
                        != 0
                    )
                    if rollback_quarantined:
                        if _backing_tensor is not None:
                            with _GLOBAL_QUARANTINED_TENSORS_LOCK:
                                _GLOBAL_QUARANTINED_TENSORS.append(
                                    _backing_tensor
                                )
                        raise TentBarexQuarantinedError(
                            msg,
                            addr=addr_i,
                            length=length_i,
                            quarantined=True,
                        )
                    raise TentBarexError(msg)
                if _backing_tensor is not None:
                    # Record tensor ownership under _reg_lock + _lifecycle_cond
                    # with a monotonic token so an older unregister can never
                    # evict a newer registration at the same (addr, length).
                    with self._lifecycle_cond:
                        self._next_reg_token += 1
                        token = self._next_reg_token
                        rng = (addr_i, length_i)
                        evicted_tensor = self._registered_tensors.get(rng)
                        self._registered_tensors[rng] = _backing_tensor
                        self._registered_tokens[rng] = token
                        self._buf_id_to_entry[int(out_id.value)] = (rng, token)
                n = int(out_n.value)
                arr = (_TentBarexChunkC * n)()
                got = self._lib.tent_barex_get_buffer_chunks(
                    handle, out_id.value, arr, n
                )
        # Drop any replaced tensor reference strictly AFTER exiting _reg_lock,
        # _acquire_handle(), and _lifecycle_cond so a finalizer cannot deadlock.
        evicted_tensor = None
        if got != n:
            raise TentBarexError(f"Expected {n} chunks, got {got}")
        chunks = tuple(
            MrChunkInfo(
                addr=int(arr[i].addr),
                length=int(arr[i].length),
                lkey=int(arr[i].lkey),
                rkey=int(arr[i].rkey),
                nic_id=int(arr[i].nic_id),
            )
            for i in range(n)
        )
        return BufferHandle(
            buf_id=int(out_id.value),
            base_addr=addr_i,
            total_length=length_i,
            is_gpu=is_gpu_b,
            device_id=dev_id_i,
            chunks=chunks,
        )

    def register_tensor(self, tensor) -> BufferHandle:
        if not tensor.is_contiguous():
            raise TentBarexError("Tensor must be contiguous for RDMA MR registration")
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        is_gpu = bool(tensor.is_cuda)
        dev_id = int(tensor.device.index or 0) if is_gpu else 0
        addr = int(tensor.data_ptr())
        return self.register_buffer(
            addr,
            nbytes,
            is_gpu=is_gpu,
            device_id=dev_id,
            _backing_tensor=tensor,
        )

    def unregister_tensor(self, handle_or_buf_id) -> None:
        buf_id = (
            int(handle_or_buf_id.buf_id)
            if isinstance(handle_or_buf_id, BufferHandle)
            else int(handle_or_buf_id)
        )
        self.unregister_buffer(buf_id)

    def unregister_buffer(self, buf_id: int) -> None:
        buf_id_i = _as_exact_int(buf_id)
        err = ctypes.create_string_buffer(1024)
        evicted_tensor: object = None
        with self._reg_lock:
            with self._acquire_handle() as handle:
                rc = int(
                    self._lib.tent_barex_unregister_buffer(
                        handle, buf_id_i, err, len(err)
                    )
                )
                if rc != 0:
                    raise TentBarexError(err.value.decode("utf-8", "replace"))
                with self._lifecycle_cond:
                    entry = self._buf_id_to_entry.pop(buf_id_i, None)
                    if entry is not None:
                        rng, token = entry
                        if self._registered_tokens.get(rng) == token:
                            self._registered_tokens.pop(rng, None)
                            evicted_tensor = self._registered_tensors.pop(
                                rng, None
                            )
        # Drop popped tensor reference strictly AFTER releasing _lifecycle_cond,
        # _acquire_handle() (_active_calls), and _reg_lock so any tensor __del__
        # (even one calling self.close()) cannot deadlock.
        evicted_tensor = None

    def raw_reg_probe(
        self, addr: int, length: int, is_gpu: bool, device_id: int = 0
    ) -> Tuple[int, str]:
        addr_i = _as_exact_int(addr)
        length_i = _as_exact_int(length)
        is_gpu_i = 1 if bool(is_gpu) else 0
        dev_id_i = _as_exact_int(device_id)
        err = ctypes.create_string_buffer(1024)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_raw_reg_probe(
                handle,
                addr_i,
                length_i,
                is_gpu_i,
                dev_id_i,
                err,
                len(err),
            )
        return int(rc), err.value.decode("utf-8", "replace")

    def connect_peer(
        self, peer_id: int, peer_ip: str, peer_port: int, num_channels: int = 1
    ) -> None:
        peer_id_i = _as_exact_int(peer_id)
        peer_ip_b = _as_exact_utf8_bytes(peer_ip)
        ctypes.c_char_p(peer_ip_b)  # validate C string before _acquire_handle
        peer_port_i = _as_exact_int(peer_port)
        num_channels_i = _as_exact_int(num_channels)
        err = ctypes.create_string_buffer(1024)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_connect_peer(
                handle,
                peer_id_i,
                peer_ip_b,
                peer_port_i,
                num_channels_i,
                err,
                len(err),
            )
        if rc != 0:
            raise TentBarexError(err.value.decode("utf-8", "replace"))

    def disconnect_peer(self, peer_id: int) -> None:
        peer_id_i = _as_exact_int(peer_id)
        with self._acquire_handle() as handle:
            self._lib.tent_barex_disconnect_peer(handle, peer_id_i)

    def register_remote_buffer(
        self,
        peer_id: int,
        remote_buf_id: int,
        base_addr: int,
        total_length: int,
        is_gpu: bool,
        chunks: Sequence[MrChunkInfo],
    ) -> None:
        peer_id_i = _as_exact_int(peer_id)
        remote_buf_id_i = _as_exact_int(remote_buf_id)
        base_addr_i = _as_exact_int(base_addr)
        total_length_i = _as_exact_int(total_length)
        is_gpu_i = 1 if bool(is_gpu) else 0
        n = len(chunks)
        arr = (_TentBarexChunkC * n)()
        for i, c in enumerate(chunks):
            arr[i].addr = _as_exact_int(c.addr)
            arr[i].length = _as_exact_int(c.length)
            arr[i].lkey = _as_exact_int(c.lkey)
            arr[i].rkey = _as_exact_int(c.rkey)
            arr[i].nic_id = _as_exact_int(c.nic_id)
        err = ctypes.create_string_buffer(1024)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_register_remote_buffer(
                handle,
                peer_id_i,
                remote_buf_id_i,
                base_addr_i,
                total_length_i,
                is_gpu_i,
                arr,
                n,
                err,
                len(err),
            )
        if rc != 0:
            raise TentBarexError(err.value.decode("utf-8", "replace"))

    def register_remote_meta(self, peer_id: int, meta: Dict[str, object]) -> None:
        chunks = [MrChunkInfo.from_dict(c) for c in meta["chunks"]]  # type: ignore[index]
        self.register_remote_buffer(
            peer_id=peer_id,
            remote_buf_id=_as_exact_int(meta["buf_id"]),
            base_addr=_as_exact_int(meta["base_addr"]),
            total_length=_as_exact_int(meta["total_length"]),
            is_gpu=bool(meta["is_gpu"]),
            chunks=chunks,
        )

    def unregister_remote_buffer(self, peer_id: int, remote_buf_id: int) -> None:
        peer_id_i = _as_exact_int(peer_id)
        remote_buf_id_i = _as_exact_int(remote_buf_id)
        with self._acquire_handle() as handle:
            self._lib.tent_barex_unregister_remote_buffer(
                handle, peer_id_i, remote_buf_id_i
            )

    def transfer_sync(
        self,
        peer_id: int,
        opcode: int,
        local_addr: int,
        remote_addr: int,
        length: int,
        timeout_ms: int = 10000,
    ) -> Tuple[int, int]:
        peer_id_i = _as_exact_int(peer_id)
        opcode_i = _as_exact_int(opcode)
        local_addr_i = _as_exact_int(local_addr)
        remote_addr_i = _as_exact_int(remote_addr)
        length_i = _as_exact_int(length)
        timeout_ms_i = _as_exact_int(timeout_ms)
        num_spans = ctypes.c_size_t(0)
        xfer_bytes = ctypes.c_uint64(0)
        err = ctypes.create_string_buffer(1024)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_transfer_sync(
                handle,
                peer_id_i,
                opcode_i,
                local_addr_i,
                remote_addr_i,
                length_i,
                timeout_ms_i,
                ctypes.byref(num_spans),
                ctypes.byref(xfer_bytes),
                err,
                len(err),
            )
        if rc != 0:
            raise TentBarexError(err.value.decode("utf-8", "replace"))
        return int(num_spans.value), int(xfer_bytes.value)

    def transfer_batch_sync(
        self,
        peer_id: int,
        opcode: int,
        local_addrs: Sequence[int],
        remote_addrs: Sequence[int],
        lengths: Sequence[int],
        timeout_ms: int = 10000,
    ) -> Tuple[int, int]:
        peer_id_i = _as_exact_int(peer_id)
        opcode_i = _as_exact_int(opcode)
        timeout_ms_i = _as_exact_int(timeout_ms)
        count = len(local_addrs)
        if len(remote_addrs) != count or len(lengths) != count:
            raise ValueError("Mismatched batch array lengths")
        la = (ctypes.c_uint64 * count)(*[_as_exact_int(x) for x in local_addrs])
        ra = (ctypes.c_uint64 * count)(*[_as_exact_int(x) for x in remote_addrs])
        ln = (ctypes.c_uint64 * count)(*[_as_exact_int(x) for x in lengths])
        num_spans = ctypes.c_size_t(0)
        xfer_bytes = ctypes.c_uint64(0)
        err = ctypes.create_string_buffer(1024)
        with self._acquire_handle() as handle:
            rc = self._lib.tent_barex_transfer_batch_sync(
                handle,
                peer_id_i,
                opcode_i,
                la,
                ra,
                ln,
                count,
                timeout_ms_i,
                ctypes.byref(num_spans),
                ctypes.byref(xfer_bytes),
                err,
                len(err),
            )
        if rc != 0:
            raise TentBarexError(err.value.decode("utf-8", "replace"))
        return int(num_spans.value), int(xfer_bytes.value)
