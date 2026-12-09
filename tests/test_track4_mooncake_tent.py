"""Track 4 exhaustive verification suite:
1. Upstream Mooncake Patch 1 (USE_BAREX uninitialized RPC listen port fix) & git apply --check.
2. Upstream Mooncake Patch 2 (TENT BarexTransport for PPU-ZW810E/SolarRDMA) & stacked git apply --check.
3. Real silicon PPU-ZW810E + vsolar_0 Barex RDMA verification (4 KiB..128 MiB VRAM & Host,
   64 MiB MR chunking vs raw 128 MiB ENOMEM cap, sliced tensors, boundary-crossing multi-chunk
   transfers, batched transfers, fail-closed expandable_segments:True VMM guard, and 2-node worker
   --loopback end-to-end test).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only hosts without torch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "integrations" / "mooncake_tent_ppu"
PATCH1 = PKG_DIR / "patches" / "0001-fix-barex-uninit-rpc-port.patch"
PATCH2 = PKG_DIR / "patches" / "0002-tent-barex-transport.patch"
WORKER_SCRIPT = PKG_DIR / "scripts" / "run_2node_barex_worker.py"
PINNED_UPSTREAM_SHA = "adde1b8a6aea3c4b2a230d373b9942d26a61e799"


def _find_mooncake_checkout() -> Optional[Path]:
    candidates = [
        os.environ.get("MOONCAKE_SRC_DIR", ""),
        "/tmp/zw810e-infra-work/track4_mooncake_tent/mooncake_src",
    ]
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if (p / ".git").exists():
            return p
    return None


def _has_barex_silicon() -> bool:
    return (
        torch is not None
        and torch.cuda.is_available()
        and Path("/usr/lib/libaccl_barex.so").exists()
        and Path("/sys/class/infiniband/vsolar_0").exists()
    )


requires_barex_silicon = pytest.mark.skipif(
    not _has_barex_silicon(),
    reason="Requires PPU-ZW810E GPU + libaccl_barex.so + vsolar_0 RDMA NIC",
)


# ---------------------------------------------------------------------------
# 1. Upstream Patch Structural & git apply --check Verification
# ---------------------------------------------------------------------------


def test_patch1_structure_and_targets() -> None:
    assert PATCH1.is_file(), f"Missing {PATCH1}"
    text = PATCH1.read_text(encoding="utf-8")
    assert "mooncake-transfer-engine/include/transfer_metadata.h" in text
    assert "mooncake-transfer-engine/src/transfer_engine_impl.cpp" in text
    assert "mooncake-transfer-engine/tests/transfer_metadata_test.cpp" in text
    assert "uint16_t barex_port{0};" in text
    assert "uint16_t barex_port = 0;" in text
    assert "desc.barex_port = findAvailableTcpPort(tmp_fd, true);" in text
    # Regression Fix #9: close desc.sockfd and reset to -1 on early return
    assert "close(desc.sockfd);" in text
    assert "desc.sockfd = -1;" in text


def test_patch2_structure_and_invariants() -> None:
    assert PATCH2.is_file(), f"Missing {PATCH2}"
    text = PATCH2.read_text(encoding="utf-8")
    expected_files = [
        "mooncake-transfer-engine/benchmark/tent_backend.cpp",
        "mooncake-transfer-engine/benchmark/tests/tent_config_test.cpp",
        "mooncake-transfer-engine/benchmark/utils.cpp",
        "mooncake-transfer-engine/tent/include/tent/transport/barex/barex_transport.h",
        "mooncake-transfer-engine/tent/src/transport/barex/barex_transport.cpp",
        "mooncake-transfer-engine/tent/src/transport/barex/CMakeLists.txt",
        "mooncake-transfer-engine/tent/include/tent/common/types.h",
        "mooncake-transfer-engine/tent/include/tent/transfer_engine.h",
        "mooncake-transfer-engine/tent/include/tent/platform/cuda_utils.h",
        "mooncake-transfer-engine/tent/src/CMakeLists.txt",
        "mooncake-transfer-engine/tent/src/common/config.cpp",
        "mooncake-transfer-engine/tent/src/transport/CMakeLists.txt",
        "mooncake-transfer-engine/tent/src/runtime/transport_loader.cpp",
        "mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp",
        "mooncake-transfer-engine/tent/src/python/pybind.cpp",
        "mooncake-transfer-engine/tent/config/transfer-engine.json",
        "mooncake-transfer-engine/tent/tests/local_memory_lifecycle_test.cpp",
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp",
        "mooncake-transfer-engine/tent/tests/transport_selector_test.cpp",
    ]
    for f in expected_files:
        assert f in text, f"Patch 2 missing expected file {f}"

    # Verify all PPU-ZW810E hardware invariants are enforced in TENT BarexTransport
    assert "64ULL * 1024ULL * 1024ULL" in text
    assert "cuMemRetainAllocationHandle" in text
    assert "expandable_segments" in text
    assert "alixpu_peermem" in text
    assert "planBarexTransferSpans" in text
    assert "WriteBatch" in text
    assert "ReadBatch" in text
    assert "TRANSPORT_BAREX (19)" in text
    # Codex audit regression checks:
    # 1. TENT MemoryOptions permission contract (reject kGlobalReadOnly, local-only kLocalReadWrite)
    assert "kGlobalReadOnly" in text
    assert "kLocalReadWrite" in text
    # 2. Safe quiesce() returning TimedOut & quarantining active MRs
    assert "quarantined.store(true" in text
    assert "closeAllPeerChannels" in text
    # 3. Exact (addr, length) registration identity
    assert "BarexBufferKey" in text
    # 4. Shipped policy + TransportSelector unit test coverage
    assert '"nvlink", "xpu", "barex", "rdma"' in text
    assert "BarexSelectedByPolicyAndTransportHint" in text
    # 5. Per-NIC MR key binding
    assert "nic_lkeys" in text and "nic_rkeys" in text
    assert "GetLocalNicId" in text and "GetPeerNicId" in text
    # 6. Fail-closed VMM detection (only CUDA_ERROR_INVALID_VALUE is non-VMM)
    assert "CUDA_ERROR_INVALID_VALUE" in text
    assert "validateCudaNonVmmAddress" in text
    # Round 2 Codex audit regression checks:
    # 7. TransportSelector::select 4th-arg hint signature
    assert "hint_selector.select(ctx, transports, 0, BAREX)" in text
    # 8. Inbound server teardown before MR deregistration
    assert "stopInboundServerPath" in text
    assert "SetChannelConnectedHook" in text
    # 9. Atomic MR pinning during lookup + pending registration reservation table
    assert "pinLocalBuffer" in text
    assert "pending_registrations" in text
    # 10. Late connect callback cleanup & non-OK removeMemoryBuffer on active ops
    assert "state->timed_out" in text
    assert "Status::TooManyRequests(" in text


def test_patch2_barex_allocate_default_and_tebench_xport_type() -> None:
    """Confirm 0002 covers allocateLocalMemory fallbacks, MC_FORCE_TCP, MC_TENT_CONF, and tebench."""
    assert PATCH2.is_file(), f"Missing {PATCH2}"
    text = PATCH2.read_text(encoding="utf-8")

    def section_for(rel_path: str) -> str:
        header = f"diff --git a/{rel_path}"
        assert header in text, f"Missing hunk for {rel_path}"
        return text.split(header, 1)[1].split("\ndiff --git ", 1)[0]

    # 1. TransferEngineImpl::allocateLocalMemory() UNSPEC fallbacks (CPU, GPU, MemoryOptions)
    #    and JSON type-safe / flat-key-preserving transports/*/enable restore across MC_TENT_CONF
    te_impl = section_for("mooncake-transfer-engine/tent/src/runtime/transfer_engine_impl.cpp")
    assert te_impl.count("+        else if (transport_list_[BAREX])") == 3
    assert te_impl.count("+            options.type = BAREX;") == 3
    assert "explicit_transport_enables" in te_impl
    assert "kExplicitTransportNames" in te_impl
    assert "captureExplicitTransportEnables" in te_impl
    assert "restoreExplicitTransportEnableSafely" in te_impl
    assert "env_replaced_config" in te_impl

    # 2. MC_FORCE_TCP / force_fabric cleanly disable BAREX in config.cpp and transport_loader.cpp
    cfg_cpp = section_for("mooncake-transfer-engine/tent/src/common/config.cpp")
    assert cfg_cpp.count('+    setTransportEnableSafely(config, "barex", false);') == 2
    loader_cpp = section_for("mooncake-transfer-engine/tent/src/runtime/transport_loader.cpp")
    assert 'conf_->get("transports/force_tcp", false)' in loader_cpp
    assert 'conf_->get("transports/force_fabric", false)' in loader_cpp

    # 3. tebench TENT backend --xport_type=barex support and CLI --help string
    bench = section_for("mooncake-transfer-engine/benchmark/tent_backend.cpp")
    assert '+            {"barex", "barex"}};' in bench
    assert '+    if (xport_type == "barex") return BAREX;' in bench
    bench_utils = section_for("mooncake-transfer-engine/benchmark/utils.cpp")
    assert '|fabric|barex"' in bench_utils

    # 4. C++ behavioral unit tests covering tebench config, MC_FORCE_TCP, MC_TENT_CONF, and precedence
    assert "BarexSelectionEnablesBarexAndMentionsHelp" in section_for(
        "mooncake-transfer-engine/benchmark/tests/tent_config_test.cpp"
    )
    assert "BarexSelectionSurvivesMcTentConfDisable" in section_for(
        "mooncake-transfer-engine/benchmark/tests/tent_config_test.cpp"
    )
    assert "ForceTcpDisablesBarexEvenWithUseBarexAndTentConf" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "ExplicitBarexEnableSurvivesMcTentConfAndYieldsToForceTcp" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "MalformedTransportConfigProducesInvalidArgumentInsteadOfThrow" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "ForceTcpHandlesNonObjectBarexConfigWithoutThrow" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "FlatTransportObjectPreservesSiblingSettingsOnRestore" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "FlatLeafEnableCapturedWhenNestedTransportObjectLacksEnable" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "FlatTransportObjectEnableWinsOverFlatLeafEnable" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "TcpFlatLeafEnableWinsOverFlatObjectMatchingConfigGet" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "ScalarHostnameEnvWithoutMcTentConfDoesNotReplayStandaloneHpTcpLeaf" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "NonBooleanNestedTcpEnableFallsBackToBooleanFlatLeaf" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "NonHpTcpFlatTransportObjectNotPromotedOnRestore" in section_for(
        "mooncake-transfer-engine/tent/tests/transfer_engine_config_override_test.cpp"
    )
    assert "BarexAllocateLocalMemoryPrecedenceMatchesRdma" in section_for(
        "mooncake-transfer-engine/tent/tests/local_memory_lifecycle_test.cpp"
    )


def test_git_apply_check_both_patches_against_pinned_upstream() -> None:
    src = _find_mooncake_checkout()
    if src is None:
        pytest.skip(
            "Upstream Mooncake checkout not present (set MOONCAKE_SRC_DIR to verify git apply --check)"
        )

    head = subprocess.check_output(
        ["git", "-C", str(src), "rev-parse", "HEAD"], text=True
    ).strip()
    assert head == PINNED_UPSTREAM_SHA, (
        f"Expected pinned Mooncake SHA {PINNED_UPSTREAM_SHA}, found {head}"
    )

    with tempfile.TemporaryDirectory(prefix="mc_patch_check_") as tmpdir:
        wt = Path(tmpdir) / "mc"
        subprocess.run(
            ["git", "clone", "--quiet", "--no-hardlinks", str(src), str(wt)],
            check=True,
        )
        # 1. Patch 1 alone
        subprocess.run(
            ["git", "-C", str(wt), "apply", "--check", str(PATCH1)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(wt), "apply", str(PATCH1)],
            check=True,
        )
        # 2. Patch 2 stacked on top of Patch 1
        subprocess.run(
            ["git", "-C", str(wt), "apply", "--check", str(PATCH2)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(wt), "apply", str(PATCH2)],
            check=True,
        )
        assert (
            wt
            / "mooncake-transfer-engine/tent/include/tent/transport/barex/barex_transport.h"
        ).is_file()
        assert (
            wt
            / "mooncake-transfer-engine/tent/src/transport/barex/barex_transport.cpp"
        ).is_file()


# ---------------------------------------------------------------------------
# 2. Real Silicon PPU-ZW810E + vsolar_0 Barex Engine Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def barex_engine():
    if not _has_barex_silicon():
        pytest.skip("Requires PPU-ZW810E + libaccl_barex.so + vsolar_0")
    from integrations.mooncake_tent_ppu import TentBarexBridge, get_primary_ipv4

    ip = get_primary_ipv4()
    eng = TentBarexBridge()
    eng.connect_peer(1, ip, eng.listen_port, num_channels=1)
    try:
        yield eng
    finally:
        eng.close()


@requires_barex_silicon
def test_engine_discovery_and_port(barex_engine) -> None:
    assert barex_engine.device_name == "vsolar_0"
    assert 1024 < barex_engine.listen_port < 65536


@requires_barex_silicon
def test_raw_128mib_vram_mr_fails_and_chunked_succeeds(barex_engine) -> None:
    """Empirically prove vsolar_0 hard 64 MiB VRAM MR cap vs 2x64 MiB chunking."""
    buf = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    # Raw single 128 MiB RegUserMr MUST fail with BAREX_ERR_MR (3 / ENOMEM)
    rc, msg = barex_engine.raw_reg_probe(buf.data_ptr(), buf.numel(), is_gpu=True)
    assert rc == 3, f"Expected BAREX_ERR_MR (3) on raw 128 MiB VRAM MR, got {rc}: {msg}"

    # Our chunked TentBarexEngine automatically splits into 2 x 64 MiB MRs and succeeds
    h = barex_engine.register_tensor(buf)
    try:
        assert len(h.chunks) == 2
        assert h.chunks[0].length == 64 * 1024 * 1024
        assert h.chunks[1].length == 64 * 1024 * 1024
        assert h.chunks[1].addr == h.chunks[0].addr + h.chunks[0].length
    finally:
        barex_engine.unregister_buffer(h.buf_id)


@requires_barex_silicon
@pytest.mark.parametrize(
    "size_bytes,expected_chunks",
    [
        (4 * 1024, 1),
        (64 * 1024, 1),
        (1 * 1024 * 1024, 1),
        (4 * 1024 * 1024, 1),
        (64 * 1024 * 1024, 1),
        (128 * 1024 * 1024, 2),
    ],
)
def test_vram_loopback_write_and_read_exact(
    barex_engine, size_bytes: int, expected_chunks: int
) -> None:
    from integrations.mooncake_tent_ppu import OP_READ, OP_WRITE

    src = torch.empty(size_bytes, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(1000 + size_bytes)
    src.random_(0, 256, generator=g)
    dst_w = torch.zeros(size_bytes, dtype=torch.uint8, device="cuda")
    dst_r = torch.zeros(size_bytes, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    h_src = barex_engine.register_tensor(src)
    h_dst_w = barex_engine.register_tensor(dst_w)
    h_dst_r = barex_engine.register_tensor(dst_r)
    try:
        assert len(h_src.chunks) == expected_chunks
        assert len(h_dst_w.chunks) == expected_chunks
        barex_engine.register_remote_meta(1, h_dst_w.to_remote_meta())

        # WriteBatch: src -> dst_w
        w_spans, w_bytes = barex_engine.transfer_sync(
            1, OP_WRITE, h_src.base_addr, h_dst_w.base_addr, size_bytes
        )
        torch.cuda.synchronize()
        assert w_spans == expected_chunks
        assert w_bytes == size_bytes
        assert int((src != dst_w).sum().item()) == 0

        # ReadBatch: dst_w -> dst_r
        r_spans, r_bytes = barex_engine.transfer_sync(
            1, OP_READ, h_dst_r.base_addr, h_dst_w.base_addr, size_bytes
        )
        torch.cuda.synchronize()
        assert r_spans == expected_chunks
        assert r_bytes == size_bytes
        assert int((src != dst_r).sum().item()) == 0
    finally:
        barex_engine.unregister_remote_buffer(1, h_dst_w.buf_id)
        barex_engine.unregister_buffer(h_dst_r.buf_id)
        barex_engine.unregister_buffer(h_dst_w.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


@requires_barex_silicon
def test_sliced_vram_tensor_4096_offset(barex_engine) -> None:
    """Verify non-2MiB-aligned sliced torch.empty[4096:] tensors."""
    from integrations.mooncake_tent_ppu import OP_READ, OP_WRITE

    raw_src = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(777)
    raw_src.random_(0, 256, generator=g)
    raw_dst = torch.zeros_like(raw_src)
    raw_rd = torch.zeros_like(raw_src)
    torch.cuda.synchronize()

    slice_len = 4 * 1024 * 1024
    s_src = raw_src[4096 : 4096 + slice_len]
    s_dst = raw_dst[4096 : 4096 + slice_len]
    s_rd = raw_rd[4096 : 4096 + slice_len]

    h_src = barex_engine.register_tensor(s_src)
    h_dst = barex_engine.register_tensor(s_dst)
    h_rd = barex_engine.register_tensor(s_rd)
    try:
        barex_engine.register_remote_meta(1, h_dst.to_remote_meta())
        spans, nbytes = barex_engine.transfer_sync(
            1, OP_WRITE, h_src.base_addr, h_dst.base_addr, slice_len
        )
        torch.cuda.synchronize()
        assert spans == 1 and nbytes == slice_len
        assert int((s_src != s_dst).sum().item()) == 0
        # Guard bytes before/after the slice must remain untouched
        assert int((raw_dst[:4096] != 0).sum().item()) == 0
        assert int((raw_dst[4096 + slice_len :] != 0).sum().item()) == 0

        spans_r, nbytes_r = barex_engine.transfer_sync(
            1, OP_READ, h_rd.base_addr, h_dst.base_addr, slice_len
        )
        torch.cuda.synchronize()
        assert spans_r == 1 and nbytes_r == slice_len
        assert int((s_src != s_rd).sum().item()) == 0
        assert int((raw_rd[:4096] != 0).sum().item()) == 0
    finally:
        barex_engine.unregister_remote_buffer(1, h_dst.buf_id)
        barex_engine.unregister_buffer(h_rd.buf_id)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


@requires_barex_silicon
@pytest.mark.parametrize("size_bytes", [4 * 1024, 1 * 1024 * 1024, 64 * 1024 * 1024, 128 * 1024 * 1024])
def test_pinned_host_ram_and_gpu_cross_domain_transfers(
    barex_engine, size_bytes: int
) -> None:
    """Verify pinned Host RAM <-> Host RAM and GPU VRAM <-> Pinned Host RAM."""
    from integrations.mooncake_tent_ppu import OP_READ, OP_WRITE

    g = torch.Generator().manual_seed(9000 + size_bytes)
    h_src_t = torch.randint(0, 256, (size_bytes,), dtype=torch.uint8, generator=g).pin_memory()
    h_dst_t = torch.zeros(size_bytes, dtype=torch.uint8, pin_memory=True)
    gpu_t = torch.zeros(size_bytes, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    reg_hs = barex_engine.register_tensor(h_src_t)
    reg_hd = barex_engine.register_tensor(h_dst_t)
    reg_g = barex_engine.register_tensor(gpu_t)
    try:
        barex_engine.register_remote_meta(1, reg_hd.to_remote_meta())
        barex_engine.register_remote_meta(1, reg_g.to_remote_meta())

        # Host -> Host WriteBatch
        _, wb = barex_engine.transfer_sync(
            1, OP_WRITE, reg_hs.base_addr, reg_hd.base_addr, size_bytes
        )
        assert wb == size_bytes
        assert torch.equal(h_src_t, h_dst_t)

        # Host -> GPU WriteBatch
        _, wbg = barex_engine.transfer_sync(
            1, OP_WRITE, reg_hs.base_addr, reg_g.base_addr, size_bytes
        )
        torch.cuda.synchronize()
        assert wbg == size_bytes
        assert torch.equal(h_src_t, gpu_t.cpu())

        # GPU -> Host ReadBatch (Host reads from remote GPU)
        h_dst_t.zero_()
        _, rbh = barex_engine.transfer_sync(
            1, OP_READ, reg_hd.base_addr, reg_g.base_addr, size_bytes
        )
        assert rbh == size_bytes
        assert torch.equal(h_src_t, h_dst_t)
    finally:
        barex_engine.unregister_remote_buffer(1, reg_g.buf_id)
        barex_engine.unregister_remote_buffer(1, reg_hd.buf_id)
        barex_engine.unregister_buffer(reg_g.buf_id)
        barex_engine.unregister_buffer(reg_hd.buf_id)
        barex_engine.unregister_buffer(reg_hs.buf_id)


@requires_barex_silicon
def test_raw_cudamalloc_and_cudahostalloc_buffers(barex_engine) -> None:
    """Explicitly verify raw cudaMalloc() VRAM and cudaHostAlloc() pinned Host RAM."""
    import ctypes
    from integrations.mooncake_tent_ppu import OP_READ, OP_WRITE

    cudart = ctypes.CDLL("/usr/local/PPU_SDK/CUDA_SDK/lib64/libcudart.so")
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int
    cudart.cudaHostAlloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    cudart.cudaHostAlloc.restype = ctypes.c_int
    cudart.cudaFreeHost.argtypes = [ctypes.c_void_p]
    cudart.cudaFreeHost.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    cudart.cudaMemcpy.restype = ctypes.c_int

    size_bytes = 2 * 1024 * 1024
    dev_src = ctypes.c_void_p(0)
    dev_dst = ctypes.c_void_p(0)
    host_src = ctypes.c_void_p(0)
    host_dst = ctypes.c_void_p(0)

    assert cudart.cudaMalloc(ctypes.byref(dev_src), size_bytes) == 0
    assert cudart.cudaMalloc(ctypes.byref(dev_dst), size_bytes) == 0
    assert cudart.cudaHostAlloc(ctypes.byref(host_src), size_bytes, 0) == 0
    assert cudart.cudaHostAlloc(ctypes.byref(host_dst), size_bytes, 0) == 0

    try:
        # Fill host_src with deterministic non-trivial pattern and zero host_dst
        pattern = bytes(((i * 131 + 17) & 0xFF) for i in range(size_bytes))
        ctypes.memmove(host_src.value, pattern, size_bytes)
        ctypes.memset(host_dst.value, 0, size_bytes)
        # Copy pattern -> dev_src (H2D=1) and zero -> dev_dst (H2D=1)
        assert cudart.cudaMemcpy(dev_src, host_src, size_bytes, 1) == 0
        assert cudart.cudaMemcpy(dev_dst, host_dst, size_bytes, 1) == 0
        torch.cuda.synchronize()

        h_dsrc = barex_engine.register_buffer(dev_src.value, size_bytes, is_gpu=True)
        h_ddst = barex_engine.register_buffer(dev_dst.value, size_bytes, is_gpu=True)
        h_hsrc = barex_engine.register_buffer(host_src.value, size_bytes, is_gpu=False)
        h_hdst = barex_engine.register_buffer(host_dst.value, size_bytes, is_gpu=False)
        try:
            barex_engine.register_remote_meta(1, h_ddst.to_remote_meta())
            barex_engine.register_remote_meta(1, h_hdst.to_remote_meta())

            # cudaMalloc -> cudaMalloc WriteBatch
            sp, nb = barex_engine.transfer_sync(
                1, OP_WRITE, h_dsrc.base_addr, h_ddst.base_addr, size_bytes
            )
            assert sp == 1 and nb == size_bytes
            # cudaHostAlloc reads back from cudaMalloc dst via ReadBatch
            sp_r, nb_r = barex_engine.transfer_sync(
                1, OP_READ, h_hdst.base_addr, h_ddst.base_addr, size_bytes
            )
            assert sp_r == 1 and nb_r == size_bytes
            got = ctypes.string_at(host_dst.value, size_bytes)
            assert got == pattern

            # cudaHostAlloc -> cudaHostAlloc WriteBatch
            ctypes.memset(host_dst.value, 0, size_bytes)
            sp_h, nb_h = barex_engine.transfer_sync(
                1, OP_WRITE, h_hsrc.base_addr, h_hdst.base_addr, size_bytes
            )
            assert sp_h == 1 and nb_h == size_bytes
            assert ctypes.string_at(host_dst.value, size_bytes) == pattern
        finally:
            barex_engine.unregister_remote_buffer(1, h_hdst.buf_id)
            barex_engine.unregister_remote_buffer(1, h_ddst.buf_id)
            barex_engine.unregister_buffer(h_hdst.buf_id)
            barex_engine.unregister_buffer(h_hsrc.buf_id)
            barex_engine.unregister_buffer(h_ddst.buf_id)
            barex_engine.unregister_buffer(h_dsrc.buf_id)
    finally:
        cudart.cudaFreeHost(host_dst)
        cudart.cudaFreeHost(host_src)
        cudart.cudaFree(dev_dst)
        cudart.cudaFree(dev_src)


@requires_barex_silicon
def test_multi_chunk_boundary_crossing_symmetric_and_asymmetric(barex_engine) -> None:
    """Verify exact splitting across 64 MiB MR boundaries (both symmetric & asymmetric)."""
    from integrations.mooncake_tent_ppu import OP_READ, OP_WRITE

    total = 128 * 1024 * 1024
    src = torch.empty(total, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(314159)
    src.random_(0, 256, generator=g)
    dst = torch.zeros(total, dtype=torch.uint8, device="cuda")
    small = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    h_src = barex_engine.register_tensor(src)
    h_dst = barex_engine.register_tensor(dst)
    h_small = barex_engine.register_tensor(small)
    try:
        assert len(h_src.chunks) == 2 and len(h_dst.chunks) == 2 and len(h_small.chunks) == 1
        barex_engine.register_remote_meta(1, h_dst.to_remote_meta())
        barex_engine.register_remote_meta(1, h_small.to_remote_meta())

        off = 63 * 1024 * 1024
        length = 4 * 1024 * 1024

        # 1. Symmetric boundary crossing: local [63..67 MiB) -> remote [63..67 MiB)
        spans, nbytes = barex_engine.transfer_sync(
            1, OP_WRITE, h_src.base_addr + off, h_dst.base_addr + off, length
        )
        torch.cuda.synchronize()
        assert spans == 2 and nbytes == length
        assert int((src[off : off + length] != dst[off : off + length]).sum().item()) == 0
        assert int((dst[:off] != 0).sum().item()) == 0
        assert int((dst[off + length :] != 0).sum().item()) == 0

        # 2. Asymmetric 2:1 (2 local chunks -> 1 remote chunk):
        #    local [63..67 MiB) -> small [0..4 MiB)
        spans21, nbytes21 = barex_engine.transfer_sync(
            1, OP_WRITE, h_src.base_addr + off, h_small.base_addr, length
        )
        torch.cuda.synchronize()
        assert spans21 == 2 and nbytes21 == length
        assert int((src[off : off + length] != small).sum().item()) == 0

        # 3. Asymmetric 1:2 (1 local chunk -> 2 remote chunks):
        #    small [0..4 MiB) -> dst [62..66 MiB)
        off2 = 62 * 1024 * 1024
        dst.zero_()
        torch.cuda.synchronize()
        spans12, nbytes12 = barex_engine.transfer_sync(
            1, OP_WRITE, h_small.base_addr, h_dst.base_addr + off2, length
        )
        torch.cuda.synchronize()
        assert spans12 == 2 and nbytes12 == length
        assert int((small != dst[off2 : off2 + length]).sum().item()) == 0
        assert int((dst[:off2] != 0).sum().item()) == 0

        # 4. Asymmetric ReadBatch (1 local chunk reads across 2 remote chunks):
        #    small <- dst [62..66 MiB)
        small.zero_()
        torch.cuda.synchronize()
        spans_r, nbytes_r = barex_engine.transfer_sync(
            1, OP_READ, h_small.base_addr, h_dst.base_addr + off2, length
        )
        torch.cuda.synchronize()
        assert spans_r == 2 and nbytes_r == length
        assert int((small != src[off : off + length]).sum().item()) == 0

        # 5. Multi-request batched WriteBatch combining sub-chunk and boundary-crossing spans
        dst.zero_()
        torch.cuda.synchronize()
        batch_spans, batch_bytes = barex_engine.transfer_batch_sync(
            1,
            OP_WRITE,
            [h_src.base_addr + 4096, h_src.base_addr + off],
            [h_dst.base_addr + 4096, h_dst.base_addr + off],
            [64 * 1024, length],
        )
        torch.cuda.synchronize()
        assert batch_spans == 3  # 1 + 2 spans
        assert batch_bytes == 64 * 1024 + length
        assert int((src[4096 : 4096 + 64 * 1024] != dst[4096 : 4096 + 64 * 1024]).sum().item()) == 0
        assert int((src[off : off + length] != dst[off : off + length]).sum().item()) == 0
    finally:
        barex_engine.unregister_remote_buffer(1, h_small.buf_id)
        barex_engine.unregister_remote_buffer(1, h_dst.buf_id)
        barex_engine.unregister_buffer(h_small.buf_id)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


@requires_barex_silicon
def test_unregistered_and_oob_fail_closed(barex_engine) -> None:
    """Verify unregistered buffers and out-of-bounds transfers fail cleanly (all-or-nothing)."""
    from integrations.mooncake_tent_ppu import OP_WRITE, TentBarexError

    t = torch.zeros(64 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    h = barex_engine.register_tensor(t)
    try:
        barex_engine.register_remote_meta(1, h.to_remote_meta())
        # OOB length exceeds registered 64 KiB buffer
        with pytest.raises(TentBarexError):
            barex_engine.transfer_sync(
                1, OP_WRITE, h.base_addr, h.base_addr, 128 * 1024
            )
        # Unregistered address
        with pytest.raises(TentBarexError):
            barex_engine.transfer_sync(1, OP_WRITE, 0x1000, h.base_addr, 4096)
    finally:
        barex_engine.unregister_remote_buffer(1, h.buf_id)
        barex_engine.unregister_buffer(h.buf_id)


@requires_barex_silicon
def test_expandable_segments_vmm_fail_closed_subprocess() -> None:
    """Verify fail-closed VMM/expandable_segments:True detection in an isolated subprocess."""
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["ACCL_LOG_LEVEL"] = "WARN"
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )

    code = r"""
import torch
from integrations.mooncake_tent_ppu import TentBarexBridge, TentBarexError

t4 = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
t64 = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
torch.cuda.synchronize()

assert TentBarexBridge.is_vmm_ptr(t4.data_ptr()), "Expected VMM detection on 4 MiB expandable_segments tensor"
assert TentBarexBridge.is_vmm_ptr(t64.data_ptr()), "Expected VMM detection on 64 MiB expandable_segments tensor"

# 1. Default fail-closed guard (reject_vmm=True) rejects BOTH 4 MiB and 64 MiB cleanly
with TentBarexBridge(reject_vmm=True) as eng:
    for name, ten in [("4MiB", t4), ("64MiB", t64)]:
        try:
            eng.register_tensor(ten)
            raise AssertionError(f"Expected TentBarexError for VMM {name}")
        except TentBarexError as e:
            msg = str(e)
            assert "VMM" in msg or "expandable_segments" in msg, f"Uninformative error: {msg}"

    # 2. Even if bypassing pre-check via raw_reg_probe, 64 MiB VMM fails cleanly at driver (EINVAL -> BAREX_ERR_MR)
    rc64, msg64 = eng.raw_reg_probe(t64.data_ptr(), t64.numel(), is_gpu=True)
    assert rc64 == 3, f"Expected BAREX_ERR_MR (3) on raw 64 MiB VMM probe, got {rc64}: {msg64}"

print("VMM_FAIL_CLOSED_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "VMM_FAIL_CLOSED_OK" in proc.stdout


@requires_barex_silicon
def test_2node_worker_script_loopback_mode(tmp_path: Path) -> None:
    """Verify scripts/run_2node_barex_worker.py --loopback end-to-end."""
    out_json = tmp_path / "loopback_worker.json"
    env = os.environ.copy()
    env["ACCL_LOG_LEVEL"] = "WARN"
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(WORKER_SCRIPT),
            "--loopback",
            "--sizes",
            "4KiB,64KiB,1MiB,64MiB,128MiB",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--output",
            str(out_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    assert out_json.is_file(), proc.stderr
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "single_node_loopback"
    assert data["device_name"] == "vsolar_0"
    assert data["registered_chunks_128MiB"] == 2
    assert data["boundary_63MiB_plus_4MiB"]["write_spans"] == 2
    assert data["boundary_63MiB_plus_4MiB"]["write_diff_bytes"] == 0
    assert data["boundary_63MiB_plus_4MiB"]["read_spans"] == 2
    assert data["boundary_63MiB_plus_4MiB"]["read_diff_bytes"] == 0
    assert len(data["write_batch"]) == 5
    assert len(data["read_batch"]) == 5
    for row in data["write_batch"] + data["read_batch"]:
        assert row["diff_bytes"] == 0
        assert row["bw_GB_s"] > 0


# ---------------------------------------------------------------------------
# 3. Codex Audit Regression Tests (P1 + P2)
# ---------------------------------------------------------------------------


@requires_barex_silicon
def test_standalone_exact_addr_len_identity_and_overlap_safety(barex_engine) -> None:
    """Overlapping/duplicate registration fails cleanly without corrupting existing MR."""
    from integrations.mooncake_tent_ppu import OP_WRITE, TentBarexError

    base = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(4242)
    base.random_(0, 256, generator=g)
    dst = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    first_4m = base[: 4 * 1024 * 1024]
    h_first = barex_engine.register_tensor(first_4m)
    h_dst = barex_engine.register_tensor(dst)
    try:
        # Same base address with different length (8 MiB) must fail cleanly
        with pytest.raises(TentBarexError):
            barex_engine.register_tensor(base)
        # Overlapping interior slice must also fail cleanly
        with pytest.raises(TentBarexError):
            barex_engine.register_tensor(base[4096 : 4096 + 4 * 1024 * 1024])

        # Original (base, 4 MiB) registration must remain intact and functional
        barex_engine.register_remote_meta(1, h_dst.to_remote_meta())
        sp, nb = barex_engine.transfer_sync(
            1, OP_WRITE, h_first.base_addr, h_dst.base_addr, first_4m.numel()
        )
        torch.cuda.synchronize()
        assert sp == 1 and nb == first_4m.numel()
        assert int((first_4m != dst).sum().item()) == 0
    finally:
        barex_engine.unregister_remote_buffer(1, h_dst.buf_id)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_first.buf_id)


@requires_barex_silicon
def test_standalone_vmm_probe_fail_closed_semantics(barex_engine) -> None:
    """probe_vmm_ptr returns -1 on invalid/null ptr (fail-closed) and 0 on cudaMalloc."""
    from integrations.mooncake_tent_ppu import TentBarexBridge

    assert TentBarexBridge.probe_vmm_ptr(0) == -1
    t = torch.empty(64 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    assert TentBarexBridge.probe_vmm_ptr(t.data_ptr()) == 0


@requires_barex_silicon
def test_standalone_multi_nic_key_mismatch_fails_closed(barex_engine) -> None:
    """Remote chunk missing rkey for the channel's peer NIC must fail closed."""
    from integrations.mooncake_tent_ppu import MrChunkInfo, OP_WRITE, TentBarexError

    src = torch.zeros(64 * 1024, dtype=torch.uint8, device="cuda")
    dst = torch.zeros(64 * 1024, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    h_src = barex_engine.register_tensor(src)
    h_dst = barex_engine.register_tensor(dst)
    try:
        # Register remote metadata with ONLY a non-existent NIC id (99)
        bad_chunks = [
            MrChunkInfo(
                addr=h_dst.chunks[0].addr,
                length=h_dst.chunks[0].length,
                lkey=0,
                rkey=h_dst.chunks[0].rkey,
                nic_id=99,
            )
        ]
        barex_engine.register_remote_buffer(
            peer_id=1,
            remote_buf_id=999999,
            base_addr=h_dst.base_addr,
            total_length=h_dst.total_length,
            is_gpu=True,
            chunks=bad_chunks,
        )
        with pytest.raises(TentBarexError, match="missing rkey"):
            barex_engine.transfer_sync(
                1, OP_WRITE, h_src.base_addr, h_dst.base_addr, 64 * 1024
            )
    finally:
        barex_engine.unregister_remote_buffer(1, 999999)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


@requires_barex_silicon
def test_standalone_peer_reconnect_channel_lifetime_safety(barex_engine) -> None:
    """Reconnecting peer replaces ManagedChannel cleanly without racing transfers."""
    from integrations.mooncake_tent_ppu import OP_WRITE, get_primary_ipv4

    ip = get_primary_ipv4()
    src = torch.empty(1 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(555)
    src.random_(0, 256, generator=g)
    dst = torch.zeros_like(src)
    torch.cuda.synchronize()

    h_src = barex_engine.register_tensor(src)
    h_dst = barex_engine.register_tensor(dst)
    try:
        barex_engine.connect_peer(2, ip, barex_engine.listen_port, num_channels=2)
        barex_engine.register_remote_meta(2, h_dst.to_remote_meta())
        # Reconnect same peer_id (closes old ManagedChannels, opens fresh ones)
        barex_engine.connect_peer(2, ip, barex_engine.listen_port, num_channels=1)
        sp, nb = barex_engine.transfer_sync(
            2, OP_WRITE, h_src.base_addr, h_dst.base_addr, src.numel()
        )
        torch.cuda.synchronize()
        assert sp == 1 and nb == src.numel()
        assert int((src != dst).sum().item()) == 0
    finally:
        barex_engine.disconnect_peer(2)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


def test_2node_worker_non_loopback_ip_and_honest_mode_labeling(monkeypatch) -> None:
    """Verify 2-node mode rejects 127.x and honestly distinguishes same-host vs cross-node."""
    import importlib.util
    from integrations.mooncake_tent_ppu import TentBarexError, get_primary_ipv4

    # 1. Non-loopback enforcement when allow_loopback_fallback=False
    monkeypatch.setenv("BAREX_BIND_IP", "127.0.0.1")
    with pytest.raises(TentBarexError, match="loopback"):
        get_primary_ipv4(allow_loopback_fallback=False)
    # Loopback fallback still works when explicitly permitted
    assert get_primary_ipv4(allow_loopback_fallback=True) == "127.0.0.1"
    monkeypatch.delenv("BAREX_BIND_IP", raising=False)

    # 2. Honest mode labeling & explicit socket I/O timeouts in run_2node_barex_worker.py
    spec = importlib.util.spec_from_file_location("run_2node_barex_worker", WORKER_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.CONTROL_IO_TIMEOUT_S > 0
    assert mod.CONTROL_CONNECT_ATTEMPT_TIMEOUT_S > 0
    assert mod.classify_2node_mode("node-a", "node-b", "10.0.0.1", "10.0.0.2") == "cross_node_2node"
    assert mod.classify_2node_mode("node-a", "node-a", "10.0.0.1", "10.0.0.1") == "same_host_2proc"
    assert mod.classify_2node_mode("node-a", "node-b", "10.0.0.1", "10.0.0.1") == "same_host_2proc"
    assert mod.classify_2node_mode("", "node-b", "10.0.0.1", "10.0.0.2") == "same_host_2proc"

    # 3. Peer-supplied slice bounds validation
    mod.validate_slice_bounds(0, 4096, 4096)
    mod.validate_slice_bounds(1024, 3072, 4096)
    for bad_off, bad_sz in [(-1, 16), (0, -1), (2048, 2049), (4097, 0)]:
        with pytest.raises(ValueError):
            mod.validate_slice_bounds(bad_off, bad_sz, 4096)


@requires_barex_silicon
def test_standalone_overlapping_remote_buffer_rejected(barex_engine) -> None:
    """Overlapping remote buffer must be rejected so it cannot shadow a containing range."""
    from integrations.mooncake_tent_ppu import MrChunkInfo, OP_WRITE, TentBarexError

    src = torch.empty(4 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(9876)
    src.random_(0, 256, generator=g)
    dst = torch.zeros_like(src)
    torch.cuda.synchronize()

    h_src = barex_engine.register_tensor(src)
    h_dst = barex_engine.register_tensor(dst)
    try:
        barex_engine.register_remote_meta(1, h_dst.to_remote_meta())
        # Attempt to register a smaller overlapping remote buffer inside h_dst
        sub_chunk = MrChunkInfo(
            addr=h_dst.base_addr + 4096,
            length=64 * 1024,
            lkey=0,
            rkey=h_dst.chunks[0].rkey,
            nic_id=h_dst.chunks[0].nic_id,
        )
        with pytest.raises(TentBarexError, match="Overlapping remote buffer"):
            barex_engine.register_remote_buffer(
                peer_id=1,
                remote_buf_id=888888,
                base_addr=sub_chunk.addr,
                total_length=sub_chunk.length,
                is_gpu=True,
                chunks=[sub_chunk],
            )
        # Original 4 MiB remote registration remains intact and transfers cleanly
        sp, nb = barex_engine.transfer_sync(
            1, OP_WRITE, h_src.base_addr, h_dst.base_addr, src.numel()
        )
        torch.cuda.synchronize()
        assert sp == 1 and nb == src.numel()
        assert int((src != dst).sum().item()) == 0
    finally:
        barex_engine.unregister_remote_buffer(1, h_dst.buf_id)
        barex_engine.unregister_buffer(h_dst.buf_id)
        barex_engine.unregister_buffer(h_src.buf_id)


@requires_barex_silicon
def test_bridge_close_thread_safety_and_closed_guard() -> None:
    """Concurrent close() waits for in-flight ctypes calls and blocks subsequent calls."""
    import threading
    from integrations.mooncake_tent_ppu import TentBarexBridge, TentBarexError

    eng = TentBarexBridge()
    errors = []

    def reader() -> None:
        for _ in range(50):
            try:
                _ = eng.listen_port
                _ = eng.device_name
            except TentBarexError:
                return
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
                return

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    eng.close()
    eng.close()  # Idempotent second close
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()
    assert not errors
    with pytest.raises(TentBarexError, match="closed"):
        _ = eng.listen_port


def test_round3_patch2_ownership_deregister_and_connect_invariants() -> None:
    """Verify Codex Round 3 C++ ownership, retry, deregister, and connect fixes in Patch 2."""
    patch2_text = PATCH2.read_text(encoding="utf-8")
    # Extract added lines belonging to barex_transport.cpp
    marker = "diff --git a/mooncake-transfer-engine/tent/src/transport/barex/barex_transport.cpp"
    idx = patch2_text.find(marker)
    assert idx != -1, "barex_transport.cpp missing from Patch 2"
    next_diff = patch2_text.find("\ndiff --git ", idx + len(marker))
    section = patch2_text[idx : next_diff if next_diff != -1 else len(patch2_text)]
    cpp_lines = [
        ln[1:]
        for ln in section.splitlines()
        if ln.startswith("+") and not ln.startswith("+++")
    ]
    cpp_src = "\n".join(cpp_lines)

    # Fix #1: Heap-owned BarexRuntimeCore and zero raw `[this` lambda captures
    assert "BarexRuntimeCore" in cpp_src
    assert "[this" not in cpp_src, "Found raw [this capture in Patch 2 barex_transport.cpp"

    # Fix #2: tracksLocalBuffer checks presence in core_->buffers, and
    # removeMemoryBuffer returns TooManyRequests without mutating deferred state
    tlb_idx = cpp_src.find("bool BarexTransport::tracksLocalBuffer")
    assert tlb_idx != -1
    tlb_body = cpp_src[tlb_idx : tlb_idx + 500]
    assert "core_->buffers.find(BarexBufferKey{desc.addr, desc.length})" in tlb_body
    assert "core_->buffers.end()" in tlb_body

    rmb_idx = cpp_src.find("Status BarexTransport::removeMemoryBuffer")
    assert rmb_idx != -1
    rmb_body = cpp_src[rmb_idx : rmb_idx + 2800]
    assert "Status::TooManyRequests" in rmb_body
    # Fix #3: Keeps buffer in overlap index (deregistering) across DeregUserMr
    # and checks DeregUserMr return status before erasing
    assert "deregistering" in rmb_body
    assert "deregisterBufferChunks" in cpp_src
    assert "BAREX_SUCCESS" in cpp_src

    # Fix #5: Connect deadline checks state->done under state->mu
    assert "state->done" in cpp_src
    assert "state->cv.wait_for" in cpp_src


def test_round3_standalone_ownership_deregister_timeout_and_connect_invariants() -> None:
    """Verify Codex Round 3 fixes in standalone tent_barex_engine.{h,cpp}."""
    hdr = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.h"
    ).read_text(encoding="utf-8")
    cpp = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.cpp"
    ).read_text(encoding="utf-8")

    # Fix #1: Shared BarexRuntimeCore and zero raw `[this` captures
    assert "struct BarexRuntimeCore" in hdr
    assert "[this" not in cpp, "Found raw [this capture in standalone tent_barex_engine.cpp"

    # Fix #3: Keep buffer in overlap index with deregistering across DeregUserMr
    # and check BAREX_SUCCESS before erasing
    assert "deregistering" in hdr
    assert "deregisterBufferChunks" in cpp
    assert "if (br == BAREX_SUCCESS)" in cpp

    # Fix #4: Per-group op state prevents false quarantine on timeout
    assert "struct GroupOpState" in cpp
    assert "op_state->pin_released" in cpp

    # Fix #5: Connect deadline checks state->done under state->mu
    assert "state->done" in cpp
    assert "state->cv.wait_for" in cpp


def test_round4_patch2_notify_guard_exclusive_dereg_rollback_and_rkey_scrub() -> None:
    """Verify Codex Round 4 teardown, rollback, and rkey-scrub invariants in Patch 2."""
    patch2_text = PATCH2.read_text(encoding="utf-8")

    # Fix #1: Guard notify_progress() against post-quiesce() / post-teardown callbacks
    assert "std::mutex notify_mu;" in patch2_text
    assert "bool notify_disabled{false};" in patch2_text
    assert "if (!core->notify_disabled && notify_progress)" in patch2_text
    assert "core->notify_disabled = true;" in patch2_text
    assert "core_->notify_disabled = true;" in patch2_text

    # Fix #2: Exclusive deregistering claim preventing double DeregUserMr
    assert "!buf->deregistering.load(std::memory_order_acquire)" in patch2_text

    # Fix #3: Registration rollback checks DeregUserMr and inserts tombstones
    # before removing pending_registrations
    assert "rollback_registered_chunks" in patch2_text
    assert "Barex registration rollback DeregUserMr" in patch2_text

    # Fix #4: Partial deregistration tracks per-chunk status, compacts surviving
    # failed chunks in place on the single record, scrubs BAREX from BufferDesc,
    # and propagates scrub in TransferEngineImpl::deregisterRemovedBuffer
    assert "chunk_deregistered" in patch2_text
    assert "findMatchingOrOverlappingQuarantinedLocked" in patch2_text
    assert "hasOverlappingQuarantinedLocked" in patch2_text
    assert "scrubbed_from_transports" in patch2_text
    assert "scrubbed_from_attrs" in patch2_text


def test_round4_standalone_close_quarantine_and_dereg_invariants() -> None:
    """Verify Round 4 standalone C++ teardown signaling and Python tensor quarantine."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    hdr = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.h"
    ).read_text(encoding="utf-8")
    cpp = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.cpp"
    ).read_text(encoding="utf-8")

    assert "bool shutdown();" in hdr
    assert "int tent_barex_destroy(void* handle);" in hdr
    assert "int tent_barex_is_range_quarantined(" in hdr
    assert "rollback_registered_chunks" in cpp
    assert "return drained_cleanly ? 0 : ETIMEDOUT;" in cpp

    # Behavioral test of TentBarexBridge._registered_tensors + _GLOBAL_QUARANTINED_TENSORS
    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class FakeLib:
        def __init__(self, destroy_rc: int = 0) -> None:
            self.destroy_rc = destroy_rc
            self.next_id = 100
            self.unreg_rc = 0

        def tent_barex_create(self, *args):
            return 0x1234

        def tent_barex_destroy(self, handle):
            return self.destroy_rc

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            self.next_id += 1
            out_id._obj.value = self.next_id
            out_n._obj.value = 1
            self._last_reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._last_reg[0]
            arr[0].length = self._last_reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_unregister_buffer(self, handle, buf_id, err, err_len):
            return self.unreg_rc

    # Case 1: unregister_tensor drops reference ONLY on success; clean close() releases all
    orig_load = bb.load_library
    fake_clean = FakeLib(destroy_rc=0)
    bb.load_library = lambda *a, **k: fake_clean
    try:
        eng = bb.TentBarexBridge()
        t1 = FakeTensor(0x10000, 4096)
        t2 = FakeTensor(0x20000, 4096)
        h1 = eng.register_tensor(t1)
        h2 = eng.register_tensor(t2)
        assert (0x10000, 4096) in eng._registered_tensors
        assert (0x20000, 4096) in eng._registered_tensors

        # Failed unregister must retain the tensor reference
        fake_clean.unreg_rc = -1
        with pytest.raises(bb.TentBarexError):
            eng.unregister_tensor(h1)
        assert (0x10000, 4096) in eng._registered_tensors

        # Successful unregister drops the reference
        fake_clean.unreg_rc = 0
        eng.unregister_tensor(h1)
        assert (0x10000, 4096) not in eng._registered_tensors
        assert (0x20000, 4096) in eng._registered_tensors

        # Clean close() does not quarantine or raise
        before_q = len(bb._GLOBAL_QUARANTINED_TENSORS)
        eng.close()
        assert len(bb._GLOBAL_QUARANTINED_TENSORS) == before_q
        assert len(eng._registered_tensors) == 0
    finally:
        bb.load_library = orig_load

    # Case 2: undrained close() (rc != 0) moves remaining tensors into
    # _GLOBAL_QUARANTINED_TENSORS so GC cannot free them and raises RuntimeError
    fake_undrained = FakeLib(destroy_rc=110)  # ETIMEDOUT
    bb.load_library = lambda *a, **k: fake_undrained
    quarantined_ref = None
    before_q = len(bb._GLOBAL_QUARANTINED_TENSORS)
    try:
        eng2 = bb.TentBarexBridge()
        t_live = FakeTensor(0x30000, 8192)
        quarantined_ref = weakref.ref(t_live)
        eng2.register_tensor(t_live)
        del t_live
        with pytest.raises(
            RuntimeError,
            match="BarexBridge.close\\(\\) returned before RDMA drained; backing tensors quarantined",
        ):
            eng2.close()
        gc.collect()
        assert len(bb._GLOBAL_QUARANTINED_TENSORS) == before_q + 1
        assert quarantined_ref() is not None, "Quarantined tensor was prematurely GC'd"
    finally:
        bb.load_library = orig_load
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng2._bridge_seq, None)
        with bb._GLOBAL_QUARANTINED_TENSORS_LOCK:
            del bb._GLOBAL_QUARANTINED_TENSORS[before_q:]



def test_round5_single_source_of_truth_and_overlapping_quarantined_match() -> None:
    """Verify Round 5 elimination of duplicate quarantine vectors & locked counts."""
    patch2_text = PATCH2.read_text(encoding="utf-8")
    hdr = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.h"
    ).read_text(encoding="utf-8")
    cpp = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.cpp"
    ).read_text(encoding="utf-8")

    # Single source of truth: no redundant quarantined_buffers vector anywhere
    assert "quarantined_buffers" not in patch2_text
    assert "quarantined_buffers" not in hdr
    assert "quarantined_buffers" not in cpp

    # Patch 2 snapshots quarantined_count under buffers_mutex before logging
    assert "quarantined_count = core_->buffers.size();" in patch2_text
    assert "hasOverlappingQuarantinedLocked" in patch2_text
    assert "findMatchingOrOverlappingQuarantinedLocked" in patch2_text

    # Standalone exposes rollback quarantine status and range query
    assert "rollback_quarantined ? -2 : -1" in cpp
    assert "isRangeQuarantined" in cpp


def test_round5_rollback_quarantine_and_concurrent_reg_unreg_ownership() -> None:
    """Verify mock failed-rollback tensor quarantine and concurrent reg/unreg ownership."""
    import gc
    import threading
    import time
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int, tag: str = "") -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.tag = tag
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    # 1. Mock failed registration rollback leaving a quarantined MR must retain
    #    the backing tensor in _GLOBAL_QUARANTINED_TENSORS before raising.
    class RollbackLib:
        def __init__(self, reg_rc: int, range_quarantined: int) -> None:
            self.reg_rc = reg_rc
            self.range_quarantined = range_quarantined

        def tent_barex_create(self, *args):
            return 0x2222

        def tent_barex_destroy(self, handle):
            return 0

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            err.value = b"partial rollback DeregUserMr failed"
            return self.reg_rc

        def tent_barex_is_range_quarantined(self, handle, addr, length):
            return self.range_quarantined

    orig_load = bb.load_library
    before_q = len(bb._GLOBAL_QUARANTINED_TENSORS)
    try:
        # 1a. rc == -2 (explicit rollback quarantine)
        bb.load_library = lambda *a, **k: RollbackLib(reg_rc=-2, range_quarantined=1)
        eng = bb.TentBarexBridge()
        t_q1 = FakeTensor(0x40000, 128 * 1024 * 1024, "q1")
        ref1 = weakref.ref(t_q1)
        with pytest.raises(bb.TentBarexError, match="rollback"):
            eng.register_tensor(t_q1)
        del t_q1
        gc.collect()
        assert len(bb._GLOBAL_QUARANTINED_TENSORS) == before_q + 1
        assert ref1() is not None, "Rollback-quarantined tensor (rc=-2) was GC'd"
        eng.close()

        # 1b. rc == -1 with range query returning 1
        bb.load_library = lambda *a, **k: RollbackLib(reg_rc=-1, range_quarantined=1)
        eng_b = bb.TentBarexBridge()
        t_q2 = FakeTensor(0x50000, 128 * 1024 * 1024, "q2")
        ref2 = weakref.ref(t_q2)
        with pytest.raises(bb.TentBarexError):
            eng_b.register_tensor(t_q2)
        del t_q2
        gc.collect()
        assert len(bb._GLOBAL_QUARANTINED_TENSORS) == before_q + 2
        assert ref2() is not None, "Rollback-quarantined tensor (query=1) was GC'd"
        eng_b.close()

        # 1c. Clean failure (rc == -1, range_quarantined == 0) must NOT quarantine
        bb.load_library = lambda *a, **k: RollbackLib(reg_rc=-1, range_quarantined=0)
        eng_c = bb.TentBarexBridge()
        t_clean = FakeTensor(0x60000, 4096, "clean")
        ref_clean = weakref.ref(t_clean)
        with pytest.raises(bb.TentBarexError):
            eng_c.register_tensor(t_clean)
        del t_clean
        gc.collect()
        assert len(bb._GLOBAL_QUARANTINED_TENSORS) == before_q + 2
        assert ref_clean() is None, "Clean failed registration should not leak tensor"
        eng_c.close()
    finally:
        bb.load_library = orig_load
        with bb._GLOBAL_QUARANTINED_TENSORS_LOCK:
            del bb._GLOBAL_QUARANTINED_TENSORS[before_q:]


    # 2. Concurrent unregister_tensor (old handle) vs register_tensor (new tensor
    #    at same addr/len): serialized by _reg_lock + monotonic tokens so the old
    #    unregister can NEVER evict the new tensor reference.
    class ConcurrentOwnershipLib:
        def __init__(self) -> None:
            self.active: dict[tuple[int, int], int] = {}
            self.id_to_range: dict[int, tuple[int, int]] = {}
            self.next_id = 10
            self.mu = threading.Lock()
            self.unreg_started = threading.Event()

        def tent_barex_create(self, *args):
            return 0x3333

        def tent_barex_destroy(self, handle):
            return 0

        def tent_barex_is_range_quarantined(self, handle, addr, length):
            return 0

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            rng = (addr, length)
            with self.mu:
                if rng in self.active:
                    err.value = b"already registered"
                    return -1
                self.next_id += 1
                bid = self.next_id
                self.active[rng] = bid
                self.id_to_range[bid] = rng
                out_id._obj.value = bid
                out_n._obj.value = 1
                self._last = rng
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            with self.mu:
                rng = self.id_to_range[buf_id]
            arr[0].addr = rng[0]
            arr[0].length = rng[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_unregister_buffer(self, handle, buf_id, err, err_len):
            self.unreg_started.set()
            # Sleep briefly while holding _reg_lock so the concurrent re-register
            # thread is guaranteed to contend on _reg_lock right behind us.
            time.sleep(0.05)
            with self.mu:
                rng = self.id_to_range.pop(buf_id, None)
                if rng is None:
                    err.value = b"unknown buf_id"
                    return -1
                self.active.pop(rng, None)
            return 0

    fake_conc = ConcurrentOwnershipLib()
    bb.load_library = lambda *a, **k: fake_conc
    try:
        eng_d = bb.TentBarexBridge()
        t_old = FakeTensor(0x70000, 4096, "old")
        t_new = FakeTensor(0x70000, 4096, "new")
        h_old = eng_d.register_tensor(t_old)

        errors: list[Exception] = []
        new_handle_box: list[bb.BufferHandle] = []

        def do_unreg() -> None:
            try:
                eng_d.unregister_tensor(h_old)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        def do_rereg() -> None:
            fake_conc.unreg_started.wait(timeout=2.0)
            try:
                new_handle_box.append(eng_d.register_tensor(t_new))
            except Exception as e:  # pragma: no cover
                errors.append(e)

        th_unreg = threading.Thread(target=do_unreg)
        th_rereg = threading.Thread(target=do_rereg)
        th_unreg.start()
        th_rereg.start()
        th_unreg.join(timeout=5.0)
        th_rereg.join(timeout=5.0)
        assert not errors, f"Unexpected concurrent reg/unreg error: {errors}"
        assert len(new_handle_box) == 1
        # The newer tensor MUST still be owned at (0x70000, 4096) — never evicted
        # by the older unregister!
        assert eng_d._registered_tensors.get((0x70000, 4096)) is t_new
        eng_d.unregister_tensor(new_handle_box[0])
        assert (0x70000, 4096) not in eng_d._registered_tensors
        eng_d.close()
    finally:
        bb.load_library = orig_load


def test_round6_patch2_rollback_unregister_and_scrubbed_reregister_guards() -> None:
    """Verify Round 6 TENT guards for rollback-quarantined unregister & scrubbed re-register."""
    patch2_text = PATCH2.read_text(encoding="utf-8")

    # Transport::hasQuarantinedBuffer + removeQuarantinedBuffer + BarexTransport overrides
    assert "virtual bool hasQuarantinedBuffer(const BufferDesc&) const { return false; }" in patch2_text
    assert "virtual Status removeQuarantinedBuffer(const BufferDesc&)" in patch2_text
    assert "bool BarexTransport::hasQuarantinedBuffer(const BufferDesc& desc) const" in patch2_text
    assert "Status BarexTransport::removeQuarantinedBuffer(const BufferDesc& desc)" in patch2_text

    # Fix #1: unregisterLocalMemory calls dedicated removeQuarantinedBuffer when !removed
    assert "transport_list_[BAREX]->removeQuarantinedBuffer(" in patch2_text
    assert "Point lookup for unregisterLocalMemory(addr, 0)" in patch2_text

    # Fix #2: registerLocalMemory validates quarantined/scrubbed descriptors atomically
    # under SegmentTracker::addInBatch lock via pre_validate
    assert "pre_validate" in patch2_text
    assert "barex_pre_validate" in patch2_text
    assert "Cannot register memory range overlapping a quarantined " in patch2_text
    assert "Existing registration was scrubbed or has no " in patch2_text
    assert "bool barex_scrubbed{false};" in patch2_text
    # Rollback tombstone preserves original (desc.addr, desc.length) key
    assert "core_->buffers[key] = std::move(tomb);" in patch2_text


def test_round6_raw_register_buffer_quarantined_error_chunk_lock_and_stale_so(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify TentBarexQuarantinedError on raw register_buffer(), locked chunk query, and stale-.so rebuild."""
    import os
    from integrations.mooncake_tent_ppu import (
        TentBarexError,
        TentBarexQuarantinedError,
        barex_bridge as bb,
    )

    # 1. Locked chunk snapshot in C++ C ABI
    cpp = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "csrc" / "tent_barex_engine.cpp"
    ).read_text(encoding="utf-8")
    assert "bool TentBarexEngine::getRegisteredBufferChunks(" in cpp
    assert "if (!eng->getRegisteredBufferChunks(buf_id, chunks)) return -1;" in cpp
    assert "reg->initial_chunk_entries" in cpp

    # 2. Distinct TentBarexQuarantinedError on raw register_buffer()
    class RawRollbackLib:
        def __init__(self, reg_rc: int, range_q: int) -> None:
            self.reg_rc = reg_rc
            self.range_q = range_q

        def tent_barex_create(self, *args):
            return 0x4444

        def tent_barex_destroy(self, handle):
            return 0

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            err.value = b"raw rollback failed"
            return self.reg_rc

        def tent_barex_is_range_quarantined(self, handle, addr, length):
            return self.range_q

    monkeypatch.setattr(
        bb, "load_library", lambda *a, **k: RawRollbackLib(reg_rc=-2, range_q=1)
    )
    eng = bb.TentBarexBridge()
    with pytest.raises(TentBarexQuarantinedError) as exc_info:
        eng.register_buffer(0x90000, 65536, is_gpu=True)
    assert exc_info.value.addr == 0x90000
    assert exc_info.value.length == 65536
    assert exc_info.value.quarantined is True
    eng.close()

    # Clean failure (not quarantined) raises plain TentBarexError, NOT TentBarexQuarantinedError
    monkeypatch.setattr(
        bb, "load_library", lambda *a, **k: RawRollbackLib(reg_rc=-1, range_q=0)
    )
    eng_clean = bb.TentBarexBridge()
    with pytest.raises(TentBarexError) as clean_exc:
        eng_clean.register_buffer(0x90000, 65536, is_gpu=True)
    assert not isinstance(clean_exc.value, TentBarexQuarantinedError)
    eng_clean.close()

    # 3. Stale .so detection (mtime + digest-tagged filename) and auto-rebuild on AttributeError
    cur_digest = bb._compute_source_digest()
    dummy_so = tmp_path / f"libtent_barex_ppu_{cur_digest[:16]}.so"
    dummy_so.write_bytes(b"stale")
    os.utime(dummy_so, (1, 1))
    assert bb._is_so_stale(dummy_so) is True

    future_ts = max(p.stat().st_mtime for p in bb._source_files()) + 60.0
    os.utime(dummy_so, (future_ts, future_ts))
    assert bb._is_so_stale(dummy_so) is False

    untagged_so = tmp_path / "libtent_barex_ppu.so"
    untagged_so.write_bytes(b"legacy")
    os.utime(untagged_so, (future_ts, future_ts))
    assert bb._is_so_stale(untagged_so) is True

    # Verify load_library rebuilds on AttributeError (missing C ABI symbol) when auto_build=True
    rebuilt_paths: list[Path] = []
    calls = {"n": 0}

    class MockLoadedLib:
        def __init__(self, path_str: str, sha: bytes) -> None:
            self.path_str = path_str
            self._sha = sha

        def tent_barex_build_sha256(self) -> bytes:
            return self._sha

    def fake_build(out_path=None):
        p = Path(out_path)
        rebuilt_paths.append(p)
        p.write_bytes(b"rebuilt")
        return p

    def fake_cdll(path_str):
        calls["n"] += 1
        return MockLoadedLib(path_str, cur_digest.encode("utf-8"))

    def fake_configure(lib):
        if calls["n"] == 1:
            raise AttributeError("undefined symbol: tent_barex_is_range_quarantined")
        return lib

    # Restore real load_library (undoing the RawRollbackLib patch above)
    monkeypatch.undo()
    monkeypatch.setattr(bb, "build_shared_library", fake_build)
    monkeypatch.setattr(bb.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(bb, "_configure_cdll", fake_configure)
    loaded = bb.load_library(so_path=dummy_so, auto_build=True)
    assert len(rebuilt_paths) == 1
    assert bb._compute_source_digest()[:16] in rebuilt_paths[0].name
    assert loaded.path_str == str(rebuilt_paths[0])


@requires_barex_silicon
def test_round7_concurrent_chunk_snapshot_during_deregistration_silicon(
    barex_engine,
) -> None:
    """Real silicon concurrency test: hammer tent_barex_get_buffer_chunks while unregistering."""
    import ctypes
    import threading
    from integrations.mooncake_tent_ppu.barex_bridge import _TentBarexChunkC

    size = 128 * 1024 * 1024  # 2 x 64 MiB VRAM chunks
    buf = torch.empty(size, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()

    for _ in range(12):
        h = barex_engine.register_tensor(buf)
        assert len(h.chunks) == 2
        expected_addrs = {c.addr for c in h.chunks}
        stop_ev = threading.Event()
        errors: list[str] = []

        def chunk_reader(buf_id: int) -> None:
            arr = (_TentBarexChunkC * 4)()
            while not stop_ev.is_set():
                try:
                    with barex_engine._acquire_handle() as raw_h:
                        n = int(
                            barex_engine._lib.tent_barex_get_buffer_chunks(
                                raw_h, ctypes.c_uint64(buf_id), arr, 4
                            )
                        )
                    if n == -1:
                        return
                    if n == 0:
                        continue
                    if n != 2:
                        errors.append(f"Unexpected chunk count {n}")
                        return
                    got_addrs = {int(arr[0].addr), int(arr[1].addr)}
                    if got_addrs != expected_addrs:
                        errors.append(
                            f"Torn chunk snapshot: got {got_addrs}, expected {expected_addrs}"
                        )
                        return
                except Exception as exc:  # pragma: no cover
                    errors.append(f"Unexpected reader exception: {exc!r}")
                    return

        reader = threading.Thread(target=chunk_reader, args=(h.buf_id,))
        reader.start()
        try:
            barex_engine.unregister_tensor(h)
        finally:
            stop_ev.set()
            reader.join(timeout=5.0)
            assert not reader.is_alive()
        assert not errors, "; ".join(errors)


def test_round7_digest_tagged_so_in_process_reload(
    tmp_path: Path, monkeypatch
) -> None:
    """Behavioral test: digest-tagged .so rebuilds to distinct filename on in-process digest change."""
    import os
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    d1 = "1111111111111111aaaaaaaaaaaaaaaa" * 2
    d2 = "2222222222222222bbbbbbbbbbbbbbbb" * 2
    current_digest = {"val": d1}
    built_paths: list[Path] = []
    cdll_paths: list[str] = []

    def fake_digest() -> str:
        return current_digest["val"]

    def fake_default_so_path(digest=None) -> Path:
        d = digest if digest is not None else fake_digest()
        return tmp_path / f"libtent_barex_ppu_{d[:16]}.so"

    def fake_build(out_path=None) -> Path:
        p = Path(out_path) if out_path else fake_default_so_path()
        p.write_bytes(b"so:" + fake_digest().encode("ascii"))
        Path(str(p) + ".sha256").write_text(fake_digest() + "\n", encoding="utf-8")
        future_ts = max(src.stat().st_mtime for src in bb._source_files()) + 60.0
        os.utime(p, (future_ts, future_ts))
        built_paths.append(p)
        return p

    class FakeReloadLib:
        def __init__(self, path_str: str, sha: bytes) -> None:
            self.path_str = path_str
            self._sha = sha

        def tent_barex_build_sha256(self) -> bytes:
            return self._sha

    def fake_cdll(path_str: str) -> FakeReloadLib:
        cdll_paths.append(path_str)
        return FakeReloadLib(path_str, fake_digest().encode("utf-8"))

    monkeypatch.setattr(bb, "_CACHED_LIB", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_DIGEST", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_PATH", None)
    monkeypatch.setattr(bb, "_LOADED_SO_PATHS", set())
    monkeypatch.setattr(bb, "_REBUILD_NONCE", 0)
    monkeypatch.setattr(bb, "_compute_source_digest", fake_digest)
    monkeypatch.setattr(bb, "default_so_path", fake_default_so_path)
    monkeypatch.setattr(bb, "build_shared_library", fake_build)
    monkeypatch.setattr(bb.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(bb, "_configure_cdll", lambda lib: lib)

    # 1. First load builds d1 digest-tagged .so
    lib1 = bb.load_library(auto_build=True)
    assert d1[:16] in lib1.path_str
    assert len(built_paths) == 1 and len(cdll_paths) == 1

    # 2. Second load with identical digest returns cached lib without rebuild
    lib1_again = bb.load_library(auto_build=True)
    assert lib1_again is lib1
    assert len(built_paths) == 1 and len(cdll_paths) == 1

    # 3. Source digest changes in-process -> builds distinct d2 filename & dlopens it
    current_digest["val"] = d2
    lib2 = bb.load_library(auto_build=True)
    assert d2[:16] in lib2.path_str
    assert lib2 is not lib1
    assert len(built_paths) == 2 and len(cdll_paths) == 2
    assert built_paths[0].name != built_paths[1].name

    # 4. Explicit legacy untagged .so path without matching sidecar rebuilds to d2 path
    legacy_so = tmp_path / "libtent_barex_ppu.so"
    legacy_so.write_bytes(b"old-untagged")
    lib3 = bb.load_library(so_path=legacy_so, auto_build=True)
    assert d2[:16] in lib3.path_str
    assert Path(cdll_paths[-1]).name.startswith(f"libtent_barex_ppu_{d2[:16]}")


def test_round8_concurrent_close_blocks_until_drain_and_propagates_error(
    monkeypatch,
) -> None:
    """Verify concurrent close() waiters block until native teardown finishes and propagate errors."""
    import threading
    import time
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class SlowDestroyLib:
        def __init__(self, destroy_rc: int) -> None:
            self.destroy_rc = destroy_rc
            self.entered_destroy = threading.Event()
            self.allow_finish = threading.Event()
            self.destroy_finished = False

        def tent_barex_create(self, *args):
            return 0x5555

        def tent_barex_destroy(self, handle):
            self.entered_destroy.set()
            assert self.allow_finish.wait(timeout=5.0)
            self.destroy_finished = True
            return self.destroy_rc

    # 1. Clean teardown: Thread 2 MUST NOT return before destroy_finished is True
    lib_ok = SlowDestroyLib(destroy_rc=0)
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib_ok)
    eng = bb.TentBarexBridge()
    t2_returned = threading.Event()
    t2_saw_finished = {"val": False}
    errs: list[BaseException] = []

    def t1() -> None:
        try:
            eng.close()
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)

    def t2() -> None:
        lib_ok.entered_destroy.wait(timeout=5.0)
        try:
            eng.close()
            t2_saw_finished["val"] = lib_ok.destroy_finished
        except BaseException as exc:  # pragma: no cover
            errs.append(exc)
        finally:
            t2_returned.set()

    th1 = threading.Thread(target=t1)
    th2 = threading.Thread(target=t2)
    th1.start()
    th2.start()
    assert lib_ok.entered_destroy.wait(timeout=5.0)
    time.sleep(0.05)
    assert not t2_returned.is_set(), "Concurrent close() returned before drain finished"
    lib_ok.allow_finish.set()
    th1.join(timeout=5.0)
    th2.join(timeout=5.0)
    assert not errs
    assert t2_returned.is_set() and t2_saw_finished["val"] is True

    # 2. Undrained teardown (rc != 0): BOTH Thread 1 and Thread 2 receive RuntimeError
    lib_err = SlowDestroyLib(destroy_rc=110)
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib_err)
    eng2 = bb.TentBarexBridge()
    e1: list[BaseException] = []
    e2: list[BaseException] = []

    def t1_err() -> None:
        try:
            eng2.close()
        except BaseException as exc:
            e1.append(exc)

    def t2_err() -> None:
        lib_err.entered_destroy.wait(timeout=5.0)
        try:
            eng2.close()
        except BaseException as exc:
            e2.append(exc)

    th1e = threading.Thread(target=t1_err)
    th2e = threading.Thread(target=t2_err)
    th1e.start()
    th2e.start()
    assert lib_err.entered_destroy.wait(timeout=5.0)
    time.sleep(0.05)
    assert not e2, "Concurrent close() returned early on error path"
    lib_err.allow_finish.set()
    th1e.join(timeout=5.0)
    th2e.join(timeout=5.0)
    assert len(e1) == 1 and isinstance(e1[0], RuntimeError)
    assert len(e2) == 1 and isinstance(e2[0], RuntimeError)


def test_round8_same_digest_sidecar_mismatch_never_reuses_dlopened_path_and_unspec_guard(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify same-digest sidecar-mismatch rebuild picks a fresh filename & Patch 2 guards UNSPEC."""
    import os
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    # 1. Patch 2 barex_pre_validate checks explicit barex_scrubbed & global BAREX export
    patch2_text = PATCH2.read_text(encoding="utf-8")
    assert "existing.barex_scrubbed" in patch2_text
    assert "options.type == BAREX &&\n+                        options.perm != kLocalReadWrite && !has_barex" in patch2_text

    # 2. Embedded SHA-256 mismatch inside an already-dlopen'd filename triggers
    #    rebuild to a fresh nonce-suffixed filename (never reusing dlopen cache).
    d1 = "aaaaaaaaaaaaaaaa1111111111111111" * 2
    built_paths: list[Path] = []
    cdll_paths: list[str] = []
    embedded_by_path: dict[str, bytes] = {}

    class EmbeddedShaLib:
        def __init__(self, path_str: str, sha_bytes: bytes) -> None:
            self.path_str = path_str
            self._sha = sha_bytes

        def tent_barex_build_sha256(self) -> bytes:
            return self._sha

    def fake_digest() -> str:
        return d1

    def fake_default_so_path(digest=None) -> Path:
        d = digest if digest is not None else d1
        return tmp_path / f"libtent_barex_ppu_{d[:16]}.so"

    def fake_build(out_path=None) -> Path:
        p = Path(out_path) if out_path else fake_default_so_path()
        p.write_bytes(b"so")
        future_ts = max(src.stat().st_mtime for src in bb._source_files()) + 60.0
        os.utime(p, (future_ts, future_ts))
        built_paths.append(p)
        embedded_by_path[str(p)] = d1.encode("utf-8")
        return p

    def fake_cdll(path_str: str):
        cdll_paths.append(path_str)
        return EmbeddedShaLib(path_str, embedded_by_path[path_str])

    monkeypatch.setattr(bb, "_CACHED_LIB", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_DIGEST", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_PATH", None)
    monkeypatch.setattr(bb, "_LOADED_SO_PATHS", set())
    monkeypatch.setattr(bb, "_REBUILD_NONCE", 0)
    monkeypatch.setattr(bb, "_compute_source_digest", fake_digest)
    monkeypatch.setattr(bb, "default_so_path", fake_default_so_path)
    monkeypatch.setattr(bb, "build_shared_library", fake_build)
    monkeypatch.setattr(bb.ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(bb, "_configure_cdll", lambda lib: lib)

    # Pre-seed an existing digest-named .so whose embedded SHA mismatches d1
    stale_embedded = fake_default_so_path(d1)
    stale_embedded.write_bytes(b"stale-embedded")
    future_ts = max(src.stat().st_mtime for src in bb._source_files()) + 60.0
    os.utime(stale_embedded, (future_ts, future_ts))
    embedded_by_path[str(stale_embedded)] = b"00000000000000000000000000000000"

    lib = bb.load_library(auto_build=True)
    assert len(built_paths) == 1
    rebuilt_path = built_paths[0]
    assert rebuilt_path != stale_embedded, "Rebuild reused an already-dlopen'd filename!"
    assert f"libtent_barex_ppu_{d1[:16]}_r" in rebuilt_path.name
    assert lib.path_str == str(rebuilt_path)
    assert cdll_paths[0] == str(stale_embedded) and cdll_paths[1] == str(rebuilt_path)


def test_round9_keyboard_interrupt_during_close_wait_recovers_cleanly(
    monkeypatch,
) -> None:
    """KeyboardInterrupt while waiting for _active_calls restores _closing=False and wakes waiters."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class TrackDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0x6666

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = TrackDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    # Wrap _lifecycle_cond so the first wait() inside close() raises KeyboardInterrupt
    real_cond = eng._lifecycle_cond
    interrupted_once = {"done": False}

    class InterruptibleCond:
        def __enter__(self):
            return real_cond.__enter__()

        def __exit__(self, *args):
            return real_cond.__exit__(*args)

        def notify_all(self):
            return real_cond.notify_all()

        def wait(self, timeout=None):
            if not interrupted_once["done"]:
                interrupted_once["done"] = True
                raise KeyboardInterrupt("simulated Ctrl-C during close wait")
            return real_cond.wait(timeout=timeout)

    eng._lifecycle_cond = InterruptibleCond()
    eng._active_calls = 1

    # 1. First close() is interrupted before native destroy starts
    with pytest.raises(KeyboardInterrupt):
        eng.close()
    assert eng._closing is False
    assert eng._closed is False
    assert eng._closed_done is False
    assert lib.destroy_calls == 0

    # 2. Once active call drains, a later close() succeeds cleanly (not stranded!)
    eng._active_calls = 0
    eng.close()
    assert eng._closed_done is True
    assert lib.destroy_calls == 1

    # 3. Concurrent waiter test (ZERO test-injected notify_all()):
    #    Thread A holds a real _acquire_handle() call while Thread 1 and Thread 2
    #    enter close(). Thread 1 raises KeyboardInterrupt during _active_calls wait,
    #    waking Thread 2 purely via production close()'s recovery notify_all();
    #    Thread 2 takes over _closing=True and finishes teardown once Thread A exits.
    lib2 = TrackDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib2)
    eng2 = bb.TentBarexBridge()
    real_cond2 = eng2._lifecycle_cond
    t1_in_active_wait = threading.Event()
    t2_waiting_on_t1 = threading.Event()
    t2_took_over = threading.Event()
    active_entered = threading.Event()
    release_active = threading.Event()
    t1_thread_id = {"id": None}
    t2_thread_id = {"id": None}

    class TwoThreadCond:
        def __enter__(self):
            return real_cond2.__enter__()

        def __exit__(self, *args):
            return real_cond2.__exit__(*args)

        def notify_all(self):
            return real_cond2.notify_all()

        def wait(self, timeout=None):
            tid = threading.get_ident()
            if tid == t1_thread_id["id"]:
                t1_in_active_wait.set()
                real_cond2.release()
                try:
                    t2_waiting_on_t1.wait(timeout=2.0)
                finally:
                    real_cond2.acquire()
                raise KeyboardInterrupt("simulated interrupt on Thread 1")
            if tid == t2_thread_id["id"]:
                if not t2_waiting_on_t1.is_set():
                    t2_waiting_on_t1.set()
                else:
                    # Second wait by Thread 2 means it woke purely from
                    # production close()'s recovery notify_all() and took over!
                    t2_took_over.set()
            return real_cond2.wait(timeout=timeout)

    eng2._lifecycle_cond = TwoThreadCond()
    t1_exc: list[BaseException] = []
    t2_exc: list[BaseException] = []

    def run_active_call() -> None:
        with eng2._acquire_handle():
            active_entered.set()
            assert release_active.wait(timeout=5.0)

    def run_t1() -> None:
        t1_thread_id["id"] = threading.get_ident()
        try:
            eng2.close()
        except BaseException as e:
            t1_exc.append(e)

    def run_t2() -> None:
        t2_thread_id["id"] = threading.get_ident()
        try:
            eng2.close()
        except BaseException as e:  # pragma: no cover
            t2_exc.append(e)

    th_active = threading.Thread(target=run_active_call)
    th1 = threading.Thread(target=run_t1)
    th2 = threading.Thread(target=run_t2)
    th_active.start()
    assert active_entered.wait(timeout=5.0)
    th1.start()
    assert t1_in_active_wait.wait(timeout=5.0)
    th2.start()
    th1.join(timeout=5.0)
    assert len(t1_exc) == 1 and isinstance(t1_exc[0], KeyboardInterrupt)
    # Verify Thread 2 woke purely from production recovery notify_all() and took over!
    assert t2_took_over.wait(timeout=5.0), "Thread 2 did not wake from production notify_all()"
    assert eng2._closing is True
    # Now let the real _acquire_handle() call exit naturally (no test notify_all!)
    release_active.set()
    th_active.join(timeout=5.0)
    th2.join(timeout=5.0)
    assert not th2.is_alive(), "Thread 2 remained stranded after Thread 1 KeyboardInterrupt"
    assert not t2_exc
    assert eng2._closed_done is True
    assert lib2.destroy_calls == 1


def test_round9_atomic_temp_link_rename_and_barex_scrubbed_semantics(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify build_shared_library and build_and_test.sh use atomic temp-file + rename."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    # 1. build_and_test.sh embeds SHA-256 via -DTENT_BAREX_SOURCE_SHA256 and
    #    atomically renames TMP_SO -> OUT_SO (no separate sidecar race).
    sh_text = (
        REPO_ROOT / "integrations" / "mooncake_tent_ppu" / "scripts" / "build_and_test.sh"
    ).read_text(encoding="utf-8")
    assert 'TMP_SO="${OUT_SO}.tmp.$$.${RANDOM}"' in sh_text
    assert 'DTENT_BAREX_SOURCE_SHA256=' in sh_text
    assert 'mv -f "$TMP_SO" "$OUT_SO"' in sh_text
    assert ".sha256" not in sh_text

    # 2. build_shared_library compiles into a same-dir .tmp file with embedded
    #    SHA-256 and performs one single atomic os.replace() into target.
    target = tmp_path / "libtent_barex_ppu_test.so"
    compiler_out_paths: list[Path] = []
    replace_calls: list[tuple[Path, Path]] = []
    orig_replace = bb.os.replace

    def fake_run(cmd, check=True):
        out_idx = cmd.index("-o") + 1
        out_p = Path(cmd[out_idx])
        compiler_out_paths.append(out_p)
        assert any(
            arg.startswith("-DTENT_BAREX_SOURCE_SHA256=") for arg in cmd
        ), "Expected embedded -DTENT_BAREX_SOURCE_SHA256 flag"
        assert out_p != target, "g++ must write to temp file, never directly to target"
        assert out_p.parent == target.parent
        assert ".tmp." in out_p.name
        assert not target.exists(), "target must not exist before atomic rename"
        out_p.write_bytes(b"ELF-mock")

    def spy_replace(src, dst):
        replace_calls.append((Path(src), Path(dst)))
        return orig_replace(src, dst)

    monkeypatch.setattr(bb.subprocess, "run", fake_run)
    monkeypatch.setattr(bb.os, "replace", spy_replace)
    built = bb.build_shared_library(target)
    assert built == target
    assert target.read_bytes() == b"ELF-mock"
    assert len(compiler_out_paths) == 1
    assert replace_calls == [(compiler_out_paths[0], target)]
    # No sidecar file and no leftover .tmp files in directory
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name or p.name.endswith(".sha256")]

    # 3. Patch 2 sets desc.barex_scrubbed = true on BOTH error AND success BAREX
    #    removal paths in TransferEngineImpl::deregisterRemovedBuffer.
    patch2_text = PATCH2.read_text(encoding="utf-8")
    assert patch2_text.count("desc.barex_scrubbed = true;") >= 3

    # 4. Failed compile cleans up temp file and leaves no partial target
    target_fail = tmp_path / "libtent_barex_ppu_fail.so"

    def failing_run(cmd, check=True):
        out_p = Path(cmd[cmd.index("-o") + 1])
        out_p.write_bytes(b"partial")
        raise bb.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(bb.subprocess, "run", failing_run)
    with pytest.raises(bb.subprocess.CalledProcessError):
        bb.build_shared_library(target_fail)
    assert not target_fail.exists()
    assert not [p for p in tmp_path.iterdir() if ".tmp." in p.name]


@requires_barex_silicon
def test_round10_embedded_sha256_matches_live_so_silicon(barex_engine) -> None:
    """Verify the live compiled .so embeds the exact source SHA-256 via tent_barex_build_sha256()."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    embedded = barex_engine._lib.tent_barex_build_sha256().decode("utf-8")
    assert embedded == bb._compute_source_digest()


def test_round11_embedded_sha_strict_verification_and_private_scrub_propagation(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify strict embedded SHA checks (auto_build=False & post-rebuild) and private scrub."""
    import os
    from integrations.mooncake_tent_ppu import TentBarexError, barex_bridge as bb

    # 1. Patch 2 propagates transport_desc.barex_scrubbed unconditionally (private kLocalReadWrite)
    patch2_text = PATCH2.read_text(encoding="utf-8")
    assert "if (transport_type == BAREX && transport_desc.barex_scrubbed)" in patch2_text

    # 2. load_library(auto_build=False) rejects embedded SHA mismatch without caching
    expected_sha = "abcdef0123456789" * 4
    so_file = tmp_path / f"libtent_barex_ppu_{expected_sha[:16]}.so"
    so_file.write_bytes(b"mock")
    future_ts = max(src.stat().st_mtime for src in bb._source_files()) + 60.0
    os.utime(so_file, (future_ts, future_ts))

    class BadShaLib:
        def tent_barex_build_sha256(self) -> bytes:
            return b"wrong-digest"

    monkeypatch.setattr(bb, "_CACHED_LIB", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_DIGEST", None)
    monkeypatch.setattr(bb, "_CACHED_LIB_PATH", None)
    monkeypatch.setattr(bb, "_LOADED_SO_PATHS", set())
    monkeypatch.setattr(bb, "_compute_source_digest", lambda: expected_sha)
    monkeypatch.setattr(bb, "default_so_path", lambda d=None: so_file)
    monkeypatch.setattr(bb.ctypes, "CDLL", lambda p: BadShaLib())
    monkeypatch.setattr(bb, "_configure_cdll", lambda lib: lib)

    with pytest.raises(TentBarexError, match="auto_build=False"):
        bb.load_library(auto_build=False)
    assert bb._CACHED_LIB is None

    # 3. Post-rebuild mismatch ALSO raises TentBarexError without caching
    def fake_build(out_path=None):
        p = Path(out_path)
        p.write_bytes(b"still-bad")
        return p

    monkeypatch.setattr(bb, "build_shared_library", fake_build)
    with pytest.raises(TentBarexError, match="Rebuilt Barex shared library"):
        bb.load_library(auto_build=True)
    assert bb._CACHED_LIB is None


def test_round12_process_sigint_with_unmasked_thread_and_etimedout_destroy(
    monkeypatch,
) -> None:
    """Process-directed os.kill(SIGINT) with unmasked peer thread during ETIMEDOUT destroy."""
    import gc
    import os
    import signal
    import threading
    import time
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class ProcessSigintDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0
            self.ran_on_non_main = False

        def tent_barex_create(self, *args):
            return 0x7100

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.ran_on_non_main = (
                threading.current_thread() is not threading.main_thread()
            )
            # Send a real process-directed SIGINT while another unmasked thread
            # exists; non-main teardown worker must finish uninterrupted!
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.05)
            return 110  # ETIMEDOUT

    # Start an unmasked helper thread to prove we never rely on signal masking.
    stop_bg = threading.Event()
    bg = threading.Thread(target=stop_bg.wait, args=(5.0,), daemon=True)
    bg.start()

    lib = ProcessSigintDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    before_q = len(bb._GLOBAL_QUARANTINED_TENSORS)
    eng = bb.TentBarexBridge()
    try:
        t = FakeTensor(0x88000, 4096)
        ref = weakref.ref(t)
        eng.register_tensor(t)
        del t
        with pytest.raises((KeyboardInterrupt, RuntimeError)):
            eng.close()

        # Subsequent close() waits for the non-main teardown worker (if still
        # finishing) and MUST re-raise RuntimeError (never false success!).
        with pytest.raises(
            RuntimeError,
            match="BarexBridge.close\\(\\) returned before RDMA drained",
        ):
            eng.close()

        gc.collect()
        assert lib.destroy_calls == 1
        assert lib.ran_on_non_main is True
        assert eng._closed_done is True
        assert isinstance(eng._close_error, RuntimeError)
        assert eng._bridge_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref() is not None, "Tensor was GC'd despite ETIMEDOUT + process SIGINT"
        # Signal mask must be completely untouched
        if hasattr(signal, "pthread_sigmask"):
            assert signal.SIGINT not in signal.pthread_sigmask(
                signal.SIG_BLOCK, set()
            )
    finally:
        stop_bg.set()
        bg.join(timeout=2.0)
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng._bridge_seq, None)
        with bb._GLOBAL_QUARANTINED_TENSORS_LOCK:
            del bb._GLOBAL_QUARANTINED_TENSORS[before_q:]



def test_round12_etimedout_with_memory_error_retains_tensors_and_re_raises(
    monkeypatch,
) -> None:
    """ETIMEDOUT + MemoryError during _GLOBAL_QUARANTINED_TENSORS.extend still retains tensors & raises."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class EtimedoutLib:
        def tent_barex_create(self, *args):
            return 0x7200

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            return 110  # ETIMEDOUT

    class OomList(list):
        def extend(self, iterable):
            raise MemoryError("simulated OOM during quarantine mirror")

    monkeypatch.setattr(bb, "load_library", lambda *a, **k: EtimedoutLib())
    monkeypatch.setattr(bb, "_GLOBAL_QUARANTINED_TENSORS", OomList())
    eng = bb.TentBarexBridge()
    try:
        t = FakeTensor(0x99000, 8192)
        ref = weakref.ref(t)
        eng.register_tensor(t)
        del t
        with pytest.raises(
            RuntimeError,
            match="BarexBridge.close\\(\\) returned before RDMA drained",
        ):
            eng.close()
        assert eng._closed_done is True
        # Subsequent close() MUST still raise RuntimeError (never false success)
        with pytest.raises(
            RuntimeError,
            match="BarexBridge.close\\(\\) returned before RDMA drained",
        ):
            eng.close()
        gc.collect()
        assert eng._bridge_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref() is not None, "Tensor was GC'd despite _ACTIVE_BRIDGE_TENSORS root"
    finally:
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng._bridge_seq, None)


def test_round12_injected_keyboard_interrupt_before_handoff_restores_handle(
    monkeypatch,
) -> None:
    """Injected KeyboardInterrupt while waiting for active calls restores closing state & handle."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class SimpleDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0
            self.destroyed_handles: list[int] = []

        def tent_barex_create(self, *args):
            return 0x7777

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.destroyed_handles.append(int(handle))
            return 0

    lib = SimpleDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    # Simulate an in-flight active call and inject KeyboardInterrupt during
    # cond.wait() BEFORE teardown_committed becomes True.
    real_cond = eng._lifecycle_cond
    injected = {"done": False}

    class InterruptBeforeDrainCond:
        def __enter__(self):
            return real_cond.__enter__()

        def __exit__(self, *args):
            return real_cond.__exit__(*args)

        def wait(self, timeout=None):
            if not injected["done"]:
                injected["done"] = True
                raise KeyboardInterrupt("injected while waiting for active calls")
            return real_cond.wait(timeout)

        def notify_all(self):
            return real_cond.notify_all()

    eng._lifecycle_cond = InterruptBeforeDrainCond()
    eng._active_calls = 1
    with pytest.raises(KeyboardInterrupt):
        eng.close()
    eng._active_calls = 0
    eng._lifecycle_cond = real_cond

    assert lib.destroy_calls == 0
    assert eng._handle == 0x7777, "Handle was lost when interrupted before commit!"
    assert eng._closing is False
    assert eng._closed is False
    assert eng._closed_done is False

    # Subsequent close() destroys the restored handle cleanly
    eng.close()
    assert lib.destroy_calls == 1
    assert lib.destroyed_handles == [0x7777]
    assert eng._closed_done is True
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round13_monotonic_bridge_seq_survives_gc_and_new_bridges_after_etimedout_oom(
    monkeypatch,
) -> None:
    """Creating/collecting bridges after ETIMEDOUT+MemoryError never overwrites old tensor root."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class SwitchableLib:
        def __init__(self, destroy_rc: int) -> None:
            self.destroy_rc = destroy_rc

        def tent_barex_create(self, *args):
            return 0x8100

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            return self.destroy_rc

    class OomList(list):
        def extend(self, iterable):
            raise MemoryError("simulated OOM")

    lib = SwitchableLib(destroy_rc=110)
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    monkeypatch.setattr(bb, "_GLOBAL_QUARANTINED_TENSORS", OomList())

    eng_old = bb.TentBarexBridge()
    old_seq = eng_old._bridge_seq
    try:
        t_old = FakeTensor(0xAA000, 4096)
        ref_old = weakref.ref(t_old)
        eng_old.register_tensor(t_old)
        del t_old
        with pytest.raises(RuntimeError, match="RDMA drained"):
            eng_old.close()
        del eng_old
        gc.collect()

        # Allocate and collect many fresh bridges (reusing memory addresses)
        lib.destroy_rc = 0
        seen_seqs = []
        for _ in range(32):
            b = bb.TentBarexBridge()
            seen_seqs.append(b._bridge_seq)
            b.close()
            del b
        gc.collect()

        assert all(s > old_seq for s in seen_seqs)
        assert old_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref_old() is not None, "Old undrained tensor root was overwritten after GC!"
    finally:
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(old_seq, None)


def test_round13_finalizing_and_thread_start_runtime_error_inline_destroy_in_del(
    monkeypatch,
) -> None:
    """sys.is_finalizing() or worker.start() RuntimeError in __del__ falls back to inline destroy."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0
            self.ran_on_caller_thread = False

        def tent_barex_create(self, *args):
            return 0x8200

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.ran_on_caller_thread = (
                threading.current_thread() is threading.main_thread()
            )
            return 0

    # (a) _sys_is_finalizing() == True -> inline destroy in __del__
    lib1 = CountDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib1)
    eng1 = bb.TentBarexBridge()
    eng1._sys_is_finalizing = lambda: True
    eng1.__del__()
    assert lib1.destroy_calls == 1
    assert lib1.ran_on_caller_thread is True
    assert eng1._closed_done is True
    assert eng1._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS

    # (b) Dead/stopped teardown thread + worker.start() RuntimeError -> inline destroy in __del__
    lib2 = CountDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib2)
    eng2 = bb.TentBarexBridge()
    eng2._teardown_thread_box = [
        type("DeadThread", (), {"is_alive": lambda self: False})()
    ]

    def _fail_ensure():
        raise RuntimeError("can't start new thread")

    eng2._ensure_teardown_thread_fn = _fail_ensure
    eng2.__del__()
    assert lib2.destroy_calls == 1
    assert lib2.ran_on_caller_thread is True
    assert eng2._closed_done is True
    assert eng2._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round14_late_cpython_shutdown_on_sys_calls_destroy(tmp_path: Path) -> None:
    """Bridge retained on sys reaches __del__ after module globals clear and still destroys cleanly."""
    marker = tmp_path / "late_destroy_marker.txt"
    code = f"""
import os
import sys
from integrations.mooncake_tent_ppu import barex_bridge as bb

def make_late_lib(
    path_bytes,
    _open=os.open,
    _write=os.write,
    _close=os.close,
    _flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
    _str=str,
    _int=int,
):
    class LateShutdownLib:
        def tent_barex_create(self, *args):
            return 0x9901

        def tent_barex_destroy(self, handle):
            fd = _open(path_bytes, _flags, 0o644)
            _write(fd, ("DESTROYED:" + _str(_int(handle))).encode("ascii"))
            _close(fd)
            return 0

    return LateShutdownLib()

late_lib = make_late_lib({os.fsencode(str(marker))!r})
bb.load_library = lambda *a, **k: late_lib
sys._track4_late_shutdown_bridge = bb.TentBarexBridge()
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert marker.is_file(), f"Late shutdown __del__ did not run: stderr={proc.stderr}"
    assert marker.read_text(encoding="utf-8") == f"DESTROYED:{0x9901}"


def test_round14_run_teardown_idempotent_destroys_at_most_once(monkeypatch) -> None:
    """Calling _run_teardown twice destroys handle at most once & preserves ETIMEDOUT quarantine."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class CountLib:
        def __init__(self, destroy_rc: int) -> None:
            self.destroy_rc = destroy_rc
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0x9902

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return self.destroy_rc

    # 1. Clean rc == 0: calling _run_teardown twice destroys handle once
    lib_ok = CountLib(destroy_rc=0)
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib_ok)
    eng_ok = bb.TentBarexBridge()
    eng_ok._closing = True
    eng_ok._closed = True
    eng_ok._run_teardown(RuntimeError("timeout"))
    eng_ok._run_teardown(RuntimeError("timeout"))
    assert lib_ok.destroy_calls == 1
    assert eng_ok._closed_done is True
    assert eng_ok._close_error is None
    assert eng_ok._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS

    # 2. ETIMEDOUT rc == 110: calling _run_teardown twice destroys handle once
    #    and NEVER clears _ACTIVE_BRIDGE_TENSORS or overwrites _close_error
    lib_to = CountLib(destroy_rc=110)
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib_to)
    before_q = len(bb._GLOBAL_QUARANTINED_TENSORS)
    eng_to = bb.TentBarexBridge()
    try:
        t = FakeTensor(0xBB000, 4096)
        ref = weakref.ref(t)
        eng_to.register_tensor(t)
        del t
        err = RuntimeError("BarexBridge.close() returned before RDMA drained")
        eng_to._closing = True
        eng_to._closed = True
        eng_to._run_teardown(err)
        eng_to._run_teardown(err)
        gc.collect()
        assert lib_to.destroy_calls == 1
        assert eng_to._closed_done is True
        assert eng_to._close_error is err
        assert eng_to._bridge_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref() is not None
    finally:
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng_to._bridge_seq, None)
        with bb._GLOBAL_QUARANTINED_TENSORS_LOCK:
            del bb._GLOBAL_QUARANTINED_TENSORS[before_q:]


def test_round15_sigint_after_queue_put_never_reopens_or_double_destroys(
    monkeypatch,
) -> None:
    """KeyboardInterrupt immediately after SimpleQueue.put() never reopens bridge or double-destroys."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    entered_destroy = threading.Event()
    release_destroy = threading.Event()

    class GatedDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0
            self.destroyed_handles: list[int] = []
            self._lock = threading.Lock()

        def tent_barex_create(self, *args):
            return 0xA501

        def tent_barex_destroy(self, handle):
            with self._lock:
                self.destroy_calls += 1
                self.destroyed_handles.append(int(handle))
            entered_destroy.set()
            assert release_destroy.wait(timeout=5.0), "destroy gate timed out"
            return 0

    lib = GatedDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    real_queue = eng._teardown_queue
    raised_once = {"done": False}

    class PutThenInterruptQueue:
        def put(self, item):
            real_queue.put(item)
            if not raised_once["done"]:
                raised_once["done"] = True
                raise KeyboardInterrupt("simulated SIGINT immediately after put()")

    eng._teardown_queue = PutThenInterruptQueue()
    try:
        with pytest.raises(KeyboardInterrupt):
            eng.close()

        assert entered_destroy.wait(timeout=5.0), "worker did not start destroy"
        # Bridge MUST remain closed while teardown is running (never reopened!)
        assert eng._closed is True
        assert eng._closing is True
        with pytest.raises(bb.TentBarexError, match="closed"):
            with eng._acquire_handle():
                pass
    finally:
        release_destroy.set()

    # Subsequent close() waits for completion cleanly without double-destroy
    eng.close()
    assert lib.destroy_calls == 1
    assert lib.destroyed_handles == [0xA501]
    assert eng._closed_done is True
    assert eng._close_error is None
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round15_tensor_del_closing_bridge_b_on_shared_worker_no_deadlock(
    monkeypatch,
) -> None:
    """Tensor __del__ closing Bridge B while Bridge A closes on shared worker does not deadlock."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class TrackThreadLib:
        def __init__(self, handle_val: int) -> None:
            self.handle_val = handle_val
            self.destroy_calls = 0
            self.destroy_threads: list[threading.Thread] = []

        def tent_barex_create(self, *args):
            return self.handle_val

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.destroy_threads.append(threading.current_thread())
            return 0

    lib_a = TrackThreadLib(0xB101)
    lib_b = TrackThreadLib(0xB102)
    libs = iter([lib_a, lib_b])
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: next(libs))

    eng_a = bb.TentBarexBridge()
    eng_b = bb.TentBarexBridge()
    del_ran = threading.Event()
    del_errors: list[BaseException] = []

    class ClosingTensor:
        def __init__(self, ptr: int, nbytes: int, target_bridge) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self._target_bridge = target_bridge
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

        def __del__(self) -> None:
            try:
                self._target_bridge.close()
            except BaseException as exc:
                del_errors.append(exc)
            finally:
                del_ran.set()

    t = ClosingTensor(0xCC000, 4096, eng_b)
    eng_a.register_tensor(t)
    del t

    close_errors: list[BaseException] = []

    def _close_a() -> None:
        try:
            eng_a.close()
        except BaseException as exc:
            close_errors.append(exc)

    caller = threading.Thread(target=_close_a)
    caller.start()
    caller.join(timeout=5.0)
    assert not caller.is_alive(), "Deadlock: eng_a.close() hung when tensor __del__ closed eng_b!"
    assert not close_errors, f"eng_a.close() failed: {close_errors}"
    assert del_ran.wait(timeout=5.0), "Tensor __del__ did not run!"
    assert not del_errors, f"eng_b.close() inside __del__ failed: {del_errors}"

    assert lib_a.destroy_calls == 1
    assert lib_b.destroy_calls == 1
    assert eng_a._closed_done is True
    assert eng_b._closed_done is True
    assert lib_a.destroy_threads == [bb._TEARDOWN_THREAD]
    assert lib_b.destroy_threads == [bb._TEARDOWN_THREAD]
    assert eng_a._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS
    assert eng_b._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round15_idle_teardown_worker_releases_closed_bridge(monkeypatch) -> None:
    """Idle teardown worker releases its reference to the closed bridge before blocking on q.get()."""
    import gc
    import time
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class MinimalLib:
        def tent_barex_create(self, *args):
            return 0xC101

        def tent_barex_destroy(self, handle):
            return 0

    monkeypatch.setattr(bb, "load_library", lambda *a, **k: MinimalLib())
    eng = bb.TentBarexBridge()
    ref = weakref.ref(eng)
    eng.close()
    del eng

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        gc.collect()
        if ref() is None:
            break
        time.sleep(0.02)

    assert ref() is None, "Idle teardown worker retained a strong reference to the closed bridge!"


def test_round16_failed_constructor_gc_del_never_hangs(monkeypatch) -> None:
    """Failed TentBarexBridge(__init__) (e.g. listen_port='invalid') + GC/__del__ never hangs."""
    import gc
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FailCreateLib:
        def __init__(self) -> None:
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = FailCreateLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)

    errors: list[BaseException] = []

    def _run() -> None:
        try:
            # 1. Invalid listen_port raises ValueError before _lifecycle_cond/handle exist
            with pytest.raises(ValueError):
                bb.TentBarexBridge(listen_port="invalid")  # type: ignore[arg-type]
            # 2. Failed tent_barex_create raises TentBarexError with _handle == None
            with pytest.raises(bb.TentBarexError, match="tent_barex_create failed"):
                bb.TentBarexBridge(listen_port=0)
            # 3. Direct __del__ and close() on a partially constructed instance
            obj = bb.TentBarexBridge.__new__(bb.TentBarexBridge)
            try:
                obj.__init__(listen_port="invalid")  # type: ignore[arg-type]
            except ValueError:
                pass
            assert obj._handle is None
            assert obj._closed is True
            assert obj._closed_done is True
            obj.close()
            obj.__del__()
            del obj
            gc.collect()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_run)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "Failed constructor __del__/GC hung!"
    assert not errors, f"Unexpected error: {errors}"
    assert lib.destroy_calls == 0


def test_round16_reentrant_close_on_worker_when_bridge_b_already_queued_no_deadlock(
    monkeypatch,
) -> None:
    """Bridge B already closing & queued behind Bridge A does not deadlock when A's tensor __del__ calls B.close()."""
    import threading
    import time
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    entered_a = threading.Event()
    release_a = threading.Event()

    class GatedTrackLib:
        def __init__(self, handle_val: int, gate: bool) -> None:
            self.handle_val = handle_val
            self.gate = gate
            self.destroy_calls = 0
            self.destroy_threads: list[threading.Thread] = []

        def tent_barex_create(self, *args):
            return self.handle_val

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.destroy_threads.append(threading.current_thread())
            if self.gate:
                entered_a.set()
                assert release_a.wait(timeout=5.0), "Bridge A destroy gate timed out"
            return 0

    lib_a = GatedTrackLib(0xD101, gate=True)
    lib_b = GatedTrackLib(0xD102, gate=False)
    libs = iter([lib_a, lib_b])
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: next(libs))

    eng_a = bb.TentBarexBridge()
    eng_b = bb.TentBarexBridge()
    del_ran = threading.Event()
    del_errors: list[BaseException] = []

    class ClosingTensor:
        def __init__(self, ptr: int, nbytes: int, target_bridge) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self._target_bridge = target_bridge
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

        def __del__(self) -> None:
            try:
                self._target_bridge.close()
            except BaseException as exc:
                del_errors.append(exc)
            finally:
                del_ran.set()

    t = ClosingTensor(0xDD000, 4096, eng_b)
    eng_a.register_tensor(t)
    del t

    errors_a: list[BaseException] = []
    errors_b: list[BaseException] = []

    def _close_a() -> None:
        try:
            eng_a.close()
        except BaseException as exc:
            errors_a.append(exc)

    def _close_b() -> None:
        try:
            eng_b.close()
        except BaseException as exc:
            errors_b.append(exc)

    b_put_done = threading.Event()
    real_queue = eng_b._teardown_queue

    class SignalAfterPutQueue:
        def put(self, item):
            real_queue.put(item)
            b_put_done.set()

    eng_b._teardown_queue = SignalAfterPutQueue()

    ta = threading.Thread(target=_close_a)
    tb = threading.Thread(target=_close_b)
    try:
        ta.start()
        assert entered_a.wait(timeout=5.0), "Worker did not enter Bridge A destroy"

        # Now start closing Bridge B while worker is busy with Bridge A so B is
        # marked _closing=True and deterministically enqueued behind A.
        tb.start()
        assert b_put_done.wait(timeout=5.0), "Bridge B did not enqueue onto teardown queue"
        assert eng_b._closing is True
    finally:
        release_a.set()

    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert not ta.is_alive(), "Deadlock: eng_a.close() hung!"
    assert not tb.is_alive(), "Deadlock: queued eng_b.close() hung when tensor __del__ re-entered B.close()!"
    assert not errors_a, f"eng_a.close() failed: {errors_a}"
    assert not errors_b, f"eng_b.close() failed: {errors_b}"
    assert del_ran.wait(timeout=5.0), "Tensor __del__ did not run"
    assert not del_errors, f"eng_b.close() in __del__ failed: {del_errors}"

    # Verify both bridges destroyed cleanly exactly once on the shared worker
    assert lib_a.destroy_calls == 1
    assert lib_b.destroy_calls == 1
    assert eng_a._closed_done is True
    assert eng_b._closed_done is True
    assert lib_a.destroy_threads == [bb._TEARDOWN_THREAD]
    assert lib_b.destroy_threads == [bb._TEARDOWN_THREAD]
    assert eng_a._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS
    assert eng_b._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round16_preallocated_timeout_error_survives_memory_error_during_close(
    monkeypatch,
) -> None:
    """Pre-allocated _timeout_error requires zero exception allocation during close() under OOM."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class EtimedoutLib:
        def tent_barex_create(self, *args):
            return 0xD301

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            return 110

    monkeypatch.setattr(bb, "load_library", lambda *a, **k: EtimedoutLib())
    eng = bb.TentBarexBridge()
    preallocated_err = eng._timeout_error
    try:
        t = FakeTensor(0xDE000, 4096)
        ref = weakref.ref(t)
        eng.register_tensor(t)
        del t
        # Force OOM inside list() during best-effort quarantine mirror
        eng._list_fn = lambda _vals: (_ for _ in ()).throw(MemoryError("simulated OOM"))
        with pytest.raises(RuntimeError) as exc_info:
            eng.close()
        assert exc_info.value is preallocated_err
        assert eng._closed_done is True
        # Subsequent close() re-raises the exact same pre-allocated error
        with pytest.raises(RuntimeError) as exc_info2:
            eng.close()
        assert exc_info2.value is preallocated_err
        gc.collect()
        assert eng._bridge_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref() is not None
    finally:
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng._bridge_seq, None)


def test_round16_inline_teardown_sigint_on_ctypes_return_never_double_destroys(
    monkeypatch,
) -> None:
    """Inline teardown SIGINT on ctypes return never double-destroys and retains backing tensors."""
    import gc
    import weakref
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class FakeTensor:
        def __init__(self, ptr: int, nbytes: int) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

    class InterruptOnReturnDestroyLib:
        def __init__(self) -> None:
            self.calls = 0
            self.destroyed_handles: list[int] = []

        def tent_barex_create(self, *args):
            return 0xD401

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            # Models real CPython ctypes SIGINT: C destroy already executed,
            # then ctypes raises KeyboardInterrupt before rc is returned.
            self.calls += 1
            self.destroyed_handles.append(int(handle))
            raise KeyboardInterrupt("simulated ctypes-return SIGINT after C destroy")

    lib = InterruptOnReturnDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()
    try:
        t = FakeTensor(0xDF000, 4096)
        ref = weakref.ref(t)
        eng.register_tensor(t)
        del t

        # Force inline teardown path (worker unavailable + re-ensure raises RuntimeError)
        eng._teardown_thread_box = [None]

        def _no_threads():
            raise RuntimeError("can't start new thread")

        eng._ensure_teardown_thread_fn = _no_threads

        with pytest.raises(KeyboardInterrupt):
            eng.close()

        # Destroy ran ONCE; handle detached, never reopened, KeyboardInterrupt NOT stored
        assert lib.calls == 1
        assert lib.destroyed_handles == [0xD401]
        assert eng._handle is None
        assert eng._destroying is False
        assert eng._closed is True
        assert eng._closed_done is True
        assert eng._close_error is eng._timeout_error
        assert not isinstance(eng._close_error, KeyboardInterrupt)

        # Subsequent close() MUST NOT double-destroy and re-raises _timeout_error
        with pytest.raises(RuntimeError) as exc_info:
            eng.close()
        assert exc_info.value is eng._timeout_error
        assert lib.calls == 1

        # Backing tensor remains conservatively retained because rc == 0 was unconfirmed
        gc.collect()
        assert eng._bridge_seq in bb._ACTIVE_BRIDGE_TENSORS
        assert ref() is not None
    finally:
        with bb._ACTIVE_BRIDGE_TENSORS_LOCK:
            bb._ACTIVE_BRIDGE_TENSORS.pop(eng._bridge_seq, None)


def test_round17_run_teardown_refuses_not_closing_or_active_calls_gt_zero(
    monkeypatch,
) -> None:
    """_run_teardown() refuses to destroy when not _closing or when _active_calls > 0."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountLib:
        def __init__(self) -> None:
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0xE101

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = CountLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    # 1. _closing == False -> strict no-op
    eng._run_teardown()
    assert lib.destroy_calls == 0
    assert eng._handle == 0xE101
    assert eng._closed_done is False

    # 2. _closing == True but _active_calls > 0 -> strict no-op
    eng._closing = True
    eng._closed = True
    eng._active_calls = 1
    eng._run_teardown()
    assert lib.destroy_calls == 0
    assert eng._handle == 0xE101
    assert eng._closed_done is False

    # 3. Once _active_calls == 0 -> destroys cleanly once
    eng._active_calls = 0
    eng._run_teardown()
    assert lib.destroy_calls == 1
    assert eng._handle is None
    assert eng._closed_done is True
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round17_worker_recovery_reentrant_close_via_thread_box_no_deadlock(
    monkeypatch,
) -> None:
    """Bridge B constructed when worker startup failed still sees recovered singleton via _teardown_thread_box."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    entered_a = threading.Event()
    release_a = threading.Event()

    class TrackLib:
        def __init__(self, handle_val: int, gate: bool) -> None:
            self.handle_val = handle_val
            self.gate = gate
            self.destroy_calls = 0
            self.destroy_threads: list[threading.Thread] = []

        def tent_barex_create(self, *args):
            return self.handle_val

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 1
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            self.destroy_threads.append(threading.current_thread())
            if self.gate:
                entered_a.set()
                assert release_a.wait(timeout=5.0), "Bridge A gate timed out"
            return 0

    lib_b = TrackLib(0xE202, gate=False)
    lib_a = TrackLib(0xE201, gate=True)
    libs = iter([lib_b, lib_a])
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: next(libs))

    # Construct Bridge B, then simulate a worker recovery updating the shared
    # mutable _TEARDOWN_THREAD_BOX[0] slot and verify Bridge B dynamically
    # observes the live singleton worker on re-entrant close without deadlocking.
    eng_b = bb.TentBarexBridge()
    live_worker = bb._TEARDOWN_THREAD
    assert live_worker is not None and live_worker.is_alive()
    # Temporarily clear box slot and restore via Bridge A construction
    bb._TEARDOWN_THREAD_BOX[0] = None
    eng_a = bb.TentBarexBridge()
    assert eng_b._teardown_thread_box is bb._TEARDOWN_THREAD_BOX
    assert bb._TEARDOWN_THREAD_BOX[0] is live_worker

    del_ran = threading.Event()
    del_errors: list[BaseException] = []

    class ClosingTensor:
        def __init__(self, ptr: int, nbytes: int, target_bridge) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self._target_bridge = target_bridge
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

        def __del__(self) -> None:
            try:
                self._target_bridge.close()
            except BaseException as exc:
                del_errors.append(exc)
            finally:
                del_ran.set()

    t = ClosingTensor(0xEE000, 4096, eng_b)
    eng_a.register_tensor(t)
    del t

    b_put_done = threading.Event()
    real_q = eng_b._teardown_queue

    class SignalQueue:
        def put(self, item):
            real_q.put(item)
            b_put_done.set()

    eng_b._teardown_queue = SignalQueue()
    errors: list[BaseException] = []

    def _run_close(bridge) -> None:
        try:
            bridge.close()
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_run_close, args=(eng_a,))
    tb = threading.Thread(target=_run_close, args=(eng_b,))
    try:
        ta.start()
        assert entered_a.wait(timeout=5.0)
        tb.start()
        assert b_put_done.wait(timeout=5.0)
    finally:
        release_a.set()

    ta.join(timeout=5.0)
    tb.join(timeout=5.0)
    assert not ta.is_alive() and not tb.is_alive(), "Deadlock on recovered worker re-entrant close!"
    assert not errors and not del_errors
    assert del_ran.wait(timeout=5.0)
    assert lib_a.destroy_calls == 1
    assert lib_b.destroy_calls == 1
    assert lib_b.destroy_threads == [bb._TEARDOWN_THREAD]


def test_round17_constructor_post_create_memory_error_destroys_native_handle(
    monkeypatch,
) -> None:
    """Cold-start MemoryError in _ensure_teardown_thread leaks neither handle nor active tensors."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class TrackCreateDestroyLib:
        def __init__(self) -> None:
            self.created = 0
            self.destroyed_handles: list[int] = []

        def tent_barex_create(self, *args):
            self.created += 1
            return 0xE301

        def tent_barex_destroy(self, handle):
            self.destroyed_handles.append(int(handle))
            return 0

    lib = TrackCreateDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())

    # Simulate cold start where _TEARDOWN_THREAD is None
    saved_thread = bb._TEARDOWN_THREAD
    saved_box_val = bb._TEARDOWN_THREAD_BOX[0]
    try:
        bb._TEARDOWN_THREAD = None
        bb._TEARDOWN_THREAD_BOX[0] = None

        # (a) MemoryError in _ensure_teardown_thread() runs BEFORE tent_barex_create()
        #     and BEFORE _ACTIVE_BRIDGE_TENSORS insert -> zero handle or dict leak.
        def _oom_ensure():
            raise MemoryError("simulated cold-start OOM")

        monkeypatch.setattr(bb, "_ensure_teardown_thread", _oom_ensure)
        with pytest.raises(MemoryError, match="cold-start OOM"):
            bb.TentBarexBridge()
        assert lib.created == 0
        assert lib.destroyed_handles == []
        assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys

        # (b) RuntimeError in _ensure_teardown_thread() refuses bridge creation
        #     BEFORE calling tent_barex_create() (no main-thread inline create).
        def _rt_ensure():
            raise RuntimeError("can't start thread")

        monkeypatch.setattr(bb, "_ensure_teardown_thread", _rt_ensure)
        with pytest.raises(RuntimeError, match="can't start thread"):
            bb.TentBarexBridge()
        assert lib.created == 0
        assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys

        # (c) For an already-constructed bridge whose worker slot later becomes
        #     empty and whose _ensure_teardown_thread_fn raises MemoryError during
        #     close(), close() catches Exception and destroys inline cleanly!
        monkeypatch.undo()
        monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
        eng = bb.TentBarexBridge()
        assert lib.created == 1
        eng._teardown_thread_box = [None]
        eng._ensure_teardown_thread_fn = _oom_ensure
        eng.close()
        assert lib.destroyed_handles == [0xE301], "Cold-start OOM in close() leaked native handle!"
        assert eng._closed_done is True
        assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys
    finally:
        bb._TEARDOWN_THREAD = saved_thread
        bb._TEARDOWN_THREAD_BOX[0] = saved_box_val


def test_round17_unregister_tensor_finalizer_calling_close_no_deadlock(
    monkeypatch,
) -> None:
    """unregister_tensor() drops evicted tensor outside _reg_lock/_lifecycle_cond/_acquire_handle."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class RegUnregDestroyLib:
        def __init__(self) -> None:
            self.unreg_calls = 0
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0xE401

        def tent_barex_register_buffer(
            self, handle, addr, length, is_gpu, dev_id, out_id, out_n, err, err_len
        ):
            out_id._obj.value = 42
            out_n._obj.value = 1
            self._reg = (addr, length)
            return 0

        def tent_barex_get_buffer_chunks(self, handle, buf_id, arr, n):
            arr[0].addr = self._reg[0]
            arr[0].length = self._reg[1]
            arr[0].lkey = 1
            arr[0].rkey = 2
            arr[0].nic_id = 0
            return 1

        def tent_barex_unregister_buffer(self, handle, buf_id, err, err_len):
            self.unreg_calls += 1
            return 0

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = RegUnregDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()
    del_ran = threading.Event()
    del_errors: list[BaseException] = []

    class CloseOnDelTensor:
        def __init__(self, ptr: int, nbytes: int, bridge) -> None:
            self._ptr = ptr
            self._nbytes = nbytes
            self._bridge = bridge
            self.is_cuda = True
            self.device = type("Dev", (), {"index": 0})()

        def is_contiguous(self) -> bool:
            return True

        def numel(self) -> int:
            return self._nbytes

        def element_size(self) -> int:
            return 1

        def data_ptr(self) -> int:
            return self._ptr

        def __del__(self) -> None:
            try:
                self._bridge.close()
            except BaseException as exc:
                del_errors.append(exc)
            finally:
                del_ran.set()

    t = CloseOnDelTensor(0xEF000, 4096, eng)
    bh = eng.register_tensor(t)
    del t

    unreg_errors: list[BaseException] = []

    def _run_unreg() -> None:
        try:
            eng.unregister_tensor(bh)
        except BaseException as exc:
            unreg_errors.append(exc)

    worker = threading.Thread(target=_run_unreg)
    worker.start()
    worker.join(timeout=5.0)
    assert not worker.is_alive(), "Deadlock: unregister_tensor() dropped tensor __del__ under locks!"
    assert not unreg_errors, f"unregister_tensor() failed: {unreg_errors}"
    assert del_ran.wait(timeout=5.0), "Tensor __del__ did not run"
    assert not del_errors, f"eng.close() inside unregister tensor __del__ failed: {del_errors}"
    assert lib.unreg_calls == 1
    assert lib.destroy_calls == 1
    assert eng._closed_done is True
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round18_create_string_buffer_memory_error_leaves_zero_active_tensors(
    monkeypatch,
) -> None:
    """MemoryError in ctypes.create_string_buffer() leaks neither handle nor _ACTIVE_BRIDGE_TENSORS."""
    import ctypes
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountLib:
        def __init__(self) -> None:
            self.created = 0

        def tent_barex_create(self, *args):
            self.created += 1
            return 0xF001

        def tent_barex_destroy(self, handle):
            return 0

    lib = CountLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())
    monkeypatch.setattr(
        ctypes,
        "create_string_buffer",
        lambda *_a, **_k: (_ for _ in ()).throw(MemoryError("simulated buffer OOM")),
    )
    with pytest.raises(MemoryError, match="buffer OOM"):
        bb.TentBarexBridge()
    assert lib.created == 0
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys


def test_round18_real_sigint_during_tent_barex_create_destroys_handle_zero_leak(
    tmp_path: Path,
) -> None:
    """Real OS SIGINT during tent_barex_create() destroys the created handle with zero leak."""
    marker = tmp_path / "sigint_create_destroyed.txt"
    code = f"""
import os
import signal
import threading
import time
from integrations.mooncake_tent_ppu import barex_bridge as bb

marker_path = {str(marker)!r}
destroyed = threading.Event()
destroyed_handles = []

class SlowCreateLib:
    def tent_barex_create(self, *args):
        # Deliver real OS SIGINT to the main thread while worker is inside create()
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.15)
        return 0xF101

    def tent_barex_destroy(self, handle):
        destroyed_handles.append(int(handle))
        with open(marker_path, "w", encoding="utf-8") as f:
            f.write(f"DESTROYED:{{int(handle)}}:{{len(destroyed_handles)}}")
        destroyed.set()
        return 0

lib = SlowCreateLib()
bb.load_library = lambda *a, **k: lib
before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())
caught = False
try:
    bb.TentBarexBridge()
except KeyboardInterrupt:
    caught = True
assert caught, "Expected KeyboardInterrupt on main thread during tent_barex_create()"
assert destroyed.wait(timeout=5.0), "Worker failed to destroy cancelled handle after SIGINT!"
assert destroyed_handles == [0xF101], f"Unexpected destroy calls: {{destroyed_handles}}"
# Wait for worker to finish popping _ACTIVE_BRIDGE_TENSORS after destroy_fn returns rc == 0
deadline = time.monotonic() + 3.0
while set(bb._ACTIVE_BRIDGE_TENSORS.keys()) != before_keys and time.monotonic() < deadline:
    time.sleep(0.01)
assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert marker.is_file(), f"Missing destroy marker: stderr={proc.stderr}"
    assert marker.read_text(encoding="utf-8") == f"DESTROYED:{0xF101}:1"


def test_round18_reentrant_worker_when_closer_reopens_before_claim_no_hang(
    monkeypatch,
) -> None:
    """Re-entrant worker seeing reopened bridge before _run_teardown claim loops cleanly without hanging."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountLib:
        def __init__(self) -> None:
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0xF201

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = CountLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    # Pretend the current thread IS the shared teardown worker and another
    # closer initially set _closing=True, then reopened _closing=False right
    # before our first _run_teardown() call claimed the handle.
    real_run = eng._run_teardown
    attempts = {"n": 0}

    def _reopen_once_then_real(timeout_err=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            with eng._lifecycle_cond:
                eng._closing = False
                eng._closed = False
                eng._lifecycle_cond.notify_all()
            return real_run(timeout_err)
        return real_run(timeout_err)

    eng._run_teardown = _reopen_once_then_real
    errors: list[BaseException] = []

    def _run_as_worker() -> None:
        try:
            cur = threading.current_thread()
            eng._teardown_thread_box = [cur]
            with eng._lifecycle_cond:
                eng._closing = True
                eng._closed = True
            eng.close()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_run_as_worker)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "Deadlock: re-entrant worker hung in cond.wait() after closer reopened bridge!"
    assert not errors, f"Unexpected error: {errors}"
    assert attempts["n"] == 2
    assert lib.destroy_calls == 1
    assert eng._closed_done is True
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round19_creation_cancellation_two_consecutive_sigints_destroys_once(
    monkeypatch,
) -> None:
    """Two consecutive SIGINTs during creation cancellation destroy handle strictly once."""
    import threading
    import time
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountDestroyLib:
        def __init__(self) -> None:
            self.destroy_calls = 0
            self.destroyed_handles: list[int] = []
            self._lock = threading.Lock()

        def tent_barex_create(self, *args):
            return 0xF301

        def tent_barex_destroy(self, handle):
            with self._lock:
                self.destroy_calls += 1
                self.destroyed_handles.append(int(handle))
            return 0

    lib = CountDestroyLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    # Ensure the singleton teardown worker is already started on the real queue
    # BEFORE patching bb._TEARDOWN_QUEUE so this test passes in isolation too.
    bb._ensure_teardown_thread()
    real_queue = bb._TEARDOWN_QUEUE
    before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())
    captured_states: list[dict] = []

    class DoubleSigintQueue:
        def get(self, *args, **kwargs):
            return real_queue.get(*args, **kwargs)

        def put(self, item):
            op, payload = item
            if op is bb._CREATE_OP:
                captured_states.append(payload)
                # Run worker creation synchronously so payload["handle"] and
                # bridge._handle are set, then simulate SIGINT #1 interrupting
                # done.wait() right at wakeup!
                bb._run_worker_create(payload)

                class InterruptWaitEvent:
                    def is_set(self):
                        return True

                    def wait(self, timeout=None):
                        raise KeyboardInterrupt("SIGINT #1 at create wakeup")

                payload["done"] = InterruptWaitEvent()
                return
            if op is bb._DESTROY_HANDLE_OP:
                # Enqueue onto real worker queue AND raise SIGINT #2 so BOTH
                # worker _DESTROY_HANDLE_OP and inline fallback race on state!
                real_queue.put(item)
                raise KeyboardInterrupt("SIGINT #2 right after destroy enqueue")
            return real_queue.put(item)

    monkeypatch.setattr(bb, "_TEARDOWN_QUEUE", DoubleSigintQueue())

    with pytest.raises(KeyboardInterrupt):
        bb.TentBarexBridge()

    # Wait briefly for worker to process the queued _DESTROY_HANDLE_OP item too
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and captured_states and captured_states[0]["handle"] is not None:
        time.sleep(0.01)
    # Give worker a beat to pop the queued _DESTROY_HANDLE_OP no-op
    probe_done = threading.Event()
    real_queue.put((bb._CREATE_OP, {
        "done": probe_done,
        "cancelled": True,
        "lock": threading.Lock(),
        "handle": None,
        "exc": None,
        "create_fn": lambda: None,
        "destroy_fn": lambda _h: None,
        "args": (),
    }))
    assert probe_done.wait(timeout=5.0)

    assert lib.destroy_calls == 1, f"Double-destroy or leak! calls={lib.destroy_calls}"
    assert lib.destroyed_handles == [0xF301]
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys


def test_round19_refuse_creation_when_worker_fails_or_finalizing(monkeypatch) -> None:
    """TentBarexBridge() refuses creation during sys.is_finalizing() or worker start failure."""
    import sys
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class TrackLib:
        def __init__(self) -> None:
            self.created = 0
            self.destroyed = 0

        def tent_barex_create(self, *args):
            self.created += 1
            return 0xF401

        def tent_barex_destroy(self, handle):
            self.destroyed += 1
            return 0

    lib = TrackLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())

    # (a) sys.is_finalizing() == True -> refuse BEFORE tent_barex_create()
    monkeypatch.setattr(sys, "is_finalizing", lambda: True)
    with pytest.raises(RuntimeError, match="finalization"):
        bb.TentBarexBridge()
    assert lib.created == 0
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys

    # (b) _ensure_teardown_thread() raises RuntimeError -> refuse BEFORE tent_barex_create()
    monkeypatch.setattr(sys, "is_finalizing", lambda: False)
    real_ensure = bb._ensure_teardown_thread
    monkeypatch.setattr(
        bb,
        "_ensure_teardown_thread",
        lambda: (_ for _ in ()).throw(RuntimeError("worker refused")),
    )
    with pytest.raises(RuntimeError, match="worker refused"):
        bb.TentBarexBridge()
    assert lib.created == 0
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys

    # (c) Constructing directly ON _TEARDOWN_THREAD itself succeeds without deadlock
    monkeypatch.setattr(bb, "_ensure_teardown_thread", real_ensure)
    bb._ensure_teardown_thread()
    done = threading.Event()
    errors: list[BaseException] = []

    def _create_and_close_on_worker():
        try:
            b = bb.TentBarexBridge()
            b.close()
        except BaseException as exc:
            errors.append(exc)
        return None

    bb._TEARDOWN_QUEUE.put((bb._CREATE_OP, {
        "done": done,
        "cancelled": False,
        "lock": threading.Lock(),
        "handle": None,
        "exc": None,
        "create_fn": _create_and_close_on_worker,
        "destroy_fn": lambda _h: None,
        "args": (),
    }))
    assert done.wait(timeout=5.0), "Direct creation on worker thread deadlocked!"
    assert not errors, f"Worker creation failed: {errors}"
    assert lib.created == 1
    assert lib.destroyed == 1


def test_round19_arg_conversion_before_acquire_handle_no_deadlock(monkeypatch) -> None:
    """User __int__() calling bridge.close() runs BEFORE _acquire_handle() and never deadlocks."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class DummyLib:
        def tent_barex_create(self, *args):
            return 0xF501

        def tent_barex_destroy(self, handle):
            return 0

        def tent_barex_register_buffer(self, *args):
            raise AssertionError("Should not reach native register_buffer after __int__ closed bridge")

        def tent_barex_unregister_buffer(self, *args):
            raise AssertionError("Should not reach native unregister_buffer after __int__ closed bridge")

        def tent_barex_connect_peer(self, *args):
            raise AssertionError("Should not reach native connect_peer after __int__ closed bridge")

        def tent_barex_transfer_sync(self, *args):
            raise AssertionError("Should not reach native transfer_sync after __int__ closed bridge")

    monkeypatch.setattr(bb, "load_library", lambda *a, **k: DummyLib())

    class ClosingInt:
        def __init__(self, value: int, bridge) -> None:
            self._value = value
            self._bridge = bridge
            self.active_calls_during_int: int = -1

        def __int__(self) -> int:
            self.active_calls_during_int = self._bridge._active_calls
            self._bridge.close()
            return self._value

    def _check_call(invoke_fn) -> None:
        eng = bb.TentBarexBridge()
        arg = ClosingInt(0x1000, eng)
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                with pytest.raises(bb.TentBarexError, match="closed"):
                    invoke_fn(eng, arg)
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive(), "Deadlock: __int__() ran while holding _active_calls or _reg_lock!"
        assert not errors, f"Unexpected error: {errors}"
        assert arg.active_calls_during_int == 0
        assert eng._closed_done is True

    _check_call(lambda e, a: e.register_buffer(a, 4096, False))
    _check_call(lambda e, a: e.unregister_buffer(a))
    _check_call(lambda e, a: e.connect_peer(a, "127.0.0.1", 12345))
    _check_call(lambda e, a: e.transfer_sync(a, bb.OP_WRITE, 0x1000, 0x2000, 64))
    _check_call(
        lambda e, a: e.transfer_batch_sync(a, bb.OP_WRITE, [0x1000], [0x2000], [64])
    )

    # Also verify custom bytes subclass with _as_parameter_ is stripped to exact
    # built-in bytes BEFORE _acquire_handle() in connect_peer().
    seen_ip_types: list[type] = []

    class InspectIpLib:
        def tent_barex_create(self, *args):
            return 0xF502

        def tent_barex_destroy(self, handle):
            return 0

        def tent_barex_connect_peer(self, handle, peer_id, peer_ip, port, ch, err, err_len):
            seen_ip_types.append(type(peer_ip))
            return 0

    class EvilBytes(bytes):
        @property
        def _as_parameter_(self):
            raise AssertionError("_as_parameter_ must never be reachable inside _acquire_handle!")

        def __bytes__(self):
            return self

    class EvilIpStr(str):
        def encode(self, *a, **k):
            return EvilBytes(super().encode(*a, **k))

    monkeypatch.setattr(bb, "load_library", lambda *a, **k: InspectIpLib())
    eng_ip = bb.TentBarexBridge()
    try:
        eng_ip.connect_peer(1, EvilIpStr("127.0.0.1"), 12345)
        assert seen_ip_types == [bytes]
    finally:
        eng_ip.close()


def test_round19_subsequent_close_recovers_after_double_sigint_aborted_put(
    monkeypatch,
) -> None:
    """Subsequent close() idempotently re-enqueues teardown if Caller 1 was aborted before put()."""
    import threading
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class CountLib:
        def __init__(self) -> None:
            self.destroy_calls = 0

        def tent_barex_create(self, *args):
            return 0xF601

        def tent_barex_destroy(self, handle):
            self.destroy_calls += 1
            return 0

    lib = CountLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    eng = bb.TentBarexBridge()

    # Simulate Caller 1 having set _closing=True, _closed=True with
    # _active_calls==0, then getting aborted by two consecutive SIGINTs before
    # anything reached _TEARDOWN_QUEUE.
    with eng._lifecycle_cond:
        eng._closing = True
        eng._closed = True
        eng._destroying = False
        eng._closed_done = False

    errors: list[BaseException] = []

    def _caller2() -> None:
        try:
            eng.close()
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=_caller2, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "Deadlock: subsequent close() hung waiting for aborted Caller 1!"
    assert not errors, f"Subsequent close() failed: {errors}"
    assert lib.destroy_calls == 1
    assert eng._closed_done is True
    assert eng._handle is None
    assert eng._bridge_seq not in bb._ACTIVE_BRIDGE_TENSORS


def test_round21_sigint_or_memory_error_on_create_put_leaves_zero_active_tensors(
    monkeypatch,
) -> None:
    """SIGINT or MemoryError on _CREATE_OP queue.put() leaves ZERO _ACTIVE_BRIDGE_TENSORS entries."""
    from integrations.mooncake_tent_ppu import barex_bridge as bb

    class TrackCreateLib:
        def __init__(self) -> None:
            self.created = 0

        def tent_barex_create(self, *args):
            self.created += 1
            return 0xF701

        def tent_barex_destroy(self, handle):
            return 0

    bb._ensure_teardown_thread()
    real_queue = bb._TEARDOWN_QUEUE
    lib = TrackCreateLib()
    monkeypatch.setattr(bb, "load_library", lambda *a, **k: lib)
    before_keys = set(bb._ACTIVE_BRIDGE_TENSORS.keys())

    # (a) KeyboardInterrupt raised on put() before enqueueing
    class InterruptOnPutQueue:
        def get(self, *a, **k):
            return real_queue.get(*a, **k)

        def put(self, item):
            raise KeyboardInterrupt("SIGINT on create put()")

    monkeypatch.setattr(bb, "_TEARDOWN_QUEUE", InterruptOnPutQueue())
    with pytest.raises(KeyboardInterrupt):
        bb.TentBarexBridge()
    assert lib.created == 0
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys

    # (b) MemoryError raised inside put()
    class OomOnPutQueue:
        def get(self, *a, **k):
            return real_queue.get(*a, **k)

        def put(self, item):
            raise MemoryError("OOM inside create put()")

    monkeypatch.setattr(bb, "_TEARDOWN_QUEUE", OomOnPutQueue())
    with pytest.raises(MemoryError, match="OOM inside create put"):
        bb.TentBarexBridge()
    assert lib.created == 0
    assert set(bb._ACTIVE_BRIDGE_TENSORS.keys()) == before_keys










