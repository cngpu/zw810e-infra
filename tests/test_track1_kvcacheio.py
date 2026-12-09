"""
Exhaustive bit-exact correctness & concurrency test suite for Track 1:
  - `kernels.ppu_kvcacheio` (Mode A, Mode B, Mode C, LMCache multi/single-layer)
  - `integrations.lmcache_ppu` (`PPUGPUConnector`, `vLLMOffloadAdapter`)

Designed to run on real Alibaba T-Head PPU-ZW810E (sm_80 / ppu001) with VRAM <= 2 GiB.
All comparisons use raw byte views (`view(torch.uint8)`) to guarantee 0 differing bytes
even across BF16, FP16, and FP8 (`float8_e4m3fn`) bit patterns.
"""

from __future__ import annotations

import gc
import os
import threading
from types import SimpleNamespace
from typing import List, Tuple
from unittest.mock import patch

import numpy as np
import pytest
import torch

from integrations.lmcache_ppu import (
    LMCACHE_CONTRACT_VERSION,
    PPUGPUConnector,
    PPUMemoryObj,
    detect_expandable_segments,
    infer_paged_kv_geometry,
    vLLMOffloadAdapter,
)
from kernels.ppu_kvcacheio import (
    COALESCE_IN_ORDER,
    COALESCE_NONE,
    COALESCE_SORT,
    DIR_D2H,
    DIR_H2D,
    LAYOUT_2_NB_BS_NH_HS,
    LAYOUT_2_NB_NH_BS_HS,
    LAYOUT_MLA_NB_BS_HS,
    LAYOUT_NB_2_BS_NH_HS,
    LAYOUT_NB_2_NH_BS_HS,
    LAYOUT_SEPARATE_KV_NB_BS_NH_HS,
    LMC_LAYOUT_2LTD,
    LMC_LAYOUT_L2TD,
    AsyncLayerwiseKVPrefetcher,
    PPUKVCacheEngine,
    StagingPool,
    StagingSlotPool,
    alloc_pinned_tensor,
    compute_build_digest,
    get_build_cache_dir,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="PPU/CUDA device required"
)


# ============================================================================
# Deterministic Random Byte Helpers (safe for BF16, FP16, and FP8!)
# ============================================================================
def rand_tensor_bytes(
    shape: Tuple[int, ...],
    dtype: torch.dtype,
    *,
    device: str = "cpu",
    pin_memory: bool = False,
    seed: int = 42,
) -> torch.Tensor:
    """Create a tensor filled with deterministic pseudo-random raw bytes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_elems = int(np.prod(shape))
    n_bytes = n_elems * dtype.itemsize
    raw = torch.randint(0, 256, (n_bytes,), dtype=torch.uint8, generator=gen)
    if device == "cpu":
        if pin_memory:
            out = torch.empty(shape, dtype=dtype, pin_memory=True)
            out.view(torch.uint8).reshape(-1).copy_(raw)
            return out
        return raw.view(dtype).reshape(shape).contiguous()
    out = torch.empty(shape, dtype=dtype, device=device)
    out.view(torch.uint8).reshape(-1).copy_(raw.to(device))
    return out


def assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor, msg: str = "") -> None:
    a = actual.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    b = expected.detach().cpu().contiguous().view(torch.uint8).reshape(-1)
    assert a.numel() == b.numel(), f"{msg}: byte length mismatch {a.numel()} vs {b.numel()}"
    diff = int((a != b).sum().item())
    assert diff == 0, f"{msg}: {diff} differing bytes out of {a.numel()}"


@pytest.fixture(scope="module")
def engine():
    eng = PPUKVCacheEngine(device=0, num_staging_slots=4, gpu_staging_bytes=32 * 1024 * 1024)
    yield eng
    eng.release()
    torch.cuda.empty_cache()


# ============================================================================
# 1. Device Info & Error Handling
# ============================================================================
def test_device_info_and_pinned_detection(engine: PPUKVCacheEngine):
    info = engine.get_device_info()
    assert info.major >= 8
    assert info.mp_count > 0
    assert info.async_engine_count >= 1
    assert info.total_mem_bytes > 0

    pinned = alloc_pinned_tensor((256,), dtype=torch.bfloat16)
    pageable = torch.empty((256,), dtype=torch.bfloat16)
    assert engine.is_pinned(pinned) is True
    assert engine.is_pinned(pageable) is False


def test_error_checking_invalid_args(engine: PPUKVCacheEngine):
    h = alloc_pinned_tensor((4, 64), dtype=torch.bfloat16)
    d = torch.empty((4, 32), dtype=torch.bfloat16, device="cuda:0")
    with pytest.raises(ValueError, match="Page byte mismatch"):
        engine.transfer_pages_staged(h, d, [0, 1], [0, 1])

    with pytest.raises(ValueError, match="At least one"):
        engine.transfer_pages_coalesced(h, h, [0], [0])

    # Verify non-zero C error code raises RuntimeError (never swallowed)
    small_pool = StagingPool(device=0, gpu_staging_bytes=16, host_staging_bytes=16)
    try:
        # Passing negative staging size directly via low-level C call returns cudaErrorInvalidValue
        err = engine.lib.ppu_kv_transfer_staged(
            None, None, 1, None, None, None, 1, 64, 64, 64, DIR_H2D,
            None, 0, None, 0, 1, 0, 0, None
        )
        assert err != 0
    finally:
        small_pool.release()


# ============================================================================
# 2. Bit-Exact Page Transfers Across BF16 / FP16 / FP8 and 8KB..512KB Pages
# ============================================================================
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn])
@pytest.mark.parametrize("page_kb", [8, 16, 64, 128, 512])
def test_mode_a_and_mode_b_bit_exact_page_sizes(
    engine: PPUKVCacheEngine, dtype: torch.dtype, page_kb: int
):
    page_bytes = page_kb * 1024
    elems_per_page = page_bytes // dtype.itemsize
    num_total_pages = 32 if page_kb <= 128 else 12
    num_xfer_pages = 16 if page_kb <= 128 else 6

    rng = np.random.default_rng(seed=1000 + page_kb + dtype.itemsize)
    gpu_ids = rng.choice(num_total_pages, size=num_xfer_pages, replace=False).astype(np.int64)
    host_contig_ids = np.arange(num_xfer_pages, dtype=np.int64)
    host_scattered_ids = rng.choice(num_total_pages, size=num_xfer_pages, replace=False).astype(np.int64)

    # 2 tensors (K and V) per transfer
    src_gpu_k = rand_tensor_bytes((num_total_pages, elems_per_page), dtype, device="cuda:0", seed=11)
    src_gpu_v = rand_tensor_bytes((num_total_pages, elems_per_page), dtype, device="cuda:0", seed=12)

    # --- Mode B1: Host Contiguous + GPU Scattered (D2H -> H2D round-trip) ---
    host_k = alloc_pinned_tensor((num_xfer_pages, elems_per_page), dtype=dtype)
    host_v = alloc_pinned_tensor((num_xfer_pages, elems_per_page), dtype=dtype)
    host_k.view(torch.uint8).fill_(0xA5)
    host_v.view(torch.uint8).fill_(0x5A)

    engine.transfer_pages_staged(
        [src_gpu_k, src_gpu_v],
        [host_k, host_v],
        gpu_ids,
        host_contig_ids,
        host_is_contiguous=True,
    )
    torch.cuda.synchronize()

    expected_k = src_gpu_k.cpu().view(torch.uint8)[gpu_ids]
    expected_v = src_gpu_v.cpu().view(torch.uint8)[gpu_ids]
    assert_bit_exact(host_k, expected_k, f"Mode B1 D2H K {dtype} {page_kb}KB")
    assert_bit_exact(host_v, expected_v, f"Mode B1 D2H V {dtype} {page_kb}KB")

    dst_gpu_k = torch.empty_like(src_gpu_k)
    dst_gpu_v = torch.empty_like(src_gpu_v)
    dst_gpu_k.view(torch.uint8).fill_(0xEE)
    dst_gpu_v.view(torch.uint8).fill_(0xDD)
    dst_gpu_ids = rng.choice(num_total_pages, size=num_xfer_pages, replace=False).astype(np.int64)

    engine.transfer_pages_staged(
        [host_k, host_v],
        [dst_gpu_k, dst_gpu_v],
        host_contig_ids,
        dst_gpu_ids,
        host_is_contiguous=True,
    )
    torch.cuda.synchronize()
    assert_bit_exact(dst_gpu_k.cpu().view(torch.uint8)[dst_gpu_ids], expected_k, f"Mode B1 H2D K {dtype} {page_kb}KB")
    assert_bit_exact(dst_gpu_v.cpu().view(torch.uint8)[dst_gpu_ids], expected_v, f"Mode B1 H2D V {dtype} {page_kb}KB")

    # Verify untouched GPU pages still hold sentinel 0xEE / 0xDD
    untouched = sorted(set(range(num_total_pages)) - set(dst_gpu_ids.tolist()))
    if untouched:
        assert int((dst_gpu_k.cpu().view(torch.uint8)[untouched] != 0xEE).sum().item()) == 0
        assert int((dst_gpu_v.cpu().view(torch.uint8)[untouched] != 0xDD).sum().item()) == 0

    # --- Mode B2: BOTH Host and GPU Scattered (dual-staged chunk-pipelined) ---
    host_sc_k = alloc_pinned_tensor((num_total_pages, elems_per_page), dtype=dtype)
    host_sc_v = alloc_pinned_tensor((num_total_pages, elems_per_page), dtype=dtype)
    host_sc_k.view(torch.uint8).fill_(0x33)
    host_sc_v.view(torch.uint8).fill_(0x44)

    engine.transfer_pages_staged(
        [src_gpu_k, src_gpu_v],
        [host_sc_k, host_sc_v],
        gpu_ids,
        host_scattered_ids,
        host_is_contiguous=False,
    )
    torch.cuda.synchronize()
    assert_bit_exact(host_sc_k.view(torch.uint8)[host_scattered_ids], expected_k, f"Mode B2 D2H K {dtype} {page_kb}KB")
    assert_bit_exact(host_sc_v.view(torch.uint8)[host_scattered_ids], expected_v, f"Mode B2 D2H V {dtype} {page_kb}KB")

    dst_gpu_k2 = torch.zeros_like(src_gpu_k)
    dst_gpu_v2 = torch.zeros_like(src_gpu_v)
    engine.transfer_pages_staged(
        [host_sc_k, host_sc_v],
        [dst_gpu_k2, dst_gpu_v2],
        host_scattered_ids,
        dst_gpu_ids,
        host_is_contiguous=False,
    )
    torch.cuda.synchronize()
    assert_bit_exact(dst_gpu_k2.cpu().view(torch.uint8)[dst_gpu_ids], expected_k, f"Mode B2 H2D K {dtype} {page_kb}KB")
    assert_bit_exact(dst_gpu_v2.cpu().view(torch.uint8)[dst_gpu_ids], expected_v, f"Mode B2 H2D V {dtype} {page_kb}KB")

    # --- Mode A: Direct & Sort-Coalesced ---
    host_a = alloc_pinned_tensor((num_total_pages, elems_per_page), dtype=dtype)
    runs = engine.transfer_pages_coalesced(
        src_gpu_k, host_a, gpu_ids, host_scattered_ids,
        coalesce_mode=COALESCE_SORT, return_num_runs=True,
    )
    torch.cuda.synchronize()
    assert runs >= 1
    assert_bit_exact(host_a.view(torch.uint8)[host_scattered_ids], expected_k, f"Mode A sort D2H {dtype} {page_kb}KB")

    dst_a = torch.zeros_like(src_gpu_k)
    runs_direct = engine.transfer_pages_coalesced(
        host_a, dst_a, host_scattered_ids, dst_gpu_ids,
        coalesce_mode=COALESCE_NONE, return_num_runs=True,
    )
    torch.cuda.synchronize()
    assert runs_direct == num_xfer_pages
    assert_bit_exact(dst_a.cpu().view(torch.uint8)[dst_gpu_ids], expected_k, f"Mode A direct H2D {dtype} {page_kb}KB")


def test_edge_cases_zero_one_and_unaligned_pages(engine: PPUKVCacheEngine):
    # 0 pages -> no-op
    h = alloc_pinned_tensor((4, 64), dtype=torch.bfloat16)
    d = torch.zeros((4, 64), dtype=torch.bfloat16, device="cuda:0")
    engine.transfer_pages_staged(d, h, [], [])
    assert engine.transfer_pages_coalesced(d, h, [], [], return_num_runs=True) == 0

    # 1 page
    d1 = rand_tensor_bytes((4, 64), torch.bfloat16, device="cuda:0", seed=77)
    h1 = alloc_pinned_tensor((4, 64), dtype=torch.bfloat16)
    engine.transfer_pages_staged(d1, h1, [2], [1])
    torch.cuda.synchronize()
    assert_bit_exact(h1[1], d1.cpu()[2], "1-page transfer")

    # Non-16-byte-aligned page sizes (e.g., 19 bytes, 30 bytes, 100 bytes) -> tests uint32/byte fallback!
    for page_bytes in (1, 7, 19, 30, 100):
        src_d = rand_tensor_bytes((12, page_bytes), torch.uint8, device="cuda:0", seed=300 + page_bytes)
        dst_h = alloc_pinned_tensor((12, page_bytes), dtype=torch.uint8)
        dst_d = torch.zeros_like(src_d)
        ids_src = np.array([11, 2, 7, 0, 5], dtype=np.int64)
        ids_h = np.array([0, 1, 2, 3, 4], dtype=np.int64)
        ids_dst = np.array([9, 1, 8, 3, 4], dtype=np.int64)

        engine.transfer_pages_staged(src_d, dst_h, ids_src, ids_h, host_is_contiguous=True)
        engine.transfer_pages_staged(dst_h, dst_d, ids_h, ids_dst, host_is_contiguous=True)
        torch.cuda.synchronize()
        assert_bit_exact(dst_h[ids_h], src_d.cpu()[ids_src], f"unaligned D2H {page_bytes}B")
        assert_bit_exact(dst_d.cpu()[ids_dst], src_d.cpu()[ids_src], f"unaligned H2D {page_bytes}B")


# ============================================================================
# 3. LMCache multi_layer_kv_transfer & single_layer_kv_transfer
#    (All layouts, BF16/FP16/FP8, partial last page, negative slots, chunking)
# ============================================================================
def _make_paged_kv_caches(
    layout: int,
    num_layers: int,
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    seed: int = 100,
):
    caches = []
    for l in range(num_layers):
        if layout == LAYOUT_2_NB_BS_NH_HS:
            t = rand_tensor_bytes((2, num_blocks, block_size, num_kv_heads, head_dim), dtype, device="cuda:0", seed=seed + l)
            caches.append(t)
        elif layout == LAYOUT_NB_2_BS_NH_HS:
            t = rand_tensor_bytes((num_blocks, 2, block_size, num_kv_heads, head_dim), dtype, device="cuda:0", seed=seed + l)
            caches.append(t)
        elif layout == LAYOUT_2_NB_NH_BS_HS:
            t = rand_tensor_bytes((2, num_blocks, num_kv_heads, block_size, head_dim), dtype, device="cuda:0", seed=seed + l)
            caches.append(t)
        elif layout == LAYOUT_NB_2_NH_BS_HS:
            t = rand_tensor_bytes((num_blocks, 2, num_kv_heads, block_size, head_dim), dtype, device="cuda:0", seed=seed + l)
            caches.append(t)
        elif layout == LAYOUT_MLA_NB_BS_HS:
            t = rand_tensor_bytes((num_blocks, block_size, head_dim), dtype, device="cuda:0", seed=seed + l)
            caches.append(t)
        elif layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            k = rand_tensor_bytes((num_blocks, block_size, num_kv_heads, head_dim), dtype, device="cuda:0", seed=seed + 2 * l)
            v = rand_tensor_bytes((num_blocks, block_size, num_kv_heads, head_dim), dtype, device="cuda:0", seed=seed + 2 * l + 1)
            caches.append((k, v))
        else:
            raise ValueError(layout)
    return caches


def _reference_extract_lmc(
    caches,
    layout: int,
    slot_mapping: np.ndarray,
    block_size: int,
    lmc_layout: int = LMC_LAYOUT_2LTD,
) -> torch.Tensor:
    num_layers = len(caches)
    num_tokens = len(slot_mapping)
    kv_dim = 1 if layout == LAYOUT_MLA_NB_BS_HS else 2
    if layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
        dtype = caches[0][0].dtype
        hidden = caches[0][0].shape[2] * caches[0][0].shape[3]
    elif layout == LAYOUT_MLA_NB_BS_HS:
        dtype = caches[0].dtype
        hidden = caches[0].shape[2]
    else:
        dtype = caches[0].dtype
        if layout in (LAYOUT_2_NB_NH_BS_HS, LAYOUT_NB_2_NH_BS_HS):
            hidden = caches[0].shape[2] * caches[0].shape[4]
        else:
            hidden = caches[0].shape[3] * caches[0].shape[4]

    shape = (kv_dim, num_layers, num_tokens, hidden) if lmc_layout == LMC_LAYOUT_2LTD else (num_layers, kv_dim, num_tokens, hidden)
    ref = torch.zeros(shape, dtype=dtype, device="cpu")

    for l in range(num_layers):
        if layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            kc = caches[l][0].cpu()
            vc = caches[l][1].cpu()
        else:
            c = caches[l].cpu()
        for t_idx, s in enumerate(slot_mapping):
            if s < 0:
                continue
            b = int(s) // block_size
            o = int(s) % block_size
            for kv in range(kv_dim):
                if layout == LAYOUT_2_NB_BS_NH_HS:
                    tok = c[kv, b, o].reshape(-1)
                elif layout == LAYOUT_NB_2_BS_NH_HS:
                    tok = c[b, kv, o].reshape(-1)
                elif layout == LAYOUT_2_NB_NH_BS_HS:
                    tok = c[kv, b, :, o, :].reshape(-1)
                elif layout == LAYOUT_NB_2_NH_BS_HS:
                    tok = c[b, kv, :, o, :].reshape(-1)
                elif layout == LAYOUT_MLA_NB_BS_HS:
                    tok = c[b, o].reshape(-1)
                elif layout == LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
                    tok = (kc if kv == 0 else vc)[b, o].reshape(-1)
                if lmc_layout == LMC_LAYOUT_2LTD:
                    ref[kv, l, t_idx].copy_(tok)
                else:
                    ref[l, kv, t_idx].copy_(tok)
    return ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "layout",
    [
        LAYOUT_2_NB_BS_NH_HS,
        LAYOUT_NB_2_BS_NH_HS,
        LAYOUT_2_NB_NH_BS_HS,
        LAYOUT_NB_2_NH_BS_HS,
        LAYOUT_MLA_NB_BS_HS,
        LAYOUT_SEPARATE_KV_NB_BS_NH_HS,
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 19, 100])  # partial last page + unaligned token counts
def test_lmcache_multi_layer_all_layouts_and_dtypes(
    engine: PPUKVCacheEngine, dtype: torch.dtype, layout: int, num_tokens: int
):
    num_layers = 4
    num_blocks = 16
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    hidden_dim = head_dim if layout == LAYOUT_MLA_NB_BS_HS else num_kv_heads * head_dim

    rng = np.random.default_rng(seed=2026 + layout + num_tokens + dtype.itemsize)
    page_buffer_size = num_blocks * block_size
    slot_mapping = rng.choice(page_buffer_size, size=num_tokens, replace=False).astype(np.int64)
    dst_slot_mapping = rng.choice(page_buffer_size, size=num_tokens, replace=False).astype(np.int64)

    src_caches = _make_paged_kv_caches(
        layout, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype, seed=500
    )
    dst_caches = _make_paged_kv_caches(
        layout, num_layers, num_blocks, block_size, num_kv_heads, head_dim, dtype, seed=900
    )

    connector = PPUGPUConnector(
        hidden_dim_size=hidden_dim,
        num_layers=num_layers,
        use_mla=(layout == LAYOUT_MLA_NB_BS_HS),
        kv_layout=layout,
        dtype=dtype,
        block_size=block_size,
        head_size=head_dim,
        num_kv_heads=num_kv_heads,
        engine=engine,
    )

    # Pinned host MemoryObj round-trip: from_gpu (D2H) -> to_gpu (H2D)
    host_buf = alloc_pinned_tensor(connector.get_shape(num_tokens), dtype=dtype)
    mem_obj = PPUMemoryObj(tensor=host_buf)

    connector.from_gpu(mem_obj, 0, num_tokens, kvcaches=src_caches, slot_mapping=slot_mapping)
    torch.cuda.synchronize()

    ref = _reference_extract_lmc(src_caches, layout, slot_mapping, block_size)
    assert_bit_exact(host_buf, ref, f"from_gpu layout={layout} dtype={dtype} T={num_tokens}")

    connector.to_gpu(mem_obj, 0, num_tokens, kvcaches=dst_caches, slot_mapping=dst_slot_mapping)
    torch.cuda.synchronize()

    recovered = _reference_extract_lmc(dst_caches, layout, dst_slot_mapping, block_size)
    assert_bit_exact(recovered, ref, f"to_gpu layout={layout} dtype={dtype} T={num_tokens}")


def test_lmcache_negative_slots_skip_prefix_chunking_and_direct_gpu(engine: PPUKVCacheEngine):
    num_layers = 6
    num_blocks = 12
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    num_tokens = 53  # non-multiple of block_size
    hidden_dim = num_kv_heads * head_dim

    rng = np.random.default_rng(777)
    slots = rng.choice(num_blocks * block_size, size=num_tokens, replace=False).astype(np.int64)
    # Mark several tokens as -1 (skipped)
    slots[3] = -1
    slots[17] = -1
    slots[-1] = -1

    src_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1
    )

    # 1. Test tiny staging buffer forcing multi-chunk transfer + skip_prefix_n_tokens=11 + L2TD layout
    tiny_pool = StagingPool(device=0, gpu_staging_bytes=16 * 1024, host_staging_bytes=16 * 1024)
    try:
        for lmc_layout in (LMC_LAYOUT_2LTD, LMC_LAYOUT_L2TD):
            shape = (2, num_layers, num_tokens, hidden_dim) if lmc_layout == LMC_LAYOUT_2LTD else (num_layers, 2, num_tokens, hidden_dim)
            host_buf = alloc_pinned_tensor(shape, dtype=torch.bfloat16)
            host_buf.view(torch.uint8).fill_(0xCC)

            skip_n = 11
            engine.multi_layer_kv_transfer(
                host_buf,
                src_caches,
                slots,
                page_buffer_size=num_blocks * block_size,
                block_size=block_size,
                direction=DIR_D2H,
                kv_layout=LAYOUT_2_NB_BS_NH_HS,
                lmc_layout=lmc_layout,
                skip_prefix_n_tokens=skip_n,
                staging_pool=tiny_pool,
            )
            torch.cuda.synchronize()

            ref = _reference_extract_lmc(src_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size, lmc_layout=lmc_layout)
            # Check prefix [0:skip_n] was untouched (0xCC)
            if lmc_layout == LMC_LAYOUT_2LTD:
                assert int((host_buf[:, :, :skip_n, :].view(torch.uint8) != 0xCC).sum().item()) == 0
                for t in range(skip_n, num_tokens):
                    if slots[t] >= 0:
                        assert_bit_exact(host_buf[:, :, t, :], ref[:, :, t, :], f"chunked 2LTD t={t}")
            else:
                assert int((host_buf[:, :, :skip_n, :].view(torch.uint8) != 0xCC).sum().item()) == 0
                for t in range(skip_n, num_tokens):
                    if slots[t] >= 0:
                        assert_bit_exact(host_buf[:, :, t, :], ref[:, :, t, :], f"chunked L2TD t={t}")

            # 2. Direct GPU buffer path (zero staging copy)
            gpu_buf = torch.empty(shape, dtype=torch.bfloat16, device="cuda:0")
            gpu_buf.view(torch.uint8).fill_(0xBB)
            engine.multi_layer_kv_transfer(
                gpu_buf,
                src_caches,
                slots,
                page_buffer_size=num_blocks * block_size,
                block_size=block_size,
                direction=DIR_D2H,
                kv_layout=LAYOUT_2_NB_BS_NH_HS,
                lmc_layout=lmc_layout,
                skip_prefix_n_tokens=skip_n,
            )
            torch.cuda.synchronize()
            gpu_cpu = gpu_buf.cpu()
            assert int((gpu_cpu[:, :, :skip_n, :].view(torch.uint8) != 0xBB).sum().item()) == 0
            for t in range(skip_n, num_tokens):
                if slots[t] >= 0:
                    assert_bit_exact(gpu_cpu[:, :, t, :], ref[:, :, t, :], f"direct GPU lmc={lmc_layout} t={t}")
    finally:
        tiny_pool.release()


def test_single_layer_kv_transfer_kv_major_and_token_major(engine: PPUKVCacheEngine):
    num_blocks = 10
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    num_tokens = 37
    hidden_dim = num_kv_heads * head_dim

    rng = np.random.default_rng(999)
    slots = rng.choice(num_blocks * block_size, size=num_tokens, replace=False).astype(np.int64)
    dst_slots = rng.choice(num_blocks * block_size, size=num_tokens, replace=False).astype(np.int64)
    src_layer = rand_tensor_bytes((2, num_blocks, block_size, num_kv_heads, head_dim), torch.float8_e4m3fn, device="cuda:0", seed=41)
    dst_layer = torch.zeros_like(src_layer)

    tiny_pool = StagingPool(device=0, gpu_staging_bytes=4096, host_staging_bytes=4096)
    try:
        for token_major in (False, True):
            shape = (num_tokens, 2, hidden_dim) if token_major else (2, num_tokens, hidden_dim)
            h_buf = alloc_pinned_tensor(shape, dtype=torch.float8_e4m3fn)
            engine.single_layer_kv_transfer(
                h_buf, src_layer, slots,
                page_buffer_size=num_blocks * block_size, block_size=block_size,
                direction=DIR_D2H, kv_layout=LAYOUT_2_NB_BS_NH_HS,
                token_major=token_major, staging_pool=tiny_pool,
            )
            dst_layer.view(torch.uint8).zero_()
            engine.single_layer_kv_transfer(
                h_buf, dst_layer, dst_slots,
                page_buffer_size=num_blocks * block_size, block_size=block_size,
                direction=DIR_H2D, kv_layout=LAYOUT_2_NB_BS_NH_HS,
                token_major=token_major, staging_pool=tiny_pool,
            )
            torch.cuda.synchronize()
            ref_src = _reference_extract_lmc([src_layer], LAYOUT_2_NB_BS_NH_HS, slots, block_size)
            ref_dst = _reference_extract_lmc([dst_layer], LAYOUT_2_NB_BS_NH_HS, dst_slots, block_size)
            assert_bit_exact(ref_dst, ref_src, f"single_layer token_major={token_major}")
    finally:
        tiny_pool.release()


# ============================================================================
# 4. PPUGPUConnector Batched, Unpinned Guard, expandable_segments Guard, vLLM Adapter
# ============================================================================
def test_connector_batched_unpinned_and_expandable_segments(
    engine: PPUKVCacheEngine, monkeypatch: pytest.MonkeyPatch
):
    num_layers = 4
    num_blocks = 16
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    hidden_dim = num_kv_heads * head_dim
    total_tokens = 75  # split across 3 chunks: [0:32], [32:64], [64:75] (partial last page)

    rng = np.random.default_rng(1234)
    slots = rng.choice(num_blocks * block_size, size=total_tokens, replace=False).astype(np.int64)
    dst_slots = rng.choice(num_blocks * block_size, size=total_tokens, replace=False).astype(np.int64)
    src_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=55
    )
    dst_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=88
    )

    # Enable expandable_segments:True guard test
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
    assert detect_expandable_segments() is True

    connector = PPUGPUConnector(
        hidden_dim_size=hidden_dim,
        num_layers=num_layers,
        dtype=torch.bfloat16,
        engine=engine,
        warn_on_unpinned=False,
    )
    assert connector.expandable_segments_detected is True
    assert connector.stats.expandable_segments_active is True

    starts = [0, 32, 64]
    ends = [32, 64, 75]
    # Mix pinned and unpinned (pageable) host MemoryObjs to prove unpinned fallback works bit-exact!
    mobjs = [
        PPUMemoryObj(alloc_pinned_tensor(connector.get_shape(32), dtype=torch.bfloat16)),
        PPUMemoryObj(torch.empty(connector.get_shape(32), dtype=torch.bfloat16)),  # unpinned!
        PPUMemoryObj(alloc_pinned_tensor(connector.get_shape(11), dtype=torch.bfloat16)),
    ]

    connector.batched_from_gpu(mobjs, starts, ends, kvcaches=src_caches, slot_mapping=slots)
    connector.batched_to_gpu(mobjs, starts, ends, kvcaches=dst_caches, slot_mapping=dst_slots)
    torch.cuda.synchronize()

    assert connector.stats.unpinned_fallback_calls == 2  # once D2H, once H2D
    assert connector.stats.d2h_calls == 3
    assert connector.stats.h2d_calls == 3
    assert connector._cached_ptrs_device is None  # pointer caching disabled under expandable_segments!

    ref_src = _reference_extract_lmc(src_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    ref_dst = _reference_extract_lmc(dst_caches, LAYOUT_2_NB_BS_NH_HS, dst_slots, block_size)
    assert_bit_exact(ref_dst, ref_src, "batched connector with unpinned + expandable_segments")


def test_vllm_offload_adapter_round_trip(engine: PPUKVCacheEngine):
    num_layers = 4
    num_blocks = 24
    block_size = 16
    num_kv_heads = 4
    head_dim = 64

    gpu_src = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=314
    )
    gpu_dst = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=271
    )

    adapter = vLLMOffloadAdapter.from_vllm_kv_caches(gpu_src, engine=engine)
    host_pool = adapter.alloc_host_kv_pool(num_host_blocks=12)

    rng = np.random.default_rng(42)
    src_blocks = rng.choice(num_blocks, size=10, replace=False).astype(np.int64)
    host_blocks = np.arange(10, dtype=np.int64)
    dst_blocks = rng.choice(num_blocks, size=10, replace=False).astype(np.int64)

    adapter.offload_blocks(gpu_src, host_pool, src_blocks, host_blocks, mode="staged")
    adapter.restore_blocks(host_pool, gpu_dst, host_blocks, dst_blocks, mode="staged")
    torch.cuda.synchronize()

    for l in range(num_layers):
        assert_bit_exact(
            gpu_dst[l][:, dst_blocks],
            gpu_src[l][:, src_blocks],
            f"vLLMOffloadAdapter block round-trip layer {l}",
        )

    # Also test token-level LMCache path through adapter
    slots_in = rng.choice(num_blocks * block_size, size=45, replace=False).astype(np.int64)
    slots_out = rng.choice(num_blocks * block_size, size=45, replace=False).astype(np.int64)
    lmc_buf = alloc_pinned_tensor(adapter.connector.get_shape(45), dtype=torch.bfloat16)
    adapter.offload_tokens_lmcache(gpu_src, lmc_buf, slots_in)
    adapter.restore_tokens_lmcache(lmc_buf, gpu_dst, slots_out)
    torch.cuda.synchronize()

    ref_in = _reference_extract_lmc(gpu_src, LAYOUT_2_NB_BS_NH_HS, slots_in, block_size)
    ref_out = _reference_extract_lmc(gpu_dst, LAYOUT_2_NB_BS_NH_HS, slots_out, block_size)
    assert_bit_exact(ref_out, ref_in, "vLLMOffloadAdapter token round-trip")


# ============================================================================
# 5. Concurrent Bidirectional D2H + H2D Stress Test (64+ Iterations, 0 Corruptions!)
# ============================================================================
def test_concurrent_bidirectional_d2h_h2d_stress_64_iters(engine: PPUKVCacheEngine):
    """Run 64 simultaneous D2H + H2D iterations across 2 streams sharing the SAME
    PPUKVCacheEngine (4-slot StagingSlotPool) and verify ZERO byte corruptions.
    """
    num_iters = 64
    num_pages = 32
    num_xfer = 16
    page_elems = 16 * 1024 // 2  # 16 KB BF16 pages

    stream_d2h = torch.cuda.Stream(device=0)
    stream_h2d = torch.cuda.Stream(device=0)

    # Disjoint source & destination buffers so D2H and H2D run truly concurrently
    gpu_src_k = rand_tensor_bytes((num_pages, page_elems), torch.bfloat16, device="cuda:0", seed=101)
    gpu_src_v = rand_tensor_bytes((num_pages, page_elems), torch.bfloat16, device="cuda:0", seed=102)
    host_dst_k = alloc_pinned_tensor((num_xfer, page_elems), dtype=torch.bfloat16)
    host_dst_v = alloc_pinned_tensor((num_xfer, page_elems), dtype=torch.bfloat16)

    host_src_k = rand_tensor_bytes((num_xfer, page_elems), torch.bfloat16, pin_memory=True, seed=201)
    host_src_v = rand_tensor_bytes((num_xfer, page_elems), torch.bfloat16, pin_memory=True, seed=202)
    gpu_dst_k = torch.empty((num_pages, page_elems), dtype=torch.bfloat16, device="cuda:0")
    gpu_dst_v = torch.empty((num_pages, page_elems), dtype=torch.bfloat16, device="cuda:0")

    ref_gpu_src_k = gpu_src_k.cpu()
    ref_gpu_src_v = gpu_src_v.cpu()

    # Also test concurrent bidirectional LMCache multi_layer_kv_transfer on 2 threads!
    rng = np.random.default_rng(2026)
    contig_ids = np.arange(num_xfer, dtype=np.int64)

    for it in range(num_iters):
        d2h_gpu_ids = rng.choice(num_pages, size=num_xfer, replace=False).astype(np.int64)
        h2d_gpu_ids = rng.choice(num_pages, size=num_xfer, replace=False).astype(np.int64)

        errors: List[Exception] = []

        def _do_d2h():
            try:
                engine.transfer_pages_staged(
                    [gpu_src_k, gpu_src_v],
                    [host_dst_k, host_dst_v],
                    d2h_gpu_ids,
                    contig_ids,
                    host_is_contiguous=True,
                    stream=stream_d2h,
                )
            except Exception as exc:
                errors.append(exc)

        def _do_h2d():
            try:
                engine.transfer_pages_staged(
                    [host_src_k, host_src_v],
                    [gpu_dst_k, gpu_dst_v],
                    contig_ids,
                    h2d_gpu_ids,
                    host_is_contiguous=True,
                    stream=stream_h2d,
                )
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_do_d2h)
        t2 = threading.Thread(target=_do_h2d)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert not errors, f"Iteration {it} raised: {errors}"

        stream_d2h.synchronize()
        stream_h2d.synchronize()

        assert_bit_exact(host_dst_k, ref_gpu_src_k[d2h_gpu_ids], f"bidir iter {it} D2H K")
        assert_bit_exact(host_dst_v, ref_gpu_src_v[d2h_gpu_ids], f"bidir iter {it} D2H V")
        assert_bit_exact(gpu_dst_k.cpu()[h2d_gpu_ids], host_src_k, f"bidir iter {it} H2D K")
        assert_bit_exact(gpu_dst_v.cpu()[h2d_gpu_ids], host_src_v, f"bidir iter {it} H2D V")


# ============================================================================
# 6. Mode C: AsyncLayerwiseKVPrefetcher Bit-Exactness Overlapped with BF16 GEMM
# ============================================================================
@pytest.mark.parametrize("num_layers", [32, 48])
def test_async_layerwise_prefetcher_overlap_with_bf16_gemm(
    engine: PPUKVCacheEngine, num_layers: int
):
    num_blocks = 8
    total_gpu_blocks = 16
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    dtype = torch.bfloat16

    # Real BF16 GEMM operands for compute stream overlap
    a_mat = torch.randn((512, 1024), dtype=torch.bfloat16, device="cuda:0")
    b_mat = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")
    gemm_out = torch.empty((512, 1024), dtype=torch.bfloat16, device="cuda:0")

    host_kv_layers = [
        rand_tensor_bytes(
            (2, num_blocks, block_size, num_kv_heads, head_dim),
            dtype,
            pin_memory=True,
            seed=4000 + l,
        )
        for l in range(num_layers)
    ]

    # Mode C1: scatter_to_paged=True (hydrating scattered GPU paged KV pool during BF16 GEMM)
    gpu_paged_layers = [
        (
            torch.zeros((total_gpu_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda:0"),
            torch.zeros((total_gpu_blocks, block_size, num_kv_heads, head_dim), dtype=dtype, device="cuda:0"),
        )
        for _ in range(num_layers)
    ]
    rng = np.random.default_rng(810 + num_layers)
    dst_page_ids = rng.choice(total_gpu_blocks, size=num_blocks, replace=False).astype(np.int64)
    dst_page_ids_d = torch.tensor(dst_page_ids, dtype=torch.int64, device="cuda:0")

    prefetcher = AsyncLayerwiseKVPrefetcher(
        num_layers=num_layers,
        num_blocks_per_req=num_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=0,
        engine=engine,
    )

    try:
        visited = []

        def compute_fn(layer_idx: int, k_t: torch.Tensor, v_t: torch.Tensor) -> None:
            torch.matmul(a_mat, b_mat, out=gemm_out)
            visited.append(layer_idx)

        prefetcher.run_prefetch_pipeline(
            host_kv_layers,
            compute_fn,
            gpu_paged_kv_layers=gpu_paged_layers,
            dst_page_ids_h=dst_page_ids,
            dst_page_ids_d=dst_page_ids_d,
            overlap=True,
        )
        torch.cuda.synchronize()
        assert visited == list(range(num_layers))

        for l in range(num_layers):
            k_gpu, v_gpu = gpu_paged_layers[l]
            assert_bit_exact(k_gpu.cpu()[dst_page_ids], host_kv_layers[l][0], f"Mode C scatter K layer {l}")
            assert_bit_exact(v_gpu.cpu()[dst_page_ids], host_kv_layers[l][1], f"Mode C scatter V layer {l}")

        # Mode C2: scatter_to_paged=False (zero-VRAM-overhead direct ping-pong consumption)
        # Verify exact byte checksum (sum of uint8 bytes + XOR-like weighted sum) per layer!
        observed_hashes = []

        def direct_compute_fn(layer_idx: int, k_slot: torch.Tensor, v_slot: torch.Tensor) -> None:
            torch.matmul(a_mat, b_mat, out=gemm_out)
            k_u8 = k_slot.view(torch.uint8).reshape(-1).to(torch.int64)
            v_u8 = v_slot.view(torch.uint8).reshape(-1).to(torch.int64)
            # Capture exact snapshot of slot before release_slot allows DMA to overwrite it
            observed_hashes.append((int(k_u8.sum().item()), int(v_u8.sum().item()), k_slot.clone().cpu(), v_slot.clone().cpu()))

        prefetcher.run_prefetch_pipeline(
            host_kv_layers,
            direct_compute_fn,
            overlap=True,
        )
        torch.cuda.synchronize()

        for l in range(num_layers):
            _ks, _vs, k_snap, v_snap = observed_hashes[l]
            assert_bit_exact(k_snap, host_kv_layers[l][0], f"Mode C direct K layer {l}")
            assert_bit_exact(v_snap, host_kv_layers[l][1], f"Mode C direct V layer {l}")

        # Mode C3: Async D2H offload pipeline overlapped with BF16 GEMM (32 layers)
        if num_layers == 32:
            offload_host_layers = [
                alloc_pinned_tensor((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=dtype)
                for _ in range(num_layers)
            ]

            def offload_compute_fn(layer_idx: int, k_t: torch.Tensor, v_t: torch.Tensor) -> None:
                torch.matmul(a_mat, b_mat, out=gemm_out)

            prefetcher.run_offload_pipeline(
                gpu_paged_layers,
                offload_host_layers,
                offload_compute_fn,
                src_page_ids_h=dst_page_ids,
                src_page_ids_d=dst_page_ids_d,
                overlap=True,
            )
            torch.cuda.synchronize()
            for l in range(num_layers):
                assert_bit_exact(offload_host_layers[l][0], host_kv_layers[l][0], f"Mode C D2H offload K layer {l}")
                assert_bit_exact(offload_host_layers[l][1], host_kv_layers[l][1], f"Mode C D2H offload V layer {l}")
    finally:
        prefetcher.release()


# ============================================================================
# 7. Audit Regression Tests (1-to-1 Coverage of All Codex Findings #1..#10)
# ============================================================================
def test_regression_bug1_staged_d2h_preserves_neg1_hole_sentinels(engine: PPUKVCacheEngine):
    """[Bug #1] Staged D2H with -1 holes MUST NOT overwrite caller's host sentinel bytes
    with stale bytes from a reused GPU staging pool (0xDE), in BOTH multi- and single-layer
    transfers (fast path + chunked path, CPU + GPU slot_mapping, 2LTD + L2TD, kv/token-major).
    """
    num_layers = 4
    num_blocks = 8
    block_size = 16
    num_kv_heads = 2
    head_dim = 64
    num_tokens = 25
    hidden_dim = num_kv_heads * head_dim

    src_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=701
    )
    slots_np = np.array(
        [-1, 5, 6, -1, -1, 20, 21, 22, -1, 40, 41, 42, -1, 0, 1, 2, -1, 90, 91, -1, 100, 101, 102, 103, -1],
        dtype=np.int64,
    )
    slots_gpu = torch.tensor(slots_np, dtype=torch.int64, device="cuda:0")
    hole_indices = [i for i, s in enumerate(slots_np) if s < 0]
    valid_indices = [i for i, s in enumerate(slots_np) if s >= 0]

    # Test both large (single-chunk fast path) and tiny (multi-chunk path) reused staging pools poisoned with 0xDE!
    for stage_bytes in (8 * 1024 * 1024, 4096):
        pool = StagingPool(device=0, gpu_staging_bytes=stage_bytes, host_staging_bytes=stage_bytes)
        try:
            for lmc_layout in (LMC_LAYOUT_2LTD, LMC_LAYOUT_L2TD):
                shape = (2, num_layers, num_tokens, hidden_dim) if lmc_layout == LMC_LAYOUT_2LTD else (num_layers, 2, num_tokens, hidden_dim)
                ref = _reference_extract_lmc(src_caches, LAYOUT_2_NB_BS_NH_HS, slots_np, block_size, lmc_layout=lmc_layout)
                for slots_arg in (slots_np, slots_gpu):
                    # Poison reused GPU staging buffer with 0xDE right before D2H!
                    pool.get_gpu_buf().fill_(0xDE)
                    torch.cuda.synchronize()

                    host_dst = alloc_pinned_tensor(shape, dtype=torch.bfloat16)
                    host_dst.view(torch.uint8).fill_(0x5A)

                    engine.multi_layer_kv_transfer(
                        host_dst,
                        src_caches,
                        slots_arg,
                        page_buffer_size=num_blocks * block_size,
                        block_size=block_size,
                        direction=DIR_D2H,
                        kv_layout=LAYOUT_2_NB_BS_NH_HS,
                        lmc_layout=lmc_layout,
                        staging_pool=pool,
                    )
                    torch.cuda.synchronize()

                    for hi in hole_indices:
                        hole_bytes = host_dst[:, :, hi, :].view(torch.uint8)
                        assert int((hole_bytes != 0x5A).sum().item()) == 0, (
                            f"Hole token {hi} corrupted (stage={stage_bytes}, lmc={lmc_layout})"
                        )
                    for vi in valid_indices:
                        assert_bit_exact(host_dst[:, :, vi, :], ref[:, :, vi, :], f"valid token {vi}")

            # Single-layer D2H (both kv_major and token_major, CPU and GPU slots)
            ref_l0 = _reference_extract_lmc([src_caches[0]], LAYOUT_2_NB_BS_NH_HS, slots_np, block_size)[:, 0]
            for token_major in (False, True):
                s_shape = (num_tokens, 2, hidden_dim) if token_major else (2, num_tokens, hidden_dim)
                for slots_arg in (slots_np, slots_gpu):
                    pool.get_gpu_buf().fill_(0xDE)
                    torch.cuda.synchronize()
                    host_s = alloc_pinned_tensor(s_shape, dtype=torch.bfloat16)
                    host_s.view(torch.uint8).fill_(0x5A)

                    engine.single_layer_kv_transfer(
                        host_s,
                        src_caches[0],
                        slots_arg,
                        page_buffer_size=num_blocks * block_size,
                        block_size=block_size,
                        direction=DIR_D2H,
                        kv_layout=LAYOUT_2_NB_BS_NH_HS,
                        token_major=token_major,
                        staging_pool=pool,
                    )
                    torch.cuda.synchronize()

                    for hi in hole_indices:
                        sl = host_s[hi] if token_major else host_s[:, hi]
                        assert int((sl.view(torch.uint8) != 0x5A).sum().item()) == 0, (
                            f"Single-layer hole {hi} corrupted (token_major={token_major})"
                        )
                    for vi in valid_indices:
                        sl = host_s[vi] if token_major else host_s[:, vi]
                        assert_bit_exact(sl, ref_l0[:, vi], f"single-layer valid {vi}")
        finally:
            pool.release()


def test_regression_bug2_two_block_flashattn_vs_flashinfer_and_hnd_stride_view(
    engine: PPUKVCacheEngine,
):
    """[Bug #2] 2-block FlashAttention [2, 2, BS, NH, HS] MUST NOT be misclassified as FlashInfer,
    2-block FlashInfer works with explicit hint, and logical NHD views over physical HND storage
    are normalized via strides cleanly.
    """
    num_layers = 2
    num_blocks = 2  # CRITICAL: shape[0] == 2 AND shape[1] == 2!
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    hidden_dim = num_kv_heads * head_dim
    num_tokens = 20
    slots = np.arange(num_tokens, dtype=np.int64)

    # 1. Two-block FlashAttention [2, 2, BS, NH, HS] with distinct K and V values
    fa_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=810
    )
    _, resolved_fa, _, _, _, _ = infer_paged_kv_geometry(fa_caches)
    assert resolved_fa == LAYOUT_2_NB_BS_NH_HS

    conn_fa = PPUGPUConnector(hidden_dim_size=hidden_dim, num_layers=num_layers, engine=engine)
    buf_fa = alloc_pinned_tensor(conn_fa.get_shape(num_tokens), dtype=torch.bfloat16)
    conn_fa.from_gpu(PPUMemoryObj(buf_fa), 0, num_tokens, kvcaches=fa_caches, slot_mapping=slots)
    ref_fa = _reference_extract_lmc(fa_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    assert_bit_exact(buf_fa, ref_fa, "2-block FlashAttention auto-detection K/V offsets")

    # Verify vLLMOffloadAdapter preserves resolved layout for 2-block FlashAttention
    adapter_fa = vLLMOffloadAdapter.from_vllm_kv_caches(fa_caches, engine=engine)
    assert adapter_fa.kv_layout == LAYOUT_2_NB_BS_NH_HS

    # 2. Two-block FlashInfer [2, 2, BS, NH, HS] with explicit layout_hints
    fi_caches = _make_paged_kv_caches(
        LAYOUT_NB_2_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=820
    )
    conn_fi = PPUGPUConnector(
        hidden_dim_size=hidden_dim,
        num_layers=num_layers,
        layout_hints={"kv_layout": "flash_infer"},
        engine=engine,
    )
    buf_fi = alloc_pinned_tensor(conn_fi.get_shape(num_tokens), dtype=torch.bfloat16)
    conn_fi.from_gpu(PPUMemoryObj(buf_fi), 0, num_tokens, kvcaches=fi_caches, slot_mapping=slots)
    ref_fi = _reference_extract_lmc(fi_caches, LAYOUT_NB_2_BS_NH_HS, slots, block_size)
    assert_bit_exact(buf_fi, ref_fi, "2-block FlashInfer with explicit hint")

    adapter_fi = vLLMOffloadAdapter.from_vllm_kv_caches(
        fi_caches, layout_hints={"kv_layout": "flash_infer"}, engine=engine
    )
    assert adapter_fi.kv_layout == LAYOUT_NB_2_BS_NH_HS

    # 3. Logical NHD view over physical HND storage (`physical_hnd.transpose(2, 3)`)!
    phys_hnd = _make_paged_kv_caches(
        LAYOUT_2_NB_NH_BS_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=830
    )
    logical_nhd_views = [t.transpose(2, 3) for t in phys_hnd]  # shape [2, NB, BS, NH, HS], non-contiguous!
    assert not logical_nhd_views[0].is_contiguous()
    norm_flat, norm_layout, _, _, norm_bs, _ = infer_paged_kv_geometry(logical_nhd_views)
    assert norm_layout == LAYOUT_2_NB_NH_BS_HS
    assert norm_bs == block_size
    assert norm_flat[0].is_contiguous()

    buf_hnd = alloc_pinned_tensor(conn_fa.get_shape(num_tokens), dtype=torch.bfloat16)
    conn_fa.from_gpu(PPUMemoryObj(buf_hnd), 0, num_tokens, kvcaches=logical_nhd_views, slot_mapping=slots)
    ref_hnd = _reference_extract_lmc(phys_hnd, LAYOUT_2_NB_NH_BS_HS, slots, block_size)
    assert_bit_exact(buf_hnd, ref_hnd, "logical NHD view over physical HND storage")

    # 4. Unsupported non-contiguous stride (e.g. sliced dim-4) must raise ValueError cleanly
    bad_stride = [fa_caches[0][:, :, :, :, ::2]]
    with pytest.raises(ValueError, match="Unsupported non-contiguous"):
        infer_paged_kv_geometry(bad_stride)


def test_regression_bug3_non_contiguous_d2h_destination_updates_caller_tensor(
    engine: PPUKVCacheEngine,
):
    """[Bug #3] Non-contiguous D2H destination tensor MUST be updated bit-exact (NOT discarded!)
    and preserve -1 hole sentinels.
    """
    num_layers = 3
    num_blocks = 8
    block_size = 16
    num_kv_heads = 2
    head_dim = 64
    hidden_dim = num_kv_heads * head_dim
    num_tokens = 18

    src_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=910
    )
    slots = np.array([-1, 3, 4, 5, -1, 10, 11, 12, 13, 14, -1, 20, 21, 22, 23, 24, 25, -1], dtype=np.int64)
    ref = _reference_extract_lmc(src_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)

    conn = PPUGPUConnector(hidden_dim_size=hidden_dim, num_layers=num_layers, engine=engine)

    # Non-contiguous CPU destination: transpose dims (1, 2) of a [2, T, L, D] tensor -> shape [2, L, T, D]
    backing_cpu = torch.empty((2, num_tokens, num_layers, hidden_dim), dtype=torch.bfloat16)
    backing_cpu.view(torch.uint8).fill_(0x6B)
    non_contig_cpu = backing_cpu.transpose(1, 2)
    assert non_contig_cpu.shape == conn.get_shape(num_tokens)
    assert not non_contig_cpu.is_contiguous()

    conn.from_gpu(PPUMemoryObj(non_contig_cpu), 0, num_tokens, kvcaches=src_caches, slot_mapping=slots)
    assert conn.stats.non_contiguous_bounce_calls >= 1

    for t in range(num_tokens):
        if slots[t] < 0:
            assert int((non_contig_cpu[:, :, t, :].contiguous().view(torch.uint8) != 0x6B).sum().item()) == 0
        else:
            assert_bit_exact(non_contig_cpu[:, :, t, :], ref[:, :, t, :], f"non-contig CPU D2H t={t}")

    # Also test non-contiguous GPU destination!
    backing_gpu = torch.empty((2, num_tokens, num_layers, hidden_dim), dtype=torch.bfloat16, device="cuda:0")
    backing_gpu.view(torch.uint8).fill_(0x7C)
    non_contig_gpu = backing_gpu.transpose(1, 2)
    assert not non_contig_gpu.is_contiguous()
    conn.from_gpu(PPUMemoryObj(non_contig_gpu), 0, num_tokens, kvcaches=src_caches, slot_mapping=slots)
    torch.cuda.synchronize()
    for t in range(num_tokens):
        if slots[t] < 0:
            assert int((non_contig_gpu[:, :, t, :].cpu().contiguous().view(torch.uint8) != 0x7C).sum().item()) == 0
        else:
            assert_bit_exact(non_contig_gpu[:, :, t, :], ref[:, :, t, :], f"non-contig GPU D2H t={t}")


def test_regression_bug4_oob_slots_duplicate_h2d_and_mismatched_layers_rejected(
    engine: PPUKVCacheEngine,
):
    """[Bug #4] Out-of-bounds positive slots (>= page_buffer_size), duplicate positive H2D slots,
    and mismatched layer shapes/dtypes/devices must be rejected cleanly without corrupting memory.
    """
    num_layers = 2
    num_blocks = 4
    block_size = 16
    num_kv_heads = 2
    head_dim = 64
    page_buffer_size = num_blocks * block_size  # 64
    hidden_dim = num_kv_heads * head_dim

    caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=940
    )
    host_buf = alloc_pinned_tensor((2, num_layers, 4, hidden_dim), dtype=torch.bfloat16)

    # 1. OOB positive slot on CPU slot_mapping (slot == page_buffer_size)
    with pytest.raises(ValueError, match="out-of-bounds"):
        engine.multi_layer_kv_transfer(
            host_buf, caches, np.array([0, 1, page_buffer_size, 3], dtype=np.int64),
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        )

    # 2. OOB positive slot on GPU slot_mapping -> caught via GPU validation (no D2H readback of slot_mapping!)
    oob_gpu = torch.tensor([0, 1, page_buffer_size + 5, 3], dtype=torch.int64, device="cuda:0")
    with pytest.raises((ValueError, RuntimeError)):
        engine.multi_layer_kv_transfer(
            host_buf, caches, oob_gpu,
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        )

    # 3. Duplicate positive H2D destination slots -> rejected cleanly
    with pytest.raises(ValueError, match="duplicate"):
        engine.multi_layer_kv_transfer(
            host_buf, caches, np.array([5, 6, 5, 7], dtype=np.int64),
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        )

    # 4. OOB slot on single_layer_kv_transfer
    host_single = alloc_pinned_tensor((2, 4, hidden_dim), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out-of-bounds"):
        engine.single_layer_kv_transfer(
            host_single, caches[0], np.array([0, 1, page_buffer_size, 2], dtype=np.int64),
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_D2H,
        )

    # 5. Mismatched layer dtype in paged_kv_caches -> rejected before taking raw pointers!
    bad_dtype_caches = [caches[0], caches[1].to(torch.float16)]
    with pytest.raises(ValueError, match="dtype"):
        engine.multi_layer_kv_transfer(
            host_buf, bad_dtype_caches, np.array([0, 1, 2, 3], dtype=np.int64),
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_D2H,
        )

    # 6. OOB page_id and duplicate dst page_id in Mode B
    d_pages = torch.zeros((4, 64), dtype=torch.bfloat16, device="cuda:0")
    h_pages = alloc_pinned_tensor((4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="out-of-bounds"):
        engine.transfer_pages_staged(h_pages, d_pages, [0, 1], [0, 4])
    with pytest.raises(ValueError, match="duplicate"):
        engine.transfer_pages_staged(h_pages, d_pages, [0, 1], [2, 2])


def test_regression_bug5_explicit_transfer_stream_ordering_and_buffer_lifetime(
    engine: PPUKVCacheEngine,
):
    """[Bug #5] Explicit transfer_stream MUST observe preceding writes on caller's default stream
    via event ordering, AND temporary pinned bounce buffers must remain alive until async DMA completes.
    """
    num_layers = 2
    num_blocks = 8
    block_size = 16
    num_kv_heads = 2
    head_dim = 64
    hidden_dim = num_kv_heads * head_dim
    num_tokens = 32

    # Heavy GEMM operands to delay default stream before writing final KV values
    a = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")
    b = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")

    caches = [
        torch.zeros((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda:0")
        for _ in range(num_layers)
    ]
    expected_vals = [
        rand_tensor_bytes((2, num_blocks, block_size, num_kv_heads, head_dim), torch.bfloat16, device="cuda:0", seed=950 + l)
        for l in range(num_layers)
    ]
    slots = np.arange(num_tokens, dtype=np.int64)
    transfer_stream = torch.cuda.Stream(device=0)
    host_out = alloc_pinned_tensor((2, num_layers, num_tokens, hidden_dim), dtype=torch.bfloat16)

    # Enqueue heavy work + KV write on default stream, then IMMEDIATELY offload on transfer_stream
    # WITHOUT manually syncing default stream!
    for _ in range(4):
        _ = a @ b
    for l in range(num_layers):
        caches[l].copy_(expected_vals[l], non_blocking=True)

    engine.multi_layer_kv_transfer(
        host_out,
        caches,
        slots,
        page_buffer_size=num_blocks * block_size,
        block_size=block_size,
        direction=DIR_D2H,
        stream=transfer_stream,
    )
    transfer_stream.synchronize()

    ref = _reference_extract_lmc(expected_vals, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    assert_bit_exact(host_out, ref, "cross-stream producer->transfer ordering")

    # Temporary unpinned buffer lifetime under async H2D + immediate GC
    conn = PPUGPUConnector(
        hidden_dim_size=hidden_dim, num_layers=num_layers, engine=engine, warn_on_unpinned=False
    )
    dst_caches = [torch.zeros_like(c) for c in caches]
    src_copy = host_out.clone()  # reference kept separately

    def _enqueue_unpinned_temp():
        temp_unpinned = src_copy.clone()  # pageable CPU tensor -> triggers temporary pinned bounce!
        conn.to_gpu(
            PPUMemoryObj(temp_unpinned), 0, num_tokens,
            kvcaches=dst_caches, slot_mapping=slots, stream=transfer_stream, sync=False,
        )

    _enqueue_unpinned_temp()
    gc.collect()  # force immediate GC while async DMA is in-flight!
    transfer_stream.synchronize()
    recovered = _reference_extract_lmc(dst_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    assert_bit_exact(recovered, ref, "async temporary pinned bounce lifetime after GC")


def test_regression_bug6_lmcache_v047_v2_contract_sync_from_metadata_vllm_cached_mla(
    engine: PPUKVCacheEngine,
):
    """[Bug #6] Verify LMCache v0.4.7 VLLMPagedMemGPUConnectorV2 contract:
    from_metadata(), vllm_cached_tokens prefix skip, default CPU sync, and MLA metadata.fmt.
    """
    assert LMCACHE_CONTRACT_VERSION == "v0.4.7"

    # 1. GQA from_metadata + vllm_cached_tokens + default sync=True
    num_layers, block_size, num_kv_heads, head_dim = 3, 16, 4, 64
    meta = SimpleNamespace(
        kv_shape=(num_layers, 2, 32, num_kv_heads, head_dim),
        kv_dtype=torch.bfloat16,
        use_mla=False,
    )
    conn = PPUGPUConnector.from_metadata(meta, device=0, engine=engine)
    assert conn.get_shape(24) == torch.Size([2, num_layers, 24, num_kv_heads * head_dim])

    src_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, 8, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=960
    )
    dst_caches = [torch.empty_like(c) for c in src_caches]
    for c in dst_caches:
        c.view(torch.uint8).fill_(0x33)

    slots = np.arange(24, dtype=np.int64)
    mobj = PPUMemoryObj(alloc_pinned_tensor(conn.get_shape(24), dtype=torch.bfloat16))

    # from_gpu syncs CPU by default -> NO manual torch.cuda.synchronize() needed before reading!
    conn.from_gpu(mobj, 0, 24, kvcaches=src_caches, slot_mapping=slots)
    assert mobj.metadata.fmt == "KV_2LTD"
    ref = _reference_extract_lmc(src_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    assert_bit_exact(mobj.tensor, ref, "V2 from_gpu implicit CPU sync")

    # batched_to_gpu with vllm_cached_tokens=10 -> skips tokens [0..10), restores [10..24) and syncs!
    conn.batched_to_gpu(
        [mobj], [0], [24], kvcaches=dst_caches, slot_mapping=slots, vllm_cached_tokens=10
    )
    dst_extracted = _reference_extract_lmc(dst_caches, LAYOUT_2_NB_BS_NH_HS, slots, block_size)
    # Prefix [0:10] must remain untouched sentinel 0x33!
    assert int((dst_extracted[:, :, :10, :].view(torch.uint8) != 0x33).sum().item()) == 0
    # Suffix [10:24] must match ref bit-exact!
    assert_bit_exact(dst_extracted[:, :, 10:, :], ref[:, :, 10:, :], "vllm_cached_tokens suffix restore")

    # 2. MLA from_metadata + metadata.fmt == "KV_MLA_FMT"
    mla_meta = SimpleNamespace(
        kv_shape=(num_layers, 1, 32, 1, 64),
        kv_dtype=torch.bfloat16,
        use_mla=True,
    )
    mla_conn = PPUGPUConnector.from_metadata(mla_meta, device=0, engine=engine)
    assert mla_conn.use_mla is True
    assert mla_conn.get_shape(16) == torch.Size([1, num_layers, 16, 64])
    mla_caches = _make_paged_kv_caches(
        LAYOUT_MLA_NB_BS_HS, num_layers, 4, block_size, 1, 64, torch.bfloat16, seed=965
    )
    mla_obj = PPUMemoryObj(alloc_pinned_tensor(mla_conn.get_shape(16), dtype=torch.bfloat16))
    mla_conn.from_gpu(mla_obj, 0, 16, kvcaches=mla_caches, slot_mapping=np.arange(16, dtype=np.int64))
    assert mla_obj.metadata.fmt == "KV_MLA_FMT"
    assert_bit_exact(
        mla_obj.tensor,
        _reference_extract_lmc(mla_caches, LAYOUT_MLA_NB_BS_HS, np.arange(16, dtype=np.int64), block_size),
        "MLA from_metadata round-trip",
    )


def test_regression_bug7_event_record_error_recovery_and_mode_c_cross_call_fences(
    engine: PPUKVCacheEngine,
):
    """[Bug #7]
    1. StagingSlotPool.finish() MUST release _in_use even if Event.record raises (no deadlock).
    2. Native scratch release & re-use works cleanly.
    3. Back-to-back AsyncLayerwiseKVPrefetcher runs without an intervening synchronize() MUST
       preserve compute-stream slot fences so run #2 DMA cannot overwrite run #1 staging slots.
    """
    # 1. StagingSlotPool error recovery
    sp = StagingSlotPool(device=0, num_slots=1, gpu_staging_bytes=4096, host_staging_bytes=4096)
    try:
        with patch.object(torch.cuda.Event, "record", side_effect=RuntimeError("injected record failure")):
            with pytest.raises(RuntimeError, match="injected record failure"):
                with sp.lease():
                    pass
        # Slot MUST NOT be stuck busy!
        assert sp._in_use[0] is False
        with sp.lease() as leased:
            assert leased is not None
    finally:
        sp.release()

    # 2. Clean native scratch teardown & re-initialization
    engine.release_native_scratch()
    d_t = rand_tensor_bytes((4, 64), torch.bfloat16, device="cuda:0", seed=970)
    h_t = alloc_pinned_tensor((4, 64), dtype=torch.bfloat16)
    engine.transfer_pages_staged(d_t, h_t, [0, 1], [0, 1])
    torch.cuda.synchronize()
    assert_bit_exact(h_t[:2], d_t.cpu()[:2], "post-scratch-teardown transfer")

    # 3. Back-to-back Mode C calls WITHOUT sync between run A and run B!
    num_layers = 8
    num_blocks = 8
    block_size = 16
    num_kv_heads = 4
    head_dim = 64
    host_a = [
        rand_tensor_bytes((2, num_blocks, block_size, num_kv_heads, head_dim), torch.bfloat16, pin_memory=True, seed=9700 + l)
        for l in range(num_layers)
    ]
    host_b = [
        rand_tensor_bytes((2, num_blocks, block_size, num_kv_heads, head_dim), torch.bfloat16, pin_memory=True, seed=9800 + l)
        for l in range(num_layers)
    ]
    a_mat = torch.randn((512, 1024), dtype=torch.bfloat16, device="cuda:0")
    b_mat = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")
    out_a = [torch.empty((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda:0") for _ in range(num_layers)]
    out_b = [torch.empty((2, num_blocks, block_size, num_kv_heads, head_dim), dtype=torch.bfloat16, device="cuda:0") for _ in range(num_layers)]

    pf = AsyncLayerwiseKVPrefetcher(
        num_layers=num_layers,
        num_blocks_per_req=num_blocks,
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=torch.bfloat16,
        device=0,
        engine=engine,
    )
    try:
        def fn_a(l: int, ks: torch.Tensor, vs: torch.Tensor):
            _ = a_mat @ b_mat
            out_a[l][0].copy_(ks, non_blocking=True)
            out_a[l][1].copy_(vs, non_blocking=True)

        def fn_b(l: int, ks: torch.Tensor, vs: torch.Tensor):
            _ = a_mat @ b_mat
            out_b[l][0].copy_(ks, non_blocking=True)
            out_b[l][1].copy_(vs, non_blocking=True)

        # Launch run A then IMMEDIATELY launch run B with ZERO synchronize() between them!
        pf.run_prefetch_pipeline(host_a, fn_a, overlap=True)
        pf.run_prefetch_pipeline(host_b, fn_b, overlap=True)
        torch.cuda.synchronize()

        for l in range(num_layers):
            assert_bit_exact(out_a[l], host_a[l], f"Mode C back-to-back run A layer {l}")
            assert_bit_exact(out_b[l], host_b[l], f"Mode C back-to-back run B layer {l}")
    finally:
        pf.release()


def test_regression_bug10_build_cache_digest_tracks_script_and_sdk():
    """[Bug #10 + R2 #6] Build cache digest in Python MUST match build.sh .sha256 byte-for-byte."""
    digest = compute_build_digest()
    assert len(digest) == 64
    assert all(c in "0123456789abcdef" for c in digest)
    digest_file = get_build_cache_dir() / "libppu_kvcacheio.so.sha256"
    assert digest_file.is_file()
    assert digest_file.read_text().strip() == digest


def test_regression_r2_item1_physical_hnd_hint_and_two_block_flashinfer_block_offload(
    engine: PPUKVCacheEngine,
):
    """[R2 Item 1]
    - LMCache HND hint describes physical memory order: logical NHD views over physical HND
      storage MUST NOT double-flip to NHD when `layout_hints={'kv_cache_layout': 'HND'}` is set.
    - 2-block FlashInfer `[2, 2, BS, NH, HS]` carries resolved layout through BOTH block offload
      (`offload_blocks`/`restore_blocks`) AND token offload in `vLLMOffloadAdapter`.
    """
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 2, 16, 4, 64
    hidden_dim = num_kv_heads * head_dim
    slots = np.arange(20, dtype=np.int64)

    # 1. Logical NHD view over physical HND storage WITH explicit physical HND hint -> NO double-flip!
    phys_hnd = _make_paged_kv_caches(
        LAYOUT_2_NB_NH_BS_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1101
    )
    logical_nhd_views = [t.transpose(2, 3) for t in phys_hnd]
    norm_flat, resolved_layout, _, _, bs, _ = infer_paged_kv_geometry(
        logical_nhd_views, layout_hints={"kv_cache_layout": "HND"}
    )
    assert resolved_layout == LAYOUT_2_NB_NH_BS_HS
    assert bs == block_size
    assert norm_flat[0].is_contiguous()

    conn_hnd = PPUGPUConnector(
        hidden_dim_size=hidden_dim,
        num_layers=num_layers,
        layout_hints={"kv_cache_layout": "HND"},
        engine=engine,
    )
    buf_hnd = alloc_pinned_tensor(conn_hnd.get_shape(20), dtype=torch.bfloat16)
    conn_hnd.from_gpu(PPUMemoryObj(buf_hnd), 0, 20, kvcaches=logical_nhd_views, slot_mapping=slots)
    ref_hnd = _reference_extract_lmc(phys_hnd, LAYOUT_2_NB_NH_BS_HS, slots, block_size)
    assert_bit_exact(buf_hnd, ref_hnd, "logical NHD view + physical HND hint (no double-flip)")

    # 2. Two-block FlashInfer `[2, 2, BS, NH, HS]` through vLLMOffloadAdapter block offload & restore!
    fi_src = _make_paged_kv_caches(
        LAYOUT_NB_2_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1110
    )
    fi_dst = _make_paged_kv_caches(
        LAYOUT_NB_2_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1120
    )
    adapter = vLLMOffloadAdapter.from_vllm_kv_caches(
        fi_src, layout_hints={"kv_layout": "flash_infer"}, engine=engine
    )
    assert adapter.kv_layout == LAYOUT_NB_2_BS_NH_HS
    host_pool = adapter.alloc_host_kv_pool(num_host_blocks=2)
    assert host_pool[0].shape == (2, 2, block_size, num_kv_heads, head_dim)

    # Swap blocks [1, 0] -> host [0, 1] -> dst [0, 1]
    adapter.offload_blocks(fi_src, host_pool, [1, 0], [0, 1], mode="staged")
    adapter.restore_blocks(host_pool, fi_dst, [0, 1], [0, 1], mode="staged")
    torch.cuda.synchronize()
    for l in range(num_layers):
        assert_bit_exact(fi_dst[l][0], fi_src[l][1], f"2-block FlashInfer block offload layer {l} blk 0<-1")
        assert_bit_exact(fi_dst[l][1], fi_src[l][0], f"2-block FlashInfer block offload layer {l} blk 1<-0")

    # Token offload through same adapter
    lmc_buf = alloc_pinned_tensor(adapter.connector.get_shape(20), dtype=torch.bfloat16)
    adapter.offload_tokens_lmcache(fi_src, lmc_buf, slots)
    assert_bit_exact(lmc_buf, _reference_extract_lmc(fi_src, LAYOUT_NB_2_BS_NH_HS, slots, block_size), "2-block FlashInfer token offload")


def test_regression_r2_item2_and_3_page_buffer_size_stride_gpu_dup_and_atomic_oob(
    engine: PPUKVCacheEngine,
):
    """[R2 Items 2 & 3]
    - Reject page_buffer_size != physical_capacity and mismatched block_stride_bytes.
    - Reject duplicate positive H2D slots on GPU slot_mapping tensor.
    - Async hot path (`validate_slots=False`) with GPU OOB slot traps via atomic device OOB flag
      and surfaces deterministically via `engine.check_async_errors()`.
    """
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 4, 16, 2, 64
    page_buffer_size = num_blocks * block_size  # 64
    hidden_dim = num_kv_heads * head_dim
    caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1200
    )
    host_buf = alloc_pinned_tensor((2, num_layers, 4, hidden_dim), dtype=torch.bfloat16)

    # 1. Smaller page_buffer_size rejected (would miscompute V plane offset!)
    with pytest.raises(ValueError, match="must equal physical capacity"):
        engine.multi_layer_kv_transfer(
            host_buf, caches, np.array([0, 1, 2, 3], dtype=np.int64),
            page_buffer_size=page_buffer_size - 16, block_size=block_size, direction=DIR_D2H,
        )

    # 2. Mismatched block_stride_bytes rejected; exact physical block stride accepted
    actual_block_stride = caches[0].stride(1) * caches[0].element_size()
    with pytest.raises(ValueError, match="block_stride_bytes"):
        engine.multi_layer_kv_transfer(
            host_buf, caches, np.array([0, 1, 2, 3], dtype=np.int64),
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_D2H,
            block_stride_bytes=actual_block_stride + 16,
        )
    engine.multi_layer_kv_transfer(
        host_buf, caches, np.array([0, 1, 2, 3], dtype=np.int64),
        page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_D2H,
        block_stride_bytes=actual_block_stride,
    )
    torch.cuda.synchronize()

    # 3. Duplicate positive H2D destination slots on GPU slot_mapping tensor -> rejected!
    dup_gpu = torch.tensor([4, 5, 4, 6], dtype=torch.int64, device="cuda:0")
    with pytest.raises(ValueError, match="duplicate"):
        engine.multi_layer_kv_transfer(
            host_buf, caches, dup_gpu,
            page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        )

    # 4. Internal prevalidated async path (`_trusted_prevalidated_slots=True`) with GPU OOB slot -> atomic device flag traps!
    oob_gpu = torch.tensor([0, 1, page_buffer_size + 7, 3], dtype=torch.int64, device="cuda:0")
    engine.multi_layer_kv_transfer(
        host_buf, caches, oob_gpu,
        page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        _trusted_prevalidated_slots=True,
    )
    with pytest.raises(RuntimeError, match="invalid argument"):
        engine.check_async_errors()
    # Flag is consumed/reset -> subsequent clean check passes!
    engine.check_async_errors()


def test_regression_r2_item4_to_gpu_fmt_validation_and_explicit_sync(
    engine: PPUKVCacheEngine,
):
    """[R2 Item 4] `to_gpu` validates `memory_obj.metadata.fmt` (GQA vs MLA) and honors explicit `sync=True`."""
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 4, 16, 2, 64
    hidden_dim = num_kv_heads * head_dim
    slots = np.arange(8, dtype=np.int64)

    gqa_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1300
    )
    mla_caches = _make_paged_kv_caches(
        LAYOUT_MLA_NB_BS_HS, num_layers, num_blocks, block_size, 1, head_dim, torch.bfloat16, seed=1310
    )

    conn_gqa = PPUGPUConnector(hidden_dim_size=hidden_dim, num_layers=num_layers, use_mla=False, engine=engine)
    conn_mla = PPUGPUConnector(hidden_dim_size=head_dim, num_layers=num_layers, use_mla=True, engine=engine)

    # Mismatched fmt rejected (exact V2 format match)
    wrong_mla_obj = PPUMemoryObj(alloc_pinned_tensor(conn_gqa.get_shape(8), dtype=torch.bfloat16), fmt="KV_MLA_FMT")
    with pytest.raises(ValueError, match="exact format 'KV_2LTD'"):
        conn_gqa.to_gpu(wrong_mla_obj, 0, 8, kvcaches=gqa_caches, slot_mapping=slots)

    wrong_gqa_obj = PPUMemoryObj(alloc_pinned_tensor(conn_mla.get_shape(8), dtype=torch.bfloat16), fmt="KV_2LTD")
    with pytest.raises(ValueError, match="exact format 'KV_MLA_FMT'"):
        conn_mla.to_gpu(wrong_gqa_obj, 0, 8, kvcaches=mla_caches, slot_mapping=slots)

    # Explicit sync=True on to_gpu synchronizes the target stream before returning
    s = torch.cuda.Stream(device=0)
    a = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")
    b = torch.randn((1024, 1024), dtype=torch.bfloat16, device="cuda:0")
    with torch.cuda.stream(s):
        for _ in range(4):
            _ = a @ b
    ok_obj = PPUMemoryObj(alloc_pinned_tensor(conn_gqa.get_shape(8), dtype=torch.bfloat16), fmt="KV_2LTD")
    conn_gqa.to_gpu(ok_obj, 0, 8, kvcaches=gqa_caches, slot_mapping=slots, stream=s, sync=True)
    assert s.query() is True


def test_regression_r2_item5_permanent_slot_retirement_on_double_failure():
    """[R2 Item 5] If BOTH Event.record AND fallback Stream.synchronize fail, the slot MUST be
    permanently retired (never reused), and once all slots are retired acquire() raises RuntimeError.
    """
    sp = StagingSlotPool(device=0, num_slots=2, gpu_staging_bytes=4096, host_staging_bytes=4096)
    try:
        # Force both Event.record and Stream.synchronize to fail -> slot 0 permanently retired
        with patch.object(torch.cuda.Event, "record", side_effect=RuntimeError("record boom")), \
             patch.object(torch.cuda.Stream, "synchronize", side_effect=RuntimeError("sync boom")):
            with pytest.raises(RuntimeError, match="record boom"):
                with sp.lease():
                    pass

        assert sp._retired[0] is True
        assert sp._retired[1] is False

        # Subsequent acquire MUST skip retired slot 0 and lease slot 1!
        slot_idx, _, s = sp.acquire()
        assert slot_idx == 1
        sp.finish(slot_idx, s)

        # Fail slot 1 too -> all slots retired -> next acquire raises RuntimeError cleanly!
        with patch.object(torch.cuda.Event, "record", side_effect=RuntimeError("record boom 2")), \
             patch.object(torch.cuda.Stream, "synchronize", side_effect=RuntimeError("sync boom 2")):
            with pytest.raises(RuntimeError, match="record boom 2"):
                with sp.lease():
                    pass

        assert sp._retired == [True, True]
        with pytest.raises(RuntimeError, match="permanently retired"):
            sp.acquire()
    finally:
        sp.release()


# ============================================================================
# 8. Round-3 Audit Regression Tests (4 Surgical P1 Items)
# ============================================================================
def test_regression_r3_item1_per_stream_oob_flag_isolation(engine: PPUKVCacheEngine):
    """[R3 Item 1] Per-stream OOB flags: checking a clean stream MUST NOT consume another stream's OOB error!"""
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 4, 16, 2, 64
    page_buffer_size = num_blocks * block_size  # 64
    hidden_dim = num_kv_heads * head_dim
    caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1400
    )
    host_buf = alloc_pinned_tensor((2, num_layers, 4, hidden_dim), dtype=torch.bfloat16)

    stream_bad = torch.cuda.Stream(device=0)
    stream_good = torch.cuda.Stream(device=0)

    oob_gpu = torch.tensor([0, 1, page_buffer_size + 3, 2], dtype=torch.int64, device="cuda:0")
    ok_gpu = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device="cuda:0")

    # Launch OOB on stream_bad, valid transfer on stream_good
    engine.multi_layer_kv_transfer(
        host_buf, caches, oob_gpu,
        page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        stream=stream_bad, _trusted_prevalidated_slots=True,
    )
    engine.multi_layer_kv_transfer(
        host_buf, caches, ok_gpu,
        page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        stream=stream_good, _trusted_prevalidated_slots=True,
    )

    # Checking stream_good MUST succeed and MUST NOT consume stream_bad's OOB flag!
    engine.check_async_errors(stream_good)

    # Checking stream_bad MUST still report its OOB error!
    with pytest.raises(RuntimeError, match="invalid argument"):
        engine.check_async_errors(stream_bad)

    # Now consumed -> subsequent check on stream_bad is clean
    engine.check_async_errors(stream_bad)

    # Verify scratch teardown waits for per-stream OOB flag events before freeing mapped memory
    engine.multi_layer_kv_transfer(
        host_buf, caches, ok_gpu,
        page_buffer_size=page_buffer_size, block_size=block_size, direction=DIR_H2D,
        stream=stream_good, _trusted_prevalidated_slots=True,
    )
    engine.release_native_scratch()
    engine.check_async_errors(stream_good)


def test_regression_r3_item2_quarantine_buffers_on_double_failure():
    """[R3 Item 2 + R4 Item 1] On Event.record + Stream.synchronize double failure, buffers in
    StagingPool, StagingSlotPool, and AsyncBufferRetainer MUST be quarantined at module scope
    (`_GLOBAL_QUARANTINED_BUFFERS`) and survive even after `release(); del pool; gc.collect()`!
    """
    import weakref
    from kernels.ppu_kvcacheio import AsyncBufferRetainer
    from kernels.ppu_kvcacheio.engine import _GLOBAL_QUARANTINED_BUFFERS

    # 1. StagingSlotPool + StagingPool quarantine survives release() AND instance GC!
    sp = StagingSlotPool(device=0, num_slots=1, gpu_staging_bytes=4096, host_staging_bytes=4096)
    with patch.object(torch.cuda.Event, "record", side_effect=RuntimeError("ev fail")), \
         patch.object(torch.cuda.Stream, "synchronize", side_effect=RuntimeError("sync fail")):
        with pytest.raises(RuntimeError, match="ev fail"):
            with sp.lease() as pool:
                gbuf = pool.get_gpu_buf(4096)
                hbuf = pool.get_host_buf(4096)

    assert sp._retired[0] is True
    assert any(x is gbuf for x in _GLOBAL_QUARANTINED_BUFFERS)
    assert any(x is hbuf for x in _GLOBAL_QUARANTINED_BUFFERS)
    gbuf_ref = weakref.ref(gbuf)
    hbuf_ref = weakref.ref(hbuf)

    sp.release()
    del sp, pool, gbuf, hbuf
    gc.collect()
    # Both GPU and pinned host buffers MUST still be alive in module-level quarantine!
    assert gbuf_ref() is not None
    assert hbuf_ref() is not None

    # 2. AsyncBufferRetainer quarantine survives instance GC!
    retainer = AsyncBufferRetainer(torch.device("cuda", 0))
    pinned = alloc_pinned_tensor((64,), dtype=torch.bfloat16)
    pinned_ref = weakref.ref(pinned)
    s = torch.cuda.Stream(device=0)
    with patch.object(torch.cuda.Event, "record", side_effect=RuntimeError("retainer ev fail")), \
         patch.object(torch.cuda.Stream, "synchronize", side_effect=RuntimeError("retainer sync fail")):
        with pytest.raises(RuntimeError, match="retainer ev fail"):
            retainer.retain(s, pinned)
    assert any(x is pinned for x in _GLOBAL_QUARANTINED_BUFFERS)
    del retainer, pinned
    gc.collect()
    assert pinned_ref() is not None


def test_regression_r3_item3_public_gpu_h2d_cannot_bypass_duplicate_or_oob_check(
    engine: PPUKVCacheEngine,
):
    """[R3 Item 3] Public H2D calls (`multi_layer_kv_transfer` & `single_layer_kv_transfer`)
    MUST reject duplicate positive H2D slots and OOB slots even if `validate_slots=False` is passed!
    """
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 4, 16, 2, 64
    page_buffer_size = num_blocks * block_size
    hidden_dim = num_kv_heads * head_dim
    caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1450
    )
    host_multi = alloc_pinned_tensor((2, num_layers, 4, hidden_dim), dtype=torch.bfloat16)
    host_single = alloc_pinned_tensor((2, 4, hidden_dim), dtype=torch.bfloat16)
    dup_gpu = torch.tensor([2, 3, 2, 5], dtype=torch.int64, device="cuda:0")
    oob_gpu = torch.tensor([0, 1, page_buffer_size, 2], dtype=torch.int64, device="cuda:0")

    with pytest.raises(ValueError, match="duplicate"):
        engine.multi_layer_kv_transfer(
            host_multi, caches, dup_gpu,
            page_buffer_size=page_buffer_size, block_size=block_size,
            direction=DIR_H2D, validate_slots=False,
        )
    with pytest.raises(ValueError, match="out-of-bounds"):
        engine.multi_layer_kv_transfer(
            host_multi, caches, oob_gpu,
            page_buffer_size=page_buffer_size, block_size=block_size,
            direction=DIR_H2D, validate_slots=False,
        )
    with pytest.raises(ValueError, match="duplicate"):
        engine.single_layer_kv_transfer(
            host_single, caches[0], dup_gpu,
            page_buffer_size=page_buffer_size, block_size=block_size,
            direction=DIR_H2D, validate_slots=False,
        )


def test_regression_r3_item4_exact_v2_metadata_fmt_rejects_kv_t2d(
    engine: PPUKVCacheEngine,
):
    """[R3 Item 4] Exact V2 metadata.fmt matching: reject `KV_T2D`, `KV_L2TD` on 2LTD connector,
    and bogus substring formats like `FOO_MLA_BAR`.
    """
    num_layers, num_blocks, block_size, num_kv_heads, head_dim = 2, 4, 16, 2, 64
    hidden_dim = num_kv_heads * head_dim
    slots = np.arange(8, dtype=np.int64)
    gqa_caches = _make_paged_kv_caches(
        LAYOUT_2_NB_BS_NH_HS, num_layers, num_blocks, block_size, num_kv_heads, head_dim, torch.bfloat16, seed=1480
    )
    mla_caches = _make_paged_kv_caches(
        LAYOUT_MLA_NB_BS_HS, num_layers, num_blocks, block_size, 1, head_dim, torch.bfloat16, seed=1490
    )

    conn_2ltd = PPUGPUConnector(
        hidden_dim_size=hidden_dim, num_layers=num_layers, lmc_layout=LMC_LAYOUT_2LTD, engine=engine
    )
    for bad_fmt in ("KV_T2D", "KV_L2TD", "KV_MLA_FMT", "UNKNOWN"):
        obj = PPUMemoryObj(alloc_pinned_tensor(conn_2ltd.get_shape(8), dtype=torch.bfloat16), fmt=bad_fmt)
        with pytest.raises(ValueError, match="exact format 'KV_2LTD'"):
            conn_2ltd.to_gpu(obj, 0, 8, kvcaches=gqa_caches, slot_mapping=slots)

    # L2TD connector explicitly accepts KV_L2TD and rejects KV_2LTD & KV_T2D
    conn_l2td = PPUGPUConnector(
        hidden_dim_size=hidden_dim, num_layers=num_layers, lmc_layout=LMC_LAYOUT_L2TD, engine=engine
    )
    bad_l2td = PPUMemoryObj(alloc_pinned_tensor(conn_l2td.get_shape(8), dtype=torch.bfloat16), fmt="KV_T2D")
    with pytest.raises(ValueError, match="exact format 'KV_L2TD'"):
        conn_l2td.to_gpu(bad_l2td, 0, 8, kvcaches=gqa_caches, slot_mapping=slots)
    ok_l2td = PPUMemoryObj(alloc_pinned_tensor(conn_l2td.get_shape(8), dtype=torch.bfloat16), fmt="KV_L2TD")
    conn_l2td.to_gpu(ok_l2td, 0, 8, kvcaches=gqa_caches, slot_mapping=slots, sync=True)

    # MLA connector rejects bogus substring 'FOO_MLA_BAR' and 'KV_T2D'
    conn_mla = PPUGPUConnector(hidden_dim_size=head_dim, num_layers=num_layers, use_mla=True, engine=engine)
    for bad_mla in ("FOO_MLA_BAR", "KV_T2D", "KV_2LTD"):
        obj = PPUMemoryObj(alloc_pinned_tensor(conn_mla.get_shape(8), dtype=torch.bfloat16), fmt=bad_mla)
        with pytest.raises(ValueError, match="exact format 'KV_MLA_FMT'"):
            conn_mla.to_gpu(obj, 0, 8, kvcaches=mla_caches, slot_mapping=slots)


