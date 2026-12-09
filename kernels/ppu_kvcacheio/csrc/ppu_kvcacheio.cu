/*
 * ppu_kvcacheio — Native PPU-ZW810E KV Cache DMA & LMCache Packing Kernels
 *
 * Pure CUDA C++ shared library (zero PyTorch C++ ABI dependency) targeting
 * Alibaba T-Head PPU-ZW810E (sm_80 / ppu001, 64 MPs, 64 MB L2, 96 GiB HBM2e,
 * PCIe Gen5 x8 ~32 GB/s theoretical, 3 async copy engines).
 *
 * Hardened invariants:
 *   - Staged D2H preserves `-1` hole positions in host destination buffers by
 *     copying ONLY contiguous valid token runs back to host (zero stale staging leaks!).
 *   - Strict bounds checks (`0 <= slot < page_buffer_size`) on BOTH host validation
 *     and device kernel guards + deterministic duplicate positive H2D slot rejection.
 *   - Full CUDA event error propagation (no swallowed cudaEventRecord failures),
 *     clean rollback on partial event initialization failure, and explicit teardown.
 */

#include "ppu_kvcacheio.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ppu_kvcacheio {

// ============================================================================
// Persistent Low-Latency Host Worker Pool (for dual-scattered DDR5 gather/scatter)
// ============================================================================
class HostThreadPool {
public:
    explicit HostThreadPool(int n_threads)
        : stop_(false), generation_(0), active_tasks_(0) {
        n_threads = std::max(1, std::min(n_threads, 16));
        num_workers_ = n_threads;
        workers_.reserve(n_threads);
        for (int i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this, i]() { this->worker_loop(i); });
        }
    }

    ~HostThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            generation_++;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void parallel_for(
        int n_tasks,
        int max_threads,
        const std::function<void(int, int)>& fn
    ) {
        if (n_tasks <= 0) return;
        int max_total = num_workers_ + 1;
        int nt = std::min(
            max_total,
            std::min(n_tasks, max_threads > 0 ? max_threads : max_total)
        );
        if (nt <= 1) {
            fn(0, n_tasks);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mu_);
        int n_bg = nt - 1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            current_fn_ = &fn;
            current_n_ = n_tasks;
            current_nt_ = nt;
            active_tasks_.store(n_bg, std::memory_order_release);
            generation_++;
        }
        cv_work_.notify_all();

        // Main thread immediately executes slice 0 (zero wakeup latency)
        int s0 = 0;
        int e0 = static_cast<int>(static_cast<int64_t>(n_tasks) / nt);
        if (s0 < e0) fn(s0, e0);

        while (active_tasks_.load(std::memory_order_acquire) > 0) {
            std::this_thread::yield();
        }
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int n = 0, nt = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                if (stop_) return;
                seen_gen = generation_;
                fn = current_fn_;
                n = current_n_;
                nt = current_nt_;
            }
            int slice_id = tid + 1;
            if (slice_id < nt && fn != nullptr) {
                int start = static_cast<int>(static_cast<int64_t>(slice_id) * n / nt);
                int end = static_cast<int>(static_cast<int64_t>(slice_id + 1) * n / nt);
                if (start < end) {
                    (*fn)(start, end);
                }
                active_tasks_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    std::vector<std::thread> workers_;
    int num_workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    bool stop_;
    uint64_t generation_;
    std::atomic<int> active_tasks_;
    const std::function<void(int, int)>* current_fn_ = nullptr;
    int current_n_ = 0;
    int current_nt_ = 0;
};

static HostThreadPool& get_host_pool() {
    static HostThreadPool pool(4);
    return pool;
}

// ============================================================================
// RAII CUDA/PPU Device Guard
// ============================================================================
class CudaDeviceGuard {
public:
    explicit CudaDeviceGuard(int device_id) {
        status = cudaGetDevice(&previous_);
        if (status == cudaSuccess && device_id >= 0 && previous_ != device_id) {
            status = cudaSetDevice(device_id);
            changed_ = (status == cudaSuccess);
        }
    }

    ~CudaDeviceGuard() {
        if (changed_) {
            (void)cudaSetDevice(previous_);
        }
    }

    CudaDeviceGuard(const CudaDeviceGuard&) = delete;
    CudaDeviceGuard& operator=(const CudaDeviceGuard&) = delete;

    cudaError_t status = cudaSuccess;

private:
    int previous_ = 0;
    bool changed_ = false;
};

// ============================================================================
// Per-Device Ring-Buffered Descriptor Scratch (64 slots -> race-free async!)
// ============================================================================
static constexpr int kRingSlots = 64;

struct DeviceScratch {
    int64_t* d_ids_ring[kRingSlots] = {};
    int64_t* h_ids_ring[kRingSlots] = {};
    size_t ids_cap[kRingSlots] = {};
    cudaEvent_t ids_ev[kRingSlots] = {};
    bool ids_in_flight[kRingSlots] = {};
    bool ids_retired[kRingSlots] = {};
    int ids_cursor = 0;

    uint64_t* d_ptrs_ring[kRingSlots] = {};
    uint64_t* h_ptrs_ring[kRingSlots] = {};
    size_t ptrs_cap[kRingSlots] = {};
    cudaEvent_t ptrs_ev[kRingSlots] = {};
    bool ptrs_in_flight[kRingSlots] = {};
    bool ptrs_retired[kRingSlots] = {};
    int ptrs_cursor = 0;

    // Per-stream mapped pinned host/device atomic OOB slot error counters
    // Keyed by uintptr_t(stream) so checking one stream NEVER consumes another stream's error!
    struct OobFlagSlot {
        int32_t* h_flag = nullptr;
        int32_t* d_flag = nullptr;
        cudaEvent_t done_ev = nullptr;
        bool in_flight = false;
        bool retired = false;
    };
    std::unordered_map<uintptr_t, OobFlagSlot> oob_flags;
    // Retained mapped host flags whose stream completion could not be verified on teardown
    std::vector<int32_t*> quarantined_oob_flags;

    // Small pinned host scratch for downloading device-only slot_mapping when needed
    int64_t* h_slot_fetch = nullptr;
    size_t h_slot_fetch_cap = 0;
    cudaEvent_t ev_slot_fetch = nullptr;

    cudaEvent_t ev_pipe[2] = {nullptr, nullptr};
    bool events_init = false;
    std::mutex mu;

    cudaError_t ensure_oob_flag_for_stream(cudaStream_t stream, int32_t** out_d_flag) {
        uintptr_t key = reinterpret_cast<uintptr_t>(stream);
        auto it = oob_flags.find(key);
        if (it != oob_flags.end() && !it->second.retired) {
            *out_d_flag = it->second.d_flag;
            return cudaSuccess;
        }
        OobFlagSlot slot;
        cudaError_t e = cudaHostAlloc(
            reinterpret_cast<void**>(&slot.h_flag),
            sizeof(int32_t),
            cudaHostAllocMapped
        );
        if (e != cudaSuccess) return e;
        *slot.h_flag = 0;
        e = cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot.d_flag), slot.h_flag, 0);
        if (e != cudaSuccess) {
            (void)cudaFreeHost(slot.h_flag);
            return e;
        }
        e = cudaEventCreateWithFlags(&slot.done_ev, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            (void)cudaFreeHost(slot.h_flag);
            return e;
        }
        if (it != oob_flags.end()) {
            // Previous entry was retired: quarantine its host pointer before replacing key
            if (it->second.h_flag) quarantined_oob_flags.push_back(it->second.h_flag);
            it->second = slot;
        } else {
            oob_flags.emplace(key, slot);
        }
        *out_d_flag = slot.d_flag;
        return cudaSuccess;
    }

    cudaError_t mark_oob_flag_done(cudaStream_t stream) {
        uintptr_t key = reinterpret_cast<uintptr_t>(stream);
        auto it = oob_flags.find(key);
        if (it == oob_flags.end() || it->second.done_ev == nullptr) return cudaSuccess;
        cudaError_t e = cudaEventRecord(it->second.done_ev, stream);
        if (e == cudaSuccess) {
            it->second.in_flight = true;
            return cudaSuccess;
        }
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        it->second.in_flight = false;
        if (sync_err != cudaSuccess) {
            it->second.retired = true;
        }
        return e;
    }

    cudaError_t consume_oob_error(cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        uintptr_t key = reinterpret_cast<uintptr_t>(stream);
        auto it = oob_flags.find(key);
        if (it == oob_flags.end() || it->second.h_flag == nullptr) {
            return cudaSuccess;
        }
        cudaError_t e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess) return e;
        it->second.in_flight = false;
        int32_t count = __atomic_exchange_n(it->second.h_flag, 0, __ATOMIC_SEQ_CST);
        return (count > 0) ? cudaErrorInvalidValue : cudaSuccess;
    }

    void destroy_events_unlocked() {
        for (int i = 0; i < 2; ++i) {
            if (ev_pipe[i]) {
                (void)cudaEventDestroy(ev_pipe[i]);
                ev_pipe[i] = nullptr;
            }
        }
        if (ev_slot_fetch) {
            (void)cudaEventDestroy(ev_slot_fetch);
            ev_slot_fetch = nullptr;
        }
        for (int i = 0; i < kRingSlots; ++i) {
            if (ids_ev[i]) {
                (void)cudaEventDestroy(ids_ev[i]);
                ids_ev[i] = nullptr;
            }
            if (ptrs_ev[i]) {
                (void)cudaEventDestroy(ptrs_ev[i]);
                ptrs_ev[i] = nullptr;
            }
            ids_in_flight[i] = false;
            ptrs_in_flight[i] = false;
        }
        events_init = false;
    }

    cudaError_t ensure_events() {
        if (events_init) return cudaSuccess;
        cudaError_t e = cudaSuccess;
        for (int i = 0; i < 2; ++i) {
            e = cudaEventCreateWithFlags(&ev_pipe[i], cudaEventDisableTiming);
            if (e != cudaSuccess) {
                destroy_events_unlocked();
                return e;
            }
        }
        e = cudaEventCreateWithFlags(&ev_slot_fetch, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            destroy_events_unlocked();
            return e;
        }
        for (int i = 0; i < kRingSlots; ++i) {
            e = cudaEventCreateWithFlags(&ids_ev[i], cudaEventDisableTiming);
            if (e != cudaSuccess) {
                destroy_events_unlocked();
                return e;
            }
            e = cudaEventCreateWithFlags(&ptrs_ev[i], cudaEventDisableTiming);
            if (e != cudaSuccess) {
                destroy_events_unlocked();
                return e;
            }
        }
        events_init = true;
        return cudaSuccess;
    }

    cudaError_t release_all() {
        std::lock_guard<std::mutex> lk(mu);
        cudaError_t first_err = cudaSuccess;
        for (int i = 0; i < kRingSlots; ++i) {
            if (ids_in_flight[i] && ids_ev[i]) {
                cudaError_t e = cudaEventSynchronize(ids_ev[i]);
                if (first_err == cudaSuccess && e != cudaSuccess) first_err = e;
                ids_in_flight[i] = false;
            }
            if (ptrs_in_flight[i] && ptrs_ev[i]) {
                cudaError_t e = cudaEventSynchronize(ptrs_ev[i]);
                if (first_err == cudaSuccess && e != cudaSuccess) first_err = e;
                ptrs_in_flight[i] = false;
            }
            if (d_ids_ring[i] && !ids_retired[i]) { (void)cudaFree(d_ids_ring[i]); d_ids_ring[i] = nullptr; }
            if (h_ids_ring[i] && !ids_retired[i]) { (void)cudaFreeHost(h_ids_ring[i]); h_ids_ring[i] = nullptr; }
            if (!ids_retired[i]) ids_cap[i] = 0;
            if (d_ptrs_ring[i] && !ptrs_retired[i]) { (void)cudaFree(d_ptrs_ring[i]); d_ptrs_ring[i] = nullptr; }
            if (h_ptrs_ring[i] && !ptrs_retired[i]) { (void)cudaFreeHost(h_ptrs_ring[i]); h_ptrs_ring[i] = nullptr; }
            if (!ptrs_retired[i]) ptrs_cap[i] = 0;
        }
        for (auto& kv : oob_flags) {
            auto& slot = kv.second;
            bool safe_to_free = !slot.retired;
            if (safe_to_free && slot.in_flight && slot.done_ev != nullptr) {
                cudaError_t e = cudaEventSynchronize(slot.done_ev);
                if (e != cudaSuccess) {
                    if (first_err == cudaSuccess) first_err = e;
                    slot.retired = true;
                    safe_to_free = false;
                } else {
                    slot.in_flight = false;
                }
            }
            if (safe_to_free) {
                if (slot.done_ev) { (void)cudaEventDestroy(slot.done_ev); slot.done_ev = nullptr; }
                if (slot.h_flag) { (void)cudaFreeHost(slot.h_flag); slot.h_flag = nullptr; }
            } else if (slot.h_flag) {
                // Retain allocation permanently rather than freeing memory an in-flight kernel might write!
                quarantined_oob_flags.push_back(slot.h_flag);
                slot.h_flag = nullptr;
            }
        }
        oob_flags.clear();
        if (h_slot_fetch) {
            (void)cudaFreeHost(h_slot_fetch);
            h_slot_fetch = nullptr;
            h_slot_fetch_cap = 0;
        }
        destroy_events_unlocked();
        ids_cursor = 0;
        ptrs_cursor = 0;
        return first_err;
    }

    cudaError_t fetch_device_slots_to_host(
        const int64_t* d_slots,
        int count,
        cudaStream_t stream,
        const int64_t** out_h_slots
    ) {
        cudaError_t e = ensure_events();
        if (e != cudaSuccess) return e;
        if (static_cast<size_t>(count) > h_slot_fetch_cap) {
            if (h_slot_fetch) {
                (void)cudaFreeHost(h_slot_fetch);
                h_slot_fetch = nullptr;
                h_slot_fetch_cap = 0;
            }
            size_t cap = std::max<size_t>(static_cast<size_t>(count), 4096);
            e = cudaHostAlloc(&h_slot_fetch, cap * sizeof(int64_t), cudaHostAllocDefault);
            if (e != cudaSuccess) return e;
            h_slot_fetch_cap = cap;
        }
        e = cudaMemcpyAsync(
            h_slot_fetch,
            d_slots,
            static_cast<size_t>(count) * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            stream
        );
        if (e != cudaSuccess) return e;
        e = cudaEventRecord(ev_slot_fetch, stream);
        if (e != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            return e;
        }
        e = cudaEventSynchronize(ev_slot_fetch);
        if (e != cudaSuccess) return e;
        *out_h_slots = h_slot_fetch;
        return cudaSuccess;
    }

    cudaError_t upload_i64(
        const int64_t* h_data,
        int count,
        cudaStream_t stream,
        const int64_t** out_d_ptr,
        int* out_slot
    ) {
        cudaError_t e = ensure_events();
        if (e != cudaSuccess) return e;

        int slot = -1;
        for (int step = 0; step < kRingSlots; ++step) {
            int cand = (ids_cursor + step) % kRingSlots;
            if (!ids_retired[cand]) {
                slot = cand;
                ids_cursor = (cand + 1) % kRingSlots;
                break;
            }
        }
        if (slot < 0) return cudaErrorUnknown;

        if (ids_in_flight[slot]) {
            e = cudaEventSynchronize(ids_ev[slot]);
            if (e != cudaSuccess) return e;
            ids_in_flight[slot] = false;
        }
        if (static_cast<size_t>(count) > ids_cap[slot]) {
            if (d_ids_ring[slot]) (void)cudaFree(d_ids_ring[slot]);
            if (h_ids_ring[slot]) (void)cudaFreeHost(h_ids_ring[slot]);
            d_ids_ring[slot] = nullptr;
            h_ids_ring[slot] = nullptr;
            ids_cap[slot] = 0;
            size_t cap = std::max<size_t>(static_cast<size_t>(count), 4096);
            e = cudaMalloc(&d_ids_ring[slot], cap * sizeof(int64_t));
            if (e != cudaSuccess) return e;
            e = cudaHostAlloc(&h_ids_ring[slot], cap * sizeof(int64_t), cudaHostAllocDefault);
            if (e != cudaSuccess) {
                (void)cudaFree(d_ids_ring[slot]);
                d_ids_ring[slot] = nullptr;
                return e;
            }
            ids_cap[slot] = cap;
        }
        std::memcpy(h_ids_ring[slot], h_data, static_cast<size_t>(count) * sizeof(int64_t));
        e = cudaMemcpyAsync(
            d_ids_ring[slot],
            h_ids_ring[slot],
            static_cast<size_t>(count) * sizeof(int64_t),
            cudaMemcpyHostToDevice,
            stream
        );
        if (e != cudaSuccess) return e;
        *out_d_ptr = d_ids_ring[slot];
        *out_slot = slot;
        return cudaSuccess;
    }

    cudaError_t mark_i64_done(int slot, cudaStream_t stream) {
        if (slot < 0) return cudaSuccess;
        cudaError_t e = cudaEventRecord(ids_ev[slot], stream);
        if (e == cudaSuccess) {
            ids_in_flight[slot] = true;
            return cudaSuccess;
        }
        // Fallback drain: if synchronize ALSO fails, permanently retire slot (Fix #5)!
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        ids_in_flight[slot] = false;
        if (sync_err != cudaSuccess) {
            ids_retired[slot] = true;
        }
        return e;
    }

    cudaError_t upload_u64(
        const uint64_t* h_data,
        int count,
        cudaStream_t stream,
        const uint64_t** out_d_ptr,
        int* out_slot
    ) {
        cudaError_t e = ensure_events();
        if (e != cudaSuccess) return e;

        int slot = -1;
        for (int step = 0; step < kRingSlots; ++step) {
            int cand = (ptrs_cursor + step) % kRingSlots;
            if (!ptrs_retired[cand]) {
                slot = cand;
                ptrs_cursor = (cand + 1) % kRingSlots;
                break;
            }
        }
        if (slot < 0) return cudaErrorUnknown;

        if (ptrs_in_flight[slot]) {
            e = cudaEventSynchronize(ptrs_ev[slot]);
            if (e != cudaSuccess) return e;
            ptrs_in_flight[slot] = false;
        }
        if (static_cast<size_t>(count) > ptrs_cap[slot]) {
            if (d_ptrs_ring[slot]) (void)cudaFree(d_ptrs_ring[slot]);
            if (h_ptrs_ring[slot]) (void)cudaFreeHost(h_ptrs_ring[slot]);
            d_ptrs_ring[slot] = nullptr;
            h_ptrs_ring[slot] = nullptr;
            ptrs_cap[slot] = 0;
            size_t cap = std::max<size_t>(static_cast<size_t>(count), 256);
            e = cudaMalloc(&d_ptrs_ring[slot], cap * sizeof(uint64_t));
            if (e != cudaSuccess) return e;
            e = cudaHostAlloc(&h_ptrs_ring[slot], cap * sizeof(uint64_t), cudaHostAllocDefault);
            if (e != cudaSuccess) {
                (void)cudaFree(d_ptrs_ring[slot]);
                d_ptrs_ring[slot] = nullptr;
                return e;
            }
            ptrs_cap[slot] = cap;
        }
        std::memcpy(h_ptrs_ring[slot], h_data, static_cast<size_t>(count) * sizeof(uint64_t));
        e = cudaMemcpyAsync(
            d_ptrs_ring[slot],
            h_ptrs_ring[slot],
            static_cast<size_t>(count) * sizeof(uint64_t),
            cudaMemcpyHostToDevice,
            stream
        );
        if (e != cudaSuccess) return e;
        *out_d_ptr = d_ptrs_ring[slot];
        *out_slot = slot;
        return cudaSuccess;
    }

    cudaError_t mark_u64_done(int slot, cudaStream_t stream) {
        if (slot < 0) return cudaSuccess;
        cudaError_t e = cudaEventRecord(ptrs_ev[slot], stream);
        if (e == cudaSuccess) {
            ptrs_in_flight[slot] = true;
            return cudaSuccess;
        }
        // Fallback drain: if synchronize ALSO fails, permanently retire slot (Fix #5)!
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        ptrs_in_flight[slot] = false;
        if (sync_err != cudaSuccess) {
            ptrs_retired[slot] = true;
        }
        return e;
    }
};

static DeviceScratch& get_scratch(int dev) {
    static DeviceScratch scratches[16];
    return scratches[(dev >= 0 && dev < 16) ? dev : 0];
}

static inline cudaError_t combine_err(cudaError_t first, cudaError_t next) {
    return (first != cudaSuccess) ? first : next;
}

// ============================================================================
// Slot Validation & Contiguous Valid-Run Extraction (Fixes #1 & #4)
// ============================================================================
struct TokenRun {
    int start;  // inclusive token index in [0, num_tokens)
    int count;  // number of contiguous valid tokens
};

/*
 * Validate host slot_mapping[skip_prefix_n_tokens .. num_tokens):
 *   - Every non-negative slot MUST satisfy 0 <= slot < page_buffer_size
 *   - On H2D, reject duplicate positive destination slots (deterministic safety)
 *   - Sets *out_has_holes = true if any entry in active range is < 0
 *   - Populates `valid_runs` with maximal contiguous valid spans in [skip_prefix, num_tokens)
 */
static cudaError_t validate_and_extract_runs(
    const int64_t* slots_h,
    int skip_prefix_n_tokens,
    int num_tokens,
    int page_buffer_size,
    bool check_h2d_duplicates,
    bool* out_has_holes,
    std::vector<TokenRun>& valid_runs
) {
    valid_runs.clear();
    bool has_holes = false;
    bool in_run = false;
    int run_start = 0;

    std::unordered_set<int64_t> seen;
    if (check_h2d_duplicates) {
        seen.reserve(static_cast<size_t>(num_tokens - skip_prefix_n_tokens));
    }

    for (int t = skip_prefix_n_tokens; t < num_tokens; ++t) {
        int64_t s = slots_h[t];
        if (s < 0) {
            has_holes = true;
            if (in_run) {
                valid_runs.push_back({run_start, t - run_start});
                in_run = false;
            }
            continue;
        }
        if (s >= static_cast<int64_t>(page_buffer_size)) {
            return cudaErrorInvalidValue;
        }
        if (check_h2d_duplicates) {
            if (!seen.insert(s).second) {
                return cudaErrorInvalidValue;
            }
        }
        if (!in_run) {
            run_start = t;
            in_run = true;
        }
    }
    if (in_run) {
        valid_runs.push_back({run_start, num_tokens - run_start});
    }
    *out_has_holes = has_holes;
    return cudaSuccess;
}

/*
 * Copy ONLY valid token runs from GPU staging `g_stage` to host `h_base` for a
 * token slice `[t0, t0 + cur_t)` within a contiguous token array.
 * `stage_stride_base_off` is byte offset in `g_stage` corresponding to token `t0`.
 * `host_stride_base_off` is byte offset in `h_base` corresponding to token `t0`.
 */
static cudaError_t d2h_copy_valid_runs_slice(
    uint8_t* h_base,
    const uint8_t* g_stage,
    size_t host_slice_byte_off,
    size_t stage_slice_byte_off,
    int slice_t0,
    int slice_len,
    size_t token_bytes,
    const std::vector<TokenRun>& valid_runs,
    cudaStream_t stream
) {
    int slice_end = slice_t0 + slice_len;
    for (const auto& r : valid_runs) {
        int r_start = std::max(r.start, slice_t0);
        int r_end = std::min(r.start + r.count, slice_end);
        if (r_start >= r_end) continue;
        size_t rel_tok = static_cast<size_t>(r_start - slice_t0);
        size_t nbytes = static_cast<size_t>(r_end - r_start) * token_bytes;
        cudaError_t e = cudaMemcpyAsync(
            h_base + host_slice_byte_off + rel_tok * token_bytes,
            g_stage + stage_slice_byte_off + rel_tok * token_bytes,
            nbytes,
            cudaMemcpyDeviceToHost,
            stream
        );
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

// ============================================================================
// Alignment-Safe Vectorized 128-bit (uint4) Copy Helper (device)
// ============================================================================
__device__ __forceinline__ void copy_bytes_vec128(
    uint8_t* __restrict__ dst,
    const uint8_t* __restrict__ src,
    size_t nbytes
) {
    uintptr_t align_mask = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((align_mask & 0xF) == 0) {
        size_t n_vec = nbytes >> 4;
        uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst);
        const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
        for (size_t i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst_v[i] = src_v[i];
        }
        size_t tail = n_vec << 4;
        for (size_t i = tail + threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else if ((align_mask & 0x3) == 0) {
        size_t n_u32 = nbytes >> 2;
        uint32_t* __restrict__ dst_w = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* __restrict__ src_w = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            dst_w[i] = src_w[i];
        }
        size_t tail = n_u32 << 2;
        for (size_t i = tail + threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

// ============================================================================
// Mode B / Mode C Vectorized uint4 Page Gather & Scatter Kernels
// ============================================================================
struct TensorPtrs8 {
    uint64_t ptrs[8];
};

__global__ void kv_gather_pages_u128_inline_kernel(
    uint8_t* __restrict__ staging_dst,
    TensorPtrs8 src_ptrs,
    const int64_t* __restrict__ src_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes
) {
    int p = static_cast<int>(blockIdx.x);
    int t = static_cast<int>(blockIdx.y);
    if (p >= num_pages) return;

    int64_t page_id = src_page_ids[p];
    if (page_id < 0) return;

    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(src_ptrs.ptrs[t]) +
                              static_cast<size_t>(page_id) * src_page_stride_bytes;
    uint8_t* dst_base = staging_dst +
                        (static_cast<size_t>(t) * static_cast<size_t>(num_pages) + static_cast<size_t>(p)) * page_bytes;
    copy_bytes_vec128(dst_base, src_base, page_bytes);
}

__global__ void kv_scatter_pages_u128_inline_kernel(
    TensorPtrs8 dst_ptrs,
    const uint8_t* __restrict__ staging_src,
    const int64_t* __restrict__ dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes
) {
    int p = static_cast<int>(blockIdx.x);
    int t = static_cast<int>(blockIdx.y);
    if (p >= num_pages) return;

    int64_t page_id = dst_page_ids[p];
    if (page_id < 0) return;

    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_ptrs.ptrs[t]) +
                        static_cast<size_t>(page_id) * dst_page_stride_bytes;
    const uint8_t* src_base = staging_src +
                              (static_cast<size_t>(t) * static_cast<size_t>(num_pages) + static_cast<size_t>(p)) * page_bytes;
    copy_bytes_vec128(dst_base, src_base, page_bytes);
}

__global__ void kv_gather_pages_u128_kernel(
    uint8_t* __restrict__ staging_dst,
    const uint64_t* __restrict__ src_tensor_ptrs,
    const int64_t* __restrict__ src_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes
) {
    int p = static_cast<int>(blockIdx.x);
    int t = static_cast<int>(blockIdx.y);
    if (p >= num_pages) return;

    int64_t page_id = src_page_ids[p];
    if (page_id < 0) return;

    const uint8_t* src_base = reinterpret_cast<const uint8_t*>(src_tensor_ptrs[t]) +
                              static_cast<size_t>(page_id) * src_page_stride_bytes;
    uint8_t* dst_base = staging_dst +
                        (static_cast<size_t>(t) * static_cast<size_t>(num_pages) + static_cast<size_t>(p)) * page_bytes;
    copy_bytes_vec128(dst_base, src_base, page_bytes);
}

__global__ void kv_scatter_pages_u128_kernel(
    const uint64_t* __restrict__ dst_tensor_ptrs,
    const uint8_t* __restrict__ staging_src,
    const int64_t* __restrict__ dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes
) {
    int p = static_cast<int>(blockIdx.x);
    int t = static_cast<int>(blockIdx.y);
    if (p >= num_pages) return;

    int64_t page_id = dst_page_ids[p];
    if (page_id < 0) return;

    uint8_t* dst_base = reinterpret_cast<uint8_t*>(dst_tensor_ptrs[t]) +
                        static_cast<size_t>(page_id) * dst_page_stride_bytes;
    const uint8_t* src_base = staging_src +
                              (static_cast<size_t>(t) * static_cast<size_t>(num_pages) + static_cast<size_t>(p)) * page_bytes;
    copy_bytes_vec128(dst_base, src_base, page_bytes);
}

static inline bool is_contiguous_range(const int64_t* ids, int n) {
    if (n <= 1) return (n == 0) || (ids[0] >= 0);
    int64_t first = ids[0];
    if (first < 0) return false;
    for (int i = 1; i < n; ++i) {
        if (ids[i] != first + i) return false;
    }
    return true;
}

static cudaError_t launch_gpu_gather_dispatch(
    uint8_t* staging_dst,
    const uint64_t* h_tensor_ptrs,
    const uint64_t* d_tensor_ptrs,
    int num_tensors,
    const int64_t* d_page_ids,
    int chunk_pages,
    size_t page_bytes,
    size_t page_stride_bytes,
    cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned int>(chunk_pages), static_cast<unsigned int>(num_tensors), 1);
    dim3 block(256, 1, 1);
    if (num_tensors <= 8) {
        TensorPtrs8 tp = {};
        for (int i = 0; i < num_tensors; ++i) tp.ptrs[i] = h_tensor_ptrs[i];
        kv_gather_pages_u128_inline_kernel<<<grid, block, 0, stream>>>(
            staging_dst, tp, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    } else {
        kv_gather_pages_u128_kernel<<<grid, block, 0, stream>>>(
            staging_dst, d_tensor_ptrs, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    }
    return cudaGetLastError();
}

static cudaError_t launch_gpu_scatter_dispatch(
    const uint64_t* h_tensor_ptrs,
    const uint64_t* d_tensor_ptrs,
    const uint8_t* staging_src,
    int num_tensors,
    const int64_t* d_page_ids,
    int chunk_pages,
    size_t page_bytes,
    size_t page_stride_bytes,
    cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned int>(chunk_pages), static_cast<unsigned int>(num_tensors), 1);
    dim3 block(256, 1, 1);
    if (num_tensors <= 8) {
        TensorPtrs8 tp = {};
        for (int i = 0; i < num_tensors; ++i) tp.ptrs[i] = h_tensor_ptrs[i];
        kv_scatter_pages_u128_inline_kernel<<<grid, block, 0, stream>>>(
            tp, staging_src, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    } else {
        kv_scatter_pages_u128_kernel<<<grid, block, 0, stream>>>(
            d_tensor_ptrs, staging_src, d_page_ids, chunk_pages, page_bytes, page_stride_bytes
        );
    }
    return cudaGetLastError();
}

// ============================================================================
// LMCache-Native Multi-Layer & Single-Layer Vectorized Pack/Unpack Kernels
// ============================================================================
static inline int layout_kv_dim(int kv_layout) {
    return (kv_layout == PPU_KV_LAYOUT_MLA_NB_BS_HS) ? 1 : 2;
}

static inline bool layout_is_hnd(int kv_layout) {
    return (kv_layout == PPU_KV_LAYOUT_2_NB_NH_BS_HS) ||
           (kv_layout == PPU_KV_LAYOUT_NB_2_NH_BS_HS);
}

static inline bool layout_is_valid(int kv_layout) {
    switch (kv_layout) {
        case PPU_KV_LAYOUT_2_NB_BS_NH_HS:
        case PPU_KV_LAYOUT_NB_2_BS_NH_HS:
        case PPU_KV_LAYOUT_MLA_NB_BS_HS:
        case PPU_KV_LAYOUT_2_NB_NH_BS_HS:
        case PPU_KV_LAYOUT_NB_2_NH_BS_HS:
        case PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS:
            return true;
        default:
            return false;
    }
}

template <bool DIR_D2H>
__device__ __forceinline__ void transfer_one_token_layout(
    uint8_t* __restrict__ lmc_tok_ptr,
    uint8_t* __restrict__ paged_layer_base,
    int k_or_v,
    int64_t slot_idx,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int kv_layout
) {
    if (kv_layout == PPU_KV_LAYOUT_2_NB_BS_NH_HS) {
        size_t off = static_cast<size_t>(k_or_v) * static_cast<size_t>(page_buffer_size) * token_bytes +
                     static_cast<size_t>(slot_idx) * token_bytes;
        uint8_t* paged_tok = paged_layer_base + off;
        if constexpr (DIR_D2H) {
            copy_bytes_vec128(lmc_tok_ptr, paged_tok, token_bytes);
        } else {
            copy_bytes_vec128(paged_tok, lmc_tok_ptr, token_bytes);
        }
    } else if (kv_layout == PPU_KV_LAYOUT_NB_2_BS_NH_HS) {
        int64_t block_idx = slot_idx / block_size;
        int64_t block_off = slot_idx % block_size;
        size_t block_step = (block_stride_bytes > 0)
            ? static_cast<size_t>(block_stride_bytes)
            : static_cast<size_t>(2) * static_cast<size_t>(block_size) * token_bytes;
        size_t off = static_cast<size_t>(block_idx) * block_step +
                     static_cast<size_t>(k_or_v) * static_cast<size_t>(block_size) * token_bytes +
                     static_cast<size_t>(block_off) * token_bytes;
        uint8_t* paged_tok = paged_layer_base + off;
        if constexpr (DIR_D2H) {
            copy_bytes_vec128(lmc_tok_ptr, paged_tok, token_bytes);
        } else {
            copy_bytes_vec128(paged_tok, lmc_tok_ptr, token_bytes);
        }
    } else if (kv_layout == PPU_KV_LAYOUT_MLA_NB_BS_HS ||
               kv_layout == PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS) {
        int64_t block_idx = slot_idx / block_size;
        int64_t block_off = slot_idx % block_size;
        size_t block_step = (block_stride_bytes > 0)
            ? static_cast<size_t>(block_stride_bytes)
            : static_cast<size_t>(block_size) * token_bytes;
        size_t off = static_cast<size_t>(block_idx) * block_step +
                     static_cast<size_t>(block_off) * token_bytes;
        uint8_t* paged_tok = paged_layer_base + off;
        if constexpr (DIR_D2H) {
            copy_bytes_vec128(lmc_tok_ptr, paged_tok, token_bytes);
        } else {
            copy_bytes_vec128(paged_tok, lmc_tok_ptr, token_bytes);
        }
    } else if (kv_layout == PPU_KV_LAYOUT_2_NB_NH_BS_HS ||
               kv_layout == PPU_KV_LAYOUT_NB_2_NH_BS_HS) {
        int64_t block_idx = slot_idx / block_size;
        int64_t block_off = slot_idx % block_size;
        size_t num_heads = token_bytes / head_bytes;
        size_t head_block_bytes = static_cast<size_t>(block_size) * head_bytes;
        size_t block_base_off = 0;
        if (kv_layout == PPU_KV_LAYOUT_2_NB_NH_BS_HS) {
            size_t block_step = (block_stride_bytes > 0)
                ? static_cast<size_t>(block_stride_bytes)
                : num_heads * head_block_bytes;
            block_base_off = static_cast<size_t>(k_or_v) * static_cast<size_t>(page_buffer_size) * token_bytes +
                             static_cast<size_t>(block_idx) * block_step;
        } else {
            size_t block_step = (block_stride_bytes > 0)
                ? static_cast<size_t>(block_stride_bytes)
                : static_cast<size_t>(2) * num_heads * head_block_bytes;
            block_base_off = static_cast<size_t>(block_idx) * block_step +
                             static_cast<size_t>(k_or_v) * num_heads * head_block_bytes;
        }

        for (size_t h = 0; h < num_heads; ++h) {
            uint8_t* lmc_head = lmc_tok_ptr + h * head_bytes;
            uint8_t* paged_head = paged_layer_base + block_base_off +
                                  h * head_block_bytes +
                                  static_cast<size_t>(block_off) * head_bytes;
            if constexpr (DIR_D2H) {
                copy_bytes_vec128(lmc_head, paged_head, head_bytes);
            } else {
                copy_bytes_vec128(paged_head, lmc_head, head_bytes);
            }
        }
    }
}

template <bool DIR_D2H>
__global__ void lmcache_multi_layer_transfer_kernel(
    uint8_t* __restrict__ lmc_buf,
    const uint64_t* __restrict__ paged_kv_ptrs,
    const int64_t* __restrict__ slot_mapping,
    int total_num_layers,
    int kv_offset,
    int layer_offset,
    int token_offset,
    size_t lmc_kv_stride_tokens,
    size_t lmc_layer_stride_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int kv_layout,
    int32_t* __restrict__ d_oob_flag
) {
    int local_t = static_cast<int>(blockIdx.x);
    int local_l = static_cast<int>(blockIdx.y);
    int local_kv = static_cast<int>(blockIdx.z);

    int token_idx = token_offset + local_t;
    int layer_idx = layer_offset + local_l;
    int k_or_v = kv_offset + local_kv;

    int64_t slot_idx = slot_mapping[token_idx];
    if (slot_idx < 0) return;
    // Strict device-side bounds guard + atomic OOB error flag (never read/write OOB!)
    if (slot_idx >= static_cast<int64_t>(page_buffer_size)) {
        if (d_oob_flag != nullptr && threadIdx.x == 0) {
            atomicAdd(d_oob_flag, 1);
        }
        return;
    }

    int ptr_idx = (kv_layout == PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS)
                      ? (k_or_v * total_num_layers + layer_idx)
                      : layer_idx;
    uint8_t* paged_base = reinterpret_cast<uint8_t*>(paged_kv_ptrs[ptr_idx]);

    size_t lmc_tok_idx = static_cast<size_t>(local_kv) * lmc_kv_stride_tokens +
                         static_cast<size_t>(local_l) * lmc_layer_stride_tokens +
                         static_cast<size_t>(local_t);
    uint8_t* lmc_tok_ptr = lmc_buf + lmc_tok_idx * token_bytes;

    transfer_one_token_layout<DIR_D2H>(
        lmc_tok_ptr,
        paged_base,
        k_or_v,
        slot_idx,
        token_bytes,
        page_buffer_size,
        block_size,
        head_bytes,
        block_stride_bytes,
        kv_layout
    );
}

template <bool DIR_D2H>
__global__ void lmcache_single_layer_transfer_kernel(
    uint8_t* __restrict__ lmc_buf,
    uint64_t paged_kv_ptr_0,
    uint64_t paged_kv_ptr_1,
    const int64_t* __restrict__ slot_mapping,
    int kv_offset,
    int token_offset,
    int chunk_tokens,
    int kv_dim,
    int token_major,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int kv_layout,
    int32_t* __restrict__ d_oob_flag
) {
    int local_t = static_cast<int>(blockIdx.x);
    int local_kv = static_cast<int>(blockIdx.y);
    int token_idx = token_offset + local_t;
    int k_or_v = kv_offset + local_kv;

    int64_t slot_idx = slot_mapping[token_idx];
    if (slot_idx < 0) return;
    // Strict device-side bounds guard + atomic OOB error flag (never read/write OOB!)
    if (slot_idx >= static_cast<int64_t>(page_buffer_size)) {
        if (d_oob_flag != nullptr && threadIdx.x == 0) {
            atomicAdd(d_oob_flag, 1);
        }
        return;
    }

    uint64_t base_u64 = (kv_layout == PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS && k_or_v == 1)
                            ? paged_kv_ptr_1
                            : paged_kv_ptr_0;
    uint8_t* paged_base = reinterpret_cast<uint8_t*>(base_u64);

    size_t lmc_tok_idx = token_major
        ? (static_cast<size_t>(local_t) * static_cast<size_t>(kv_dim) + static_cast<size_t>(local_kv))
        : (static_cast<size_t>(local_kv) * static_cast<size_t>(chunk_tokens) + static_cast<size_t>(local_t));
    uint8_t* lmc_tok_ptr = lmc_buf + lmc_tok_idx * token_bytes;

    transfer_one_token_layout<DIR_D2H>(
        lmc_tok_ptr,
        paged_base,
        k_or_v,
        slot_idx,
        token_bytes,
        page_buffer_size,
        block_size,
        head_bytes,
        block_stride_bytes,
        kv_layout
    );
}

static inline unsigned int choose_token_block_threads(size_t token_bytes) {
    size_t n_vec = (token_bytes + 15) / 16;
    if (n_vec <= 32) return 32;
    if (n_vec <= 64) return 64;
    if (n_vec <= 128) return 128;
    return 256;
}

static cudaError_t launch_lmcache_multi_layer_kernel(
    uint8_t* lmc_buf,
    const uint64_t* d_paged_ptrs,
    const int64_t* d_slot_mapping,
    int total_num_layers,
    int kv_offset,
    int chunk_kv,
    int layer_offset,
    int chunk_layers,
    int token_offset,
    int chunk_tokens,
    size_t lmc_kv_stride_tokens,
    size_t lmc_layer_stride_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int direction,
    int kv_layout,
    int32_t* d_oob_flag,
    cudaStream_t stream
) {
    dim3 grid(
        static_cast<unsigned int>(chunk_tokens),
        static_cast<unsigned int>(chunk_layers),
        static_cast<unsigned int>(chunk_kv)
    );
    dim3 block(choose_token_block_threads(token_bytes), 1, 1);
    if (direction == PPU_KV_D2H) {
        lmcache_multi_layer_transfer_kernel<true><<<grid, block, 0, stream>>>(
            lmc_buf, d_paged_ptrs, d_slot_mapping, total_num_layers,
            kv_offset, layer_offset, token_offset,
            lmc_kv_stride_tokens, lmc_layer_stride_tokens,
            token_bytes, page_buffer_size, block_size, head_bytes,
            block_stride_bytes, kv_layout, d_oob_flag
        );
    } else {
        lmcache_multi_layer_transfer_kernel<false><<<grid, block, 0, stream>>>(
            lmc_buf, d_paged_ptrs, d_slot_mapping, total_num_layers,
            kv_offset, layer_offset, token_offset,
            lmc_kv_stride_tokens, lmc_layer_stride_tokens,
            token_bytes, page_buffer_size, block_size, head_bytes,
            block_stride_bytes, kv_layout, d_oob_flag
        );
    }
    return cudaGetLastError();
}

}  // namespace ppu_kvcacheio

using namespace ppu_kvcacheio;

extern "C" {

// ============================================================================
// Pinned Host Memory & Runtime Utilities
// ============================================================================
void* ppu_kv_alloc_pinned(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

int ppu_kv_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaFreeHost(ptr));
}

int ppu_kv_register_host(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return 0;
    return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterDefault));
}

int ppu_kv_unregister_host(void* ptr) {
    if (!ptr) return 0;
    return static_cast<int>(cudaHostUnregister(ptr));
}

int ppu_kv_is_pinned_host(const void* ptr) {
    if (!ptr) return 0;
    cudaPointerAttributes attr;
    cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return (attr.type == cudaMemoryTypeHost) ? 1 : 0;
}

const char* ppu_kv_get_error_string(int err_code) {
    return cudaGetErrorString(static_cast<cudaError_t>(err_code));
}

int ppu_kv_release_scratch(int device_id) {
    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    return static_cast<int>(get_scratch(device_id).release_all());
}

int ppu_kv_consume_oob_error(int device_id, void* cuda_stream) {
    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    return static_cast<int>(
        get_scratch(device_id).consume_oob_error(reinterpret_cast<cudaStream_t>(cuda_stream))
    );
}

int ppu_kv_get_device_info(
    int device_id,
    int* out_major,
    int* out_minor,
    int* out_mp_count,
    int* out_async_engine_count,
    int* out_l2_bytes,
    size_t* out_total_mem_bytes
) {
    cudaDeviceProp prop;
    cudaError_t e = cudaGetDeviceProperties(&prop, device_id);
    if (e != cudaSuccess) return static_cast<int>(e);
    if (out_major) *out_major = prop.major;
    if (out_minor) *out_minor = prop.minor;
    if (out_mp_count) *out_mp_count = prop.multiProcessorCount;
    if (out_async_engine_count) *out_async_engine_count = prop.asyncEngineCount;
    if (out_l2_bytes) *out_l2_bytes = prop.l2CacheSize;
    if (out_total_mem_bytes) *out_total_mem_bytes = prop.totalGlobalMem;
    return 0;
}

// ============================================================================
// Mode A: Direct / Contiguous-Run Coalesced cudaMemcpyAsync Engine
// ============================================================================
int ppu_kv_transfer_coalesced(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids,
    const int64_t* dst_page_ids,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    int coalesce_mode,
    int device_id,
    void* cuda_stream,
    int* out_num_runs
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) {
        if (out_num_runs) *out_num_runs = 0;
        return 0;
    }
    if (!src_ptrs || !dst_ptrs || !src_page_ids || !dst_page_ids) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    cudaMemcpyKind kind = (direction == PPU_KV_H2D) ? cudaMemcpyHostToDevice
                        : (direction == PPU_KV_D2H) ? cudaMemcpyDeviceToHost
                                                    : cudaMemcpyDeviceToDevice;

    bool can_coalesce = (coalesce_mode != PPU_KV_COALESCE_NONE) &&
                        (src_page_stride_bytes == page_bytes) &&
                        (dst_page_stride_bytes == page_bytes);

    if (can_coalesce &&
        is_contiguous_range(src_page_ids, num_pages) &&
        is_contiguous_range(dst_page_ids, num_pages)) {
        size_t total_bytes = static_cast<size_t>(num_pages) * page_bytes;
        size_t s_off = static_cast<size_t>(src_page_ids[0]) * src_page_stride_bytes;
        size_t d_off = static_cast<size_t>(dst_page_ids[0]) * dst_page_stride_bytes;
        for (int t = 0; t < num_tensors; ++t) {
            cudaError_t e = cudaMemcpyAsync(
                reinterpret_cast<void*>(dst_ptrs[t] + d_off),
                reinterpret_cast<const void*>(src_ptrs[t] + s_off),
                total_bytes, kind, stream
            );
            if (e != cudaSuccess) return static_cast<int>(e);
        }
        if (out_num_runs) *out_num_runs = 1;
        return 0;
    }

    struct Run { int64_t src_start; int64_t dst_start; int count; };
    thread_local std::vector<std::pair<int64_t, int64_t>> pairs;
    thread_local std::vector<Run> runs;
    runs.clear();

    if (can_coalesce && coalesce_mode == PPU_KV_COALESCE_SORT) {
        pairs.clear();
        pairs.reserve(static_cast<size_t>(num_pages));
        for (int i = 0; i < num_pages; ++i) {
            if (src_page_ids[i] >= 0 && dst_page_ids[i] >= 0) {
                pairs.emplace_back(src_page_ids[i], dst_page_ids[i]);
            }
        }
        if (pairs.empty()) {
            if (out_num_runs) *out_num_runs = 0;
            return 0;
        }
        std::sort(pairs.begin(), pairs.end());

        int64_t s0 = pairs[0].first;
        int64_t d0 = pairs[0].second;
        int cnt = 1;
        for (size_t i = 1; i < pairs.size(); ++i) {
            if (pairs[i].first == s0 + cnt && pairs[i].second == d0 + cnt) {
                cnt++;
            } else {
                runs.push_back({s0, d0, cnt});
                s0 = pairs[i].first;
                d0 = pairs[i].second;
                cnt = 1;
            }
        }
        runs.push_back({s0, d0, cnt});
    } else if (can_coalesce && coalesce_mode == PPU_KV_COALESCE_IN_ORDER) {
        bool have_run = false;
        int64_t s0 = 0, d0 = 0;
        int cnt = 0;
        for (int i = 0; i < num_pages; ++i) {
            int64_t si = src_page_ids[i];
            int64_t di = dst_page_ids[i];
            if (si < 0 || di < 0) continue;
            if (!have_run) {
                s0 = si; d0 = di; cnt = 1; have_run = true;
            } else if (si == s0 + cnt && di == d0 + cnt) {
                cnt++;
            } else {
                runs.push_back({s0, d0, cnt});
                s0 = si; d0 = di; cnt = 1;
            }
        }
        if (have_run) runs.push_back({s0, d0, cnt});
    } else {
        runs.reserve(static_cast<size_t>(num_pages));
        for (int i = 0; i < num_pages; ++i) {
            if (src_page_ids[i] >= 0 && dst_page_ids[i] >= 0) {
                runs.push_back({src_page_ids[i], dst_page_ids[i], 1});
            }
        }
    }

    for (int t = 0; t < num_tensors; ++t) {
        uint64_t sb = src_ptrs[t];
        uint64_t db = dst_ptrs[t];
        for (const auto& r : runs) {
            cudaError_t e = cudaMemcpyAsync(
                reinterpret_cast<void*>(db + static_cast<size_t>(r.dst_start) * dst_page_stride_bytes),
                reinterpret_cast<const void*>(sb + static_cast<size_t>(r.src_start) * src_page_stride_bytes),
                static_cast<size_t>(r.count) * page_bytes,
                kind,
                stream
            );
            if (e != cudaSuccess) return static_cast<int>(e);
        }
    }

    if (out_num_runs) *out_num_runs = static_cast<int>(runs.size());
    return 0;
}

// ============================================================================
// GPU-Only Vectorized uint4 Gather / Scatter
// ============================================================================
int ppu_kv_gather_gpu_only(
    void* staging_dst,
    const uint64_t* src_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* src_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    int device_id,
    void* cuda_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    if (!staging_dst || !src_ptrs || (!src_page_ids_h && !src_page_ids_d)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (num_tensors <= 8 && src_page_ids_d != nullptr) {
        return static_cast<int>(launch_gpu_gather_dispatch(
            reinterpret_cast<uint8_t*>(staging_dst),
            src_ptrs, nullptr, num_tensors, src_page_ids_d,
            num_pages, page_bytes, src_page_stride_bytes, stream
        ));
    }

    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    const uint64_t* d_ptrs = nullptr;
    int ptr_slot = -1;
    cudaError_t e = cudaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_u64(src_ptrs, num_tensors, stream, &d_ptrs, &ptr_slot);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    const int64_t* d_ids = src_page_ids_d;
    int id_slot = -1;
    if (!d_ids) {
        e = sc.upload_i64(src_page_ids_h, num_pages, stream, &d_ids, &id_slot);
        if (e != cudaSuccess) {
            e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
            return static_cast<int>(e);
        }
    }

    e = launch_gpu_gather_dispatch(
        reinterpret_cast<uint8_t*>(staging_dst),
        src_ptrs, d_ptrs, num_tensors, d_ids,
        num_pages, page_bytes, src_page_stride_bytes, stream
    );
    e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
    e = combine_err(e, sc.mark_i64_done(id_slot, stream));
    return static_cast<int>(e);
}

int ppu_kv_scatter_gpu_only(
    const uint64_t* dst_ptrs,
    const void* staging_src,
    int num_tensors,
    const int64_t* dst_page_ids_h,
    const int64_t* dst_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t dst_page_stride_bytes,
    int device_id,
    void* cuda_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    if (!staging_src || !dst_ptrs || (!dst_page_ids_h && !dst_page_ids_d)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    if (num_tensors <= 8 && dst_page_ids_d != nullptr) {
        return static_cast<int>(launch_gpu_scatter_dispatch(
            dst_ptrs, nullptr, reinterpret_cast<const uint8_t*>(staging_src),
            num_tensors, dst_page_ids_d, num_pages, page_bytes, dst_page_stride_bytes, stream
        ));
    }

    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    const uint64_t* d_ptrs = nullptr;
    int ptr_slot = -1;
    cudaError_t e = cudaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_u64(dst_ptrs, num_tensors, stream, &d_ptrs, &ptr_slot);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    const int64_t* d_ids = dst_page_ids_d;
    int id_slot = -1;
    if (!d_ids) {
        e = sc.upload_i64(dst_page_ids_h, num_pages, stream, &d_ids, &id_slot);
        if (e != cudaSuccess) {
            e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
            return static_cast<int>(e);
        }
    }

    e = launch_gpu_scatter_dispatch(
        dst_ptrs, d_ptrs, reinterpret_cast<const uint8_t*>(staging_src),
        num_tensors, d_ids, num_pages, page_bytes, dst_page_stride_bytes, stream
    );
    e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
    e = combine_err(e, sc.mark_i64_done(id_slot, stream));
    return static_cast<int>(e);
}

// ============================================================================
// Mode B: Vectorized uint4 GPU Staging Gather/Scatter + Bulk PCIe Gen5 x8 DMA
// ============================================================================
int ppu_kv_transfer_staged(
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    int num_tensors,
    const int64_t* src_page_ids_h,
    const int64_t* dst_page_ids_h,
    const int64_t* gpu_page_ids_d,
    int num_pages,
    size_t page_bytes,
    size_t src_page_stride_bytes,
    size_t dst_page_stride_bytes,
    int direction,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    void* host_staging_buf,
    size_t host_staging_bytes,
    int host_is_contiguous,
    int num_host_threads,
    int device_id,
    void* cuda_stream
) {
    if (num_tensors <= 0 || num_pages <= 0 || page_bytes == 0) return 0;
    if (!src_ptrs || !dst_ptrs || !src_page_ids_h || !dst_page_ids_h) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!gpu_staging_buf || gpu_staging_bytes < static_cast<size_t>(num_tensors) * page_bytes) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    auto& sc = get_scratch(device_id);
    std::lock_guard<std::mutex> lk(sc.mu);

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const bool is_h2d = (direction == PPU_KV_H2D);
    const uint64_t* gpu_ptrs = is_h2d ? dst_ptrs : src_ptrs;
    const uint64_t* host_ptrs = is_h2d ? src_ptrs : dst_ptrs;
    const int64_t* gpu_ids_h = is_h2d ? dst_page_ids_h : src_page_ids_h;
    const int64_t* host_ids_h = is_h2d ? src_page_ids_h : dst_page_ids_h;
    size_t gpu_stride = is_h2d ? dst_page_stride_bytes : src_page_stride_bytes;
    size_t host_stride = is_h2d ? src_page_stride_bytes : dst_page_stride_bytes;

    const uint64_t* d_gpu_ptrs = nullptr;
    int ptr_slot = -1;
    cudaError_t e = cudaSuccess;
    if (num_tensors > 8) {
        e = sc.upload_u64(gpu_ptrs, num_tensors, stream, &d_gpu_ptrs, &ptr_slot);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    const int64_t* d_gpu_ids = gpu_page_ids_d;
    int id_slot = -1;
    if (!d_gpu_ids) {
        e = sc.upload_i64(gpu_ids_h, num_pages, stream, &d_gpu_ids, &id_slot);
        if (e != cudaSuccess) {
            e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
            return static_cast<int>(e);
        }
    }

    bool host_contig = false;
    if (host_is_contiguous == 1) {
        host_contig = (host_stride == page_bytes) && is_contiguous_range(host_ids_h, num_pages);
    } else if (host_is_contiguous == -1) {
        host_contig = (host_stride == page_bytes) && is_contiguous_range(host_ids_h, num_pages);
    }

    // Subcase B1: Host Contiguous, GPU Scattered -> Bulk PCIe DMA + Vectorized uint4 GPU Kernel
    if (host_contig) {
        size_t bytes_per_page_all_t = static_cast<size_t>(num_tensors) * page_bytes;
        int max_pages_chunk = static_cast<int>(gpu_staging_bytes / bytes_per_page_all_t);
        if (max_pages_chunk <= 0) {
            e = combine_err(cudaErrorInvalidValue, sc.mark_u64_done(ptr_slot, stream));
            e = combine_err(e, sc.mark_i64_done(id_slot, stream));
            return static_cast<int>(e);
        }

        uint8_t* g_stage = reinterpret_cast<uint8_t*>(gpu_staging_buf);
        int64_t host_base_page = host_ids_h[0];

        // On PPU-ZW810E, separate cudaHostAlloc() allocations cannot be spanned by
        // a single cudaMemcpyAsync even if VA-adjacent -> always copy per host tensor.
        for (int off = 0; off < num_pages; off += max_pages_chunk) {
            int cur_pages = std::min(max_pages_chunk, num_pages - off);
            size_t tensor_chunk_bytes = static_cast<size_t>(cur_pages) * page_bytes;

            if (is_h2d) {
                for (int t = 0; t < num_tensors; ++t) {
                    e = cudaMemcpyAsync(
                        g_stage + static_cast<size_t>(t) * tensor_chunk_bytes,
                        reinterpret_cast<const void*>(host_ptrs[t] + static_cast<size_t>(host_base_page + off) * page_bytes),
                        tensor_chunk_bytes,
                        cudaMemcpyHostToDevice,
                        stream
                    );
                    if (e != cudaSuccess) break;
                }
                if (e != cudaSuccess) break;
                e = launch_gpu_scatter_dispatch(
                    gpu_ptrs, d_gpu_ptrs, g_stage, num_tensors,
                    d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
                );
                if (e != cudaSuccess) break;
            } else {
                e = launch_gpu_gather_dispatch(
                    g_stage, gpu_ptrs, d_gpu_ptrs, num_tensors,
                    d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
                );
                if (e != cudaSuccess) break;

                // Preserve -1 holes on D2H if gpu_ids_h contains any negative page IDs
                bool has_neg_gpu = false;
                for (int p = 0; p < cur_pages; ++p) {
                    if (gpu_ids_h[off + p] < 0) { has_neg_gpu = true; break; }
                }

                if (!has_neg_gpu) {
                    for (int t = 0; t < num_tensors; ++t) {
                        e = cudaMemcpyAsync(
                            reinterpret_cast<void*>(host_ptrs[t] + static_cast<size_t>(host_base_page + off) * page_bytes),
                            g_stage + static_cast<size_t>(t) * tensor_chunk_bytes,
                            tensor_chunk_bytes,
                            cudaMemcpyDeviceToHost,
                            stream
                        );
                        if (e != cudaSuccess) break;
                    }
                } else {
                    for (int t = 0; t < num_tensors && e == cudaSuccess; ++t) {
                        int p = 0;
                        while (p < cur_pages && e == cudaSuccess) {
                            if (gpu_ids_h[off + p] < 0) { ++p; continue; }
                            int r0 = p;
                            while (p < cur_pages && gpu_ids_h[off + p] >= 0) ++p;
                            size_t run_bytes = static_cast<size_t>(p - r0) * page_bytes;
                            e = cudaMemcpyAsync(
                                reinterpret_cast<void*>(host_ptrs[t] + static_cast<size_t>(host_base_page + off + r0) * page_bytes),
                                g_stage + static_cast<size_t>(t) * tensor_chunk_bytes + static_cast<size_t>(r0) * page_bytes,
                                run_bytes,
                                cudaMemcpyDeviceToHost,
                                stream
                            );
                        }
                    }
                }
                if (e != cudaSuccess) break;
            }
        }
        e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
        e = combine_err(e, sc.mark_i64_done(id_slot, stream));
        return static_cast<int>(e);
    }

    // Subcase B2: BOTH Host & GPU Scattered -> Double-Buffered Chunk-Pipelined
    if (!host_staging_buf || host_staging_bytes < static_cast<size_t>(num_tensors) * page_bytes) {
        e = combine_err(cudaErrorInvalidValue, sc.mark_u64_done(ptr_slot, stream));
        e = combine_err(e, sc.mark_i64_done(id_slot, stream));
        return static_cast<int>(e);
    }
    e = sc.ensure_events();
    if (e != cudaSuccess) {
        e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
        e = combine_err(e, sc.mark_i64_done(id_slot, stream));
        return static_cast<int>(e);
    }

    size_t bytes_per_page_all_t = static_cast<size_t>(num_tensors) * page_bytes;
    size_t min_stage_bytes = std::min(gpu_staging_bytes, host_staging_bytes);
    size_t total_bytes = static_cast<size_t>(num_pages) * bytes_per_page_all_t;

    int num_slots = (min_stage_bytes >= 2 * bytes_per_page_all_t && total_bytes >= 8ULL * 1024 * 1024) ? 2 : 1;
    size_t slot_cap_bytes = min_stage_bytes / static_cast<size_t>(num_slots);
    size_t target_chunk_bytes = (num_slots == 2)
        ? std::min(slot_cap_bytes, static_cast<size_t>(16ULL * 1024 * 1024))
        : slot_cap_bytes;
    int chunk_pages = std::max(1, static_cast<int>(target_chunk_bytes / bytes_per_page_all_t));
    if (num_slots == 2 && num_pages >= 64) {
        int desired_chunks = (total_bytes >= 64ULL * 1024 * 1024) ? 4 : 2;
        chunk_pages = std::min(chunk_pages, std::max(16, (num_pages + desired_chunks - 1) / desired_chunks));
    }

    uint8_t* g_slots[2] = {
        reinterpret_cast<uint8_t*>(gpu_staging_buf),
        reinterpret_cast<uint8_t*>(gpu_staging_buf) + (num_slots == 2 ? slot_cap_bytes : 0)
    };
    uint8_t* h_slots[2] = {
        reinterpret_cast<uint8_t*>(host_staging_buf),
        reinterpret_cast<uint8_t*>(host_staging_buf) + (num_slots == 2 ? slot_cap_bytes : 0)
    };

    auto& pool = get_host_pool();
    int n_threads = (num_host_threads > 0) ? num_host_threads
                  : ((total_bytes <= 4ULL * 1024 * 1024) ? 2 : 4);

    if (is_h2d) {
        bool slot_in_flight[2] = {false, false};
        int chunk_idx = 0;
        for (int off = 0; off < num_pages; off += chunk_pages, ++chunk_idx) {
            int cur_pages = std::min(chunk_pages, num_pages - off);
            int slot = (num_slots == 2) ? (chunk_idx & 1) : 0;
            size_t chunk_total_bytes = static_cast<size_t>(num_tensors) * static_cast<size_t>(cur_pages) * page_bytes;

            if (slot_in_flight[slot]) {
                e = cudaEventSynchronize(sc.ev_pipe[slot]);
                if (e != cudaSuccess) break;
                slot_in_flight[slot] = false;
            }

            uint8_t* h_dst_base = h_slots[slot];
            int total_work = num_tensors * cur_pages;
            pool.parallel_for(total_work, n_threads, [&](int w_start, int w_end) {
                for (int w = w_start; w < w_end; ++w) {
                    int t = w / cur_pages;
                    int p = w - t * cur_pages;
                    int64_t h_id = host_ids_h[off + p];
                    int64_t g_id = gpu_ids_h[off + p];
                    if (h_id < 0 || g_id < 0) continue;
                    const void* s = reinterpret_cast<const void*>(host_ptrs[t] + static_cast<size_t>(h_id) * host_stride);
                    void* d = h_dst_base + (static_cast<size_t>(t) * static_cast<size_t>(cur_pages) + static_cast<size_t>(p)) * page_bytes;
                    std::memcpy(d, s, page_bytes);
                }
            });

            e = cudaMemcpyAsync(g_slots[slot], h_dst_base, chunk_total_bytes, cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) break;
            e = cudaEventRecord(sc.ev_pipe[slot], stream);
            if (e != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                break;
            }
            slot_in_flight[slot] = true;

            e = launch_gpu_scatter_dispatch(
                gpu_ptrs, d_gpu_ptrs, g_slots[slot], num_tensors,
                d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
            );
            if (e != cudaSuccess) break;
        }
        for (int s = 0; s < num_slots; ++s) {
            if (slot_in_flight[s]) {
                e = combine_err(e, cudaEventSynchronize(sc.ev_pipe[s]));
            }
        }
    } else {
        struct PendingChunk { int off; int cur_pages; int slot; bool valid; };
        PendingChunk prev = {0, 0, 0, false};

        auto do_host_scatter = [&](const PendingChunk& pc) -> cudaError_t {
            cudaError_t err = cudaEventSynchronize(sc.ev_pipe[pc.slot]);
            if (err != cudaSuccess) return err;
            const uint8_t* h_src_base = h_slots[pc.slot];
            int total_work = num_tensors * pc.cur_pages;
            pool.parallel_for(total_work, n_threads, [&](int w_start, int w_end) {
                for (int w = w_start; w < w_end; ++w) {
                    int t = w / pc.cur_pages;
                    int p = w - t * pc.cur_pages;
                    int64_t h_id = host_ids_h[pc.off + p];
                    int64_t g_id = gpu_ids_h[pc.off + p];
                    if (h_id < 0 || g_id < 0) continue;
                    void* d = reinterpret_cast<void*>(host_ptrs[t] + static_cast<size_t>(h_id) * host_stride);
                    const void* s = h_src_base + (static_cast<size_t>(t) * static_cast<size_t>(pc.cur_pages) + static_cast<size_t>(p)) * page_bytes;
                    std::memcpy(d, s, page_bytes);
                }
            });
            return cudaSuccess;
        };

        int chunk_idx = 0;
        for (int off = 0; off < num_pages; off += chunk_pages, ++chunk_idx) {
            int cur_pages = std::min(chunk_pages, num_pages - off);
            int slot = (num_slots == 2) ? (chunk_idx & 1) : 0;
            size_t chunk_total_bytes = static_cast<size_t>(num_tensors) * static_cast<size_t>(cur_pages) * page_bytes;

            if (num_slots == 1 && prev.valid) {
                e = do_host_scatter(prev);
                if (e != cudaSuccess) break;
                prev.valid = false;
            }

            e = launch_gpu_gather_dispatch(
                g_slots[slot], gpu_ptrs, d_gpu_ptrs, num_tensors,
                d_gpu_ids + off, cur_pages, page_bytes, gpu_stride, stream
            );
            if (e != cudaSuccess) break;

            e = cudaMemcpyAsync(h_slots[slot], g_slots[slot], chunk_total_bytes, cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess) break;
            e = cudaEventRecord(sc.ev_pipe[slot], stream);
            if (e != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                break;
            }

            if (prev.valid) {
                e = do_host_scatter(prev);
                if (e != cudaSuccess) break;
            }
            prev = {off, cur_pages, slot, true};
        }
        if (e == cudaSuccess && prev.valid) {
            e = do_host_scatter(prev);
        }
    }

    e = combine_err(e, sc.mark_u64_done(ptr_slot, stream));
    e = combine_err(e, sc.mark_i64_done(id_slot, stream));
    return static_cast<int>(e);
}

// ============================================================================
// LMCache-Native Multi-Layer KV Transfer (Fixes #1, #4, #7)
// ============================================================================
int ppu_lmcache_multi_layer_kv_transfer(
    void* kv_buffer,
    int kv_buffer_on_device,
    const uint64_t* paged_kv_ptrs_h,
    const uint64_t* paged_kv_ptrs_d,
    int num_layers,
    const int64_t* slot_mapping_h,
    const int64_t* slot_mapping_d,
    int num_tokens,
    int skip_prefix_n_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int direction,
    int kv_layout,
    int lmc_layout,
    int flags,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    int device_id,
    void* cuda_stream
) {
    if (num_layers <= 0 || num_tokens <= 0 || token_bytes == 0) return 0;
    if (skip_prefix_n_tokens < 0 || skip_prefix_n_tokens >= num_tokens) {
        return (skip_prefix_n_tokens == num_tokens) ? 0 : static_cast<int>(cudaErrorInvalidValue);
    }
    if (!kv_buffer || !layout_is_valid(kv_layout)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!paged_kv_ptrs_h && !paged_kv_ptrs_d) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!slot_mapping_h && !slot_mapping_d) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (block_size <= 0 || page_buffer_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (layout_is_hnd(kv_layout) && (head_bytes == 0 || (token_bytes % head_bytes) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (direction != PPU_KV_H2D && direction != PPU_KV_D2H) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int kv_dim = layout_kv_dim(kv_layout);
    const int num_ptrs = (kv_layout == PPU_KV_LAYOUT_SEPARATE_KV_NB_BS_NH_HS) ? (2 * num_layers) : num_layers;
    const int active_tokens = num_tokens - skip_prefix_n_tokens;
    const bool is_h2d = (direction == PPU_KV_H2D);

    if (!kv_buffer_on_device && (!gpu_staging_buf || gpu_staging_bytes < token_bytes)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    // Determine whether we need scratch lock (upload descriptors OR fetch device-only slots)
    const bool skip_fetch = (flags & PPU_LMC_FLAG_SKIP_HOST_SLOT_FETCH) != 0;
    const bool need_fetch_slots = (slot_mapping_h == nullptr) &&
                                  ((!is_h2d && !kv_buffer_on_device) || !skip_fetch);
    const bool need_oob_flag = (slot_mapping_h == nullptr && !need_fetch_slots);
    const bool need_scratch = (paged_kv_ptrs_d == nullptr) || (slot_mapping_d == nullptr) || need_fetch_slots || need_oob_flag;

    DeviceScratch* sc_ptr = need_scratch ? &get_scratch(device_id) : nullptr;
    std::unique_lock<std::mutex> lk;
    if (sc_ptr) {
        lk = std::unique_lock<std::mutex>(sc_ptr->mu);
    }

    int32_t* d_oob_flag = nullptr;
    cudaError_t e = cudaSuccess;
    if (need_oob_flag) {
        e = sc_ptr->ensure_oob_flag_for_stream(stream, &d_oob_flag);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    // Validate slots & extract valid token runs (Fixes #1 & #4!)
    const int64_t* effective_slots_h = slot_mapping_h;
    if (effective_slots_h == nullptr && need_fetch_slots) {
        e = sc_ptr->fetch_device_slots_to_host(slot_mapping_d, num_tokens, stream, &effective_slots_h);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    bool has_holes = false;
    thread_local std::vector<TokenRun> valid_runs;
    if (effective_slots_h != nullptr) {
        e = validate_and_extract_runs(
            effective_slots_h,
            skip_prefix_n_tokens,
            num_tokens,
            page_buffer_size,
            is_h2d,
            &has_holes,
            valid_runs
        );
        if (e != cudaSuccess) return static_cast<int>(e);
        if (valid_runs.empty()) {
            // Every active slot is -1 -> pure no-op, host/GPU destinations remain 100% untouched!
            return 0;
        }
    }

    const uint64_t* d_ptrs = paged_kv_ptrs_d;
    const int64_t* d_slots = slot_mapping_d;
    int ptr_slot = -1;
    int id_slot = -1;

    if (!d_ptrs) {
        e = sc_ptr->upload_u64(paged_kv_ptrs_h, num_ptrs, stream, &d_ptrs, &ptr_slot);
        if (e != cudaSuccess) return static_cast<int>(e);
    }
    if (!d_slots) {
        e = sc_ptr->upload_i64(slot_mapping_h, num_tokens, stream, &d_slots, &id_slot);
        if (e != cudaSuccess) {
            e = combine_err(e, sc_ptr->mark_u64_done(ptr_slot, stream));
            return static_cast<int>(e);
        }
    }

    // Direct GPU-to-GPU path (kv_buffer already on PPU HBM2e -> zero staging copy!)
    if (kv_buffer_on_device) {
        uint8_t* lmc_base = reinterpret_cast<uint8_t*>(kv_buffer);
        size_t lmc_kv_stride_tok = 0;
        size_t lmc_layer_stride_tok = 0;
        if (lmc_layout == PPU_LMC_LAYOUT_2LTD) {
            lmc_kv_stride_tok = static_cast<size_t>(num_layers) * static_cast<size_t>(num_tokens);
            lmc_layer_stride_tok = static_cast<size_t>(num_tokens);
        } else {
            lmc_layer_stride_tok = static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens);
            lmc_kv_stride_tok = static_cast<size_t>(num_tokens);
        }
        uint8_t* lmc_active_base = lmc_base + static_cast<size_t>(skip_prefix_n_tokens) * token_bytes;
        e = launch_lmcache_multi_layer_kernel(
            lmc_active_base, d_ptrs, d_slots, num_layers,
            0, kv_dim, 0, num_layers, skip_prefix_n_tokens, active_tokens,
            lmc_kv_stride_tok, lmc_layer_stride_tok,
            token_bytes, page_buffer_size, block_size, head_bytes,
            block_stride_bytes, direction, kv_layout, d_oob_flag, stream
        );
        if (sc_ptr) {
            if (d_oob_flag != nullptr) e = combine_err(e, sc_ptr->mark_oob_flag_done(stream));
            e = combine_err(e, sc_ptr->mark_u64_done(ptr_slot, stream));
            e = combine_err(e, sc_ptr->mark_i64_done(id_slot, stream));
        }
        return static_cast<int>(e);
    }

    // Host Pinned CPU <-> Paged GPU path:
    // GPU-Staged Vectorized uint4 Multi-Layer Pack/Unpack + Bulk PCIe Gen5 x8 DMA!
    uint8_t* h_base = reinterpret_cast<uint8_t*>(kv_buffer);
    uint8_t* g_stage = reinterpret_cast<uint8_t*>(gpu_staging_buf);
    const size_t full_bytes = static_cast<size_t>(kv_dim) * static_cast<size_t>(num_layers) *
                              static_cast<size_t>(num_tokens) * token_bytes;

    // Fast path 1: Entire LMCache buffer fits in gpu_staging_buf AND skip_prefix_n_tokens == 0
    if (skip_prefix_n_tokens == 0 && full_bytes <= gpu_staging_bytes) {
        size_t lmc_kv_stride_tok = (lmc_layout == PPU_LMC_LAYOUT_2LTD)
            ? static_cast<size_t>(num_layers) * static_cast<size_t>(num_tokens)
            : static_cast<size_t>(num_tokens);
        size_t lmc_layer_stride_tok = (lmc_layout == PPU_LMC_LAYOUT_2LTD)
            ? static_cast<size_t>(num_tokens)
            : static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens);

        if (is_h2d) {
            e = cudaMemcpyAsync(g_stage, h_base, full_bytes, cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) {
                e = launch_lmcache_multi_layer_kernel(
                    g_stage, d_ptrs, d_slots, num_layers,
                    0, kv_dim, 0, num_layers, 0, num_tokens,
                    lmc_kv_stride_tok, lmc_layer_stride_tok,
                    token_bytes, page_buffer_size, block_size, head_bytes,
                    block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                );
            }
        } else {
            e = launch_lmcache_multi_layer_kernel(
                g_stage, d_ptrs, d_slots, num_layers,
                0, kv_dim, 0, num_layers, 0, num_tokens,
                lmc_kv_stride_tok, lmc_layer_stride_tok,
                token_bytes, page_buffer_size, block_size, head_bytes,
                block_stride_bytes, direction, kv_layout, d_oob_flag, stream
            );
            if (e == cudaSuccess) {
                if (!has_holes) {
                    e = cudaMemcpyAsync(h_base, g_stage, full_bytes, cudaMemcpyDeviceToHost, stream);
                } else {
                    // Copy ONLY valid contiguous token runs for each (kv, layer) -> -1 holes untouched!
                    for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                        for (int l = 0; l < num_layers && e == cudaSuccess; ++l) {
                            size_t off_bytes = (static_cast<size_t>(kv) * lmc_kv_stride_tok +
                                                static_cast<size_t>(l) * lmc_layer_stride_tok) * token_bytes;
                            e = d2h_copy_valid_runs_slice(
                                h_base, g_stage, off_bytes, off_bytes,
                                0, num_tokens, token_bytes, valid_runs, stream
                            );
                        }
                    }
                }
            }
        }
        if (sc_ptr) {
            if (d_oob_flag != nullptr) e = combine_err(e, sc_ptr->mark_oob_flag_done(stream));
            e = combine_err(e, sc_ptr->mark_u64_done(ptr_slot, stream));
            e = combine_err(e, sc_ptr->mark_i64_done(id_slot, stream));
        }
        return static_cast<int>(e);
    }

    // General chunked path (handles skip_prefix_n_tokens > 0 OR transfers larger than gpu_staging_bytes)
    if (lmc_layout == PPU_LMC_LAYOUT_2LTD) {
        size_t layer_full_bytes = static_cast<size_t>(num_tokens) * token_bytes;
        if (skip_prefix_n_tokens == 0 && layer_full_bytes <= gpu_staging_bytes) {
            int max_layers = static_cast<int>(gpu_staging_bytes / layer_full_bytes);
            max_layers = std::max(1, std::min(max_layers, num_layers));
            for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                for (int l0 = 0; l0 < num_layers && e == cudaSuccess; l0 += max_layers) {
                    int cur_l = std::min(max_layers, num_layers - l0);
                    size_t chunk_bytes = static_cast<size_t>(cur_l) * layer_full_bytes;
                    size_t h_off = (static_cast<size_t>(kv) * static_cast<size_t>(num_layers) + static_cast<size_t>(l0)) * layer_full_bytes;
                    if (is_h2d) {
                        e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                        if (e != cudaSuccess) break;
                        e = launch_lmcache_multi_layer_kernel(
                            g_stage, d_ptrs, d_slots, num_layers,
                            kv, 1, l0, cur_l, 0, num_tokens,
                            static_cast<size_t>(cur_l) * static_cast<size_t>(num_tokens),
                            static_cast<size_t>(num_tokens),
                            token_bytes, page_buffer_size, block_size, head_bytes,
                            block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                        );
                    } else {
                        e = launch_lmcache_multi_layer_kernel(
                            g_stage, d_ptrs, d_slots, num_layers,
                            kv, 1, l0, cur_l, 0, num_tokens,
                            static_cast<size_t>(cur_l) * static_cast<size_t>(num_tokens),
                            static_cast<size_t>(num_tokens),
                            token_bytes, page_buffer_size, block_size, head_bytes,
                            block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                        );
                        if (e != cudaSuccess) break;
                        if (!has_holes) {
                            e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                        } else {
                            for (int li = 0; li < cur_l && e == cudaSuccess; ++li) {
                                e = d2h_copy_valid_runs_slice(
                                    h_base, g_stage,
                                    h_off + static_cast<size_t>(li) * layer_full_bytes,
                                    static_cast<size_t>(li) * layer_full_bytes,
                                    0, num_tokens, token_bytes, valid_runs, stream
                                );
                            }
                        }
                    }
                }
            }
        } else {
            int max_toks = std::max(1, static_cast<int>(gpu_staging_bytes / token_bytes));
            for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                for (int l = 0; l < num_layers && e == cudaSuccess; ++l) {
                    size_t base_tok_off = (static_cast<size_t>(kv) * static_cast<size_t>(num_layers) + static_cast<size_t>(l)) * static_cast<size_t>(num_tokens);
                    for (int t0 = skip_prefix_n_tokens; t0 < num_tokens && e == cudaSuccess; t0 += max_toks) {
                        int cur_t = std::min(max_toks, num_tokens - t0);
                        size_t chunk_bytes = static_cast<size_t>(cur_t) * token_bytes;
                        size_t h_off = (base_tok_off + static_cast<size_t>(t0)) * token_bytes;
                        if (is_h2d) {
                            e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                            if (e != cudaSuccess) break;
                            e = launch_lmcache_multi_layer_kernel(
                                g_stage, d_ptrs, d_slots, num_layers,
                                kv, 1, l, 1, t0, cur_t,
                                static_cast<size_t>(cur_t), static_cast<size_t>(cur_t),
                                token_bytes, page_buffer_size, block_size, head_bytes,
                                block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                            );
                        } else {
                            e = launch_lmcache_multi_layer_kernel(
                                g_stage, d_ptrs, d_slots, num_layers,
                                kv, 1, l, 1, t0, cur_t,
                                static_cast<size_t>(cur_t), static_cast<size_t>(cur_t),
                                token_bytes, page_buffer_size, block_size, head_bytes,
                                block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                            );
                            if (e != cudaSuccess) break;
                            if (!has_holes) {
                                e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                            } else {
                                e = d2h_copy_valid_runs_slice(
                                    h_base, g_stage, h_off, 0,
                                    t0, cur_t, token_bytes, valid_runs, stream
                                );
                            }
                        }
                    }
                }
            }
        }
    } else {
        // L2TD layout: [num_layers, kv_dim, num_tokens, token_bytes]
        size_t layer_full_bytes = static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens) * token_bytes;
        size_t kv_plane_bytes = static_cast<size_t>(num_tokens) * token_bytes;
        if (skip_prefix_n_tokens == 0 && layer_full_bytes <= gpu_staging_bytes) {
            int max_layers = std::max(1, std::min(num_layers, static_cast<int>(gpu_staging_bytes / layer_full_bytes)));
            for (int l0 = 0; l0 < num_layers && e == cudaSuccess; l0 += max_layers) {
                int cur_l = std::min(max_layers, num_layers - l0);
                size_t chunk_bytes = static_cast<size_t>(cur_l) * layer_full_bytes;
                size_t h_off = static_cast<size_t>(l0) * layer_full_bytes;
                if (is_h2d) {
                    e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) break;
                    e = launch_lmcache_multi_layer_kernel(
                        g_stage, d_ptrs, d_slots, num_layers,
                        0, kv_dim, l0, cur_l, 0, num_tokens,
                        static_cast<size_t>(num_tokens),
                        static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens),
                        token_bytes, page_buffer_size, block_size, head_bytes,
                        block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                    );
                } else {
                    e = launch_lmcache_multi_layer_kernel(
                        g_stage, d_ptrs, d_slots, num_layers,
                        0, kv_dim, l0, cur_l, 0, num_tokens,
                        static_cast<size_t>(num_tokens),
                        static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens),
                        token_bytes, page_buffer_size, block_size, head_bytes,
                        block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                    );
                    if (e != cudaSuccess) break;
                    if (!has_holes) {
                        e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                    } else {
                        for (int li = 0; li < cur_l && e == cudaSuccess; ++li) {
                            for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                                size_t rel = static_cast<size_t>(li) * layer_full_bytes +
                                             static_cast<size_t>(kv) * kv_plane_bytes;
                                e = d2h_copy_valid_runs_slice(
                                    h_base, g_stage, h_off + rel, rel,
                                    0, num_tokens, token_bytes, valid_runs, stream
                                );
                            }
                        }
                    }
                }
            }
        } else {
            int max_toks = std::max(1, static_cast<int>(gpu_staging_bytes / token_bytes));
            for (int l = 0; l < num_layers && e == cudaSuccess; ++l) {
                for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                    size_t base_tok_off = (static_cast<size_t>(l) * static_cast<size_t>(kv_dim) + static_cast<size_t>(kv)) * static_cast<size_t>(num_tokens);
                    for (int t0 = skip_prefix_n_tokens; t0 < num_tokens && e == cudaSuccess; t0 += max_toks) {
                        int cur_t = std::min(max_toks, num_tokens - t0);
                        size_t chunk_bytes = static_cast<size_t>(cur_t) * token_bytes;
                        size_t h_off = (base_tok_off + static_cast<size_t>(t0)) * token_bytes;
                        if (is_h2d) {
                            e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                            if (e != cudaSuccess) break;
                            e = launch_lmcache_multi_layer_kernel(
                                g_stage, d_ptrs, d_slots, num_layers,
                                kv, 1, l, 1, t0, cur_t,
                                static_cast<size_t>(cur_t), static_cast<size_t>(cur_t),
                                token_bytes, page_buffer_size, block_size, head_bytes,
                                block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                            );
                        } else {
                            e = launch_lmcache_multi_layer_kernel(
                                g_stage, d_ptrs, d_slots, num_layers,
                                kv, 1, l, 1, t0, cur_t,
                                static_cast<size_t>(cur_t), static_cast<size_t>(cur_t),
                                token_bytes, page_buffer_size, block_size, head_bytes,
                                block_stride_bytes, direction, kv_layout, d_oob_flag, stream
                            );
                            if (e != cudaSuccess) break;
                            if (!has_holes) {
                                e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                            } else {
                                e = d2h_copy_valid_runs_slice(
                                    h_base, g_stage, h_off, 0,
                                    t0, cur_t, token_bytes, valid_runs, stream
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    if (sc_ptr) {
        if (d_oob_flag != nullptr) e = combine_err(e, sc_ptr->mark_oob_flag_done(stream));
        e = combine_err(e, sc_ptr->mark_u64_done(ptr_slot, stream));
        e = combine_err(e, sc_ptr->mark_i64_done(id_slot, stream));
    }
    return static_cast<int>(e);
}

// ============================================================================
// LMCache-Native Single-Layer KV Transfer (Fixes #1, #4, #7)
// ============================================================================
int ppu_lmcache_single_layer_kv_transfer(
    void* lmc_layer_buffer,
    int kv_buffer_on_device,
    uint64_t paged_kv_ptr_0,
    uint64_t paged_kv_ptr_1,
    const int64_t* slot_mapping_h,
    const int64_t* slot_mapping_d,
    int num_tokens,
    size_t token_bytes,
    int page_buffer_size,
    int block_size,
    size_t head_bytes,
    int64_t block_stride_bytes,
    int direction,
    int kv_layout,
    int token_major,
    int flags,
    void* gpu_staging_buf,
    size_t gpu_staging_bytes,
    int device_id,
    void* cuda_stream
) {
    if (num_tokens <= 0 || token_bytes == 0) return 0;
    if (!lmc_layer_buffer || !layout_is_valid(kv_layout) || block_size <= 0 || page_buffer_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!slot_mapping_h && !slot_mapping_d) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (layout_is_hnd(kv_layout) && (head_bytes == 0 || (token_bytes % head_bytes) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (direction != PPU_KV_H2D && direction != PPU_KV_D2H) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int kv_dim = layout_kv_dim(kv_layout);
    const bool is_h2d = (direction == PPU_KV_H2D);
    const size_t min_unit_bytes = token_major ? (static_cast<size_t>(kv_dim) * token_bytes) : token_bytes;
    if (!kv_buffer_on_device && (!gpu_staging_buf || gpu_staging_bytes < min_unit_bytes)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    CudaDeviceGuard device(device_id);
    if (device.status != cudaSuccess) return static_cast<int>(device.status);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);

    const bool skip_fetch = (flags & PPU_LMC_FLAG_SKIP_HOST_SLOT_FETCH) != 0;
    const bool need_fetch_slots = (slot_mapping_h == nullptr) &&
                                  ((!is_h2d && !kv_buffer_on_device) || !skip_fetch);
    const bool need_oob_flag = (slot_mapping_h == nullptr && !need_fetch_slots);
    const bool need_scratch = (slot_mapping_d == nullptr) || need_fetch_slots || need_oob_flag;

    DeviceScratch* sc_ptr = need_scratch ? &get_scratch(device_id) : nullptr;
    std::unique_lock<std::mutex> lk;
    if (sc_ptr) {
        lk = std::unique_lock<std::mutex>(sc_ptr->mu);
    }

    int32_t* d_oob_flag = nullptr;
    cudaError_t e = cudaSuccess;
    if (need_oob_flag) {
        e = sc_ptr->ensure_oob_flag_for_stream(stream, &d_oob_flag);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    const int64_t* effective_slots_h = slot_mapping_h;
    if (effective_slots_h == nullptr && need_fetch_slots) {
        e = sc_ptr->fetch_device_slots_to_host(slot_mapping_d, num_tokens, stream, &effective_slots_h);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    bool has_holes = false;
    thread_local std::vector<TokenRun> valid_runs;
    if (effective_slots_h != nullptr) {
        e = validate_and_extract_runs(
            effective_slots_h, 0, num_tokens, page_buffer_size, is_h2d, &has_holes, valid_runs
        );
        if (e != cudaSuccess) return static_cast<int>(e);
        if (valid_runs.empty()) return 0;
    }

    const int64_t* d_slots = slot_mapping_d;
    int id_slot = -1;
    if (!d_slots) {
        e = sc_ptr->upload_i64(slot_mapping_h, num_tokens, stream, &d_slots, &id_slot);
        if (e != cudaSuccess) return static_cast<int>(e);
    }

    auto launch_single = [&](uint8_t* buf, int kv_off, int cur_kv, int tok_off, int cur_tok) -> cudaError_t {
        dim3 grid(static_cast<unsigned int>(cur_tok), static_cast<unsigned int>(cur_kv), 1);
        dim3 block(choose_token_block_threads(token_bytes), 1, 1);
        if (direction == PPU_KV_D2H) {
            lmcache_single_layer_transfer_kernel<true><<<grid, block, 0, stream>>>(
                buf, paged_kv_ptr_0, paged_kv_ptr_1, d_slots,
                kv_off, tok_off, cur_tok, cur_kv, token_major,
                token_bytes, page_buffer_size, block_size, head_bytes,
                block_stride_bytes, kv_layout, d_oob_flag
            );
        } else {
            lmcache_single_layer_transfer_kernel<false><<<grid, block, 0, stream>>>(
                buf, paged_kv_ptr_0, paged_kv_ptr_1, d_slots,
                kv_off, tok_off, cur_tok, cur_kv, token_major,
                token_bytes, page_buffer_size, block_size, head_bytes,
                block_stride_bytes, kv_layout, d_oob_flag
            );
        }
        return cudaGetLastError();
    };

    if (kv_buffer_on_device) {
        e = launch_single(reinterpret_cast<uint8_t*>(lmc_layer_buffer), 0, kv_dim, 0, num_tokens);
        if (sc_ptr) {
            if (d_oob_flag != nullptr) e = combine_err(e, sc_ptr->mark_oob_flag_done(stream));
            e = combine_err(e, sc_ptr->mark_i64_done(id_slot, stream));
        }
        return static_cast<int>(e);
    }

    uint8_t* h_base = reinterpret_cast<uint8_t*>(lmc_layer_buffer);
    uint8_t* g_stage = reinterpret_cast<uint8_t*>(gpu_staging_buf);
    const size_t full_bytes = static_cast<size_t>(kv_dim) * static_cast<size_t>(num_tokens) * token_bytes;
    const size_t tok_unit_bytes = token_major ? (static_cast<size_t>(kv_dim) * token_bytes) : token_bytes;

    if (full_bytes <= gpu_staging_bytes) {
        if (is_h2d) {
            e = cudaMemcpyAsync(g_stage, h_base, full_bytes, cudaMemcpyHostToDevice, stream);
            if (e == cudaSuccess) e = launch_single(g_stage, 0, kv_dim, 0, num_tokens);
        } else {
            e = launch_single(g_stage, 0, kv_dim, 0, num_tokens);
            if (e == cudaSuccess) {
                if (!has_holes) {
                    e = cudaMemcpyAsync(h_base, g_stage, full_bytes, cudaMemcpyDeviceToHost, stream);
                } else if (token_major) {
                    e = d2h_copy_valid_runs_slice(
                        h_base, g_stage, 0, 0, 0, num_tokens, tok_unit_bytes, valid_runs, stream
                    );
                } else {
                    size_t plane_bytes = static_cast<size_t>(num_tokens) * token_bytes;
                    for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
                        size_t off_b = static_cast<size_t>(kv) * plane_bytes;
                        e = d2h_copy_valid_runs_slice(
                            h_base, g_stage, off_b, off_b, 0, num_tokens, token_bytes, valid_runs, stream
                        );
                    }
                }
            }
        }
    } else if (token_major) {
        int max_toks = std::max(1, static_cast<int>(gpu_staging_bytes / tok_unit_bytes));
        for (int t0 = 0; t0 < num_tokens && e == cudaSuccess; t0 += max_toks) {
            int cur_t = std::min(max_toks, num_tokens - t0);
            size_t chunk_bytes = static_cast<size_t>(cur_t) * tok_unit_bytes;
            size_t h_off = static_cast<size_t>(t0) * tok_unit_bytes;
            if (is_h2d) {
                e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                if (e != cudaSuccess) break;
                e = launch_single(g_stage, 0, kv_dim, t0, cur_t);
            } else {
                e = launch_single(g_stage, 0, kv_dim, t0, cur_t);
                if (e != cudaSuccess) break;
                if (!has_holes) {
                    e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                } else {
                    e = d2h_copy_valid_runs_slice(
                        h_base, g_stage, h_off, 0, t0, cur_t, tok_unit_bytes, valid_runs, stream
                    );
                }
            }
        }
    } else {
        int max_toks = std::max(1, static_cast<int>(gpu_staging_bytes / token_bytes));
        for (int kv = 0; kv < kv_dim && e == cudaSuccess; ++kv) {
            for (int t0 = 0; t0 < num_tokens && e == cudaSuccess; t0 += max_toks) {
                int cur_t = std::min(max_toks, num_tokens - t0);
                size_t chunk_bytes = static_cast<size_t>(cur_t) * token_bytes;
                size_t h_off = (static_cast<size_t>(kv) * static_cast<size_t>(num_tokens) + static_cast<size_t>(t0)) * token_bytes;
                if (is_h2d) {
                    e = cudaMemcpyAsync(g_stage, h_base + h_off, chunk_bytes, cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) break;
                    e = launch_single(g_stage, kv, 1, t0, cur_t);
                } else {
                    e = launch_single(g_stage, kv, 1, t0, cur_t);
                    if (e != cudaSuccess) break;
                    if (!has_holes) {
                        e = cudaMemcpyAsync(h_base + h_off, g_stage, chunk_bytes, cudaMemcpyDeviceToHost, stream);
                    } else {
                        e = d2h_copy_valid_runs_slice(
                            h_base, g_stage, h_off, 0, t0, cur_t, token_bytes, valid_runs, stream
                        );
                    }
                }
            }
        }
    }

    if (sc_ptr) {
        if (d_oob_flag != nullptr) e = combine_err(e, sc_ptr->mark_oob_flag_done(stream));
        e = combine_err(e, sc_ptr->mark_i64_done(id_slot, stream));
    }
    return static_cast<int>(e);
}

}  // extern "C"
