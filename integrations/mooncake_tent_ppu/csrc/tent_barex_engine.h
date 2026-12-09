// Copyright 2026 zw810e-infra Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef TENT_BAREX_ENGINE_H_
#define TENT_BAREX_ENGINE_H_

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace accl {
namespace barex {
class XChannel;
class XConnector;
class XContext;
class XDevice;
class XListener;
class XSimpleMempool;
class XThreadpool;
}  // namespace barex
}  // namespace accl

namespace mooncake {
namespace tent {
namespace barex {

// Empirically verified PPU-ZW810E + vsolar_0 (SolarRDMA / alixpu_peermem)
// maximum single VRAM MR size. Single ibv_reg_mr() > 64 MiB (e.g. 128 MiB)
// fails with ENOMEM (errno=12) -> BAREX_ERR_MR.
constexpr uint64_t kDefaultMaxVramMrChunkBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDefaultMaxCpuMrChunkBytes = 64ULL * 1024ULL * 1024ULL;
constexpr uint64_t kDefaultMaxSliceBytes = 64ULL * 1024ULL * 1024ULL;

enum class OpCode : int {
    READ = 0,
    WRITE = 1,
};

enum class TaskStatus : int {
    INITIAL = 0,
    PENDING = 1,
    COMPLETED = 2,
    FAILED = 3,
    TIMEOUT = 4,
};

enum class VmmProbeResult : int {
    kNotVmm = 0,      // Confirmed non-VMM (CUDA_ERROR_INVALID_VALUE)
    kIsVmm = 1,       // Confirmed CUDA VMM (CUDA_SUCCESS)
    kProbeError = -1  // Unexpected driver error -> must fail closed
};

struct MrChunk {
    uint64_t addr = 0;
    uint64_t length = 0;
    uint32_t lkey = 0;
    uint32_t rkey = 0;
    int nic_id = 0;
    // Per-NIC MR keys (keyed by Barex XDevice::GetId()).
    std::map<int, uint32_t> nic_lkeys;
    std::map<int, uint32_t> nic_rkeys;

    bool lookupLkey(int target_nic_id, uint32_t& out_lkey) const {
        auto it = nic_lkeys.find(target_nic_id);
        if (it != nic_lkeys.end()) {
            out_lkey = it->second;
            return true;
        }
        if (target_nic_id < 0 && nic_lkeys.size() == 1) {
            out_lkey = nic_lkeys.begin()->second;
            return true;
        }
        return false;
    }

    bool lookupRkey(int target_nic_id, uint32_t& out_rkey) const {
        auto it = nic_rkeys.find(target_nic_id);
        if (it != nic_rkeys.end()) {
            out_rkey = it->second;
            return true;
        }
        if (target_nic_id < 0 && nic_rkeys.size() == 1) {
            out_rkey = nic_rkeys.begin()->second;
            return true;
        }
        return false;
    }
};

struct RegisteredBuffer {
    uint64_t id = 0;
    uint64_t base_addr = 0;
    uint64_t total_length = 0;
    bool is_gpu = false;
    int device_id = 0;
    size_t initial_chunk_entries = 0;
    std::vector<MrChunk> chunks;
    std::vector<uint8_t> chunk_deregistered;
    std::atomic<uint64_t> inflight_ops{0};
    std::atomic<bool> unregistered{false};
    std::atomic<bool> deregistering{false};
    std::atomic<bool> quarantined{false};
    std::atomic<bool> deregister_deferred{false};
    std::atomic<bool> deregistered{false};
};

struct RemoteBufferDesc {
    uint64_t id = 0;
    uint64_t base_addr = 0;
    uint64_t total_length = 0;
    bool is_gpu = false;
    size_t initial_chunk_entries = 0;
    std::vector<MrChunk> chunks;
};

struct PlannedSpan {
    uint64_t local_addr = 0;
    uint64_t remote_addr = 0;
    uint64_t length = 0;
    uint32_t lkey = 0;
    uint32_t rkey = 0;
    int local_nic_id = 0;
    int remote_nic_id = 0;
    size_t local_chunk_idx = 0;
    size_t remote_chunk_idx = 0;
};

struct TransferRequest {
    OpCode opcode = OpCode::WRITE;
    uint64_t peer_id = 0;
    uint64_t local_addr = 0;
    uint64_t remote_addr = 0;
    uint64_t length = 0;
};

struct TransferResult {
    TaskStatus status = TaskStatus::INITIAL;
    size_t num_spans = 0;
    uint64_t transferred_bytes = 0;
    std::string error_message;
};

struct EngineConfig {
    int listen_port = 0;  // 0 = auto-select available port in [17000, 35000]
    int thread_count = 4;
    uint64_t max_vram_mr_chunk_bytes = kDefaultMaxVramMrChunkBytes;
    uint64_t max_cpu_mr_chunk_bytes = kDefaultMaxCpuMrChunkBytes;
    uint64_t max_slice_bytes = kDefaultMaxSliceBytes;
    bool reject_vmm_buffers = true;
};

// Pure interval-intersection planner that splits an arbitrary (local_addr,
// remote_addr, length) transfer across local and remote MR chunks (e.g., 64 MiB
// PPU-ZW810E VRAM MR boundaries) and binds exact per-NIC (lkey, rkey) values.
bool planChunkedSpans(const std::vector<MrChunk>& local_chunks,
                      const std::vector<MrChunk>& remote_chunks,
                      uint64_t local_addr, uint64_t remote_addr,
                      uint64_t length, uint64_t max_slice_bytes,
                      int local_nic_id, int remote_nic_id,
                      std::vector<PlannedSpan>& out_spans,
                      std::string& err_msg);

// Fail-closed CUDA VMM probe:
// Returns kNotVmm ONLY when cuMemRetainAllocationHandle() returns
// CUDA_ERROR_INVALID_VALUE. Returns kIsVmm on CUDA_SUCCESS, and kProbeError
// (with out_cu_result set) on any unexpected driver error.
VmmProbeResult probeCudaVmmStatus(const void* ptr, int& out_cu_result);

// Convenience wrapper: returns 1 (VMM), 0 (confirmed non-VMM), -1 (probe error).
int isCudaVmmPointer(const void* ptr);

class TentBarexEngine {
   public:
    TentBarexEngine();
    ~TentBarexEngine();

    TentBarexEngine(const TentBarexEngine&) = delete;
    TentBarexEngine& operator=(const TentBarexEngine&) = delete;

    bool init(const EngineConfig& config, std::string& err_msg);
    // Returns true when all DMA drained and all MRs deregistered cleanly;
    // returns false when teardown abandoned active/quarantined DMA or MRs.
    bool shutdown();

    bool isInitialized() const { return initialized_.load(); }
    int listenPort() const { return listen_port_; }
    std::string primaryDeviceName() const;
    int primaryDeviceId() const;

    bool registerBuffer(void* addr, uint64_t length, bool is_gpu, int device_id,
                        std::shared_ptr<RegisteredBuffer>& out_buf,
                        std::string& err_msg,
                        bool* out_rollback_quarantined = nullptr);
    bool unregisterBuffer(uint64_t buf_id, std::string& err_msg);
    bool isRangeQuarantined(uint64_t addr, uint64_t length) const;
    bool getRegisteredBuffer(uint64_t buf_id,
                             std::shared_ptr<RegisteredBuffer>& out_buf) const;
    bool getRegisteredBufferChunks(uint64_t buf_id,
                                   std::vector<MrChunk>& out_chunks) const;

    // Diagnostic helper: invokes a single unchunked XSimpleMempool::RegUserMr()
    // call (bypassing 64 MiB chunking and VMM pre-check) and immediately
    // deregisters on success. Returns BarexResult integer code (0 = success).
    int probeRawRegUserMr(void* addr, uint64_t length, bool is_gpu,
                          int device_id, std::string& err_msg);

    bool connectPeer(uint64_t peer_id, const std::string& peer_ip,
                     int peer_port, int num_channels, std::string& err_msg);
    void disconnectPeer(uint64_t peer_id);

    bool registerRemoteBuffer(uint64_t peer_id, const RemoteBufferDesc& desc,
                              std::string& err_msg);
    void unregisterRemoteBuffer(uint64_t peer_id, uint64_t remote_buf_id);

    bool executeTransferBatchSync(const std::vector<TransferRequest>& requests,
                                  int timeout_ms, TransferResult& out_result);

   private:
    using RangeKey = std::pair<uint64_t, uint64_t>;

    struct ManagedChannel {
        std::mutex op_mu;
        accl::barex::XChannel* raw = nullptr;
        std::atomic<bool> closed{false};
        std::atomic<bool> destroyed{false};
    };

    struct PeerState {
        std::string ip;
        int port = 0;
        std::vector<std::shared_ptr<ManagedChannel>> channels;
        std::atomic<uint64_t> rr_cursor{0};
        // Keyed by (base_addr, total_length) for exact registration identity.
        std::map<RangeKey, RemoteBufferDesc> remote_buffers;
    };

    // Heap-allocated runtime core shared between TentBarexEngine and every
    // armed Barex async callback so callbacks never dereference a destroyed
    // TentBarexEngine even if teardown times out with posted RDMA work.
    struct BarexRuntimeCore {
        std::atomic<bool> shutting_down{false};
        std::atomic<bool> abandoned{false};

        mutable std::shared_mutex mempool_mu;
        accl::barex::XSimpleMempool* mempool = nullptr;
        accl::barex::XThreadpool* client_threadpool = nullptr;
        std::vector<accl::barex::XContext*> client_contexts;
        accl::barex::XConnector* connector = nullptr;

        std::mutex inbound_channels_mu;
        std::unordered_set<accl::barex::XChannel*> inbound_channels;

        mutable std::shared_mutex local_buf_mu;
        // Sole source of truth keyed by (base_addr, total_length). Active,
        // deregistering, deferred, and quarantined buffers live exclusively in
        // local_buffers_by_key so there are never duplicate records or
        // double-DeregUserMr attempts.
        std::map<RangeKey, std::shared_ptr<RegisteredBuffer>>
            local_buffers_by_key;
        std::unordered_map<uint64_t, RangeKey> local_buf_id_to_key;
        std::map<RangeKey, bool> pending_registrations;

        std::atomic<uint64_t> inflight_ops{0};
        std::mutex drain_mu;
        std::condition_variable drain_cv;

        bool deregisterBufferChunks(
            const std::shared_ptr<RegisteredBuffer>& buf,
            std::string* err_msg = nullptr);
        void releaseBufferPin(const std::shared_ptr<RegisteredBuffer>& buf);
        void onOpFinished(size_t count = 1);
    };

    struct BufferPin {
        std::shared_ptr<BarexRuntimeCore> core;
        std::shared_ptr<RegisteredBuffer> buf;

        BufferPin() = default;
        BufferPin(std::shared_ptr<BarexRuntimeCore> c,
                  std::shared_ptr<RegisteredBuffer> b)
            : core(std::move(c)), buf(std::move(b)) {}
        BufferPin(BufferPin&& other) noexcept
            : core(std::move(other.core)), buf(std::move(other.buf)) {}
        BufferPin& operator=(BufferPin&& other) noexcept {
            if (this != &other) {
                release();
                core = std::move(other.core);
                buf = std::move(other.buf);
            }
            return *this;
        }
        BufferPin(const BufferPin&) = delete;
        BufferPin& operator=(const BufferPin&) = delete;
        ~BufferPin() { release(); }

        void release() {
            if (buf && core) {
                auto c = std::move(core);
                auto b = std::move(buf);
                c->releaseBufferPin(b);
            }
            core.reset();
        }

        std::shared_ptr<RegisteredBuffer> handoff() {
            core.reset();
            return std::move(buf);
        }
    };

    void stopInboundServerPath();
    void closeManagedChannel(const std::shared_ptr<ManagedChannel>& mch);
    bool rangesOverlapLocked(uint64_t addr, uint64_t length) const;
    bool pinLocalBufferLocked(uint64_t addr, uint64_t length,
                              BufferPin& out_pin);
    const RemoteBufferDesc* findRemoteBufferLocked(const PeerState& peer,
                                                   uint64_t addr,
                                                   uint64_t length) const;

    EngineConfig config_;
    std::atomic<bool> initialized_{false};
    int listen_port_ = 0;

    std::vector<accl::barex::XDevice*> devices_;
    accl::barex::XThreadpool* server_threadpool_ = nullptr;
    std::vector<accl::barex::XContext*> server_contexts_;
    accl::barex::XListener* listener_ = nullptr;

    std::shared_ptr<BarexRuntimeCore> core_;
    std::atomic<uint64_t> next_buf_id_{1};

    mutable std::shared_mutex peers_mu_;
    std::unordered_map<uint64_t, std::unique_ptr<PeerState>> peers_;
};

}  // namespace barex
}  // namespace tent
}  // namespace mooncake

// C ABI for Python ctypes / cross-language consumers.
extern "C" {

struct TentBarexChunkC {
    uint64_t addr;
    uint64_t length;
    uint32_t lkey;
    uint32_t rkey;
    int32_t nic_id;
};

void* tent_barex_create(int listen_port, uint64_t max_vram_mr_chunk_bytes,
                        uint64_t max_cpu_mr_chunk_bytes, int reject_vmm,
                        char* err_buf, size_t err_len);

// Embedded SHA-256 of build sources (-DTENT_BAREX_SOURCE_SHA256) so one atomic
// .so rename publishes both code and digest indivisibly (no separate sidecar).
const char* tent_barex_build_sha256(void);

// Returns 0 when all DMA drained and MRs deregistered cleanly; returns
// non-zero (ETIMEDOUT) if teardown abandoned active/quarantined DMA or MRs.
int tent_barex_destroy(void* handle);

int tent_barex_listen_port(void* handle);

int tent_barex_device_name(void* handle, char* out_buf, size_t out_len);

int tent_barex_is_vmm_ptr(uint64_t addr);

// Returns 0 on success, -2 if registration failed AND rollback left one or
// more chunks quarantined in the overlap index, or -1 on clean failure.
int tent_barex_register_buffer(void* handle, uint64_t addr, uint64_t length,
                               int is_gpu, int device_id, uint64_t* out_buf_id,
                               size_t* out_num_chunks, char* err_buf,
                               size_t err_len);

// Returns 1 if any quarantined MR overlaps [addr, addr + length), else 0.
int tent_barex_is_range_quarantined(void* handle, uint64_t addr,
                                    uint64_t length);

int tent_barex_get_buffer_chunks(void* handle, uint64_t buf_id,
                                 TentBarexChunkC* out_chunks,
                                 size_t max_chunks);

int tent_barex_unregister_buffer(void* handle, uint64_t buf_id, char* err_buf,
                                 size_t err_len);

int tent_barex_raw_reg_probe(void* handle, uint64_t addr, uint64_t length,
                             int is_gpu, int device_id, char* err_buf,
                             size_t err_len);

int tent_barex_connect_peer(void* handle, uint64_t peer_id, const char* peer_ip,
                            int peer_port, int num_channels, char* err_buf,
                            size_t err_len);

void tent_barex_disconnect_peer(void* handle, uint64_t peer_id);

int tent_barex_register_remote_buffer(void* handle, uint64_t peer_id,
                                      uint64_t remote_buf_id,
                                      uint64_t base_addr, uint64_t total_length,
                                      int is_gpu, const TentBarexChunkC* chunks,
                                      size_t num_chunks, char* err_buf,
                                      size_t err_len);

void tent_barex_unregister_remote_buffer(void* handle, uint64_t peer_id,
                                         uint64_t remote_buf_id);

int tent_barex_transfer_sync(void* handle, uint64_t peer_id, int opcode,
                             uint64_t local_addr, uint64_t remote_addr,
                             uint64_t length, int timeout_ms,
                             size_t* out_num_spans,
                             uint64_t* out_transferred_bytes, char* err_buf,
                             size_t err_len);

int tent_barex_transfer_batch_sync(void* handle, uint64_t peer_id, int opcode,
                                   const uint64_t* local_addrs,
                                   const uint64_t* remote_addrs,
                                   const uint64_t* lengths, size_t count,
                                   int timeout_ms, size_t* out_num_spans,
                                   uint64_t* out_transferred_bytes,
                                   char* err_buf, size_t err_len);

}  // extern "C"

#endif  // TENT_BAREX_ENGINE_H_
