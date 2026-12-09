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

#include "tent_barex_engine.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <random>
#include <sstream>
#include <thread>

#ifndef CMAKE_INCLUDE
#define CMAKE_INCLUDE 1
#endif
#ifndef TENT_BAREX_SOURCE_SHA256
#define TENT_BAREX_SOURCE_SHA256 "unknown"
#endif
#include <accl/barex/barex.h>
#include <accl/barex/xchannel.h>
#include <accl/barex/xconfig_util.h>
#include <accl/barex/xconnector.h>
#include <accl/barex/xcontext.h>
#include <accl/barex/xdevice_manager.h>
#include <accl/barex/xlistener.h>
#include <accl/barex/xsimple_mempool.h>
#include <accl/barex/xthreadpool.h>

namespace mooncake {
namespace tent {
namespace barex {

namespace {

using accl::barex::BAREX_ERR_CHANNEL_STAT;
using accl::barex::BAREX_ERR_MR;
using accl::barex::BAREX_SUCCESS;
using accl::barex::BarexResult;
using accl::barex::BarexResultStrings;
using accl::barex::ContextConfig;
using accl::barex::CPU;
using accl::barex::device_type;
using accl::barex::GPU;
using accl::barex::memp_t;
using accl::barex::rw_memp_t;
using accl::barex::Status;
using accl::barex::TCP_V4;
using accl::barex::TIMER_5S;
using accl::barex::x_msg_header;
using accl::barex::XChannel;
using accl::barex::XChannelCallback;
using accl::barex::XConfigUtil;
using accl::barex::XConnector;
using accl::barex::XContext;
using accl::barex::XDevice;
using accl::barex::XDeviceManager;
using accl::barex::XListener;
using accl::barex::XSimpleMempool;
using accl::barex::XThreadpool;

class NoOpChannelCallback : public XChannelCallback {
   public:
    void OnRecvCall(XChannel* /*channel*/, char* /*buf*/, size_t /*len*/,
                    x_msg_header /*header*/) override {}
};

std::string barexResultStr(BarexResult res) {
    auto it = BarexResultStrings.find(res);
    if (it != BarexResultStrings.end()) {
        return std::string(it->second) + " (" + std::to_string(int(res)) + ")";
    }
    return "BAREX_RESULT(" + std::to_string(int(res)) + ")";
}

int pickAvailableTcpPort() {
    int min_port = 17000;
    int max_port = 35000;
    if (const char* env = std::getenv("ACCL_MIN_PORT")) {
        int v = std::atoi(env);
        if (v > 1024 && v < 65536) min_port = v;
    }
    if (const char* env = std::getenv("ACCL_MAX_PORT")) {
        int v = std::atoi(env);
        if (v > min_port && v < 65536) max_port = v;
    }
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(min_port, max_port);
    for (int attempt = 0; attempt < 256; ++attempt) {
        int candidate = dist(gen);
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) continue;
        int opt = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
        addr.sin_port = htons(static_cast<uint16_t>(candidate));
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            ::close(fd);
            return candidate;
        }
        ::close(fd);
    }
    return 0;
}

CUresult ensureCudaDriver() {
    static std::once_flag once;
    static CUresult res = CUDA_ERROR_NOT_INITIALIZED;
    std::call_once(once, []() { res = cuInit(0); });
    return res;
}

template <typename MapT>
bool mapHasOverlap(const MapT& m, uint64_t addr, uint64_t length,
                   bool ignore_exact_match = false) {
    auto it = m.upper_bound({addr, std::numeric_limits<uint64_t>::max()});
    if (it != m.begin()) {
        auto prev = std::prev(it);
        if (!(ignore_exact_match && prev->first.first == addr &&
              prev->first.second == length)) {
            if (prev->first.first + prev->first.second > addr) return true;
        }
    }
    if (it != m.end()) {
        if (!(ignore_exact_match && it->first.first == addr &&
              it->first.second == length)) {
            if (addr + length > it->first.first) return true;
        }
    }
    return false;
}

}  // namespace

VmmProbeResult probeCudaVmmStatus(const void* ptr, int& out_cu_result) {
    out_cu_result = static_cast<int>(CUDA_ERROR_INVALID_VALUE);
    if (!ptr) {
        return VmmProbeResult::kProbeError;
    }
    CUresult init_res = ensureCudaDriver();
    if (init_res != CUDA_SUCCESS) {
        out_cu_result = static_cast<int>(init_res);
        return VmmProbeResult::kProbeError;
    }
    CUmemGenericAllocationHandle handle = 0;
    CUresult r = cuMemRetainAllocationHandle(&handle, const_cast<void*>(ptr));
    out_cu_result = static_cast<int>(r);
    if (r == CUDA_SUCCESS) {
        (void)cuMemRelease(handle);
        return VmmProbeResult::kIsVmm;
    }
    if (r == CUDA_ERROR_INVALID_VALUE) {
        // Confirmed non-VMM allocation (e.g., standard cudaMalloc).
        return VmmProbeResult::kNotVmm;
    }
    // Unexpected CUDA driver error -> fail closed rather than assuming non-VMM.
    return VmmProbeResult::kProbeError;
}

int isCudaVmmPointer(const void* ptr) {
    int cu_res = 0;
    return static_cast<int>(probeCudaVmmStatus(ptr, cu_res));
}

bool planChunkedSpans(const std::vector<MrChunk>& local_chunks,
                      const std::vector<MrChunk>& remote_chunks,
                      uint64_t local_addr, uint64_t remote_addr,
                      uint64_t length, uint64_t max_slice_bytes,
                      int local_nic_id, int remote_nic_id,
                      std::vector<PlannedSpan>& out_spans,
                      std::string& err_msg) {
    out_spans.clear();
    if (length == 0) {
        err_msg = "Transfer length must be > 0";
        return false;
    }
    if (local_chunks.empty() || remote_chunks.empty()) {
        err_msg = "Local or remote MR chunk list is empty";
        return false;
    }
    if (local_addr + length < local_addr ||
        remote_addr + length < remote_addr) {
        err_msg = "Address + length overflow";
        return false;
    }

    auto find_chunk = [](const std::vector<MrChunk>& chunks,
                         uint64_t addr) -> size_t {
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (addr >= chunks[i].addr &&
                addr < chunks[i].addr + chunks[i].length) {
                return i;
            }
        }
        return chunks.size();
    };

    size_t li = find_chunk(local_chunks, local_addr);
    size_t ri = find_chunk(remote_chunks, remote_addr);
    if (li >= local_chunks.size()) {
        std::ostringstream oss;
        oss << "Local address 0x" << std::hex << local_addr
            << " is not covered by any registered local MR chunk";
        err_msg = oss.str();
        return false;
    }
    if (ri >= remote_chunks.size()) {
        std::ostringstream oss;
        oss << "Remote address 0x" << std::hex << remote_addr
            << " is not covered by any registered remote MR chunk";
        err_msg = oss.str();
        return false;
    }

    const uint64_t slice_cap =
        max_slice_bytes > 0 ? max_slice_bytes : kDefaultMaxSliceBytes;
    uint64_t remaining = length;
    uint64_t cur_local = local_addr;
    uint64_t cur_remote = remote_addr;

    while (remaining > 0) {
        if (li >= local_chunks.size() || ri >= remote_chunks.size()) {
            err_msg = "Transfer range extends past registered MR chunks";
            out_spans.clear();
            return false;
        }
        const auto& lc = local_chunks[li];
        const auto& rc = remote_chunks[ri];
        if (cur_local < lc.addr || cur_local >= lc.addr + lc.length) {
            err_msg = "Discontiguous local MR chunk coverage";
            out_spans.clear();
            return false;
        }
        if (cur_remote < rc.addr || cur_remote >= rc.addr + rc.length) {
            err_msg = "Discontiguous remote MR chunk coverage";
            out_spans.clear();
            return false;
        }

        uint32_t lkey = 0;
        if (!lc.lookupLkey(local_nic_id, lkey)) {
            err_msg = "Local MR chunk missing lkey for channel local_nic_id=" +
                      std::to_string(local_nic_id);
            out_spans.clear();
            return false;
        }
        uint32_t rkey = 0;
        if (!rc.lookupRkey(remote_nic_id, rkey)) {
            err_msg = "Remote MR chunk missing rkey for channel peer_nic_id=" +
                      std::to_string(remote_nic_id);
            out_spans.clear();
            return false;
        }

        const uint64_t local_avail = (lc.addr + lc.length) - cur_local;
        const uint64_t remote_avail = (rc.addr + rc.length) - cur_remote;
        const uint64_t step = std::min<uint64_t>(
            {remaining, local_avail, remote_avail, slice_cap});

        PlannedSpan span;
        span.local_addr = cur_local;
        span.remote_addr = cur_remote;
        span.length = step;
        span.lkey = lkey;
        span.rkey = rkey;
        span.local_nic_id = local_nic_id;
        span.remote_nic_id = remote_nic_id;
        span.local_chunk_idx = li;
        span.remote_chunk_idx = ri;
        out_spans.push_back(span);

        cur_local += step;
        cur_remote += step;
        remaining -= step;
        if (cur_local == lc.addr + lc.length) ++li;
        if (cur_remote == rc.addr + rc.length) ++ri;
    }

    return true;
}

TentBarexEngine::TentBarexEngine() : core_(std::make_shared<BarexRuntimeCore>()) {}

TentBarexEngine::~TentBarexEngine() { (void)shutdown(); }

bool TentBarexEngine::BarexRuntimeCore::deregisterBufferChunks(
    const std::shared_ptr<RegisteredBuffer>& buf, std::string* err_msg) {
    if (!buf) return true;
    if (buf->inflight_ops.load(std::memory_order_acquire) > 0) {
        if (err_msg) *err_msg = "Buffer still has in-flight RDMA ops";
        return false;
    }
    if (buf->deregistered.load(std::memory_order_acquire)) {
        return true;
    }

    // 1. Snapshot chunks under local_buf_mu (never holding mempool_mu).
    std::vector<MrChunk> chunks_snapshot;
    std::vector<uint8_t> dereg_flags;
    {
        std::shared_lock<std::shared_mutex> lk(local_buf_mu);
        chunks_snapshot = buf->chunks;
        dereg_flags = buf->chunk_deregistered;
    }
    if (dereg_flags.size() != chunks_snapshot.size()) {
        dereg_flags.assign(chunks_snapshot.size(), 0);
    }

    // 2. Run DeregUserMr out of local_buf_mu on the local snapshot.
    const device_type dtype = buf->is_gpu ? GPU : CPU;
    bool all_ok = true;
    std::string first_err;
    {
        std::shared_lock<std::shared_mutex> mg(mempool_mu);
        if (!mempool) {
            if (err_msg) *err_msg = "Barex mempool is unavailable";
            return false;
        }
        for (size_t idx = chunks_snapshot.size(); idx > 0; --idx) {
            const size_t i = idx - 1;
            if (dereg_flags[i]) continue;
            BarexResult br = mempool->DeregUserMr(
                reinterpret_cast<void*>(chunks_snapshot[i].addr), dtype);
            if (br == BAREX_SUCCESS) {
                dereg_flags[i] = 1;
            } else {
                all_ok = false;
                if (first_err.empty()) {
                    first_err = "DeregUserMr failed on chunk " +
                                std::to_string(i) + ": " + barexResultStr(br);
                }
            }
        }
    }

    // 3. Re-acquire unique local_buf_mu BEFORE mutating buf->chunks so
    //    getRegisteredBufferChunks() holding shared local_buf_mu can never race.
    {
        std::unique_lock<std::shared_mutex> lk(local_buf_mu);
        if (all_ok) {
            buf->chunks.clear();
            buf->chunk_deregistered.clear();
            buf->deregistered.store(true, std::memory_order_release);
            return true;
        }
        std::vector<MrChunk> surviving;
        surviving.reserve(chunks_snapshot.size());
        for (size_t i = 0; i < chunks_snapshot.size(); ++i) {
            if (!dereg_flags[i]) {
                surviving.push_back(chunks_snapshot[i]);
            }
        }
        buf->chunks = std::move(surviving);
        buf->chunk_deregistered.assign(buf->chunks.size(), 0);
    }
    if (err_msg) *err_msg = first_err;
    return false;
}

void TentBarexEngine::BarexRuntimeCore::releaseBufferPin(
    const std::shared_ptr<RegisteredBuffer>& buf) {
    if (!buf) return;
    if (buf->inflight_ops.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        if (buf->deregister_deferred.load(std::memory_order_acquire)) {
            bool claimed = false;
            {
                std::unique_lock<std::shared_mutex> lk(local_buf_mu);
                if (buf->inflight_ops.load(std::memory_order_acquire) == 0 &&
                    !buf->deregistered.load(std::memory_order_acquire) &&
                    !buf->deregistering.load(std::memory_order_acquire)) {
                    buf->deregistering.store(true, std::memory_order_release);
                    claimed = true;
                }
            }
            if (claimed) {
                bool ok = deregisterBufferChunks(buf, nullptr);
                std::unique_lock<std::shared_mutex> lk(local_buf_mu);
                buf->deregistering.store(false, std::memory_order_release);
                if (ok) {
                    buf->unregistered.store(true, std::memory_order_release);
                    const RangeKey key{buf->base_addr, buf->total_length};
                    auto it = local_buffers_by_key.find(key);
                    if (it != local_buffers_by_key.end() &&
                        it->second.get() == buf.get()) {
                        local_buffers_by_key.erase(it);
                    }
                    local_buf_id_to_key.erase(buf->id);
                } else {
                    // Keep the single record in local_buffers_by_key (now
                    // containing only surviving failed chunks) marked
                    // quarantined=true.
                    buf->quarantined.store(true, std::memory_order_release);
                }
            }
        }
    }
}

void TentBarexEngine::BarexRuntimeCore::onOpFinished(size_t count) {
    if (count == 0) return;
    if (inflight_ops.fetch_sub(count, std::memory_order_acq_rel) == count) {
        std::lock_guard<std::mutex> dg(drain_mu);
        drain_cv.notify_all();
    }
}

bool TentBarexEngine::init(const EngineConfig& config, std::string& err_msg) {
    if (initialized_.load()) {
        err_msg = "TentBarexEngine is already initialized";
        return false;
    }
    if (!core_ || core_->abandoned.load(std::memory_order_acquire)) {
        core_ = std::make_shared<BarexRuntimeCore>();
    }
    config_ = config;
    if (config_.max_vram_mr_chunk_bytes == 0) {
        config_.max_vram_mr_chunk_bytes = kDefaultMaxVramMrChunkBytes;
    }
    if (config_.max_cpu_mr_chunk_bytes == 0) {
        config_.max_cpu_mr_chunk_bytes = kDefaultMaxCpuMrChunkBytes;
    }
    if (config_.max_slice_bytes == 0) {
        config_.max_slice_bytes = kDefaultMaxSliceBytes;
    }
    if (config_.thread_count <= 0) {
        config_.thread_count = 4;
    }
    core_->shutting_down.store(false, std::memory_order_release);

    XDeviceManager* mgr = nullptr;
    BarexResult res = XDeviceManager::Singleton(mgr);
    if (res != BAREX_SUCCESS || !mgr) {
        err_msg = "XDeviceManager::Singleton failed: " + barexResultStr(res);
        return false;
    }

    devices_ = mgr->AllDevices();
    if (devices_.empty()) {
        err_msg = "No Barex RDMA devices discovered (check vsolar_0 / ibverbs)";
        return false;
    }

    static std::atomic<uint64_t> instance_counter{0};
    const uint64_t inst_id = instance_counter.fetch_add(1);
    const std::string tag = "tent-barex-" + std::to_string(inst_id);

    {
        std::unique_lock<std::shared_mutex> mg(core_->mempool_mu);
        res = XSimpleMempool::NewInstance(core_->mempool, tag + "-mp", devices_);
        if (res != BAREX_SUCCESS || !core_->mempool) {
            err_msg =
                "XSimpleMempool::NewInstance failed: " + barexResultStr(res);
            mg.unlock();
            shutdown();
            return false;
        }
    }

    res = XThreadpool::NewInstance(server_threadpool_, config_.thread_count,
                                   tag + "-srv-tp");
    if (res != BAREX_SUCCESS || !server_threadpool_) {
        err_msg = "Server XThreadpool::NewInstance failed: " +
                  barexResultStr(res);
        shutdown();
        return false;
    }

    res = XThreadpool::NewInstance(core_->client_threadpool,
                                   config_.thread_count, tag + "-cli-tp");
    if (res != BAREX_SUCCESS || !core_->client_threadpool) {
        err_msg = "Client XThreadpool::NewInstance failed: " +
                  barexResultStr(res);
        shutdown();
        return false;
    }

    auto core = core_;
    for (XDevice* dev : devices_) {
        ContextConfig srv_cfg = XConfigUtil::DefaultContextConfig();
        XContext* srv_ctx = nullptr;
        res = XContext::NewInstance(srv_ctx, srv_cfg, new NoOpChannelCallback(),
                                    dev, core_->mempool, server_threadpool_);
        if (res != BAREX_SUCCESS || !srv_ctx) {
            err_msg = "Server XContext::NewInstance failed on " +
                      dev->GetName() + ": " + barexResultStr(res);
            shutdown();
            return false;
        }
        (void)srv_ctx->SetChannelConnectedHook([core](XChannel* ch) {
            if (!ch) return;
            if (core->shutting_down.load(std::memory_order_acquire)) {
                ch->Close();
                ch->Destroy();
                return;
            }
            std::lock_guard<std::mutex> g(core->inbound_channels_mu);
            core->inbound_channels.insert(ch);
        });
        (void)srv_ctx->SetChannelClosedHook([core](XChannel* ch) {
            std::lock_guard<std::mutex> g(core->inbound_channels_mu);
            core->inbound_channels.erase(ch);
        });
        res = srv_ctx->Start();
        if (res != BAREX_SUCCESS) {
            srv_ctx->Shutdown();
            srv_ctx->WaitStop();
            delete srv_ctx;
            err_msg = "Server XContext::Start failed on " + dev->GetName() +
                      ": " + barexResultStr(res);
            shutdown();
            return false;
        }
        server_contexts_.push_back(srv_ctx);

        ContextConfig cli_cfg = XConfigUtil::DefaultContextConfig();
        XContext* cli_ctx = nullptr;
        res = XContext::NewInstance(cli_ctx, cli_cfg, new NoOpChannelCallback(),
                                    dev, core_->mempool,
                                    core_->client_threadpool);
        if (res != BAREX_SUCCESS || !cli_ctx) {
            err_msg = "Client XContext::NewInstance failed on " +
                      dev->GetName() + ": " + barexResultStr(res);
            shutdown();
            return false;
        }
        res = cli_ctx->Start();
        if (res != BAREX_SUCCESS) {
            cli_ctx->Shutdown();
            cli_ctx->WaitStop();
            delete cli_ctx;
            err_msg = "Client XContext::Start failed on " + dev->GetName() +
                      ": " + barexResultStr(res);
            shutdown();
            return false;
        }
        core_->client_contexts.push_back(cli_ctx);
    }

    int desired_port = config_.listen_port;
    bool listen_ok = false;
    const int max_port_tries = (desired_port == 0) ? 16 : 1;
    for (int attempt = 0; attempt < max_port_tries; ++attempt) {
        int port = (desired_port == 0) ? pickAvailableTcpPort() : desired_port;
        if (port <= 0) {
            err_msg = "Unable to find available TCP port for Barex XListener";
            shutdown();
            return false;
        }
        XListener* l = nullptr;
        res = XListener::NewInstance(l, 2, port, TIMER_5S, server_contexts_,
                                     TCP_V4);
        if (res != BAREX_SUCCESS || !l) {
            err_msg = "XListener::NewInstance failed on port " +
                      std::to_string(port) + ": " + barexResultStr(res);
            continue;
        }
        res = l->Listen();
        if (res == BAREX_SUCCESS) {
            listener_ = l;
            listen_port_ = port;
            listen_ok = true;
            break;
        }
        err_msg = "XListener::Listen failed on port " + std::to_string(port) +
                  ": " + barexResultStr(res);
        l->Shutdown();
        l->WaitStop();
        delete l;
    }
    if (!listen_ok) {
        shutdown();
        return false;
    }

    res = XConnector::NewInstance(core_->connector, 2, TIMER_5S,
                                  core_->client_contexts);
    if (res != BAREX_SUCCESS || !core_->connector) {
        err_msg = "XConnector::NewInstance failed: " + barexResultStr(res);
        shutdown();
        return false;
    }

    initialized_.store(true);
    return true;
}

void TentBarexEngine::stopInboundServerPath() {
    if (listener_) {
        listener_->Shutdown();
        listener_->WaitStop();
        delete listener_;
        listener_ = nullptr;
    }
    if (core_) {
        std::vector<XChannel*> inbound;
        {
            std::lock_guard<std::mutex> g(core_->inbound_channels_mu);
            inbound.assign(core_->inbound_channels.begin(),
                           core_->inbound_channels.end());
            core_->inbound_channels.clear();
        }
        for (XChannel* ch : inbound) {
            if (!ch) continue;
            ch->Close();
            ch->Destroy();
        }
    }
    for (XContext* ctx : server_contexts_) {
        if (ctx) {
            ctx->Shutdown();
            ctx->WaitStop();
            delete ctx;
        }
    }
    server_contexts_.clear();
    if (server_threadpool_) {
        server_threadpool_->Shutdown();
        server_threadpool_->WaitStop();
        delete server_threadpool_;
        server_threadpool_ = nullptr;
    }
}

void TentBarexEngine::closeManagedChannel(
    const std::shared_ptr<ManagedChannel>& mch) {
    if (!mch) return;
    XChannel* raw = nullptr;
    {
        std::lock_guard<std::mutex> g(mch->op_mu);
        if (mch->closed.exchange(true, std::memory_order_acq_rel)) return;
        raw = mch->raw;
        mch->raw = nullptr;
    }
    if (!raw) return;
    XConnector* connector = core_ ? core_->connector : nullptr;
    if (connector) {
        auto done = std::make_shared<std::promise<void>>();
        auto fut = done->get_future();
        BarexResult cr =
            connector->CloseChannel(raw, [mch, raw, done](Status /*s*/) {
                if (!mch->destroyed.exchange(true, std::memory_order_acq_rel)) {
                    raw->Destroy();
                }
                try {
                    done->set_value();
                } catch (...) {
                }
            });
        bool cb_completed = false;
        if (cr == BAREX_SUCCESS) {
            cb_completed = (fut.wait_for(std::chrono::milliseconds(500)) ==
                            std::future_status::ready);
            if (!cb_completed) {
                if (!mch->destroyed.exchange(true, std::memory_order_acq_rel)) {
                    raw->Destroy();
                }
            }
        } else {
            if (!mch->destroyed.exchange(true, std::memory_order_acq_rel)) {
                raw->Destroy();
            }
            cb_completed = true;
        }
        // Only call CloseAndDeleteChannel when the async CloseChannel callback
        // is NOT still armed/pending.
        if (cb_completed) {
            if (const char* rc_env = std::getenv("ACCL_RELEASE_CHANNEL");
                rc_env && std::atoi(rc_env) != 0) {
                (void)connector->CloseAndDeleteChannel(raw);
            }
        }
    } else {
        if (!mch->destroyed.exchange(true, std::memory_order_acq_rel)) {
            raw->Destroy();
        }
    }
}

bool TentBarexEngine::shutdown() {
    auto core = core_;
    if (core) {
        core->shutting_down.store(true, std::memory_order_release);
    }

    // 1. Tear down inbound listener + accepted server channels + server
    //    contexts FIRST so no inbound RDMA traffic can touch any MR being
    //    deregistered.
    stopInboundServerPath();

    // 2. Close all outbound peer channels to flush pending RDMA WRs.
    std::vector<std::shared_ptr<ManagedChannel>> to_close;
    {
        std::unique_lock<std::shared_mutex> lk(peers_mu_);
        for (auto& kv : peers_) {
            if (!kv.second) continue;
            for (auto& mch : kv.second->channels) {
                if (mch) to_close.push_back(mch);
            }
            kv.second->channels.clear();
        }
        peers_.clear();
    }
    for (const auto& mch : to_close) {
        closeManagedChannel(mch);
    }

    if (!core) {
        listen_port_ = 0;
        devices_.clear();
        initialized_.store(false);
        return true;
    }

    {
        std::unique_lock<std::mutex> dg(core->drain_mu);
        core->drain_cv.wait_for(dg, std::chrono::seconds(5), [&]() {
            return core->inflight_ops.load(std::memory_order_acquire) == 0;
        });
    }

    // 3. Walk ONLY core->local_buffers_by_key (sole source of truth),
    //    exclusively claiming deregistering=true under local_buf_mu before
    //    deregistering outside the lock.
    std::vector<std::shared_ptr<RegisteredBuffer>> to_deregister;
    {
        std::unique_lock<std::shared_mutex> lk(core->local_buf_mu);
        for (auto& kv : core->local_buffers_by_key) {
            auto& buf = kv.second;
            if (!buf) continue;
            if (buf->inflight_ops.load(std::memory_order_acquire) == 0 &&
                !buf->deregistered.load(std::memory_order_acquire) &&
                !buf->deregistering.load(std::memory_order_acquire)) {
                buf->deregistering.store(true, std::memory_order_release);
                to_deregister.push_back(buf);
            } else if (buf->inflight_ops.load(std::memory_order_acquire) > 0) {
                buf->quarantined.store(true, std::memory_order_release);
                buf->deregister_deferred.store(true, std::memory_order_release);
            }
        }
    }

    for (const auto& buf : to_deregister) {
        bool ok = core->deregisterBufferChunks(buf, nullptr);
        std::unique_lock<std::shared_mutex> lk(core->local_buf_mu);
        buf->deregistering.store(false, std::memory_order_release);
        if (ok) {
            buf->unregistered.store(true, std::memory_order_release);
            const RangeKey key{buf->base_addr, buf->total_length};
            auto it = core->local_buffers_by_key.find(key);
            if (it != core->local_buffers_by_key.end() &&
                it->second.get() == buf.get()) {
                core->local_buffers_by_key.erase(it);
            }
            core->local_buf_id_to_key.erase(buf->id);
        } else {
            buf->quarantined.store(true, std::memory_order_release);
        }
    }

    bool has_active_quarantined = false;
    {
        std::shared_lock<std::shared_mutex> lk(core->local_buf_mu);
        const size_t remaining_buffers = core->local_buffers_by_key.size();
        const uint64_t remaining_inflight =
            core->inflight_ops.load(std::memory_order_acquire);
        has_active_quarantined =
            (remaining_buffers > 0) || (remaining_inflight > 0);
    }

    // 4. In the rare timeout/dereg-failure abandonment path where WRs or MRs
    //    remain live in the NIC, keep BarexRuntimeCore intact and owned by the
    //    armed callbacks (never delete SDK workers/contexts/mempool underneath
    //    live callbacks, and detach core_ from this engine). Signal undrained
    //    teardown by returning false so Python can quarantine caller tensors.
    if (has_active_quarantined) {
        core->abandoned.store(true, std::memory_order_release);
        core_.reset();
        listen_port_ = 0;
        devices_.clear();
        initialized_.store(false);
        return false;
    }

    if (core->connector) {
        core->connector->Shutdown();
        core->connector->WaitStop();
        delete core->connector;
        core->connector = nullptr;
    }

    for (XContext* ctx : core->client_contexts) {
        if (ctx) {
            ctx->Shutdown();
            ctx->WaitStop();
            delete ctx;
        }
    }
    core->client_contexts.clear();

    if (core->client_threadpool) {
        core->client_threadpool->Shutdown();
        core->client_threadpool->WaitStop();
        delete core->client_threadpool;
        core->client_threadpool = nullptr;
    }
    {
        std::unique_lock<std::shared_mutex> mg(core->mempool_mu);
        if (core->mempool) {
            core->mempool->Shutdown();
            core->mempool->WaitStop();
            delete core->mempool;
            core->mempool = nullptr;
        }
    }

    listen_port_ = 0;
    devices_.clear();
    initialized_.store(false);
    return true;
}

std::string TentBarexEngine::primaryDeviceName() const {
    if (devices_.empty() || !devices_[0]) return "";
    return devices_[0]->GetName();
}

int TentBarexEngine::primaryDeviceId() const {
    if (devices_.empty() || !devices_[0]) return -1;
    return devices_[0]->GetId();
}

bool TentBarexEngine::rangesOverlapLocked(uint64_t addr,
                                          uint64_t length) const {
    return mapHasOverlap(core_->local_buffers_by_key, addr, length) ||
           mapHasOverlap(core_->pending_registrations, addr, length);
}

bool TentBarexEngine::registerBuffer(void* addr, uint64_t length, bool is_gpu,
                                     int device_id,
                                     std::shared_ptr<RegisteredBuffer>& out_buf,
                                     std::string& err_msg,
                                     bool* out_rollback_quarantined) {
    if (out_rollback_quarantined) *out_rollback_quarantined = false;
    if (!initialized_.load() || !core_ ||
        core_->shutting_down.load(std::memory_order_acquire)) {
        err_msg = "TentBarexEngine is not initialized or is shutting down";
        return false;
    }
    if (!addr || length == 0) {
        err_msg = "Invalid buffer pointer or zero length";
        return false;
    }
    const uint64_t base_addr = reinterpret_cast<uint64_t>(addr);
    if (base_addr + length < base_addr) {
        err_msg = "Buffer address + length overflow";
        return false;
    }

    // Atomically reserve (base_addr, length) in pending_registrations under
    // unique lock BEFORE calling RegUserMr() so no two threads can concurrently
    // register or roll back overlapping ranges.
    const RangeKey key{base_addr, length};
    {
        std::unique_lock<std::shared_mutex> lk(core_->local_buf_mu);
        if (core_->local_buffers_by_key.find(key) !=
                core_->local_buffers_by_key.end() ||
            core_->pending_registrations.find(key) !=
                core_->pending_registrations.end()) {
            err_msg = "Buffer (addr, length) is already registered";
            return false;
        }
        if (rangesOverlapLocked(base_addr, length)) {
            err_msg = "Overlapping local buffer already registered or pending";
            return false;
        }
        core_->pending_registrations[key] = true;
    }

    struct PendingReservationGuard {
        std::shared_mutex& mu;
        std::map<RangeKey, bool>& pending;
        RangeKey key;
        bool active = true;
        ~PendingReservationGuard() {
            if (!active) return;
            std::unique_lock<std::shared_mutex> g(mu);
            pending.erase(key);
        }
    } reservation_guard{core_->local_buf_mu, core_->pending_registrations, key,
                        true};

    if (is_gpu) {
        CUresult init_res = ensureCudaDriver();
        if (init_res != CUDA_SUCCESS) {
            err_msg = "CUDA driver initialization (cuInit) failed: CUresult=" +
                      std::to_string(static_cast<int>(init_res));
            return false;
        }
        unsigned int mem_type = 0;
        CUresult ptr_res = cuPointerGetAttribute(
            &mem_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            static_cast<CUdeviceptr>(base_addr));
        if (ptr_res != CUDA_SUCCESS ||
            (mem_type != CU_MEMORYTYPE_DEVICE &&
             mem_type != CU_MEMORYTYPE_UNIFIED)) {
            std::ostringstream oss;
            oss << "Pointer 0x" << std::hex << base_addr
                << " is not CUDA device memory (cuResult=" << std::dec
                << int(ptr_res) << ", mem_type=" << mem_type << ")";
            err_msg = oss.str();
            return false;
        }

        // Fail-closed CUDA VMM / expandable_segments guard:
        // Only CUDA_ERROR_INVALID_VALUE confirms non-VMM cudaMalloc VRAM.
        if (config_.reject_vmm_buffers) {
            int cu_res = 0;
            VmmProbeResult vmm = probeCudaVmmStatus(addr, cu_res);
            if (vmm == VmmProbeResult::kIsVmm) {
                err_msg =
                    "Rejected CUDA VMM (cuMemMap / expandable_segments:True) "
                    "buffer for Barex RDMA MR registration on PPU-ZW810E "
                    "(alixpu_peermem/vsolar_0 requires contiguous cudaMalloc "
                    "VRAM). Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:"
                    "False or allocate buffers via cudaMalloc.";
                return false;
            }
            if (vmm != VmmProbeResult::kNotVmm) {
                err_msg =
                    "Failed closed during CUDA VMM probe: unexpected "
                    "cuMemRetainAllocationHandle() CUresult=" +
                    std::to_string(cu_res);
                return false;
            }
        }
    }

    const uint64_t chunk_cap = is_gpu ? config_.max_vram_mr_chunk_bytes
                                      : config_.max_cpu_mr_chunk_bytes;
    const device_type dtype = is_gpu ? GPU : CPU;

    std::vector<MrChunk> chunks;
    uint64_t remaining = length;
    uint64_t cur_addr = base_addr;

    // Check every rollback DeregUserMr return status; if any chunk fails to
    // deregister, insert a quarantined tombstone in local_buffers_by_key
    // BEFORE removing key from pending_registrations so no overlapping range
    // can ever be registered while an old MR is still live.
    auto rollback_registered_chunks =
        [&](const std::vector<MrChunk>& reg_chunks) {
            std::vector<MrChunk> stranded;
            for (auto rit = reg_chunks.rbegin(); rit != reg_chunks.rend();
                 ++rit) {
                BarexResult dbr = core_->mempool->DeregUserMr(
                    reinterpret_cast<void*>(rit->addr), dtype);
                if (dbr != BAREX_SUCCESS) {
                    stranded.push_back(*rit);
                }
            }
            if (!stranded.empty()) {
                std::sort(stranded.begin(), stranded.end(),
                          [](const MrChunk& a, const MrChunk& b) {
                              return a.addr < b.addr;
                          });
                // Preserve the original (base_addr, length) key on the
                // quarantined record while storing ONLY surviving failed chunks
                // in tomb->chunks so probes at base_addr always match it.
                auto tomb = std::make_shared<RegisteredBuffer>();
                tomb->id = 0;
                tomb->base_addr = base_addr;
                tomb->total_length = length;
                tomb->is_gpu = is_gpu;
                tomb->device_id = device_id;
                tomb->chunks = std::move(stranded);
                tomb->chunk_deregistered.assign(tomb->chunks.size(), 0);
                tomb->quarantined.store(true, std::memory_order_release);

                std::unique_lock<std::shared_mutex> lk(core_->local_buf_mu);
                core_->local_buffers_by_key[key] = std::move(tomb);
                core_->pending_registrations.erase(key);
                reservation_guard.active = false;
                if (out_rollback_quarantined) *out_rollback_quarantined = true;
            }
        };

    {
        std::shared_lock<std::shared_mutex> mg(core_->mempool_mu);
        if (!core_->mempool ||
            core_->shutting_down.load(std::memory_order_acquire)) {
            err_msg = "Barex mempool is unavailable or shutting down";
            return false;
        }
        while (remaining > 0) {
            const uint64_t chunk_len = std::min<uint64_t>(remaining, chunk_cap);
            void* chunk_ptr = reinterpret_cast<void*>(cur_addr);

            if (is_gpu && config_.reject_vmm_buffers && cur_addr != base_addr) {
                int cu_res = 0;
                VmmProbeResult vmm = probeCudaVmmStatus(chunk_ptr, cu_res);
                if (vmm != VmmProbeResult::kNotVmm) {
                    rollback_registered_chunks(chunks);
                    err_msg =
                        (vmm == VmmProbeResult::kIsVmm)
                            ? "Rejected CUDA VMM (expandable_segments:True) "
                              "sub-range during chunked Barex MR registration."
                            : ("Failed closed during chunk CUDA VMM probe: "
                               "CUresult=" +
                               std::to_string(cu_res));
                    return false;
                }
            }

            memp_t mp;
            BarexResult br = core_->mempool->RegUserMr(mp, chunk_ptr, chunk_len,
                                                       dtype, device_id);
            if (br != BAREX_SUCCESS || mp.mrs.empty()) {
                rollback_registered_chunks(chunks);
                std::ostringstream oss;
                oss << "Barex RegUserMr failed on chunk " << chunks.size()
                    << " (addr=0x" << std::hex << cur_addr << std::dec
                    << ", length=" << chunk_len
                    << ", is_gpu=" << (is_gpu ? 1 : 0)
                    << "): " << barexResultStr(br);
                if (is_gpu && br == BAREX_ERR_MR) {
                    oss << ". On PPU-ZW810E/vsolar_0 this indicates either a "
                           "VMM/expandable_segments buffer (EINVAL) or an MR "
                           "exceeding the 64 MiB hardware VRAM MR limit "
                           "(ENOMEM).";
                }
                err_msg = oss.str();
                return false;
            }

            MrChunk c;
            c.addr = cur_addr;
            c.length = chunk_len;
            for (const auto& kv : mp.mrs) {
                if (kv.second) {
                    c.nic_lkeys[kv.first] = kv.second->lkey;
                    c.nic_rkeys[kv.first] = kv.second->rkey;
                }
            }
            if (c.nic_lkeys.empty()) {
                chunks.push_back(std::move(c));
                rollback_registered_chunks(chunks);
                err_msg = "Barex RegUserMr returned null ibv_mr entries";
                return false;
            }
            c.nic_id = c.nic_lkeys.begin()->first;
            c.lkey = c.nic_lkeys.begin()->second;
            c.rkey = c.nic_rkeys.begin()->second;
            chunks.push_back(std::move(c));

            cur_addr += chunk_len;
            remaining -= chunk_len;
        }
    }

    auto reg = std::make_shared<RegisteredBuffer>();
    reg->id = next_buf_id_.fetch_add(1);
    reg->base_addr = base_addr;
    reg->total_length = length;
    reg->is_gpu = is_gpu;
    reg->device_id = device_id;
    size_t entry_count = 0;
    for (const auto& c : chunks) {
        entry_count += std::max<size_t>(1, c.nic_lkeys.size());
    }
    reg->initial_chunk_entries = entry_count;
    reg->chunks = std::move(chunks);
    reg->chunk_deregistered.assign(reg->chunks.size(), 0);

    {
        std::unique_lock<std::shared_mutex> lk(core_->local_buf_mu);
        core_->pending_registrations.erase(key);
        reservation_guard.active = false;
        core_->local_buf_id_to_key[reg->id] = key;
        core_->local_buffers_by_key.emplace(key, reg);
    }

    out_buf = std::move(reg);
    return true;
}

bool TentBarexEngine::unregisterBuffer(uint64_t buf_id, std::string& err_msg) {
    if (!core_) {
        err_msg = "TentBarexEngine is not initialized";
        return false;
    }
    std::shared_ptr<RegisteredBuffer> reg;
    RangeKey key{0, 0};
    {
        std::unique_lock<std::shared_mutex> lk(core_->local_buf_mu);
        auto id_it = core_->local_buf_id_to_key.find(buf_id);
        if (id_it == core_->local_buf_id_to_key.end()) {
            err_msg = "Unknown local buffer id " + std::to_string(buf_id);
            return false;
        }
        key = id_it->second;
        auto key_it = core_->local_buffers_by_key.find(key);
        if (key_it == core_->local_buffers_by_key.end()) {
            core_->local_buf_id_to_key.erase(id_it);
            err_msg = "Inconsistent local buffer table";
            return false;
        }
        auto& buf = key_it->second;
        if (buf->deregistering.load(std::memory_order_acquire)) {
            err_msg = "Buffer is already being deregistered";
            return false;
        }
        if (buf->inflight_ops.load(std::memory_order_acquire) > 0) {
            if (buf->quarantined.load(std::memory_order_acquire)) {
                buf->deregister_deferred.store(true, std::memory_order_release);
                err_msg =
                    "Buffer is quarantined with active in-flight RDMA ops; MR "
                    "retained in overlap index";
                return false;
            }
            // Non-destructive rejection: keep buffer live in overlap index
            // WITHOUT setting deregister_deferred so the caller can retry
            // cleanly once active ops drain.
            err_msg =
                "Buffer has in-flight RDMA ops; retry unregister once active "
                "transfers complete";
            return false;
        }
        // Keep entry in local_buffers_by_key (overlap index!) while calling
        // DeregUserMr() outside the lock so no concurrent registerBuffer() can
        // overlap this address range before deregistration succeeds. Works for
        // both live buffers and quarantined-retry buffers.
        buf->deregistering.store(true, std::memory_order_release);
        reg = buf;
    }

    std::string dereg_err;
    bool ok = core_->deregisterBufferChunks(reg, &dereg_err);

    {
        std::unique_lock<std::shared_mutex> lk(core_->local_buf_mu);
        reg->deregistering.store(false, std::memory_order_release);
        if (ok) {
            reg->unregistered.store(true, std::memory_order_release);
            auto key_it = core_->local_buffers_by_key.find(key);
            if (key_it != core_->local_buffers_by_key.end() &&
                key_it->second.get() == reg.get()) {
                core_->local_buffers_by_key.erase(key_it);
            }
            core_->local_buf_id_to_key.erase(buf_id);
            return true;
        }
        // DeregUserMr failed: retain the single record (now holding only
        // surviving failed chunks) marked quarantined=true in overlap index.
        reg->quarantined.store(true, std::memory_order_release);
    }

    err_msg = "Barex DeregUserMr failed; MR quarantined in overlap index: " +
              dereg_err;
    return false;
}

bool TentBarexEngine::isRangeQuarantined(uint64_t addr, uint64_t length) const {
    if (!core_ || length == 0 || addr + length < addr) return false;
    const uint64_t end = addr + length;
    std::shared_lock<std::shared_mutex> lk(core_->local_buf_mu);
    auto it = core_->local_buffers_by_key.lower_bound(RangeKey{addr, 0});
    if (it != core_->local_buffers_by_key.begin()) {
        auto prev = std::prev(it);
        if (prev->second &&
            prev->second->quarantined.load(std::memory_order_acquire) &&
            prev->first.first + prev->first.second > addr) {
            return true;
        }
    }
    for (; it != core_->local_buffers_by_key.end() && it->first.first < end;
         ++it) {
        if (it->second &&
            it->second->quarantined.load(std::memory_order_acquire) &&
            it->first.first + it->first.second > addr) {
            return true;
        }
    }
    return false;
}

bool TentBarexEngine::getRegisteredBuffer(
    uint64_t buf_id, std::shared_ptr<RegisteredBuffer>& out_buf) const {
    if (!core_) return false;
    std::shared_lock<std::shared_mutex> lk(core_->local_buf_mu);
    auto id_it = core_->local_buf_id_to_key.find(buf_id);
    if (id_it == core_->local_buf_id_to_key.end()) return false;
    auto key_it = core_->local_buffers_by_key.find(id_it->second);
    if (key_it == core_->local_buffers_by_key.end()) return false;
    out_buf = key_it->second;
    return true;
}

bool TentBarexEngine::getRegisteredBufferChunks(
    uint64_t buf_id, std::vector<MrChunk>& out_chunks) const {
    out_chunks.clear();
    if (!core_) return false;
    std::shared_lock<std::shared_mutex> lk(core_->local_buf_mu);
    auto id_it = core_->local_buf_id_to_key.find(buf_id);
    if (id_it == core_->local_buf_id_to_key.end()) return false;
    auto key_it = core_->local_buffers_by_key.find(id_it->second);
    if (key_it == core_->local_buffers_by_key.end() || !key_it->second) {
        return false;
    }
    // Snapshot chunks while holding local_buf_mu so concurrent deregistration
    // compaction can never race with chunk iteration.
    out_chunks = key_it->second->chunks;
    return true;
}

int TentBarexEngine::probeRawRegUserMr(void* addr, uint64_t length, bool is_gpu,
                                       int device_id, std::string& err_msg) {
    if (!initialized_.load() || !core_) {
        err_msg = "TentBarexEngine not initialized";
        return -1;
    }
    std::shared_lock<std::shared_mutex> mg(core_->mempool_mu);
    if (!core_->mempool) {
        err_msg = "TentBarexEngine mempool is unavailable";
        return -1;
    }
    memp_t mp;
    const device_type dtype = is_gpu ? GPU : CPU;
    BarexResult br =
        core_->mempool->RegUserMr(mp, addr, length, dtype, device_id);
    if (br != BAREX_SUCCESS) {
        err_msg = "Raw RegUserMr failed: " + barexResultStr(br);
        return static_cast<int>(br);
    }
    (void)core_->mempool->DeregUserMr(addr, dtype);
    return 0;
}

bool TentBarexEngine::connectPeer(uint64_t peer_id, const std::string& peer_ip,
                                  int peer_port, int num_channels,
                                  std::string& err_msg) {
    if (!initialized_.load() || !core_ ||
        core_->shutting_down.load(std::memory_order_acquire) ||
        !core_->connector) {
        err_msg = "TentBarexEngine is not initialized";
        return false;
    }
    if (peer_ip.empty() || peer_port <= 0) {
        err_msg = "Invalid peer_ip or peer_port";
        return false;
    }
    if (num_channels <= 0) num_channels = 1;

    std::vector<std::shared_ptr<ManagedChannel>> opened;
    opened.reserve(static_cast<size_t>(num_channels));

    for (int i = 0; i < num_channels; ++i) {
        struct ConnectState {
            std::mutex mu;
            std::condition_variable cv;
            bool done = false;
            bool timed_out = false;
            XChannel* ch = nullptr;
            bool ok = false;
            std::string msg;
        };
        auto state = std::make_shared<ConnectState>();

        BarexResult br = core_->connector->Connect(
            peer_ip, peer_port,
            [state](XChannel* ch, Status s) {
                bool abandon = false;
                {
                    std::lock_guard<std::mutex> g(state->mu);
                    if (state->timed_out) {
                        abandon = true;
                    } else {
                        state->ch = ch;
                        state->ok = s.IsOk() && (ch != nullptr);
                        if (!state->ok) state->msg = s.ErrMsg();
                        state->done = true;
                        state->cv.notify_one();
                    }
                }
                if (abandon && ch) {
                    ch->Close();
                    ch->Destroy();
                }
            },
            TCP_V4);

        if (br != BAREX_SUCCESS) {
            err_msg = "XConnector::Connect failed synchronously to " + peer_ip +
                      ":" + std::to_string(peer_port) + ": " +
                      barexResultStr(br);
            for (const auto& mch : opened) closeManagedChannel(mch);
            return false;
        }

        XChannel* connected_ch = nullptr;
        bool connected_ok = false;
        std::string connect_msg;
        {
            std::unique_lock<std::mutex> lk(state->mu);
            state->cv.wait_for(lk, std::chrono::seconds(10),
                               [&]() { return state->done; });
            // Always inspect state->done under state->mu before declaring
            // timeout so a channel completing at the deadline is never stranded.
            if (!state->done) {
                state->timed_out = true;
                lk.unlock();
                err_msg = "XConnector::Connect timed out to " + peer_ip + ":" +
                          std::to_string(peer_port);
                for (const auto& mch : opened) closeManagedChannel(mch);
                return false;
            }
            connected_ch = state->ch;
            connected_ok = state->ok;
            connect_msg = state->msg;
        }

        if (!connected_ok || !connected_ch) {
            err_msg = "XConnector::Connect async failure to " + peer_ip + ":" +
                      std::to_string(peer_port) + ": " + connect_msg;
            for (const auto& mch : opened) closeManagedChannel(mch);
            return false;
        }
        auto mch = std::make_shared<ManagedChannel>();
        mch->raw = connected_ch;
        opened.push_back(std::move(mch));
    }

    std::vector<std::shared_ptr<ManagedChannel>> old_channels;
    {
        std::unique_lock<std::shared_mutex> lk(peers_mu_);
        auto it = peers_.find(peer_id);
        if (it != peers_.end() && it->second) {
            old_channels = std::move(it->second->channels);
            it->second->ip = peer_ip;
            it->second->port = peer_port;
            it->second->channels = std::move(opened);
        } else {
            auto ps = std::make_unique<PeerState>();
            ps->ip = peer_ip;
            ps->port = peer_port;
            ps->channels = std::move(opened);
            peers_.emplace(peer_id, std::move(ps));
        }
    }
    for (const auto& old_mch : old_channels) {
        closeManagedChannel(old_mch);
    }
    return true;
}

void TentBarexEngine::disconnectPeer(uint64_t peer_id) {
    std::unique_ptr<PeerState> removed;
    {
        std::unique_lock<std::shared_mutex> lk(peers_mu_);
        auto it = peers_.find(peer_id);
        if (it == peers_.end()) return;
        removed = std::move(it->second);
        peers_.erase(it);
    }
    if (!removed) return;
    for (const auto& mch : removed->channels) {
        closeManagedChannel(mch);
    }
}

bool TentBarexEngine::registerRemoteBuffer(uint64_t peer_id,
                                           const RemoteBufferDesc& desc,
                                           std::string& err_msg) {
    if (desc.total_length == 0 || desc.chunks.empty() ||
        desc.base_addr + desc.total_length < desc.base_addr) {
        err_msg = "Remote buffer descriptor has invalid range or no chunks";
        return false;
    }
    std::unique_lock<std::shared_mutex> lk(peers_mu_);
    auto it = peers_.find(peer_id);
    if (it == peers_.end() || !it->second) {
        err_msg = "Unknown peer_id " + std::to_string(peer_id) +
                  " (call connectPeer first)";
        return false;
    }
    // Reject overlapping remote registrations with a different (addr, len)
    // so a smaller overlapping remote entry can never shadow a larger range.
    if (mapHasOverlap(it->second->remote_buffers, desc.base_addr,
                      desc.total_length, /*ignore_exact_match=*/true)) {
        err_msg = "Overlapping remote buffer range already registered on peer " +
                  std::to_string(peer_id);
        return false;
    }
    RemoteBufferDesc copy = desc;
    for (auto& c : copy.chunks) {
        if (c.nic_rkeys.empty()) {
            c.nic_rkeys[c.nic_id] = c.rkey;
        }
    }
    std::sort(copy.chunks.begin(), copy.chunks.end(),
              [](const MrChunk& a, const MrChunk& b) {
                  return a.addr < b.addr;
              });
    it->second->remote_buffers[{copy.base_addr, copy.total_length}] =
        std::move(copy);
    return true;
}

void TentBarexEngine::unregisterRemoteBuffer(uint64_t peer_id,
                                             uint64_t remote_buf_id) {
    std::unique_lock<std::shared_mutex> lk(peers_mu_);
    auto it = peers_.find(peer_id);
    if (it == peers_.end() || !it->second) return;
    auto& rmap = it->second->remote_buffers;
    for (auto bit = rmap.begin(); bit != rmap.end(); ++bit) {
        if (bit->second.id == remote_buf_id) {
            rmap.erase(bit);
            return;
        }
    }
}

bool TentBarexEngine::pinLocalBufferLocked(uint64_t addr, uint64_t length,
                                           BufferPin& out_pin) {
    if (!core_ || core_->local_buffers_by_key.empty() || addr + length < addr) {
        return false;
    }
    auto it = core_->local_buffers_by_key.upper_bound(
        {addr, std::numeric_limits<uint64_t>::max()});
    if (it == core_->local_buffers_by_key.begin()) return false;
    --it;
    const auto& buf = it->second;
    if (!buf || addr < buf->base_addr ||
        addr + length > buf->base_addr + buf->total_length) {
        return false;
    }
    if (buf->unregistered.load(std::memory_order_acquire) ||
        buf->deregistering.load(std::memory_order_acquire) ||
        buf->quarantined.load(std::memory_order_acquire) ||
        buf->deregister_deferred.load(std::memory_order_acquire)) {
        return false;
    }
    // Atomically pin inflight_ops WHILE STILL HOLDING local_buf_mu so
    // unregisterBuffer() cannot race and see inflight_ops == 0.
    buf->inflight_ops.fetch_add(1, std::memory_order_acq_rel);
    out_pin = BufferPin(core_, buf);
    return true;
}

const RemoteBufferDesc* TentBarexEngine::findRemoteBufferLocked(
    const PeerState& peer, uint64_t addr, uint64_t length) const {
    if (peer.remote_buffers.empty() || addr + length < addr) return nullptr;
    auto it = peer.remote_buffers.upper_bound(
        {addr, std::numeric_limits<uint64_t>::max()});
    if (it == peer.remote_buffers.begin()) return nullptr;
    --it;
    const auto& buf = it->second;
    if (addr >= buf.base_addr &&
        addr + length <= buf.base_addr + buf.total_length) {
        return &buf;
    }
    return nullptr;
}

bool TentBarexEngine::executeTransferBatchSync(
    const std::vector<TransferRequest>& requests, int timeout_ms,
    TransferResult& out_result) {
    out_result = {};
    auto core = core_;
    if (!initialized_.load() || !core ||
        core->shutting_down.load(std::memory_order_acquire)) {
        out_result.status = TaskStatus::FAILED;
        out_result.error_message =
            "TentBarexEngine is not initialized or is shutting down";
        return false;
    }
    if (requests.empty()) {
        out_result.status = TaskStatus::COMPLETED;
        return true;
    }
    if (timeout_ms <= 0) timeout_ms = 10000;

    // All-or-nothing planning phase: atomically pin every local MR during
    // lookup (RAII BufferPin auto-releases on any failure), select a healthy
    // channel skipping inactive ones, and bind exact per-NIC (lkey, rkey).
    struct GroupKey {
        uint64_t peer_id;
        OpCode opcode;
        bool operator<(const GroupKey& o) const {
            if (peer_id != o.peer_id) return peer_id < o.peer_id;
            return static_cast<int>(opcode) < static_cast<int>(o.opcode);
        }
    };
    struct BatchGroup {
        std::shared_ptr<ManagedChannel> channel;
        int local_nic_id = -1;
        int peer_nic_id = -1;
        OpCode opcode = OpCode::WRITE;
        std::shared_ptr<std::vector<rw_memp_t>> items;
        std::vector<BufferPin> local_pins;
        uint64_t total_bytes = 0;
    };

    std::map<GroupKey, BatchGroup> groups;
    size_t total_spans = 0;

    {
        std::shared_lock<std::shared_mutex> l_lk(core->local_buf_mu);
        std::shared_lock<std::shared_mutex> p_lk(peers_mu_);

        for (const auto& req : requests) {
            BufferPin local_pin;
            if (!pinLocalBufferLocked(req.local_addr, req.length, local_pin)) {
                std::ostringstream oss;
                oss << "Local address 0x" << std::hex << req.local_addr
                    << " (len=" << std::dec << req.length
                    << ") is not registered or is quarantined/unregistering";
                out_result.status = TaskStatus::FAILED;
                out_result.error_message = oss.str();
                return false;
            }

            auto pit = peers_.find(req.peer_id);
            if (pit == peers_.end() || !pit->second ||
                pit->second->channels.empty()) {
                out_result.status = TaskStatus::FAILED;
                out_result.error_message = "Peer " +
                                           std::to_string(req.peer_id) +
                                           " is not connected";
                return false;
            }
            PeerState& peer = *pit->second;
            const RemoteBufferDesc* rbuf =
                findRemoteBufferLocked(peer, req.remote_addr, req.length);
            if (!rbuf) {
                std::ostringstream oss;
                oss << "Remote address 0x" << std::hex << req.remote_addr
                    << " (len=" << std::dec << req.length
                    << ") is not registered on peer " << req.peer_id;
                out_result.status = TaskStatus::FAILED;
                out_result.error_message = oss.str();
                return false;
            }

            GroupKey key{req.peer_id, req.opcode};
            auto& grp = groups[key];
            if (!grp.items) {
                const size_t nch = peer.channels.size();
                const uint64_t start_idx =
                    peer.rr_cursor.fetch_add(1, std::memory_order_relaxed);
                std::shared_ptr<ManagedChannel> healthy_mch;
                int local_nic_id = -1;
                int peer_nic_id = -1;
                for (size_t off = 0; off < nch; ++off) {
                    auto& cand = peer.channels[(start_idx + off) % nch];
                    if (!cand) continue;
                    std::lock_guard<std::mutex> cg(cand->op_mu);
                    if (!cand->closed.load(std::memory_order_acquire) &&
                        cand->raw && cand->raw->IsActive()) {
                        local_nic_id = cand->raw->GetLocalNicId();
                        peer_nic_id = cand->raw->GetPeerNicId();
                        healthy_mch = cand;
                        break;
                    }
                }
                if (!healthy_mch) {
                    out_result.status = TaskStatus::FAILED;
                    out_result.error_message =
                        "Barex peer " + std::to_string(req.peer_id) +
                        " has no active healthy XChannel";
                    return false;
                }
                grp.channel = std::move(healthy_mch);
                grp.local_nic_id = local_nic_id;
                grp.peer_nic_id = peer_nic_id;
                grp.opcode = req.opcode;
                grp.items = std::make_shared<std::vector<rw_memp_t>>();
            }

            std::vector<PlannedSpan> spans;
            std::string plan_err;
            if (!planChunkedSpans(local_pin.buf->chunks, rbuf->chunks,
                                  req.local_addr, req.remote_addr, req.length,
                                  config_.max_slice_bytes, grp.local_nic_id,
                                  grp.peer_nic_id, spans, plan_err)) {
                out_result.status = TaskStatus::FAILED;
                out_result.error_message = plan_err;
                return false;
            }

            const bool is_gpu = local_pin.buf->is_gpu;
            const int device_id = local_pin.buf->device_id;
            grp.local_pins.push_back(std::move(local_pin));
            for (const auto& sp : spans) {
                rw_memp_t item;
                item.sg.addr = sp.local_addr;
                item.sg.length = static_cast<uint32_t>(sp.length);
                item.sg.lkey = sp.lkey;
                item.data.d_type = is_gpu ? GPU : CPU;
                item.data.device_id = device_id;
                item.r_addr = sp.remote_addr;
                item.r_key = sp.rkey;
                item.r_ttl_ms = UINT64_MAX;
                grp.items->push_back(item);
                grp.total_bytes += sp.length;
                ++total_spans;
            }
        }
    }

    struct CompletionState {
        std::atomic<size_t> remaining{0};
        std::atomic<size_t> failed{0};
        std::atomic<uint64_t> bytes_done{0};
        std::mutex mu;
        std::condition_variable cv;
        std::string first_err;
    };
    struct GroupOpState {
        std::mutex mu;
        bool pin_released = false;
        std::vector<std::shared_ptr<RegisteredBuffer>> bufs;
    };

    auto comp = std::make_shared<CompletionState>();
    comp->remaining.store(groups.size(), std::memory_order_release);

    core->inflight_ops.fetch_add(groups.size(), std::memory_order_acq_rel);
    size_t posted_groups = 0;
    std::string post_err;
    std::vector<std::shared_ptr<GroupOpState>> posted_group_states;
    posted_group_states.reserve(groups.size());

    for (auto& kv : groups) {
        BatchGroup& grp = kv.second;
        const uint64_t grp_bytes = grp.total_bytes;
        auto op_state = std::make_shared<GroupOpState>();
        op_state->bufs.reserve(grp.local_pins.size());
        for (auto& pin : grp.local_pins) {
            op_state->bufs.push_back(pin.handoff());
        }
        posted_group_states.push_back(op_state);

        auto cb = [core, comp, op_state, grp_bytes](Status s) {
            if (s.IsOk()) {
                comp->bytes_done.fetch_add(grp_bytes,
                                           std::memory_order_relaxed);
            } else {
                comp->failed.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard<std::mutex> g(comp->mu);
                if (comp->first_err.empty()) {
                    comp->first_err = s.ErrMsg();
                }
            }
            bool do_release = false;
            {
                std::lock_guard<std::mutex> og(op_state->mu);
                if (!op_state->pin_released) {
                    op_state->pin_released = true;
                    do_release = true;
                }
            }
            if (do_release) {
                for (const auto& lb : op_state->bufs) {
                    core->releaseBufferPin(lb);
                }
            }
            core->onOpFinished(1);
            if (comp->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> g(comp->mu);
                comp->cv.notify_all();
            }
        };

        BarexResult br = BAREX_ERR_CHANNEL_STAT;
        {
            std::lock_guard<std::mutex> cg(grp.channel->op_mu);
            if (!grp.channel->closed.load(std::memory_order_acquire) &&
                grp.channel->raw && grp.channel->raw->IsActive()) {
                br = (grp.opcode == OpCode::WRITE)
                         ? grp.channel->raw->WriteBatch(grp.items, cb, true)
                         : grp.channel->raw->ReadBatch(grp.items, cb, true);
            }
        }
        if (br != BAREX_SUCCESS) {
            {
                std::lock_guard<std::mutex> og(op_state->mu);
                op_state->pin_released = true;
            }
            for (const auto& lb : op_state->bufs) {
                core->releaseBufferPin(lb);
            }
            post_err = std::string(grp.opcode == OpCode::WRITE ? "WriteBatch"
                                                               : "ReadBatch") +
                       " failed synchronously: " + barexResultStr(br);
            const size_t unposted = groups.size() - posted_groups;
            core->onOpFinished(unposted);
            comp->failed.fetch_add(unposted, std::memory_order_relaxed);
            if (comp->remaining.fetch_sub(unposted,
                                          std::memory_order_acq_rel) ==
                unposted) {
                std::lock_guard<std::mutex> g(comp->mu);
                comp->cv.notify_all();
            }
            break;
        }
        ++posted_groups;
    }

    {
        std::unique_lock<std::mutex> lk(comp->mu);
        bool finished = comp->cv.wait_for(
            lk, std::chrono::milliseconds(timeout_ms), [&]() {
                return comp->remaining.load(std::memory_order_acquire) == 0;
            });
        if (!finished) {
            // Quarantine ONLY buffers belonging to groups whose specific op
            // pin is still active (!op_state->pin_released) AND whose MR still
            // has inflight_ops > 0. Never quarantine buffers from groups that
            // already completed or failed synchronously.
            for (const auto& op_state : posted_group_states) {
                if (!op_state) continue;
                std::lock_guard<std::mutex> og(op_state->mu);
                if (op_state->pin_released) continue;
                std::unique_lock<std::shared_mutex> blk(core->local_buf_mu);
                for (const auto& lb : op_state->bufs) {
                    if (!lb) continue;
                    if (lb->inflight_ops.load(std::memory_order_acquire) == 0) {
                        continue;
                    }
                    lb->quarantined.store(true, std::memory_order_release);
                    lb->deregister_deferred.store(true,
                                                  std::memory_order_release);
                }
            }
            out_result.status = TaskStatus::TIMEOUT;
            out_result.num_spans = total_spans;
            out_result.transferred_bytes = comp->bytes_done.load();
            out_result.error_message =
                "Barex RDMA transfer timed out after " +
                std::to_string(timeout_ms) + " ms; affected MRs quarantined";
            return false;
        }
    }

    out_result.num_spans = total_spans;
    out_result.transferred_bytes = comp->bytes_done.load();
    if (comp->failed.load() > 0) {
        out_result.status = TaskStatus::FAILED;
        out_result.error_message =
            !post_err.empty() ? post_err : comp->first_err;
        return false;
    }
    out_result.status = TaskStatus::COMPLETED;
    return true;
}

}  // namespace barex
}  // namespace tent
}  // namespace mooncake

using namespace mooncake::tent::barex;

extern "C" {

void* tent_barex_create(int listen_port, uint64_t max_vram_mr_chunk_bytes,
                        uint64_t max_cpu_mr_chunk_bytes, int reject_vmm,
                        char* err_buf, size_t err_len) {
    auto* eng = new TentBarexEngine();
    EngineConfig cfg;
    cfg.listen_port = listen_port;
    cfg.max_vram_mr_chunk_bytes =
        max_vram_mr_chunk_bytes ? max_vram_mr_chunk_bytes
                                : kDefaultMaxVramMrChunkBytes;
    cfg.max_cpu_mr_chunk_bytes =
        max_cpu_mr_chunk_bytes ? max_cpu_mr_chunk_bytes
                               : kDefaultMaxCpuMrChunkBytes;
    cfg.reject_vmm_buffers = (reject_vmm != 0);
    std::string err;
    if (!eng->init(cfg, err)) {
        if (err_buf && err_len > 0) {
            std::snprintf(err_buf, err_len, "%s", err.c_str());
        }
        delete eng;
        return nullptr;
    }
    return eng;
}

const char* tent_barex_build_sha256(void) { return TENT_BAREX_SOURCE_SHA256; }

int tent_barex_destroy(void* handle) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng) return 0;
    const bool drained_cleanly = eng->shutdown();
    delete eng;
    return drained_cleanly ? 0 : ETIMEDOUT;
}

int tent_barex_listen_port(void* handle) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    return eng ? eng->listenPort() : -1;
}

int tent_barex_device_name(void* handle, char* out_buf, size_t out_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng || !out_buf || out_len == 0) return -1;
    std::string name = eng->primaryDeviceName();
    std::snprintf(out_buf, out_len, "%s", name.c_str());
    return 0;
}

int tent_barex_is_vmm_ptr(uint64_t addr) {
    return isCudaVmmPointer(reinterpret_cast<const void*>(addr));
}

int tent_barex_register_buffer(void* handle, uint64_t addr, uint64_t length,
                               int is_gpu, int device_id, uint64_t* out_buf_id,
                               size_t* out_num_chunks, char* err_buf,
                               size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng) {
        if (err_buf && err_len > 0)
            std::snprintf(err_buf, err_len, "Null engine handle");
        return -1;
    }
    std::shared_ptr<RegisteredBuffer> reg;
    std::string err;
    bool rollback_quarantined = false;
    if (!eng->registerBuffer(reinterpret_cast<void*>(addr), length, is_gpu != 0,
                             device_id, reg, err, &rollback_quarantined)) {
        if (err_buf && err_len > 0)
            std::snprintf(err_buf, err_len, "%s", err.c_str());
        return rollback_quarantined ? -2 : -1;
    }
    if (out_buf_id) *out_buf_id = reg->id;
    if (out_num_chunks) *out_num_chunks = reg->initial_chunk_entries;
    return 0;
}

int tent_barex_is_range_quarantined(void* handle, uint64_t addr,
                                    uint64_t length) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng) return 0;
    return eng->isRangeQuarantined(addr, length) ? 1 : 0;
}

int tent_barex_get_buffer_chunks(void* handle, uint64_t buf_id,
                                 TentBarexChunkC* out_chunks,
                                 size_t max_chunks) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng || !out_chunks) return -1;
    std::vector<MrChunk> chunks;
    if (!eng->getRegisteredBufferChunks(buf_id, chunks)) return -1;
    size_t total_entries = 0;
    for (const auto& c : chunks) {
        total_entries += std::max<size_t>(1, c.nic_lkeys.size());
    }
    if (total_entries > max_chunks) return -2;
    size_t idx = 0;
    for (const auto& c : chunks) {
        if (c.nic_lkeys.empty()) {
            out_chunks[idx].addr = c.addr;
            out_chunks[idx].length = c.length;
            out_chunks[idx].lkey = c.lkey;
            out_chunks[idx].rkey = c.rkey;
            out_chunks[idx].nic_id = c.nic_id;
            ++idx;
        } else {
            for (const auto& kv : c.nic_lkeys) {
                int nic_id = kv.first;
                out_chunks[idx].addr = c.addr;
                out_chunks[idx].length = c.length;
                out_chunks[idx].lkey = kv.second;
                auto rit = c.nic_rkeys.find(nic_id);
                out_chunks[idx].rkey =
                    (rit != c.nic_rkeys.end()) ? rit->second : c.rkey;
                out_chunks[idx].nic_id = nic_id;
                ++idx;
            }
        }
    }
    return static_cast<int>(idx);
}

int tent_barex_unregister_buffer(void* handle, uint64_t buf_id, char* err_buf,
                                 size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng) return -1;
    std::string err;
    if (!eng->unregisterBuffer(buf_id, err)) {
        if (err_buf && err_len > 0)
            std::snprintf(err_buf, err_len, "%s", err.c_str());
        return -1;
    }
    return 0;
}

int tent_barex_raw_reg_probe(void* handle, uint64_t addr, uint64_t length,
                             int is_gpu, int device_id, char* err_buf,
                             size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng) return -1;
    std::string err;
    int rc = eng->probeRawRegUserMr(reinterpret_cast<void*>(addr), length,
                                    is_gpu != 0, device_id, err);
    if (rc != 0 && err_buf && err_len > 0) {
        std::snprintf(err_buf, err_len, "%s", err.c_str());
    }
    return rc;
}

int tent_barex_connect_peer(void* handle, uint64_t peer_id, const char* peer_ip,
                            int peer_port, int num_channels, char* err_buf,
                            size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng || !peer_ip) return -1;
    std::string err;
    if (!eng->connectPeer(peer_id, peer_ip, peer_port, num_channels, err)) {
        if (err_buf && err_len > 0)
            std::snprintf(err_buf, err_len, "%s", err.c_str());
        return -1;
    }
    return 0;
}

void tent_barex_disconnect_peer(void* handle, uint64_t peer_id) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (eng) eng->disconnectPeer(peer_id);
}

int tent_barex_register_remote_buffer(void* handle, uint64_t peer_id,
                                      uint64_t remote_buf_id,
                                      uint64_t base_addr, uint64_t total_length,
                                      int is_gpu, const TentBarexChunkC* chunks,
                                      size_t num_chunks, char* err_buf,
                                      size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng || !chunks || num_chunks == 0) return -1;
    RemoteBufferDesc desc;
    desc.id = remote_buf_id;
    desc.base_addr = base_addr;
    desc.total_length = total_length;
    desc.is_gpu = (is_gpu != 0);
    std::map<std::pair<uint64_t, uint64_t>, MrChunk> merged;
    for (size_t i = 0; i < num_chunks; ++i) {
        const auto ck = std::make_pair(chunks[i].addr, chunks[i].length);
        auto& entry = merged[ck];
        if (entry.length == 0) {
            entry.addr = chunks[i].addr;
            entry.length = chunks[i].length;
            entry.lkey = chunks[i].lkey;
            entry.rkey = chunks[i].rkey;
            entry.nic_id = chunks[i].nic_id;
        }
        entry.nic_lkeys[chunks[i].nic_id] = chunks[i].lkey;
        entry.nic_rkeys[chunks[i].nic_id] = chunks[i].rkey;
    }
    desc.chunks.reserve(merged.size());
    for (auto& kv : merged) {
        desc.chunks.push_back(std::move(kv.second));
    }
    std::string err;
    if (!eng->registerRemoteBuffer(peer_id, desc, err)) {
        if (err_buf && err_len > 0)
            std::snprintf(err_buf, err_len, "%s", err.c_str());
        return -1;
    }
    return 0;
}

void tent_barex_unregister_remote_buffer(void* handle, uint64_t peer_id,
                                         uint64_t remote_buf_id) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (eng) eng->unregisterRemoteBuffer(peer_id, remote_buf_id);
}

int tent_barex_transfer_sync(void* handle, uint64_t peer_id, int opcode,
                             uint64_t local_addr, uint64_t remote_addr,
                             uint64_t length, int timeout_ms,
                             size_t* out_num_spans,
                             uint64_t* out_transferred_bytes, char* err_buf,
                             size_t err_len) {
    return tent_barex_transfer_batch_sync(
        handle, peer_id, opcode, &local_addr, &remote_addr, &length, 1,
        timeout_ms, out_num_spans, out_transferred_bytes, err_buf, err_len);
}

int tent_barex_transfer_batch_sync(void* handle, uint64_t peer_id, int opcode,
                                   const uint64_t* local_addrs,
                                   const uint64_t* remote_addrs,
                                   const uint64_t* lengths, size_t count,
                                   int timeout_ms, size_t* out_num_spans,
                                   uint64_t* out_transferred_bytes,
                                   char* err_buf, size_t err_len) {
    auto* eng = static_cast<TentBarexEngine*>(handle);
    if (!eng || !local_addrs || !remote_addrs || !lengths) return -1;
    std::vector<TransferRequest> reqs;
    reqs.reserve(count);
    const OpCode op = (opcode == 0) ? OpCode::READ : OpCode::WRITE;
    for (size_t i = 0; i < count; ++i) {
        TransferRequest r;
        r.opcode = op;
        r.peer_id = peer_id;
        r.local_addr = local_addrs[i];
        r.remote_addr = remote_addrs[i];
        r.length = lengths[i];
        reqs.push_back(r);
    }
    TransferResult res;
    bool ok = eng->executeTransferBatchSync(reqs, timeout_ms, res);
    if (out_num_spans) *out_num_spans = res.num_spans;
    if (out_transferred_bytes) *out_transferred_bytes = res.transferred_bytes;
    if (!ok) {
        if (err_buf && err_len > 0) {
            std::snprintf(err_buf, err_len, "%s", res.error_message.c_str());
        }
        return (res.status == TaskStatus::TIMEOUT) ? -2 : -1;
    }
    return 0;
}

}  // extern "C"
