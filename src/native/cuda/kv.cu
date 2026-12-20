#include "housho/native/cuda/kv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {
void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
} // namespace

// A CUDA event shared by the pages of one transfer
struct KvManager::Ev {
    cudaEvent_t e;
    int refs = 0;
};

static const int kHostChunk = 256; // host pages per pinned allocation

KvManager::KvManager(int n_attn, int kv_width, int idx_width, int n_pages, int n_slots, int max_positions, int page_len, int host_pages, void * xfer_stream)
    : n_pages_(n_pages), n_slots_(n_slots), host_pages_(xfer_stream ? host_pages : 0), xfer_(xfer_stream) {
    dev_.n_attn = n_attn, dev_.page_len = page_len, dev_.kv_width = kv_width, dev_.idx_width = idx_width;
    dev_.max_pages_per_seq = (max_positions + page_len - 1) / page_len;
    const size_t kvb = (size_t) n_pages * n_attn * page_len * kv_width * 2, ib = (size_t) n_pages * n_attn * page_len * idx_width * 2;
    const size_t tb = (size_t) n_slots * dev_.max_pages_per_seq * sizeof(int);
    ck(cudaMalloc(&dev_.k, kvb), "kv pool");
    ck(cudaMalloc(&dev_.v, kvb), "kv pool");
    ck(cudaMalloc(&dev_.idx, ib), "kv pool");
    ck(cudaMalloc(&dev_.table, tb), "page tables");
    ck(cudaMemset(dev_.table, 0xff, tb), "page tables");
    bytes_ = 2 * kvb + ib + tb;
    page_bytes_ = (size_t) n_attn * page_len * (2 * kv_width + idx_width) * 2;
    const int nh = n_pages + host_pages_;
    ref_.assign(nh, 0);
    gpu_.assign(nh, -1), host_.assign(nh, -1), users_.assign(nh, 0), restore_seq_.assign(nh, 0);
    for (int p = n_pages - 1; p >= 0; --p) free_.push_back(p);
    for (int h = nh - 1; h >= 0; --h) free_handles_.push_back(h);
    for (int h = host_pages_ - 1; h >= 0; --h) free_host_.push_back(h);
    len_.assign(n_slots, 0);
    pages_.resize(n_slots);
    resident_.assign(n_slots, 1);
    used_step_.assign(n_slots, -1), last_use_.assign(n_slots, 0);
}

KvManager::~KvManager() {
    if (xfer_) cudaStreamSynchronize((cudaStream_t) xfer_);
    for (auto & p : pending_)
        if (--p.second->refs == 0) cudaEventDestroy(p.second->e), delete p.second;
    for (auto & r : restores_)
        if (--r.second->refs == 0) cudaEventDestroy(r.second->e), delete r.second;
    for (void * c : host_chunks_) cudaFreeHost(c);
    cudaFree(dev_.k), cudaFree(dev_.v), cudaFree(dev_.idx), cudaFree(dev_.table);
}

void * KvManager::host_ptr(int hp) const { return (char *) host_chunks_[(size_t) hp / kHostChunk] + (size_t) (hp % kHostChunk) * page_bytes_; }

// GPU pages whose transfer to the host has completed become free
void KvManager::reap(bool wait) {
    for (size_t i = 0; i < pending_.size();) {
        Ev * ev = pending_[i].second;
        cudaError_t q = cudaEventQuery(ev->e);
        if (q == cudaErrorNotReady && wait) {
            ck(cudaEventSynchronize(ev->e), "event");
            q = cudaSuccess;
        }
        if (q == cudaSuccess) {
            free_.push_back(pending_[i].first);
            if (--ev->refs == 0) cudaEventDestroy(ev->e), delete ev;
            pending_[i] = pending_.back();
            pending_.pop_back();
            wait = false; // one page is enough for the caller; the others are taken when they are ready
        } else if (q == cudaErrorNotReady) {
            ++i;
        } else {
            ck(q, "event query");
        }
    }
}

int KvManager::alloc_gpu() {
    if (free_.empty() && !pending_.empty()) reap(false);
    while (free_.empty() && host_pages_ > 0) {
        // allocation pressure: the least recently used sequence outside the current step goes to the host
        int victim = -1;
        for (int s = 0; s < n_slots_; ++s) {
            if (!resident_[s] || pages_[s].empty() || used_step_[s] == step_) continue;
            if (victim < 0 || last_use_[s] < last_use_[victim]) victim = s;
        }
        if (victim >= 0) {
            evict(victim);
            ++ts_.auto_evictions;
        }
        if (victim < 0 && pending_.empty()) break;
        if (!pending_.empty()) reap(true);
    }
    if (free_.empty()) throw std::runtime_error("kv pool: out of pages");
    const int p = free_.back();
    free_.pop_back();
    return p;
}

int KvManager::alloc() {
    const int g = alloc_gpu();
    if (free_handles_.empty()) {
        free_.push_back(g);
        throw std::runtime_error("kv pool: out of pages");
    }
    const int h = free_handles_.back();
    free_handles_.pop_back();
    ref_[h] = 1;
    gpu_[h] = g, host_[h] = -1, users_[h] = 1, restore_seq_[h] = 0;
    return h;
}

void KvManager::unref(int h) {
    if (--ref_[h] != 0) return;
    if (gpu_[h] >= 0) {
        if (host_pages_ > 0) {
            // kernels already enqueued may still read the page, and a transfer may still write it: free it after both
            Ev * ev = new Ev;
            ck(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming), "event");
            ck(cudaEventRecord(ev->e, 0), "event");
            ev->refs = 1;
            pending_.push_back({gpu_[h], ev});
            if (restore_seq_[h] > awaited_) {
                Ev * ev2 = new Ev;
                ck(cudaEventCreateWithFlags(&ev2->e, cudaEventDisableTiming), "event");
                ck(cudaEventRecord(ev2->e, (cudaStream_t) xfer_), "event");
                ev2->refs = 1;
                pending_.back().second = ev2;                 // the transfer stream is behind the compute stream's event (it waited for one)
                if (--ev->refs == 0) cudaEventDestroy(ev->e), delete ev;
            }
        } else {
            free_.push_back(gpu_[h]);
        }
    }
    if (host_[h] >= 0) {
        free_host_.push_back(host_[h]);
        --ts_.host_pages_in_use;
    }
    gpu_[h] = host_[h] = -1;
    users_[h] = 0;
    free_handles_.push_back(h);
}

void KvManager::set_table(int slot, int logical, int page) {
    // An asynchronous copy on the same stream as the kernels: ordered after every launch
    // made so far and before every later one.
    ck(cudaMemcpyAsync(dev_.table + (size_t) slot * dev_.max_pages_per_seq + logical, &page, sizeof(int), cudaMemcpyHostToDevice, 0), "page table");
}

void KvManager::append(int slot) {
    if (!resident_[slot]) use(slot);
    const int pos = len_[slot], lp = pos / dev_.page_len, row = pos % dev_.page_len;
    if (lp >= dev_.max_pages_per_seq) throw std::runtime_error("kv pool: sequence longer than the page table");
    auto & pg = pages_[slot];
    if (row == 0) {
        const int h = alloc();
        pg.push_back(h);
        set_table(slot, lp, gpu_[h]);
    } else if (ref_[pg[lp]] > 1) {
        // copy on write: the rows written so far move to a private page first
        const int from = pg[lp], to = alloc();
        const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
        const size_t gf = (size_t) gpu_[from], gt = (size_t) gpu_[to];
        // whole page: rows beyond `row` are unwritten in both and never read before being written
        ck(cudaMemcpyAsync((char *) dev_.k + gt * kvp, (char *) dev_.k + gf * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "cow");
        ck(cudaMemcpyAsync((char *) dev_.v + gt * kvp, (char *) dev_.v + gf * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "cow");
        ck(cudaMemcpyAsync((char *) dev_.idx + gt * ip, (char *) dev_.idx + gf * ip, ip, cudaMemcpyDeviceToDevice, 0), "cow");
        --users_[from];        // this (resident) sequence no longer uses it; it stays on the GPU until a later eviction or release
        unref(from);
        pg[lp] = to;
        set_table(slot, lp, gpu_[to]);
        ++cow_;
    } else if (host_[pg[lp]] >= 0) {
        // the page gets a new row: its host copy is no longer the page
        free_host_.push_back(host_[pg[lp]]);
        host_[pg[lp]] = -1;
        --ts_.host_pages_in_use;
    }
    len_[slot] = pos + 1;
}

void KvManager::fork(int src, int dst) {
    if (len_[dst] != 0 || !pages_[dst].empty()) throw std::logic_error("kv fork: destination slot is in use");
    pages_[dst] = pages_[src];
    len_[dst] = len_[src];
    resident_[dst] = resident_[src];
    last_use_[dst] = last_use_[src];
    for (size_t i = 0; i < pages_[dst].size(); ++i) {
        const int h = pages_[dst][i];
        ++ref_[h];
        if (resident_[dst]) {
            ++users_[h];
            set_table(dst, (int) i, gpu_[h]);
        }
    }
}

void KvManager::release(int slot) {
    for (int h : pages_[slot]) {
        if (resident_[slot]) --users_[h];
        unref(h);
    }
    pages_[slot].clear();
    len_[slot] = 0;
    resident_[slot] = 1;
}

int KvManager::pages_shared(int slot) const {
    int n = 0;
    for (int p : pages_[slot]) n += ref_[p] > 1;
    return n;
}

int KvManager::room_for(const std::vector<int> & slots) const {
    // GPU pages a step with these sequences can count on: free ones, ones being freed, and those that evicting the
    // other sequences would free, less the pages of these sequences that are on the host and must come back
    int absent = 0;
    std::vector<char> seen(ref_.size(), 0);
    for (int s : slots)
        for (int h : pages_[(size_t) s])
            if (!seen[(size_t) h]) {
                seen[(size_t) h] = 1;
                absent += gpu_[(size_t) h] < 0;
            }
    return (int) free_.size() + (int) pending_.size() + pages_reclaimable(&slots) - absent;
}

int KvManager::pages_reclaimable(const std::vector<int> * keep) const {
    if (host_pages_ == 0) return 0;
    // pages whose every user is outside the kept sequences (default: those of the current step), as far as the host has room
    std::vector<int> busy(ref_.size(), 0);
    if (keep) {
        for (int s : *keep)
            for (int h : pages_[(size_t) s]) busy[(size_t) h] = 1;
    } else
    for (int s = 0; s < n_slots_; ++s)
        if (resident_[s] && used_step_[s] == step_)
            for (int h : pages_[s]) busy[(size_t) h] = 1;
    int n = 0, need_host = 0;
    for (size_t h = 0; h < ref_.size(); ++h)
        if (ref_[h] > 0 && gpu_[h] >= 0 && !busy[h]) {
            ++n;
            need_host += host_[h] < 0;
        }
    return n - std::max(0, need_host - (int) free_host_.size());
}

void KvManager::evict(int slot) {
    if (host_pages_ == 0 || !resident_[slot]) return;
    resident_[slot] = 0;
    ++ts_.evictions;
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    Ev * after_compute = nullptr; // everything enqueued on the compute stream so far
    Ev * after_copy = nullptr;    // the copies of this call
    auto compute_event = [&] {
        if (!after_compute) {
            after_compute = new Ev;
            ck(cudaEventCreateWithFlags(&after_compute->e, cudaEventDisableTiming), "event");
            ck(cudaEventRecord(after_compute->e, 0), "event");
        }
        return after_compute;
    };
    std::vector<int> copied;
    bool xfer_waits = false;
    for (int h : pages_[slot]) {
        if (--users_[h] > 0) {
            ++ts_.pages_kept;
            continue;
        }
        if (gpu_[h] < 0) continue;
        if (host_[h] < 0) {
            if (free_host_.empty()) continue; // no room on the host: the page stays on the GPU
            const int hp = free_host_.back();
            free_host_.pop_back();
            while (hp >= host_alloc_) {
                void * c = nullptr;
                ck(cudaHostAlloc(&c, (size_t) kHostChunk * page_bytes_, cudaHostAllocDefault), "pinned host memory");
                host_chunks_.push_back(c);
                host_alloc_ += kHostChunk;
            }
            if (!xfer_waits) ck(cudaStreamWaitEvent((cudaStream_t) xfer_, compute_event()->e, 0), "wait event");
            xfer_waits = true;
            char * dst = (char *) host_ptr(hp);
            const size_t g = (size_t) gpu_[h];
            ck(cudaMemcpyAsync(dst, (char *) dev_.k + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
            ck(cudaMemcpyAsync(dst + kvp, (char *) dev_.v + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
            ck(cudaMemcpyAsync(dst + 2 * kvp, (char *) dev_.idx + g * ip, ip, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
            host_[h] = hp;
            ++ts_.host_pages_in_use;
            ++ts_.pages_to_host;
            ts_.bytes_to_host += page_bytes_;
            copied.push_back(h);
        } else {
            // a valid host copy exists: only the GPU page is given back, once the kernels enqueued so far are done
            // (and the transfer that may still be bringing it to the GPU)
            ++ts_.pages_dropped;
            Ev * ev = compute_event();
            if (restore_seq_[h] > awaited_) {
                if (!after_copy) {
                    after_copy = new Ev;
                    ck(cudaEventCreateWithFlags(&after_copy->e, cudaEventDisableTiming), "event");
                }
                copied.push_back(h);
                continue;
            }
            ++ev->refs;
            pending_.push_back({gpu_[h], ev});
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
    }
    if (!copied.empty()) {
        if (!after_copy) {
            after_copy = new Ev;
            ck(cudaEventCreateWithFlags(&after_copy->e, cudaEventDisableTiming), "event");
        }
        ck(cudaEventRecord(after_copy->e, (cudaStream_t) xfer_), "event");
        for (int h : copied) {
            ++after_copy->refs;
            pending_.push_back({gpu_[h], after_copy});
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
    }
    if (after_compute && after_compute->refs == 0) cudaEventDestroy(after_compute->e), delete after_compute;
}

void KvManager::restore(int slot) {
    if (resident_[slot]) return;
    resident_[slot] = 1;
    ++ts_.restores;
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    used_step_[slot] = step_; // not a victim of the allocations below
    bool waited = false;
    int n = 0;
    for (size_t i = 0; i < pages_[slot].size(); ++i) {
        const int h = pages_[slot][i];
        if (users_[h]++ == 0 && gpu_[h] < 0) {
            const int g = alloc_gpu();
            if (!waited) {
                // the GPU pages may still be read by kernels enqueued so far
                cudaEvent_t e;
                ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
                ck(cudaEventRecord(e, 0), "event");
                ck(cudaStreamWaitEvent((cudaStream_t) xfer_, e, 0), "wait event");
                ck(cudaEventDestroy(e), "event"); // released by the runtime when it has completed
                waited = true;
            }
            const char * src = (const char *) host_ptr(host_[h]);
            ck(cudaMemcpyAsync((char *) dev_.k + (size_t) g * kvp, src, kvp, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
            ck(cudaMemcpyAsync((char *) dev_.v + (size_t) g * kvp, src + kvp, kvp, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
            ck(cudaMemcpyAsync((char *) dev_.idx + (size_t) g * ip, src + 2 * kvp, ip, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
            gpu_[h] = g;
            restore_seq_[h] = seq_ + 1;
            ++n;
            ++ts_.pages_to_gpu;
            ts_.bytes_to_gpu += page_bytes_;
        } else {
            ++ts_.pages_hit;
        }
        set_table(slot, (int) i, gpu_[h]);
    }
    if (n > 0) {
        Ev * ev = new Ev;
        ck(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(ev->e, (cudaStream_t) xfer_), "event");
        ev->refs = 1;
        restores_.push_back({++seq_, ev});
    }
}

void KvManager::use(int slot) {
    used_step_[slot] = step_;
    last_use_[slot] = ++clock_;
    if (host_pages_ == 0) return;
    if (!resident_[slot]) restore(slot);
    long need = 0;
    for (int h : pages_[slot]) need = std::max(need, restore_seq_[h]);
    if (need <= awaited_) return;
    // the transfer stream runs its copies in order: awaiting the newest one needed covers the earlier ones
    for (size_t i = 0; i < restores_.size();) {
        if (restores_[i].first <= need) {
            if (restores_[i].first == need) ck(cudaStreamWaitEvent(0, restores_[i].second->e, 0), "wait event");
            if (--restores_[i].second->refs == 0) cudaEventDestroy(restores_[i].second->e), delete restores_[i].second;
            restores_[i] = restores_.back();
            restores_.pop_back();
        } else {
            ++i;
        }
    }
    awaited_ = need;
}

} // namespace housho::native::cuda
