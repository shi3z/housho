#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/stream.h"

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
    gpu_.assign(nh, -1), host_.assign(nh, -1), users_.assign(nh, 0), restore_seq_.assign(nh, 0), evict_seq_.assign(nh, 0);
    for (int p = n_pages - 1; p >= 0; --p) free_.push_back(p);
    for (int h = nh - 1; h >= 0; --h) free_handles_.push_back(h);
    for (int h = host_pages_ - 1; h >= 0; --h) free_host_.push_back(h);
    len_.assign(n_slots, 0);
    pages_.resize(n_slots);
    resident_.assign(n_slots, 1);
    slot_stats_.assign((size_t) n_slots, KvSlotStats());
    used_step_.assign(n_slots, -1), last_use_.assign(n_slots, 0);
}

KvManager::~KvManager() {
    if (xfer_) cudaStreamSynchronize((cudaStream_t) xfer_);
    for (auto & p : pending_)
        if (--p.ev->refs == 0) cudaEventDestroy(p.ev->e), delete p.ev;
    for (auto & r : restores_)
        if (--r.second->refs == 0) cudaEventDestroy(r.second->e), delete r.second;
    for (void * c : host_chunks_) cudaFreeHost(c);
    cudaFree(dev_.k), cudaFree(dev_.v), cudaFree(dev_.idx), cudaFree(dev_.table);
}

void * KvManager::host_ptr(int hp) const { return (char *) host_chunks_[(size_t) hp / kHostChunk] + (size_t) (hp % kHostChunk) * page_bytes_; }

KvManager::PageState KvManager::state(int h) const {
    if (ref_[(size_t) h] == 0) return NO_PAGE;
    if (gpu_[(size_t) h] >= 0) return restore_seq_[(size_t) h] > awaited_ ? RESTORING : GPU_RESIDENT;
    return evict_seq_[(size_t) h] > 0 ? EVICTING : HOST_RESIDENT;
}

void KvManager::pend(int gpu, Ev * ev, int handle, long seq) {
    ++ev->refs;
    pending_.push_back({gpu, ev, handle, seq});
}

// GPU pages whose event has completed become free; a handle whose copy to the host that was is HOST_RESIDENT now
void KvManager::reap(bool wait) {
    for (size_t i = 0; i < pending_.size();) {
        Ev * ev = pending_[i].ev;
        cudaError_t q = cudaEventQuery(ev->e);
        if (q == cudaErrorNotReady && wait) {
            ck(cudaEventSynchronize(ev->e), "event");
            q = cudaSuccess;
        }
        if (q == cudaSuccess) {
            free_.push_back(pending_[i].gpu);
            const int h = pending_[i].handle;
            if (h >= 0 && evict_seq_[(size_t) h] == pending_[i].seq) evict_seq_[(size_t) h] = 0;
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

// Pages that leave the GPU in one call share two events: everything enqueued on the compute stream so far (the
// kernels that wrote or may still read them), and the copies of this call on the transfer stream.
struct KvManager::Out {
    Ev * after_compute = nullptr;
    std::vector<int> copied;      // a copy to the host was enqueued for these
    std::vector<int> restoring;   // these have a valid host copy but a copy to the GPU still in flight
    bool xfer_waits = false;
};

void KvManager::page_out(int h, Out & o) {
    if (users_[h] != 0 || gpu_[h] < 0 || ref_[h] == 0) throw std::logic_error("kv page_out: page " + std::to_string(h) + " is in use or not on the GPU");
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    auto compute_event = [&] {
        if (!o.after_compute) {
            o.after_compute = new Ev;
            ck(cudaEventCreateWithFlags(&o.after_compute->e, cudaEventDisableTiming), "event");
            ck(cudaEventRecord(o.after_compute->e, hs()), "event");
        }
        return o.after_compute;
    };
    if (host_[h] < 0) {
        if (free_host_.empty()) return; // no room on the host: the page stays on the GPU (GPU_RESIDENT without a user)
        const int hp = free_host_.back();
        free_host_.pop_back();
        while (hp >= host_alloc_) {
            void * c = nullptr;
            ck(cudaHostAlloc(&c, (size_t) kHostChunk * page_bytes_, cudaHostAllocDefault), "pinned host memory");
            host_chunks_.push_back(c);
            host_alloc_ += kHostChunk;
        }
        if (!o.xfer_waits) ck(cudaStreamWaitEvent((cudaStream_t) xfer_, compute_event()->e, 0), "wait event");
        o.xfer_waits = true;
        char * dst = (char *) host_ptr(hp);
        const size_t g = (size_t) gpu_[h];
        ck(cudaMemcpyAsync(dst, (char *) dev_.k + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        ck(cudaMemcpyAsync(dst + kvp, (char *) dev_.v + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        ck(cudaMemcpyAsync(dst + 2 * kvp, (char *) dev_.idx + g * ip, ip, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        host_[h] = hp;
        ++ts_.host_pages_in_use;
        ++ts_.pages_to_host;
        ts_.bytes_to_host += page_bytes_;
        o.copied.push_back(h);
    } else if (restore_seq_[h] > awaited_) {
        // a valid host copy exists, but the copy that was bringing the page to the GPU may still be running: the GPU
        // page is given back after the transfer stream has passed it
        ++ts_.pages_dropped;
        o.restoring.push_back(h);
    } else {
        // a valid host copy exists: only the GPU page is given back, once the kernels enqueued so far are done
        ++ts_.pages_dropped;
        pend(gpu_[h], compute_event());
        gpu_[h] = -1;
        restore_seq_[h] = 0;
    }
}

void KvManager::finish_out(Out & o) {
    if (!o.copied.empty() || !o.restoring.empty()) {
        Ev * after_copy = new Ev;
        ck(cudaEventCreateWithFlags(&after_copy->e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(after_copy->e, (cudaStream_t) xfer_), "event");
        for (int h : o.copied) {
            evict_seq_[h] = ++out_seq_;                          // EVICTING until this entry is reaped
            pend(gpu_[h], after_copy, h, evict_seq_[h]);
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
        for (int h : o.restoring) {
            pend(gpu_[h], after_copy);
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
    }
    if (o.after_compute && o.after_compute->refs == 0) cudaEventDestroy(o.after_compute->e), delete o.after_compute;
    o = Out();
}

int KvManager::alloc_gpu(bool may_evict) {
    if (free_.empty() && !pending_.empty()) reap(false);
    while (free_.empty() && host_pages_ > 0) {
        bool progress = false;
        if (may_evict) {
            // allocation pressure: the least recently used sequence outside the current step goes to the host
            int victim = -1;
            for (int s = 0; s < n_slots_; ++s) {
                if (!resident_[s] || pages_[s].empty() || used_step_[s] == step_ || s == protect_) continue;
                if (victim < 0 || last_use_[s] < last_use_[victim]) victim = s;
            }
            if (victim >= 0) {
                evict(victim);
                ++ts_.auto_evictions;
                progress = true;
            } else {
                // pages that stayed on the GPU without a user because the host was full when their sequences left
                Out o;
                const int before = (int) pending_.size();
                for (size_t h = 0; h < ref_.size(); ++h)
                    if (ref_[h] > 0 && users_[h] == 0 && gpu_[h] >= 0) page_out((int) h, o);
                const bool any = !o.copied.empty() || !o.restoring.empty();
                finish_out(o);
                progress = any || (int) pending_.size() > before;
            }
        }
        if (!progress && pending_.empty()) break;
        if (!pending_.empty()) reap(true);
    }
    if (free_.empty()) throw std::runtime_error("kv pool: out of pages");
    const int p = free_.back();
    free_.pop_back();
    return p;
}

int KvManager::alloc() {
    if (free_handles_.empty()) throw std::runtime_error("kv pool: out of pages");
    const int g = alloc_gpu();
    const int h = free_handles_.back();
    free_handles_.pop_back();
    ref_[h] = 1;
    gpu_[h] = g, host_[h] = -1, users_[h] = 1, restore_seq_[h] = 0, evict_seq_[h] = 0;
    return h;
}

void KvManager::unref(int h) {
    if (--ref_[h] != 0) return;
    if (gpu_[h] >= 0) {
        if (host_pages_ > 0) {
            // kernels already enqueued may still read the page, and a transfer may still write it: free it after both
            Ev * ev = new Ev;
            ck(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming), "event");
            if (restore_seq_[h] > awaited_) {
                // RESTORING: after the kernels enqueued so far and after the copy that may still be writing the page
                cudaEvent_t e0;
                ck(cudaEventCreateWithFlags(&e0, cudaEventDisableTiming), "event");
                ck(cudaEventRecord(e0, hs()), "event");
                ck(cudaStreamWaitEvent((cudaStream_t) xfer_, e0, 0), "wait event");
                ck(cudaEventDestroy(e0), "event");
                ck(cudaEventRecord(ev->e, (cudaStream_t) xfer_), "event");
            } else {
                ck(cudaEventRecord(ev->e, hs()), "event");
            }
            pend(gpu_[h], ev);
        } else {
            free_.push_back(gpu_[h]);
        }
    }
    if (host_[h] >= 0) {
        free_host_.push_back(host_[h]); // a copy to it still in flight is ahead of any later use on the same stream
        --ts_.host_pages_in_use;
    }
    gpu_[h] = host_[h] = -1;
    users_[h] = 0;
    restore_seq_[h] = evict_seq_[h] = 0;
    free_handles_.push_back(h);
}

// A resident sequence stops using a page that other sequences still refer to. If none of those is resident the
// page must not stay behind on the GPU where no eviction would find it.
void KvManager::drop_user(int h, Out & o) {
    --users_[h];
    unref(h);
    if (host_pages_ > 0 && ref_[h] > 0 && users_[h] == 0 && gpu_[h] >= 0) page_out(h, o);
}

void KvManager::set_table(int slot, int logical, int page) {
    if (page < 0 || page >= n_pages_) throw std::logic_error("kv page table: page " + std::to_string(page) + " for slot " + std::to_string(slot));
    // An asynchronous copy on the same stream as the kernels: ordered after every launch
    // made so far and before every later one.
    ck(cudaMemcpyAsync(dev_.table + (size_t) slot * dev_.max_pages_per_seq + logical, &page, sizeof(int), cudaMemcpyHostToDevice, hs()), "page table");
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
        const int from = pg[lp];
        if (state(from) != GPU_RESIDENT) throw std::logic_error("kv append: copy on write from a page that is not GPU_RESIDENT");
        const int to = alloc();                                 // may evict other sequences, never this step's
        const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
        const size_t gf = (size_t) gpu_[from], gt = (size_t) gpu_[to];
        // whole page: rows beyond `row` are unwritten in both and never read before being written
        ck(cudaMemcpyAsync((char *) dev_.k + gt * kvp, (char *) dev_.k + gf * kvp, kvp, cudaMemcpyDeviceToDevice, hs()), "cow");
        ck(cudaMemcpyAsync((char *) dev_.v + gt * kvp, (char *) dev_.v + gf * kvp, kvp, cudaMemcpyDeviceToDevice, hs()), "cow");
        ck(cudaMemcpyAsync((char *) dev_.idx + gt * ip, (char *) dev_.idx + gf * ip, ip, cudaMemcpyDeviceToDevice, hs()), "cow");
        Out o;
        drop_user(from, o);    // if no resident sequence uses it any more it leaves the GPU, after the copy above
        finish_out(o);
        pg[lp] = to;
        set_table(slot, lp, gpu_[to]);
        ++cow_;
    } else {
        if (state(pg[lp]) != GPU_RESIDENT) throw std::logic_error("kv append: writing a page that is not GPU_RESIDENT");
        if (host_[pg[lp]] >= 0) {
            // the page gets a new row: its host copy is no longer the page
            free_host_.push_back(host_[pg[lp]]);
            host_[pg[lp]] = -1;
            --ts_.host_pages_in_use;
            evict_seq_[pg[lp]] = 0;      // a copy out still in flight ends in a host page this handle no longer owns
        }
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
    Out o;
    for (int h : pages_[slot]) {
        if (resident_[slot]) drop_user(h, o);
        else unref(h);
    }
    if (host_pages_ > 0) finish_out(o);
    pages_[slot].clear();
    len_[slot] = 0;
    resident_[slot] = 1;
}

int KvManager::pages_shared(int slot) const {
    int n = 0;
    for (int p : pages_[slot]) n += ref_[p] > 1;
    return n;
}

int KvManager::step_need(const std::vector<int> & slots, const std::vector<int> & new_positions) const {
    int need = 0;
    std::vector<char> seen(ref_.size(), 0);
    for (size_t i = 0; i < slots.size(); ++i) {
        const int s = slots[i], L = len_[(size_t) s], n = i < new_positions.size() ? new_positions[i] : 0;
        for (int h : pages_[(size_t) s])
            if (!seen[(size_t) h]) {
                seen[(size_t) h] = 1;
                need += gpu_[(size_t) h] < 0;
            }
        if (n <= 0) continue;
        need += (L + n + dev_.page_len - 1) / dev_.page_len - (L + dev_.page_len - 1) / dev_.page_len;
        if (L % dev_.page_len != 0 && ref_[(size_t) pages_[(size_t) s].back()] > 1) ++need;   // a private copy of the shared last page
    }
    return need;
}

bool KvManager::step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const {
    for (size_t i = 0; i < slots.size(); ++i)
        if (len_[(size_t) slots[i]] + (i < new_positions.size() ? new_positions[i] : 0) > dev_.max_pages_per_seq * dev_.page_len) return false;
    return step_need(slots, new_positions) <= (int) free_.size() + (int) pending_.size() + pages_reclaimable(&slots);
}

int KvManager::room_for(const std::vector<int> & slots) const {
    // GPU pages a step with these sequences can count on: free ones, ones being freed, and those that evicting the
    // other sequences would free, less the pages of these sequences that are on the host and must come back
    return (int) free_.size() + (int) pending_.size() + pages_reclaimable(&slots) - step_need(slots, {});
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

void KvManager::begin_step(const std::vector<int> & slots) {
    ++step_;
    for (int s : slots) used_step_[(size_t) s] = step_;
}

void KvManager::evict(int slot) {
    if (host_pages_ == 0 || !resident_[slot]) return;
    resident_[slot] = 0;
    ++ts_.evictions;
    const long copied0 = ts_.pages_to_host;
    Out o;
    for (int h : pages_[slot]) {
        if (--users_[h] > 0) {
            ++ts_.pages_kept;
            continue;
        }
        if (gpu_[h] >= 0) page_out(h, o);
    }
    finish_out(o);
    ++slot_stats_[(size_t) slot].evictions;
    slot_stats_[(size_t) slot].pages_to_host += ts_.pages_to_host - copied0;
}

bool KvManager::restore(int slot, bool may_evict) {
    if (resident_[slot]) return true;
    // all or nothing: count first
    int need = 0;
    for (int h : pages_[slot]) need += users_[h] == 0 && gpu_[h] < 0;
    std::vector<int> keep;
    if (may_evict) {
        for (int s = 0; s < n_slots_; ++s)
            if (s == slot || used_step_[(size_t) s] == step_) keep.push_back(s);
    }
    if (need > (int) free_.size() + (int) pending_.size() + (may_evict ? pages_reclaimable(&keep) : 0)) return false;
    resident_[slot] = 1;
    ++ts_.restores;
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    const int protect0 = protect_;
    protect_ = slot; // not a victim of the allocations below
    bool waited = false;
    int n = 0;
    try {
        for (size_t i = 0; i < pages_[slot].size(); ++i) {
            const int h = pages_[slot][i];
            if (users_[h] == 0 && gpu_[h] < 0) {
                if (host_[h] < 0) throw std::logic_error("kv restore: page " + std::to_string(h) + " is on neither tier");
                const int g = alloc_gpu(may_evict);
                if (!waited) {
                    // the GPU pages may still be read by kernels enqueued so far
                    cudaEvent_t e;
                    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
                    ck(cudaEventRecord(e, hs()), "event");
                    ck(cudaStreamWaitEvent((cudaStream_t) xfer_, e, 0), "wait event");
                    ck(cudaEventDestroy(e), "event"); // released by the runtime when it has completed
                    waited = true;
                }
                const char * src = (const char *) host_ptr(host_[h]);
                ck(cudaMemcpyAsync((char *) dev_.k + (size_t) g * kvp, src, kvp, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
                ck(cudaMemcpyAsync((char *) dev_.v + (size_t) g * kvp, src + kvp, kvp, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
                ck(cudaMemcpyAsync((char *) dev_.idx + (size_t) g * ip, src + 2 * kvp, ip, cudaMemcpyHostToDevice, (cudaStream_t) xfer_), "kv to gpu");
                gpu_[h] = g;
                restore_seq_[h] = seq_ + 1;                      // RESTORING until use() has made the compute stream wait
                ++n;
                ++ts_.pages_to_gpu;
                ts_.bytes_to_gpu += page_bytes_;
            } else {
                ++ts_.pages_hit;
            }
            ++users_[h];
            set_table(slot, (int) i, gpu_[h]);
        }
    } catch (...) {
        protect_ = protect0;
        throw;       // the count above makes this unreachable short of a CUDA error; state is then not recoverable
    }
    protect_ = protect0;
    ++slot_stats_[(size_t) slot].restores;
    slot_stats_[(size_t) slot].pages_to_gpu += n;
    if (n > 0) {
        Ev * ev = new Ev;
        ck(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(ev->e, (cudaStream_t) xfer_), "event");
        ev->refs = 1;
        restores_.push_back({++seq_, ev});
    }
    return true;
}

void KvManager::use(int slot) {
    used_step_[slot] = step_;
    last_use_[slot] = ++clock_;
    if (host_pages_ == 0) return;
    if (!resident_[slot] && !restore(slot, true)) throw std::runtime_error("kv pool: the step's sequences do not fit on the GPU");
    long need = 0;
    for (int h : pages_[slot]) need = std::max(need, restore_seq_[h]);
    if (need <= awaited_) return;
    // the transfer stream runs its copies in order: awaiting the newest one needed covers the earlier ones
    for (size_t i = 0; i < restores_.size();) {
        if (restores_[i].first <= need) {
            if (restores_[i].first == need) ck(cudaStreamWaitEvent(hs(), restores_[i].second->e, 0), "wait event");
            if (--restores_[i].second->refs == 0) cudaEventDestroy(restores_[i].second->e), delete restores_[i].second;
            restores_[i] = restores_.back();
            restores_.pop_back();
        } else {
            ++i;
        }
    }
    awaited_ = need;                                             // RESTORING -> GPU_RESIDENT for every page up to here
}

void KvManager::check() const {
    auto fail = [](const std::string & m) { throw std::logic_error("kv check: " + m); };
    const size_t nh = ref_.size();
    std::vector<int> owner((size_t) n_pages_, 0);     // 1: free, 2: pending, 3: a handle
    for (int g : free_) {
        if (g < 0 || g >= n_pages_) fail("free list holds page " + std::to_string(g));
        if (owner[(size_t) g]++) fail("GPU page " + std::to_string(g) + " is free twice");
    }
    for (const auto & p : pending_) {
        if (p.gpu < 0 || p.gpu >= n_pages_) fail("pending list holds page " + std::to_string(p.gpu));
        if (owner[(size_t) p.gpu]++) fail("GPU page " + std::to_string(p.gpu) + " is pending and free, or pending twice");
    }
    std::vector<int> refs(nh, 0), users(nh, 0);
    for (int s = 0; s < n_slots_; ++s) {
        if ((int) pages_[(size_t) s].size() != (len_[(size_t) s] + dev_.page_len - 1) / dev_.page_len) fail("slot " + std::to_string(s) + ": page count does not match its length");
        for (int h : pages_[(size_t) s]) {
            if (h < 0 || (size_t) h >= nh) fail("slot " + std::to_string(s) + " holds handle " + std::to_string(h));
            ++refs[(size_t) h];
            if (resident_[(size_t) s]) {
                ++users[(size_t) h];
                const PageState st = state(h);
                if (st != GPU_RESIDENT && st != RESTORING) fail("resident slot " + std::to_string(s) + " has a page that is not on the GPU or on its way there");
            }
        }
    }
    std::vector<char> host_used((size_t) std::max(1, host_pages_), 0);
    for (size_t h = 0; h < nh; ++h) {
        if (refs[h] != ref_[h]) fail("handle " + std::to_string(h) + ": reference count " + std::to_string(ref_[h]) + ", referenced by " + std::to_string(refs[h]) + " slots");
        if (users[h] != users_[h]) fail("handle " + std::to_string(h) + ": " + std::to_string(users_[h]) + " users recorded, " + std::to_string(users[h]) + " resident slots hold it");
        if (ref_[h] == 0) {
            if (gpu_[h] >= 0 || host_[h] >= 0) fail("unreferenced handle " + std::to_string(h) + " still has a page");
            continue;
        }
        const int g = gpu_[h];
        if (g >= 0) {
            if (g >= n_pages_) fail("handle " + std::to_string(h) + " maps to GPU page " + std::to_string(g));
            if (owner[(size_t) g]++) fail("GPU page " + std::to_string(g) + " belongs to a handle and is also free, pending or another handle's");
        }
        {
            if (g < 0 && host_[h] < 0) fail("handle " + std::to_string(h) + " has neither a GPU page nor a host copy");
            if (evict_seq_[h] > 0 && host_[h] < 0) fail("handle " + std::to_string(h) + " is being copied out but has no host page");
            if (host_pages_ > 0 && users_[h] == 0 && g >= 0 && !free_host_.empty() && host_[h] < 0) fail("handle " + std::to_string(h) + " is on the GPU without a resident user although the host has room");
            if (host_[h] >= 0) {
                if (host_[h] >= host_pages_ || host_used[(size_t) host_[h]]++) fail("host page " + std::to_string(host_[h]) + " used twice or out of range");
            }
        }
    }
    for (int hp : free_host_)
        if (hp < 0 || hp >= host_pages_ || host_used[(size_t) hp]++) fail("host page " + std::to_string(hp) + " is free and in use, or free twice");
    for (int g = 0; g < n_pages_; ++g)
        if (!owner[(size_t) g]) fail("GPU page " + std::to_string(g) + " is lost (not free, not pending, no handle)");
}

} // namespace housho::native::cuda
