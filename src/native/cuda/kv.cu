#include "housho/native/cuda/kv.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {
void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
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
    disk_.assign(nh, -1), host_stamp_.assign(nh, 0);
    for (int p = n_pages - 1; p >= 0; --p) free_.push_back(p);
    for (int h = nh - 1; h >= 0; --h) free_handles_.push_back(h);
    for (int h = host_pages_ - 1; h >= 0; --h) free_host_.push_back(h);
    len_.assign(n_slots, 0);
    pages_.resize(n_slots);
    base_.assign(n_slots, 0);
    resident_.assign(n_slots, 1);
    slot_stats_.assign((size_t) n_slots, KvSlotStats());
    used_step_.assign(n_slots, -1), last_use_.assign(n_slots, 0);
}

KvManager::~KvManager() {
    if (xfer_) cudaStreamSynchronize((cudaStream_t) xfer_);
    for (auto & t : timers_) cudaEventDestroy((cudaEvent_t) t.a), cudaEventDestroy((cudaEvent_t) t.b);
    if (fd_ >= 0) close(fd_);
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
    if (evict_seq_[(size_t) h] > 0) return EVICTING;
    return host_[(size_t) h] >= 0 ? HOST_RESIDENT : DISK_RESIDENT;
}

void * KvManager::timed_event(void * stream) {
    cudaEvent_t e;
    ck(cudaEventCreateWithFlags(&e, cudaEventDefault), "event");
    ck(cudaEventRecord(e, (cudaStream_t) stream), "event");
    return (void *) e;
}

void KvManager::poll() {
    for (size_t i = 0; i < timers_.size();) {
        const cudaError_t q = cudaEventQuery((cudaEvent_t) timers_[i].b);
        if (q == cudaErrorNotReady) { ++i; continue; }
        ck(q, "event query");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, (cudaEvent_t) timers_[i].a, (cudaEvent_t) timers_[i].b), "event time");
        if (timers_[i].kind == 0) ts_.xfer_s += ms / 1e3, ++ts_.xfer_batches;
        else ts_.stall_s += ms / 1e3, ++ts_.stalls;
        cudaEventDestroy((cudaEvent_t) timers_[i].a), cudaEventDestroy((cudaEvent_t) timers_[i].b);
        timers_[i] = timers_.back();
        timers_.pop_back();
    }
}

void KvManager::note_host(int h) {
    host_stamp_[(size_t) h] = ++stamp_;
    host_fifo_.push_back({h, stamp_});
}

void KvManager::free_disk_of(int h) {
    if (disk_[(size_t) h] < 0) return;
    free_disk_.push_back(disk_[(size_t) h]);
    disk_[(size_t) h] = -1;
    --ts_.disk_pages_in_use;
}

void KvManager::enable_disk(const char * path, int disk_pages) {
    if (host_pages_ == 0 || disk_pages <= 0 || fd_ >= 0) return;
    int fd = page_bytes_ % 4096 == 0 ? open(path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0600) : -1;
    if (fd < 0) fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);       // a file system without direct I/O
    if (fd < 0) throw std::runtime_error(std::string("kv disk tier: cannot open ") + path + ": " + strerror(errno));
    unlink(path);                                                // the file lives as long as the descriptor
    if (const int rc = posix_fallocate(fd, 0, (off_t) ((size_t) disk_pages * page_bytes_))) {   // no surprise in the middle of an eviction
        close(fd);
        throw std::runtime_error(std::string("kv disk tier: cannot reserve the file: ") + strerror(rc));
    }
    fd_ = fd, disk_pages_ = disk_pages;
    const size_t nh0 = ref_.size(), nh = nh0 + (size_t) disk_pages;
    ref_.resize(nh, 0), gpu_.resize(nh, -1), host_.resize(nh, -1), users_.resize(nh, 0), restore_seq_.resize(nh, 0), evict_seq_.resize(nh, 0);
    disk_.resize(nh, -1), host_stamp_.resize(nh, 0);
    for (size_t h = nh; h-- > nh0;) free_handles_.insert(free_handles_.begin(), (int) h);   // used after the handles that were there
    for (int d = disk_pages - 1; d >= 0; --d) free_disk_.push_back(d);
}

// Pinned host memory is full. In the order in which pages got their host page: a page that is also on the GPU loses
// its (redundant) host copy; a page that is only on the host is written to the file. Pages with a copy still running
// are passed over. Returns whether a host page is free now.
bool KvManager::make_host_room(bool drained) {
    if (!free_host_.empty()) return true;
    if (fd_ < 0) return false;                                   // no file tier: as before, the page stays where it is
    // A page whose copy out belongs to an eviction that is still being put together, or has not been reaped, keeps
    // its host page. A page on its way back to the GPU keeps it until the transfer stream has run that copy.
    auto in_flight = [&](size_t h) { return evict_seq_[h] > 0 || (!drained && restore_seq_[h] > awaited_); };
    // first: pages that came from the file and are on the GPU again (GPU, host and file hold them); without this,
    // every page restored from the file would push another page to the file
    for (size_t k = 0, n = from_disk_.size(); k < n; ++k) {
        const std::pair<int, long> e = from_disk_.back();
        from_disk_.pop_back();
        const size_t h = (size_t) e.first;
        if (ref_[h] == 0 || host_[h] < 0 || host_stamp_[h] != e.second || disk_[h] < 0) continue;   // stale entry
        if (gpu_[h] < 0 || in_flight(h)) {
            from_disk_.insert(from_disk_.begin(), e);            // its copy to the GPU has not been awaited yet
            continue;
        }
        free_host_.push_back(host_[h]);
        host_[h] = -1;
        --ts_.host_pages_in_use, ++ts_.host_copies_dropped;
        return true;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        const size_t n = host_fifo_.size() - fifo_head_;
        for (size_t k = 0; k < n; ++k) {
            const std::pair<int, long> e = host_fifo_[fifo_head_++];
            const size_t h = (size_t) e.first;
            if (ref_[h] == 0 || host_[h] < 0 || host_stamp_[h] != e.second) continue;       // stale entry
            bool done = false;
            if (in_flight(h)) {
                // a copy to or from this host page may still be running
            } else if (gpu_[h] >= 0) {
                ++ts_.host_copies_dropped;
                done = true;
            } else if (fd_ >= 0 && (disk_[h] >= 0 || !free_disk_.empty())) {
                if (disk_[h] < 0) {
                    const int d = free_disk_.back();
                    free_disk_.pop_back();
                    const double t0 = now_s();
                    const char * src = (const char *) host_ptr(host_[h]);
                    for (size_t off = 0; off < page_bytes_;) {
                        const ssize_t w = pwrite(fd_, src + off, page_bytes_ - off, (off_t) ((size_t) d * page_bytes_ + off));
                        if (w <= 0) {
                            if (w < 0 && errno == EINTR) continue;
                            free_disk_.push_back(d);
                            throw std::runtime_error(std::string("kv disk tier: write failed: ") + strerror(errno));
                        }
                        off += (size_t) w;
                    }
                    ts_.disk_write_s += now_s() - t0;
                    disk_[h] = d;
                    ++ts_.pages_to_disk, ++ts_.disk_pages_in_use;
                    ts_.bytes_to_disk += page_bytes_;
                }
                done = true;
            }
            if (!done) { host_fifo_.push_back(e); continue; }
            free_host_.push_back(host_[h]);
            host_[h] = -1;
            --ts_.host_pages_in_use;
            if (fifo_head_ > 65536 && fifo_head_ * 2 > host_fifo_.size()) {
                host_fifo_.erase(host_fifo_.begin(), host_fifo_.begin() + (long) fifo_head_);
                fifo_head_ = 0;
            }
            return true;
        }
        if (attempt == 0) {
            // every candidate has a copy in flight: let the transfer stream finish, then look again
            const double t0 = now_s();
            ck(cudaStreamSynchronize((cudaStream_t) xfer_), "transfer stream");
            ts_.host_wait_s += now_s() - t0, ++ts_.host_waits;
            reap(false);
            drained = true;
            if (!free_host_.empty()) return true;
            for (size_t k = 0, n = from_disk_.size(); k < n; ++k) {      // those that were on their way to the GPU have arrived
                const std::pair<int, long> e = from_disk_.back();
                from_disk_.pop_back();
                const size_t h = (size_t) e.first;
                if (ref_[h] == 0 || host_[h] < 0 || host_stamp_[h] != e.second || disk_[h] < 0) continue;
                if (gpu_[h] < 0 || evict_seq_[h] > 0) { from_disk_.insert(from_disk_.begin(), e); continue; }
                free_host_.push_back(host_[h]);
                host_[h] = -1;
                --ts_.host_pages_in_use, ++ts_.host_copies_dropped;
                return true;
            }
        }
    }
    return false;
}

// DISK_RESIDENT -> HOST_RESIDENT. The disk copy stays valid (a full page never changes), so the page can leave host
// memory again without a write.
bool KvManager::load_from_disk(int h) {
    if (fd_ < 0 || disk_[(size_t) h] < 0 || host_[(size_t) h] >= 0) throw std::logic_error("kv load_from_disk: page " + std::to_string(h) + " is not on the disk tier only");
    // The host page may have been the source or the destination of a copy that is still on the transfer stream; a
    // read into it from this thread is not ordered with that stream, so the stream is drained first.
    double t0 = now_s();
    ck(cudaStreamSynchronize((cudaStream_t) xfer_), "transfer stream");
    ts_.host_wait_s += now_s() - t0;
    if (free_host_.empty() && !make_host_room(true)) return false;
    const int hp = free_host_.back();
    free_host_.pop_back();
    while (hp >= host_alloc_) {
        void * c = nullptr;
        ck(cudaHostAlloc(&c, (size_t) kHostChunk * page_bytes_, cudaHostAllocDefault), "pinned host memory");
        host_chunks_.push_back(c);
        host_alloc_ += kHostChunk;
    }
    t0 = now_s();
    char * dst = (char *) host_ptr(hp);
    for (size_t off = 0; off < page_bytes_;) {
        const ssize_t r = pread(fd_, dst + off, page_bytes_ - off, (off_t) ((size_t) disk_[(size_t) h] * page_bytes_ + off));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            free_host_.push_back(hp);
            throw std::runtime_error(std::string("kv disk tier: read failed: ") + (r == 0 ? "short file" : strerror(errno)));
        }
        off += (size_t) r;
    }
    ts_.disk_read_s += now_s() - t0;
    host_[(size_t) h] = hp;
    ++ts_.host_pages_in_use, ++ts_.pages_from_disk;
    ts_.bytes_from_disk += page_bytes_;
    note_host(h);
    from_disk_.push_back({h, host_stamp_[(size_t) h]});
    return true;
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
            const double t0 = now_s();
            ck(cudaEventSynchronize(ev->e), "event");
            ts_.host_wait_s += now_s() - t0, ++ts_.host_waits;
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
    void * t0 = nullptr;          // timing: recorded on the transfer stream before the first copy of the call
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
    if (host_[h] < 0 && disk_[h] < 0) {
        // no room on the host and none can be made: the page stays on the GPU (GPU_RESIDENT without a user)
        if (free_host_.empty()) {
            // the time of the file write is not transfer time: the transfer timer ends here and a new one starts below
            if (o.t0 && fd_ >= 0) timers_.push_back({o.t0, timed_event(xfer_), 0}), o.t0 = nullptr;
            if (!make_host_room()) return;
        }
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
        if (!o.t0) o.t0 = timed_event(xfer_);
        char * dst = (char *) host_ptr(hp);
        const size_t g = (size_t) gpu_[h];
        ck(cudaMemcpyAsync(dst, (char *) dev_.k + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        ck(cudaMemcpyAsync(dst + kvp, (char *) dev_.v + g * kvp, kvp, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        ck(cudaMemcpyAsync(dst + 2 * kvp, (char *) dev_.idx + g * ip, ip, cudaMemcpyDeviceToHost, (cudaStream_t) xfer_), "kv to host");
        host_[h] = hp;
        note_host(h);
        ++ts_.host_pages_in_use;
        ++ts_.pages_to_host;
        ts_.bytes_to_host += page_bytes_;
        evict_seq_[h] = ++out_seq_;      // EVICTING from here on: its host page is not a spare copy (make_host_room)
        o.copied.push_back(h);
    } else if (restore_seq_[h] > awaited_) {
        // a valid copy exists (in host memory or in the file), but the copy that was bringing the page to the GPU may still be running: the GPU
        // page is given back after the transfer stream has passed it
        ++ts_.pages_dropped;
        o.restoring.push_back(h);
    } else {
        // a valid copy exists (in host memory or in the file): only the GPU page is given back, once the kernels
        // enqueued so far are done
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
            pend(gpu_[h], after_copy, h, evict_seq_[h]);         // EVICTING (set in page_out) until this entry is reaped
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
        for (int h : o.restoring) {
            pend(gpu_[h], after_copy);
            gpu_[h] = -1;
            restore_seq_[h] = 0;
        }
    }
    if (o.t0) timers_.push_back({o.t0, timed_event(xfer_), 0});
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
    if (!trim_mark_.empty() && trim_mark_[(size_t) p]) {        // statistics of the window pool: a page a trim freed is in use again
        ++trim_reused_;
        trim_reused_other_ += trim_mark_[(size_t) p] - 1 != cur_slot_;
        trim_mark_[(size_t) p] = 0;
    }
    return p;
}

void KvManager::set_poison(bool on) {
    poison_ = on;
    if (!on) return;
    const size_t kvb = (size_t) n_pages_ * dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ib = (size_t) n_pages_ * dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    ck(cudaMemset(dev_.k, 0xff, kvb), "poison");
    ck(cudaMemset(dev_.v, 0xff, kvb), "poison");
    ck(cudaMemset(dev_.idx, 0xff, ib), "poison");
}

int KvManager::alloc() {
    if (free_handles_.empty()) throw std::runtime_error("kv pool: out of pages");
    const int g = alloc_gpu();
    if (poison_) {
        // a fresh page holds what its last owner left: overwrite it, after everything enqueued on the compute stream
        const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
        ck(cudaMemsetAsync((char *) dev_.k + (size_t) g * kvp, 0xff, kvp, 0), "poison");
        ck(cudaMemsetAsync((char *) dev_.v + (size_t) g * kvp, 0xff, kvp, 0), "poison");
        ck(cudaMemsetAsync((char *) dev_.idx + (size_t) g * ip, 0xff, ip, 0), "poison");
        ++poisoned_pages_;
    }
    const int h = free_handles_.back();
    free_handles_.pop_back();
    ref_[h] = 1;
    gpu_[h] = g, host_[h] = -1, users_[h] = 1, restore_seq_[h] = 0, evict_seq_[h] = 0;
    disk_[h] = -1, host_stamp_[h] = 0;
    return h;
}

void KvManager::unref(int h) {
    if (--ref_[h] != 0) return;
    if (gpu_[h] >= 0) {
        if (poison_free_ && !(host_pages_ > 0 && restore_seq_[h] > awaited_)) {
            // test only: the page is free from here on; whoever reads it after the kernels enqueued so far reads NaN.
            // (A page still being written by a transfer is left alone: alloc() poisons it when it is handed out.)
            const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
            const size_t g = (size_t) gpu_[h];
            ck(cudaMemsetAsync((char *) dev_.k + g * kvp, 0xff, kvp, hs()), "poison");
            ck(cudaMemsetAsync((char *) dev_.v + g * kvp, 0xff, kvp, hs()), "poison");
            ck(cudaMemsetAsync((char *) dev_.idx + g * ip, 0xff, ip, hs()), "poison");
            ++poisoned_pages_;
        }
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
    free_disk_of(h);
    gpu_[h] = host_[h] = -1;
    host_stamp_[h] = 0;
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

void KvManager::clear_table(int slot, int first, int n) {
    if (n <= 0) return;
    if ((int) minus_.size() < n) minus_.assign((size_t) n, -1);
    // as set_table: ordered after every launch made so far and before every later one
    ck(cudaMemcpyAsync(dev_.table + (size_t) slot * dev_.max_pages_per_seq + first, minus_.data(), (size_t) n * sizeof(int), cudaMemcpyHostToDevice, hs()), "page table");
}

void KvManager::set_window(int window) {
    for (int s = 0; s < n_slots_; ++s)
        if (len_[(size_t) s] != 0) throw std::logic_error("kv set_window: the pool is in use");
    window_ = window > 0 ? window : 0;
    if (window_ > 0) strict_ = true, trim_mark_.assign((size_t) n_pages_, 0);
}

int KvManager::pages_referenced() const {
    int n = 0;
    for (int r : ref_) n += r > 0;
    return n;
}

int KvManager::pages_shared_total() const {
    int n = 0;
    for (int r : ref_) n += r > 1;
    return n;
}
long KvManager::refs_total() const {
    long n = 0;
    for (int r : ref_) n += r > 0 ? r : 0;
    return n;
}

// See kv.h (window pool). The slot's references to its leading pages that lie wholly below length - (window - 1) are
// dropped, exactly as release() drops all of them: a page shared with another slot only loses this reference (and
// leaves the GPU if no resident slot uses it any more); a page nobody else references is freed through unref(),
// which parks its GPU page until the kernels enqueued so far, and any transfer that still touches it, are done.
// No row is written or moved.
void KvManager::trim(int slot) {
    if (window_ <= 0) return;
    const int keep_from = len_[(size_t) slot] - (window_ - 1);          // oldest row the slot can still read
    const int n = (keep_from <= 0 ? 0 : keep_from / dev_.page_len) - base_[(size_t) slot];
    if (n <= 0) return;
    auto & pg = pages_[(size_t) slot];
    if (n > (int) pg.size()) throw std::logic_error("kv trim: slot " + std::to_string(slot) + " holds fewer pages than its length says");
    Out o;
    for (int i = 0; i < n; ++i) {
        const int h = pg[(size_t) i];
        if (ref_[(size_t) h] == 1) {
            ++trim_freed_;
            if (gpu_[(size_t) h] >= 0) trim_mark_[(size_t) gpu_[(size_t) h]] = 1 + slot;
        }
        ++trim_refs_;
        if (resident_[(size_t) slot]) drop_user(h, o);
        else unref(h);
    }
    if (host_pages_ > 0) finish_out(o);
    if (strict_) clear_table(slot, base_[(size_t) slot], n);            // the device can no longer reach them through this slot
    pg.erase(pg.begin(), pg.begin() + n);
    base_[(size_t) slot] += n;
}

void KvManager::append(int slot) {
    cur_slot_ = slot;
    if (!resident_[slot]) use(slot);
    const int pos = len_[slot], row = pos % dev_.page_len;
    const int lp = pos / dev_.page_len - base_[slot];           // index into the slot's page list (base_ is 0 without a window)
    if (pos / dev_.page_len >= dev_.max_pages_per_seq) throw std::runtime_error("kv pool: sequence longer than the page table");
    auto & pg = pages_[slot];
    if (row == 0) {
        const int h = alloc();
        pg.push_back(h);
        set_table(slot, base_[slot] + lp, gpu_[h]);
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
        set_table(slot, base_[slot] + lp, gpu_[to]);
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
        free_disk_of(pg[lp]);            // likewise a copy in the file
    }
    len_[slot] = pos + 1;
}

void KvManager::fork(int src, int dst) {
    if (len_[dst] != 0 || !pages_[dst].empty()) throw std::logic_error("kv fork: destination slot is in use");
    pages_[dst] = pages_[src];
    base_[dst] = base_[src];                                     // the same trim point: dst holds what src still holds
    len_[dst] = len_[src];
    resident_[dst] = resident_[src];
    last_use_[dst] = last_use_[src];
    for (size_t i = 0; i < pages_[dst].size(); ++i) {
        const int h = pages_[dst][i];
        ++ref_[h];
        if (resident_[dst]) {
            ++users_[h];
            set_table(dst, base_[dst] + (int) i, gpu_[h]);
        }
    }
}

void KvManager::privatize(int slot) {
    cur_slot_ = slot;
    begin_step({slot});
    use(slot);                                                   // resident, its pages on the GPU and awaited
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    auto & pg = pages_[slot];
    for (size_t i = 0; i < pg.size(); ++i) {
        const int from = pg[i];
        if (ref_[from] < 2) continue;
        const int to = alloc();                                  // may evict other sequences, never this one (it is in the step)
        const size_t gf = (size_t) gpu_[from], gt = (size_t) gpu_[to];
        ck(cudaMemcpyAsync((char *) dev_.k + gt * kvp, (char *) dev_.k + gf * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "privatize");
        ck(cudaMemcpyAsync((char *) dev_.v + gt * kvp, (char *) dev_.v + gf * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "privatize");
        ck(cudaMemcpyAsync((char *) dev_.idx + gt * ip, (char *) dev_.idx + gf * ip, ip, cudaMemcpyDeviceToDevice, 0), "privatize");
        Out o;
        drop_user(from, o);    // if no resident sequence uses it any more it leaves the GPU, after the copy above
        finish_out(o);
        pg[i] = to;
        set_table(slot, base_[slot] + (int) i, gpu_[to]);
        ++cow_;
    }
}

void KvManager::release(int slot) {
    Out o;
    for (int h : pages_[slot]) {
        if (resident_[slot]) drop_user(h, o);
        else unref(h);
    }
    if (host_pages_ > 0) finish_out(o);
    if (strict_) clear_table(slot, base_[slot], (int) pages_[slot].size());
    pages_[slot].clear();
    base_[slot] = 0;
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
        int add = (L + n + dev_.page_len - 1) / dev_.page_len - (L + dev_.page_len - 1) / dev_.page_len;
        if (L % dev_.page_len != 0 && ref_[(size_t) pages_[(size_t) s].back()] > 1) ++add;    // a private copy of the shared last page
        if (window_ > 0 && window_step_ > 0) {
            // the slot never holds more than its window's pages plus what one step appends before the trim
            const int cap = (window_ - 1 + dev_.page_len - 1) / dev_.page_len + 1 + (std::min(n, window_step_) + dev_.page_len - 1) / dev_.page_len + 1;
            add = std::min(add, std::max(0, cap - (int) pages_[(size_t) s].size()));
        }
        need += add;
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
            need_host += host_[h] < 0 && disk_[h] < 0;
        }
    // host room: free host pages, and one more for every page the file can still take
    return n - std::max(0, need_host - (int) free_host_.size() - (fd_ >= 0 ? (int) free_disk_.size() : 0));
}

void KvManager::begin_step(const std::vector<int> & slots) {
    ++step_;
    if (!timers_.empty()) poll();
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
    cur_slot_ = slot;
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
    last_use_[slot] = ++clock_;      // just brought back: not the first victim of the next allocation
    bool waited = false, failed = false;
    void * t_first = nullptr;
    int n = 0;
    size_t done = 0;
    try {
        for (size_t i = 0; i < pages_[slot].size(); ++i) {
            const int h = pages_[slot][i];
            if (users_[h] == 0 && gpu_[h] < 0) {
                if (host_[h] < 0 && disk_[h] < 0) throw std::logic_error("kv restore: page " + std::to_string(h) + " is on no tier");
                const int g = alloc_gpu(may_evict);
                if (host_[h] < 0) {
                    // after the allocation: nothing can take its host page before the copy below is enqueued. The
                    // read is not transfer time: the transfer timer ends here and a new one starts below.
                    if (t_first) timers_.push_back({t_first, timed_event(xfer_), 0}), t_first = nullptr;
                    if (!load_from_disk(h)) {
                        free_.push_back(g);
                        failed = true;
                        break;
                    }
                }
                if (!waited) {
                    // the GPU pages may still be read by kernels enqueued so far
                    cudaEvent_t e;
                    ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
                    ck(cudaEventRecord(e, hs()), "event");
                    ck(cudaStreamWaitEvent((cudaStream_t) xfer_, e, 0), "wait event");
                    ck(cudaEventDestroy(e), "event"); // released by the runtime when it has completed
                    waited = true;
                }
                if (!t_first) t_first = timed_event(xfer_);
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
            set_table(slot, base_[slot] + (int) i, gpu_[h]);
            done = i + 1;
        }
    } catch (...) {
        protect_ = protect0;
        throw;       // the count above makes this unreachable short of a CUDA error; state is then not recoverable
    }
    protect_ = protect0;
    if (failed) {
        // No host page could be made free for a page that is on the file (host memory full of pages that cannot
        // move, file full). The sequence stays where it was: the pages brought back so far remain on the GPU without
        // a user, with their copies on the lower tiers, like pages left behind by an eviction that found no room.
        for (size_t i = 0; i < done; ++i) --users_[pages_[slot][i]];
        resident_[slot] = 0;
        --ts_.restores;
    } else {
        ++slot_stats_[(size_t) slot].restores;
    }
    slot_stats_[(size_t) slot].pages_to_gpu += n;
    if (n > 0) {
        Ev * ev = new Ev;
        ck(cudaEventCreateWithFlags(&ev->e, cudaEventDisableTiming), "event");
        ck(cudaEventRecord(ev->e, (cudaStream_t) xfer_), "event");
        ev->refs = 1;
        restores_.push_back({++seq_, ev});
    }
    if (t_first) timers_.push_back({t_first, timed_event(xfer_), 0});
    return !failed;
}

bool KvManager::restore_if_free(int slot) {
    if (host_pages_ == 0 || resident_[slot]) return true;
    reap(false);
    int need = 0;
    for (int h : pages_[slot]) need += users_[h] == 0 && gpu_[h] < 0;
    if (need > (int) free_.size()) return false;
    return restore(slot, false);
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
            if (restores_[i].first == need) {
                // how long the compute stream then stands still for this copy: between two events on it, around the wait
                void * a = timed_event(hs());
                ck(cudaStreamWaitEvent(hs(), restores_[i].second->e, 0), "wait event");
                timers_.push_back({a, timed_event(hs()), 1});
            }
            if (--restores_[i].second->refs == 0) cudaEventDestroy(restores_[i].second->e), delete restores_[i].second;
            restores_[i] = restores_.back();
            restores_.pop_back();
        } else {
            ++i;
        }
    }
    awaited_ = need;                                             // RESTORING -> GPU_RESIDENT for every page up to here
}

void KvManager::save_slot(int slot, FILE * f) const {
    if (host_pages_ > 0) throw std::logic_error("kv save_slot: not with the host tier");
    ck(cudaDeviceSynchronize(), "synchronize");
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    const int head[8] = {0x4b565331, len_[(size_t) slot], base_[(size_t) slot], (int) pages_[(size_t) slot].size(), dev_.n_attn, dev_.page_len, dev_.kv_width, dev_.idx_width};
    if (fwrite(head, sizeof(head), 1, f) != 1) throw std::runtime_error("kv save_slot: write failed");
    std::vector<char> buf(2 * kvp + ip);
    for (int h : pages_[(size_t) slot]) {
        const size_t g = (size_t) gpu_[(size_t) h];
        ck(cudaMemcpy(buf.data(), (char *) dev_.k + g * kvp, kvp, cudaMemcpyDeviceToHost), "save");
        ck(cudaMemcpy(buf.data() + kvp, (char *) dev_.v + g * kvp, kvp, cudaMemcpyDeviceToHost), "save");
        if (ip) ck(cudaMemcpy(buf.data() + 2 * kvp, (char *) dev_.idx + g * ip, ip, cudaMemcpyDeviceToHost), "save");
        if (fwrite(buf.data(), buf.size(), 1, f) != 1) throw std::runtime_error("kv save_slot: write failed");
    }
}

void KvManager::load_slot(int slot, FILE * f) {
    if (host_pages_ > 0) throw std::logic_error("kv load_slot: not with the host tier");
    if (len_[(size_t) slot] != 0 || !pages_[(size_t) slot].empty()) throw std::logic_error("kv load_slot: the slot is in use");
    int head[8];
    if (fread(head, sizeof(head), 1, f) != 1 || head[0] != 0x4b565331 || head[4] != dev_.n_attn || head[5] != dev_.page_len || head[6] != dev_.kv_width || head[7] != dev_.idx_width)
        throw std::runtime_error("kv load_slot: not a saved slot of a pool of this shape");
    const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
    std::vector<char> buf(2 * kvp + ip);
    cur_slot_ = slot;
    for (int i = 0; i < head[3]; ++i) {
        if (fread(buf.data(), buf.size(), 1, f) != 1) throw std::runtime_error("kv load_slot: short file");
        const int h = alloc();
        ck(cudaDeviceSynchronize(), "synchronize");            // behind the poison of a fresh page, if that is on
        const size_t g = (size_t) gpu_[(size_t) h];
        ck(cudaMemcpy((char *) dev_.k + g * kvp, buf.data(), kvp, cudaMemcpyHostToDevice), "load");
        ck(cudaMemcpy((char *) dev_.v + g * kvp, buf.data() + kvp, kvp, cudaMemcpyHostToDevice), "load");
        if (ip) ck(cudaMemcpy((char *) dev_.idx + g * ip, buf.data() + 2 * kvp, ip, cudaMemcpyHostToDevice), "load");
        pages_[(size_t) slot].push_back(h);
        set_table(slot, head[2] + i, gpu_[(size_t) h]);
    }
    len_[(size_t) slot] = head[1], base_[(size_t) slot] = head[2];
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
        if ((int) pages_[(size_t) s].size() != (len_[(size_t) s] + dev_.page_len - 1) / dev_.page_len - base_[(size_t) s]) fail("slot " + std::to_string(s) + ": page count does not match its length");
        {
            // window pool: between steps a slot holds exactly the pages that reach into its window (none older, none missing)
            const int keep_from = window_ > 0 ? len_[(size_t) s] - (window_ - 1) : 0;
            const int want = keep_from <= 0 ? 0 : keep_from / dev_.page_len;
            if (base_[(size_t) s] != want) fail("slot " + std::to_string(s) + ": first held page " + std::to_string(base_[(size_t) s]) + ", its window starts in page " + std::to_string(want));
        }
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
            if (g < 0 && host_[h] < 0 && disk_[h] < 0) fail("handle " + std::to_string(h) + " has neither a GPU page nor a host copy nor a page of the file");
            if (disk_[h] >= disk_pages_) fail("handle " + std::to_string(h) + " maps to page " + std::to_string(disk_[h]) + " of the file");
            if (evict_seq_[h] > 0 && host_[h] < 0) fail("handle " + std::to_string(h) + " is being copied out but has no host page");
            if (host_pages_ > 0 && users_[h] == 0 && g >= 0 && !free_host_.empty() && host_[h] < 0 && disk_[h] < 0) fail("handle " + std::to_string(h) + " is on the GPU without a resident user although the host has room");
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
