// Positional context memory of the GPU engine: attention K/V rows and indexer keys of all
// attention layers in ref-counted physical pages, reached through one page table per
// sequence slot. Written for this engine; nothing is ported from another runtime.
//
//   * A logical position of a sequence is (page = table[slot][pos / page_len], row = pos % page_len).
//   * fork(src, dst) copies the page table and adds references: no row is copied.
//   * A sequence that appends into a page it shares with another sequence first gets a
//     private copy of the rows written so far (copy on write). The copy is enqueued on
//     the GPU stream before any kernel that could read the new page, and the page table
//     entry on the device changes after the copy is enqueued, so no kernel can observe a
//     half-copied page.
//   * Recurrent state is not kept here and is never shared (see RecState).
// Rows are stored as float16 (the K/V precision measured as safe in
// docs/precision-sensitivity.md); attention arithmetic on them is float32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace housho::native::cuda {

struct KvPoolDev {
    int n_attn = 0, page_len = 0, kv_width = 0, idx_width = 0, max_pages_per_seq = 0;
    void * k = nullptr;   // float16 [page][attn layer][row][kv_width]
    void * v = nullptr;
    void * idx = nullptr; // float16 [page][attn layer][row][idx_width]
    int * table = nullptr; // [slot][max_pages_per_seq] physical page of each logical page
};

// Host tier (off unless host_pages > 0). A page is then a handle that lives on the GPU, in pinned host memory, or
// both. evict(slot) marks a sequence as not resident; a page no resident sequence refers to is copied to the host
// (once, however many sequences share it) and its GPU page is given back when the copy has completed.
// restore(slot) brings the pages back; the copies run on a transfer stream beside the compute stream:
//   * a copy to the host starts only after everything enqueued on the compute stream so far (the kernels that
//     wrote the page), and the GPU page is not reused before the copy has completed;
//   * a copy to the GPU starts only after everything enqueued on the compute stream so far (kernels that may still
//     read the GPU page's previous content), and use(slot) makes the compute stream wait for the copy before any
//     kernel of a step can read the page.
// A full page is immutable, so its host copy stays valid after a restore and a second eviction costs no transfer.
// When the GPU pool is empty, append() evicts the least recently used sequence that is not in the current step.
// Per sequence slot, cumulative since the manager was made (never reset: a caller that follows one sequence takes
// differences). Counters only; nothing reads them to decide anything.
struct KvSlotStats {
    long evictions = 0, restores = 0;           // times this sequence left the GPU / came back
    long pages_to_host = 0, pages_to_gpu = 0;   // pages copied for it
};

struct KvTierStats {
    long evictions = 0, restores = 0;           // sequences
    long pages_to_host = 0, pages_to_gpu = 0;   // pages copied
    long pages_dropped = 0;                     // evicted without a copy (valid host copy existed)
    long pages_kept = 0;                        // not evicted because a resident sequence shares them
    long pages_hit = 0;                         // needed at a restore and still on the GPU
    long auto_evictions = 0;                    // sequences evicted by allocation pressure
    size_t bytes_to_host = 0, bytes_to_gpu = 0;
    int host_pages_in_use = 0;
};

class KvManager {
  public:
    // xfer_stream: a cudaStream_t for transfers (may be null when host_pages == 0)
    KvManager(int n_attn, int kv_width, int idx_width, int n_pages, int n_slots, int max_positions, int page_len = 64, int host_pages = 0, void * xfer_stream = nullptr);
    ~KvManager();
    KvManager(const KvManager &) = delete;
    KvManager & operator=(const KvManager &) = delete;

    const KvPoolDev & dev() const { return dev_; }
    int length(int slot) const { return len_[slot]; }
    // Makes position length(slot) writable for the slot and advances the length. The slot must have been use()d in
    // this step when the host tier is on.
    void append(int slot);
    // dst must be empty. The two slots then share every page of src.
    void fork(int src, int dst);
    void release(int slot);

    // Host tier
    bool tiered() const { return host_pages_ > 0; }
    // Where a page is. Transitions:
    //   GPU_RESIDENT -> EVICTING       its sequences left the GPU and the copy to host memory is enqueued
    //   EVICTING     -> HOST_RESIDENT  that copy has completed; only then is the GPU page given back to the pool
    //   GPU_RESIDENT -> HOST_RESIDENT  a valid host copy already existed; the GPU page is given back once every
    //                                  kernel enqueued so far has run
    //   HOST_RESIDENT / EVICTING -> RESTORING   a copy to a GPU page is enqueued (behind a pending copy out: the
    //                                  transfer stream runs in order)
    //   RESTORING    -> GPU_RESIDENT   the compute stream has been made to wait for that copy (use())
    // A page in transfer is never given to another handle and never read or written by a step: GPU pages leave
    // through `pending_` (freed when their event has completed) and a step only touches pages that use() has
    // brought to GPU_RESIDENT.
    enum PageState : char { NO_PAGE = 0, GPU_RESIDENT, EVICTING, HOST_RESIDENT, RESTORING };
    PageState state(int handle) const;

    // A step declares its sequences first: none of them can be chosen as a victim while the step is prepared.
    void begin_step(const std::vector<int> & slots);
    // Pages a step needs from the pool: pages of its sequences that are not on the GPU, plus pages for
    // new_positions[i] more positions of slots[i] (a private copy of a shared last page included).
    int step_need(const std::vector<int> & slots, const std::vector<int> & new_positions) const;
    // Whether that many can be had: free pages, pages being freed, and pages that evicting other sequences frees.
    bool step_fits(const std::vector<int> & slots, const std::vector<int> & new_positions) const;
    void use(int slot);       // the slot takes part in the current step: resident, transfers awaited by the compute stream
    void evict(int slot);     // asynchronous; a no-op without the host tier
    // Asynchronous. Either the whole sequence is brought back or nothing changes. may_evict: other sequences may be
    // evicted for it (a step); false: only free pages are used (a prefetch never pushes anyone out). Returns whether
    // the sequence is resident afterwards.
    bool restore(int slot, bool may_evict = false);
    bool resident(int slot) const { return resident_[slot]; }
    const KvTierStats & tier_stats() const { return ts_; }
    const KvSlotStats & slot_stats(int slot) const { return slot_stats_[(size_t) slot]; }
    int pages_reclaimable(const std::vector<int> * keep = nullptr) const;   // GPU pages that eviction of other sequences could free
    int room_for(const std::vector<int> & slots) const;   // pages a step with these sequences can allocate

    // Invariants of the page bookkeeping; throws std::logic_error naming the first one that does not hold. For tests.
    void check() const;

    int pages_in_use() const { return n_pages_ - (int) free_.size() - (int) pending_.size(); }
    int pages_total() const { return n_pages_; }
    int pages_shared(int slot) const;
    long copies_on_write() const { return cow_; }
    size_t bytes() const { return bytes_; }
    size_t page_bytes() const { return page_bytes_; }
    size_t host_bytes() const { return (size_t) host_alloc_ * page_bytes_; }

  private:
    struct Ev;
    struct Out;               // pages leaving the GPU in one call: their events
    void page_out(int h, Out & o);     // the page has no resident user left: copy to the host if needed, give the GPU page back later
    void finish_out(Out & o);
    void drop_user(int h, Out & o);    // a resident sequence stops using the page
    int alloc();              // a handle with a GPU page
    int alloc_gpu(bool may_evict = true);
    void pend(int gpu, Ev * ev, int handle = -1, long seq = 0);
    void unref(int h);
    void set_table(int slot, int logical, int page);
    void reap(bool wait);
    void * host_ptr(int hp) const;

    KvPoolDev dev_;
    int n_pages_, n_slots_, host_pages_ = 0;
    std::vector<int> ref_, free_, len_;       // ref_: per handle; free_: free GPU pages
    std::vector<std::vector<int>> pages_;     // per slot: handles
    // handles (without the host tier a handle is its GPU page)
    std::vector<int> gpu_, host_, users_, free_handles_, free_host_;
    std::vector<long> restore_seq_;           // per handle: transfer that brings it to the GPU (0: none pending)
    std::vector<long> evict_seq_;             // per handle: copy to the host still in flight (0: none); see reap()
    long out_seq_ = 0;
    std::vector<char> resident_;
    std::vector<long> used_step_, last_use_;
    struct Pend { int gpu; Ev * ev; int handle; long seq; };   // handle >= 0: the entry ends that handle's copy to the host (seq)
    std::vector<Pend> pending_;               // GPU pages that become free when the event has completed
    std::vector<std::pair<long, Ev *>> restores_; // transfers to the GPU not yet awaited by the compute stream
    std::vector<void *> host_chunks_;
    int host_alloc_ = 0;                      // host pages backed by pinned memory so far
    void * xfer_ = nullptr;
    long step_ = 0, clock_ = 0, seq_ = 0, awaited_ = 0;
    int protect_ = -1;                        // the sequence being restored: never a victim of its own allocations
    KvTierStats ts_;
    std::vector<KvSlotStats> slot_stats_;
    long cow_ = 0;
    size_t bytes_ = 0, page_bytes_ = 0;
};

} // namespace housho::native::cuda
