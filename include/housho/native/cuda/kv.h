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
#include <cstdio>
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
    // Transfer timing (measured with CUDA events on the two streams and a host clock; poll() collects what has completed).
    //   xfer_s        time the transfer stream spent in copies between GPU and pinned host memory (start to end of each
    //                 batch, taken on the transfer stream after its wait for the compute stream)
    //   stall_s       time the compute stream had to wait for a copy to the GPU that a step needed (use())
    //   host_wait_s   time the calling thread was blocked until a GPU page came free (a copy to the host still running)
    // Copies that ran while neither of the two waits was pending overlapped with computation.
    double xfer_s = 0, stall_s = 0, host_wait_s = 0;
    long xfer_batches = 0, stalls = 0, host_waits = 0;
    // Disk tier (off unless enable_disk was called): pages that left pinned host memory for a file and came back.
    long pages_to_disk = 0, pages_from_disk = 0, host_copies_dropped = 0;
    size_t bytes_to_disk = 0, bytes_from_disk = 0;
    double disk_write_s = 0, disk_read_s = 0;
    int disk_pages_in_use = 0;
};

class KvManager {
  public:
    // xfer_stream: a cudaStream_t for transfers (may be null when host_pages == 0)
    KvManager(int n_attn, int kv_width, int idx_width, int n_pages, int n_slots, int max_positions, int page_len = 64, int host_pages = 0, void * xfer_stream = nullptr);
    ~KvManager();
    // Test only: fill the whole pool now, and every page handed out by alloc() from here on, with 0xff bytes (float16 NaN).
    // A kernel that uses a row nobody has written then changes the logits. Pages that come back from the host are not touched.
    void set_poison(bool on);
    KvManager(const KvManager &) = delete;
    bool poison_ = false;
    long poisoned_pages_ = 0;
    KvManager & operator=(const KvManager &) = delete;

    // ---- Window pool (off unless set_window(w > 0); with it off nothing below changes anything) ----------------
    // For planes whose rows are read only inside a sliding window: position p reads the rows s with 0 <= p - s < w.
    // A sequence of length n (its next position is n) therefore needs rows s >= n - (w - 1) and nothing older, ever
    // again: sequences only grow (there is no truncation; see below).
    //
    // Ownership. The owners of a page are the sequence slots whose page list holds its handle: live sequences and
    // parked snapshots alike (a snapshot is a fork into a slot that is not stepped). ref_[h] counts them.
    //   * trim(slot) drops THIS slot's reference to every leading page whose 64 positions are all older than
    //     length(slot) - (w - 1). The page straddling the window boundary stays until all its positions are out.
    //   * A page is given back to the free list when its last reference is dropped, and only then. Trimming never
    //     writes into a page and never moves rows: "reuse" is the allocator handing a freed page to a later
    //     append. A page that any slot still references (a fork that has not advanced, a snapshot) is untouched.
    //   * fork(src, dst) copies the page list and the trim point: a child at the same length shares exactly the
    //     pages the parent still holds. Each side's later trims drop its own references only.
    //   * A snapshot at length n holds the pages covering [n - (w - 1), n) and nothing older: all a sequence
    //     restored from it can ever read in these planes. Forking an already-trimmed sequence is therefore valid.
    //   * Copy on write is unchanged: only the partial last page is ever written, and append() gives the writer a
    //     private copy when the page is shared. Full pages are immutable for as long as they are referenced.
    //   * Host tier: the page list of a slot holds only pages it still needs, so evict() / restore() move only
    //     those. Dropping the last reference to a page in transfer goes through the same path as release():
    //     the GPU page is parked in pending_ until the event of the transfer (or of the kernels enqueued so far)
    //     has completed, and only then joins the free list.
    //   * Truncation: a slot cannot be shortened (this class has no such operation, and after a trim it could not
    //     be offered: the rows below the trim point are gone for this slot). Going back to a shorter length is
    //     done by forking a snapshot taken at that length, which holds its own references.
    //   * Page table on the device: entries of pages a slot does not hold are -1 (set by trim() and release()), so
    //     a debug kernel can verify that a step reads held pages only (strict table; see set_strict_table).
    void set_window(int window);        // call before the first append; implies set_strict_table(true)
    int window() const { return window_; }
    // Window pool only. step_need() / step_fits() are also asked for a whole job (prompt + generation budget), far
    // more than one step appends. Between steps a slot holds at most ceil((w - 1) / page) + 1 pages; within a step it
    // adds the pages of at most `rows` positions (+ 1 for a private copy of a shared last page) before trim() gives the
    // oldest back. With rows > 0 the need of a slot is capped at that bound; without it (0, the default) a long
    // prompt is counted as if every position stayed, and prompts longer than the pool's window share never fit
    // together (found 2026-12-25: 8 fresh 33K prompts, 2 admitted, the other 6 "KV cache is full").
    void set_window_step(int rows) { window_step_ = rows > 0 ? rows : 0; }
    // Drops the slot's references to the pages wholly older than its window (see above). Call after the kernels of
    // the step that advanced the slot have been enqueued: frees are ordered behind them (stream order / events).
    void trim(int slot);
    // Entries of the device page table that the slot does not hold are kept at -1 (release() clears them).
    void set_strict_table(bool on) { strict_ = on; }
    // Test only: besides set_poison, a GPU page is filled with 0xff (float16 NaN) the moment its last reference is
    // dropped (ordered after the kernels enqueued so far). Reading a freed page then shows as NaN at once.
    void set_poison_on_free(bool on) { poison_free_ = on; }
    int first_page(int slot) const { return base_[(size_t) slot]; }                 // logical pages trimmed away
    int slot_pages(int slot) const { return (int) pages_[(size_t) slot].size(); }   // pages the slot references
    long trim_refs_dropped() const { return trim_refs_; }       // references dropped by trim()
    long trim_pages_freed() const { return trim_freed_; }       // of those, the last reference: the page became free
    // Reuse, measured: GPU pages that a trim freed and that were handed out again (to an append, a private copy or a
    // restore), and of those the ones that went to another slot than the one whose trim freed them.
    long trim_pages_reused() const { return trim_reused_; }
    long trim_pages_reused_by_other() const { return trim_reused_other_; }
    int pages_referenced() const;                               // distinct pages (handles) referenced by any slot, on any tier
    int pages_shared_total() const;                             // distinct pages referenced by two or more slots
    long refs_total() const;                                    // references of all slots (a page shared by n slots counts n times)
    int pages_free() const { return (int) free_.size(); }
    int pages_pending() const { return (int) pending_.size(); }

    const KvPoolDev & dev() const { return dev_; }
    int length(int slot) const { return len_[slot]; }
    // Makes position length(slot) writable for the slot and advances the length. The slot must have been use()d in
    // this step when the host tier is on.
    void append(int slot);
    // dst must be empty. The two slots then share every page of src.
    void fork(int src, int dst);
    void release(int slot);
    // Every page the slot shares with another sequence gets a private copy on the GPU (as the copy on write of
    // append() does for the last page). For load tests: many independent long sequences made from one evaluated
    // sequence, at the cost of a copy instead of an evaluation. Other sequences may be evicted for it.
    void privatize(int slot);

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
    //   HOST_RESIDENT -> DISK_RESIDENT  host memory was full: the page was written to the file (synchronously) and its
    //                                  host page given to another; it returns through HOST_RESIDENT (read back) only
    enum PageState : char { NO_PAGE = 0, GPU_RESIDENT, EVICTING, HOST_RESIDENT, RESTORING, DISK_RESIDENT };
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
    // restore(slot, false), but only if the free GPU pages suffice right now: never waits for a copy to the host to
    // finish and never evicts. For bringing a sequence back beside running steps.
    bool restore_if_free(int slot);
    // Third tier: a file of disk_pages pages (unlinked at once; O_DIRECT where the file system allows it). When
    // pinned host memory is full, the page that has been there longest is written to it. Throws if it cannot be opened.
    void enable_disk(const char * path, int disk_pages);
    bool disk() const { return fd_ >= 0; }
    void poll();              // collect the timings of transfers that have completed
    const KvTierStats & tier_stats() const { return ts_; }
    const KvSlotStats & slot_stats(int slot) const { return slot_stats_[(size_t) slot]; }
    int pages_reclaimable(const std::vector<int> * keep = nullptr) const;   // GPU pages that eviction of other sequences could free
    int room_for(const std::vector<int> & slots) const;   // pages a step with these sequences can allocate

    // Tests only, without the host tier, synchronous: the rows of the pages a slot holds, as stored, to a file and back
    // into an empty slot of a pool of the same shape (a long evaluation can then continue in another process). Bytes
    // are copied; nothing is computed.
    void save_slot(int slot, FILE * f) const;
    void load_slot(int slot, FILE * f);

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
    bool make_host_room(bool drained = false);   // drained: the transfer stream has just been synchronized    // host memory is full: drop a redundant host copy, or write the oldest host page to the file
    bool load_from_disk(int h);   // false: no host page can be made free   // DISK_RESIDENT -> HOST_RESIDENT (synchronous read)
    void note_host(int h);
    void free_disk_of(int h);
    int alloc();              // a handle with a GPU page
    int alloc_gpu(bool may_evict = true);
    void pend(int gpu, Ev * ev, int handle = -1, long seq = 0);
    void unref(int h);
    void set_table(int slot, int logical, int page);
    void clear_table(int slot, int first, int n);    // entries first .. first + n - 1 of the slot become -1
    void reap(bool wait);
    void * host_ptr(int hp) const;

    KvPoolDev dev_;
    int n_pages_, n_slots_, host_pages_ = 0;
    std::vector<int> ref_, free_, len_;       // ref_: per handle; free_: free GPU pages
    // per slot: handles of the logical pages base_[slot], base_[slot] + 1, ... (base_ is 0 unless the pool has a
    // window and the slot was trimmed: every walk over a slot's pages sees held pages only)
    std::vector<std::vector<int>> pages_;
    std::vector<int> base_;
    int window_ = 0;
    int window_step_ = 0;               // set_window_step: most positions one step appends to a slot before its trim (0: no cap)
    bool strict_ = false, poison_free_ = false;
    long trim_refs_ = 0, trim_freed_ = 0, trim_reused_ = 0, trim_reused_other_ = 0;
    std::vector<int> trim_mark_;              // window pool only, per GPU page: 1 + the slot whose trim freed it (0: not freed by a trim)
    int cur_slot_ = -1;                       // the slot the current allocation is for (statistics only)
    std::vector<int> minus_;                  // -1s, for clear_table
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
    // disk tier
    int fd_ = -1, disk_pages_ = 0;
    std::vector<int> disk_, free_disk_;       // per handle: page of the file (-1: none); free pages of the file
    std::vector<long> host_stamp_;            // per handle: when it got its host page (order of host_fifo_)
    std::vector<std::pair<int, long>> host_fifo_;   // handles in the order they got a host page (stale entries are skipped)
    size_t fifo_head_ = 0;
    // handles read back from the file on their way to the GPU: once there, their host page is a third copy and is
    // given up before any page is written to the file
    std::vector<std::pair<int, long>> from_disk_;
    long stamp_ = 0;
    struct Timed { void * a; void * b; int kind; };   // kind 0: a transfer batch, 1: a stall of the compute stream
    std::vector<Timed> timers_;
    void * timed_event(void * stream);
    std::vector<KvSlotStats> slot_stats_;
    long cow_ = 0;
    size_t bytes_ = 0, page_bytes_ = 0;
};

} // namespace housho::native::cuda
