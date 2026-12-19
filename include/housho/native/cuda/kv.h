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

class KvManager {
  public:
    KvManager(int n_attn, int kv_width, int idx_width, int n_pages, int n_slots, int max_positions, int page_len = 64);
    ~KvManager();
    KvManager(const KvManager &) = delete;
    KvManager & operator=(const KvManager &) = delete;

    const KvPoolDev & dev() const { return dev_; }
    int length(int slot) const { return len_[slot]; }
    // Makes position length(slot) writable for the slot and advances the length.
    void append(int slot);
    // dst must be empty. The two slots then share every page of src.
    void fork(int src, int dst);
    void release(int slot);

    int pages_in_use() const { return n_pages_ - (int) free_.size(); }
    int pages_total() const { return n_pages_; }
    int pages_shared(int slot) const;
    long copies_on_write() const { return cow_; }
    size_t bytes() const { return bytes_; }
    size_t page_bytes() const { return page_bytes_; }

  private:
    int alloc();
    void unref(int page);
    void set_table(int slot, int logical, int page);

    KvPoolDev dev_;
    int n_pages_, n_slots_;
    std::vector<int> ref_, free_, len_;
    std::vector<std::vector<int>> pages_;
    long cow_ = 0;
    size_t bytes_ = 0, page_bytes_ = 0;
};

} // namespace housho::native::cuda
