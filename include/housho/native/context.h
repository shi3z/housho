// Context memory of the native engine: physical pages shared between sequences.
//
// Per position, every attention layer stores a key row, a value row and a raw indexer key.
// Rows live in fixed-size physical pages owned by a pool and counted by reference. A
// sequence addresses them through its own page table (logical position -> physical page),
// so the logical context of a sequence and the memory it occupies are separate things:
//
//   fork     copies the page table and adds a reference per page: no row is copied
//   append   writes into the last page; if that page is shared and partly filled, the
//            filled part is first copied into a private page (copy on write)
//   release  drops the references; a page returns to the pool when the last one goes
//
// Full pages are immutable, therefore safe to share for as long as anyone refers to them.
// Recurrent state (delta-net state, convolution windows, PLE history) is NOT stored here:
// it is not addressable by position, cannot be shared after sequences diverge and is
// copied by value on fork (see QwenState).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace housho::native {

class PagePool {
  public:
    // n_layers attention layers; per position kv_width floats for K, the same for V and
    // idx_width floats for the indexer key, in each layer
    PagePool(int n_layers, int kv_width, int idx_width, int page_len = 64);

    int page_len() const { return page_len_; }
    int alloc();              // new page with one reference
    void ref(int page);
    void unref(int page);
    int refcount(int page) const { return pages_[page].refs; }

    float * k(int page, int layer, int slot) { return pages_[page].data.data() + ((size_t) layer * page_len_ + slot) * row_ + 0; }
    float * v(int page, int layer, int slot) { return k(page, layer, slot) + kv_; }
    float * idx(int page, int layer, int slot) { return k(page, layer, slot) + 2 * kv_; }
    void copy_slots(int dst, int src, int n_slots);

    size_t page_bytes() const { return (size_t) n_layers_ * page_len_ * row_ * sizeof(float); }
    int pages_in_use() const { return in_use_; }
    int pages_allocated() const { return (int) pages_.size(); }
    long copies_on_write = 0; // pages copied because a shared page was appended to

  private:
    struct Page {
        int refs = 0;
        std::vector<float> data;
    };
    int n_layers_, kv_, idx_, page_len_, row_;
    std::vector<Page> pages_;
    std::vector<int> free_;
    int in_use_ = 0;
};

// The page table of one sequence.
class Context {
  public:
    Context() = default;
    explicit Context(PagePool * pool) : pool_(pool) {}
    Context(const Context &) = delete;
    Context & operator=(const Context &) = delete;
    Context(Context && o) noexcept { *this = std::move(o); }
    Context & operator=(Context && o) noexcept;
    ~Context() { release(); }

    Context fork() const;     // shares every page with this context
    void release();
    void truncate(int n_pos); // forget positions >= n_pos

    int size() const { return n_pos_; }
    // Makes position size() writable (allocating or copying a page if needed) and counts it.
    void append();

    float * k(int layer, int pos) const { return pool_->k(table_[pos / pool_->page_len()], layer, pos % pool_->page_len()); }
    float * v(int layer, int pos) const { return pool_->v(table_[pos / pool_->page_len()], layer, pos % pool_->page_len()); }
    float * idx(int layer, int pos) const { return pool_->idx(table_[pos / pool_->page_len()], layer, pos % pool_->page_len()); }

    int n_pages() const { return (int) table_.size(); }
    int n_shared_pages() const;  // pages some other context refers to as well
    const std::vector<int> & table() const { return table_; }
    PagePool * pool() const { return pool_; }

  private:
    PagePool * pool_ = nullptr;
    std::vector<int> table_;
    int n_pos_ = 0;
};

} // namespace housho::native
