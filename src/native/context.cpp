#include "housho/native/context.h"

#include <cstring>
#include <stdexcept>
#include <utility>

namespace housho::native {

PagePool::PagePool(int n_layers, int kv_width, int idx_width, int page_len)
    : n_layers_(n_layers), kv_(kv_width), idx_(idx_width), page_len_(page_len), row_(2 * kv_width + idx_width) {}

int PagePool::alloc() {
    int id;
    if (!free_.empty()) {
        id = free_.back();
        free_.pop_back();
    } else {
        id = (int) pages_.size();
        pages_.emplace_back();
        pages_[id].data.resize((size_t) n_layers_ * page_len_ * row_);
    }
    pages_[id].refs = 1;
    in_use_++;
    return id;
}

void PagePool::ref(int page) { pages_[page].refs++; }

void PagePool::unref(int page) {
    if (pages_[page].refs <= 0) throw std::logic_error("PagePool: unref of a free page");
    if (--pages_[page].refs == 0) {
        free_.push_back(page);
        in_use_--;
    }
}

void PagePool::copy_slots(int dst, int src, int n_slots) {
    for (int l = 0; l < n_layers_; ++l) memcpy(k(dst, l, 0), k(src, l, 0), sizeof(float) * (size_t) n_slots * row_);
}

Context & Context::operator=(Context && o) noexcept {
    if (this != &o) {
        release();
        pool_ = o.pool_;
        table_ = std::move(o.table_);
        n_pos_ = o.n_pos_;
        o.table_.clear();
        o.n_pos_ = 0;
    }
    return *this;
}

Context Context::fork() const {
    Context c(pool_);
    c.table_ = table_;
    c.n_pos_ = n_pos_;
    for (int p : table_) pool_->ref(p);
    return c;
}

void Context::release() {
    if (pool_)
        for (int p : table_) pool_->unref(p);
    table_.clear();
    n_pos_ = 0;
}

void Context::truncate(int n_pos) {
    if (n_pos >= n_pos_) return;
    const int P = pool_->page_len();
    const int keep = (n_pos + P - 1) / P;
    while ((int) table_.size() > keep) {
        pool_->unref(table_.back());
        table_.pop_back();
    }
    n_pos_ = n_pos;
}

void Context::append() {
    const int P = pool_->page_len();
    const int slot = n_pos_ % P;
    if (slot == 0) {
        // a partly used last page can remain after truncate to a page boundary: never here,
        // truncate drops it, so a new page is always needed at slot 0
        table_.push_back(pool_->alloc());
    } else {
        const int last = table_.back();
        if (pool_->refcount(last) > 1) {
            // someone else still reads this page: write into a private copy of the used part
            const int mine = pool_->alloc();
            pool_->copy_slots(mine, last, slot);
            pool_->unref(last);
            table_.back() = mine;
            pool_->copies_on_write++;
        }
    }
    n_pos_++;
}

int Context::n_shared_pages() const {
    int n = 0;
    for (int p : table_) n += pool_->refcount(p) > 1;
    return n;
}

} // namespace housho::native
