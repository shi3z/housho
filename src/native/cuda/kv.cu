#include "housho/native/cuda/kv.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {
void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
} // namespace

KvManager::KvManager(int n_attn, int kv_width, int idx_width, int n_pages, int n_slots, int max_positions, int page_len) : n_pages_(n_pages), n_slots_(n_slots) {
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
    ref_.assign(n_pages, 0);
    for (int p = n_pages - 1; p >= 0; --p) free_.push_back(p);
    len_.assign(n_slots, 0);
    pages_.resize(n_slots);
}

KvManager::~KvManager() {
    cudaFree(dev_.k), cudaFree(dev_.v), cudaFree(dev_.idx), cudaFree(dev_.table);
}

int KvManager::alloc() {
    if (free_.empty()) throw std::runtime_error("kv pool: out of pages");
    const int p = free_.back();
    free_.pop_back();
    ref_[p] = 1;
    return p;
}

void KvManager::unref(int page) {
    if (--ref_[page] == 0) free_.push_back(page);
}

void KvManager::set_table(int slot, int logical, int page) {
    // An asynchronous copy on the same stream as the kernels: ordered after every launch
    // made so far and before every later one.
    ck(cudaMemcpyAsync(dev_.table + (size_t) slot * dev_.max_pages_per_seq + logical, &page, sizeof(int), cudaMemcpyHostToDevice, 0), "page table");
}

void KvManager::append(int slot) {
    const int pos = len_[slot], lp = pos / dev_.page_len, row = pos % dev_.page_len;
    if (lp >= dev_.max_pages_per_seq) throw std::runtime_error("kv pool: sequence longer than the page table");
    auto & pg = pages_[slot];
    if (row == 0) {
        const int p = alloc();
        pg.push_back(p);
        set_table(slot, lp, p);
    } else if (ref_[pg[lp]] > 1) {
        // copy on write: the rows written so far move to a private page first
        const int from = pg[lp], to = alloc();
        const size_t kvp = (size_t) dev_.n_attn * dev_.page_len * dev_.kv_width * 2, ip = (size_t) dev_.n_attn * dev_.page_len * dev_.idx_width * 2;
        // whole page: rows beyond `row` are unwritten in both and never read before being written
        ck(cudaMemcpyAsync((char *) dev_.k + to * kvp, (char *) dev_.k + from * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "cow");
        ck(cudaMemcpyAsync((char *) dev_.v + to * kvp, (char *) dev_.v + from * kvp, kvp, cudaMemcpyDeviceToDevice, 0), "cow");
        ck(cudaMemcpyAsync((char *) dev_.idx + to * ip, (char *) dev_.idx + from * ip, ip, cudaMemcpyDeviceToDevice, 0), "cow");
        unref(from);
        pg[lp] = to;
        set_table(slot, lp, to);
        ++cow_;
    }
    len_[slot] = pos + 1;
}

void KvManager::fork(int src, int dst) {
    if (len_[dst] != 0 || !pages_[dst].empty()) throw std::logic_error("kv fork: destination slot is in use");
    pages_[dst] = pages_[src];
    len_[dst] = len_[src];
    for (size_t i = 0; i < pages_[dst].size(); ++i) {
        ++ref_[pages_[dst][i]];
        set_table(dst, (int) i, pages_[dst][i]);
    }
}

void KvManager::release(int slot) {
    for (int p : pages_[slot]) unref(p);
    pages_[slot].clear();
    len_[slot] = 0;
}

int KvManager::pages_shared(int slot) const {
    int n = 0;
    for (int p : pages_[slot]) n += ref_[p] > 1;
    return n;
}

} // namespace housho::native::cuda
