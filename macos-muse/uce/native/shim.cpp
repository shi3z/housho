// Housho の記憶検索を Python から呼ぶための薄い口。src/memory/memory.cpp はそのままリンクし、
// AddressPredictor (Engramer) は build.sh が src/agent/agent.cpp から抜き出したものを使う。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "housho/memory.h"

namespace housho {
class AddressPredictor {           // include/housho/agent.h と同じ宣言 (agent.h は CUDA 側に依存するので写している)
public:
    void observe(const std::string & query, Addr addr);
    std::vector<std::pair<Addr, float>> predict(const std::string & query, int k) const;
    size_t keys() const;
    size_t bytes() const;
    uint64_t proposals = 0, proposals_used = 0;
private:
    mutable std::mutex mu_;
    std::map<std::string, std::map<Addr, float>> table_;
};
#include "predictor.inc"
}  // namespace housho

using namespace housho;
struct Handle { MemoryStore mem; AddressPredictor pred; explicit Handle(const char * d) : mem(d) {} };

extern "C" {
void * hm_open(const char * dir) { return new Handle(dir); }
void hm_close(void * h) { delete (Handle *) h; }
uint64_t hm_write(void * h, int kind, const char * text) { return ((Handle *) h)->mem.write((Kind) kind, 0, 0, 0, text); }
int hm_search(void * h, const char * q, int k, uint64_t * addrs, float * scores) {
    const auto hits = ((Handle *) h)->mem.search(q, k);
    for (size_t i = 0; i < hits.size(); ++i) { addrs[i] = hits[i].addr; scores[i] = hits[i].score; }
    return (int) hits.size();
}
void hm_stats(void * h, uint64_t * out) {
    const auto s = ((Handle *) h)->mem.stats();
    out[0] = s.index_terms; out[1] = s.index_postings;
}
void hm_observe(void * h, const char * q, uint64_t addr) { ((Handle *) h)->pred.observe(q, addr); }
int hm_predict(void * h, const char * q, int k, uint64_t * addrs) {
    const auto p = ((Handle *) h)->pred.predict(q, k);
    for (size_t i = 0; i < p.size(); ++i) addrs[i] = p[i].first;
    return (int) p.size();
}
}
