// VCM3, first step: recurrent-state blocks of N logical agents on S physical GPU slots. Only the state: is it exact after
// any number of swaps, and what does a swap cost. No model is loaded and no KV page is involved (their costs are measured
// by native_kv_tier_check and bench_vcm_matrix and are reported apart).
//   vcm3_state_swap [--slots 32] [--agents 64] [--swaps 2000] [--state-mib 54.0] [--conv-mib 4.6] [--host-agents N] [--disk path] [--seed 1]
// Every agent has a block of state-mib + conv-mib (the engine's two arrays of one buffer). A resident agent's block is on
// the GPU; the others are in pinned host memory, or, beyond --host-agents, in a file (written with fdatasync, read back
// with O_DIRECT so that the page cache does not answer for the SSD). Each swap: an agent that is not resident is
// chosen (uniform), the least recently used slot's agent leaves (GPU -> host, own stream, CUDA event), and only when that
// copy has completed is the slot given to the incoming agent (host -> GPU). While resident an agent's state is changed
// by a kernel (one word per 4 KiB, by a value that depends on the agent and its step count), so a stale or mixed-up
// block cannot pass. At the end every block is compared byte by byte with what the agent's history implies.
// Times: GPU->host, host->GPU, file write (with sync), file read, per swap; bytes per second of each, separately.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x)                                                        \
    do {                                                             \
        cudaError_t e_ = (x);                                        \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); \
            exit(1);                                                 \
        }                                                            \
    } while (0)

__global__ void k_touch(uint32_t * s, size_t words, uint32_t add) {
    const size_t i = ((size_t) blockIdx.x * blockDim.x + threadIdx.x) * 1024;      // one word per 4 KiB
    if (i < words) s[i] += add;
}
static uint32_t word0(uint32_t agent, size_t i) { return (uint32_t) (i * 2654435761u) ^ (agent * 0x9e3779b9u + 12345u); }
static uint32_t add_of(uint32_t agent, uint32_t step) { return agent * 7919u + step * 104729u + 1u; }
static double pct(std::vector<double> v, double p) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t) (p * v.size()))]; }

int main(int argc, char ** argv) {
    int S = 32, N = 64, swaps = 2000, seed = 1, host_agents = -1;
    double state_mib = 54.0, conv_mib = 4.6;
    std::string disk;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--slots") S = atoi(argv[i + 1]);
        else if (k == "--agents") N = atoi(argv[i + 1]);
        else if (k == "--swaps") swaps = atoi(argv[i + 1]);
        else if (k == "--state-mib") state_mib = atof(argv[i + 1]);
        else if (k == "--conv-mib") conv_mib = atof(argv[i + 1]);
        else if (k == "--host-agents") host_agents = atoi(argv[i + 1]);
        else if (k == "--disk") disk = argv[i + 1];
        else if (k == "--seed") seed = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (host_agents < 0 || disk.empty()) host_agents = N;
    const size_t bytes = (((size_t) ((state_mib + conv_mib) * 1048576.0)) + 4095) / 4096 * 4096, words = bytes / 4;
    printf("VCM3STATE slots %d agents %d block_mib %.1f gpu_state_gib %.2f host_pinned_gib %.2f on_file_agents %d\n", S, N, bytes / 1048576.0, S * bytes / 1073741824.0,
           std::min(N, host_agents) * bytes / 1073741824.0, std::max(0, N - host_agents));
    // where an agent's block is: >= 0 slot, -1 host, -2 file
    std::vector<int> where(N, -1), slot_agent(S, -1);
    std::vector<uint32_t> steps(N, 0);
    std::vector<std::vector<uint32_t>> hist(N);          // the adds applied while resident, in order
    std::vector<char *> host(N, nullptr);
    char * d_state, * bounce;
    CK(cudaMalloc(&d_state, (size_t) S * bytes));
    CK(cudaMallocHost(&bounce, bytes));
    int fd = -1, fdd = -1;
    if (!disk.empty()) {
        fd = open(disk.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        fdd = open(disk.c_str(), O_RDONLY | O_DIRECT);
        if (fd < 0 || fdd < 0) { perror("open"); return 1; }
    }
    double t_wr = 0, t_rd = 0; size_t b_wr = 0, b_rd = 0; int n_wr = 0, n_rd = 0;
    auto to_file = [&](int a, const char * src) { const double t0 = now(); if (pwrite(fd, src, bytes, (off_t) a * bytes) != (ssize_t) bytes) { perror("pwrite"); exit(1); } fdatasync(fd); t_wr += now() - t0; b_wr += bytes; n_wr++; };
    auto from_file = [&](int a, char * dst) { const double t0 = now(); if (pread(fdd, dst, bytes, (off_t) a * bytes) != (ssize_t) bytes) { perror("pread"); exit(1); } t_rd += now() - t0; b_rd += bytes; n_rd++; };
    for (int a = 0; a < N; ++a) {
        const bool on_host = a < host_agents;
        char * p = bounce;
        if (on_host) { CK(cudaMallocHost(&host[a], bytes)); p = host[a]; }
        uint32_t * w = (uint32_t *) p;
        for (size_t i = 0; i < words; ++i) w[i] = word0(a, i);
        if (!on_host) { to_file(a, bounce); where[a] = -2; }
    }
    t_wr = 0; b_wr = 0; n_wr = 0;                       // the initial fill is not a swap
    cudaStream_t s_out, s_in;
    CK(cudaStreamCreate(&s_out));
    CK(cudaStreamCreate(&s_in));
    cudaEvent_t left;
    CK(cudaEventCreate(&left));
    std::mt19937 rng(seed);
    std::vector<long> last_use(S, 0);
    long clock = 0;
    std::vector<double> ms_out, ms_in, ms_swap;
    size_t b_out = 0, b_in = 0;
    double t_out = 0, t_in = 0;
    auto touch = [&](int slot, int a) {
        const uint32_t add = add_of(a, steps[a]++);
        hist[a].push_back(add);
        k_touch<<<(unsigned) ((words / 1024 + 255) / 256 + 1), 256, 0, s_in>>>((uint32_t *) (d_state + (size_t) slot * bytes), words, add);
    };
    const double T0 = now();
    for (int n = 0; n < swaps; ++n) {
        std::vector<int> out;
        for (int a = 0; a < N; ++a) if (where[a] < 0) out.push_back(a);
        if (out.empty()) break;
        const int a = out[rng() % out.size()];
        int slot = -1;
        for (int s = 0; s < S; ++s) if (slot_agent[s] < 0) { slot = s; break; }
        const double ts = now();
        if (slot < 0) {
            slot = (int) (std::min_element(last_use.begin(), last_use.end()) - last_use.begin());
            const int v = slot_agent[slot];
            const bool v_host = host[v] != nullptr;
            const double t0 = now();
            CK(cudaStreamSynchronize(s_in));             // the leaving agent's last update is part of what leaves
            CK(cudaMemcpyAsync(v_host ? host[v] : bounce, d_state + (size_t) slot * bytes, bytes, cudaMemcpyDeviceToHost, s_out));
            CK(cudaEventRecord(left, s_out));
            CK(cudaEventSynchronize(left));              // the slot is not given away before its content has left
            const double dt = now() - t0;
            ms_out.push_back(dt * 1e3); t_out += dt; b_out += bytes;
            if (!v_host) { to_file(v, bounce); where[v] = -2; } else where[v] = -1;
        }
        const char * src = host[a];
        if (!src) { from_file(a, bounce); src = bounce; }
        const double t1 = now();
        CK(cudaMemcpyAsync(d_state + (size_t) slot * bytes, src, bytes, cudaMemcpyHostToDevice, s_in));
        CK(cudaStreamSynchronize(s_in));
        const double dt = now() - t1;
        ms_in.push_back(dt * 1e3); t_in += dt; b_in += bytes;
        slot_agent[slot] = a; where[a] = slot; last_use[slot] = ++clock;
        ms_swap.push_back((now() - ts) * 1e3);
        touch(slot, a);
        // some residents are used again (their slots become recent, their state changes)
        for (int k = 0; k < 3; ++k) { const int s2 = rng() % S; if (slot_agent[s2] >= 0) { touch(s2, slot_agent[s2]); last_use[s2] = ++clock; } }
    }
    CK(cudaStreamSynchronize(s_in));
    const double wall = now() - T0;
    // verification: every block, wherever it is, against its history
    size_t bad_agents = 0, bad_words = 0;
    for (int a = 0; a < N; ++a) {
        const char * p = host[a];
        if (where[a] >= 0) { CK(cudaMemcpy(bounce, d_state + (size_t) where[a] * bytes, bytes, cudaMemcpyDeviceToHost)); p = bounce; }
        else if (where[a] == -2) { from_file(a, bounce); p = bounce; }
        const uint32_t * w = (const uint32_t *) p;
        uint32_t sum = 0;
        for (uint32_t x : hist[a]) sum += x;
        size_t bw = 0;
        for (size_t i = 0; i < words; ++i) bw += w[i] != word0(a, i) + (i % 1024 == 0 ? sum : 0u);
        bad_words += bw; bad_agents += bw != 0;
    }
    const double G = 1073741824.0;
    printf("VCM3STATE_RESULT slots %d agents %d swaps %zu wall_s %.2f agents_wrong %zu words_wrong %zu values_checked %zu | gpu_to_host ms p50 %.2f p95 %.2f gib_s %.2f | host_to_gpu ms p50 %.2f p95 %.2f gib_s %.2f | "
           "swap ms p50 %.2f p95 %.2f max %.2f | file_write n %d gib_s %.2f ms_mean %.1f | file_read n %d gib_s %.2f ms_mean %.1f | gib_moved_pcie %.1f\n",
           S, N, ms_swap.size(), wall, bad_agents, bad_words, (size_t) N * words, pct(ms_out, .5), pct(ms_out, .95), t_out > 0 ? b_out / G / t_out : 0, pct(ms_in, .5), pct(ms_in, .95), t_in > 0 ? b_in / G / t_in : 0,
           pct(ms_swap, .5), pct(ms_swap, .95), ms_swap.empty() ? 0 : *std::max_element(ms_swap.begin(), ms_swap.end()), n_wr, t_wr > 0 ? b_wr / G / t_wr : 0, n_wr ? t_wr / n_wr * 1e3 : 0, n_rd,
           t_rd > 0 ? b_rd / G / t_rd : 0, n_rd ? t_rd / n_rd * 1e3 : 0, (b_out + b_in) / G);
    if (fd >= 0) { close(fd); close(fdd); unlink(disk.c_str()); }
    printf(bad_agents ? "FAILED\n" : "ALL EXACT\n");
    return bad_agents ? 1 : 0;
}
