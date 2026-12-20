// The chunked delta rule (the formulas of k_gdn_update_chunk, in plain C++) against the token-by-token rule, on
// random data shaped like the model's: unit-norm keys and queries, gates in (0.9, 1), write strengths in (0, 1),
// state 128 x 128, runs of 1,024 tokens. CPU only; it checks the mathematics, not the CUDA kernel.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static const int Sd = 128;

static void sequential(std::vector<float> & S, const std::vector<float> & K, const std::vector<float> & Q, const std::vector<float> & V, const std::vector<float> & lg,
                       const std::vector<float> & b, int T, std::vector<float> & O) {
    const float qs = 1.0f / std::sqrt((float) Sd);
    for (int t = 0; t < T; ++t) {
        const float g = std::exp(lg[t]);
        for (int j = 0; j < Sd; ++j) {
            float sk = 0, acc = 0;
            for (int i = 0; i < Sd; ++i) sk += (S[i * Sd + j] * g) * K[t * Sd + i];
            const float dj = (V[t * Sd + j] - sk) * b[t];
            for (int i = 0; i < Sd; ++i) {
                const float v = S[i * Sd + j] * g + K[t * Sd + i] * dj;
                acc += v * Q[t * Sd + i] * qs;
                S[i * Sd + j] = v;
            }
            O[t * Sd + j] = acc;
        }
    }
}

static void chunked(std::vector<float> & S, const std::vector<float> & K, const std::vector<float> & Q, const std::vector<float> & V, const std::vector<float> & lg,
                    const std::vector<float> & b, int T, int C, std::vector<float> & O) {
    const float qs = 1.0f / std::sqrt((float) Sd);
    std::vector<float> A(C * C), P(C * C), L(C), U(C * Sd), QS(C * Sd);
    for (int t0 = 0; t0 < T; t0 += C) {
        const int n = std::min(C, T - t0);
        const float * k = &K[(size_t) t0 * Sd], * q = &Q[(size_t) t0 * Sd];
        float acc = 0;
        for (int s = 0; s < n; ++s) { acc += lg[t0 + s]; L[s] = acc; }
        for (int x = 0; x < n; ++x)
            for (int y = 0; y <= x; ++y) {
                float ak = 0, pq = 0;
                for (int i = 0; i < Sd; ++i) { ak += k[x * Sd + i] * k[y * Sd + i]; pq += q[x * Sd + i] * k[y * Sd + i]; }
                A[x * C + y] = ak; P[x * C + y] = pq;
            }
        for (int j = 0; j < Sd; ++j) {
            for (int s = 0; s < n; ++s) {
                float ks = 0, qq = 0;
                for (int i = 0; i < Sd; ++i) { ks += S[i * Sd + j] * k[s * Sd + i]; qq += S[i * Sd + j] * q[s * Sd + i]; }
                U[s * Sd + j] = ks; QS[s * Sd + j] = qq;
            }
            for (int s = 0; s < n; ++s) {
                float x = V[(size_t) (t0 + s) * Sd + j] - std::exp(L[s]) * U[s * Sd + j];
                for (int r = 0; r < s; ++r) x -= std::exp(L[s] - L[r]) * A[s * C + r] * U[r * Sd + j];   // U[r] already holds u_r
                U[s * Sd + j] = b[t0 + s] * x;
            }
            for (int t = 0; t < n; ++t) {
                float o = std::exp(L[t]) * QS[t * Sd + j];
                for (int s = 0; s <= t; ++s) o += std::exp(L[t] - L[s]) * P[t * C + s] * U[s * Sd + j];
                O[(size_t) (t0 + t) * Sd + j] = o * qs;
            }
            const float gall = std::exp(L[n - 1]);
            for (int i = 0; i < Sd; ++i) {
                float add = 0;
                for (int s = 0; s < n; ++s) add += k[s * Sd + i] * std::exp(L[n - 1] - L[s]) * U[s * Sd + j];
                S[i * Sd + j] = S[i * Sd + j] * gall + add;
            }
        }
    }
}

int main() {
    const int T = 1024;
    int bad = 0;
    for (int seed = 1; seed <= 3; ++seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0, 1);
        std::uniform_real_distribution<float> ud(0, 1);
        std::vector<float> K(T * Sd), Q(T * Sd), V(T * Sd), lg(T), b(T), S0(Sd * Sd);
        auto unit = [&](std::vector<float> & M) {
            for (int t = 0; t < T; ++t) {
                double n2 = 0;
                for (int i = 0; i < Sd; ++i) { M[t * Sd + i] = nd(rng); n2 += M[t * Sd + i] * M[t * Sd + i]; }
                for (int i = 0; i < Sd; ++i) M[t * Sd + i] /= (float) std::sqrt(n2);
            }
        };
        unit(K); unit(Q);
        for (auto & v : V) v = nd(rng);
        for (int t = 0; t < T; ++t) { lg[t] = std::log(0.9f + 0.1f * ud(rng)); b[t] = ud(rng); }
        for (auto & v : S0) v = 0.1f * nd(rng);
        std::vector<float> Sa = S0, Oa(T * Sd);
        sequential(Sa, K, Q, V, lg, b, T, Oa);
        double smax = 0, omax = 0;
        for (float v : Sa) smax = std::max(smax, (double) std::fabs(v));
        for (float v : Oa) omax = std::max(omax, (double) std::fabs(v));
        for (int C : {2, 8, 16, 32}) {
            std::vector<float> Sb = S0, Ob(T * Sd);
            chunked(Sb, K, Q, V, lg, b, T, C, Ob);
            double es = 0, eo = 0;
            for (size_t i = 0; i < Sa.size(); ++i) es = std::max(es, (double) std::fabs(Sa[i] - Sb[i]));
            for (size_t i = 0; i < Oa.size(); ++i) eo = std::max(eo, (double) std::fabs(Oa[i] - Ob[i]));
            const bool ok = es < 1e-4 * smax && eo < 1e-4 * omax;
            bad += !ok;
            std::printf("seed %d chunk %2d: state max err %.3g (max |S| %.3g), output max err %.3g (max |o| %.3g) %s\n", seed, C, es, smax, eo, omax, ok ? "ok" : "FAIL");
        }
    }
    std::printf(bad ? "FAILED\n" : "ALL OK\n");
    return bad != 0;
}
