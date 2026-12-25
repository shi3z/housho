#include "housho/native/cuda/q4k.h"
#include "housho/native/cuda/stream.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace housho::native::cuda {

namespace {

void ck(cudaError_t e, const char * what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kRows = 4;        // output rows per block of the product

// Scale a = fl32(d * sc_j) and minimum b = fl32(dmin * m_j) of sub-block j of the super-block at blk.
__device__ __forceinline__ void q4k_sub(const uint32_t * blk, int j, float & a, float & b) {
    const uint32_t h = blk[0];
    const float d = __half2float(__ushort_as_half((unsigned short) (h & 0xffff))), dmin = __half2float(__ushort_as_half((unsigned short) (h >> 16)));
    // packed bytes s[0..11] are the bytes of blk[1..3]
    auto s = [&](int i) { return (blk[1 + (i >> 2)] >> (8 * (i & 3))) & 255u; };
    uint32_t sc, m;
    if (j < 4) sc = s(j) & 63u, m = s(j + 4) & 63u;
    else sc = (s(j + 4) & 15u) | ((s(j - 4) >> 6) << 4), m = (s(j + 4) >> 4) | ((s(j) >> 6) << 4);
    a = __fmul_rn(d, (float) sc);
    b = __fmul_rn(dmin, (float) m);
}

// The 8 weights a lane owns in a super-block. lane = 8c + k: word k of the c-th run of 32 code bytes, i.e. columns
// 64c + 4k + (0..3) (sub-block 2c, low nibbles) into w[0..3] and 64c + 32 + 4k + (0..3) (sub-block 2c + 1, high
// nibbles) into w[4..7]. The arithmetic of housho/native/q4k.h: fl32(fl32(a * q) - b), never fused.
__device__ __forceinline__ void q4k_lane_weights(const uint32_t * blk, int c, int k, float * w) {
    float a0, b0, a1, b1;
    q4k_sub(blk, 2 * c, a0, b0);
    q4k_sub(blk, 2 * c + 1, a1, b1);
    const uint32_t q = blk[4 + c * 8 + k];
    for (int i = 0; i < 4; ++i) {
        w[i] = __fsub_rn(__fmul_rn(a0, (float) ((q >> (8 * i)) & 15u)), b0);
        w[4 + i] = __fsub_rn(__fmul_rn(a1, (float) ((q >> (8 * i + 4)) & 15u)), b1);
    }
}

__device__ __forceinline__ float to_f32(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_f32(float v) { return v; }

// One block: kRows output rows for NT tokens. Warp w sums the super-blocks [w * nb / S, (w + 1) * nb / S) of its
// rows (S warps); every thread keeps one float32 sum per (row, token), and thread o < kRows * NT adds the sums of
// all threads for one output in thread order.
template <typename XT, int NT> __global__ void q4k_dense(const uint8_t * W, const XT * x, int T, float * y, int rows, int cols) {
    extern __shared__ float part[]; // [thread][kRows * NT]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, split = blockDim.x >> 5;
    const int c = lane >> 3, k = lane & 7;
    const int nb = cols / 256;
    const int row0 = blockIdx.y * kRows, tok0 = blockIdx.x * NT;
    const XT * xp[NT];
    for (int n = 0; n < NT; ++n) {
        const int t = tok0 + n;
        xp[n] = x + (size_t) (t < T ? t : tok0) * cols + c * 64 + k * 4;   // slots beyond T repeat a token; not stored
    }
    float acc[kRows][NT];
    for (int r = 0; r < kRows; ++r)
        for (int n = 0; n < NT; ++n) acc[r][n] = 0.0f;
    const int b_end = (int) ((long) (warp + 1) * nb / split);
    for (int b = (int) ((long) warp * nb / split); b < b_end; ++b) {
        float w[kRows][8];
        for (int r = 0; r < kRows; ++r) q4k_lane_weights((const uint32_t *) (W + ((size_t) (row0 + r) * nb + b) * 144), c, k, w[r]);
        for (int n = 0; n < NT; ++n) {
            const XT * xs = xp[n] + (size_t) b * 256;
            float xv[8];
            for (int i = 0; i < 4; ++i) xv[i] = to_f32(xs[i]), xv[4 + i] = to_f32(xs[32 + i]);
            for (int r = 0; r < kRows; ++r) {
                float s = acc[r][n];
                for (int i = 0; i < 8; ++i) s = __fmaf_rn(w[r][i], xv[i], s);
                acc[r][n] = s;
            }
        }
    }
    float * mine = part + (size_t) threadIdx.x * (kRows * NT);
    for (int r = 0; r < kRows; ++r)
        for (int n = 0; n < NT; ++n) mine[r * NT + n] = acc[r][n];
    __syncthreads();
    const int o = threadIdx.x;
    if (o >= kRows * NT) return;
    const int n = o % NT, t = tok0 + n;
    if (t >= T) return;
    float s = part[o];
    for (int th = 1; th < (int) blockDim.x; ++th) s = __fadd_rn(s, part[(size_t) th * (kRows * NT) + o]);
    y[(size_t) t * rows + row0 + o / NT] = s;
}

// Rows decoded to float32 or float16. Thread = (row t, super-block b, lane): 8 weights.
template <typename OT> __global__ void q4k_decode(const uint8_t * src, const int32_t * ids, size_t row_bytes, long n_threads, int nb, int cols, OT * out) {
    const long idx = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_threads) return;
    const int lane = (int) (idx & 31), c = lane >> 3, k = lane & 7;
    const long sb = idx >> 5;
    const long t = sb / nb;
    const int b = (int) (sb % nb);
    const uint8_t * row = src + (size_t) (ids ? ids[t] : t) * row_bytes;
    float w[8];
    q4k_lane_weights((const uint32_t *) (row + (size_t) b * 144), c, k, w);
    OT * o = out + (size_t) t * cols + (size_t) b * 256 + c * 64 + k * 4;
    for (int i = 0; i < 4; ++i) {
        if (sizeof(OT) == 2) {
            ((__half *) o)[i] = __float2half_rn(w[i]);
            ((__half *) o)[32 + i] = __float2half_rn(w[4 + i]);
        } else {
            ((float *) o)[i] = w[i];
            ((float *) o)[32 + i] = w[4 + i];
        }
    }
}

int split_of(int cols) {
    const int nb = cols / 256;
    return nb < 4 ? nb : 4;         // warps per block; fixed by the shape (part of the summation order)
}

template <typename XT> void forward(const Q4KMat & m, const XT * x, int T, float * y) {
    if (T < 1) return;
    const int split = split_of(m.cols), threads = split * 32;
    const int nt = T == 1 ? 1 : T == 2 ? 2 : T <= 4 ? 4 : 8;
    const dim3 grid((T + nt - 1) / nt, m.rows / kRows);
    const size_t sh = (size_t) threads * kRows * nt * sizeof(float);
    if (nt == 1) q4k_dense<XT, 1><<<grid, threads, sh, hs()>>>(m.blocks, x, T, y, m.rows, m.cols);
    else if (nt == 2) q4k_dense<XT, 2><<<grid, threads, sh, hs()>>>(m.blocks, x, T, y, m.rows, m.cols);
    else if (nt == 4) q4k_dense<XT, 4><<<grid, threads, sh, hs()>>>(m.blocks, x, T, y, m.rows, m.cols);
    else q4k_dense<XT, 8><<<grid, threads, sh, hs()>>>(m.blocks, x, T, y, m.rows, m.cols);
    ck(cudaGetLastError(), "q4k_matmul launch");
}

template <typename OT> void decode(const uint8_t * src, const int32_t * ids, long T, int cols, OT * out) {
    if (T < 1) return;
    if (cols % 256) throw std::runtime_error("q4k: row length is not a multiple of 256");
    const int nb = cols / 256;
    const long n = T * nb * 32;
    q4k_decode<OT><<<(unsigned) ((n + 255) / 256), 256, 0, hs()>>>(src, ids, (size_t) nb * 144, n, nb, cols, out);
    ck(cudaGetLastError(), "q4k_decode launch");
}

} // namespace

Q4KMat q4k_upload(const GTensor & t) {
    if (t.type != GType::Q4_K) throw std::runtime_error(t.name + ": not Q4_K");
    Q4KMat m;
    m.cols = (int) t.dim(0);
    m.rows = (int) t.dim(1);
    if (t.dims.size() != 2 || m.cols % 256 || m.rows % kRows) throw std::runtime_error(t.name + ": shape not [multiple of 256, multiple of 4]");
    m.bytes = (size_t) m.rows * m.row_bytes();
    if (m.bytes != t.nbytes) throw std::runtime_error(t.name + ": byte size does not match the shape");
    ck(cudaMalloc(&m.blocks, m.bytes), "cudaMalloc");
    ck(cudaMemcpy(m.blocks, t.data, m.bytes, cudaMemcpyHostToDevice), ("upload " + t.name).c_str());
    return m;
}

void q4k_free(Q4KMat & m) {
    if (m.blocks) cudaFree(m.blocks);
    if (m.tiles) cudaFree(m.tiles);
    m = Q4KMat();
}

void q4k_matmul(const Q4KMat & m, const void * d_xh, int T, float * d_y) { forward(m, (const __half *) d_xh, T, d_y); }
void q4k_matmul_f32(const Q4KMat & m, const float * d_x, int T, float * d_y) { forward(m, d_x, T, d_y); }
void q4k_embed(const Q4KMat & m, const int32_t * d_ids, int T, float * d_out) { decode(m.blocks, d_ids, T, m.cols, d_out); }
void q4k_decode_rows(const uint8_t * d_raw, int T, int cols, float * d_out) { decode(d_raw, (const int32_t *) nullptr, T, cols, d_out); }
void q4k_expand_fp16(const Q4KMat & m, void * d_out_h) { decode(m.blocks, (const int32_t *) nullptr, m.rows, m.cols, (__half *) d_out_h); }

} // namespace housho::native::cuda
