// Precision study: what the A100's TF32 Tensor-Core product keeps of its float32 inputs.
// Every element of A is a, every element of B is 1: c = 8 * convert(a). a = 1 + 2^-k, k = 1 .. 23, and the two
// halfway cases around the last kept bit (rounding or truncation). The same for float16 inputs (m16n8k16, c = 16 * half(a)).
//   nvcc -O2 -arch=sm_80 -o tf32_probe tf32_probe.cu && ./tf32_probe
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

__global__ void probe(const float * a, float * out_tf32, float * out_f16, int n) {
    for (int i = 0; i < n; ++i) {
        uint32_t ab, one;
        float av = a[i], ov = 1.0f;
        memcpy(&ab, &av, 4), memcpy(&one, &ov, 4);
        float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(ab), "r"(ab), "r"(ab), "r"(ab), "r"(one), "r"(one));
        if (threadIdx.x == 0) out_tf32[i] = c0 / 8.0f;
        const __half h = __float2half_rn(av), ho = __float2half_rn(1.0f);
        const uint32_t hp = (uint32_t) __half_as_ushort(h) * 0x10001u, op = (uint32_t) __half_as_ushort(ho) * 0x10001u;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(hp), "r"(hp), "r"(hp), "r"(hp), "r"(op), "r"(op));
        if (threadIdx.x == 0) out_f16[i] = d0 / 16.0f;
    }
}

int main() {
    const int n = 23 + 4;
    float h[n];
    for (int k = 1; k <= 23; ++k) h[k - 1] = 1.0f + ldexpf(1.0f, -k);
    h[23] = 1.0f + ldexpf(1.0f, -11);                           // half of the last float16 / 10-bit place
    h[24] = 1.0f + ldexpf(3.0f, -11);                           // 1.5 last places: nearest-even goes up to 2 places
    h[25] = 1.0f + ldexpf(1.0f, -10) - ldexpf(1.0f, -23);       // just below one last place
    h[26] = 1.0f + ldexpf(1.0f, -11) + ldexpf(1.0f, -23);       // just above half a last place
    float * a, * o1, * o2;
    cudaMalloc(&a, n * 4), cudaMalloc(&o1, n * 4), cudaMalloc(&o2, n * 4);
    cudaMemcpy(a, h, n * 4, cudaMemcpyHostToDevice);
    probe<<<1, 32>>>(a, o1, o2, n);
    float r1[n], r2[n];
    cudaMemcpy(r1, o1, n * 4, cudaMemcpyDeviceToHost), cudaMemcpy(r2, o2, n * 4, cudaMemcpyDeviceToHost);
    if (cudaGetLastError() != cudaSuccess) { printf("CUDA error\n"); return 1; }
    int last_tf = 0, last_h = 0;
    for (int k = 1; k <= 23; ++k) {
        if (r1[k - 1] == h[k - 1]) last_tf = k;
        if (r2[k - 1] == h[k - 1]) last_h = k;
    }
    printf("TF32_PROBE: 1 + 2^-k survives the product for k <= %d with tf32 inputs, k <= %d with float16 inputs\n", last_tf, last_h);
    const char * what[4] = {"1 + 2^-11 (half a last place)", "1 + 3 * 2^-11", "1 + 2^-10 - 2^-23", "1 + 2^-11 + 2^-23"};
    for (int i = 0; i < 4; ++i) printf("  %-32s input %.9g -> tf32 %.9g (%+.3g last places), float16 %.9g (%+.3g)\n", what[i], h[23 + i], r1[23 + i], (r1[23 + i] - h[23 + i]) * 1024, r2[23 + i], (r2[23 + i] - h[23 + i]) * 1024);
    return 0;
}
