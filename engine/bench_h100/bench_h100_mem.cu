// bench_h100/bench_h100_mem.cu - Measure H100 HBM3, Split-L2 Persistence, and Host<->GPU DMA
// (cudaMallocHost vs malloc+cudaHostRegister vs 2MiB HugePages+cudaHostRegister vs far_pull).
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA err %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    std::exit(1); } } while (0)

__global__ void far_pull_u4(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n16) {
    const size_t step = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * step < n16; i += 4 * step) {
        uint4 a = src[i];
        uint4 b = src[i + step];
        uint4 c = src[i + 2 * step];
        uint4 d = src[i + 3 * step];
        dst[i] = a; dst[i + step] = b; dst[i + 2 * step] = c; dst[i + 3 * step] = d;
    }
    for (; i < n16; i += step) dst[i] = src[i];
}

// Kernel reading hot buffer (persisting in L2) + streaming cold buffer (evict_first vs normal)
template<bool EVICT_COLD>
__global__ void l2_mix_kernel(const float4* __restrict__ hot, size_t hot_n4,
                              const float4* __restrict__ cold, size_t cold_n4,
                              float* __restrict__ out) {
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (size_t i = tid; i < cold_n4; i += stride) {
        float4 c;
        if constexpr (EVICT_COLD) {
            uint4 u = __ldcs(reinterpret_cast<const uint4*>(cold + i));
            c = *reinterpret_cast<float4*>(&u);
        } else {
            c = cold[i];
        }
        float4 h = hot[i & (hot_n4 - 1)];
        acc += c.x * h.x + c.y * h.y + c.z * h.z + c.w * h.w;
    }
    if (tid < 256) out[tid] = acc;
}

double bench_h2d_dma(const void* h, void* d, size_t bytes, cudaStream_t s, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i)
        CK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return (double(bytes) * iters) / (ms * 1e6); // GB/s
}

double bench_far_pull(const void* h, void* d, size_t bytes, int blocks, cudaStream_t s, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    far_pull_u4<<<blocks, 256, 0, s>>>((const uint4*) h, (uint4*) d, bytes / 16);
    CK(cudaStreamSynchronize(s));
    CK(cudaEventRecord(a, s));
    for (int i = 0; i < iters; ++i)
        far_pull_u4<<<blocks, 256, 0, s>>>((const uint4*) h, (uint4*) d, bytes / 16);
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return (double(bytes) * iters) / (ms * 1e6); // GB/s
}

int main() {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("Device: %s | SMs=%d | L2=%.1f MiB | PersistingL2Max=%.1f MiB\n",
                p.name, p.multiProcessorCount, p.l2CacheSize / 1048576.0,
                p.persistingL2CacheMaxSize / 1048576.0);

    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    const size_t max_bytes = size_t(512) << 20; // 512 MiB
    void* d_buf = nullptr;
    CK(cudaMalloc(&d_buf, max_bytes));

    // 1. cudaMallocHost
    void* h_pinned = nullptr;
    CK(cudaMallocHost(&h_pinned, max_bytes));
    std::memset(h_pinned, 0x5a, max_bytes);

    // 2. mmap 4KB + cudaHostRegister
    void* h_reg4k = mmap(nullptr, max_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    std::memset(h_reg4k, 0x5a, max_bytes);
    CK(cudaHostRegister(h_reg4k, max_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped));

    // 3. mmap + MADV_HUGEPAGE (2 MiB THP) + cudaHostRegister
    void* h_thp = mmap(nullptr, max_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(h_thp, max_bytes, MADV_HUGEPAGE);
    std::memset(h_thp, 0x5a, max_bytes);
    CK(cudaHostRegister(h_thp, max_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped));

    std::printf("\n=== H2D PCIe Bandwidth (GB/s) ===\n");
    const size_t sizes[] = {size_t(15) << 20, size_t(64) << 20, size_t(256) << 20, size_t(512) << 20};
    for (size_t sz : sizes) {
        int it = sz >= (256u << 20) ? 5 : 15;
        double bw_pin = bench_h2d_dma(h_pinned, d_buf, sz, s, it);
        double bw_4k  = bench_h2d_dma(h_reg4k, d_buf, sz, s, it);
        double bw_thp = bench_h2d_dma(h_thp, d_buf, sz, s, it);
        double fp_32  = bench_far_pull(h_thp, d_buf, sz, 32, s, it);
        double fp_132 = bench_far_pull(h_thp, d_buf, sz, 132, s, it);
        std::printf("Size %4zu MiB | DMA cudaMallocHost: %5.2f | DMA reg4K: %5.2f | DMA THP2M: %5.2f | far_pull(32): %5.2f | far_pull(132): %5.2f GB/s\n",
                    sz >> 20, bw_pin, bw_4k, bw_thp, fp_32, fp_132);
    }

    // 4. H100 Split-L2 Persistence + __ldcs evict-first test
    std::printf("\n=== H100 Split-L2 Persistence + __ldcs Evict-First ===\n");
    const size_t hot_bytes = size_t(16) << 20;   // 16 MiB hot activations/KV (power of 2)
    const size_t cold_bytes = size_t(256) << 20; // 256 MiB streaming weights
    float4 *d_hot = nullptr, *d_cold = nullptr;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_hot, hot_bytes));
    CK(cudaMalloc(&d_cold, cold_bytes));
    CK(cudaMalloc(&d_out, 1024));
    CK(cudaMemset(d_hot, 1, hot_bytes));
    CK(cudaMemset(d_cold, 1, cold_bytes));

    auto run_l2 = [&](bool persist, bool evict_cold, const char* label) {
        if (persist) {
            CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size_t(24) << 20));
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr = d_hot;
            attr.accessPolicyWindow.num_bytes = hot_bytes;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            CK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
        } else {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.num_bytes = 0;
            CK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
            CK(cudaCtxResetPersistingL2Cache());
        }
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int i = 0; i < 3; ++i) {
            if (evict_cold) l2_mix_kernel<true><<<264, 256, 0, s>>>(d_hot, hot_bytes / 16, d_cold, cold_bytes / 16, d_out);
            else            l2_mix_kernel<false><<<264, 256, 0, s>>>(d_hot, hot_bytes / 16, d_cold, cold_bytes / 16, d_out);
        }
        CK(cudaStreamSynchronize(s));
        CK(cudaEventRecord(a, s));
        const int it = 20;
        for (int i = 0; i < it; ++i) {
            if (evict_cold) l2_mix_kernel<true><<<264, 256, 0, s>>>(d_hot, hot_bytes / 16, d_cold, cold_bytes / 16, d_out);
            else            l2_mix_kernel<false><<<264, 256, 0, s>>>(d_hot, hot_bytes / 16, d_cold, cold_bytes / 16, d_out);
        }
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        double bw = (double(cold_bytes) * it) / (ms * 1e6);
        std::printf("%-38s: %6.3f ms/iter | effective cold BW = %7.1f GB/s\n", label, ms / it, bw);
        CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    };

    run_l2(false, false, "Baseline (no L2 persist, normal ld)");
    run_l2(false, true,  "__ldcs evict-first only");
    run_l2(true,  false, "L2 Persisting Window (16MiB) only");
    run_l2(true,  true,  "L2 Persisting Window + __ldcs");

    CK(cudaHostUnregister(h_reg4k)); munmap(h_reg4k, max_bytes);
    CK(cudaHostUnregister(h_thp)); munmap(h_thp, max_bytes);
    CK(cudaFreeHost(h_pinned));
    CK(cudaFree(d_buf)); CK(cudaFree(d_hot)); CK(cudaFree(d_cold)); CK(cudaFree(d_out));
    CK(cudaStreamDestroy(s));
    return 0;
}
