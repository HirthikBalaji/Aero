#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" {

struct AeroCudaDeviceInfo {
    char name[128];
    int device_id;
    int sm_major;
    int sm_minor;
    int sm_count;
    int l2_cache_bytes;
    int async_engine_count;
    int memory_bus_width_bits;
    int clock_rate_khz;
    int memory_clock_khz;
    int unified_addressing;
    int concurrent_kernels;
    size_t free_vram_bytes;
    size_t total_vram_bytes;
    int status;
};

struct AeroCudaTelemetry {
    float h2d_ms;
    float kernel_ms;
    float d2h_ms;
    size_t free_vram_bytes;
    size_t total_vram_bytes;
    int device_id;
    int sm_major;
    int sm_minor;
    int sm_count;
    int status;
};

AeroCudaDeviceInfo aero_cuda_query_device(int device_id) {
    AeroCudaDeviceInfo info = {0};
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        info.status = -1;
        return info;
    }
    if (device_id < 0 || device_id >= count) {
        device_id = 0;
    }
    cudaSetDevice(device_id);
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        info.status = -2;
        return info;
    }
    snprintf(info.name, sizeof(info.name), "%s", prop.name);
    info.device_id = device_id;
    info.sm_major = prop.major;
    info.sm_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.l2_cache_bytes = prop.l2CacheSize;
    info.async_engine_count = prop.asyncEngineCount;
    info.memory_bus_width_bits = prop.memoryBusWidth;
    info.clock_rate_khz = prop.clockRate;
    info.memory_clock_khz = prop.memoryClockRate;
    info.unified_addressing = prop.unifiedAddressing;
    info.concurrent_kernels = prop.concurrentKernels;
    cudaMemGetInfo(&info.free_vram_bytes, &info.total_vram_bytes);
    info.status = 0;
    return info;
}

// Tiled FP32 GEMM micro-kernel for adaptive batch-size / arithmetic-intensity profiling.
__global__ void aero_tiled_gemm_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K
) {
    __shared__ float tileA[16][16];
    __shared__ float tileB[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;

    for (int t = 0; t < (K + 15) / 16; ++t) {
        int a_col = t * 16 + threadIdx.x;
        int b_row = t * 16 + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// Measures real CUDA H2D (pinned vs pageable), kernel execution, and D2H transfer timings.
AeroCudaTelemetry aero_cuda_profile_batch(int batch_tokens, int hidden_dim, int use_pinned) {
    AeroCudaTelemetry out = {0};
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        out.status = -1;
        return out;
    }
    cudaSetDevice(0);
    out.device_id = 0;
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        out.sm_major = prop.major;
        out.sm_minor = prop.minor;
        out.sm_count = prop.multiProcessorCount;
    }

    int M = batch_tokens > 0 ? batch_tokens : 1;
    int K = hidden_dim > 0 ? hidden_dim : 1024;
    int N = K;

    size_t bytes_a = (size_t)M * (size_t)K * sizeof(float);
    size_t bytes_b = (size_t)K * (size_t)N * sizeof(float);
    size_t bytes_c = (size_t)M * (size_t)N * sizeof(float);

    float *h_a = nullptr, *h_b = nullptr, *h_c = nullptr;
    if (use_pinned) {
        cudaMallocHost(&h_a, bytes_a);
        cudaMallocHost(&h_b, bytes_b);
        cudaMallocHost(&h_c, bytes_c);
    } else {
        h_a = (float*)malloc(bytes_a);
        h_b = (float*)malloc(bytes_b);
        h_c = (float*)malloc(bytes_c);
    }

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    cudaMalloc(&d_a, bytes_a);
    cudaMalloc(&d_b, bytes_b);
    cudaMalloc(&d_c, bytes_c);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t e0, e1, e2, e3;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventCreate(&e2);
    cudaEventCreate(&e3);

    cudaEventRecord(e0, stream);
    if (use_pinned) {
        cudaMemcpyAsync(d_a, h_a, bytes_a, cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_b, h_b, bytes_b, cudaMemcpyHostToDevice, stream);
    } else {
        cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice);
    }
    cudaEventRecord(e1, stream);

    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    aero_tiled_gemm_kernel<<<grid, block, 0, stream>>>(d_a, d_b, d_c, M, N, K);
    cudaEventRecord(e2, stream);

    if (use_pinned) {
        cudaMemcpyAsync(h_c, d_c, bytes_c, cudaMemcpyDeviceToHost, stream);
    } else {
        cudaMemcpy(h_c, d_c, bytes_c, cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(e3, stream);
    cudaEventSynchronize(e3);

    cudaEventElapsedTime(&out.h2d_ms, e0, e1);
    cudaEventElapsedTime(&out.kernel_ms, e1, e2);
    cudaEventElapsedTime(&out.d2h_ms, e2, e3);
    cudaMemGetInfo(&out.free_vram_bytes, &out.total_vram_bytes);
    out.status = 0;

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaEventDestroy(e2);
    cudaEventDestroy(e3);
    cudaStreamDestroy(stream);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    if (use_pinned) {
        cudaFreeHost(h_a);
        cudaFreeHost(h_b);
        cudaFreeHost(h_c);
    } else {
        free(h_a);
        free(h_b);
        free(h_c);
    }
    return out;
}

} // extern "C"
