#ifndef MEMORY_CUH
#define MEMORY_CUH

#include <cuda_runtime.h>
#include <utility>

#include "constants.cuh"
#include "utilities/cudaUtilities.cuh"
#include "utilities/indexing.cuh"

// =======================================================
// Device moments
// =======================================================

struct MomentsDevice
{
    real_t *__restrict__ m = nullptr;
};

// =======================================================
// Main device structure
// =======================================================

struct LbmDevice
{
    MomentsDevice A; // current state
    MomentsDevice B; // next state
};

// =======================================================
// Host buffers for output
// =======================================================

struct LbmHost
{
    real_t *rho = nullptr;

    real_t *ux = nullptr;
    real_t *uy = nullptr;
    real_t *uz = nullptr;
};

// =======================================================
// Internal allocation helpers
// =======================================================

inline void allocate_device(MomentsDevice &d)
{
    real_t *m = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&m), bytesMoments));
    d.m = m;
}

inline void zero_device(const MomentsDevice &d)
{
    CUDA_CHECK(cudaMemset(d.m, 0, bytesMoments));
}

inline void free_device(MomentsDevice &d)
{
    if (d.m)
        CUDA_CHECK(cudaFree(d.m));

    d = MomentsDevice{};
}

// =======================================================
// Host allocation
// =======================================================

inline LbmHost allocate_host_memory()
{
    LbmHost h{};

    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&h.rho), bytesCell));

    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&h.ux), bytesCell));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&h.uy), bytesCell));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&h.uz), bytesCell));

    return h;
}

// =======================================================
// Device allocation
// =======================================================

inline LbmDevice allocate_device_memory()
{
    LbmDevice d{};

    allocate_device(d.A);
    allocate_device(d.B);

    zero_device(d.A);
    zero_device(d.B);

    return d;
}

// =======================================================
// Free memory
// =======================================================

inline void free_host_memory(LbmHost &h)
{
    if (h.rho)
        CUDA_CHECK(cudaFreeHost(h.rho));

    if (h.ux)
        CUDA_CHECK(cudaFreeHost(h.ux));
    if (h.uy)
        CUDA_CHECK(cudaFreeHost(h.uy));
    if (h.uz)
        CUDA_CHECK(cudaFreeHost(h.uz));

    h = LbmHost{};
}

inline void free_device_memory(LbmDevice &d)
{
    free_device(d.A);
    free_device(d.B);

    d = LbmDevice{};
}

// =======================================================
// Swap moments
// =======================================================

inline void swap_moments(MomentsDevice &A, MomentsDevice &B) noexcept
{
    std::swap(A, B);
}

// =======================================================
// Copy device to host for output
// =======================================================

inline void copy_out_D2H(LbmHost &h, const MomentsDevice &d)
{
    CUDA_CHECK(cudaMemcpy(
        h.rho,
        d.m + midx(0, RHO),
        bytesCell,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h.ux,
        d.m + midx(0, UX),
        bytesCell,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h.uy,
        d.m + midx(0, UY),
        bytesCell,
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(
        h.uz,
        d.m + midx(0, UZ),
        bytesCell,
        cudaMemcpyDeviceToHost));
}

#endif
