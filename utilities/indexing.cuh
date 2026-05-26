#ifndef INDEXING_CUH
#define INDEXING_CUH

#include <cstddef>
#include <cmath>

#include "../constants.cuh"
#include "types.cuh"

__host__ __device__ [[nodiscard]] __forceinline__ constexpr label_t idx(const label_t x,
                                                                        const label_t y,
                                                                        const label_t z) noexcept
{
    // return x + NX * (y + NY * z);
    return x + y * NX + z * NXNY;
}

__host__ __device__ [[nodiscard]] __forceinline__ constexpr label_t midx(const label_t id,
                                                                         const label_t moment) noexcept
{
    return id + Ncells * moment;
}

#endif
