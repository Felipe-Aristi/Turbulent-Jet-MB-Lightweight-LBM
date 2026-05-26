#ifndef BOUNDS_CUH
#define BOUNDS_CUH

#include "../constants.cuh"
#include "../stencil_ct.cuh"
#include "indexing.cuh"

// =======================================================
// Physical domain
// =======================================================

__host__ __device__ [[nodiscard]] constexpr inline bool interior(const label_t x,
                                                                 const label_t y,
                                                                 const label_t z) noexcept
{
    return (x >= NX || y >= NY || z >= NZ ||
            x == static_cast<label_t>(0) || x == NX - static_cast<label_t>(1) ||
            y == static_cast<label_t>(0) || y == NY - static_cast<label_t>(1) ||
            z == static_cast<label_t>(0) || z == NZ - static_cast<label_t>(1));
}

__device__ [[nodiscard]] constexpr inline bool inlet_outlet_interior(const label_t x,
                                                                     const label_t z) noexcept
{
    return (x >= NX || z >= NZ ||
            x == static_cast<label_t>(0) || x == NX - static_cast<label_t>(1) ||
            z == static_cast<label_t>(0) || z == NZ - static_cast<label_t>(1));
}

// =======================================================
//  Periodic boundary conditions
// =======================================================

__host__ __device__ [[nodiscard]] constexpr inline bool is_power_of_two(const label_t n) noexcept
{
    return n > static_cast<label_t>(0) && (n & (n - static_cast<label_t>(1))) == static_cast<label_t>(0);
}

template <label_t N>
__host__ __device__ [[nodiscard]] __forceinline__ constexpr label_t periodic_pull_ghost(const label_t a,
                                                                                        const int c) noexcept
{
    // Periodic dimensions keep ghost planes at 0 and N-1, so the bitmask path
    // is valid when the active interval [1, N-2] has power-of-two length.
    constexpr label_t active_n = N - static_cast<label_t>(2);

    if constexpr (is_power_of_two(active_n))
    {
        const label_t shifted =
            static_cast<label_t>(static_cast<int>(a - static_cast<label_t>(1)) - c);

        return static_cast<label_t>((shifted & (active_n - static_cast<label_t>(1))) +
                                    static_cast<label_t>(1));
    }
    else
    {
        const label_t b = static_cast<label_t>(static_cast<int>(a) - c);

        if (b == static_cast<label_t>(0))
        {
            return N - static_cast<label_t>(2);
        }

        if (b == N - static_cast<label_t>(1))
        {
            return static_cast<label_t>(1);
        }

        return b;
    }
}

__host__ __device__ [[nodiscard]] constexpr inline label_t wrapx(const label_t x) noexcept
{
    if (x == static_cast<label_t>(0))
    {
        return NX - static_cast<label_t>(2);
    }

    if (x == NX - static_cast<label_t>(1))
    {
        return static_cast<label_t>(1);
    }

    return x;
}

__host__ __device__ [[nodiscard]] constexpr inline label_t wrapy(const label_t y) noexcept
{
    if (y == static_cast<label_t>(0))
    {
        return NY - static_cast<label_t>(2);
    }

    if (y == NY - static_cast<label_t>(1))
    {
        return static_cast<label_t>(1);
    }

    return y;
}

__host__ __device__ [[nodiscard]] constexpr inline label_t wrapz(const label_t z) noexcept
{
    if (z == static_cast<label_t>(0))
    {
        return NZ - static_cast<label_t>(2);
    }

    if (z == NZ - static_cast<label_t>(1))
    {
        return static_cast<label_t>(1);
    }

    return z;
}

// =======================================================
// coordinates from linear index
// =======================================================

__host__ __device__ inline void coordinates(const label_t id,
                                            label_t &x,
                                            label_t &y,
                                            label_t &z) noexcept
{
    constexpr label_t NXY = NX * NY;

    z = id / NXY;

    const label_t rem = id - z * NXY;

    y = rem / NX;
    x = rem - y * NX;
}

// =======================================================
// Pull index
// =======================================================

template <label_t I>
__host__ __device__ [[nodiscard]] constexpr inline label_t pullx(const label_t x) noexcept
{
    return static_cast<label_t>(
        static_cast<int>(x) - D3Q27::cx<I>());
}

template <label_t I>
__host__ __device__ [[nodiscard]] constexpr inline label_t pully(const label_t y) noexcept
{
    return static_cast<label_t>(
        static_cast<int>(y) - D3Q27::cy<I>());
}

template <label_t I>
__host__ __device__ [[nodiscard]] constexpr inline label_t pullz(const label_t z) noexcept
{
    return static_cast<label_t>(
        static_cast<int>(z) - D3Q27::cz<I>());
}

template <label_t I>
__device__ [[nodiscard]] __forceinline__ label_t pullid(const label_t x,
                                                        const label_t y,
                                                        const label_t z) noexcept
{
    return idx(
        pullx<I>(x),
        pully<I>(y),
        pullz<I>(z));
}

template <label_t I>
__device__ [[nodiscard]] __forceinline__ label_t pullidPeri(const label_t x,
                                                            const label_t y,
                                                            const label_t z) noexcept
{
    return idx(
        periodic_pull_ghost<NX>(x, D3Q27::cx<I>()),
        pully<I>(y),
        periodic_pull_ghost<NZ>(z, D3Q27::cz<I>()));

    // wrapy(pully<I>(y)),
}

#endif
