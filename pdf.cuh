#ifndef PDF_CUH
#define PDF_CUH

#include "constants.cuh"
#include "memory.cuh"
#include "stencil_ct.cuh"

#include "utilities/types.cuh"
#include "utilities/constexprFor.cuh"

// ===================================================
// Distribution functions
// ===================================================

template <label_t I>
__device__ __forceinline__ real_t feq(const real_t rho,
                                      const real_t ux,
                                      const real_t uy,
                                      const real_t uz) noexcept
{
    constexpr real_t cx = static_cast<real_t>(D3Q27::cx<I>());
    constexpr real_t cy = static_cast<real_t>(D3Q27::cy<I>());
    constexpr real_t cz = static_cast<real_t>(D3Q27::cz<I>());
    constexpr real_t wi = D3Q27::w<I>();

    const real_t cu = ux * cx + uy * cy + uz * cz;
    const real_t usq = ux * ux + uy * uy + uz * uz;

    const real_t cu2 = cu * cu;

    const real_t A2eq = (cu * inv_cs2) - (usq * inv_2cs2) + (cu * cu) * inv_2cs4;
    const real_t A3eq = cu * (cu2 * inv_6cs6 - usq * inv_2cs4);

    return wi * rho * (static_cast<real_t>(1.0) + A2eq + A3eq);
}

template <label_t I>
__device__ __forceinline__ real_t fneqr(const real_t Pixx,
                                        const real_t Pixy,
                                        const real_t Piyy,
                                        const real_t Piyz,
                                        const real_t Pizz,
                                        const real_t Pixz,
                                        const real_t ux,
                                        const real_t uy,
                                        const real_t uz) noexcept
{
    constexpr int cx = D3Q27::cx<I>();
    constexpr int cy = D3Q27::cy<I>();
    constexpr int cz = D3Q27::cz<I>();

    constexpr real_t Hxx = D3Q27::Hxx<I>();
    constexpr real_t Hxy = D3Q27::Hxy<I>();
    constexpr real_t Hyy = D3Q27::Hyy<I>();
    constexpr real_t Hyz = D3Q27::Hyz<I>();
    constexpr real_t Hzz = D3Q27::Hzz<I>();
    constexpr real_t Hxz = D3Q27::Hxz<I>();

    constexpr real_t Hxxy = D3Q27::Hxxy<I>();
    constexpr real_t Hxxz = D3Q27::Hxxz<I>();
    constexpr real_t Hxyy = D3Q27::Hxyy<I>();
    constexpr real_t Hxzz = D3Q27::Hxzz<I>();
    constexpr real_t Hyyz = D3Q27::Hyyz<I>();
    constexpr real_t Hyzz = D3Q27::Hyzz<I>();
    constexpr real_t Hxyz = D3Q27::Hxyz<I>();

    constexpr real_t wi = D3Q27::w<I>();

    // ===================================================
    // Second-order non-equilibrium reconstruction
    // ===================================================

    real_t A2raw = Pixx * Hxx + Piyy * Hyy + Pizz * Hzz;

    if constexpr (cx * cy != 0)
    {
        A2raw += static_cast<real_t>(2.0) * Pixy * Hxy;
    }

    if constexpr (cy * cz != 0)
    {
        A2raw += static_cast<real_t>(2.0) * Piyz * Hyz;
    }

    if constexpr (cx * cz != 0)
    {
        A2raw += static_cast<real_t>(2.0) * Pixz * Hxz;
    }

    const real_t A2neq = A2raw * inv_2cs4;

    // ===================================================
    // Third-order recursive regularization
    // ===================================================

    real_t A3raw = static_cast<real_t>(0);

    // Hxxy = cy * (cx^2 - cs2), so it is zero only if cy == 0.
    if constexpr (cy != 0)
    {
        const real_t a3xxy =
            Pixx * uy + static_cast<real_t>(2.0) * Pixy * ux;

        A3raw += a3xxy * Hxxy;
    }

    // Hxxz = cz * (cx^2 - cs2), so it is zero only if cz == 0.
    if constexpr (cz != 0)
    {
        const real_t a3xxz =
            Pixx * uz + static_cast<real_t>(2.0) * Pixz * ux;

        A3raw += a3xxz * Hxxz;
    }

    // Hxyy = cx * (cy^2 - cs2), so it is zero only if cx == 0.
    if constexpr (cx != 0)
    {
        const real_t a3xyy =
            Piyy * ux + static_cast<real_t>(2.0) * Pixy * uy;

        A3raw += a3xyy * Hxyy;
    }

    // Hxzz = cx * (cz^2 - cs2), so it is zero only if cx == 0.
    if constexpr (cx != 0)
    {
        const real_t a3xzz =
            Pizz * ux + static_cast<real_t>(2.0) * Pixz * uz;

        A3raw += a3xzz * Hxzz;
    }

    // Hyyz = cz * (cy^2 - cs2), so it is zero only if cz == 0.
    if constexpr (cz != 0)
    {
        const real_t a3yyz =
            Piyy * uz + static_cast<real_t>(2.0) * Piyz * uy;

        A3raw += a3yyz * Hyyz;
    }

    // Hyzz = cy * (cz^2 - cs2), so it is zero only if cy == 0.
    if constexpr (cy != 0)
    {
        const real_t a3yzz =
            Pizz * uy + static_cast<real_t>(2.0) * Piyz * uz;

        A3raw += a3yzz * Hyzz;
    }

    // Hxyz = cx * cy * cz.
    if constexpr (cx * cy * cz != 0)
    {
        const real_t a3xyz =
            Pixy * uz + Pixz * uy + Piyz * ux;

        A3raw += static_cast<real_t>(2.0) * a3xyz * Hxyz;
    }

    const real_t A3neq = A3raw * inv_2cs6;

    return wi * (A2neq + A3neq);
}

template <label_t I>
__device__ __forceinline__ real_t fpost(const real_t rho,
                                        const real_t ux, const real_t uy, const real_t uz,
                                        const real_t Pixx, const real_t Pixy, const real_t Piyy,
                                        const real_t Piyz, const real_t Pizz, const real_t Pixz) noexcept
{
    return feq<I>(rho, ux, uy, uz) + oms * fneqr<I>(Pixx, Pixy, Piyy, Piyz, Pizz, Pixz, ux, uy, uz);
}

#endif
