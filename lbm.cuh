#ifndef LBM_CUH
#define LBM_CUH

#include "constants.cuh"
#include "memory.cuh"
#include "stencil_ct.cuh"

#include "utilities/bounds.cuh"
#include "utilities/indexing.cuh"
#include "utilities/types.cuh"
#include "utilities/mathUtilities.cuh"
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

    const real_t cu = fma_rn(uz, cz, fma_rn(uy, cy, ux * cx));
    const real_t usq = fma_rn(uz, uz, fma_rn(uy, uy, ux * ux));

    const real_t cu2 = cu * cu;

    const real_t A2eq = fma_rn(cu2, inv_2cs4, fma_rn(cu, inv_cs2, -(usq * inv_2cs2)));
    const real_t A3eq = cu * fma_rn(cu2, inv_6cs6, -(usq * inv_2cs4));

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

    constexpr real_t two = static_cast<real_t>(2.0);

    real_t A2neq = Pixx * Hxx;
    A2neq = fma_rn(two * Pixy, Hxy, A2neq);
    A2neq = fma_rn(Piyy, Hyy, A2neq);
    A2neq = fma_rn(two * Piyz, Hyz, A2neq);
    A2neq = fma_rn(Pizz, Hzz, A2neq);
    A2neq = fma_rn(two * Pixz, Hxz, A2neq);
    A2neq *= inv_2cs4;

    const real_t a3xxy = fma_rn(two * Pixy, ux, Pixx * uy);
    const real_t a3xxz = fma_rn(two * Pixz, ux, Pixx * uz);
    const real_t a3xyy = fma_rn(two * Pixy, uy, Piyy * ux);
    const real_t a3xzz = fma_rn(two * Pixz, uz, Pizz * ux);
    const real_t a3yyz = fma_rn(two * Piyz, uy, Piyy * uz);
    const real_t a3yzz = fma_rn(two * Piyz, uz, Pizz * uy);
    const real_t a3xyz = fma_rn(Piyz, ux, fma_rn(Pixz, uy, Pixy * uz));

    real_t A3neq = a3xxy * Hxxy;
    A3neq = fma_rn(a3xxz, Hxxz, A3neq);
    A3neq = fma_rn(a3xyy, Hxyy, A3neq);
    A3neq = fma_rn(a3xzz, Hxzz, A3neq);
    A3neq = fma_rn(a3yyz, Hyyz, A3neq);
    A3neq = fma_rn(a3yzz, Hyzz, A3neq);
    A3neq = fma_rn(two * a3xyz, Hxyz, A3neq);
    A3neq *= inv_2cs6;

    return wi * (A2neq + A3neq);
}

template <label_t I>
__device__ __forceinline__ real_t fpost(const real_t rho,
                                        const real_t ux, const real_t uy, const real_t uz,
                                        const real_t Pixx, const real_t Pixy, const real_t Piyy,
                                        const real_t Piyz, const real_t Pizz, const real_t Pixz) noexcept
{
    return fma_rn(oms,
                  fneqr<I>(Pixx, Pixy, Piyy, Piyz, Pizz, Pixz, ux, uy, uz),
                  feq<I>(rho, ux, uy, uz));
}

template <label_t I>
__device__ __forceinline__ real_t reconstruct_post_from_moments(const real_t *__restrict__ A_m,
                                                                const label_t src,
                                                                const real_t oms_local) noexcept
{
    const real_t rho_s = A_m[midx(src, RHO)];

    const real_t ux_s = A_m[midx(src, UX)];
    const real_t uy_s = A_m[midx(src, UY)];
    const real_t uz_s = A_m[midx(src, UZ)];

    const real_t Pixx_s = A_m[midx(src, PIXX)];
    const real_t Pixy_s = A_m[midx(src, PIXY)];
    const real_t Piyy_s = A_m[midx(src, PIYY)];
    const real_t Piyz_s = A_m[midx(src, PIYZ)];
    const real_t Pizz_s = A_m[midx(src, PIZZ)];
    const real_t Pixz_s = A_m[midx(src, PIXZ)];

    const real_t fieq = feq<I>(rho_s, ux_s, uy_s, uz_s);
    const real_t fineqr = fneqr<I>(Pixx_s, Pixy_s, Piyy_s, Piyz_s, Pizz_s, Pixz_s,
                                   ux_s, uy_s, uz_s);

    return fma_rn(oms_local, fineqr, fieq);
}

template <int S>
__device__ __forceinline__ void add_signed(const real_t value,
                                           real_t &sum) noexcept
{
    if constexpr (S > 0)
    {
        sum += value;
    }
    else if constexpr (S < 0)
    {
        sum -= value;
    }
}

template <label_t I>
__device__ __forceinline__ void accumulate_d3q27_moments(const real_t fi,
                                                         real_t &rho,
                                                         real_t &jx,
                                                         real_t &jy,
                                                         real_t &jz,
                                                         real_t &Mxx,
                                                         real_t &Mxy,
                                                         real_t &Myy,
                                                         real_t &Myz,
                                                         real_t &Mzz,
                                                         real_t &Mxz) noexcept
{
    constexpr int cx = D3Q27::cx<I>();
    constexpr int cy = D3Q27::cy<I>();
    constexpr int cz = D3Q27::cz<I>();

    rho += fi;

    add_signed<cx>(fi, jx);
    add_signed<cy>(fi, jy);
    add_signed<cz>(fi, jz);

    if constexpr (cx != 0)
    {
        Mxx += fi;
    }

    add_signed<cx * cy>(fi, Mxy);

    if constexpr (cy != 0)
    {
        Myy += fi;
    }

    add_signed<cy * cz>(fi, Myz);

    if constexpr (cz != 0)
    {
        Mzz += fi;
    }

    add_signed<cx * cz>(fi, Mxz);
}

template <label_t I>
__device__ __forceinline__ void accumulate_hermite_moments(const real_t fi,
                                                           real_t &rho,
                                                           real_t &jx,
                                                           real_t &jy,
                                                           real_t &jz,
                                                           real_t &Axx,
                                                           real_t &Axy,
                                                           real_t &Ayy,
                                                           real_t &Ayz,
                                                           real_t &Azz,
                                                           real_t &Axz) noexcept
{
    constexpr real_t cx = static_cast<real_t>(D3Q27::cx<I>());
    constexpr real_t cy = static_cast<real_t>(D3Q27::cy<I>());
    constexpr real_t cz = static_cast<real_t>(D3Q27::cz<I>());

    rho += fi;
    jx = fma_rn(fi, cx, jx);
    jy = fma_rn(fi, cy, jy);
    jz = fma_rn(fi, cz, jz);

    Axx = fma_rn(fi, D3Q27::Hxx<I>(), Axx);
    Axy = fma_rn(fi, D3Q27::Hxy<I>(), Axy);
    Ayy = fma_rn(fi, D3Q27::Hyy<I>(), Ayy);
    Ayz = fma_rn(fi, D3Q27::Hyz<I>(), Ayz);
    Azz = fma_rn(fi, D3Q27::Hzz<I>(), Azz);
    Axz = fma_rn(fi, D3Q27::Hxz<I>(), Axz);
}

// ===================================================
// Main LBM kernel RCS
// ===================================================

__device__ __forceinline__ void RCS(const MomentsDevice A,
                                    MomentsDevice B,
                                    const label_t x,
                                    const label_t y,
                                    const label_t z) noexcept
{
    const label_t id = idx(x, y, z);

    const real_t *__restrict__ A_m = A.m;
    real_t *__restrict__ B_m = B.m;

    real_t rho = static_cast<real_t>(0);

    real_t jx = static_cast<real_t>(0);
    real_t jy = static_cast<real_t>(0);
    real_t jz = static_cast<real_t>(0);

    real_t Mxx = static_cast<real_t>(0);
    real_t Mxy = static_cast<real_t>(0);
    real_t Myy = static_cast<real_t>(0);
    real_t Myz = static_cast<real_t>(0);
    real_t Mzz = static_cast<real_t>(0);
    real_t Mxz = static_cast<real_t>(0);

    const real_t oms_local = oms_sponge(y);

    constexpr_for<0, Q>(
        [&] __device__(auto I)
        {
            constexpr label_t i = decltype(I)::value;

            const label_t src = pullidPeri<i>(x, y, z);
            const real_t fi = reconstruct_post_from_moments<i>(A_m, src, oms_local);

            accumulate_d3q27_moments<i>(fi, rho, jx, jy, jz, Mxx, Mxy, Myy, Myz, Mzz, Mxz);
        });

    const real_t rho_t = rho;

    B_m[midx(id, RHO)] = rho_t;

    const real_t inv_rho = static_cast<real_t>(1) / rho_t;

    const real_t vx = jx * inv_rho;
    const real_t vy = jy * inv_rho;
    const real_t vz = jz * inv_rho;

    B_m[midx(id, UX)] = vx;
    B_m[midx(id, UY)] = vy;
    B_m[midx(id, UZ)] = vz;

    B_m[midx(id, PIXX)] = fma_rn(-rho_t, vx * vx, Mxx - rho_t * cs2);
    B_m[midx(id, PIXY)] = fma_rn(-rho_t, vx * vy, Mxy);
    B_m[midx(id, PIYY)] = fma_rn(-rho_t, vy * vy, Myy - rho_t * cs2);
    B_m[midx(id, PIYZ)] = fma_rn(-rho_t, vy * vz, Myz);
    B_m[midx(id, PIZZ)] = fma_rn(-rho_t, vz * vz, Mzz - rho_t * cs2);
    B_m[midx(id, PIXZ)] = fma_rn(-rho_t, vx * vz, Mxz);
}

__device__ __forceinline__ void RCS_reference(const MomentsDevice A,
                                              MomentsDevice B,
                                              const label_t x,
                                              const label_t y,
                                              const label_t z) noexcept
{
    const label_t id = idx(x, y, z);

    const real_t *__restrict__ A_m = A.m;
    real_t *__restrict__ B_m = B.m;

    real_t rho = static_cast<real_t>(0);

    real_t jx = static_cast<real_t>(0);
    real_t jy = static_cast<real_t>(0);
    real_t jz = static_cast<real_t>(0);

    real_t Axx = static_cast<real_t>(0);
    real_t Axy = static_cast<real_t>(0);
    real_t Ayy = static_cast<real_t>(0);
    real_t Ayz = static_cast<real_t>(0);
    real_t Azz = static_cast<real_t>(0);
    real_t Axz = static_cast<real_t>(0);

    const real_t oms_local = oms_sponge(y);

    constexpr_for<0, Q>(
        [&] __device__(auto I)
        {
            constexpr label_t i = decltype(I)::value;

            const label_t src = pullidPeri<i>(x, y, z);
            const real_t fi = reconstruct_post_from_moments<i>(A_m, src, oms_local);

            accumulate_hermite_moments<i>(fi, rho, jx, jy, jz, Axx, Axy, Ayy, Ayz, Azz, Axz);
        });

    B_m[midx(id, RHO)] = rho;

    const real_t inv_rho = static_cast<real_t>(1) / rho;

    const real_t vx = jx * inv_rho;
    const real_t vy = jy * inv_rho;
    const real_t vz = jz * inv_rho;

    B_m[midx(id, UX)] = vx;
    B_m[midx(id, UY)] = vy;
    B_m[midx(id, UZ)] = vz;

    B_m[midx(id, PIXX)] = fma_rn(-rho, vx * vx, Axx);
    B_m[midx(id, PIXY)] = fma_rn(-rho, vx * vy, Axy);
    B_m[midx(id, PIYY)] = fma_rn(-rho, vy * vy, Ayy);
    B_m[midx(id, PIYZ)] = fma_rn(-rho, vy * vz, Ayz);
    B_m[midx(id, PIZZ)] = fma_rn(-rho, vz * vz, Azz);
    B_m[midx(id, PIXZ)] = fma_rn(-rho, vx * vz, Axz);
}

#endif
