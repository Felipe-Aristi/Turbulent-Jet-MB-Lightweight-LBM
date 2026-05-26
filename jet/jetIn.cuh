#ifndef JETIN_CUH
#define JETIN_CUH

#include "../utilities/bounds.cuh"
#include "../utilities/indexing.cuh"
#include "../utilities/types.cuh"
#include "../utilities/mathUtilities.cuh"

#include "../constants.cuh"
#include "../memory.cuh"

// =======================================================
// Initialize bulk domain
// =======================================================

__device__ __forceinline__ void init_jet_bulk(MomentsDevice A, const label_t x, const label_t y, const label_t z) noexcept
{
    const label_t id = idx(x, y, z);

    A.m[midx(id, RHO)] = rho0;

    A.m[midx(id, UX)] = static_cast<real_t>(0);
    A.m[midx(id, UY)] = static_cast<real_t>(0);
    A.m[midx(id, UZ)] = static_cast<real_t>(0);

    A.m[midx(id, PIXX)] = static_cast<real_t>(0);
    A.m[midx(id, PIXY)] = static_cast<real_t>(0);
    A.m[midx(id, PIYY)] = static_cast<real_t>(0);
    A.m[midx(id, PIYZ)] = static_cast<real_t>(0);
    A.m[midx(id, PIZZ)] = static_cast<real_t>(0);
    A.m[midx(id, PIXZ)] = static_cast<real_t>(0);
}

// =======================================================
// Initialize inlet
// =======================================================

__device__ __forceinline__ void init_jet_inlet(MomentsDevice A, const label_t x, const label_t z) noexcept
{
    constexpr label_t yB = static_cast<label_t>(0);

    const label_t id = idx(x, yB, z);

    const real_t uy0 = isJet(x, z) * jet_velocity;

    A.m[midx(id, RHO)] = rho0;

    A.m[midx(id, UX)] = static_cast<real_t>(0);
    A.m[midx(id, UY)] = uy0;
    A.m[midx(id, UZ)] = static_cast<real_t>(0);

    A.m[midx(id, PIXX)] = static_cast<real_t>(0);
    A.m[midx(id, PIXY)] = static_cast<real_t>(0);
    A.m[midx(id, PIYY)] = static_cast<real_t>(0);
    A.m[midx(id, PIYZ)] = static_cast<real_t>(0);
    A.m[midx(id, PIZZ)] = static_cast<real_t>(0);
    A.m[midx(id, PIXZ)] = static_cast<real_t>(0);
}

#endif
