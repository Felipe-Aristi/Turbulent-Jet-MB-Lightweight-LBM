#ifndef BOUNDARY_CONDITIONS_CUH
#define BOUNDARY_CONDITIONS_CUH

#include "../constants.cuh"
#include "../memory.cuh"

#include "../utilities/bounds.cuh"
#include "../utilities/indexing.cuh"
#include "../utilities/types.cuh"
#include "../utilities/mathUtilities.cuh"

// =======================================================
// Inlet extrapolation boundary condition
// =======================================================

__device__ __forceinline__ void inlet_bc_calculation(MomentsDevice A, const label_t x, const label_t z) noexcept
{
    constexpr label_t yB = static_cast<label_t>(0);
    constexpr label_t yF = static_cast<label_t>(1);

    const label_t idB = idx(x, yB, z);
    const label_t idF = idx(x, yF, z);

    const real_t uyB = isJet(x, z) * jet_velocity;

    A.m[midx(idB, RHO)] = rho0;

    A.m[midx(idB, UX)] = static_cast<real_t>(0);
    A.m[midx(idB, UY)] = uyB;
    A.m[midx(idB, UZ)] = static_cast<real_t>(0);

    // Non-equilibrium extrapolation from the nearest fluid node.
    A.m[midx(idB, PIXX)] = A.m[midx(idF, PIXX)];
    A.m[midx(idB, PIXY)] = A.m[midx(idF, PIXY)];
    A.m[midx(idB, PIYY)] = A.m[midx(idF, PIYY)];
    A.m[midx(idB, PIYZ)] = A.m[midx(idF, PIYZ)];
    A.m[midx(idB, PIZZ)] = A.m[midx(idF, PIZZ)];
    A.m[midx(idB, PIXZ)] = A.m[midx(idF, PIXZ)];
}

// =======================================================
// Neumann outlet boundary condition
// =======================================================

__device__ __forceinline__ void outlet_neumann_bc_calculation(MomentsDevice A, const label_t x, const label_t z) noexcept
{
    constexpr label_t yB = NY - static_cast<label_t>(1);
    constexpr label_t yF = NY - static_cast<label_t>(2);

    const label_t idB = idx(x, yB, z);
    const label_t idF = idx(x, yF, z);

    A.m[midx(idB, RHO)] = A.m[midx(idF, RHO)];

    A.m[midx(idB, UX)] = A.m[midx(idF, UX)];
    A.m[midx(idB, UY)] = A.m[midx(idF, UY)];
    A.m[midx(idB, UZ)] = A.m[midx(idF, UZ)];

    A.m[midx(idB, PIXX)] = A.m[midx(idF, PIXX)];
    A.m[midx(idB, PIXY)] = A.m[midx(idF, PIXY)];
    A.m[midx(idB, PIYY)] = A.m[midx(idF, PIYY)];
    A.m[midx(idB, PIYZ)] = A.m[midx(idF, PIYZ)];
    A.m[midx(idB, PIZZ)] = A.m[midx(idF, PIZZ)];
    A.m[midx(idB, PIXZ)] = A.m[midx(idF, PIXZ)];
}

#endif
