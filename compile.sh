#!/usr/bin/env bash

set -e

# =======================================================
# Executable name
# =======================================================

EXE=lbm_solver

# =======================================================
# GPU architecture
# =======================================================
# RTX 3050 laptop: SM=86
# RTX 4090:        SM=89

SM=${SM:-86}
LBM_BLOCK_X=${LBM_BLOCK_X:-32}
LBM_BLOCK_Y=${LBM_BLOCK_Y:-4}
LBM_BLOCK_Z=${LBM_BLOCK_Z:-4}
LBM_NSTEP=${LBM_NSTEP:-5000000}
LBM_NOUTPUT=${LBM_NOUTPUT:-5000}
LBM_ENABLE_OUTPUT=${LBM_ENABLE_OUTPUT:-1}
LBM_BENCHMARK=${LBM_BENCHMARK:-0}
LBM_VALIDATE=${LBM_VALIDATE:-0}
LBM_REFERENCE_RCS=${LBM_REFERENCE_RCS:-0}

# =======================================================
# Source files
# =======================================================

SRC="main.cu kernels.cu"

# =======================================================
# Compile
# =======================================================

echo "Compiling..."

nvcc $SRC \
    -o $EXE \
    -O3 \
    -std=c++20 \
    --restrict \
    --extended-lambda \
    --expt-relaxed-constexpr \
    -DLBM_BLOCK_X=${LBM_BLOCK_X} \
    -DLBM_BLOCK_Y=${LBM_BLOCK_Y} \
    -DLBM_BLOCK_Z=${LBM_BLOCK_Z} \
    -DLBM_NSTEP=${LBM_NSTEP} \
    -DLBM_NOUTPUT=${LBM_NOUTPUT} \
    -DLBM_ENABLE_OUTPUT=${LBM_ENABLE_OUTPUT} \
    -DLBM_BENCHMARK=${LBM_BENCHMARK} \
    -DLBM_VALIDATE=${LBM_VALIDATE} \
    -DLBM_REFERENCE_RCS=${LBM_REFERENCE_RCS} \
    -gencode arch=compute_${SM},code=sm_${SM} \
    -gencode arch=compute_${SM},code=compute_${SM} \
    -lineinfo \
    -Xptxas -v

echo "Compilation finished."

# =======================================================
# Run
# =======================================================

echo "Running ./$EXE ..."
./$EXE
