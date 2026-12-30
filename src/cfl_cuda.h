#ifndef CFL_CUDA_H
#define CFL_CUDA_H

#include "cfl_core.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CflCudaCtx CflCudaCtx;

/* Allocate CUDA device buffers and initialize context for CflWorld.
 * Returns NULL and sets *out_err (< 0) on CUDA device/allocation error. */
CflCudaCtx *cfl_cuda_create(const CflWorld *w, int *out_err);
void        cfl_cuda_destroy(CflCudaCtx *ctx);

/* Upload full world environment (u_bg, B, B_wall_grad, F0/F1/Fdet, biomes, wisps, Kpol)
 * and all organism tiles/metadata/kernels CPU -> GPU. */
int cfl_cuda_upload_all(CflCudaCtx *ctx, const CflWorld *w);

/* Download alive organisms (A[c], expression state, ledger deltas, optional kinematics) GPU -> CPU.
 * Synchronizes the CUDA device before copying to host. */
int cfl_cuda_download_orgs(CflCudaCtx *ctx, CflWorld *w, bool download_kinematics);

/* Download world fields (F0, F1, Fdet, B, B_wall_gx, B_wall_gy), organism state,
 * step_count, and deterministic ledger totals GPU -> CPU.
 * Calls cudaDeviceSynchronize() before D2H copies. */
int cfl_cuda_download_world(CflCudaCtx *ctx, CflWorld *w);

/* 1:1 hybrid step matching cfl_step(w) for CPU/CUDA numerical parity verification:
 *   cfl_world_pre_tile_pass -> CTRNN -> GPU Pass A -> cfl_world_ecology_step -> GPU Pass B -> cfl_world_end_step */
int cfl_cuda_hybrid_step(CflCudaCtx *ctx, CflWorld *w);

/* Full GPU-resident ecology + CTRNN + Pass A + Pass B batch step.
 * Keeps fields and organisms resident on GPU across steps, syncing at bookkeep_interval
 * (for CPU bookkeeping: death/senescence/PDE mitosis/budding) and at batch end. */
int cfl_cuda_gpu_step_batch(CflCudaCtx *ctx, CflWorld *w, int n_steps);

#ifdef __cplusplus
}
#endif

#endif /* CFL_CUDA_H */
