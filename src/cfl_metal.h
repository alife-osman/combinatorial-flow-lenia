#ifndef CFL_METAL_H
#define CFL_METAL_H

#include "cfl_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CflMetalCtx CflMetalCtx;

// Initialize Metal GPU context for CflWorld (runtime shader compile + StorageModeShared buffers).
// Returns NULL and sets *out_err = -1 if MTLCreateSystemDefaultDevice() returns NULL,
// or *out_err = -2 if shader compilation / pipeline creation fails.
CflMetalCtx *cfl_metal_create(const CflWorld *w, int *out_err);
void         cfl_metal_destroy(CflMetalCtx *ctx);

const char  *cfl_metal_device_name(const CflMetalCtx *ctx);

// Sync full environment + all alive organisms CPU -> GPU
int cfl_metal_upload_all(CflMetalCtx *ctx, const CflWorld *w);
int cfl_metal_upload_world_env(CflMetalCtx *ctx, const CflWorld *w);
int cfl_metal_upload_orgs(CflMetalCtx *ctx, const CflWorld *w, bool upload_kernels);

// Sync alive organisms GPU -> CPU
int cfl_metal_download_orgs(CflMetalCtx *ctx, CflWorld *w, bool download_kinematics);

// Batched Pass A (steric_pre + oriented kernels + 2D FFT/IFFT + U + Sobel + F_rot + gather reintegration + work/caps/margin)
int cfl_metal_pass_a(CflMetalCtx *ctx, CflWorld *w, bool sync_cpu);

// Batched Pass B (two-phase embryogenesis + circular COM recenter + kinematics)
int cfl_metal_pass_b(CflMetalCtx *ctx, CflWorld *w, bool sync_cpu);

// Full hybrid step matching cfl_step(w):
//   cfl_world_pre_tile_pass -> CTRNN -> GPU Pass A -> cfl_world_ecology_step -> GPU Pass B -> cfl_world_end_step
int cfl_metal_hybrid_step(CflMetalCtx *ctx, CflWorld *w);

// Pure GPU tile step (Pass A + Pass B keeping fields resident on GPU) for scaling benchmarks
int cfl_metal_bench_tile_step(CflMetalCtx *ctx, CflWorld *w);

#ifdef __cplusplus
}
#endif

#endif // CFL_METAL_H
