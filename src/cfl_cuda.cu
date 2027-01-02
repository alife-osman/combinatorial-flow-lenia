#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <cuda_runtime.h>
#include "cfl_cuda.h"
#include "cfl_ckpt.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#ifndef CFL_PI
#define CFL_PI 3.14159265358979323846f
#endif

#ifndef CFL_PI_D
#define CFL_PI_D 3.14159265358979323846
#endif

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[cfl_cuda] CUDA error at %s:%d (%s): %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(err__)); \
        return -1; \
    } \
} while (0)

#define CUDA_CHECK_PTR(call, out_err_ptr, err_code) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "[cfl_cuda] CUDA error at %s:%d (%s): %s\n", \
                __FILE__, __LINE__, #call, cudaGetErrorString(err__)); \
        if (out_err_ptr) *(out_err_ptr) = (err_code); \
        cfl_cuda_destroy(ctx); \
        return NULL; \
    } \
} while (0)

/* =========================================================================
 * Shared Host/Device Configuration & Metadata Structs
 * ========================================================================= */
struct CflCudaCfg {
    uint32_t T;
    uint32_t log2T;
    uint32_t ttot;
    uint32_t maskT;
    uint32_t world_N;
    uint32_t maskN;
    uint32_t n_slots;
    uint32_t n_active;

    float dt;
    float s_reint;
    float max_disp;
    float max_local_mass;
    float mu_move;
    float c_pas;
    float kappa_sh;
    float beta_seg;
    float kappa_turn;
    float max_rot_disp;
    float heading_min_dipole;
    float shell_drag_mult;
    float c_visc_reef;
    float B_crit;
    float kappa_wall;
    float gamma_diff;
    float diff_heat_tax;
    float delta_kin;
    uint32_t T_diff;
    uint32_t disable_steric;
    uint32_t enable_reef;
    float hd_scale;
    float rep_scale_mult;
    float theta_A_mult;
    uint32_t smooth_steric_field;

    /* v3.0 Phase 1 fields (exact alignment with SPEC.md §2.5) */
    float k_col;
    float col_a_thresh;
    float col_max_frac;
    float mitosis_asym_eps;
    uint32_t step_count;

    /* Ecology & CTRNN parameters for GPU-resident batch stepping */
    uint32_t enable_food;
    uint32_t enable_wisps;
    uint32_t enable_biomes;
    uint32_t enable_cascade;
    uint32_t enable_predation;
    uint32_t enable_pde_mitosis;
    uint32_t enable_bleaching;
    uint32_t force_ctrnn_override;
    float forced_nn_out[CFL_N_OUT];

    float alpha_alloc;
    float Km;
    float F_max;
    float B_max;
    float r_F_uniform;
    float r_bg;
    float wisp_sigma;
    float wisp_orbit_r;
    float wisp_bloom_period;
    float wisp_orbit_period;
    float wisp_amp;
    float D_F0, D_F1, D_Fdet;
    float lam_F0, lam_F1, lam_Fdet;
    float u0_gyre;
    float lam_B_crumb;
    float lam_B_reef;
    float B_wall_thresh;
    float gamma_B_trap;
    float beta_B_cover;
    float kappa_sec;
    float kappa_chip;
    float lam_eat;
    float pred_eff;
    float c_bite;
    float gamma_sh;
    float mu_core;
    float mu_prop;
    float mu_shell;
    float mu_eye;
    float mu_gland;
    float mu_ganglion;
    float mu_ch;
    float mu_ch_quad;
    float mu_H;
    float mu_syn;
    float eye_R_max;
    float gape_floor;
    float reef_cover_cap;
    float ganglion_m_target;
    float tiny_death_mass;
    float peak_decay_tau;
    int32_t bleach_period;
    int32_t bleach_dur;
    float bleach_mult;
    int32_t n_wisps;
    uint32_t T_mat;

    /* v3.0 Phase 2: ORG_TOXIN chemical warfare & Aperiodic Selective Shocks */
    uint32_t enable_toxin;
    uint32_t enable_shocks;
    float mu_toxin;
    float D_tox;
    float lam_tox;
    float tox_max;
    float kappa_tox;
    float lam_venom;
    float lam_plume_dmg;
    int32_t shock_period;
    int32_t shock_dur;
    float storm_mult;
    float upwell_frac;
    int32_t active_shock;
    int32_t active_shock_quad;
    float u_bg_scale;
    uint32_t enable_hydro_shape;
    float kappa_yaw;
    float k_form;
    uint32_t enable_fin;
    float mu_fin;
    uint32_t enable_tentacle;
    float mu_tentacle;
    float k_grapple;
    float kappa_tent_ext;
};

struct CflCudaKernelSpec {
    int32_t type;
    float R_rel;
    int32_t n_rings;
    float ring_r0, ring_r1, ring_r2;
    float ring_w0, ring_w1, ring_w2;
    float ring_b0, ring_b1, ring_b2;
    float mu;
    float sigma;
    float h;
};

struct CflCudaOrgMeta {
    uint32_t alive;
    uint32_t n_ch;
    int32_t ox, oy;
    float R;
    float flow_scale;
    float rep_scale;
    float theta_A;
    float n_steric;
    float kin_tag0, kin_tag1;

    uint32_t organ_expressed[CFL_MAX_CH];
    int32_t  organ_age[CFL_MAX_CH];
    uint32_t organ_type[CFL_MAX_CH];
    int32_t  gland_rx[CFL_MAX_CH];

    CflCudaKernelSpec k_self[CFL_MAX_CH];
    CflCudaKernelSpec k_fc[CFL_MAX_CH];
    CflCudaKernelSpec k_tc[CFL_MAX_CH];

    float h_from_prop[CFL_MAX_CH];
    float h_bilat[CFL_MAX_CH];
    float asym_a1[CFL_MAX_CH];
    float asym_a2[CFL_MAX_CH];
    float dev_mass_thresh[CFL_MAX_CH];
    float fracs[CFL_MAX_CH];
    float init_angle[CFL_MAX_CH];
    float init_radius[CFL_MAX_CH];
    float raw_target_frac[CFL_MAX_CH];

    float nn_out0, nn_out1, nn_out2;
    float embryo_axis_x, embryo_axis_y;
    float heading_x, heading_y;
    uint32_t has_heading;
    float core_com_tx, core_com_ty;

    uint32_t kernels_dirty;
    uint32_t has_oriented_kernels;
    float last_kernel_heading_ang;

    uint32_t has_expressed_prop;
    uint32_t has_expressed_pas;
    uint32_t has_o_eff_pre;
    uint32_t needs_kernel_rebuild;
    uint32_t rebuild_oriented;
    float rebuild_ang;

    float m_loc_tot;
    float m_pas_tot;
    float m_prop_tot;
    float m_shell_tot;
    float m_pred_gl_tot;
    float mu_pas;
    float fin_eff;
    float phi_bulk;
    float shell_frac;
    float prop_throttle;
    float p_prop_max;
    float d_core_rel_x, d_core_rel_y;
    float loc_cx, loc_cy;
    float frot_off_x, frot_off_y;
    uint32_t has_rot;
    float work_keep;
    uint32_t dev_active;
    uint32_t dev_phase1[CFL_MAX_CH];
    float dev_rate[CFL_MAX_CH];

    uint32_t nbr_offset;
    uint32_t nbr_count;
    uint32_t pred_engulf;
    uint32_t is_biting;
    uint32_t has_shell; /* bit 0 = ORG_SHELL, bit 1 = RX_REEF, bit 2 = ORG_GANGLION */
    uint32_t min_x, max_x, min_y, max_y;

    int32_t recenter_dx, recenter_dy;
    float m_tot_post;
    float tot_cx, tot_sx, tot_cy, tot_sy;
    float cor_cx, cor_sx, cor_cy, cor_sy, m_cor_post;
    float prp_cx, prp_sx, prp_cy, prp_sy, m_prp_post;
    float eye_cx, eye_sx, eye_cy, eye_sy, m_eye_post;

    double dH_org;
    double dS_org;
    double dRoundoff_org;

    /* v3.0 Phase 1 fields (SPEC.md §2.5) */
    uint32_t has_col_pre;
    uint32_t org_id;
    float m_gang_tot;

    /* m=2 symmetry-breaking & GPU-resident CTRNN/ecology fields */
    uint32_t has_m2_phi;
    float m2_phi;

    float nn_out3, nn_out4, nn_out5;
    float nn_state[CFL_MAX_H];
    float nn_in[CFL_N_IN];
    float pain_accum;
    float prev_total_mass;
    float last_speed;
    float last_swim_fwd;
    float ell_yaw;
    float form_ex;
    float mu_hydro;
    float dipole_dist;
    float com_wx, com_wy;
    float eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy;
    uint32_t has_prev_com;
    int32_t clean_steps;
    float bud_mass_thresh;
    float last_mass, peak_mass;
    int32_t age, bud_cooldown;

    float basal_eff;
    float g_eff[CFL_N_GLAND_RX];
    float m_tot_rf;

    /* CTRNN Genome (for GPU-resident k_ctrnn_step) */
    int32_t brain_n_hidden;
    float brain_tau[CFL_MAX_H];
    float brain_bias_h[CFL_MAX_H];
    float brain_bias_out[CFL_N_OUT];
    float brain_W_in[CFL_MAX_H][CFL_N_IN];
    float brain_W_rec[CFL_MAX_H][CFL_MAX_H];
    float brain_W_out[CFL_N_OUT][CFL_MAX_H];

    /* Predation runtime state */
    uint32_t is_pred;
    float pred_u_bite;
    float pred_mass;
    float pred_gl_mass;
    float pred_pow_ch[CFL_MAX_CH];
    float prey_tot_mass;
    uint32_t prey_is_rf;
    uint32_t prey_n_preds;
    uint32_t pred_did_bite;
    float pred_sh_frac;

    /* v3.1b ORG_TENTACLE runtime state */
    float nn_out6;
    float m_tent_tot;
    float tent_touch;
    float grapple_dx, grapple_dy;
    float anchor_damp;
    float tent_mass, tent_tot_mass, tent_sh_frac, tent_tox_frac, tent_c_reef;
};

struct CflCudaConvItem {
    uint32_t slot;
    uint32_t src_ch;
    uint32_t dst_ch;
    uint32_t ker_kind; /* 0 = self, 1 = from_core, 2 = to_core */
    float mu;
    float inv2s2;
    float h;
};

struct CflCudaKerBuildItem {
    uint32_t slot;
    uint32_t ch;
    uint32_t kind; /* 0 = self, 1 = from_core, 2 = to_core */
    float a1;
    float a2;
    float hx;
    float hy;
    float R_base;
    CflCudaKernelSpec ks;
};

struct CflCudaSlotCh {
    uint32_t slot;
    uint32_t ch;
};

struct CflCudaNbr {
    uint32_t nb_slot;
    uint32_t is_kin;
    uint32_t is_biting;
};

struct CflCudaWispData {
    float x0[CFL_MAX_WISPS];
    float y0[CFL_MAX_WISPS];
    float phi[CFL_MAX_WISPS];
    float psi[CFL_MAX_WISPS];
    uint32_t cradle[CFL_MAX_WISPS];
};

struct CflCudaPassACounts {
    uint32_t n_ker;
    uint32_t n_fft;
    uint32_t n_self;
    uint32_t n_fc;
    uint32_t n_tc;
    uint32_t n_pprop;
    uint32_t n_other;
    uint32_t n_all;
    uint32_t any_nbrs;
};

/* =========================================================================
 * Device & Host Math Helpers
 * ========================================================================= */
static __host__ __device__ inline float c_clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static __host__ __device__ inline float c_wrap_pos(float x, float N) {
    float r = fmodf(x, N);
    return r < 0.0f ? (r + N) : r;
}

static __host__ __device__ inline float c_torus_delta(float a, float b, float N) {
    float d = a - b;
    if (d >  0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

static __device__ inline float2 c_cmul(float2 a, float2 b) {
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

static __device__ inline float2 c_cadd(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

static __device__ inline float2 c_csub(float2 a, float2 b) {
    return make_float2(a.x - b.x, a.y - b.y);
}

static __device__ inline float2 neumaier_add(float2 acc, float v) {
    float t = acc.x + v;
    if (fabsf(acc.x) >= fabsf(v)) {
        acc.y += (acc.x - t) + v;
    } else {
        acc.y += (v - t) + acc.x;
    }
    acc.x = t;
    return acc;
}

static __device__ inline float2 neumaier_combine(float2 a, float2 b) {
    a = neumaier_add(a, b.x);
    a.y += b.y;
    return a;
}

static __device__ inline float eval_kernel_val_d(CflCudaKernelSpec k, float r_px, float R_base) {
    float Rk = k.R_rel * R_base;
    if (Rk <= 1e-5f || r_px >= Rk) return 0.0f;
    float r = r_px / Rk;
    if (k.type == 0) {
        float B = (float)k.n_rings;
        float Br = B * r;
        int idx = (int)floorf(Br);
        if (idx < 0 || idx >= k.n_rings) return 0.0f;
        float frac = Br - (float)idx;
        if (frac <= 1e-6f || frac >= 1.0f - 1e-6f) return 0.0f;
        float rb = (idx == 0) ? k.ring_b0 : ((idx == 1) ? k.ring_b1 : k.ring_b2);
        return rb * expf(4.0f - 1.0f / (frac * (1.0f - frac)));
    } else {
        float rr[3] = { k.ring_r0, k.ring_r1, k.ring_r2 };
        float rw[3] = { k.ring_w0, k.ring_w1, k.ring_w2 };
        float rb[3] = { k.ring_b0, k.ring_b1, k.ring_b2 };
        float sum = 0.0f;
        for (int b = 0; b < k.n_rings; b++) {
            float w = (rw[b] > 1e-4f) ? rw[b] : 1e-4f;
            float d = (r - rr[b]) / w;
            sum += rb[b] * expf(-0.5f * d * d);
        }
        return sum;
    }
}

static __host__ __device__ inline void compute_target_fractions_hd(const uint32_t *organ_type,
                                                                   const float *target_frac,
                                                                   uint32_t n_ch,
                                                                   float fracs[CFL_MAX_CH]) {
    float sum_gland = 0.0f;
    for (uint32_t c = 1u; c < n_ch; c++) {
        if (organ_type[c] == ORG_GLAND) sum_gland += target_frac[c];
    }
    float g_scale = (sum_gland > 0.45f && sum_gland > 1e-6f) ? (0.45f / sum_gland) : 1.0f;

    float sum_org = 0.0f;
    for (uint32_t c = 1u; c < n_ch; c++) {
        float tf = target_frac[c] * ((organ_type[c] == ORG_GLAND) ? g_scale : 1.0f);
        fracs[c] = tf;
        sum_org += tf;
    }
    float cap = 0.72f;
    float scale = (sum_org > cap && sum_org > 1e-6f) ? (cap / sum_org) : 1.0f;
    float used = 0.0f;
    for (uint32_t c = 1u; c < n_ch; c++) {
        fracs[c] *= scale;
        used += fracs[c];
    }
    fracs[0] = 1.0f - used;
}

static __device__ inline void compute_gland_and_basal_eff_d(const CflCudaOrgMeta &m, float alpha,
                                                            float out_eff[CFL_N_GLAND_RX],
                                                            float *out_basal_eff) {
    float role_w[CFL_N_GLAND_RX] = {0, 0, 0, 0, 0, 0};
    float tot_w = 0.0f;
    bool has_reef = false;
    bool has_pred = false;
    float w_pred = 0.0f;
    float w_other = 0.0f;

    for (uint32_t c = 1u; c < m.n_ch; c++) {
        if (!m.organ_expressed[c] || m.organ_type[c] != ORG_GLAND) continue;
        int rx = m.gland_rx[c];
        if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
        float w = m.raw_target_frac[c];
        if (w < 0.01f) w = 0.01f;

        if (rx == RX_PRED) {
            has_pred = true;
            w_pred += w;
        } else if (rx == RX_REEF) {
            w_other += 0.05f * w;
        } else {
            w_other += w;
        }

        if (rx == RX_REEF) {
            has_reef = true;
        } else {
            role_w[rx] += w;
            tot_w += w;
        }
    }

    float exp_m1 = alpha + 5.00f;
    for (int r = 0; r < CFL_N_GLAND_RX; r++) {
        if (r == RX_REEF) {
            out_eff[r] = has_reef ? 1.0f : 0.0f;
        } else if (tot_w > 1e-6f && role_w[r] > 1e-6f) {
            float share = role_w[r] / tot_w;
            out_eff[r] = powf(share, exp_m1);
        } else {
            out_eff[r] = 0.0f;
        }
    }

    /* Phase 2 obligate predator commitment floor: blocks 5% mini-jaw omnivore exploit! */
    float w_gland = w_other;
    if (has_pred) {
        float wp_eff = (w_pred < 0.25f) ? 0.25f : w_pred;
        w_gland += 1.56f * wp_eff;
    }

    if (w_gland <= 1e-6f) {
        *out_basal_eff = 1.0f;
    } else {
        const float w_basal = 0.72f;
        float share = w_basal / (w_basal + w_gland);
        *out_basal_eff = powf(share, 0.58f * alpha);
    }
}

/* =========================================================================
 * 1. Batched 2D Radix-2 FFT / IFFT Kernels (T = 64 or 128)
 * ========================================================================= */
__global__ void k_fft2d_row_fwd_r2c(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ tile_idx,
    const float * __restrict__ buf_real,
    float2 * __restrict__ buf_cplx)
{
    extern __shared__ float2 smem[];
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T;
    const uint32_t log2T = cfg.log2T;
    const uint32_t halfT = T >> 1;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t y = blockIdx.y * 4u + ty;
    const uint32_t item = blockIdx.z;
    const uint32_t t_idx = tile_idx[item];

    const uint32_t i0 = tx;
    const uint32_t i1 = tx + halfT;
    const uint32_t shift = 32u - log2T;
    const uint32_t r0 = __brev(i0) >> shift;
    const uint32_t r1 = __brev(i1) >> shift;

    const float *src_row = buf_real + ((size_t)t_idx * cfg.ttot + y * T);
    const uint32_t row_off = ty * T;
    smem[row_off + r0] = make_float2(src_row[i0], 0.0f);
    smem[row_off + r1] = make_float2(src_row[i1], 0.0f);
    __syncthreads();

    for (uint32_t s = 0; s < log2T; s++) {
        uint32_t hm = 1u << s;
        uint32_t m = hm << 1;
        uint32_t j = tx & (hm - 1u);
        uint32_t k = (tx >> s) * m;
        uint32_t idx0 = row_off + k + j;
        uint32_t idx1 = idx0 + hm;
        float ang = -2.0f * CFL_PI * (float)j / (float)m;
        float cs = cosf(ang);
        float sn = sinf(ang);
        float2 u = smem[idx0];
        float2 v = c_cmul(smem[idx1], make_float2(cs, sn));
        smem[idx0] = c_cadd(u, v);
        smem[idx1] = c_csub(u, v);
        __syncthreads();
    }

    float2 *dst_row = buf_cplx + ((size_t)t_idx * cfg.ttot + y * T);
    dst_row[i0] = smem[row_off + i0];
    dst_row[i1] = smem[row_off + i1];
}

__global__ void k_fft2d_row_c2c(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ tile_idx,
    float2 * __restrict__ buf_cplx,
    int dir)
{
    extern __shared__ float2 smem[];
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T;
    const uint32_t log2T = cfg.log2T;
    const uint32_t halfT = T >> 1;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t y = blockIdx.y * 4u + ty;
    const uint32_t item = blockIdx.z;
    const uint32_t t_idx = tile_idx[item];

    const uint32_t i0 = tx;
    const uint32_t i1 = tx + halfT;
    const uint32_t shift = 32u - log2T;
    const uint32_t r0 = __brev(i0) >> shift;
    const uint32_t r1 = __brev(i1) >> shift;

    float2 *row = buf_cplx + ((size_t)t_idx * cfg.ttot + y * T);
    const uint32_t row_off = ty * T;
    smem[row_off + r0] = row[i0];
    smem[row_off + r1] = row[i1];
    __syncthreads();

    float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;
    for (uint32_t s = 0; s < log2T; s++) {
        uint32_t hm = 1u << s;
        uint32_t m = hm << 1;
        uint32_t j = tx & (hm - 1u);
        uint32_t k = (tx >> s) * m;
        uint32_t idx0 = row_off + k + j;
        uint32_t idx1 = idx0 + hm;
        float ang = sign_ang * (float)j / (float)m;
        float cs = cosf(ang);
        float sn = sinf(ang);
        float2 u = smem[idx0];
        float2 v = c_cmul(smem[idx1], make_float2(cs, sn));
        smem[idx0] = c_cadd(u, v);
        smem[idx1] = c_csub(u, v);
        __syncthreads();
    }

    row[i0] = smem[row_off + i0];
    row[i1] = smem[row_off + i1];
}

__global__ void k_fft2d_col_c2c(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ tile_idx,
    float2 * __restrict__ buf_cplx,
    int dir)
{
    extern __shared__ float2 smem[];
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T;
    const uint32_t log2T = cfg.log2T;
    const uint32_t halfT = T >> 1;
    const uint32_t bx = threadIdx.x;
    const uint32_t by = threadIdx.y;
    const uint32_t col = blockIdx.x * 8u + bx;
    const uint32_t item = blockIdx.z;
    const uint32_t t_idx = tile_idx[item];

    const uint32_t i0 = by;
    const uint32_t i1 = by + halfT;
    const uint32_t shift = 32u - log2T;
    const uint32_t r0 = __brev(i0) >> shift;
    const uint32_t r1 = __brev(i1) >> shift;

    float2 *tile = buf_cplx + (size_t)t_idx * cfg.ttot;
    smem[r0 * 9u + bx] = tile[i0 * T + col];
    smem[r1 * 9u + bx] = tile[i1 * T + col];
    __syncthreads();

    float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;
    for (uint32_t s = 0; s < log2T; s++) {
        uint32_t hm = 1u << s;
        uint32_t m = hm << 1;
        uint32_t j = by & (hm - 1u);
        uint32_t k = (by >> s) * m;
        uint32_t idx0 = k + j;
        uint32_t idx1 = idx0 + hm;
        float ang = sign_ang * (float)j / (float)m;
        float cs = cosf(ang);
        float sn = sinf(ang);
        float2 u = smem[idx0 * 9u + bx];
        float2 v = c_cmul(smem[idx1 * 9u + bx], make_float2(cs, sn));
        smem[idx0 * 9u + bx] = c_cadd(u, v);
        smem[idx1 * 9u + bx] = c_csub(u, v);
        __syncthreads();
    }

    tile[i0 * T + col] = smem[i0 * 9u + bx];
    tile[i1 * T + col] = smem[i1 * 9u + bx];
}

__global__ void k_fft2d_col_inv_grow_U(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaConvItem * __restrict__ items,
    const float2 * __restrict__ buf_tmp,
    float * __restrict__ buf_U)
{
    extern __shared__ float2 smem[];
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T;
    const uint32_t log2T = cfg.log2T;
    const uint32_t halfT = T >> 1;
    const uint32_t bx = threadIdx.x;
    const uint32_t by = threadIdx.y;
    const uint32_t col = blockIdx.x * 8u + bx;
    const uint32_t item_idx = blockIdx.z;
    const CflCudaConvItem it = items[item_idx];

    const uint32_t i0 = by;
    const uint32_t i1 = by + halfT;
    const uint32_t shift = 32u - log2T;
    const uint32_t r0 = __brev(i0) >> shift;
    const uint32_t r1 = __brev(i1) >> shift;

    const float2 *tile = buf_tmp + (size_t)item_idx * cfg.ttot;
    smem[r0 * 9u + bx] = tile[i0 * T + col];
    smem[r1 * 9u + bx] = tile[i1 * T + col];
    __syncthreads();

    for (uint32_t s = 0; s < log2T; s++) {
        uint32_t hm = 1u << s;
        uint32_t m = hm << 1;
        uint32_t j = by & (hm - 1u);
        uint32_t k = (by >> s) * m;
        uint32_t idx0 = k + j;
        uint32_t idx1 = idx0 + hm;
        float ang = 2.0f * CFL_PI * (float)j / (float)m;
        float cs = cosf(ang);
        float sn = sinf(ang);
        float2 u = smem[idx0 * 9u + bx];
        float2 v = c_cmul(smem[idx1 * 9u + bx], make_float2(cs, sn));
        smem[idx0 * 9u + bx] = c_cadd(u, v);
        smem[idx1 * 9u + bx] = c_csub(u, v);
        __syncthreads();
    }

    const float inv_ttot = 1.0f / (float)cfg.ttot;
    float d0 = smem[i0 * 9u + bx].x * inv_ttot - it.mu;
    float d1 = smem[i1 * 9u + bx].x * inv_ttot - it.mu;
    float g0 = it.h * (2.0f * expf(-d0 * d0 * it.inv2s2) - 1.0f);
    float g1 = it.h * (2.0f * expf(-d1 * d1 * it.inv2s2) - 1.0f);

    float *u_tile = buf_U + (size_t)(it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot;
    u_tile[i0 * T + col] += g0;
    u_tile[i1 * T + col] += g1;
}

/* =========================================================================
 * 2. Step A1: Dust Cutoff, Mass Partition, m=2 Symmetry Breaking, Kernels
 * ========================================================================= */
__global__ void k_zero_occ(uint32_t *buf_occ, uint32_t wtot) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < wtot) buf_occ[gid] = 0u;
}

__global__ void k_stepA_dust_and_mass(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    float * __restrict__ buf_M_loc,
    float * __restrict__ buf_M_own,
    float * __restrict__ buf_M_sh,
    float * __restrict__ buf_M_gang,
    uint32_t * __restrict__ buf_occ)
{
    __shared__ float2 s_loc[256];
    __shared__ float2 s_pas[256];
    __shared__ float2 s_prp[256];
    __shared__ float2 s_shl[256];
    __shared__ float2 s_prd[256];
    __shared__ float2 s_rf[256];
    __shared__ float2 s_gng[256];
    __shared__ float2 s_fin[256];
    __shared__ float2 s_tnt[256];
    __shared__ float2 s_dS[256];
    __shared__ float2 s_cor[256];
    __shared__ uint32_t s_minx[256], s_maxx[256], s_miny[256], s_maxy[256];

    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;

    float2 acc_loc = make_float2(0.0f, 0.0f);
    float2 acc_pas = make_float2(0.0f, 0.0f);
    float2 acc_prp = make_float2(0.0f, 0.0f);
    float2 acc_shl = make_float2(0.0f, 0.0f);
    float2 acc_prd = make_float2(0.0f, 0.0f);
    float2 acc_rf  = make_float2(0.0f, 0.0f);
    float2 acc_gng = make_float2(0.0f, 0.0f);
    float2 acc_fin = make_float2(0.0f, 0.0f);
    float2 acc_tnt = make_float2(0.0f, 0.0f);
    float2 acc_dS  = make_float2(0.0f, 0.0f);
    float2 acc_cor = make_float2(0.0f, 0.0f);
    uint32_t lminx = T, lmaxx = 0u, lminy = T, lmaxy = 0u;

    bool any_sh_ch = false;
    bool any_rf_ch = false;
    bool any_soft_ch = false;
    bool any_fin_ch = false;
    bool any_sens_ch = false;
    for (uint32_t c = 1u; c < n_ch; c++) {
        if (!m.organ_expressed[c]) continue;
        if (m.organ_type[c] == ORG_SHELL) any_sh_ch = true;
        if (m.organ_type[c] == ORG_GANGLION || m.organ_type[c] == ORG_TOXIN || m.organ_type[c] == ORG_FIN || m.organ_type[c] == ORG_TENTACLE) any_soft_ch = true;
        if (m.organ_type[c] == ORG_GLAND && m.gland_rx[c] == RX_REEF) any_rf_ch = true;
        if (m.organ_type[c] == ORG_FIN) any_fin_ch = true;
        if (m.organ_type[c] == ORG_EYESPOT || m.organ_type[c] == ORG_GANGLION) any_sens_ch = true;
    }

    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float ml = 0.0f;
        float mp = 0.0f;
        float msh = 0.0f;
        float msoft_disc = 0.0f;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float *ac = buf_A + (size_t)(slot * CFL_MAX_CH + c) * ttot;
            float a = ac[idx];
            if (a <= 1e-8f) {
                if (a > 0.0f) {
                    acc_dS = neumaier_add(acc_dS, a);
                    ac[idx] = 0.0f;
                }
                continue;
            }
            uint32_t tp = m.organ_type[c];
            if (tp == ORG_CORE || tp == ORG_PROPULSOR) {
                ml += a;
                if (tp == ORG_CORE) acc_cor = neumaier_add(acc_cor, a);
                else                acc_prp = neumaier_add(acc_prp, a);
            } else {
                mp += a;
                if (tp == ORG_SHELL) { msh += a; acc_shl = neumaier_add(acc_shl, a); }
                else if (tp == ORG_GANGLION) { msoft_disc += 0.85f * a; acc_gng = neumaier_add(acc_gng, a); }
                else if (tp == ORG_TOXIN) { msoft_disc += 0.65f * a; }
                else if (tp == ORG_FIN) { msoft_disc += 0.65f * a; acc_fin = neumaier_add(acc_fin, a); }
                else if (tp == ORG_TENTACLE) { msoft_disc += 0.65f * a; acc_tnt = neumaier_add(acc_tnt, a); }
                else if (tp == ORG_GLAND && m.gland_rx[c] == RX_PRED) acc_prd = neumaier_add(acc_prd, a);
                else if (tp == ORG_GLAND && m.gland_rx[c] == RX_REEF) acc_rf  = neumaier_add(acc_rf, a);
            }
        }
        float m_own_px = ml + mp;
        buf_M_loc[(size_t)slot * ttot + idx] = ml;
        buf_M_own[(size_t)slot * ttot + idx] = m_own_px;
        if (any_sh_ch)   buf_M_sh[(size_t)slot * ttot + idx] = msh;
        if (any_soft_ch) buf_M_gang[(size_t)slot * ttot + idx] = msoft_disc;
        if (m_own_px > 0.0f) {
            uint32_t x = idx % T, y = idx / T;
            lminx = min(lminx, x); lmaxx = max(lmaxx, x);
            lminy = min(lminy, y); lmaxy = max(lmaxy, y);
            if (buf_occ) {
                uint32_t wx = (uint32_t)(m.ox + (int32_t)x) & cfg.maskN;
                uint32_t wy = (uint32_t)(m.oy + (int32_t)y) & cfg.maskN;
                atomicAdd(&buf_occ[wy * cfg.world_N + wx], 1u);
            }
        }
        acc_loc = neumaier_add(acc_loc, ml);
        acc_pas = neumaier_add(acc_pas, mp);
    }

    s_loc[tid] = acc_loc; s_pas[tid] = acc_pas; s_prp[tid] = acc_prp;
    s_shl[tid] = acc_shl; s_prd[tid] = acc_prd; s_rf[tid]  = acc_rf;
    s_gng[tid] = acc_gng; s_fin[tid] = acc_fin; s_tnt[tid] = acc_tnt; s_dS[tid]  = acc_dS;  s_cor[tid] = acc_cor;
    s_minx[tid] = lminx; s_maxx[tid] = lmaxx;
    s_miny[tid] = lminy; s_maxy[tid] = lmaxy;
    __syncthreads();

    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_loc[tid] = neumaier_combine(s_loc[tid], s_loc[tid + s]);
            s_pas[tid] = neumaier_combine(s_pas[tid], s_pas[tid + s]);
            s_prp[tid] = neumaier_combine(s_prp[tid], s_prp[tid + s]);
            s_shl[tid] = neumaier_combine(s_shl[tid], s_shl[tid + s]);
            s_prd[tid] = neumaier_combine(s_prd[tid], s_prd[tid + s]);
            s_rf[tid]  = neumaier_combine(s_rf[tid],  s_rf[tid + s]);
            s_gng[tid] = neumaier_combine(s_gng[tid], s_gng[tid + s]);
            s_fin[tid] = neumaier_combine(s_fin[tid], s_fin[tid + s]);
            s_tnt[tid] = neumaier_combine(s_tnt[tid], s_tnt[tid + s]);
            s_dS[tid]  = neumaier_combine(s_dS[tid],  s_dS[tid + s]);
            s_cor[tid] = neumaier_combine(s_cor[tid], s_cor[tid + s]);
            s_minx[tid] = min(s_minx[tid], s_minx[tid + s]);
            s_maxx[tid] = max(s_maxx[tid], s_maxx[tid + s]);
            s_miny[tid] = min(s_miny[tid], s_miny[tid + s]);
            s_maxy[tid] = max(s_maxy[tid], s_maxy[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        m.has_shell = (any_sh_ch ? 1u : 0u) | (any_rf_ch ? 2u : 0u) | (any_soft_ch ? 4u : 0u)
                    | (any_fin_ch ? 8u : 0u) | (any_sens_ch ? 16u : 0u);
        m.min_x = s_minx[0]; m.max_x = s_maxx[0];
        m.min_y = s_miny[0]; m.max_y = s_maxy[0];
        float m_loc_tot     = s_loc[0].x + s_loc[0].y;
        float m_pas_tot     = s_pas[0].x + s_pas[0].y;
        float m_prop_tot    = s_prp[0].x + s_prp[0].y;
        float m_shell_tot   = s_shl[0].x + s_shl[0].y;
        float m_pred_gl_tot = s_prd[0].x + s_prd[0].y;
        float m_reef_gl_tot = s_rf[0].x  + s_rf[0].y;
        float m_gang_tot    = s_gng[0].x + s_gng[0].y;
        float m_fin_tot     = s_fin[0].x + s_fin[0].y;
        float m_tent_tot    = s_tnt[0].x + s_tnt[0].y;
        float m_core_tot    = s_cor[0].x + s_cor[0].y;
        float dS_val        = s_dS[0].x  + s_dS[0].y;

        m.m_loc_tot = m_loc_tot;
        m.m_pas_tot = m_pas_tot;
        m.m_prop_tot = m_prop_tot;
        m.m_shell_tot = m_shell_tot;
        m.m_pred_gl_tot = m_pred_gl_tot;
        m.m_gang_tot = m_gang_tot;
        m.m_tent_tot = m_tent_tot;
        m.dS_org += (double)dS_val;

        float u_bite_drag = c_clampf(0.50f + 0.50f * m.nn_out2, 0.0f, 1.0f);
        float sh_mult = fmaxf(cfg.shell_drag_mult, 1.0f);
        float fin_drag_w = (cfg.enable_fin != 0u) ? 0.12f : 1.0f;
        float u_tent_c = (cfg.enable_tentacle != 0u) ? c_clampf(m.nn_out6, -1.0f, 1.0f) : 0.0f;
        float tent_drag_w = (cfg.enable_tentacle != 0u)
            ? ((u_tent_c >= 0.0f) ? (0.85f + 1.35f * u_tent_c) : (0.85f + 0.55f * u_tent_c)) : 1.0f;
        float m_pas_drag = (m_pas_tot - m_shell_tot - m_fin_tot - m_tent_tot)
                         + sh_mult * m_shell_tot + fin_drag_w * m_fin_tot + tent_drag_w * m_tent_tot;
        float u_jaw_ex = fmaxf(0.0f, u_bite_drag - 0.50f);
        float m_tot = m_loc_tot + m_pas_tot;
        float jaw_drag = (0.06f * u_bite_drag + 0.35f * u_jaw_ex) * (m_pred_gl_tot / (m_tot + 1e-6f));
        m.mu_pas = 1.0f / (1.0f + cfg.c_pas * (m_pas_drag / (m_loc_tot + 1e-6f)) + jaw_drag);
        float fin_frac = (m_tot > 1e-6f) ? (m_fin_tot / m_tot) : 0.0f;
        m.fin_eff = (cfg.enable_fin != 0u && fin_frac > 1e-6f) ? (fin_frac / (fin_frac + 0.20f)) : 0.0f;
        m.shell_frac = (m_tot > 1e-6f) ? (m_shell_tot / m_tot) : 0.0f;
        float reef_gl_frac = (m_tot > 1e-6f) ? (m_reef_gl_tot / m_tot) : 0.0f;
        m.phi_bulk = c_clampf(1.15f - 1.6f * (m.shell_frac + 2.5f * reef_gl_frac), 0.20f, 1.15f);
        m.prop_throttle = m.has_expressed_prop ? c_clampf(1.0f + 0.45f * m.nn_out0, 0.55f, 1.45f) : 1.0f;

        bool prop_oriented = (m.has_expressed_prop && m_prop_tot > 1e-6f && m.has_heading);
        bool need = false;
        bool ori = false;
        float ang = 0.0f;
        if (m.kernels_dirty) {
            need = true;
            ori = (prop_oriented && m_core_tot > 1e-6f);
            ang = ori ? atan2f(m.heading_y, m.heading_x) : 0.0f;
        } else if (prop_oriented) {
            float head_ang = atan2f(m.heading_y, m.heading_x);
            float da = fabsf(head_ang - m.last_kernel_heading_ang);
            if (da > CFL_PI) da = 2.0f * CFL_PI - da;
            if (!m.has_oriented_kernels || da > 0.11f) {
                need = true;
                ori = true;
                ang = head_ang;
            }
        } else if (m.has_oriented_kernels) {
            need = true;
            ori = false;
            ang = 0.0f;
        }
        m.needs_kernel_rebuild = need ? 1u : 0u;
        m.rebuild_oriented = ori ? 1u : 0u;
        m.rebuild_ang = ang;
    }
}

/* R3.3 Mass-conserving zero-mean m=2 quadrupolar symmetry-breaking micro-fluctuation */
__global__ void k_apply_m2_asym(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    float * __restrict__ buf_q_tmp)
{
    __shared__ double s_m[9][256];
    __shared__ float s_maxq[256];
    __shared__ float s_phi;
    __shared__ float s_c0, s_cxp, s_cyp;
    __shared__ float s_eps_use;
    __shared__ float s_rescale;
    __shared__ int s_active;

    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const float hs_m2 = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const float hs2_m2 = hs_m2 * hs_m2;
    const float R_cap_scl = fmaxf(8.0f, c_clampf(m.R, 7.0f, 15.0f)) / 8.0f;
    const float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;
    const bool cd_ok = (m.age >= (int32_t)cfg.T_mat && m.bud_cooldown == 0);
    const float m_tot_m2 = m.m_loc_tot + m.m_pas_tot;
    const bool stat_m2 = (!m.has_expressed_prop && cd_ok && m.m_loc_tot > 140.0f * hs2_m2);
    const bool swim_m2 = (m.has_expressed_prop && (cd_ok || m_tot_m2 > 1.45f * m_cap_R) && m_tot_m2 > 1.25f * m_cap_R);
    if (!cfg.enable_pde_mitosis || !(stat_m2 || swim_m2) || cfg.mitosis_asym_eps <= 0.0f) {
        if (tid == 0) {
            m.has_m2_phi = 0u;
            m.m2_phi = 0.0f;
        }
        return;
    }

    const uint32_t T = cfg.T, ttot = cfg.ttot;
    const float ctx = m.core_com_tx, cty = m.core_com_ty;
    const float inv_4hs2 = 1.0f / (4.0f * hs2_m2);
    const float eps_asym = cfg.mitosis_asym_eps;
    float *a0 = buf_A + (size_t)slot * CFL_MAX_CH * ttot;
    float *qbuf = buf_q_tmp + (size_t)slot * ttot;

    double lm_old = 0.0, lsx = 0.0, lsy = 0.0, lsxx = 0.0, lsxy = 0.0, lsyy = 0.0;
    double lcxx = 0.0, lcxy = 0.0, lcr2 = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float v = a0[idx];
        if (v > 0.0f) {
            float x = (float)(idx % T);
            float y = (float)(idx / T);
            float dx = c_torus_delta(x, ctx, (float)T);
            float dy = c_torus_delta(y, cty, (float)T);
            double dv = (double)v;
            lm_old += dv;
            lsx  += dv * (double)dx;
            lsy  += dv * (double)dy;
            lsxx += dv * (double)(dx * dx);
            lsxy += dv * (double)(dx * dy);
            lsyy += dv * (double)(dy * dy);
            lcxx += dv * (double)(dx * dx - dy * dy);
            lcxy += dv * (double)(2.0f * dx * dy);
            lcr2 += dv * (double)(dx * dx + dy * dy);
        }
    }
    s_m[0][tid] = lm_old; s_m[1][tid] = lsx;  s_m[2][tid] = lsy;
    s_m[3][tid] = lsxx;   s_m[4][tid] = lsxy; s_m[5][tid] = lsyy;
    s_m[6][tid] = lcxx;   s_m[7][tid] = lcxy; s_m[8][tid] = lcr2;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            for (int k = 0; k < 9; k++) s_m[k][tid] += s_m[k][tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double m_old = s_m[0][0];
        if (m_old > 1e-9) {
            double cxx = s_m[6][0], cxy = s_m[7][0], cr2 = s_m[8][0];
            double aniso = sqrt(cxx * cxx + cxy * cxy) / (cr2 + 1e-9);
            float phi;
            if (aniso > 0.04) {
                phi = 0.5f * atan2f((float)cxy, (float)cxx);
            } else {
                uint32_t h = m.org_id * 747796405u + 2891336453u;
                phi = (float)(h & 0xFFFFu) * (6.2831853f / 65536.0f);
            }
            s_phi = phi;
            m.has_m2_phi = 1u;
            m.m2_phi = phi;
            s_active = 1;
        } else {
            m.has_m2_phi = 0u;
            m.m2_phi = 0.0f;
            s_active = 0;
        }
    }
    __syncthreads();
    if (!s_active) return;

    const float phi = s_phi;
    double lb0 = 0.0, lb1 = 0.0, lb2 = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float v = a0[idx];
        float q = 0.0f;
        if (v > 0.0f) {
            float x = (float)(idx % T);
            float y = (float)(idx / T);
            float dx = c_torus_delta(x, ctx, (float)T);
            float dy = c_torus_delta(y, cty, (float)T);
            float r2 = dx * dx + dy * dy;
            if (r2 > 1e-12f) {
                float r_supp = fminf(1.0f, r2 * inv_4hs2);
                float ang = atan2f(dy, dx);
                q = cosf(2.0f * (ang - phi)) * r_supp;
                double dvq = (double)v * (double)q;
                lb0 += dvq;
                lb1 += dvq * (double)dx;
                lb2 += dvq * (double)dy;
            }
        }
        qbuf[idx] = q;
    }
    s_m[6][tid] = lb0; s_m[7][tid] = lb1; s_m[8][tid] = lb2;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_m[6][tid] += s_m[6][tid + s];
            s_m[7][tid] += s_m[7][tid + s];
            s_m[8][tid] += s_m[8][tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double m_old = s_m[0][0];
        double sx = s_m[1][0], sy = s_m[2][0];
        double sxx = s_m[3][0], sxy = s_m[4][0], syy = s_m[5][0];
        double b0 = s_m[6][0], b1 = s_m[7][0], b2 = s_m[8][0];

        double d00 = sxx * syy - sxy * sxy;
        double d01 = sy  * sxy - sx  * syy;
        double d02 = sx  * sxy - sy  * sxx;
        double det = m_old * d00 + sx * d01 + sy * d02;
        double c0 = b0 / m_old, cx_p = 0.0, cy_p = 0.0;
        if (fabs(det) > 1e-12 * m_old * (sxx * syy + 1.0)) {
            double inv_det = 1.0 / det;
            double i00 = d00 * inv_det, i01 = d01 * inv_det, i02 = d02 * inv_det;
            double i11 = (m_old * syy - sy * sy) * inv_det;
            double i12 = (sy * sx - m_old * sxy) * inv_det;
            double i22 = (m_old * sxx - sx * sx) * inv_det;
            c0   = i00 * b0 + i01 * b1 + i02 * b2;
            cx_p = i01 * b0 + i11 * b1 + i12 * b2;
            cy_p = i02 * b0 + i12 * b1 + i22 * b2;
        }
        s_c0  = (float)c0;
        s_cxp = (float)cx_p;
        s_cyp = (float)cy_p;
    }
    __syncthreads();

    const float c0_f = s_c0, cxp_f = s_cxp, cyp_f = s_cyp;
    float local_max_q = 0.0f;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        if (a0[idx] > 0.0f) {
            float x = (float)(idx % T);
            float y = (float)(idx / T);
            float dx = c_torus_delta(x, ctx, (float)T);
            float dy = c_torus_delta(y, cty, (float)T);
            float qe = qbuf[idx] - (c0_f + cxp_f * dx + cyp_f * dy);
            qbuf[idx] = qe;
            local_max_q = fmaxf(local_max_q, fabsf(qe));
        }
    }
    s_maxq[tid] = local_max_q;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_maxq[tid] = fmaxf(s_maxq[tid], s_maxq[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        float max_q = s_maxq[0];
        float eps_use = eps_asym;
        if (eps_use * max_q > 0.009f) eps_use = 0.009f / max_q;
        s_eps_use = eps_use;
    }
    __syncthreads();

    const float eps_use = s_eps_use;
    double lm_new = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float v = a0[idx];
        if (v > 0.0f) {
            float nv = v * (1.0f + eps_use * qbuf[idx]);
            a0[idx] = nv;
            lm_new += (double)nv;
        }
    }
    s_m[1][tid] = lm_new;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_m[1][tid] += s_m[1][tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        s_rescale = (s_m[1][0] > 1e-9) ? (float)(s_m[0][0] / s_m[1][0]) : 1.0f;
    }
    __syncthreads();

    const float rescale = s_rescale;
    if (rescale != 1.0f) {
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            if (a0[idx] > 0.0f) a0[idx] *= rescale;
        }
    }
}

__global__ void k_eval_oriented_kernel(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaKerBuildItem * __restrict__ items,
    float2 * __restrict__ buf_dst)
{
    __shared__ float2 s_sum[256];
    const uint32_t item_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    const CflCudaKerBuildItem it = items[item_idx];
    const uint32_t T = cfg.T, ttot = cfg.ttot;
    const int32_t halfT = (int32_t)(T >> 1);
    const bool use_asym = (fabsf(it.a1) > 1e-6f || fabsf(it.a2) > 1e-6f);

    float2 *dst = buf_dst + (size_t)item_idx * ttot;
    float2 acc = make_float2(0.0f, 0.0f);
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        int32_t y = (int32_t)(idx / T);
        int32_t x = (int32_t)(idx % T);
        int32_t dy = (y <= halfT) ? y : (y - (int32_t)T);
        int32_t dx = (x <= halfT) ? x : (x - (int32_t)T);
        float dist = sqrtf((float)(dx * dx + dy * dy));
        float v = eval_kernel_val_d(it.ks, dist, it.R_base);
        if (use_asym && v > 0.0f) {
            float c1 = ((float)dx * it.hx + (float)dy * it.hy) / (dist + 1e-6f);
            float c2 = 2.0f * c1 * c1 - 1.0f;
            v *= fmaxf(0.05f, 1.0f + it.a1 * c1 + it.a2 * c2);
        }
        dst[idx] = make_float2(v, 0.0f);
        acc = neumaier_add(acc, v);
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] = neumaier_combine(s_sum[tid], s_sum[tid + s]);
        __syncthreads();
    }
    float total = s_sum[0].x + s_sum[0].y;
    if (total > 1e-12f) {
        float inv = 1.0f / total;
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            dst[idx].x *= inv;
        }
    }
}

__global__ void k_copy_built_kernels(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const CflCudaKerBuildItem * __restrict__ items,
    const float2 * __restrict__ buf_built,
    float2 * __restrict__ buf_K_self,
    float2 * __restrict__ buf_K_fc,
    float2 * __restrict__ buf_K_tc)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t item_idx = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    if (idx >= cfg.ttot) return;
    const CflCudaKerBuildItem it = items[item_idx];
    float2 val = buf_built[(size_t)item_idx * cfg.ttot + idx];
    if (it.kind == 0u) {
        buf_K_self[(size_t)(it.slot * CFL_MAX_CH + it.ch) * cfg.ttot + idx] = val;
        if (idx == 0u && it.ch == 0u) {
            metas[it.slot].kernels_dirty = 0u;
            metas[it.slot].has_oriented_kernels = metas[it.slot].rebuild_oriented;
            metas[it.slot].last_kernel_heading_ang = metas[it.slot].rebuild_ang;
            metas[it.slot].needs_kernel_rebuild = 0u;
        }
    } else if (it.kind == 1u) {
        buf_K_fc[(size_t)(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;
    } else {
        buf_K_tc[(size_t)(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;
    }
}

/* =========================================================================
 * 3. Convolution & Affinity U[c] Kernels
 * ========================================================================= */
__global__ void k_zero_U(const CflCudaCfg * __restrict__ cfg_ptr, float * __restrict__ buf_U) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t slot_ch = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    if (idx >= cfg.ttot) return;
    buf_U[(size_t)slot_ch * cfg.ttot + idx] = 0.0f;
}

__global__ void k_convolve_mul(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaConvItem * __restrict__ items,
    const float2 * __restrict__ buf_A_hat,
    const float2 * __restrict__ buf_K_self,
    const float2 * __restrict__ buf_K_fc,
    const float2 * __restrict__ buf_K_tc,
    float2 * __restrict__ buf_tmp)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t item_idx = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    if (idx >= cfg.ttot) return;
    const CflCudaConvItem it = items[item_idx];
    float2 a = buf_A_hat[(size_t)(it.slot * CFL_MAX_CH + it.src_ch) * cfg.ttot + idx];
    float2 k;
    if (it.ker_kind == 0u) {
        k = buf_K_self[(size_t)(it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot + idx];
    } else if (it.ker_kind == 1u) {
        k = buf_K_fc[(size_t)(it.slot * (CFL_MAX_CH - 1) + (it.dst_ch - 1u)) * cfg.ttot + idx];
    } else {
        k = buf_K_tc[(size_t)(it.slot * (CFL_MAX_CH - 1) + (it.src_ch - 1u)) * cfg.ttot + idx];
    }
    buf_tmp[(size_t)item_idx * cfg.ttot + idx] = c_cmul(a, k);
}

__global__ void k_accum_to_core_U(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ tc_item_of_slot_ch,
    const float2 * __restrict__ buf_tmp,
    float * __restrict__ buf_U)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    if (idx >= cfg.ttot) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || !m.has_expressed_prop) return;

    const float inv_ttot = 1.0f / (float)cfg.ttot;
    float sum_u0 = 0.0f;
    for (uint32_t c = 1u; c < m.n_ch; c++) {
        uint32_t item_idx = tc_item_of_slot_ch[slot * CFL_MAX_CH + c];
        if (item_idx == 0xFFFFFFFFu) continue;
        const CflCudaKernelSpec ks = m.k_tc[c];
        float h = ks.h * m.prop_throttle;
        float inv2s2 = 1.0f / (2.0f * ks.sigma * ks.sigma);
        float d = buf_tmp[(size_t)item_idx * cfg.ttot + idx].x * inv_ttot - ks.mu;
        sum_u0 += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
    }
    buf_U[(size_t)slot * CFL_MAX_CH * cfg.ttot + idx] += sum_u0;
}

__global__ void k_pprop_mul(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ pprop_slots,
    const float2 * __restrict__ buf_A_hat,
    const float2 * __restrict__ buf_Kpol,
    float2 * __restrict__ buf_tmp)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t item_idx = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    if (idx >= cfg.ttot) return;
    uint32_t slot = pprop_slots[item_idx];
    const CflCudaOrgMeta m = metas[slot];
    float2 sum_a = make_float2(0.0f, 0.0f);
    for (uint32_t c = 1u; c < m.n_ch; c++) {
        if (m.organ_expressed[c] && m.organ_type[c] == ORG_PROPULSOR) {
            sum_a = c_cadd(sum_a, buf_A_hat[(size_t)(slot * CFL_MAX_CH + c) * cfg.ttot + idx]);
        }
    }
    buf_tmp[(size_t)item_idx * cfg.ttot + idx] = c_cmul(sum_a, buf_Kpol[idx]);
}

__global__ void k_pprop_max(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ pprop_slots,
    const float2 * __restrict__ buf_tmp)
{
    __shared__ float smax[256];
    uint32_t item_idx = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t slot = pprop_slots[item_idx];
    const uint32_t ttot = cfg.ttot;
    const float inv_ttot = 1.0f / (float)ttot;
    const float2 *src = buf_tmp + (size_t)item_idx * ttot;
    float mx = 0.0f;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float pv = src[idx].x * inv_ttot;
        if (pv > mx) mx = pv;
    }
    smax[tid] = mx;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = fmaxf(smax[tid], smax[tid + s]);
        __syncthreads();
    }
    if (tid == 0) metas[slot].p_prop_max = smax[0];
}

__global__ void k_passive_fields_and_seg(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ slot_to_pprop_item,
    const float2 * __restrict__ buf_tmp_pprop,
    const float * __restrict__ buf_A,
    const float * __restrict__ buf_M_loc,
    const float * __restrict__ buf_M_own,
    float * __restrict__ buf_U)
{
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T;
    if (x >= T || y >= T) return;

    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || !m.has_expressed_pas) return;

    const uint32_t ttot = cfg.ttot;
    const uint32_t maskT = cfg.maskT;
    const uint32_t idx = y * T + x;

    float pv = 0.0f;
    uint32_t pitem = slot_to_pprop_item[slot];
    if (pitem != 0xFFFFFFFFu) {
        pv = fmaxf(0.0f, buf_tmp_pprop[(size_t)pitem * ttot + idx].x / (float)ttot);
        if (m.p_prop_max > 1e-5f) pv /= m.p_prop_max;
    }

    float plat = 0.0f;
    bool do_plat = (m.has_expressed_prop && m.has_heading);
    if (do_plat) {
        float lx = -m.heading_y;
        float ly =  m.heading_x;
        float inv_R = 1.0f / ((m.R > 1.0f ? m.R : 10.0f) * cfg.hd_scale);
        float inv_2w2 = 1.0f / (2.0f * 0.28f * 0.28f);
        float dx = c_torus_delta((float)x, m.core_com_tx, (float)T);
        float dy = c_torus_delta((float)y, m.core_com_ty, (float)T);
        float d_lat = fabsf(dx * lx + dy * ly) * inv_R;
        float dd = d_lat - 0.55f;
        plat = expf(-dd * dd * inv_2w2);
    }

    float bseg = cfg.beta_seg;
    bool do_bseg = (bseg > 1e-6f);
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    uint32_t i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;
    uint32_t i10 = y  * T + xm, i11 = idx,        i12 = y  * T + xp;
    uint32_t i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;

    float ml00=0, ml01=0, ml02=0, ml10=0, ml11=0, ml12=0, ml20=0, ml21=0, ml22=0;
    float mo00=0, mo01=0, mo02=0, mo10=0, mo11=0, mo12=0, mo20=0, mo21=0, mo22=0;
    if (do_bseg) {
        const float *ML = buf_M_loc + (size_t)slot * ttot;
        const float *MO = buf_M_own + (size_t)slot * ttot;
        ml00 = ML[i00]; ml01 = ML[i01]; ml02 = ML[i02];
        ml10 = ML[i10]; ml11 = ML[i11]; ml12 = ML[i12];
        ml20 = ML[i20]; ml21 = ML[i21]; ml22 = ML[i22];
        mo00 = MO[i00]; mo01 = MO[i01]; mo02 = MO[i02];
        mo10 = MO[i10]; mo11 = MO[i11]; mo12 = MO[i12];
        mo20 = MO[i20]; mo21 = MO[i21]; mo22 = MO[i22];
    }

    const float inv16 = 1.0f / 16.0f;
    for (uint32_t c = 1u; c < m.n_ch; c++) {
        if (!m.organ_expressed[c] || m.organ_type[c] == ORG_PROPULSOR) continue;
        float du = 0.0f;
        if (pitem != 0xFFFFFFFFu && fabsf(m.h_from_prop[c]) > 1e-6f) {
            du += m.h_from_prop[c] * pv;
        }
        if (do_plat && fabsf(m.h_bilat[c]) > 1e-6f) {
            du += m.h_bilat[c] * plat;
        }
        if (do_bseg) {
            const float *AC = buf_A + (size_t)(slot * CFL_MAX_CH + c) * ttot;
            float t00 = ml00 + 0.48f * fmaxf(0.0f, mo00 - ml00 - AC[i00]);
            float t01 = ml01 + 0.48f * fmaxf(0.0f, mo01 - ml01 - AC[i01]);
            float t02 = ml02 + 0.48f * fmaxf(0.0f, mo02 - ml02 - AC[i02]);
            float t10 = ml10 + 0.48f * fmaxf(0.0f, mo10 - ml10 - AC[i10]);
            float t11 = ml11 + 0.48f * fmaxf(0.0f, mo11 - ml11 - AC[i11]);
            float t12 = ml12 + 0.48f * fmaxf(0.0f, mo12 - ml12 - AC[i12]);
            float t20 = ml20 + 0.48f * fmaxf(0.0f, mo20 - ml20 - AC[i20]);
            float t21 = ml21 + 0.48f * fmaxf(0.0f, mo21 - ml21 - AC[i21]);
            float t22 = ml22 + 0.48f * fmaxf(0.0f, mo22 - ml22 - AC[i22]);
            float sm = (t00 + 2.0f * t01 + t02 +
                        2.0f * t10 + 4.0f * t11 + 2.0f * t12 +
                        t20 + 2.0f * t21 + t22) * inv16;
            du -= bseg * sm;
        }
        if (du != 0.0f) {
            buf_U[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx] += du;
        }
    }
}

/* =========================================================================
 * 4. Steric & Collision Pre-Pass (v3.0 Decoupled o_eff & col_pre + Smooth + Sobel)
 * ========================================================================= */
__global__ void k_mark_jaw_reach(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ biting_slots,
    const float * __restrict__ buf_A,
    uint8_t * __restrict__ buf_jaw_mask)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t item_idx = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    uint32_t slot = biting_slots[item_idx];
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive) return;
    uint32_t ttot = cfg.ttot, maskT = cfg.maskT;
    uint8_t reach = 0;
    for (int dy = -2; dy <= 2 && !reach; dy++) {
        uint32_t py = (uint32_t)((int32_t)y + dy) & maskT;
        for (int dx = -2; dx <= 2; dx++) {
            if (dx * dx + dy * dy > 6) continue;
            uint32_t px = (uint32_t)((int32_t)x + dx) & maskT;
            uint32_t pidx = py * T + px;
            for (uint32_t c = 1u; c < m.n_ch; c++) {
                if (m.organ_expressed[c] && m.organ_type[c] == ORG_GLAND && m.gland_rx[c] == RX_PRED) {
                    if (buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + pidx] > 1e-4f) {
                        reach = 1;
                        break;
                    }
                }
            }
            if (reach) break;
        }
    }
    buf_jaw_mask[(size_t)slot * ttot + y * T + x] = reach;
}

__global__ void k_steric_pre(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const CflCudaNbr * __restrict__ nbrs,
    const float * __restrict__ buf_M_own,
    const float * __restrict__ buf_M_sh,
    const float * __restrict__ buf_M_gang,
    const uint8_t * __restrict__ buf_jaw_mask,
    const uint32_t * __restrict__ buf_occ,
    float * __restrict__ buf_o_eff,
    float * __restrict__ buf_col_pre)
{
    uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ty = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (tx >= T || ty >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || m.nbr_count == 0u) return;

    uint32_t ttot = cfg.ttot, maskN = cfg.maskN;
    uint32_t idx = ty * T + tx;

    float m_own = buf_M_own[(size_t)slot * ttot + idx];
    uint32_t wx = (uint32_t)(m.ox + (int32_t)tx) & maskN;
    uint32_t wy = (uint32_t)(m.oy + (int32_t)ty) & maskN;
    uint32_t occ = buf_occ[wy * cfg.world_N + wx];
    if (occ == 0u || (m_own > 1e-8f && occ <= 1u)) {
        buf_o_eff[(size_t)slot * ttot + idx] = 0.0f;
        buf_col_pre[(size_t)slot * ttot + idx] = 0.0f;
        return;
    }

    float o_kin = 0.0f, col_sum = 0.0f;
    const float ksh = cfg.kappa_sh;
    const float col_thresh = cfg.col_a_thresh;

    for (uint32_t k = 0u; k < m.nbr_count; k++) {
        CflCudaNbr nb_info = nbrs[m.nbr_offset + k];
        uint32_t j = nb_info.nb_slot;
        const CflCudaOrgMeta nb = metas[j];
        uint32_t ntx = (wx - (uint32_t)nb.ox) & maskN;
        uint32_t nty = (wy - (uint32_t)nb.oy) & maskN;
        if (ntx < nb.min_x || ntx > nb.max_x || nty < nb.min_y || nty > nb.max_y) continue;
        uint32_t nidx = nty * T + ntx;
        float mj = buf_M_own[(size_t)j * ttot + nidx];
        if (mj <= 1e-8f) continue;
        float msh_j    = (nb.has_shell & 1u) ? buf_M_sh[(size_t)j * ttot + nidx] : 0.0f;
        float msoft_disc_j = (nb.has_shell & 4u) ? buf_M_gang[(size_t)j * ttot + nidx] : 0.0f;
        float mj_solid = fmaxf(0.0f, mj - msoft_disc_j);
        float mj_col   = fmaxf(0.0f, mj_solid - col_thresh);
        if (nb_info.is_kin) {
            o_kin += mj;
            col_sum += mj_col;
        } else {
            float sh_w = (1.0f + ksh) * fmaxf(0.0f, msh_j - 0.5f * col_thresh);
            float soft_col = fmaxf(0.0f, mj_col - msh_j);
            bool jaw_reach = (nb_info.is_biting && !m.pred_engulf && buf_jaw_mask[(size_t)j * ttot + nidx] != 0);
            if (m.pred_engulf || jaw_reach) col_sum += 0.12f * soft_col + sh_w;
            else                            col_sum += soft_col + sh_w;
        }
    }
    buf_o_eff[(size_t)slot * ttot + idx] = o_kin;
    buf_col_pre[(size_t)slot * ttot + idx] = col_sum;
}

__global__ void k_smooth_gauss3_pass1(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ src,
    float * __restrict__ dst)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || !m.has_o_eff_pre) return;

    uint32_t maskT = cfg.maskT, ttot = cfg.ttot;
    const float *s = src + (size_t)slot * ttot;
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    float val = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
                 2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
                 s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
    dst[(size_t)slot * ttot + y * T + x] = val;
}

__global__ void k_smooth_gauss3_pass2_tilde(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ o_tmp,
    const float * __restrict__ buf_M_loc,
    const float * __restrict__ buf_M_own,
    float * __restrict__ buf_M_tilde_loc,
    float * __restrict__ buf_M_tilde_full)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive) return;

    uint32_t ttot = cfg.ttot;
    uint32_t idx = y * T + x;
    float o_sm = 0.0f;
    if (m.has_o_eff_pre) {
        uint32_t maskT = cfg.maskT;
        const float *s = o_tmp + (size_t)slot * ttot;
        uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
        uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
        o_sm = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
                2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
                s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
    }
    buf_M_tilde_loc[(size_t)slot * ttot + idx]  = buf_M_loc[(size_t)slot * ttot + idx] + o_sm;
    buf_M_tilde_full[(size_t)slot * ttot + idx] = buf_M_own[(size_t)slot * ttot + idx] + o_sm;
}

__global__ void k_smooth_gauss3_pass2_col(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ col_tmp,
    float * __restrict__ buf_smooth_col)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || !m.has_col_pre) return;

    uint32_t ttot = cfg.ttot, maskT = cfg.maskT;
    const float *s = col_tmp + (size_t)slot * ttot;
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    buf_smooth_col[(size_t)slot * ttot + y * T + x] =
        (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
         2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
         s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
}

static __device__ inline float gs3_at(const float *s, uint32_t x, uint32_t y, uint32_t T, uint32_t maskT) {
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    return (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
            2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
            s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
}

__global__ void k_sobel_steric(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_M_tilde_loc,
    const float * __restrict__ buf_M_tilde_full,
    float2 * __restrict__ buf_gm_loc,
    float2 * __restrict__ buf_gm_full)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive) return;

    uint32_t maskT = cfg.maskT, ttot = cfg.ttot;
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;

    const float *f = buf_M_tilde_loc + (size_t)slot * ttot;
    float f00, f01, f02, f10, f12, f20, f21, f22;
    if (cfg.smooth_steric_field != 0u) {
        f00 = gs3_at(f, xm, ym, T, maskT); f01 = gs3_at(f, x, ym, T, maskT); f02 = gs3_at(f, xp, ym, T, maskT);
        f10 = gs3_at(f, xm, y,  T, maskT);                                   f12 = gs3_at(f, xp, y,  T, maskT);
        f20 = gs3_at(f, xm, yp, T, maskT); f21 = gs3_at(f, x, yp, T, maskT); f22 = gs3_at(f, xp, yp, T, maskT);
    } else {
        f00 = f[ym * T + xm]; f01 = f[ym * T + x]; f02 = f[ym * T + xp];
        f10 = f[y  * T + xm];                      f12 = f[y  * T + xp];
        f20 = f[yp * T + xm]; f21 = f[yp * T + x]; f22 = f[yp * T + xp];
    }
    float gx = ((f02 + 2.0f * f12 + f22) - (f00 + 2.0f * f10 + f20)) * 0.125f;
    float gy = ((f20 + 2.0f * f21 + f22) - (f00 + 2.0f * f01 + f02)) * 0.125f;
    buf_gm_loc[(size_t)slot * ttot + y * T + x] = make_float2(gx, gy);

    if (m.has_expressed_pas) {
        const float *ff = buf_M_tilde_full + (size_t)slot * ttot;
        float g00, g01, g02, g10, g12, g20, g21, g22;
        if (cfg.smooth_steric_field != 0u) {
            g00 = gs3_at(ff, xm, ym, T, maskT); g01 = gs3_at(ff, x, ym, T, maskT); g02 = gs3_at(ff, xp, ym, T, maskT);
            g10 = gs3_at(ff, xm, y,  T, maskT);                                    g12 = gs3_at(ff, xp, y,  T, maskT);
            g20 = gs3_at(ff, xm, yp, T, maskT); g21 = gs3_at(ff, x, yp, T, maskT); g22 = gs3_at(ff, xp, yp, T, maskT);
        } else {
            g00 = ff[ym * T + xm]; g01 = ff[ym * T + x]; g02 = ff[ym * T + xp];
            g10 = ff[y  * T + xm];                       g12 = ff[y  * T + xp];
            g20 = ff[yp * T + xm]; g21 = ff[yp * T + x]; g22 = ff[yp * T + xp];
        }
        float fgx = ((g02 + 2.0f * g12 + g22) - (g00 + 2.0f * g10 + g20)) * 0.125f;
        float fgy = ((g20 + 2.0f * g21 + g22) - (g00 + 2.0f * g01 + g02)) * 0.125f;
        buf_gm_full[(size_t)slot * ttot + y * T + x] = make_float2(fgx, fgy);
    }
}

__global__ void k_sobel_col(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_smooth_col,
    float2 * __restrict__ buf_gcol)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta m = metas[slot];
    if (!m.alive || !m.has_col_pre) return;

    uint32_t maskT = cfg.maskT, ttot = cfg.ttot;
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    const float *f = buf_smooth_col + (size_t)slot * ttot;
    float f00 = f[ym * T + xm], f01 = f[ym * T + x], f02 = f[ym * T + xp];
    float f10 = f[y  * T + xm],                      f12 = f[y  * T + xp];
    float f20 = f[yp * T + xm], f21 = f[yp * T + x], f22 = f[yp * T + xp];
    float gx = ((f02 + 2.0f * f12 + f22) - (f00 + 2.0f * f10 + f20)) * 0.125f;
    float gy = ((f20 + 2.0f * f21 + f22) - (f00 + 2.0f * f01 + f02)) * 0.125f;
    buf_gcol[(size_t)slot * ttot + y * T + x] = make_float2(gx, gy);
}

/* =========================================================================
 * 5. F_rot & m=2 Extensile Flow Reduction (Zero-Net-Thrust)
 * ========================================================================= */
__global__ void k_frot_com_and_compute(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_M_loc,
    const float * __restrict__ buf_M_own,
    const float * __restrict__ buf_M_sh,
    const float * __restrict__ buf_A,
    float2 * __restrict__ buf_frot)
{
    __shared__ float2 s_lx[256];
    __shared__ float2 s_ly[256];
    __shared__ float2 s_lm[256];

    uint32_t slot = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const float hs_m2 = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const float hs2_m2 = hs_m2 * hs_m2;
    const float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;
    const float fin_eff = m.fin_eff;
    float mu_pas_eff = m.mu_pas;
    const uint32_t T = cfg.T, ttot = cfg.ttot;
    const float *ML = buf_M_loc + (size_t)slot * ttot;
    const float *MO = buf_M_own + (size_t)slot * ttot;
    const float *MS = buf_M_sh  + (size_t)slot * ttot;
    float2 *frot = buf_frot + (size_t)slot * ttot;

    float ell_yaw = 0.0f;
    float form_ex = 0.0f;
    float mu_hydro = 1.0f;
    float u_yaw = 0.0f;
    float cx = 0.0f, cy = 0.0f, lm = 0.0f;
    if (m.has_expressed_prop && m.m_loc_tot > 1e-6f) {
        float2 ax = make_float2(0.0f, 0.0f), ay = make_float2(0.0f, 0.0f), am = make_float2(0.0f, 0.0f);
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float ml = ML[idx];
            if (ml <= 0.0f) continue;
            float x = (float)(idx % T);
            float y = (float)(idx / T);
            ax = neumaier_add(ax, ml * x);
            ay = neumaier_add(ay, ml * y);
            am = neumaier_add(am, ml);
        }
        s_lx[tid] = ax; s_ly[tid] = ay; s_lm[tid] = am;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
            }
            __syncthreads();
        }
        lm = s_lm[0].x + s_lm[0].y;
        if (lm > 1e-9f) {
            cx = (s_lx[0].x + s_lx[0].y) / lm;
            cy = (s_ly[0].x + s_ly[0].y) / lm;
            if (m.has_heading != 0u && cfg.enable_hydro_shape != 0u) {
                float R_eff = (m.R > 1.0f ? m.R : 8.0f) * hs_m2;
                float hx = m.heading_x, hy = m.heading_y;
                float lx = -hy, ly = hx;
                float sh_m = fmaxf(cfg.shell_drag_mult, 1.0f);
                bool has_sh = (m.has_shell & 1u) != 0u;
                bool has_fin = (cfg.enable_fin != 0u) && ((m.has_shell & 8u) != 0u);
                bool has_sens = (m.has_shell & 16u) != 0u;
                uint32_t n_ch = m.n_ch;
                float2 an1 = make_float2(0.0f, 0.0f), an2 = make_float2(0.0f, 0.0f), adl = make_float2(0.0f, 0.0f);
                float2 axp = make_float2(0.0f, 0.0f), avp = make_float2(0.0f, 0.0f), adp = make_float2(0.0f, 0.0f);
                float2 avl = make_float2(0.0f, 0.0f), adr = make_float2(0.0f, 0.0f);
                for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
                    float mo = MO[idx];
                    if (mo <= 0.0f) continue;
                    float msh = has_sh ? MS[idx] : 0.0f;
                    float mfin = 0.0f, msens = 0.0f;
                    if (has_fin || has_sens) {
                        for (uint32_t c = 1u; c < n_ch; c++) {
                            if (!m.organ_expressed[c]) continue;
                            uint32_t tp = m.organ_type[c];
                            if (tp == ORG_FIN && has_fin) mfin += buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
                            else if (tp == ORG_EYESPOT || tp == ORG_GANGLION) msens += buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
                        }
                    }
                    float m_hull = mo - msens;
                    if (m_hull <= 1e-7f) continue;
                    float m_base = fmaxf(0.0f, m_hull - msh - mfin);
                    float wd_lat  = m_base + sh_m * msh + 2.20f * mfin;
                    float wd_par  = m_base + sh_m * msh + 1.00f * mfin;
                    float wd_perp = m_base + sh_m * msh + 0.15f * mfin;
                    float dx = (float)(idx % T) - cx;
                    float dy = (float)(idx / T) - cy;
                    float rp = dx * hx + dy * hy;
                    float yl = dx * lx + dy * ly;
                    an1 = neumaier_add(an1, wd_lat  * yl);
                    an2 = neumaier_add(an2, wd_lat  * yl * fabsf(yl));
                    adl = neumaier_add(adl, wd_lat);
                    axp = neumaier_add(axp, wd_lat  * rp);
                    avp = neumaier_add(avp, wd_par  * rp * rp);
                    adp = neumaier_add(adp, wd_par);
                    avl = neumaier_add(avl, wd_perp * yl * yl);
                    adr = neumaier_add(adr, wd_perp);
                }
                s_lx[tid] = an1; s_ly[tid] = an2; s_lm[tid] = adl;
                __syncthreads();
                for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
                    }
                    __syncthreads();
                }
                float num1_v  = s_lx[0].x + s_lx[0].y;
                float num2_v  = s_ly[0].x + s_ly[0].y;
                float den_lat = s_lm[0].x + s_lm[0].y;
                __syncthreads();
                s_lx[tid] = axp; s_ly[tid] = avp; s_lm[tid] = adp;
                __syncthreads();
                for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
                    }
                    __syncthreads();
                }
                float sum_xp  = s_lx[0].x + s_lx[0].y;
                float var_par = s_ly[0].x + s_ly[0].y;
                float den_par = s_lm[0].x + s_lm[0].y;
                __syncthreads();
                s_lx[tid] = avl; s_ly[tid] = adr;
                __syncthreads();
                for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                    }
                    __syncthreads();
                }
                float var_perp = s_lx[0].x + s_lx[0].y;
                float den_perp = s_ly[0].x + s_ly[0].y;
                if (den_lat > 1e-6f && den_par > 1e-6f && den_perp > 1e-6f) {
                    float ell1 = num1_v / (den_lat * R_eff);
                    float ell2 = num2_v / (den_lat * R_eff * R_eff);
                    ell_yaw = c_clampf(ell1 + 0.65f * ell2, -1.0f, 1.0f);
                    float x_cp = c_clampf(sum_xp / (den_lat * R_eff), -1.0f, 1.0f);
                    float stab_mult = c_clampf(1.0f + 0.50f * x_cp, 0.55f, 1.45f);
                    if (cfg.kappa_yaw > 0.0f) {
                        u_yaw = c_clampf(cfg.kappa_yaw * stab_mult * m.last_swim_fwd * ell_yaw, -1.25f, 1.25f);
                    }
                    float fineness = c_clampf(sqrtf((var_perp / den_perp + 1.0f) / (var_par / den_par + 1.0f)), 0.30f, 3.0f);
                    form_ex = fmaxf(0.0f, fineness - 0.60f);
                    if (cfg.k_form > 0.0f && form_ex > 0.0f) {
                        mu_hydro = 1.0f / (1.0f + cfg.k_form * form_ex);
                    }
                    if (fin_eff > 1e-6f) {
                        float sym_f = fmaxf(0.0f, 1.0f - fabsf(ell_yaw));
                        mu_pas_eff = fminf(1.0f,  mu_pas_eff * (1.0f + 0.35f * fin_eff * sym_f));
                        mu_hydro   = fminf(1.42f, mu_hydro   * (1.0f + 0.68f * fin_eff * sym_f));
                    }
                }
            }
        }
    }
    if (tid == 0) {
        m.ell_yaw = ell_yaw;
        m.form_ex = form_ex;
        m.mu_hydro = mu_hydro;
        m.mu_pas = mu_pas_eff;
    }
    const float u_rot = u_turn * (1.0f + 0.65f * fin_eff) + u_yaw;
    const bool do_rot = (m.has_expressed_prop && fabsf(u_rot) > 1e-5f && lm > 1e-9f);
    const float R_cap_scl = fmaxf(8.0f, c_clampf(m.R, 7.0f, 15.0f)) / 8.0f;
    const float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;
    const float m_ext_trig  = m.has_expressed_prop ? (1.35f * m_cap_R) : (185.0f * hs2_m2);
    const float m_check_ext = m.has_expressed_prop ? (m.m_loc_tot + m.m_pas_tot) : m.m_loc_tot;
    const bool do_ext = (m.has_m2_phi != 0u && m_check_ext > m_ext_trig);

    if (!do_rot && !do_ext) {
        if (tid == 0) m.has_rot = 0u;
        return;
    }

    float off_rx = 0.0f, off_ry = 0.0f;
    if (do_rot) {
        float prop_ratio = m.m_prop_tot / (m.m_loc_tot + 1e-6f);
        float gain = cfg.kappa_turn * u_rot * prop_ratio * mu_pas_eff;
        float max_frot = cfg.max_rot_disp / cfg.dt;

        float2 afx = make_float2(0.0f, 0.0f), afy = make_float2(0.0f, 0.0f);
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float rx = (float)(idx % T) - cx;
            float ry = (float)(idx / T) - cy;
            float r = sqrtf(rx * rx + ry * ry);
            float inv = 1.0f / (r + 3.0f);
            float fx = -ry * inv * gain;
            float fy =  rx * inv * gain;
            float fn = sqrtf(fx * fx + fy * fy);
            if (fn > max_frot) {
                float sc = max_frot / fn;
                fx *= sc; fy *= sc;
            }
            frot[idx] = make_float2(fx, fy);
            float ml = ML[idx];
            afx = neumaier_add(afx, ml * fx);
            afy = neumaier_add(afy, ml * fy);
        }
        s_lx[tid] = afx; s_ly[tid] = afy;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
            }
            __syncthreads();
        }
        off_rx = (s_lx[0].x + s_lx[0].y) / lm;
        off_ry = (s_ly[0].x + s_ly[0].y) / lm;
        __syncthreads();
    }
    float off_ex = 0.0f, off_ey = 0.0f;
    if (do_ext) {
        /* m=2 extensile flow (pure C=1 PDE cleavage + overstuffed swimmer cleavage) */
        float ramp_den = m.has_expressed_prop ? (50.0f * (R_cap_scl * R_cap_scl) * hs2_m2) : (50.0f * hs2_m2);
        float ext_amp = (m.has_expressed_prop ? 0.35f : 0.25f) * c_clampf((m_check_ext - m_ext_trig) / ramp_den, 0.0f, 1.0f);
        float cphi = cosf(m.m2_phi), sphi = sinf(m.m2_phi);
        float ctx = m.core_com_tx, cty = m.core_com_ty;
        float max_fext = 0.6f * cfg.max_rot_disp / cfg.dt;

        float2 afx = make_float2(0.0f, 0.0f), afy = make_float2(0.0f, 0.0f), alm = make_float2(0.0f, 0.0f);
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float ml = ML[idx];
            if (ml <= 0.0f) {
                if (!do_rot) frot[idx] = make_float2(0.0f, 0.0f);
                continue;
            }
            float dx = c_torus_delta((float)(idx % T), ctx, (float)T);
            float dy = c_torus_delta((float)(idx / T), cty, (float)T);
            float x_par = dx * cphi + dy * sphi;
            float y_perp = -dx * sphi + dy * cphi;
            float fx = ext_amp * (x_par * cphi + y_perp * sphi);
            float fy = ext_amp * (x_par * sphi - y_perp * cphi);
            float fn = sqrtf(fx * fx + fy * fy);
            if (fn > max_fext) {
                float s = max_fext / fn;
                fx *= s; fy *= s;
            }
            if (do_rot) {
                float2 prev = frot[idx];
                frot[idx] = make_float2(prev.x + fx, prev.y + fy);
            } else {
                frot[idx] = make_float2(fx, fy);
            }
            afx = neumaier_add(afx, ml * fx);
            afy = neumaier_add(afy, ml * fy);
            alm = neumaier_add(alm, ml);
        }
        s_lx[tid] = afx; s_ly[tid] = afy; s_lm[tid] = alm;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
            }
            __syncthreads();
        }
        float lm_e = s_lm[0].x + s_lm[0].y;
        if (lm_e > 1e-9f) {
            off_ex = (s_lx[0].x + s_lx[0].y) / lm_e;
            off_ey = (s_ly[0].x + s_ly[0].y) / lm_e;
        }
    }
    if (tid == 0) {
        m.has_rot = 1u;
        if (do_rot) {
            m.loc_cx = cx;
            m.loc_cy = cy;
        }
        m.frot_off_x = off_rx + off_ex;
        m.frot_off_y = off_ry + off_ey;
    }
}

/* =========================================================================
 * 6. Flow Displacements (Step a-d Coherent v_col) & Gather Reintegration
 * ========================================================================= */
static __device__ inline float2 sobel_u_at(const float *U, uint32_t x, uint32_t y, uint32_t T, uint32_t maskT) {
    uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    float tl = U[ym * T + xm], tc = U[ym * T + x], tr = U[ym * T + xp];
    float ml = U[y  * T + xm],                    mr = U[y  * T + xp];
    float bl = U[yp * T + xm], bc = U[yp * T + x], br = U[yp * T + xp];
    return make_float2(((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f,
                       ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f);
}

__global__ void k_flow_disp_core(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    const float * __restrict__ buf_U,
    const float * __restrict__ buf_M_tilde_loc,
    const float2 * __restrict__ buf_gm_loc,
    const float2 * __restrict__ buf_gcol,
    const float2 * __restrict__ buf_frot,
    const float * __restrict__ w_u_bg_x,
    const float * __restrict__ w_u_bg_y,
    const float * __restrict__ w_B,
    const float * __restrict__ w_B_wall_gx,
    const float * __restrict__ w_B_wall_gy,
    float2 * __restrict__ buf_disp)
{
    __shared__ float2 s_sx[256], s_sy[256], s_sm[256];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT;
    const uint32_t N = cfg.world_N, maskN = cfg.maskN;
    const float dt = cfg.dt, max_disp = cfg.max_disp;
    const float fscale = m.flow_scale * cfg.hd_scale;
    const float rscale = cfg.disable_steric ? 0.0f : (m.rep_scale * cfg.rep_scale_mult * cfg.hd_scale);
    const float th_eff = m.theta_A * cfg.theta_A_mult;
    const float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);
    const float n_st = m.n_steric;
    const bool no_st = (cfg.disable_steric != 0u);
    const bool has_col = (!no_st && m.has_col_pre != 0u);
    const float max_dt_vcol = cfg.col_max_frac * max_disp;
    const bool reef_on = (cfg.enable_reef != 0u);
    const bool is_reef_builder = (m.has_shell & 2u) != 0u;
    const float wall_coef = is_reef_builder ? 0.20f : -m.phi_bulk;

    const float *A0 = buf_A + (size_t)slot * CFL_MAX_CH * ttot;
    const float *U0 = buf_U + (size_t)slot * CFL_MAX_CH * ttot;
    const float *MT = buf_M_tilde_loc + (size_t)slot * ttot;
    const float2 *GM = buf_gm_loc + (size_t)slot * ttot;
    const float2 *GC = buf_gcol + (size_t)slot * ttot;
    const float2 *FR = buf_frot + (size_t)slot * ttot;
    float2 *D0 = buf_disp + (size_t)slot * CFL_MAX_CH * ttot;

    float2 asx = make_float2(0.0f, 0.0f), asy = make_float2(0.0f, 0.0f), asm_m = make_float2(0.0f, 0.0f);
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float m_cell = A0[idx];
        if (m_cell <= 1e-8f) {
            D0[idx] = make_float2(0.0f, 0.0f);
            continue;
        }
        uint32_t x = idx % T, y = idx / T;
        float alpha = 0.0f;
        if (!no_st) {
            float r = MT[idx] * inv_th;
            alpha = (r >= 1.0f) ? 1.0f : ((r > 0.0f) ? powf(r, n_st) : 0.0f);
        }
        uint32_t wx = (uint32_t)(m.ox + (int32_t)x) & maskN;
        uint32_t wy = (uint32_t)(m.oy + (int32_t)y) & maskN;
        uint32_t wi = wy * N + wx;

        float mu_drag = 1.0f, fwx = 0.0f, fwy = 0.0f;
        if (reef_on) {
            float bv = w_B[wi];
            if (bv > cfg.B_crit) {
                mu_drag = 1.0f / (1.0f + cfg.c_visc_reef * m.phi_bulk * (bv - cfg.B_crit));
            }
            fwx = wall_coef * cfg.kappa_wall * w_B_wall_gx[wi];
            fwy = wall_coef * cfg.kappa_wall * w_B_wall_gy[wi];
        }

        float2 gu = sobel_u_at(U0, x, y, T, maskT);
        float2 gm = GM[idx];
        float mob = mu_drag * m.mu_pas * m.mu_hydro;
        float fx = mob * ((1.0f - alpha) * fscale * gu.x - alpha * rscale * gm.x + fwx);
        float fy = mob * ((1.0f - alpha) * fscale * gu.y - alpha * rscale * gm.y + fwy);
        if (m.has_rot) {
            float2 fr = FR[idx];
            fx += (fr.x - m.frot_off_x);
            fy += (fr.y - m.frot_off_y);
        }

        /* Step (a): Coherent inter-ID v_col(x,y) clamped <= col_max_frac * max_disp */
        float dt_vcx = 0.0f, dt_vcy = 0.0f;
        if (has_col) {
            float2 gc = GC[idx];
            dt_vcx = -dt * cfg.k_col * gc.x;
            dt_vcy = -dt * cfg.k_col * gc.y;
            float vc2 = dt_vcx * dt_vcx + dt_vcy * dt_vcy;
            if (vc2 > max_dt_vcol * max_dt_vcol) {
                float sc_v = max_dt_vcol / sqrtf(vc2);
                dt_vcx *= sc_v;
                dt_vcy *= sc_v;
            }
        }

        /* Step (b): Swimming displacement (excluding v_col) clamped to max_disp */
        float dx_swim_rel = dt * fx;
        float dy_swim_rel = dt * fy;
        float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;
        if (d2_swim > max_disp * max_disp) {
            float sc = max_disp / sqrtf(d2_swim);
            dx_swim_rel *= sc; dy_swim_rel *= sc;
        }

        /* Step (c): Add dt * v_col coherently */
        float dx_rel_tot = dx_swim_rel + dt_vcx;
        float dy_rel_tot = dy_swim_rel + dt_vcy;

        /* Step (d): Add grapple, anchored background flow and apply hard_cap = 1.90f */
        float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;
        float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;
        float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;
        float dx = dx_rel_tot + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];
        float dy = dy_rel_tot + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];
        float d2_tot = dx * dx + dy * dy;
        float hard_cap = 1.90f;
        if (d2_tot > hard_cap * hard_cap) {
            float sc = hard_cap / sqrtf(d2_tot);
            dx *= sc; dy *= sc;
        }
        D0[idx] = make_float2(dx, dy);
        asx = neumaier_add(asx, m_cell * dx_swim_rel);
        asy = neumaier_add(asy, m_cell * dy_swim_rel);
        asm_m = neumaier_add(asm_m, m_cell);
    }

    s_sx[tid] = asx; s_sy[tid] = asy; s_sm[tid] = asm_m;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]);
            s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);
            s_sm[tid] = neumaier_combine(s_sm[tid], s_sm[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float cm = s_sm[0].x + s_sm[0].y;
        if (cm > 1e-9f) {
            m.d_core_rel_x = (s_sx[0].x + s_sx[0].y) / cm;
            m.d_core_rel_y = (s_sy[0].x + s_sy[0].y) / cm;
        } else {
            m.d_core_rel_x = 0.0f;
            m.d_core_rel_y = 0.0f;
        }
        float vx_com = m.d_core_rel_x / dt;
        float vy_com = m.d_core_rel_y / dt;
        float v2_com = vx_com * vx_com + vy_com * vy_com;
        m.last_swim_fwd = (m.has_heading != 0u) ? (vx_com * m.heading_x + vy_com * m.heading_y) : 0.0f;
        float fin_sym_red = (m.has_expressed_prop && m.fin_eff > 1e-6f)
            ? (1.0f - 0.30f * m.fin_eff * fmaxf(0.0f, 1.0f - fabsf(m.ell_yaw))) : 1.0f;
        float cd_drag = (1.0f + 0.5f * m.shell_frac + 0.45f * m.form_ex + 2.5f * m.ell_yaw * m.ell_yaw) * fin_sym_red;
        float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;
        float rot_rate = m.has_rot ? (0.008f * u_turn * u_turn * (m.m_prop_tot / (m.m_loc_tot + 1e-6f))) : 0.0f;
        float u_tc = (cfg.enable_tentacle != 0u) ? c_clampf(m.nn_out6, -1.0f, 1.0f) : 0.0f;
        float tent_ext_rate = (cfg.enable_tentacle != 0u && u_tc > 0.05f && m.m_tent_tot > 1e-6f)
            ? (0.004f * u_tc * u_tc * (m.m_tent_tot / (m.m_loc_tot + m.m_pas_tot + 1e-6f))) : 0.0f;
        float work_frac = c_clampf((cfg.mu_move * cd_drag * v2_com + rot_rate + tent_ext_rate) * dt, 0.0f, 0.25f);
        m.work_keep = 1.0f - work_frac;
    }
}

__global__ void k_flow_disp_other(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaOrgMeta * __restrict__ metas,
    const CflCudaSlotCh * __restrict__ items,
    const float * __restrict__ buf_A,
    const float * __restrict__ buf_U,
    const float * __restrict__ buf_M_tilde_loc,
    const float * __restrict__ buf_M_tilde_full,
    const float2 * __restrict__ buf_gm_loc,
    const float2 * __restrict__ buf_gm_full,
    const float2 * __restrict__ buf_gcol,
    const float2 * __restrict__ buf_frot,
    const float * __restrict__ w_u_bg_x,
    const float * __restrict__ w_u_bg_y,
    const float * __restrict__ w_B,
    const float * __restrict__ w_B_wall_gx,
    const float * __restrict__ w_B_wall_gy,
    float2 * __restrict__ buf_disp)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t item_idx = blockIdx.z;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T;
    if (x >= T || y >= T) return;
    const CflCudaSlotCh it = items[item_idx];
    uint32_t slot = it.slot, c = it.ch;
    const CflCudaOrgMeta m = metas[slot];

    uint32_t ttot = cfg.ttot, maskT = cfg.maskT, N = cfg.world_N, maskN = cfg.maskN;
    uint32_t idx = y * T + x;
    float m_cell = buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
    if (m_cell <= 1e-8f) {
        buf_disp[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx] = make_float2(0.0f, 0.0f);
        return;
    }

    bool is_pas = (m.organ_type[c] != ORG_CORE && m.organ_type[c] != ORG_PROPULSOR);
    const float *MT  = (is_pas ? buf_M_tilde_full : buf_M_tilde_loc) + (size_t)slot * ttot;
    const float2 *GM = (is_pas ? buf_gm_full      : buf_gm_loc)      + (size_t)slot * ttot;
    const float *Uc  = buf_U + (size_t)(slot * CFL_MAX_CH + c) * ttot;

    float th_eff = m.theta_A * cfg.theta_A_mult;
    float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);
    float alpha = 0.0f;
    if (!cfg.disable_steric) {
        float r = MT[idx] * inv_th;
        alpha = (r >= 1.0f) ? 1.0f : ((r > 0.0f) ? powf(r, m.n_steric) : 0.0f);
    }

    uint32_t wx = (uint32_t)(m.ox + (int32_t)x) & maskN;
    uint32_t wy = (uint32_t)(m.oy + (int32_t)y) & maskN;
    uint32_t wi = wy * N + wx;
    float mu_drag = 1.0f, fwx = 0.0f, fwy = 0.0f;
    if (cfg.enable_reef) {
        const bool is_reef_builder = (m.has_shell & 2u) != 0u;
        float wall_coef = is_reef_builder ? 0.20f : -m.phi_bulk;
        float bv = w_B[wi];
        if (bv > cfg.B_crit) {
            mu_drag = 1.0f / (1.0f + cfg.c_visc_reef * m.phi_bulk * (bv - cfg.B_crit));
        }
        fwx = wall_coef * cfg.kappa_wall * w_B_wall_gx[wi];
        fwy = wall_coef * cfg.kappa_wall * w_B_wall_gy[wi];
    }

    float2 gu = sobel_u_at(Uc, x, y, T, maskT);
    float2 gm = GM[idx];
    float fscale = m.flow_scale * cfg.hd_scale;
    float rscale = cfg.disable_steric ? 0.0f : (m.rep_scale * cfg.rep_scale_mult * cfg.hd_scale);
    float mob = mu_drag * m.mu_pas * m.mu_hydro;
    float fx = mob * ((1.0f - alpha) * fscale * gu.x - alpha * rscale * gm.x + fwx);
    float fy = mob * ((1.0f - alpha) * fscale * gu.y - alpha * rscale * gm.y + fwy);
    if (m.has_rot) {
        float2 fr = buf_frot[(size_t)slot * ttot + idx];
        fx += (fr.x - m.frot_off_x);
        fy += (fr.y - m.frot_off_y);
    }
    if (m.organ_type[c] == ORG_TENTACLE && cfg.enable_tentacle != 0u && cfg.kappa_tent_ext > 0.0f) {
        float u_tc = c_clampf(m.nn_out6, -1.0f, 1.0f);
        if (fabsf(u_tc) > 0.05f) {
            float dxt = c_torus_delta((float)x, m.core_com_tx, (float)T);
            float dyt = c_torus_delta((float)y, m.core_com_ty, (float)T);
            float rt  = sqrtf(dxt * dxt + dyt * dyt);
            float R_t = c_clampf(m.R, 7.0f, 15.0f) * cfg.hd_scale;
            float k_ext = mob * cfg.kappa_tent_ext * cfg.hd_scale;
            if (u_tc > 0.0f) {
                float reach = fmaxf(0.0f, 1.0f - rt / (1.85f * R_t));
                float ux = (rt > 0.5f) ? (dxt / rt) : ((m.has_heading != 0u) ? m.heading_x : 1.0f);
                float uy = (rt > 0.5f) ? (dyt / rt) : ((m.has_heading != 0u) ? m.heading_y : 0.0f);
                if (m.has_heading != 0u) {
                    ux += 0.35f * m.heading_x;
                    uy += 0.35f * m.heading_y;
                    float un = sqrtf(ux * ux + uy * uy);
                    if (un > 1e-6f) { ux /= un; uy /= un; }
                }
                fx += k_ext * u_tc * reach * ux;
                fy += k_ext * u_tc * reach * uy;
            } else if (rt > 0.25f) {
                float pull_in = fminf(1.0f, rt / (0.45f * R_t));
                fx += k_ext * u_tc * pull_in * (dxt / rt);
                fy += k_ext * u_tc * pull_in * (dyt / rt);
            }
        }
    }

    float dt = cfg.dt, max_disp = cfg.max_disp;
    float dt_vcx = 0.0f, dt_vcy = 0.0f;
    if (!cfg.disable_steric && m.has_col_pre != 0u) {
        float2 gc = buf_gcol[(size_t)slot * ttot + idx];
        dt_vcx = -dt * cfg.k_col * gc.x;
        dt_vcy = -dt * cfg.k_col * gc.y;
        float max_dt_vcol = cfg.col_max_frac * max_disp;
        float vc2 = dt_vcx * dt_vcx + dt_vcy * dt_vcy;
        if (vc2 > max_dt_vcol * max_dt_vcol) {
            float sc_v = max_dt_vcol / sqrtf(vc2);
            dt_vcx *= sc_v;
            dt_vcy *= sc_v;
        }
    }

    float dx_swim_rel = dt * fx + (is_pas ? m.d_core_rel_x : 0.0f);
    float dy_swim_rel = dt * fy + (is_pas ? m.d_core_rel_y : 0.0f);
    float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;
    if (d2_swim > max_disp * max_disp) {
        float sc = max_disp / sqrtf(d2_swim);
        dx_swim_rel *= sc; dy_swim_rel *= sc;
    }

    float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;
    float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;
    float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;
    float dx = dx_swim_rel + dt_vcx + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];
    float dy = dy_swim_rel + dt_vcy + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];
    float d2_tot = dx * dx + dy * dy;
    float hard_cap = 1.90f;
    if (d2_tot > hard_cap * hard_cap) {
        float sc = hard_cap / sqrtf(d2_tot);
        dx *= sc; dy *= sc;
    }
    buf_disp[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx] = make_float2(dx, dy);
}

__global__ void k_advect_reintegrate_gather(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaSlotCh * __restrict__ items,
    const float * __restrict__ buf_A,
    const float2 * __restrict__ buf_disp,
    float * __restrict__ buf_A_next)
{
    __shared__ float sm_A[24 * 24];
    __shared__ float2 sm_D[24 * 24];
    __shared__ uint32_t tg_any_mass;

    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT;
    const CflCudaSlotCh it = items[blockIdx.z];
    const size_t ch_off = (size_t)(it.slot * CFL_MAX_CH + it.ch) * ttot;
    const float *Ac = buf_A + ch_off;
    const float2 *Dc = buf_disp + ch_off;

    const int32_t base_x = (int32_t)(blockIdx.x * 16u);
    const int32_t base_y = (int32_t)(blockIdx.y * 16u);
    const uint32_t ltid = threadIdx.y * 16u + threadIdx.x;
    if (ltid == 0u) tg_any_mass = 0u;
    __syncthreads();

    bool local_nonempty = false;
    for (uint32_t k = ltid; k < 576u; k += 256u) {
        int32_t ly = (int32_t)(k / 24u) - 4;
        int32_t lx = (int32_t)(k % 24u) - 4;
        uint32_t gx = (uint32_t)(base_x + lx) & maskT;
        uint32_t gy = (uint32_t)(base_y + ly) & maskT;
        uint32_t gidx = gy * T + gx;
        float av = Ac[gidx];
        sm_A[k] = av;
        sm_D[k] = Dc[gidx];
        if (av > 1e-8f) local_nonempty = true;
    }
    if (local_nonempty) atomicExch(&tg_any_mass, 1u);
    __syncthreads();

    uint32_t tx = blockIdx.x * 16u + threadIdx.x;
    uint32_t ty = blockIdx.y * 16u + threadIdx.y;
    if (tx >= T || ty >= T) return;

    if (tg_any_mass == 0u) {
        buf_A_next[ch_off + ty * T + tx] = 0.0f;
        return;
    }

    const float s_reint = cfg.s_reint;
    const float inv_2s = 1.0f / (2.0f * s_reint);
    const int32_t r_box = min(2, (int32_t)ceilf(s_reint + 0.5f));
    const int32_t rad_s = (s_reint <= 0.59f) ? 3 : 4;
    float sum = 0.0f;

    for (int32_t dy_s = -rad_s; dy_s <= rad_s; dy_s++) {
        uint32_t row_loc = (uint32_t)((int32_t)threadIdx.y + 4 + dy_s) * 24u;
        for (int32_t dx_s = -rad_s; dx_s <= rad_s; dx_s++) {
            uint32_t s_loc = row_loc + (uint32_t)((int32_t)threadIdx.x + 4 + dx_s);
            float m_scat = sm_A[s_loc];
            if (m_scat <= 1e-8f) continue;

            float2 d = sm_D[s_loc];
            int32_t dcx = (int32_t)floorf(d.x + 0.5f);
            int32_t offx_i = -dx_s - dcx;
            if (abs(offx_i) > r_box) continue;

            int32_t dcy = (int32_t)floorf(d.y + 0.5f);
            int32_t offy_i = -dy_s - dcy;
            if (abs(offy_i) > r_box) continue;

            float fx = d.x - (float)dcx;
            float ox = (float)offx_i;
            float ovx = fminf(fx + s_reint, ox + 0.5f) - fmaxf(fx - s_reint, ox - 0.5f);
            if (ovx <= 0.0f) continue;

            float fy = d.y - (float)dcy;
            float oy = (float)offy_i;
            float ovy = fminf(fy + s_reint, oy + 0.5f) - fmaxf(fy - s_reint, oy - 0.5f);
            if (ovy <= 0.0f) continue;

            sum += m_scat * (ovx * inv_2s) * (ovy * inv_2s);
        }
    }
    buf_A_next[ch_off + ty * T + tx] = sum;
}

__global__ void k_post_reint_work_cap_margin(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    const float * __restrict__ buf_A_next)
{
    __shared__ double s_dH[256], s_dS[256], s_dR[256];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;
    const float work_keep = m.work_keep;
    const bool apply_work = (1.0f - work_keep > 1e-9f);
    const float mmax = cfg.max_local_mass;
    const uint32_t margin = 4u;
    const float hs_fl = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const bool apply_peri = ((m.m_loc_tot + m.m_pas_tot) > 1.0f);
    const float r_lim = 2.2f * c_clampf(m.R, 7.0f, 15.0f) * hs_fl;
    const float ctx_p = m.core_com_tx, cty_p = m.core_com_ty;

    double acc_dH = 0.0, acc_dS = 0.0, acc_pre = 0.0, acc_post = 0.0;

    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        uint32_t x = idx % T, y = idx / T;
        bool in_margin = (y < margin || y >= T - margin || x < margin || x >= T - margin);
        float peri_keep = 1.0f;
        if (apply_peri) {
            float dxp = c_torus_delta((float)x, ctx_p, (float)T);
            float dyp = c_torus_delta((float)y, cty_p, (float)T);
            float rr = sqrtf(dxp * dxp + dyp * dyp);
            if (rr > r_lim) {
                float ex = (rr - r_lim) / r_lim;
                float fl = c_clampf(0.030f * ex * ex * cfg.dt, 0.0f, 0.15f);
                if (fl > 1e-7f) peri_keep = 1.0f - fl;
            }
        }

        float vals[CFL_MAX_CH];
        float m_loc = 0.0f, m_pas = 0.0f;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) { vals[c] = 0.0f; continue; }
            size_t off = (size_t)(slot * CFL_MAX_CH + c) * ttot + idx;
            float pre = buf_A[off];
            float post = buf_A_next[off];
            if (pre > 1e-8f) acc_pre += (double)pre;
            acc_post += (double)post;

            float v = post;
            if (peri_keep < 1.0f && v > 0.0f) {
                float nv = v * peri_keep;
                acc_dH += (double)(v - nv);
                v = nv;
            }
            if (apply_work && v > 0.0f) {
                float nv = v * work_keep;
                acc_dH += (double)(v - nv);
                v = nv;
            }
            vals[c] = v;
            if (!in_margin) {
                uint32_t tp = m.organ_type[c];
                if (tp == ORG_CORE || tp == ORG_PROPULSOR) m_loc += v;
                else m_pas += v;
            }
        }

        if (in_margin) {
            for (uint32_t c = 0u; c < n_ch; c++) {
                if (!m.organ_expressed[c]) continue;
                if (vals[c] > 0.0f) {
                    acc_dS += (double)vals[c];
                    vals[c] = 0.0f;
                }
            }
        } else {
            if (m_loc > mmax) {
                float sc_cap = mmax / m_loc;
                for (uint32_t c = 0u; c < n_ch; c++) {
                    if (!m.organ_expressed[c]) continue;
                    uint32_t tp = m.organ_type[c];
                    if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
                    float old = vals[c];
                    float nv = old * sc_cap;
                    vals[c] = nv;
                    acc_dS += (double)(old - nv);
                }
                m_loc = mmax;
            }
            float pas_cap = fmaxf(0.0f, mmax - m_loc);
            if (m_pas > pas_cap) {
                float sc_cap = (m_pas > 1e-9f) ? (pas_cap / m_pas) : 0.0f;
                for (uint32_t c = 0u; c < n_ch; c++) {
                    if (!m.organ_expressed[c]) continue;
                    uint32_t tp = m.organ_type[c];
                    if (tp == ORG_CORE || tp == ORG_PROPULSOR) continue;
                    float old = vals[c];
                    float nv = old * sc_cap;
                    vals[c] = nv;
                    acc_dS += (double)(old - nv);
                }
            }
        }

        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx] = vals[c];
        }
    }

    s_dH[tid] = acc_dH;
    s_dS[tid] = acc_dS;
    s_dR[tid] = acc_pre - acc_post;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_dH[tid] += s_dH[tid + s];
            s_dS[tid] += s_dS[tid + s];
            s_dR[tid] += s_dR[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        m.dH_org += CFL_G_A * s_dH[0];
        m.dS_org += CFL_G_A * s_dS[0];
        m.dRoundoff_org += s_dR[0];
    }
}

/* =========================================================================
 * 7. Pass B: Embryogenesis + Circular COM Recenter + Kinematics
 * ========================================================================= */
__global__ void k_passB_prep(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A)
{
    __shared__ double s_mc[256];
    __shared__ double tg_mc_val[CFL_MAX_CH];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t ttot = cfg.ttot, n_ch = m.n_ch;
    for (uint32_t c = 0u; c < n_ch; c++) {
        double acc = 0.0;
        if (c == 0u || m.organ_expressed[c]) {
            const float *ac = buf_A + (size_t)(slot * CFL_MAX_CH + c) * ttot;
            for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
                acc += (double)ac[idx];
            }
        }
        s_mc[tid] = acc;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_mc[tid] += s_mc[tid + s];
            __syncthreads();
        }
        if (tid == 0) tg_mc_val[c] = m.organ_expressed[c] ? s_mc[0] : 0.0;
        __syncthreads();
    }

    if (tid == 0) {
        double m_tot = 0.0;
        for (uint32_t c = 0u; c < n_ch; c++) m_tot += tg_mc_val[c];
        float hs2 = cfg.hd_scale * cfg.hd_scale;
        bool any_diff = false;
        if (n_ch > 1u && m_tot > 1e-6) {
            for (uint32_t c = 1u; c < n_ch; c++) {
                m.dev_rate[c] = 0.0f;
                m.dev_phase1[c] = 0u;
                if (!m.organ_expressed[c]) {
                    if ((float)m_tot >= m.dev_mass_thresh[c] * hs2) {
                        m.organ_expressed[c] = 1u;
                        m.organ_age[c] = 0;
                    } else {
                        continue;
                    }
                }
                double mc = tg_mc_val[c];
                double target_m = (double)m.fracs[c] * m_tot;
                m.organ_age[c] += 1;
                bool ph1 = (m.organ_age[c] <= (int32_t)cfg.T_diff) || (mc < 0.05 * target_m);
                if (!ph1 && mc >= 0.96 * target_m) continue;
                if (mc >= target_m) continue;
                float deficit = c_clampf((float)((target_m - mc) / (target_m + 1.0)), 0.0f, 1.0f);
                float rate = cfg.gamma_diff * cfg.dt * (0.25f + 0.75f * deficit);
                m.dev_phase1[c] = ph1 ? 1u : 0u;
                m.dev_rate[c] = rate;
                any_diff = true;
            }
        }
        m.dev_active = any_diff ? 1u : 0u;
    }
}

__global__ void k_passB_diff(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    float * __restrict__ buf_A_next)
{
    __shared__ double s_dH[256];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive || !m.dev_active) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT, n_ch = m.n_ch;
    const float R = m.R * cfg.hd_scale;
    const float eps_d = cfg.diff_heat_tax;
    const float ax_x = m.has_heading ? m.heading_x : m.embryo_axis_x;
    const float ax_y = m.has_heading ? m.heading_y : m.embryo_axis_y;
    const float base_ang = atan2f(ax_y, ax_x);
    const float ctx = m.core_com_tx, cty = m.core_com_ty;
    const float sig_mask = 0.28f * R;
    const float inv2s2 = 1.0f / (2.0f * sig_mask * sig_mask);
    const float inv9 = 1.0f / 9.0f;

    double acc_dH = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        uint32_t x = idx % T, y = idx / T;
        uint32_t xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
        uint32_t ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
        uint32_t i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;
        uint32_t i10 = y  * T + xm,                   i12 = y  * T + xp;
        uint32_t i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;

        float v0 = buf_A[(size_t)slot * CFL_MAX_CH * ttot + idx];
        for (uint32_t c = 1u; c < n_ch; c++) {
            size_t coff = (size_t)(slot * CFL_MAX_CH + c) * ttot;
            float ac_val = buf_A[coff + idx];
            float rate = m.dev_rate[c];
            if (rate > 0.0f && v0 > 1e-7f) {
                float wm = 0.0f;
                if (m.dev_phase1[c] != 0u) {
                    float target_ang = base_ang + m.init_angle[c];
                    float scx = ctx + cosf(target_ang) * m.init_radius[c] * 0.72f * R;
                    float scy = cty + sinf(target_ang) * m.init_radius[c] * 0.72f * R;
                    float dx = c_torus_delta((float)x, scx, (float)T);
                    float dy = c_torus_delta((float)y, scy, (float)T);
                    wm = expf(-(dx * dx + dy * dy) * inv2s2);
                    if (wm < 0.02f) wm = 0.0f;
                } else {
                    const float *AC = buf_A + coff;
                    float sa = (AC[i00] + AC[i01] + AC[i02] +
                                AC[i10] + ac_val  + AC[i12] +
                                AC[i20] + AC[i21] + AC[i22]) * inv9;
                    if (sa > 1e-6f) wm = sa / (sa + 0.05f);
                }
                if (wm > 0.0f) {
                    float dm = rate * wm * v0;
                    if (dm > 0.15f * v0) dm = 0.15f * v0;
                    v0 -= dm;
                    ac_val += (1.0f - eps_d) * dm;
                    acc_dH += (double)(eps_d * dm);
                }
            }
            buf_A_next[coff + idx] = ac_val;
        }
        buf_A_next[(size_t)slot * CFL_MAX_CH * ttot + idx] = v0;
    }

    s_dH[tid] = acc_dH;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_dH[tid] += s_dH[tid + s];
        __syncthreads();
    }
    if (tid == 0) m.dH_org += CFL_G_A * s_dH[0];
}

__global__ void k_recenter_com(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    const float * __restrict__ buf_A_next)
{
    __shared__ double s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_mt[256];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;
    const double two_pi_T = 2.0 * CFL_PI_D / (double)T;
    const float *src = m.dev_active ? buf_A_next : buf_A;

    double acx = 0.0, asx = 0.0, acy = 0.0, asy = 0.0, amt = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        double mp = 0.0;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (m.organ_expressed[c]) mp += (double)src[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
        }
        if (mp <= 0.0) continue;
        uint32_t x = idx % T, y = idx / T;
        acx += mp * cos((double)x * two_pi_T);
        asx += mp * sin((double)x * two_pi_T);
        acy += mp * cos((double)y * two_pi_T);
        asy += mp * sin((double)y * two_pi_T);
        amt += mp;
    }
    s_cx[tid] = acx; s_sx[tid] = asx; s_cy[tid] = acy; s_sy[tid] = asy; s_mt[tid] = amt;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_cx[tid] += s_cx[tid + s];
            s_sx[tid] += s_sx[tid + s];
            s_cy[tid] += s_cy[tid + s];
            s_sy[tid] += s_sy[tid + s];
            s_mt[tid] += s_mt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        double mtot = s_mt[0];
        int32_t dx = 0, dy = 0;
        if (mtot > 1e-12) {
            double ax = atan2(s_sx[0], s_cx[0]); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
            double ay = atan2(s_sy[0], s_cy[0]); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
            int32_t mx = ((int32_t)llround(ax / two_pi_T)) & (int32_t)cfg.maskT;
            int32_t my = ((int32_t)llround(ay / two_pi_T)) & (int32_t)cfg.maskT;
            int32_t halfT = (int32_t)(T >> 1);
            dx = mx - halfT;
            if (dx >= halfT) dx -= (int32_t)T;
            if (dx < -halfT) dx += (int32_t)T;
            dy = my - halfT;
            if (dy >= halfT) dy -= (int32_t)T;
            if (dy < -halfT) dy += (int32_t)T;
        }
        m.recenter_dx = dx;
        m.recenter_dy = dy;
        m.ox = (m.ox + dx) & (int32_t)cfg.maskN;
        m.oy = (m.oy + dy) & (int32_t)cfg.maskN;
    }
}

__global__ void k_recenter_shift_and_kin(
    const CflCudaCfg * __restrict__ cfg_ptr,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    float * __restrict__ buf_A_next,
    uint32_t update_gpu_kinematics)
{
    __shared__ double s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_m[256];
    const uint32_t slot = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT, n_ch = m.n_ch;
    const int32_t dx = m.recenter_dx, dy = m.recenter_dy;
    const bool shifted = (dx != 0 || dy != 0);

    if (!m.dev_active && shifted) {
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            for (uint32_t c = 0u; c < n_ch; c++) {
                size_t off = (size_t)(slot * CFL_MAX_CH + c) * ttot + idx;
                buf_A_next[off] = buf_A[off];
            }
        }
        __syncthreads();
    }

    const bool write_A = (m.dev_active != 0u) || shifted;
    const float *src = write_A ? buf_A_next : buf_A;

    const double two_pi_T = 2.0 * CFL_PI_D / (double)T;
    double t_cx = 0, t_sx = 0, t_cy = 0, t_sy = 0, t_m = 0;
    double c_cx = 0, c_sx = 0, c_cy = 0, c_sy = 0, c_m = 0;
    double p_cx = 0, p_sx = 0, p_cy = 0, p_sy = 0, p_m = 0;
    double e_cx = 0, e_sx = 0, e_cy = 0, e_sy = 0, e_m = 0;

    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        uint32_t x = idx % T, y = idx / T;
        uint32_t sx = (uint32_t)((int32_t)x + dx) & maskT;
        uint32_t sy = (uint32_t)((int32_t)y + dy) & maskT;
        uint32_t sidx = sy * T + sx;

        double cosx = cos((double)x * two_pi_T);
        double sinx = sin((double)x * two_pi_T);
        double cosy = cos((double)y * two_pi_T);
        double siny = sin((double)y * two_pi_T);

        for (uint32_t c = 0u; c < n_ch; c++) {
            float vf = src[(size_t)(slot * CFL_MAX_CH + c) * ttot + sidx];
            if (write_A) buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx] = vf;
            if (!m.organ_expressed[c] || vf <= 0.0f) continue;
            double v = (double)vf;
            t_m += v; t_cx += v * cosx; t_sx += v * sinx; t_cy += v * cosy; t_sy += v * siny;
            uint32_t tp = m.organ_type[c];
            if (tp == ORG_CORE) {
                c_m += v; c_cx += v * cosx; c_sx += v * sinx; c_cy += v * cosy; c_sy += v * siny;
            } else if (tp == ORG_PROPULSOR) {
                p_m += v; p_cx += v * cosx; p_sx += v * sinx; p_cy += v * cosy; p_sy += v * siny;
            } else if (tp == ORG_EYESPOT) {
                e_m += v; e_cx += v * cosx; e_sx += v * sinx; e_cy += v * cosy; e_sy += v * siny;
            }
        }
    }

    #define REDUCE_KIN_GRP(gx, gsx, gy, gsy, gm, out_cx, out_sx, out_cy, out_sy, out_m) \
        s_cx[tid] = (gx); s_sx[tid] = (gsx); s_cy[tid] = (gy); s_sy[tid] = (gsy); s_m[tid] = (gm); \
        __syncthreads(); \
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) { \
            if (tid < s) { \
                s_cx[tid] += s_cx[tid + s]; s_sx[tid] += s_sx[tid + s]; \
                s_cy[tid] += s_cy[tid + s]; s_sy[tid] += s_sy[tid + s]; \
                s_m[tid]  += s_m[tid + s]; \
            } \
            __syncthreads(); \
        } \
        if (tid == 0) { \
            (out_cx) = (float)s_cx[0]; (out_sx) = (float)s_sx[0]; \
            (out_cy) = (float)s_cy[0]; (out_sy) = (float)s_sy[0]; \
            (out_m)  = (float)s_m[0]; \
        } \
        __syncthreads();

    REDUCE_KIN_GRP(t_cx, t_sx, t_cy, t_sy, t_m, m.tot_cx, m.tot_sx, m.tot_cy, m.tot_sy, m.m_tot_post)
    REDUCE_KIN_GRP(c_cx, c_sx, c_cy, c_sy, c_m, m.cor_cx, m.cor_sx, m.cor_cy, m.cor_sy, m.m_cor_post)
    REDUCE_KIN_GRP(p_cx, p_sx, p_cy, p_sy, p_m, m.prp_cx, m.prp_sx, m.prp_cy, m.prp_sy, m.m_prp_post)
    REDUCE_KIN_GRP(e_cx, e_sx, e_cy, e_sy, e_m, m.eye_cx, m.eye_sx, m.eye_cy, m.eye_sy, m.m_eye_post)
    #undef REDUCE_KIN_GRP

    if (tid == 0 && update_gpu_kinematics != 0u) {
        const float Nf = (float)cfg.world_N;
        if (m.m_tot_post > 1e-9f) {
            double ax = atan2((double)m.tot_sx, (double)m.tot_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
            double ay = atan2((double)m.tot_sy, (double)m.tot_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
            float tx = (float)(ax / two_pi_T), ty = (float)(ay / two_pi_T);
            float wx = c_wrap_pos((float)m.ox + tx, Nf);
            float wy = c_wrap_pos((float)m.oy + ty, Nf);
            if (m.has_prev_com) {
                float ddx = c_torus_delta(wx, m.prev_com_wx, Nf);
                float ddy = c_torus_delta(wy, m.prev_com_wy, Nf);
                m.last_speed = sqrtf(ddx * ddx + ddy * ddy);
                m.clean_steps++;
            }
            m.prev_com_wx = m.com_wx = wx;
            m.prev_com_wy = m.com_wy = wy;
            m.has_prev_com = 1u;
        }
        float ctx = (float)(T / 2u), cty = (float)(T / 2u);
        if (m.m_cor_post > 1e-9f) {
            double ax = atan2((double)m.cor_sx, (double)m.cor_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
            double ay = atan2((double)m.cor_sy, (double)m.cor_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
            ctx = (float)(ax / two_pi_T); cty = (float)(ay / two_pi_T);
        }
        m.core_com_tx = ctx; m.core_com_ty = cty;

        float etx = ctx, ety = cty;
        if (m.m_eye_post > 1e-6f) {
            double ax = atan2((double)m.eye_sx, (double)m.eye_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
            double ay = atan2((double)m.eye_sy, (double)m.eye_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
            etx = (float)(ax / two_pi_T); ety = (float)(ay / two_pi_T);
            m.eye_com_wx = c_wrap_pos((float)m.ox + etx, Nf);
            m.eye_com_wy = c_wrap_pos((float)m.oy + ety, Nf);
        } else {
            m.eye_com_wx = m.com_wx;
            m.eye_com_wy = m.com_wy;
        }

        m.has_heading = 0u;
        m.heading_x = 0.0f; m.heading_y = 0.0f; m.dipole_dist = 0.0f;
        float dmin = cfg.heading_min_dipole;
        if (m.m_prp_post > 1e-6f && m.m_cor_post > 1e-6f) {
            double ax = atan2((double)m.prp_sx, (double)m.prp_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
            double ay = atan2((double)m.prp_sy, (double)m.prp_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
            float ptx = (float)(ax / two_pi_T), pty = (float)(ay / two_pi_T);
            float hx = c_torus_delta(ctx, ptx, (float)T);
            float hy = c_torus_delta(cty, pty, (float)T);
            float hn = sqrtf(hx * hx + hy * hy);
            m.dipole_dist = hn;
            if (hn >= dmin) { m.heading_x = hx / hn; m.heading_y = hy / hn; m.has_heading = 1u; }
        } else if (m.m_eye_post > 1e-6f && m.m_cor_post > 1e-6f) {
            float hx = c_torus_delta(etx, ctx, (float)T);
            float hy = c_torus_delta(ety, cty, (float)T);
            float hn = sqrtf(hx * hx + hy * hy);
            m.dipole_dist = hn;
            if (hn >= dmin) { m.heading_x = hx / hn; m.heading_y = hy / hn; m.has_heading = 1u; }
        }

        uint32_t has_prop = 0u, has_pas = 0u;
        for (uint32_t c = 1u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            if (m.organ_type[c] == ORG_PROPULSOR) has_prop = 1u;
            else has_pas = 1u;
        }
        m.has_expressed_prop = has_prop;
        m.has_expressed_pas = has_pas;

        m.age++;
        if (m.bud_cooldown > 0) m.bud_cooldown--;
        float m_now = m.m_tot_post;
        m.last_mass = m_now;
        float decay_pk = expf(-cfg.dt / (cfg.peak_decay_tau > 10.0f ? cfg.peak_decay_tau : 4000.0f));
        m.peak_mass = fmaxf(m_now, m.peak_mass * decay_pk);
    }
}

/* =========================================================================
 * 8. GPU-Resident Deterministic Ecology Kernels (Zero Unordered Atomics!)
 * ========================================================================= */
__global__ void k_world_scatter(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    float * __restrict__ w_Mw,
    float * __restrict__ w_Mw_sh)
{
    uint32_t wx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t wy = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    if (wx >= N || wy >= N) return;

    float mw = 0.0f, mw_sh = 0.0f;
    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t s = active_slots[ai];
        const CflCudaOrgMeta &m = metas[s];
        if (!m.alive) continue;
        uint32_t tx = (wx - (uint32_t)m.ox) & maskN;
        uint32_t ty = (wy - (uint32_t)m.oy) & maskN;
        if (tx >= T || ty >= T) continue;
        uint32_t idx = ty * T + tx;
        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float v = buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
            if (v > 0.0f) {
                mw += v;
                if (m.organ_type[c] == ORG_SHELL) mw_sh += v;
            }
        }
    }
    uint32_t wi = wy * N + wx;
    w_Mw[wi] = mw;
    w_Mw_sh[wi] = mw_sh;
}

__global__ void k_wall_grad(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const float * __restrict__ w_B,
    float * __restrict__ w_B_wall_gx,
    float * __restrict__ w_B_wall_gy)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, mask = cfg.maskN;
    if (x >= N || y >= N) return;

    uint32_t wi = y * N + x;
    if (!cfg.enable_reef) {
        w_B_wall_gx[wi] = 0.0f;
        w_B_wall_gy[wi] = 0.0f;
        return;
    }
    const float th = cfg.B_wall_thresh;
    uint32_t xm = (x - 1u) & mask, xp = (x + 1u) & mask;
    uint32_t ym = (y - 1u) & mask, yp = (y + 1u) & mask;

    float tl = fmaxf(0.0f, w_B[ym * N + xm] - th);
    float tc = fmaxf(0.0f, w_B[ym * N + x]  - th);
    float tr = fmaxf(0.0f, w_B[ym * N + xp] - th);
    float ml = fmaxf(0.0f, w_B[y  * N + xm] - th);
    float mr = fmaxf(0.0f, w_B[y  * N + xp] - th);
    float bl = fmaxf(0.0f, w_B[yp * N + xm] - th);
    float bc = fmaxf(0.0f, w_B[yp * N + x]  - th);
    float br = fmaxf(0.0f, w_B[yp * N + xp] - th);

    w_B_wall_gx[wi] = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f;
    w_B_wall_gy[wi] = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f;
}

__global__ void k_ctrnn_step(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    const float * __restrict__ w_Mw,
    const float * __restrict__ w_B,
    const float * __restrict__ w_u_bg_x,
    const float * __restrict__ w_u_bg_y,
    const float * __restrict__ w_F0,
    const float * __restrict__ w_F1,
    const float * __restrict__ w_Fdet,
    const float * __restrict__ w_trench,
    const float * __restrict__ w_T,
    const float * __restrict__ w_Tk0,
    const float * __restrict__ w_Tk1)
{
    __shared__ double s_d0[256], s_d1[256], s_d2[256], s_d3[256], s_d4[256], s_d5[256];
    __shared__ float s_keep;

    const uint32_t slot = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, N = cfg.world_N, maskN = cfg.maskN;
    const uint32_t n_ch = m.n_ch;

    double l_mtot = 0.0, l_mcore = 0.0, l_mgang = 0.0, l_meye = 0.0, l_ov = 0.0, l_msum = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        uint32_t tx = idx % T, ty = idx / T;
        uint32_t wx = (uint32_t)(m.ox + (int32_t)tx) & maskN;
        uint32_t wy = (uint32_t)(m.oy + (int32_t)ty) & maskN;
        float m_own = 0.0f;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float a = buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
            m_own += a;
            uint32_t tp = m.organ_type[c];
            if (tp == ORG_CORE) l_mcore += (double)a;
            else if (tp == ORG_GANGLION) l_mgang += (double)a;
            else if (tp == ORG_EYESPOT) l_meye += (double)a;
        }
        l_mtot += (double)m_own;
        if (m_own > 1e-5f) {
            float oi = w_Mw[wy * N + wx] - m_own;
            if (oi > 0.0f) l_ov += (double)(oi * m_own);
            l_msum += (double)m_own;
        }
    }
    s_d0[tid] = l_mtot; s_d1[tid] = l_mcore; s_d2[tid] = l_mgang;
    s_d3[tid] = l_meye; s_d4[tid] = l_ov;    s_d5[tid] = l_msum;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_d0[tid] += s_d0[tid + s]; s_d1[tid] += s_d1[tid + s]; s_d2[tid] += s_d2[tid + s];
            s_d3[tid] += s_d3[tid + s]; s_d4[tid] += s_d4[tid + s]; s_d5[tid] += s_d5[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float M_tot = (float)s_d0[0];
        double m_core = s_d1[0];
        double m_gang = s_d2[0];
        double m_eye = s_d3[0];
        float mean_ov = (s_d5[0] > 1e-6) ? (float)(s_d4[0] / s_d5[0]) : 0.0f;

        float dM = M_tot - m.prev_total_mass;
        m.prev_total_mass = M_tot;

        const float Nf = (float)N;
        float cwx = c_wrap_pos((float)m.ox + m.core_com_tx, Nf);
        float cwy = c_wrap_pos((float)m.oy + m.core_com_ty, Nf);
        uint32_t icx = ((uint32_t)(int32_t)roundf(cwx)) & maskN;
        uint32_t icy = ((uint32_t)(int32_t)roundf(cwy)) & maskN;
        uint32_t cwi = icy * N + icx;

        float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
        float hs2 = hs * hs;
        float in[CFL_N_IN];
        for (int j = 0; j < CFL_N_IN; j++) in[j] = 0.0f;

        float mbud = (m.bud_mass_thresh > 1.0f ? m.bud_mass_thresh : 90.0f) * hs2;
        in[0] = tanhf((M_tot - mbud) / mbud);
        in[1] = tanhf(20.0f * dM / (M_tot + 1.0f));
        in[2] = tanhf(3.0f * mean_ov);
        in[3] = tanhf(15.0f * m.pain_accum / (M_tot + 1.0f));
        in[4] = cfg.enable_reef ? c_clampf(w_B[cwi], 0.0f, 1.0f) : 0.0f;
        float u0 = (cfg.u0_gyre > 1e-4f) ? cfg.u0_gyre : 0.18f;
        in[5] = cfg.enable_biomes ? c_clampf(sqrtf(w_u_bg_x[cwi] * w_u_bg_x[cwi] + w_u_bg_y[cwi] * w_u_bg_y[cwi]) / u0, 0.0f, 1.5f) : 0.0f;

        const float *Fpref = w_F0;
        float s_f0 = 0.35f + m.g_eff[RX_F0_TO_F1] + m.g_eff[RX_F0_TO_FDET];
        float s_f1 = m.g_eff[RX_F1_TO_FDET];
        float s_fd = m.g_eff[RX_FDET_TO_H];
        if (cfg.enable_cascade && s_f1 > s_f0 && s_f1 >= s_fd) Fpref = w_F1;
        else if (s_fd > s_f0 && s_fd > s_f1) Fpref = w_Fdet;

        in[6] = c_clampf(Fpref[cwi], 0.0f, 1.0f);
        in[7] = tanhf(5.0f * m.last_speed);
        in[8] = m.has_heading ? tanhf(2.0f * (m.dipole_dist / (0.55f * m.R * hs + 1e-4f) - 1.0f)) : 0.0f;
        in[14] = (cfg.enable_food && cfg.enable_cascade) ? c_clampf(w_F1[cwi], 0.0f, 1.0f) : 0.0f;
        in[15] = cfg.enable_food ? c_clampf(w_Fdet[cwi], 0.0f, 1.0f) : 0.0f;
        if (cfg.enable_toxin && w_T[cwi] > 1e-6f) {
            float dk0 = w_Tk0[cwi] - m.kin_tag0;
            float dk1 = w_Tk1[cwi] - m.kin_tag1;
            if (dk0 * dk0 + dk1 * dk1 > cfg.delta_kin * cfg.delta_kin) {
                in[16] = tanhf(4.0f * w_T[cwi]);
            }
        }
        if (cfg.enable_tentacle && m.tent_touch > 1e-6f) {
            bool has_tent_ch = false;
            for (uint32_t c = 1u; c < n_ch; c++) {
                if (m.organ_expressed[c] && m.organ_type[c] == ORG_TENTACLE) { has_tent_ch = true; break; }
            }
            if (has_tent_ch) in[18] = c_clampf(m.tent_touch, 0.0f, 1.0f);
        }

        if (m_eye > 0.5 * (double)hs2 && m.has_heading) {
            uint32_t eix = ((uint32_t)(int32_t)roundf(m.eye_com_wx)) & maskN;
            uint32_t eiy = ((uint32_t)(int32_t)roundf(m.eye_com_wy)) & maskN;
            uint32_t ewi = eiy * N + eix;
            float biome_opt = cfg.enable_biomes ? (1.0f - 0.65f * w_trench[ewi]) : 1.0f;
            float b_ex = cfg.enable_reef ? fmaxf(0.0f, w_B[ewi] - cfg.B_wall_thresh) : 0.0f;
            float reef_occ = 1.0f / (1.0f + 3.0f * b_ex);
            float R_eye = cfg.eye_R_max * ((float)m_eye / ((float)m_eye + 2.5f * hs2)) * biome_opt * reef_occ;

            float base_ang = atan2f(m.heading_y, m.heading_x);
            const float cone_ang[3] = { -0.26f, 0.0f, +0.26f };
            float bio_c[3] = {0.0f, 0.0f, 0.0f}, food_c[3] = {0.0f, 0.0f, 0.0f}, reef_center = 0.0f, ink_center = 0.0f;
            const int n_steps = 4;
            for (int k = 0; k < 3; k++) {
                float ca = cosf(base_ang + cone_ang[k]), sa = sinf(base_ang + cone_ang[k]);
                float wsum = 0.0f, wall_occ = 1.0f;
                for (int s = 1; s <= n_steps; s++) {
                    float dist = 5.0f + (R_eye - 5.0f) * ((float)s / (float)n_steps);
                    if (dist < 5.0f) dist = 5.0f;
                    uint32_t sx = ((uint32_t)(int32_t)roundf(m.eye_com_wx + dist * ca)) & maskN;
                    uint32_t sy = ((uint32_t)(int32_t)roundf(m.eye_com_wy + dist * sa)) & maskN;
                    uint32_t swi = sy * N + sx;
                    float wt = 1.0f / (float)s;
                    if (cfg.enable_reef && w_B[swi] > cfg.B_wall_thresh) {
                        wall_occ *= 1.0f / (1.0f + 2.5f * (w_B[swi] - cfg.B_wall_thresh));
                    }
                    if (cfg.enable_toxin && w_T[swi] > 1e-5f) {
                        wall_occ *= 1.0f / (1.0f + 4.0f * w_T[swi]);
                        if (k == 1) ink_center += wt * w_T[swi];
                    }
                    uint32_t ltx = (sx - (uint32_t)m.ox) & maskN;
                    uint32_t lty = (sy - (uint32_t)m.oy) & maskN;
                    float own_here = 0.0f;
                    if (ltx < T && lty < T) {
                        uint32_t ti = lty * T + ltx;
                        for (uint32_t c = 0u; c < n_ch; c++) {
                            if (m.organ_expressed[c]) own_here += buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + ti];
                        }
                    }
                    float non_self = fmaxf(0.0f, w_Mw[swi] - own_here);
                    bio_c[k]  += wt * wall_occ * non_self;
                    food_c[k] += wt * wall_occ * Fpref[swi];
                    if (k == 1 && cfg.enable_reef) reef_center += wt * w_B[swi];
                    wsum += wt;
                }
                if (wsum > 0.0f) {
                    bio_c[k] /= wsum; food_c[k] /= wsum;
                    if (k == 1) {
                        reef_center /= wsum;
                        ink_center /= wsum;
                    }
                }
            }
            in[9]  = tanhf(6.0f * (bio_c[0] - bio_c[2]));
            in[10] = tanhf(4.0f * bio_c[1]);
            in[11] = tanhf(2.0f * (bio_c[0] + bio_c[2]));
            in[12] = tanhf(12.0f * (food_c[0] - food_c[2]));
            in[13] = tanhf(2.0f * reef_center);
            in[17] = tanhf(2.0f * ink_center);
        }

        for (int j = 0; j < CFL_N_IN; j++) m.nn_in[j] = in[j];
        m.pain_accum = 0.0f;

        /* Recompute g_eff and basal_eff in case organ_expressed changed on GPU in Pass B */
        compute_gland_and_basal_eff_d(m, cfg.alpha_alloc, m.g_eff, &m.basal_eff);

        if (cfg.force_ctrnn_override) {
            m.nn_out0 = cfg.forced_nn_out[0];
            m.nn_out1 = cfg.forced_nn_out[1];
            m.nn_out2 = cfg.forced_nn_out[2];
            m.nn_out3 = cfg.forced_nn_out[3];
            m.nn_out4 = cfg.forced_nn_out[4];
            m.nn_out5 = cfg.forced_nn_out[5];
            m.nn_out6 = cfg.forced_nn_out[6];
            s_keep = 1.0f;
        } else {
            double gang_frac_sum = 0.0;
            for (uint32_t c = 1u; c < n_ch; c++) {
                if (m.organ_type[c] == ORG_GANGLION) gang_frac_sum += (double)m.fracs[c];
            }
            double M_target = fmax((double)cfg.ganglion_m_target * (double)hs2, 0.85 * gang_frac_sum * (double)M_tot);
            float gang_gain = (gang_frac_sum > 1e-6 && M_target > 1e-6) ? c_clampf((float)(m_gang / M_target), 0.0f, 1.0f) : 0.0f;

            int H = m.brain_n_hidden;
            float act[CFL_MAX_H];
            for (int h = 0; h < H; h++) {
                act[h] = (h < CFL_BASE_H) ? tanhf(m.nn_state[h]) : (gang_gain * tanhf(m.nn_state[h]));
            }
            float dt = cfg.dt;
            for (int h = 0; h < H; h++) {
                float drive = m.brain_bias_h[h];
                for (int j = 0; j < CFL_N_IN; j++) drive += m.brain_W_in[h][j] * in[j];
                for (int k = 0; k < H; k++)        drive += m.brain_W_rec[h][k] * act[k];
                float tau_eff = (m.brain_tau[h] >= dt) ? m.brain_tau[h] : dt;
                m.nn_state[h] = c_clampf(m.nn_state[h] + (dt / tau_eff) * (-m.nn_state[h] + drive), -10.0f, 10.0f);
            }
            for (int h = 0; h < H; h++) {
                act[h] = (h < CFL_BASE_H) ? tanhf(m.nn_state[h]) : (gang_gain * tanhf(m.nn_state[h]));
            }
            float out[CFL_N_OUT];
            for (int mo = 0; mo < CFL_N_OUT; mo++) {
                float z = m.brain_bias_out[mo];
                for (int h = 0; h < H; h++) z += m.brain_W_out[mo][h] * act[h];
                out[mo] = tanhf(z);
            }
            m.nn_out0 = out[0]; m.nn_out1 = out[1]; m.nn_out2 = out[2];
            m.nn_out3 = out[3]; m.nn_out4 = out[4]; m.nn_out5 = out[5]; m.nn_out6 = out[6];

            int extra_H = (H > CFL_BASE_H) ? (H - CFL_BASE_H) : 0;
            int n_syn = 0;
            for (int h = 0; h < H; h++) {
                for (int j = 0; j < CFL_N_IN; j++)  if (fabsf(m.brain_W_in[h][j]) > 0.02f) n_syn++;
                for (int mo = 0; mo < CFL_N_OUT; mo++) if (fabsf(m.brain_W_out[mo][h]) > 0.02f) n_syn++;
                for (int k = 0; k < H; k++)          if (fabsf(m.brain_W_rec[h][k]) > 0.02f) n_syn++;
            }
            float keep = 1.0f;
            if ((extra_H > 0 || n_syn > 0) && m_core > 1e-6) {
                double h_rate = 0.0;
                if (extra_H == 1)      h_rate = 0.00025;
                else if (extra_H == 2) h_rate = 0.0012;
                else if (extra_H > 2)  h_rate = 0.0012 + 0.0040 * (double)(extra_H - 2) * (double)(extra_H - 2);
                double h_scale = (double)cfg.mu_H / 0.008;
                double req = (h_rate * h_scale + (double)cfg.mu_syn * (double)n_syn) * (double)dt;
                double max_pay = 0.25 * m_core;
                if (req > max_pay) req = max_pay;
                keep = (float)((m_core - req) / m_core);
            }
            s_keep = keep;
        }

        /* Update biting flags for k_steric_pre */
        float u_b = c_clampf(0.50f + 0.50f * m.nn_out2, 0.0f, 1.0f);
        uint32_t biting = (u_b > 0.10f && u_b * m.g_eff[RX_PRED] >= 0.25f) ? 1u : 0u;
        m.is_biting = biting;
        m.pred_engulf = biting;
    }
    __syncthreads();

    if (s_keep < 1.0f) {
        const float keep = s_keep;
        float *a0 = buf_A + (size_t)slot * CFL_MAX_CH * ttot;
        double removed = 0.0;
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float old = a0[idx];
            if (old > 0.0f) {
                float nv = old * keep;
                a0[idx] = nv;
                removed += (double)(old - nv);
            }
        }
        s_d0[tid] = removed;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_d0[tid] += s_d0[tid + s];
            __syncthreads();
        }
        if (tid == 0) m.dH_org += CFL_G_A * s_d0[0];
    }
}

__global__ void k_build_nbrs_gpu(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    CflCudaOrgMeta * __restrict__ metas,
    CflCudaNbr * __restrict__ nbrs,
    uint32_t * __restrict__ out_any_nbrs)
{
    uint32_t ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_active) return;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t slot = active_slots[ai];
    CflCudaOrgMeta &mi = metas[slot];
    if (!mi.alive) {
        mi.nbr_count = 0u;
        mi.has_o_eff_pre = 0u;
        mi.has_col_pre = 0u;
        return;
    }

    const int32_t T = (int32_t)cfg.T, N = (int32_t)cfg.world_N, maskN = (int32_t)cfg.maskN;
    const float dkin2 = cfg.delta_kin * cfg.delta_kin;
    const uint32_t base_off = slot * cfg.n_slots;
    mi.nbr_offset = base_off;
    uint32_t cnt = 0u;

    for (uint32_t aj = 0u; aj < n_active; aj++) {
        if (ai == aj) continue;
        uint32_t j = active_slots[aj];
        const CflCudaOrgMeta &mj = metas[j];
        if (!mj.alive) continue;
        int32_t dxo = (mj.ox - mi.ox) & maskN;
        int32_t dyo = (mj.oy - mi.oy) & maskN;
        if ((dxo >= T && dxo <= N - T) || (dyo >= T && dyo <= N - T)) continue;
        float dk0 = mj.kin_tag0 - mi.kin_tag0;
        float dk1 = mj.kin_tag1 - mi.kin_tag1;
        uint32_t is_kin = (dk0 * dk0 + dk1 * dk1 <= dkin2) ? 1u : 0u;
        nbrs[base_off + cnt].nb_slot = j;
        nbrs[base_off + cnt].is_kin = is_kin;
        nbrs[base_off + cnt].is_biting = (!is_kin && mj.is_biting) ? 1u : 0u;
        cnt++;
    }
    mi.nbr_count = cnt;
    mi.has_o_eff_pre = (cnt > 0u) ? 1u : 0u;
    mi.has_col_pre = (cnt > 0u) ? 1u : 0u;
    if (cnt > 0u) atomicExch(out_any_nbrs, 1u);
}

__global__ void k_build_passA_lists(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    CflCudaKerBuildItem * __restrict__ ker_items,
    uint32_t * __restrict__ fft_tile_idx,
    CflCudaConvItem * __restrict__ conv_items_self,
    CflCudaConvItem * __restrict__ conv_items_fc,
    CflCudaConvItem * __restrict__ conv_items_tc,
    uint32_t * __restrict__ tc_map,
    uint32_t * __restrict__ pprop_slots,
    uint32_t * __restrict__ slot_to_pprop,
    CflCudaSlotCh * __restrict__ other_items,
    CflCudaSlotCh * __restrict__ all_items,
    CflCudaPassACounts * __restrict__ out_counts)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t n_slots = cfg.n_slots;
    for (uint32_t s = 0u; s < n_slots; s++) {
        slot_to_pprop[s] = 0xFFFFFFFFu;
        for (uint32_t c = 0u; c < CFL_MAX_CH; c++) tc_map[s * CFL_MAX_CH + c] = 0xFFFFFFFFu;
    }

    uint32_t n_ker = 0u, n_fft = 0u, n_self = 0u, n_fc = 0u, n_tc = 0u, n_pprop = 0u, n_other = 0u, n_all = 0u, any_nbrs = 0u;
    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t s = active_slots[ai];
        const CflCudaOrgMeta &m = metas[s];
        if (!m.alive) continue;
        if (m.nbr_count > 0u) any_nbrs = 1u;

        if (m.needs_kernel_rebuild) {
            float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
            float R = c_clampf(m.R, 7.0f, 15.0f) * hs;
            float hx = m.rebuild_oriented ? cosf(m.rebuild_ang) : 1.0f;
            float hy = m.rebuild_oriented ? sinf(m.rebuild_ang) : 0.0f;
            for (uint32_t c = 0u; c < m.n_ch; c++) {
                float a1 = m.rebuild_oriented ? c_clampf(m.asym_a1[c], -0.75f, 0.75f) : 0.0f;
                float a2 = m.rebuild_oriented ? c_clampf(m.asym_a2[c], -0.75f, 0.75f) : 0.0f;
                ker_items[n_ker++] = { s, c, 0u, a1, a2, hx, hy, R, m.k_self[c] };
                if (c >= 1u) {
                    ker_items[n_ker++] = { s, c, 1u, a1, a2, hx, hy, R, m.k_fc[c] };
                    if (m.organ_type[c] == ORG_PROPULSOR) {
                        ker_items[n_ker++] = { s, c, 2u, a1, a2, hx, hy, R, m.k_tc[c] };
                    }
                }
            }
        }
        if (m.has_expressed_prop && m.has_expressed_pas) {
            slot_to_pprop[s] = n_pprop;
            pprop_slots[n_pprop++] = s;
        }
        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            fft_tile_idx[n_fft++] = s * CFL_MAX_CH + c;
            all_items[n_all++] = { s, c };
            if (c >= 1u) other_items[n_other++] = { s, c };

            float h_self = m.k_self[c].h;
            if (fabsf(h_self) > 1e-6f) {
                float sig = m.k_self[c].sigma;
                conv_items_self[n_self++] = { s, c, c, 0u, m.k_self[c].mu, 1.0f / (2.0f * sig * sig), h_self };
            }
            if (c >= 1u) {
                float h_fc = m.k_fc[c].h * ((m.organ_type[c] == ORG_PROPULSOR) ? m.prop_throttle : 1.0f);
                if (fabsf(h_fc) > 1e-6f) {
                    float sig = m.k_fc[c].sigma;
                    conv_items_fc[n_fc++] = { s, 0u, c, 1u, m.k_fc[c].mu, 1.0f / (2.0f * sig * sig), h_fc };
                }
                if (m.organ_type[c] == ORG_PROPULSOR) {
                    float h_tc = m.k_tc[c].h * m.prop_throttle;
                    if (fabsf(h_tc) > 1e-6f) {
                        float sig = m.k_tc[c].sigma;
                        tc_map[s * CFL_MAX_CH + c] = n_tc;
                        conv_items_tc[n_tc++] = { s, c, 0u, 2u, m.k_tc[c].mu, 1.0f / (2.0f * sig * sig), h_tc };
                    }
                }
            }
        }
    }
    out_counts->n_ker = n_ker;
    out_counts->n_fft = n_fft;
    out_counts->n_self = n_self;
    out_counts->n_fc = n_fc;
    out_counts->n_tc = n_tc;
    out_counts->n_pprop = n_pprop;
    out_counts->n_other = n_other;
    out_counts->n_all = n_all;
    out_counts->any_nbrs = any_nbrs;
}

/* --- Metabolism Pass 1 & Scale (slot-ordered world pixel loop) --- */
__global__ void k_meta_pass1_scale(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    const float * __restrict__ w_F0,
    const float * __restrict__ w_F1,
    const float * __restrict__ w_Fdet,
    const float * __restrict__ w_B,
    float * __restrict__ w_F0_eff,
    float * __restrict__ w_F1_eff,
    float * __restrict__ w_Fdet_eff,
    float * __restrict__ w_F_scale0,
    float * __restrict__ w_F_scale1,
    float * __restrict__ w_F_scale2)
{
    uint32_t wx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t wy = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    if (wx >= N || wy >= N) return;

    uint32_t wi = wy * N + wx;
    float f0 = w_F0[wi], f1 = w_F1[wi], fd = w_Fdet[wi];
    w_F0_eff[wi] = f0; w_F1_eff[wi] = f1; w_Fdet_eff[wi] = fd;

    if (!cfg.enable_food) return;

    const float dt = cfg.dt, Km = cfg.Km;
    const bool casc = (cfg.enable_cascade != 0u);
    const float k_core_01 = 0.068f, k_prop_01 = 0.041f;
    const float k_01 = 0.33f, k_02 = 0.042f, k_12 = 0.20f, k_2H = 0.18f;
    const float allee_m0_sq = 0.30f * 0.30f;
    const float B_crit_occ = cfg.B_crit;
    const float bv = w_B[wi];

    float d0 = 0.0f, d1 = 0.0f, dd = 0.0f;

    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t s = active_slots[ai];
        const CflCudaOrgMeta &m = metas[s];
        if (!m.alive) continue;
        uint32_t tx = (wx - (uint32_t)m.ox) & maskN;
        uint32_t ty = (wy - (uint32_t)m.oy) & maskN;
        if (tx >= T || ty >= T) continue;
        uint32_t idx = ty * T + tx;

        float mo = 0.0f;
        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (m.organ_expressed[c]) mo += buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
        }
        float gate = (mo * mo) / (mo * mo + allee_m0_sq);
        bool has_reef = (m.has_shell & 2u) != 0u;
        float f_occ = (cfg.enable_reef && !has_reef && bv > B_crit_occ) ? (1.0f / (1.0f + 2.5f * (bv - B_crit_occ))) : 1.0f;

        if (f0 > 1e-9f) {
            for (uint32_t c = 0u; c < m.n_ch; c++) {
                if (!m.organ_expressed[c]) continue;
                uint32_t tp = m.organ_type[c];
                if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
                float a = buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
                if (a <= 1e-7f) continue;
                float kc = ((tp == ORG_CORE) ? k_core_01 : k_prop_01) * m.basal_eff;
                d0 += kc * gate * f_occ * a * (f0 / (Km + f0)) * dt;
            }
        }

        float u_gland = c_clampf(1.0f + 0.30f * m.nn_out2, 0.50f, 1.0f);
        for (uint32_t c = 1u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c] || m.organ_type[c] != ORG_GLAND) continue;
            float a = buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
            if (a <= 1e-7f) continue;
            int rx = m.gland_rx[c];
            if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
            float eff_r = m.g_eff[rx] * u_gland;
            if (eff_r <= 1e-6f) continue;
            float r01 = (rx == RX_F0_TO_F1) ? (k_01 * eff_r) : 0.0f;
            float r02 = (rx == RX_F0_TO_FDET) ? (k_02 * eff_r) : 0.0f;
            float r12 = (rx == RX_F1_TO_FDET && casc) ? (k_12 * eff_r) : 0.0f;
            float r2H = (rx == RX_FDET_TO_H) ? (k_2H * eff_r) : 0.0f;
            if (!casc && r01 > 0.0f) { r02 = r01; r01 = 0.0f; }
            float ag_eff = gate * f_occ * a;
            if (r01 + r02 > 1e-7f && f0 > 1e-9f) d0 += (r01 + r02) * ag_eff * (f0 / (Km + f0)) * dt;
            if (r12 > 1e-7f && f1 > 1e-9f)       d1 += r12 * ag_eff * (f1 / (Km + f1)) * dt;
            if (r2H > 1e-7f && fd > 1e-9f)       dd += r2H * ag_eff * (fd / (Km + fd)) * dt;
        }
    }

    w_F_scale0[wi] = (d0 > f0 && d0 > 1e-12f) ? ((0.99999f * f0) / d0) : 1.0f;
    w_F_scale1[wi] = (d1 > f1 && d1 > 1e-12f) ? ((0.99999f * f1) / d1) : 1.0f;
    w_F_scale2[wi] = (dd > fd && dd > 1e-12f) ? ((0.99999f * fd) / dd) : 1.0f;
}

__global__ void k_meta_pass2_food(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    float * __restrict__ w_F0,
    float * __restrict__ w_F1,
    float * __restrict__ w_Fdet,
    const float * __restrict__ w_B,
    const float * __restrict__ w_F0_eff,
    const float * __restrict__ w_F1_eff,
    const float * __restrict__ w_Fdet_eff,
    const float * __restrict__ w_F_scale0,
    const float * __restrict__ w_F_scale1,
    const float * __restrict__ w_F_scale2,
    double * __restrict__ w_dH)
{
    uint32_t wx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t wy = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    if (wx >= N || wy >= N || !cfg.enable_food) return;

    uint32_t wi = wy * N + wx;
    const float f0_s = w_F0_eff[wi], f1_s = w_F1_eff[wi], fd_s = w_Fdet_eff[wi];
    const float sc0 = w_F_scale0[wi], sc1 = w_F_scale1[wi], scd = w_F_scale2[wi];
    float f0_m = w_F0[wi], f1_m = w_F1[wi], fd_m = w_Fdet[wi];
    const float bv = w_B[wi];

    const float dt = cfg.dt, Km = cfg.Km;
    const bool casc = (cfg.enable_cascade != 0u);
    const float k_core_01 = 0.068f, k_prop_01 = 0.041f;
    const float k_01 = 0.33f, eta_01 = 0.55f;
    const float k_02 = 0.042f, eta_02 = 0.30f;
    const float k_12 = 0.20f, eta_12 = 0.55f;
    const float k_2H = 0.18f, eta_2H = 0.55f;
    const float allee_m0_sq = 0.30f * 0.30f;
    const float B_crit_occ = cfg.B_crit;

    double dH_loc = 0.0;

    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t s = active_slots[ai];
        const CflCudaOrgMeta &m = metas[s];
        if (!m.alive) continue;
        uint32_t tx = (wx - (uint32_t)m.ox) & maskN;
        uint32_t ty = (wy - (uint32_t)m.oy) & maskN;
        if (tx >= T || ty >= T) continue;
        uint32_t idx = ty * T + tx;

        float mo = 0.0f;
        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (m.organ_expressed[c]) mo += buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
        }
        float gate = (mo * mo) / (mo * mo + allee_m0_sq);
        bool has_reef = (m.has_shell & 2u) != 0u;
        float f_occ = (cfg.enable_reef && !has_reef && bv > B_crit_occ) ? (1.0f / (1.0f + 2.5f * (bv - B_crit_occ))) : 1.0f;

        float a0_orig = buf_A[(size_t)s * CFL_MAX_CH * ttot + idx];
        float a0_new = a0_orig;

        if (f0_s > 1e-9f) {
            for (uint32_t c = 0u; c < m.n_ch; c++) {
                if (!m.organ_expressed[c]) continue;
                uint32_t tp = m.organ_type[c];
                if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
                float a = (c == 0u) ? a0_orig : buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
                if (a <= 1e-7f) continue;
                float kc = ((tp == ORG_CORE) ? k_core_01 : k_prop_01) * m.basal_eff;
                float J = sc0 * kc * gate * f_occ * a * (f0_s / (Km + f0_s)) * dt;
                if (J > f0_m) J = f0_m;
                f0_m -= J;
                if (casc) f1_m += J; else fd_m += J;
                double dG = casc ? (CFL_G_F0 - CFL_G_F1) : (CFL_G_F0 - CFL_G_FDET);
                double eta = casc ? (double)eta_01 : (double)eta_02;
                a0_new += (float)(eta * dG * (double)J / CFL_G_A);
                dH_loc += (1.0 - eta) * dG * (double)J;
            }
        }

        float u_gland = c_clampf(1.0f + 0.30f * m.nn_out2, 0.50f, 1.0f);
        for (uint32_t c = 1u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c] || m.organ_type[c] != ORG_GLAND) continue;
            float a = buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
            if (a <= 1e-7f) continue;
            int rx = m.gland_rx[c];
            if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
            float eff_r = m.g_eff[rx] * u_gland;
            if (eff_r <= 1e-6f) continue;
            float r01 = (rx == RX_F0_TO_F1) ? (k_01 * eff_r) : 0.0f;
            float r02 = (rx == RX_F0_TO_FDET) ? (k_02 * eff_r) : 0.0f;
            float r12 = (rx == RX_F1_TO_FDET && casc) ? (k_12 * eff_r) : 0.0f;
            float r2H = (rx == RX_FDET_TO_H) ? (k_2H * eff_r) : 0.0f;
            if (!casc && r01 > 0.0f) { r02 = r01; r01 = 0.0f; }
            float ag_eff = gate * f_occ * a;
            if (r01 > 1e-7f && f0_s > 1e-9f) {
                float J = sc0 * r01 * ag_eff * (f0_s / (Km + f0_s)) * dt;
                if (J > f0_m) J = f0_m;
                f0_m -= J; f1_m += J;
                double dG = CFL_G_F0 - CFL_G_F1;
                a0_new += (float)((double)eta_01 * dG * (double)J / CFL_G_A);
                dH_loc += (1.0 - (double)eta_01) * dG * (double)J;
            }
            if (r02 > 1e-7f && f0_s > 1e-9f) {
                float J = sc0 * r02 * ag_eff * (f0_s / (Km + f0_s)) * dt;
                if (J > f0_m) J = f0_m;
                f0_m -= J;
                double dG = CFL_G_F0;
                a0_new += (float)((double)eta_02 * dG * (double)J / CFL_G_A);
                dH_loc += (1.0 - (double)eta_02) * dG * (double)J;
            }
            if (r12 > 1e-7f && f1_s > 1e-9f) {
                float J = sc1 * r12 * ag_eff * (f1_s / (Km + f1_s)) * dt;
                if (J > f1_m) J = f1_m;
                f1_m -= J; fd_m += J;
                double dG = CFL_G_F1 - CFL_G_FDET;
                a0_new += (float)((double)eta_12 * dG * (double)J / CFL_G_A);
                dH_loc += (1.0 - (double)eta_12) * dG * (double)J;
            }
            if (r2H > 1e-7f && fd_s > 1e-9f) {
                float J = scd * r2H * ag_eff * (fd_s / (Km + fd_s)) * dt;
                if (J > fd_m) J = fd_m;
                fd_m -= J;
                double dG = CFL_G_FDET;
                a0_new += (float)((double)eta_2H * dG * (double)J / CFL_G_A);
                dH_loc += (1.0 - (double)eta_2H) * dG * (double)J;
            }
        }
        buf_A[(size_t)s * CFL_MAX_CH * ttot + idx] = a0_new;
    }

    w_F0[wi] = f0_m;
    w_F1[wi] = f1_m;
    w_Fdet[wi] = fd_m;
    w_dH[wi] += dH_loc;
}

__global__ void k_meta_coord_upkeep(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A)
{
    __shared__ double s_d0[256], s_d1[256];
    __shared__ float s_keep;

    const uint32_t slot = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive || !cfg.enable_food) return;

    const uint32_t ttot = cfg.ttot;
    float *a0 = buf_A + (size_t)slot * CFL_MAX_CH * ttot;

    double l_mcore = 0.0, l_mtot = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        l_mcore += (double)a0[idx];
        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (m.organ_expressed[c]) l_mtot += (double)buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
        }
    }
    s_d0[tid] = l_mcore; s_d1[tid] = l_mtot;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) { s_d0[tid] += s_d0[tid + s]; s_d1[tid] += s_d1[tid + s]; }
        __syncthreads();
    }

    if (tid == 0) {
        double m_core = s_d0[0];
        double m_tot = s_d1[0];
        int n_extra = 0;
        for (uint32_t c = 1u; c < m.n_ch; c++) if (m.organ_expressed[c]) n_extra++;
        float keep = 1.0f;
        if (n_extra > 0 && (cfg.mu_ch > 0.0f || cfg.mu_ch_quad > 0.0f) && m_core > 1e-6) {
            int n_over = (n_extra > 3) ? (n_extra - 3) : 0;
            double req = ((double)cfg.mu_ch * (double)n_extra +
                          (double)cfg.mu_ch_quad * (double)(n_over * n_over)) * (double)cfg.dt;
            if (req > 0.15 * m_core) req = 0.15 * m_core;
            keep = (float)((m_core - req) / m_core);
            m_tot -= req;
        }
        s_keep = keep;
        m.m_tot_rf = (float)m_tot;
    }
    __syncthreads();

    if (s_keep < 1.0f) {
        const float keep = s_keep;
        double removed = 0.0;
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float old = a0[idx];
            if (old > 0.0f) {
                float nv = old * keep;
                a0[idx] = nv;
                removed += (double)(old - nv);
            }
        }
        s_d0[tid] = removed;
        __syncthreads();
        for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_d0[tid] += s_d0[tid + s];
            __syncthreads();
        }
        if (tid == 0) m.dH_org += CFL_G_A * s_d0[0];
    }
}

__global__ void k_meta_upkeep_and_reef(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_A,
    float * __restrict__ w_Fdet,
    float * __restrict__ w_B,
    float * __restrict__ w_T,
    float * __restrict__ w_Tk0,
    float * __restrict__ w_Tk1,
    const float * __restrict__ w_shallows,
    double * __restrict__ w_dH,
    float * __restrict__ buf_tox_burn_px)
{
    uint32_t wx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t wy = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    if (wx >= N || wy >= N || !cfg.enable_food) return;

    uint32_t wi = wy * N + wx;
    float fd_m = w_Fdet[wi];
    float bv = w_B[wi];
    float tv = cfg.enable_toxin ? w_T[wi] : 0.0f;
    float tk0 = cfg.enable_toxin ? w_Tk0[wi] : 0.0f;
    float tk1 = cfg.enable_toxin ? w_Tk1[wi] : 0.0f;
    double dH_loc = 0.0;

    const float dt = cfg.dt;
    const float mu_tab[CFL_N_ORG_TYPES] = {
        cfg.mu_core, cfg.mu_prop, cfg.mu_shell, cfg.mu_eye, cfg.mu_gland,
        cfg.mu_ganglion, cfg.mu_toxin, cfg.mu_fin, cfg.mu_tentacle
    };
    const float hs_rf = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const float photic = cfg.enable_biomes ? c_clampf((w_shallows[wi] - 0.35f) / 0.45f, 0.0f, 1.0f) : 1.0f;
    const float dkin2 = cfg.delta_kin * cfg.delta_kin;
    const float tmax = (cfg.tox_max > 0.0f) ? cfg.tox_max : 1.0f;

    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t s = active_slots[ai];
        const CflCudaOrgMeta &m = metas[s];
        if (!m.alive) continue;
        uint32_t tx = (wx - (uint32_t)m.ox) & maskN;
        uint32_t ty = (wy - (uint32_t)m.oy) & maskN;
        if (tx >= T || ty >= T) continue;
        uint32_t idx = ty * T + tx;

        for (uint32_t c = 0u; c < m.n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float mu_c = mu_tab[m.organ_type[c]];
            float frac_loss = c_clampf(mu_c * dt, 0.0f, 0.25f);
            size_t off = (size_t)(s * CFL_MAX_CH + c) * ttot + idx;
            float a = buf_A[off];
            if (a <= 1e-8f) continue;
            float da = a * frac_loss;
            float na = a - da;
            buf_A[off] = na;
            double e_da = CFL_G_A * ((double)a - (double)na);
            float fd_new = fd_m + (float)(0.50 * e_da / CFL_G_FDET);
            double e_fd_act = CFL_G_FDET * ((double)fd_new - (double)fd_m);
            fd_m = fd_new;
            dH_loc += e_da - e_fd_act;
        }

        if (cfg.enable_reef) {
            float u_reef = c_clampf(0.75f + 0.25f * m.nn_out3, 0.0f, 1.0f);
            const float B_reef_cap = 0.72f;
            float m_surp = c_clampf((m.m_tot_rf - 35.0f * hs_rf * hs_rf) / (40.0f * hs_rf * hs_rf), 0.18f, 1.0f);
            size_t a0_off = (size_t)s * CFL_MAX_CH * ttot + idx;
            for (uint32_t c = 1u; c < m.n_ch; c++) {
                if (!m.organ_expressed[c] || m.organ_type[c] != ORG_GLAND) continue;
                int rx = m.gland_rx[c];
                float p_reef = (rx == RX_REEF) ? m.g_eff[RX_REEF] : 0.0f;
                float p_pred = (rx == RX_PRED) ? m.g_eff[RX_PRED] : 0.0f;
                if (p_reef < 1e-4f && p_pred < 1e-4f) continue;
                size_t ag_off = (size_t)(s * CFL_MAX_CH + c) * ttot + idx;
                float a = buf_A[ag_off];
                if (a <= 1e-6f) continue;

                if (p_reef >= 1e-4f && bv < B_reef_cap && photic > 1e-4f) {
                    float dm = cfg.kappa_sec * photic * u_reef * m_surp * p_reef * a * (B_reef_cap - bv) * dt;
                    float a0v = buf_A[a0_off];
                    float avail = a0v + a;
                    if (dm > 0.20f * avail) dm = 0.20f * avail;
                    float from0 = fminf(dm, a0v);
                    float fromg = dm - from0;
                    float na0 = a0v - from0;
                    float nag = a - fromg;
                    buf_A[a0_off] = na0;
                    a = nag;
                    buf_A[ag_off] = a;
                    double dm_act = ((double)a0v - (double)na0) + ((double)(a + fromg) - (double)nag);
                    double e_dm = CFL_G_A * dm_act;
                    float bv_new = bv + (float)(0.80 * e_dm / CFL_G_B);
                    double e_b_act = CFL_G_B * ((double)bv_new - (double)bv);
                    bv = bv_new;
                    dH_loc += e_dm - e_b_act;
                }
                if (p_pred >= 1e-4f && bv > 1e-7f) {
                    float dchip = fminf(bv, cfg.kappa_chip * p_pred * a * bv * dt);
                    float bv_new = bv - dchip;
                    dH_loc += CFL_G_B * ((double)bv - (double)bv_new);
                    bv = bv_new;
                }
            }
        }

        if (cfg.enable_toxin) {
            /* (a) CTRNN-gated (u_tox) ink/toxin plume secretion (1:1 biomass -> T, WTA kin-tag) */
            float u_tox_raw = c_clampf(0.50f + 0.50f * m.nn_out5, 0.0f, 1.0f);
            float u_tox = (u_tox_raw > 0.20f) ? ((u_tox_raw - 0.20f) / 0.80f) : 0.0f;
            if (u_tox > 1e-4f && cfg.kappa_tox > 0.0f) {
                size_t a0_off = (size_t)s * CFL_MAX_CH * ttot + idx;
                for (uint32_t c = 1u; c < m.n_ch; c++) {
                    if (!m.organ_expressed[c] || m.organ_type[c] != ORG_TOXIN) continue;
                    size_t at_off = (size_t)(s * CFL_MAX_CH + c) * ttot + idx;
                    float a = buf_A[at_off];
                    if (a <= 1e-6f) continue;
                    float head = tmax - tv;
                    if (head <= 1e-6f) continue;
                    float sat = a / (a + 0.20f);
                    float dm = cfg.kappa_tox * u_tox * sat * a * dt;
                    float a0v = buf_A[a0_off];
                    float avail = a0v + a;
                    if (dm > 0.20f * avail) dm = 0.20f * avail;
                    if (dm > head) dm = head;
                    if (dm <= 1e-8f) continue;
                    float from0 = fminf(dm, a0v);
                    float fromt = dm - from0;
                    float na0 = a0v - from0;
                    float nat = a - fromt;
                    buf_A[a0_off] = na0;
                    buf_A[at_off] = nat;
                    double dm_act = ((double)a0v - (double)na0) + ((double)a - (double)nat);
                    float old_t = tv;
                    float new_t = old_t + (float)dm_act;
                    tv = new_t;
                    if ((float)dm_act >= old_t || old_t <= 1e-5f) {
                        tk0 = m.kin_tag0;
                        tk1 = m.kin_tag1;
                    }
                    double e_err = CFL_G_A * dm_act - CFL_G_TOX * ((double)new_t - (double)old_t);
                    if (e_err != 0.0) dH_loc += e_err;
                }
            }

            /* (b) Foreign toxin plume burn (100% -> Heat H, zero Fdet farming, WTA kin-immune) */
            float burn_px = 0.0f;
            if (cfg.lam_plume_dmg > 0.0f && tv > 1e-4f) {
                float dk0 = tk0 - m.kin_tag0, dk1 = tk1 - m.kin_tag1;
                if (dk0 * dk0 + dk1 * dk1 > dkin2) {
                    float mt = 0.0f, msh = 0.0f;
                    for (uint32_t c = 0u; c < m.n_ch; c++) {
                        if (!m.organ_expressed[c]) continue;
                        float v = buf_A[(size_t)(s * CFL_MAX_CH + c) * ttot + idx];
                        mt += v;
                        if (m.organ_type[c] == ORG_SHELL) msh += v;
                    }
                    if (mt > 1e-7f) {
                        float sh_f = msh / mt;
                        float frac = c_clampf((cfg.lam_plume_dmg * tv * dt) / (1.0f + 0.5f * cfg.gamma_sh * sh_f), 0.0f, 0.25f);
                        double burned = 0.0;
                        for (uint32_t c = 0u; c < m.n_ch; c++) {
                            if (!m.organ_expressed[c]) continue;
                            size_t coff = (size_t)(s * CFL_MAX_CH + c) * ttot + idx;
                            float old = buf_A[coff];
                            if (old <= 0.0f) continue;
                            float loss = old * frac;
                            float nv = old - loss;
                            buf_A[coff] = nv;
                            burned += (double)old - (double)nv;
                        }
                        if (burned > 0.0) {
                            dH_loc += CFL_G_A * burned;
                            burn_px = (float)(2.0 * burned);
                        }
                    }
                }
            }
            buf_tox_burn_px[(size_t)s * ttot + idx] = burn_px;
        }
    }

    w_Fdet[wi] = fd_m;
    w_B[wi] = bv;
    if (cfg.enable_toxin) {
        w_T[wi] = tv;
        w_Tk0[wi] = tk0;
        w_Tk1[wi] = tk1;
    }
    w_dH[wi] += dH_loc;
}

__global__ void k_tox_pain_reduce(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    float * __restrict__ buf_tox_burn_px)
{
    __shared__ double s_p[256];
    const CflCudaCfg cfg = *cfg_ptr;
    if (!cfg.enable_toxin) return;
    const uint32_t s = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    CflCudaOrgMeta &m = metas[s];
    if (!m.alive) return;
    const uint32_t ttot = cfg.ttot;
    float *bp = buf_tox_burn_px + (size_t)s * ttot;
    double l_p = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += 256u) {
        l_p += (double)bp[idx];
        bp[idx] = 0.0f;
    }
    s_p[tid] = l_p;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1) {
        if (tid < st) s_p[tid] += s_p[tid + st];
        __syncthreads();
    }
    if (tid == 0 && s_p[0] > 0.0) {
        m.pain_accum += (float)s_p[0];
    }
}

/* --- Two-Pass Deterministic Predation on GPU --- */
__global__ void k_pred_prep(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    float * __restrict__ buf_prey_M,
    float * __restrict__ buf_prey_sh_frac,
    float * __restrict__ buf_prey_tox_sat,
    float * __restrict__ buf_raw_jaw,
    float * __restrict__ buf_pred_venom_px)
{
    __shared__ double s_mt[256], s_mg[256], s_msh[256];
    const uint32_t slot = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const uint32_t tg_size = blockDim.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];
    if (!m.alive || !cfg.enable_predation) return;

    const uint32_t ttot = cfg.ttot, n_ch = m.n_ch;
    double l_mt = 0.0, l_mg = 0.0, l_msh = 0.0;
    uint32_t is_rf = 0u;
    for (uint32_t c = 1u; c < n_ch; c++) {
        if (m.organ_expressed[c] && m.organ_type[c] == ORG_GLAND && m.gland_rx[c] == RX_REEF) {
            is_rf = 1u; break;
        }
    }

    for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
        float mj = 0.0f, msh = 0.0f, mg = 0.0f, mtox = 0.0f;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float v = buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
            mj += v;
            uint32_t tp = m.organ_type[c];
            if (tp == ORG_SHELL) msh += v;
            else if (tp == ORG_TOXIN) mtox += v;
            else if (c >= 1u && tp == ORG_GLAND && m.gland_rx[c] == RX_PRED) mg += v;
        }
        l_mt += (double)mj;
        l_mg += (double)mg;
        l_msh += (double)msh;
        buf_prey_M[(size_t)slot * ttot + idx] = mj;
        buf_prey_sh_frac[(size_t)slot * ttot + idx] = (mj > 1e-7f) ? (msh / mj) : 0.0f;
        buf_prey_tox_sat[(size_t)slot * ttot + idx] = (mtox > 1e-6f && mj > 1e-7f) ? ((mtox / (mtox + 0.20f)) * (mtox / mj)) : 0.0f;
        buf_pred_venom_px[(size_t)slot * ttot + idx] = 0.0f;
    }
    s_mt[tid] = l_mt; s_mg[tid] = l_mg; s_msh[tid] = l_msh;
    __syncthreads();
    for (uint32_t s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_mt[tid] += s_mt[tid + s];
            s_mg[tid] += s_mg[tid + s];
            s_msh[tid] += s_msh[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        double m_pr = s_mt[0];
        m.prey_tot_mass = (float)m_pr;
        m.prey_is_rf = is_rf;
        m.pred_mass = (float)m_pr;
        m.pred_gl_mass = (float)s_mg[0];
        m.pred_sh_frac = (m_pr > 1e-6) ? (float)(s_msh[0] / m_pr) : 0.0f;
        m.pred_did_bite = 0u;
        float u_bite = c_clampf(0.50f + 0.50f * m.nn_out2, 0.0f, 1.0f);
        m.pred_u_bite = u_bite;
        float hs_pr = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
        float sat_thresh = fmaxf(240.0f, 1.85f * m.bud_mass_thresh) * hs_pr * hs_pr;
        float sat_scale = (m_pr > (double)sat_thresh) ? (1.0f / (1.0f + ((float)m_pr - sat_thresh) / 60.0f)) : 1.0f;
        uint32_t ip = 0u;
        for (uint32_t c = 1u; c < n_ch; c++) {
            float pw = 0.0f;
            if (m.organ_expressed[c] && m.organ_type[c] == ORG_GLAND &&
                m.gland_rx[c] == RX_PRED && m.g_eff[RX_PRED] > 0.01f) {
                pw = u_bite * m.g_eff[RX_PRED] * sat_scale;
                if (u_bite > 1e-4f) ip = 1u;
            }
            m.pred_pow_ch[c] = pw;
        }
        m.is_pred = ip;
    }
    __syncthreads();

    if (m.is_pred) {
        for (uint32_t idx = tid; idx < ttot; idx += tg_size) {
            float aj = 0.0f;
            for (uint32_t c = 1u; c < n_ch; c++) {
                if (m.pred_pow_ch[c] > 0.0f) {
                    aj += m.pred_pow_ch[c] * buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
                }
            }
            buf_raw_jaw[(size_t)slot * ttot + idx] = aj;
        }
    }
}

__global__ void k_pred_halo(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_raw_jaw,
    float * __restrict__ buf_sm_jaw)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = active_slots[blockIdx.z];
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T, maskT = cfg.maskT, ttot = cfg.ttot;
    if (x >= T || y >= T) return;
    const CflCudaOrgMeta &m = metas[slot];
    if (!m.alive || !m.is_pred) return;

    const float *raw = buf_raw_jaw + (size_t)slot * ttot;
    float best = raw[y * T + x];
    for (int dy = -2; dy <= 2; dy++) {
        uint32_t sy = (uint32_t)((int32_t)y + dy) & maskT;
        for (int dx = -2; dx <= 2; dx++) {
            int r2 = dx * dx + dy * dy;
            if (r2 == 0 || r2 > 6) continue;
            uint32_t sx = (uint32_t)((int32_t)x + dx) & maskT;
            float hv = 0.85f * raw[sy * T + sx];
            if (hv > best) best = hv;
        }
    }
    buf_sm_jaw[(size_t)slot * ttot + y * T + x] = best;
}

__global__ void k_pred_build_pairs(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    CflCudaOrgMeta * __restrict__ metas,
    uint32_t * __restrict__ prey_preds)
{
    uint32_t aj = blockIdx.x * blockDim.x + threadIdx.x;
    if (aj >= n_active) return;
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t j = active_slots[aj];
    CflCudaOrgMeta &prey = metas[j];
    if (!prey.alive || !cfg.enable_predation) {
        prey.prey_n_preds = 0u;
        return;
    }

    const float Nf = (float)cfg.world_N;
    const float max_dist2 = (float)cfg.T * (float)cfg.T;
    const float dkin2 = cfg.delta_kin * cfg.delta_kin;
    const uint32_t base_off = j * cfg.n_slots;
    uint32_t np = 0u;

    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t i = active_slots[ai];
        if (i == j) continue;
        const CflCudaOrgMeta &pr = metas[i];
        if (!pr.alive || !pr.is_pred) continue;
        float dx = c_torus_delta(pr.com_wx, prey.com_wx, Nf);
        float dy = c_torus_delta(pr.com_wy, prey.com_wy, Nf);
        if (dx * dx + dy * dy > max_dist2) continue;
        float dk0 = pr.kin_tag0 - prey.kin_tag0;
        float dk1 = pr.kin_tag1 - prey.kin_tag1;
        if (dk0 * dk0 + dk1 * dk1 <= dkin2) continue;
        prey_preds[base_off + np++] = i;
    }
    prey.prey_n_preds = np;
}

__global__ void k_pred_pass1(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ prey_preds,
    const float * __restrict__ buf_prey_M,
    const float * __restrict__ buf_prey_sh_frac,
    const float * __restrict__ buf_prey_tox_sat,
    const float * __restrict__ buf_sm_jaw,
    const float * __restrict__ w_B,
    float * __restrict__ buf_prey_demand)
{
    uint32_t tx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ty = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t j = active_slots[blockIdx.z];
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T, ttot = cfg.ttot, N = cfg.world_N, maskN = cfg.maskN;
    if (tx >= T || ty >= T) return;
    const CflCudaOrgMeta &prey = metas[j];
    if (!prey.alive || prey.prey_n_preds == 0u) return;

    uint32_t idx = ty * T + tx;
    float mj = buf_prey_M[(size_t)j * ttot + idx];
    if (mj <= 1e-7f) {
        buf_prey_demand[(size_t)j * ttot + idx] = 0.0f;
        return;
    }

    uint32_t wx = (uint32_t)(prey.ox + (int32_t)tx) & maskN;
    uint32_t wy = (uint32_t)(prey.oy + (int32_t)ty) & maskN;
    float bv = w_B[wy * N + wx];
    float rf_cov_mult = prey.prey_is_rf ? 1.35f : 0.55f;
    float b_sat = bv / (bv + 0.25f);
    float bcov = cfg.enable_reef ? fminf(rf_cov_mult * cfg.beta_B_cover * b_sat, cfg.reef_cover_cap) : 0.0f;
    float tox_det = cfg.enable_toxin ? (1.0f + 4.5f * buf_prey_tox_sat[(size_t)j * ttot + idx]) : 1.0f;
    float atten = (1.0f + cfg.gamma_sh * buf_prey_sh_frac[(size_t)j * ttot + idx]) * (1.0f + bcov) * tox_det;

    float dem = 0.0f;
    const uint32_t base_off = j * cfg.n_slots;
    for (uint32_t pi = 0u; pi < prey.prey_n_preds; pi++) {
        uint32_t pr_slot = prey_preds[base_off + pi];
        const CflCudaOrgMeta &pr = metas[pr_slot];
        uint32_t ptx = (wx - (uint32_t)pr.ox) & maskN;
        uint32_t pty = (wy - (uint32_t)pr.oy) & maskN;
        if (ptx >= T || pty >= T) continue;
        float ag_eff = buf_sm_jaw[(size_t)pr_slot * ttot + pty * T + ptx];
        if (ag_eff <= 1e-8f) continue;
        float gape = c_clampf(powf(pr.pred_mass / (prey.prey_tot_mass + 1e-6f), 0.35f), cfg.gape_floor, 1.30f);
        dem += (cfg.lam_eat * gape * ag_eff * mj * cfg.dt) / atten;
    }
    buf_prey_demand[(size_t)j * ttot + idx] = dem;
}

__global__ void k_pred_pass2_world(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    const CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ prey_preds,
    const float * __restrict__ buf_prey_M,
    const float * __restrict__ buf_prey_sh_frac,
    const float * __restrict__ buf_prey_tox_sat,
    const float * __restrict__ buf_prey_demand,
    const float * __restrict__ buf_sm_jaw,
    float * __restrict__ buf_A,
    const float * __restrict__ w_B,
    float * __restrict__ w_Fdet,
    double * __restrict__ w_dH,
    float * __restrict__ buf_prey_bitten_px,
    float * __restrict__ buf_pred_venom_px)
{
    uint32_t wx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t wy = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    if (wx >= N || wy >= N || !cfg.enable_predation) return;

    uint32_t wi = wy * N + wx;
    float fd_m = w_Fdet[wi];
    const float bv = w_B[wi];
    double dH_loc = 0.0;

    for (uint32_t aj = 0u; aj < n_active; aj++) {
        uint32_t j = active_slots[aj];
        const CflCudaOrgMeta &prey = metas[j];
        if (!prey.alive || prey.prey_n_preds == 0u) continue;
        uint32_t tx = (wx - (uint32_t)prey.ox) & maskN;
        uint32_t ty = (wy - (uint32_t)prey.oy) & maskN;
        if (tx >= T || ty >= T) continue;
        uint32_t idx = ty * T + tx;

        float mj = buf_prey_M[(size_t)j * ttot + idx];
        float dem = buf_prey_demand[(size_t)j * ttot + idx];
        if (mj <= 1e-7f || dem <= 1e-12f) {
            buf_prey_bitten_px[(size_t)j * ttot + idx] = 0.0f;
            continue;
        }

        float rf_cov_mult = prey.prey_is_rf ? 1.35f : 0.55f;
        float b_sat = bv / (bv + 0.25f);
        float bcov = cfg.enable_reef ? fminf(rf_cov_mult * cfg.beta_B_cover * b_sat, cfg.reef_cover_cap) : 0.0f;
        float tox_sat_px = buf_prey_tox_sat[(size_t)j * ttot + idx];
        float tox_det = cfg.enable_toxin ? (1.0f + 4.5f * tox_sat_px) : 1.0f;
        float atten = (1.0f + cfg.gamma_sh * buf_prey_sh_frac[(size_t)j * ttot + idx]) * (1.0f + bcov) * tox_det;
        float sc = (dem > 0.85f * mj) ? (0.85f * mj / dem) : 1.0f;

        double px_bitten = 0.0;
        const uint32_t base_off = j * cfg.n_slots;
        for (uint32_t pi = 0u; pi < prey.prey_n_preds; pi++) {
            uint32_t pr_slot = prey_preds[base_off + pi];
            const CflCudaOrgMeta &pr = metas[pr_slot];
            uint32_t ptx = (wx - (uint32_t)pr.ox) & maskN;
            uint32_t pty = (wy - (uint32_t)pr.oy) & maskN;
            if (ptx >= T || pty >= T) continue;
            uint32_t pidx = pty * T + ptx;
            float ag_eff = buf_sm_jaw[(size_t)pr_slot * ttot + pidx];
            if (ag_eff <= 1e-8f) continue;

            float gape = c_clampf(powf(pr.pred_mass / (prey.prey_tot_mass + 1e-6f), 0.35f), cfg.gape_floor, 1.30f);
            float dm_raw = (cfg.lam_eat * gape * ag_eff * mj * cfg.dt) / atten;
            float dm = sc * dm_raw;
            float frac_rem = dm / mj;

            double dm_act = 0.0;
            for (uint32_t c = 0u; c < prey.n_ch; c++) {
                if (!prey.organ_expressed[c]) continue;
                size_t coff = (size_t)(j * CFL_MAX_CH + c) * ttot + idx;
                float cur = buf_A[coff];
                float take = fminf(cur, cur * frac_rem);
                buf_A[coff] = cur - take;
                dm_act += (double)take;
            }
            if (dm_act <= 0.0) continue;

            px_bitten += dm_act;
            size_t pa0_off = (size_t)pr_slot * CFL_MAX_CH * ttot + pidx;
            float p_a0_old = buf_A[pa0_off];
            float p_a0_new = p_a0_old + (float)((double)cfg.pred_eff * dm_act);
            buf_A[pa0_off] = p_a0_new;
            double e_tot = CFL_G_A * dm_act;
            double e_pred_act = CFL_G_A * ((double)p_a0_new - (double)p_a0_old);
            double rem = 1.0 - (double)cfg.pred_eff;
            float fd_new = fd_m + (float)((2.0 / 3.0) * rem * e_tot / CFL_G_FDET);
            double e_fd_act = CFL_G_FDET * ((double)fd_new - (double)fd_m);
            fd_m = fd_new;
            dH_loc += e_tot - e_pred_act - e_fd_act;

            /* Phase 2: Pre-bite contact venom burn against biting hunter (attenuated by hunter Shell, 100% -> Heat H) */
            float tox_sat = buf_prey_tox_sat[(size_t)j * ttot + idx];
            if (cfg.enable_toxin && cfg.lam_venom > 0.0f && tox_sat > 1e-5f) {
                float v_atten = 1.0f + cfg.gamma_sh * pr.pred_sh_frac;
                float v_req = (float)((double)cfg.lam_venom * (double)tox_sat * dm_act / (double)v_atten);
                float p_a0 = p_a0_new;
                float v_burn = fminf(v_req, 0.60f * p_a0);
                if (v_burn > 1e-8f) {
                    float p_after = p_a0 - v_burn;
                    buf_A[pa0_off] = p_after;
                    double v_act = (double)p_a0 - (double)p_after;
                    dH_loc += CFL_G_A * v_act;
                    buf_pred_venom_px[(size_t)pr_slot * ttot + pidx] += (float)(4.0 * v_act);
                }
            }
        }
        buf_prey_bitten_px[(size_t)j * ttot + idx] = (float)px_bitten;
    }
    w_Fdet[wi] = fd_m;
    w_dH[wi] += dH_loc;
}

/* Parallel 3-stage predation summary, kill capture, and active bite cost
 * (Replaces legacy <<<1,1>>> serial pixel loop -> ~1000x faster when predators radiate!) */
__global__ void k_pred_prey_summary(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ prey_preds,
    const float * __restrict__ buf_prey_M,
    const float * __restrict__ buf_prey_sh_frac,
    const float * __restrict__ buf_prey_tox_sat,
    const float * __restrict__ buf_prey_demand,
    const float * __restrict__ buf_sm_jaw,
    const float * __restrict__ buf_prey_bitten_px,
    const float * __restrict__ buf_A,
    const float * __restrict__ w_B,
    double * __restrict__ prey_tot_bitten,
    double * __restrict__ prey_m_rem,
    double * __restrict__ pred_bite)
{
    __shared__ double s_b[256];
    __shared__ double s_m[256];

    const uint32_t j = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &prey = metas[j];

    if (!cfg.enable_predation || !prey.alive || prey.prey_n_preds == 0u) {
        if (tid == 0u) {
            prey_tot_bitten[j] = 0.0;
            prey_m_rem[j] = 0.0;
        }
        return;
    }

    const uint32_t T = cfg.T, ttot = cfg.ttot, N = cfg.world_N, maskN = cfg.maskN;
    double lb = 0.0, lm = 0.0;
    const size_t j_off = (size_t)j * ttot;
    for (uint32_t idx = tid; idx < ttot; idx += 256u) {
        float pb = buf_prey_bitten_px[j_off + idx];
        if (pb > 0.0f) lb += (double)pb;
        for (uint32_t c = 0u; c < prey.n_ch; c++) {
            if (prey.organ_expressed[c]) {
                lm += (double)buf_A[(size_t)(j * CFL_MAX_CH + c) * ttot + idx];
            }
        }
    }
    s_b[tid] = lb;
    s_m[tid] = lm;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            s_b[tid] += s_b[tid + s];
            s_m[tid] += s_m[tid + s];
        }
        __syncthreads();
    }
    const double total_bitten = s_b[0];
    if (tid == 0u) {
        if (total_bitten > 0.0) prey.pain_accum += (float)total_bitten;
        prey_tot_bitten[j] = total_bitten;
        prey_m_rem[j] = s_m[0];
    }
    if (total_bitten <= 1e-6) return;

    const uint32_t n_pr = prey.prey_n_preds;
    const uint32_t base_off = j * cfg.n_slots;
    const float rf_cov_mult = prey.prey_is_rf ? 1.35f : 0.55f;

    for (uint32_t p0 = 0u; p0 < n_pr; p0 += 16u) {
        const uint32_t chunk = (n_pr - p0 < 16u) ? (n_pr - p0) : 16u;
        double loc[16];
        for (uint32_t k = 0u; k < chunk; k++) loc[k] = 0.0;

        for (uint32_t idx = tid; idx < ttot; idx += 256u) {
            float mj = buf_prey_M[j_off + idx];
            float dem = buf_prey_demand[j_off + idx];
            if (mj <= 1e-7f || dem <= 1e-12f) continue;
            uint32_t tx = idx % T, ty = idx / T;
            uint32_t wx = (uint32_t)(prey.ox + (int32_t)tx) & maskN;
            uint32_t wy = (uint32_t)(prey.oy + (int32_t)ty) & maskN;
            float bv = w_B[wy * N + wx];
            float b_sat = bv / (bv + 0.25f);
            float bcov = cfg.enable_reef ? fminf(rf_cov_mult * cfg.beta_B_cover * b_sat, cfg.reef_cover_cap) : 0.0f;
            float tox_det = cfg.enable_toxin ? (1.0f + 4.5f * buf_prey_tox_sat[j_off + idx]) : 1.0f;
            float atten = (1.0f + cfg.gamma_sh * buf_prey_sh_frac[j_off + idx]) * (1.0f + bcov) * tox_det;
            float sc = (dem > 0.85f * mj) ? (0.85f * mj / dem) : 1.0f;
            double rem_factor = 1.0;
            const uint32_t p_end = p0 + chunk;
            for (uint32_t pi = 0u; pi < p_end; pi++) {
                uint32_t pr_slot = prey_preds[base_off + pi];
                const CflCudaOrgMeta &pr = metas[pr_slot];
                uint32_t ptx = (wx - (uint32_t)pr.ox) & maskN;
                uint32_t pty = (wy - (uint32_t)pr.oy) & maskN;
                if (ptx >= T || pty >= T) continue;
                float ag_eff = buf_sm_jaw[(size_t)pr_slot * ttot + pty * T + ptx];
                if (ag_eff <= 1e-8f) continue;
                float gape = c_clampf(powf(pr.pred_mass / (prey.prey_tot_mass + 1e-6f), 0.35f), cfg.gape_floor, 1.30f);
                float dm_raw = (cfg.lam_eat * gape * ag_eff * mj * cfg.dt) / atten;
                float frac_rem = (sc * dm_raw) / mj;
                double take_f = fmin(1.0, (double)frac_rem);
                double dm_act = (double)mj * rem_factor * take_f;
                rem_factor *= (1.0 - take_f);
                if (pi >= p0) loc[pi - p0] += dm_act;
            }
        }
        for (uint32_t k = 0u; k < chunk; k++) {
            s_b[tid] = loc[k];
            __syncthreads();
            for (uint32_t s = 128u; s > 0u; s >>= 1) {
                if (tid < s) s_b[tid] += s_b[tid + s];
                __syncthreads();
            }
            if (tid == 0u) pred_bite[(size_t)base_off + (p0 + k)] = s_b[0];
            __syncthreads();
        }
    }
}

__global__ void k_pred_apply_kills(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    CflCudaOrgMeta * __restrict__ metas,
    const uint32_t * __restrict__ prey_preds,
    const double * __restrict__ prey_tot_bitten,
    const double * __restrict__ prey_m_rem,
    const double * __restrict__ pred_bite,
    float * __restrict__ buf_A,
    float * __restrict__ w_Fdet,
    double * __restrict__ w_dH,
    double * __restrict__ w_dS,
    double * __restrict__ pred_bitten_tot,
    uint32_t * __restrict__ d_total_kills)
{
    __shared__ double s_red[256];
    const uint32_t tid = threadIdx.x;
    const CflCudaCfg cfg = *cfg_ptr;
    if (!cfg.enable_predation) return;
    const uint32_t ttot = cfg.ttot, N = cfg.world_N, maskN = cfg.maskN;

    for (uint32_t s = tid; s < cfg.n_slots; s += 256u) pred_bitten_tot[s] = 0.0;
    __syncthreads();

    for (uint32_t aj = 0u; aj < n_active; aj++) {
        uint32_t j = active_slots[aj];
        double total_bitten = prey_tot_bitten[j];
        if (total_bitten <= 1e-6) continue;

        CflCudaOrgMeta &prey = metas[j];
        const uint32_t base_off = j * cfg.n_slots;
        const uint32_t n_pr = prey.prey_n_preds;

        if (tid == 0u) {
            for (uint32_t pi = 0u; pi < n_pr; pi++) {
                uint32_t pr_slot = prey_preds[base_off + pi];
                pred_bitten_tot[pr_slot] += pred_bite[(size_t)base_off + pi];
            }
        }
        __syncthreads();

        if (prey_m_rem[j] >= (double)cfg.tiny_death_mass) continue;

        double l_clr = 0.0;
        for (uint32_t c = 0u; c < prey.n_ch; c++) {
            float *ac = buf_A + (size_t)(j * CFL_MAX_CH + c) * ttot;
            for (uint32_t idx = tid; idx < ttot; idx += 256u) {
                float v = ac[idx];
                if (v > 0.0f) { l_clr += (double)v; ac[idx] = 0.0f; }
            }
        }
        s_red[tid] = l_clr;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        const double m_cleared = s_red[0];
        if (tid == 0u) {
            prey.alive = 0u;
            (*d_total_kills)++;
        }
        __syncthreads();

        if (m_cleared > 0.0) {
            const double target_capture = (double)cfg.pred_eff * m_cleared;
            double actual_captured = 0.0;
            for (uint32_t pi = 0u; pi < n_pr; pi++) {
                double pb = pred_bite[(size_t)base_off + pi];
                if (pb <= 0.0) continue;
                uint32_t pr_slot = prey_preds[base_off + pi];
                if (!metas[pr_slot].alive) continue;
                double share_m = target_capture * (pb / total_bitten);
                float *a0 = buf_A + (size_t)pr_slot * CFL_MAX_CH * ttot;

                double l_mc = 0.0;
                for (uint32_t ti = tid; ti < ttot; ti += 256u) l_mc += (double)a0[ti];
                s_red[tid] = l_mc;
                __syncthreads();
                for (uint32_t s = 128u; s > 0u; s >>= 1) {
                    if (tid < s) s_red[tid] += s_red[tid + s];
                    __syncthreads();
                }
                const double mc = s_red[0];
                __syncthreads();
                if (mc > 1e-6) {
                    const float sc_add = (float)(1.0 + share_m / mc);
                    double l_cap = 0.0;
                    for (uint32_t ti = tid; ti < ttot; ti += 256u) {
                        float old = a0[ti];
                        if (old > 0.0f) {
                            float nv = old * sc_add;
                            a0[ti] = nv;
                            l_cap += (double)(nv - old);
                        }
                    }
                    s_red[tid] = l_cap;
                    __syncthreads();
                    for (uint32_t s = 128u; s > 0u; s >>= 1) {
                        if (tid < s) s_red[tid] += s_red[tid + s];
                        __syncthreads();
                    }
                    if (tid == 0u) actual_captured += s_red[0];
                    __syncthreads();
                }
            }
            if (tid == 0u) {
                double e_rem = CFL_G_A * (m_cleared - actual_captured);
                uint32_t kwi = (((uint32_t)(int32_t)roundf(prey.com_wy)) & maskN) * N +
                               (((uint32_t)(int32_t)roundf(prey.com_wx)) & maskN);
                if (e_rem > 0.0) {
                    if (cfg.enable_food) {
                        float add_f = (float)(0.60 * e_rem / CFL_G_FDET);
                        float nf = w_Fdet[kwi] + add_f;
                        if (nf > cfg.F_max) {
                            w_dS[kwi] += CFL_G_FDET * (double)(nf - cfg.F_max);
                            nf = cfg.F_max;
                        }
                        w_Fdet[kwi] = nf;
                        w_dH[kwi] += 0.40 * e_rem;
                    } else {
                        w_dH[kwi] += e_rem;
                    }
                } else if (e_rem < 0.0) {
                    w_dH[kwi] += e_rem;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void k_pred_bite_cost(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    const double * __restrict__ pred_bitten_tot,
    const float * __restrict__ buf_pred_venom_px,
    float * __restrict__ buf_A)
{
    __shared__ double s_red[256];
    const CflCudaCfg cfg = *cfg_ptr;
    if (!cfg.enable_predation) return;

    const uint32_t s = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    CflCudaOrgMeta &o = metas[s];
    if (!o.alive || !o.is_pred) return;

    /* Deterministically reduce contact-venom recoil pain into o.pain_accum */
    const uint32_t ttot = cfg.ttot;
    if (cfg.enable_toxin) {
        double l_vp = 0.0;
        const float *vp = buf_pred_venom_px + (size_t)s * ttot;
        for (uint32_t ti = tid; ti < ttot; ti += 256u) l_vp += (double)vp[ti];
        s_red[tid] = l_vp;
        __syncthreads();
        for (uint32_t st = 128u; st > 0u; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        if (tid == 0 && s_red[0] > 0.0) o.pain_accum += (float)s_red[0];
        __syncthreads();
    }

    if (cfg.c_bite <= 0.0f || o.pred_gl_mass <= 1e-6f) return;

    const float u_bite = o.pred_u_bite;
    const float drive_sq = (pred_bitten_tot[s] > 1e-6) ? (u_bite * u_bite) : (0.22f * u_bite * u_bite);
    if (drive_sq <= 1e-6f) return;

    float *a0 = buf_A + (size_t)s * CFL_MAX_CH * ttot;
    double l_mc = 0.0;
    for (uint32_t ti = tid; ti < ttot; ti += 256u) l_mc += (double)a0[ti];
    s_red[tid] = l_mc;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const double m_core = s_red[0];
    __syncthreads();
    if (m_core <= 1e-6) return;

    double req = (double)cfg.c_bite * (double)drive_sq * (double)o.pred_gl_mass * (double)cfg.dt;
    if (req > 0.20 * m_core) req = 0.20 * m_core;
    const float keep = (float)((m_core - req) / m_core);

    double l_rem = 0.0;
    for (uint32_t ti = tid; ti < ttot; ti += 256u) {
        float old = a0[ti];
        if (old > 0.0f) {
            float nv = old * keep;
            a0[ti] = nv;
            l_rem += (double)(old - nv);
        }
    }
    s_red[tid] = l_rem;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0u) o.dH_org += CFL_G_A * s_red[0];
}

/* --- v3.1b ORG_TENTACLE Exact Newton-3rd-Law Contact Grapple & Coral Reef Anchor --- */
__global__ void k_tent_prep(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_A,
    const float * __restrict__ w_B,
    float * __restrict__ buf_tot_M,
    float * __restrict__ buf_raw_tent)
{
    __shared__ double s_mt[256], s_mtn[256], s_msh[256], s_mtx[256], s_rf[256];
    const uint32_t slot = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &m = metas[slot];

    if (tid == 0u) {
        m.tent_touch = 0.0f;
        m.grapple_dx = 0.0f;
        m.grapple_dy = 0.0f;
        m.anchor_damp = 1.0f;
        m.tent_mass = 0.0f;
        m.tent_tot_mass = 0.0f;
        m.tent_sh_frac = 0.0f;
        m.tent_tox_frac = 0.0f;
        m.tent_c_reef = 0.0f;
    }
    if (!m.alive || !cfg.enable_tentacle || cfg.k_grapple <= 0.0f) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, N = cfg.world_N, maskN = cfg.maskN, n_ch = m.n_ch;
    double l_mt = 0.0, l_mtn = 0.0, l_msh = 0.0, l_mtx = 0.0, l_rf = 0.0;
    for (uint32_t idx = tid; idx < ttot; idx += 256u) {
        float mj = 0.0f, mtn = 0.0f, msh = 0.0f, mtx = 0.0f;
        for (uint32_t c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            float v = buf_A[(size_t)(slot * CFL_MAX_CH + c) * ttot + idx];
            mj += v;
            uint32_t tp = m.organ_type[c];
            if (tp == ORG_TENTACLE) mtn += v;
            else if (tp == ORG_SHELL) msh += v;
            else if (tp == ORG_TOXIN) mtx += v;
        }
        buf_tot_M[(size_t)slot * ttot + idx] = mj;
        buf_raw_tent[(size_t)slot * ttot + idx] = mtn;
        l_mt += (double)mj; l_mtn += (double)mtn; l_msh += (double)msh; l_mtx += (double)mtx;
        if (cfg.enable_reef && mtn > 1e-6f) {
            uint32_t wx = (uint32_t)(m.ox + (int32_t)(idx % T)) & maskN;
            uint32_t wy = (uint32_t)(m.oy + (int32_t)(idx / T)) & maskN;
            float bv = w_B[wy * N + wx];
            if (bv > 0.12f) l_rf += (double)mtn * (double)(bv - 0.12f);
        }
    }
    s_mt[tid] = l_mt; s_mtn[tid] = l_mtn; s_msh[tid] = l_msh; s_mtx[tid] = l_mtx; s_rf[tid] = l_rf;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            s_mt[tid]  += s_mt[tid + s];
            s_mtn[tid] += s_mtn[tid + s];
            s_msh[tid] += s_msh[tid + s];
            s_mtx[tid] += s_mtx[tid + s];
            s_rf[tid]  += s_rf[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
        float hs2 = hs * hs;
        double mt = s_mt[0];
        m.tent_tot_mass = (float)mt;
        m.tent_mass = (float)s_mtn[0];
        if (mt > 1e-6) {
            m.tent_sh_frac  = (float)(s_msh[0] / mt);
            m.tent_tox_frac = (float)(s_mtx[0] / mt);
        }
        m.tent_c_reef = (cfg.enable_reef && s_rf[0] > 1e-6)
            ? (float)(s_rf[0] / (s_rf[0] + 1.5 * (double)hs2)) : 0.0f;
    }
}

__global__ void k_tent_halo(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    const CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_raw_tent,
    float * __restrict__ buf_halo_tent)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t slot = active_slots[blockIdx.z];
    const CflCudaCfg cfg = *cfg_ptr;
    uint32_t T = cfg.T, maskT = cfg.maskT, ttot = cfg.ttot;
    if (x >= T || y >= T || !cfg.enable_tentacle) return;
    const CflCudaOrgMeta &m = metas[slot];
    float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    if (!m.alive || m.tent_mass <= 0.5f * hs * hs) return;

    const float *raw = buf_raw_tent + (size_t)slot * ttot;
    float best = raw[y * T + x];
    for (int dy = -2; dy <= 2; dy++) {
        uint32_t sy = (uint32_t)((int32_t)y + dy) & maskT;
        for (int dx = -2; dx <= 2; dx++) {
            int r2 = dx * dx + dy * dy;
            if (r2 == 0 || r2 > 6) continue;
            uint32_t sx = (uint32_t)((int32_t)x + dx) & maskT;
            float hv = 0.85f * raw[sy * T + sx];
            if (hv > best) best = hv;
        }
    }
    buf_halo_tent[(size_t)slot * ttot + y * T + x] = best;
}

__global__ void k_tent_grapple_pairs(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    CflCudaOrgMeta * __restrict__ metas,
    const float * __restrict__ buf_tot_M,
    const float * __restrict__ buf_halo_tent,
    double * __restrict__ pair_J,
    float * __restrict__ buf_A)
{
    __shared__ double s_red[256];
    const uint32_t i = active_slots[blockIdx.x];
    const uint32_t tid = threadIdx.x;
    const CflCudaCfg cfg = *cfg_ptr;
    CflCudaOrgMeta &oi = metas[i];
    if (!cfg.enable_tentacle || cfg.k_grapple <= 0.0f || !oi.alive) return;

    const float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const float hs2 = hs * hs;
    if (oi.tent_mass <= 0.5f * hs2) return;

    const uint32_t T = cfg.T, ttot = cfg.ttot, maskN = cfg.maskN;
    const float Nf = (float)cfg.world_N;
    const float dkin2 = cfg.delta_kin * cfg.delta_kin;
    const float u_tent = c_clampf(oi.nn_out6, -1.0f, 1.0f);
    const float pull = (u_tent >= 0.0f) ? (0.25f * u_tent) : (0.80f * (-u_tent));
    const float tent_str = sqrtf(oi.tent_mass / (oi.tent_mass + 8.0f * hs2));
    const size_t row_off = (size_t)i * cfg.n_slots;
    const float *halo = buf_halo_tent + (size_t)i * ttot;

    for (uint32_t s = tid; s < cfg.n_slots; s += 256u) pair_J[row_off + s] = 0.0;
    __syncthreads();

    double touch_sum = 0.0;
    double work_sum = 0.0;

    for (uint32_t aj = 0u; aj < n_active; aj++) {
        uint32_t j = active_slots[aj];
        if (j == i) continue;
        const CflCudaOrgMeta &oj = metas[j];
        if (!oj.alive || oj.tent_tot_mass <= 1e-6f) continue;
        float dcx = c_torus_delta(oj.com_wx, oi.com_wx, Nf);
        float dcy = c_torus_delta(oj.com_wy, oi.com_wy, Nf);
        if (dcx * dcx + dcy * dcy > (float)(T * T)) continue;
        float dk0 = oi.kin_tag0 - oj.kin_tag0;
        float dk1 = oi.kin_tag1 - oj.kin_tag1;
        if (dk0 * dk0 + dk1 * dk1 <= dkin2) continue;

        double lov = 0.0;
        const float *m_j = buf_tot_M + (size_t)j * ttot;
        for (uint32_t idx = tid; idx < ttot; idx += 256u) {
            float ht = halo[idx];
            if (ht <= 1e-6f) continue;
            uint32_t tx = idx % T, ty = idx / T;
            uint32_t wx = (uint32_t)(oi.ox + (int32_t)tx) & maskN;
            uint32_t wy = (uint32_t)(oi.oy + (int32_t)ty) & maskN;
            uint32_t jtx = (wx - (uint32_t)oj.ox) & maskN;
            uint32_t jty = (wy - (uint32_t)oj.oy) & maskN;
            if (jtx >= T || jty >= T) continue;
            float mj = m_j[jty * T + jtx];
            if (mj > 1e-6f) lov += (double)ht * (double)mj;
        }
        s_red[tid] = lov;
        __syncthreads();
        for (uint32_t st = 128u; st > 0u; st >>= 1) {
            if (tid < st) s_red[tid] += s_red[tid + st];
            __syncthreads();
        }
        double ov_ij = s_red[0];
        if (tid == 0u && ov_ij > 1e-6) {
            float c_ij = (float)(ov_ij / (ov_ij + 1.5 * (double)hs2));
            touch_sum += (double)c_ij;
            float dist = sqrtf(dcx * dcx + dcy * dcy);
            if (dist > 1.5f && pull > 1e-4f) {
                float slip = 1.0f / (1.0f + 2.5f * oj.tent_sh_frac);
                float tox_brk = 1.0f / (1.0f + 4.0f * oj.tent_tox_frac + 0.5f * oi.pain_accum);
                double J = (double)cfg.k_grapple * (double)c_ij * (double)pull * (double)slip * (double)tox_brk * (double)tent_str * (double)cfg.dt;
                pair_J[row_off + j] = J;
                work_sum += J;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float c_reef = oi.tent_c_reef;
        oi.tent_touch = c_clampf((float)touch_sum + 0.6f * c_reef, 0.0f, 1.0f);
        if (c_reef > 1e-4f && u_tent > 0.05f) {
            oi.anchor_damp = 1.0f / (1.0f + 4.5f * u_tent * c_reef);
            work_sum += 0.20 * (double)u_tent * (double)c_reef * (double)cfg.dt;
        }
        s_red[0] = work_sum;
    }
    __syncthreads();
    const double tot_work = s_red[0];
    if (tot_work <= 1e-7) return;

    float *a0 = buf_A + (size_t)i * CFL_MAX_CH * ttot;
    double l_mc = 0.0;
    for (uint32_t ti = tid; ti < ttot; ti += 256u) l_mc += (double)a0[ti];
    s_red[tid] = l_mc;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    const double m_core = s_red[0];
    __syncthreads();
    if (m_core <= 1e-6) return;

    double req = 0.008 * tot_work * m_core;
    if (req > 0.10 * m_core) req = 0.10 * m_core;
    const float keep = (float)((m_core - req) / m_core);
    double l_rem = 0.0;
    for (uint32_t ti = tid; ti < ttot; ti += 256u) {
        float old = a0[ti];
        if (old > 0.0f) {
            float nv = old * keep;
            a0[ti] = nv;
            l_rem += (double)(old - nv);
        }
    }
    s_red[tid] = l_rem;
    __syncthreads();
    for (uint32_t st = 128u; st > 0u; st >>= 1) {
        if (tid < st) s_red[tid] += s_red[tid + st];
        __syncthreads();
    }
    if (tid == 0u) oi.dH_org += CFL_G_A * s_red[0];
}

__global__ void k_tent_apply_and_clamp(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const uint32_t * __restrict__ active_slots,
    uint32_t n_active,
    CflCudaOrgMeta * __restrict__ metas,
    const double * __restrict__ pair_J)
{
    if (threadIdx.x != 0u) return;
    const CflCudaCfg cfg = *cfg_ptr;
    if (!cfg.enable_tentacle || cfg.k_grapple <= 0.0f) return;

    const float Nf = (float)cfg.world_N;
    const float hs = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const float hs2 = hs * hs;
    __shared__ double gdx[CFL_MAX_ORGS];
    __shared__ double gdy[CFL_MAX_ORGS];
    for (uint32_t a = 0u; a < n_active; a++) {
        uint32_t s = active_slots[a];
        gdx[s] = 0.0; gdy[s] = 0.0;
    }

    for (uint32_t ai = 0u; ai < n_active; ai++) {
        uint32_t i = active_slots[ai];
        const CflCudaOrgMeta &oi = metas[i];
        if (!oi.alive || oi.tent_mass <= 0.5f * hs2) continue;
        size_t row_off = (size_t)i * cfg.n_slots;
        for (uint32_t aj = 0u; aj < n_active; aj++) {
            uint32_t j = active_slots[aj];
            if (j == i) continue;
            double J = pair_J[row_off + j];
            if (J <= 0.0) continue;
            const CflCudaOrgMeta &oj = metas[j];
            float dcx = c_torus_delta(oj.com_wx, oi.com_wx, Nf);
            float dcy = c_torus_delta(oj.com_wy, oi.com_wy, Nf);
            float dist = sqrtf(dcx * dcx + dcy * dcy);
            if (dist <= 1.5f) continue;
            double ux = (double)(dcx / dist);
            double uy = (double)(dcy / dist);
            double mi = (double)oi.tent_tot_mass;
            double mj = (double)oj.tent_tot_mass;
            double msum = mi + mj + 1e-6;
            double di =  J * (mj / msum);
            double dj = -J * (mi / msum);
            gdx[i] += di * ux; gdy[i] += di * uy;
            gdx[j] += dj * ux; gdy[j] += dj * uy;
        }
    }

    const float max_g = 0.30f * cfg.max_disp;
    for (uint32_t a = 0u; a < n_active; a++) {
        uint32_t s = active_slots[a];
        float gx = (float)gdx[s];
        float gy = (float)gdy[s];
        float g2 = gx * gx + gy * gy;
        if (g2 > max_g * max_g) {
            float sc = max_g / sqrtf(g2);
            gx *= sc; gy *= sc;
        }
        metas[s].grapple_dx = gx;
        metas[s].grapple_dy = gy;
    }
}

/* --- Chemical Diffusion, Wisps, Washout, Reef Weathering & Bleaching --- */
__global__ void k_stamp_wisps(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const CflCudaWispData * __restrict__ wisps,
    float * __restrict__ s_in_field)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N;
    if (x >= N || y >= N) return;

    float val = cfg.r_bg;
    float t = (float)cfg.step_count;
    float w_orb = 6.2831853f / cfg.wisp_orbit_period;
    float w_blm = 6.2831853f / cfg.wisp_bloom_period;
    float r_orb = cfg.wisp_orbit_r;
    float Nf = (float)N;
    float sig = cfg.wisp_sigma;
    float inv2sw2 = 1.0f / (2.0f * sig * sig);
    float max_r2 = 9.0f * sig * sig;
    bool grace = (cfg.step_count <= 1600u);

    for (int m = 0; m < cfg.n_wisps; m++) {
        float amp = 0.0f;
        float r_use = r_orb;
        float w_use = w_orb;
        if (wisps->cradle[m]) {
            amp = 1.15f * cfg.wisp_amp;
            r_use = 15.0f;
            w_use = 2.0f * w_orb;
        } else if (grace) {
            amp = 0.75f * cfg.wisp_amp;
        } else if (sinf(w_blm * t + wisps->phi[m]) >= 0.25f) {
            amp = cfg.wisp_amp;
        }
        if (amp <= 0.0f) continue;
        float cx = c_wrap_pos(wisps->x0[m] + r_use * cosf(w_use * t + wisps->psi[m]), Nf);
        float cy = c_wrap_pos(wisps->y0[m] + r_use * sinf(w_use * t + wisps->psi[m]), Nf);
        float ddx = c_torus_delta((float)x, cx, Nf);
        float ddy = c_torus_delta((float)y, cy, Nf);
        float r2 = ddx * ddx + ddy * ddy;
        if (r2 < max_r2) {
            val += amp * expf(-r2 * inv2sw2);
        }
    }
    s_in_field[y * N + x] = val;
}

__global__ void k_diffuse_washout_field(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const float * __restrict__ F,
    float * __restrict__ Fn,
    const float * __restrict__ w_B,
    const float * __restrict__ w_shallows,
    const float * __restrict__ w_gyre,
    const float * __restrict__ w_trench,
    float * __restrict__ w_F1_mut,
    float * __restrict__ w_Fdet_mut,
    const float * __restrict__ s_in_field,
    float D0, float lam0, double g_pot,
    uint32_t is_f0, uint32_t is_fdet,
    double * __restrict__ w_dI,
    double * __restrict__ w_dS)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, maskN = cfg.maskN, halfN = N >> 1;
    if (x >= N || y >= N) return;

    uint32_t xm = (x - 1u) & maskN, xp = (x + 1u) & maskN;
    uint32_t ym = (y - 1u) & maskN, yp = (y + 1u) & maskN;
    uint32_t wi = y * N + x;
    float fv = F[wi];
    const float dt = cfg.dt, Fmax = cfg.F_max, gB = cfg.gamma_B_trap;
    const bool trap_f = (cfg.enable_reef != 0u && is_f0 == 0u);

    float d_c = trap_f ? (D0 / (1.0f + gB * w_B[wi])) : D0;
    float d_e = trap_f ? (D0 / (1.0f + gB * w_B[y  * N + xp])) : D0;
    float d_w = trap_f ? (D0 / (1.0f + gB * w_B[y  * N + xm])) : D0;
    float d_n = trap_f ? (D0 / (1.0f + gB * w_B[ym * N + x]))  : D0;
    float d_s = trap_f ? (D0 / (1.0f + gB * w_B[yp * N + x]))  : D0;

    float flux = 0.5f * (d_c + d_e) * (F[y  * N + xp] - fv)
               + 0.5f * (d_c + d_w) * (F[y  * N + xm] - fv)
               + 0.5f * (d_c + d_s) * (F[yp * N + x]  - fv)
               + 0.5f * (d_c + d_n) * (F[ym * N + x]  - fv);
    float f_new = fv + dt * flux;

    if (is_f0 != 0u) {
        float s_in = cfg.enable_wisps ? s_in_field[wi] : cfg.r_F_uniform;
        if (cfg.enable_wisps && cfg.enable_biomes) {
            s_in += 0.00012f * w_shallows[wi];
            float seas = sinf(6.2831853f * (float)cfg.step_count / 28000.0f);
            s_in *= (1.0f + 0.22f * seas * (w_shallows[wi] - w_trench[wi]));
            if (cfg.active_shock == SHOCK_BLEACH && cfg.active_shock_quad >= 0) {
                int32_t pq = ((x >= halfN) ? 1 : 0) | ((y >= halfN) ? 2 : 0);
                if (pq == (cfg.active_shock_quad ^ 3)) s_in *= 1.35f;
            }
            if (s_in < 0.0f) s_in = 0.0f;
        }
        float headroom = Fmax - f_new;
        if (headroom > 0.0f) {
            float dF_in = fminf(headroom, s_in * headroom * dt);
            if (cfg.active_shock == SHOCK_UPWELL && cfg.enable_cascade && cfg.enable_biomes && cfg.upwell_frac > 0.0f) {
                float w_up = c_clampf(w_trench[wi] + 0.50f * w_gyre[wi], 0.0f, 1.0f);
                float frac_redir = c_clampf(cfg.upwell_frac * w_up, 0.0f, 0.65f);
                float dF0_keep = dF_in * (1.0f - frac_redir);
                double e_redir = CFL_G_F0 * (double)(dF_in - dF0_keep);
                float f_after = f_new + dF0_keep;
                w_dI[wi] += CFL_G_F0 * ((double)f_after - (double)f_new);
                f_new = f_after;
                float add_f1 = (float)(0.60 * e_redir / CFL_G_F1);
                float add_fd = (float)(0.40 * e_redir / CFL_G_FDET);
                float f1_old = w_F1_mut[wi];
                float h1 = Fmax - f1_old;
                if (h1 > 0.0f) {
                    float a1 = fminf(h1, add_f1);
                    float f1_new = f1_old + a1;
                    w_F1_mut[wi] = f1_new;
                    w_dI[wi] += CFL_G_F1 * ((double)f1_new - (double)f1_old);
                }
                float fd_old = w_Fdet_mut[wi];
                float hd = Fmax - fd_old;
                if (hd > 0.0f) {
                    float ad = fminf(hd, add_fd);
                    float fd_new = fd_old + ad;
                    w_Fdet_mut[wi] = fd_new;
                    w_dI[wi] += CFL_G_FDET * ((double)fd_new - (double)fd_old);
                }
            } else {
                float f_after = f_new + dF_in;
                w_dI[wi] += g_pot * ((double)f_after - (double)f_new);
                f_new = f_after;
            }
        }
    }

    float lam_eff = lam0;
    if (trap_f) lam_eff /= (1.0f + 2.0f * w_B[wi]);
    if (is_fdet != 0u && cfg.enable_biomes) lam_eff *= (1.0f - 0.55f * w_trench[wi]);
    if (f_new > 0.0f && lam_eff > 0.0f) {
        float d_wash = fminf(f_new, lam_eff * f_new * dt);
        f_new -= d_wash;
        w_dS[wi] += g_pot * (double)d_wash;
    }

    if (f_new > Fmax) {
        w_dS[wi] += g_pot * (double)(f_new - Fmax);
        f_new = Fmax;
    } else if (f_new < 0.0f) {
        w_dS[wi] += g_pot * (double)f_new;
        f_new = 0.0f;
    }
    Fn[wi] = f_new;
}

__global__ void k_reef_erode(
    const CflCudaCfg * __restrict__ cfg_ptr,
    float * __restrict__ w_B,
    const float * __restrict__ w_shallows,
    const float * __restrict__ w_gyre,
    const float * __restrict__ w_trench,
    double * __restrict__ w_dH,
    double * __restrict__ w_dS)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, halfN = N >> 1;
    if (x >= N || y >= N || !cfg.enable_reef) return;

    uint32_t wi = y * N + x;
    float bv = w_B[wi];
    if (bv > cfg.B_max) {
        w_dS[wi] += CFL_G_B * (double)(bv - cfg.B_max);
        bv = cfg.B_max;
    }
    if (bv > 1e-8f) {
        float w_erode = cfg.enable_biomes ? (0.45f * w_shallows[wi] + 4.00f * w_gyre[wi] + 3.00f * w_trench[wi]) : 1.0f;
        bool bleach_active = (cfg.active_shock == SHOCK_BLEACH) ||
                             (cfg.enable_bleaching && cfg.bleach_period > 0 &&
                              ((int32_t)cfg.step_count % cfg.bleach_period) < cfg.bleach_dur);
        if (bleach_active) {
            int32_t bleach_q = (cfg.active_shock == SHOCK_BLEACH) ? cfg.active_shock_quad :
                               (((int32_t)cfg.step_count / cfg.bleach_period) & 3);
            int32_t pq = ((x >= halfN) ? 1 : 0) | ((y >= halfN) ? 2 : 0);
            if (pq == bleach_q) {
                float bm = (cfg.bleach_mult > 1.0f) ? cfg.bleach_mult : 5.5f;
                w_erode *= bm;
            }
        }
        float lam = w_erode * ((bv < cfg.B_crit) ? cfg.lam_B_crumb : (cfg.lam_B_reef * (1.0f + 0.5f * bv)));
        float dB = fminf(bv, lam * bv * cfg.dt);
        float bv_new = bv - dB;
        w_dH[wi] += CFL_G_B * ((double)bv - (double)bv_new);
        bv = bv_new;
    } else if (bv > 0.0f) {
        w_dS[wi] += CFL_G_B * (double)bv;
        bv = 0.0f;
    }
    w_B[wi] = bv;
}

__global__ void k_diffuse_decay_toxin(
    const CflCudaCfg * __restrict__ cfg_ptr,
    const float * __restrict__ T,
    const float * __restrict__ Tk0,
    const float * __restrict__ Tk1,
    float * __restrict__ Tn,
    float * __restrict__ Tk0n,
    float * __restrict__ Tk1n,
    double * __restrict__ w_dH,
    double * __restrict__ w_dS)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    const CflCudaCfg cfg = *cfg_ptr;
    const uint32_t N = cfg.world_N, maskN = cfg.maskN;
    if (x >= N || y >= N || !cfg.enable_toxin) return;

    uint32_t xm = (x - 1u) & maskN, xp = (x + 1u) & maskN;
    uint32_t ym = (y - 1u) & maskN, yp = (y + 1u) & maskN;
    uint32_t wi = y * N + x;
    uint32_t ie = y * N + xp, iw = y * N + xm, is = yp * N + x, in_ = ym * N + x;
    float tc = T[wi], te = T[ie], tw = T[iw], ts = T[is], tn = T[in_];
    const float dt = cfg.dt, D0 = cfg.D_tox, lam0 = cfg.lam_tox;
    const float Tmax = (cfg.tox_max > 0.0f) ? cfg.tox_max : 1.0f;

    float flux = D0 * ((te - tc) + (tw - tc) + (ts - tc) + (tn - tc));
    float t_new = tc + dt * flux;

    /* Winner-take-all kin-tag propagation (never float-average rival species tags!) */
    float best_w = tc;
    float best_k0 = Tk0[wi], best_k1 = Tk1[wi];
    float fe = dt * D0 * te;
    if (fe > best_w) { best_w = fe; best_k0 = Tk0[ie]; best_k1 = Tk1[ie]; }
    float fw = dt * D0 * tw;
    if (fw > best_w) { best_w = fw; best_k0 = Tk0[iw]; best_k1 = Tk1[iw]; }
    float fs = dt * D0 * ts;
    if (fs > best_w) { best_w = fs; best_k0 = Tk0[is]; best_k1 = Tk1[is]; }
    float fn = dt * D0 * tn;
    if (fn > best_w) { best_w = fn; best_k0 = Tk0[in_]; best_k1 = Tk1[in_]; }

    if (t_new > 1e-8f) {
        float d_dec = fminf(t_new, lam0 * t_new * dt);
        float t_after = t_new - d_dec;
        w_dH[wi] += CFL_G_TOX * ((double)t_new - (double)t_after);
        t_new = t_after;
    } else if (t_new > 0.0f) {
        w_dH[wi] += CFL_G_TOX * (double)t_new;
        t_new = 0.0f;
    } else if (t_new < 0.0f) {
        w_dS[wi] += CFL_G_TOX * (double)t_new;
        t_new = 0.0f;
    }
    if (t_new > Tmax) {
        w_dS[wi] += CFL_G_TOX * (double)(t_new - Tmax);
        t_new = Tmax;
    }
    Tn[wi] = t_new;
    Tk0n[wi] = (t_new > 1e-8f) ? best_k0 : 0.0f;
    Tk1n[wi] = (t_new > 1e-8f) ? best_k1 : 0.0f;
}

/* Fixed-topology deterministic parallel reduction of H, S, I, Roundoff */
__global__ void k_reduce_world_ledger_pass1(
    uint32_t wtot,
    double * __restrict__ w_dH,
    double * __restrict__ w_dS,
    double * __restrict__ w_dI,
    double * __restrict__ blk_H,
    double * __restrict__ blk_S,
    double * __restrict__ blk_I)
{
    __shared__ double sH[256], sS[256], sI[256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    double lh = 0.0, ls = 0.0, li = 0.0;
    for (uint32_t i = gid; i < wtot; i += stride) {
        lh += w_dH[i]; w_dH[i] = 0.0;
        ls += w_dS[i]; w_dS[i] = 0.0;
        li += w_dI[i]; w_dI[i] = 0.0;
    }
    sH[tid] = lh; sS[tid] = ls; sI[tid] = li;
    __syncthreads();
    for (uint32_t s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sH[tid] += sH[tid + s];
            sS[tid] += sS[tid + s];
            sI[tid] += sI[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_H[blockIdx.x] = sH[0];
        blk_S[blockIdx.x] = sS[0];
        blk_I[blockIdx.x] = sI[0];
    }
}

__global__ void k_reduce_ledger_final(
    uint32_t n_blk,
    const double * __restrict__ blk_H,
    const double * __restrict__ blk_S,
    const double * __restrict__ blk_I,
    uint32_t n_slots,
    CflCudaOrgMeta * __restrict__ metas,
    double * __restrict__ out_deltas)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double dH = 0.0, dS = 0.0, dI = 0.0, dR = 0.0;
    for (uint32_t b = 0u; b < n_blk; b++) {
        dH += blk_H[b];
        dS += blk_S[b];
        dI += blk_I[b];
    }
    for (uint32_t s = 0u; s < n_slots; s++) {
        dH += metas[s].dH_org;        metas[s].dH_org = 0.0;
        dS += metas[s].dS_org;        metas[s].dS_org = 0.0;
        dR += metas[s].dRoundoff_org; metas[s].dRoundoff_org = 0.0;
    }
    out_deltas[0] += dH;
    out_deltas[1] += dS;
    out_deltas[2] += dI;
    out_deltas[3] += dR;
}

/* =========================================================================
 * CflCudaCtx Implementation & Host API
 * ========================================================================= */
struct CflCudaCtx {
    uint32_t N, log2N, wtot, maskN;
    uint32_t T, log2T, ttot, maskT;
    uint32_t max_slots;
    uint32_t max_ker_items;
    uint32_t n_reduce_blks;

    /* Device buffers */
    CflCudaCfg *d_cfg;
    CflCudaOrgMeta *d_metas;
    CflCudaWispData *d_wisps;
    uint32_t *d_active_slots;
    uint32_t *d_identity_idx;
    uint32_t *d_fft_tile_idx;
    CflCudaKerBuildItem *d_ker_items;
    CflCudaConvItem *d_conv_self;
    CflCudaConvItem *d_conv_fc;
    CflCudaConvItem *d_conv_tc;
    uint32_t *d_tc_map;
    uint32_t *d_pprop_slots;
    uint32_t *d_slot_to_pprop;
    CflCudaSlotCh *d_slot_ch_other;
    CflCudaSlotCh *d_slot_ch_all;
    CflCudaPassACounts *d_counts;
    uint32_t *d_any_nbrs;
    uint32_t *d_total_kills;

    /* Organism tile buffers */
    float  *d_A;
    float  *d_A_next;
    float2 *d_A_hat;
    float  *d_U;
    float2 *d_K_self;
    float2 *d_K_fc;
    float2 *d_K_tc;
    float2 *d_Kpol;
    float2 *d_tmp_hat;

    float  *d_M_loc;
    float  *d_M_own;
    float  *d_M_sh;
    float  *d_M_gang;
    float  *d_o_eff;
    float  *d_col_pre;
    float  *d_smooth_col;
    float2 *d_gcol;
    float  *d_M_tilde_loc;
    float  *d_M_tilde_full;
    float2 *d_gm_loc;
    float2 *d_gm_full;
    float2 *d_frot;
    uint32_t *d_occ;
    uint8_t  *d_jaw_mask;
    CflCudaNbr *d_nbrs;
    uint32_t *d_biting_slots;

    /* Predation scratch buffers */
    uint32_t *d_prey_preds;
    float *d_prey_M;
    float *d_prey_sh_frac;
    float *d_prey_tox_sat;
    float *d_prey_demand;
    float *d_raw_jaw;
    float *d_sm_jaw;
    float *d_prey_bitten_px;
    float *d_pred_venom_px;
    double *d_pred_bitten_tot;
    double *d_pred_bite;
    double *d_prey_tot_bitten;
    double *d_prey_m_rem;
    bool gpu_kernels_synced;

    /* World fields */
    float *d_F0, *d_F1, *d_Fdet;
    float *d_F0_next, *d_F1_next, *d_Fdet_next;
    float *d_F0_eff, *d_F1_eff, *d_Fdet_eff;
    float *d_F_scale0, *d_F_scale1, *d_F_scale2;
    float *d_wisp_field;
    float *d_B, *d_B_wall_gx, *d_B_wall_gy;
    float *d_T, *d_T_next, *d_Tk0, *d_Tk0_next, *d_Tk1, *d_Tk1_next;
    float *d_u_bg_x, *d_u_bg_y;
    float *d_w_shallows, *d_w_gyre, *d_w_trench;
    float *d_Mw, *d_Mw_sh;

    /* Deterministic ledger accumulators */
    double *d_w_dH, *d_w_dS, *d_w_dI;
    double *d_blk_H, *d_blk_S, *d_blk_I;
    double *d_ledger_deltas;

    /* Pinned/host staging buffers */
    CflCudaCfg *h_cfg;
    CflCudaOrgMeta *h_metas;
    CflCudaPassACounts *h_counts;
    uint32_t *h_active_slots;
    uint32_t *h_fft_tile_idx;
    CflCudaKerBuildItem *h_ker_items;
    CflCudaConvItem *h_conv_self;
    CflCudaConvItem *h_conv_fc;
    CflCudaConvItem *h_conv_tc;
    uint32_t *h_tc_map;
    uint32_t *h_pprop_slots;
    uint32_t *h_slot_to_pprop;
    CflCudaSlotCh *h_other_items;
    CflCudaSlotCh *h_all_items;
    CflCudaNbr *h_nbrs;
    uint32_t *h_biting_slots;
    float *h_A_stage;
    float2 *h_K_stage;
    int32_t last_id[CFL_MAX_ORGS];
};

static CflCudaKernelSpec pack_cuda_kspec(const KernelSpec *k) {
    CflCudaKernelSpec mk;
    memset(&mk, 0, sizeof(mk));
    mk.type = (int32_t)k->type;
    mk.R_rel = k->R_rel;
    mk.n_rings = (int32_t)k->n_rings;
    mk.ring_r0 = k->ring_r[0]; mk.ring_r1 = k->ring_r[1]; mk.ring_r2 = k->ring_r[2];
    mk.ring_w0 = k->ring_w[0]; mk.ring_w1 = k->ring_w[1]; mk.ring_w2 = k->ring_w[2];
    mk.ring_b0 = k->ring_b[0]; mk.ring_b1 = k->ring_b[1]; mk.ring_b2 = k->ring_b[2];
    mk.mu = k->mu;
    mk.sigma = k->sigma;
    mk.h = k->h;
    return mk;
}

static void interleave_cplx_cuda(const float *re, const float *im, float2 *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        dst[i].x = re[i];
        dst[i].y = im[i];
    }
}

static void sync_cuda_cfg(CflCudaCtx *ctx, const CflWorld *w) {
    CflCudaCfg *c = ctx->h_cfg;
    memset(c, 0, sizeof(*c));
    c->T = ctx->T; c->log2T = ctx->log2T; c->ttot = ctx->ttot; c->maskT = ctx->maskT;
    c->world_N = ctx->N; c->maskN = ctx->maskN;
    c->n_slots = ctx->max_slots;
    c->n_active = (uint32_t)cfl_alive_count(w);

    c->dt = w->p.dt;
    c->s_reint = w->p.s_reint;
    c->max_disp = w->p.max_disp;
    c->max_local_mass = w->p.max_local_mass;
    c->mu_move = w->p.mu_move;
    c->c_pas = w->p.c_pas;
    c->kappa_sh = w->p.kappa_sh;
    c->beta_seg = w->p.beta_seg;
    c->kappa_turn = w->p.kappa_turn;
    c->max_rot_disp = w->p.max_rot_disp;
    c->heading_min_dipole = w->p.heading_min_dipole;
    c->shell_drag_mult = w->p.shell_drag_mult;
    c->c_visc_reef = w->p.c_visc_reef;
    c->B_crit = w->p.B_crit;
    c->kappa_wall = w->p.kappa_wall;
    c->gamma_diff = w->p.gamma_diff;
    c->diff_heat_tax = w->p.diff_heat_tax;
    c->delta_kin = w->p.delta_kin;
    c->T_diff = (uint32_t)w->p.T_diff;
    c->disable_steric = w->p.disable_steric ? 1u : 0u;
    c->enable_reef = w->p.enable_reef ? 1u : 0u;
    c->hd_scale = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    c->rep_scale_mult = (w->p.rep_scale_mult > 0.0f) ? w->p.rep_scale_mult : 1.0f;
    c->theta_A_mult = (w->p.theta_A_mult > 0.0f) ? w->p.theta_A_mult : 1.0f;
    c->smooth_steric_field = w->p.smooth_steric_field ? 1u : 0u;

    c->k_col = w->p.k_col;
    c->col_a_thresh = w->p.col_a_thresh;
    c->col_max_frac = w->p.col_max_frac;
    c->mitosis_asym_eps = w->p.mitosis_asym_eps;
    c->step_count = (uint32_t)w->step_count;

    c->enable_food = w->p.enable_food ? 1u : 0u;
    c->enable_wisps = w->p.enable_wisps ? 1u : 0u;
    c->enable_biomes = w->p.enable_biomes ? 1u : 0u;
    c->enable_cascade = w->p.enable_cascade ? 1u : 0u;
    c->enable_predation = w->p.enable_predation ? 1u : 0u;
    c->enable_pde_mitosis = w->p.enable_pde_mitosis ? 1u : 0u;
    c->enable_bleaching = w->p.enable_bleaching ? 1u : 0u;
    c->force_ctrnn_override = w->p.force_ctrnn_override ? 1u : 0u;
    for (int m = 0; m < CFL_N_OUT; m++) c->forced_nn_out[m] = w->p.forced_nn_out[m];

    c->alpha_alloc = w->p.alpha_alloc;
    c->Km = w->p.Km;
    c->F_max = w->p.F_max;
    c->B_max = w->p.B_max;
    c->r_F_uniform = w->p.r_F_uniform;
    c->r_bg = w->p.r_bg;
    c->wisp_sigma = w->p.wisp_sigma;
    c->wisp_orbit_r = w->p.wisp_orbit_r;
    c->wisp_bloom_period = w->p.wisp_bloom_period;
    c->wisp_orbit_period = w->p.wisp_orbit_period;
    c->wisp_amp = w->p.wisp_amp;
    c->D_F0 = w->p.D_F0; c->D_F1 = w->p.D_F1; c->D_Fdet = w->p.D_Fdet;
    c->lam_F0 = w->p.lam_F0; c->lam_F1 = w->p.lam_F1; c->lam_Fdet = w->p.lam_Fdet;
    c->u0_gyre = w->p.u0_gyre;
    c->lam_B_crumb = w->p.lam_B_crumb;
    c->lam_B_reef = w->p.lam_B_reef;
    c->B_wall_thresh = w->p.B_wall_thresh;
    c->gamma_B_trap = w->p.gamma_B_trap;
    c->beta_B_cover = w->p.beta_B_cover;
    c->kappa_sec = w->p.kappa_sec;
    c->kappa_chip = w->p.kappa_chip;
    c->lam_eat = w->p.lam_eat;
    c->pred_eff = w->p.pred_eff;
    c->c_bite = w->p.c_bite;
    c->gamma_sh = w->p.gamma_sh;
    c->mu_core = w->p.mu_core;
    c->mu_prop = w->p.mu_prop;
    c->mu_shell = w->p.mu_shell;
    c->mu_eye = w->p.mu_eye;
    c->mu_gland = w->p.mu_gland;
    c->mu_ganglion = w->p.mu_ganglion;
    c->mu_ch = w->p.mu_ch;
    c->mu_ch_quad = w->p.mu_ch_quad;
    c->mu_H = w->p.mu_H;
    c->mu_syn = w->p.mu_syn;
    c->eye_R_max = w->p.eye_R_max;
    c->gape_floor = w->p.gape_floor;
    c->reef_cover_cap = w->p.reef_cover_cap;
    c->ganglion_m_target = w->p.ganglion_m_target;
    c->tiny_death_mass = w->p.tiny_death_mass;
    c->peak_decay_tau = w->p.peak_decay_tau;
    c->bleach_period = w->p.bleach_period;
    c->bleach_dur = w->p.bleach_dur;
    c->bleach_mult = w->p.bleach_mult;
    c->n_wisps = w->n_wisps;
    c->T_mat = (uint32_t)w->p.T_mat;

    /* v3.0 Phase 2 */
    c->enable_toxin = w->p.enable_toxin ? 1u : 0u;
    c->enable_shocks = w->p.enable_shocks ? 1u : 0u;
    c->mu_toxin = w->p.mu_toxin;
    c->D_tox = w->p.D_tox;
    c->lam_tox = w->p.lam_tox;
    c->tox_max = w->p.tox_max;
    c->kappa_tox = w->p.kappa_tox;
    c->lam_venom = w->p.lam_venom;
    c->lam_plume_dmg = w->p.lam_plume_dmg;
    c->shock_period = w->p.shock_period;
    c->shock_dur = w->p.shock_dur;
    c->storm_mult = w->p.storm_mult;
    c->upwell_frac = w->p.upwell_frac;
    int sh_q = -1;
    int sh_t = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                              w->p.shock_period, w->p.shock_dur, &sh_q);
    c->active_shock = (int32_t)sh_t;
    c->active_shock_quad = (int32_t)sh_q;
    c->u_bg_scale = (sh_t == SHOCK_STORM && w->p.storm_mult > 1.0f) ? w->p.storm_mult : 1.0f;
    c->enable_hydro_shape = w->p.enable_hydro_shape ? 1u : 0u;
    c->kappa_yaw = w->p.kappa_yaw;
    c->k_form = w->p.k_form;
    c->enable_fin = w->p.enable_fin ? 1u : 0u;
    c->mu_fin = w->p.mu_fin;
    c->enable_tentacle = w->p.enable_tentacle ? 1u : 0u;
    c->mu_tentacle = w->p.mu_tentacle;
    c->k_grapple = w->p.k_grapple;
    c->kappa_tent_ext = w->p.kappa_tent_ext;
}

CflCudaCtx *cfl_cuda_create(const CflWorld *w, int *out_err) {
    if (!w) { if (out_err) *out_err = -1; return NULL; }
    int dev_cnt = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_cnt);
    if (err != cudaSuccess || dev_cnt <= 0) {
        fprintf(stderr, "[cfl_cuda] No CUDA device available (%s)\n", cudaGetErrorString(err));
        if (out_err) *out_err = -1;
        return NULL;
    }

    CflCudaCtx *ctx = (CflCudaCtx *)calloc(1, sizeof(CflCudaCtx));
    if (!ctx) { if (out_err) *out_err = -2; return NULL; }

    ctx->N = (uint32_t)w->p.N;
    ctx->log2N = (uint32_t)w->p.log2N;
    ctx->wtot = ctx->N * ctx->N;
    ctx->maskN = ctx->N - 1u;
    ctx->T = CFL_TILE_SIZE;
    ctx->log2T = CFL_TILE_LOG2;
    ctx->ttot = ctx->T * ctx->T;
    ctx->maskT = ctx->T - 1u;
    ctx->max_slots = (uint32_t)w->max_orgs;
    ctx->max_ker_items = ctx->max_slots * 3u * CFL_MAX_CH;
    ctx->n_reduce_blks = (ctx->wtot + 255u) / 256u;
    if (ctx->n_reduce_blks > 1024u) ctx->n_reduce_blks = 1024u;

    const size_t t_slots_ch = (size_t)ctx->max_slots * CFL_MAX_CH;
    const size_t t_slots_m1 = (size_t)ctx->max_slots * (CFL_MAX_CH - 1u);
    const size_t wbytes = (size_t)ctx->wtot * sizeof(float);
    const size_t wdbytes = (size_t)ctx->wtot * sizeof(double);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_cfg, sizeof(CflCudaCfg)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_wisps, sizeof(CflCudaWispData)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_active_slots, (size_t)ctx->max_slots * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_identity_idx, (size_t)ctx->max_ker_items * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_fft_tile_idx, t_slots_ch * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_ker_items, (size_t)ctx->max_ker_items * sizeof(CflCudaKerBuildItem)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_conv_self, t_slots_ch * sizeof(CflCudaConvItem)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_conv_fc, t_slots_ch * sizeof(CflCudaConvItem)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_conv_tc, t_slots_ch * sizeof(CflCudaConvItem)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_tc_map, t_slots_ch * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_pprop_slots, (size_t)ctx->max_slots * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_slot_to_pprop, (size_t)ctx->max_slots * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_slot_ch_other, t_slots_ch * sizeof(CflCudaSlotCh)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_slot_ch_all, t_slots_ch * sizeof(CflCudaSlotCh)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_counts, sizeof(CflCudaPassACounts)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_any_nbrs, sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_total_kills, sizeof(uint32_t)), out_err, -2);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_A, t_slots_ch * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_A_next, t_slots_ch * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_A_hat, t_slots_ch * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_U, t_slots_ch * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_K_self, t_slots_ch * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_K_fc, t_slots_m1 * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_K_tc, t_slots_m1 * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Kpol, (size_t)ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_tmp_hat, t_slots_ch * ctx->ttot * sizeof(float2)), out_err, -2);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_loc, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_own, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_sh, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_gang, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_o_eff, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_col_pre, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_smooth_col, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_gcol, (size_t)ctx->max_slots * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_tilde_loc, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_M_tilde_full, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_gm_loc, (size_t)ctx->max_slots * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_gm_full, (size_t)ctx->max_slots * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_frot, (size_t)ctx->max_slots * ctx->ttot * sizeof(float2)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_occ, (size_t)ctx->wtot * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_jaw_mask, (size_t)ctx->max_slots * ctx->ttot * sizeof(uint8_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_nbrs, (size_t)ctx->max_slots * ctx->max_slots * sizeof(CflCudaNbr)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_biting_slots, (size_t)ctx->max_slots * sizeof(uint32_t)), out_err, -2);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_preds, (size_t)ctx->max_slots * ctx->max_slots * sizeof(uint32_t)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_M, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_sh_frac, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_tox_sat, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_demand, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_raw_jaw, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_sm_jaw, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_bitten_px, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_pred_venom_px, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_prey_bitten_px, 0, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_pred_venom_px, 0, (size_t)ctx->max_slots * ctx->ttot * sizeof(float)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_pred_bitten_tot, (size_t)ctx->max_slots * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_pred_bite, (size_t)ctx->max_slots * ctx->max_slots * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_tot_bitten, (size_t)ctx->max_slots * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_prey_m_rem, (size_t)ctx->max_slots * sizeof(double)), out_err, -2);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F0, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F1, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Fdet, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F0_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F1_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Fdet_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F0_eff, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F1_eff, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Fdet_eff, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F_scale0, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F_scale1, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_F_scale2, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_wisp_field, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_B, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_B_wall_gx, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_B_wall_gy, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_T, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_T_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Tk0, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Tk0_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Tk1, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Tk1_next, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_u_bg_x, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_u_bg_y, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_shallows, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_gyre, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_trench, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Mw, wbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_Mw_sh, wbytes), out_err, -2);

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_dH, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_dS, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_dI, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_w_dH, 0, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_w_dS, 0, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_w_dI, 0, wdbytes), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_blk_H, (size_t)ctx->n_reduce_blks * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_blk_S, (size_t)ctx->n_reduce_blks * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_blk_I, (size_t)ctx->n_reduce_blks * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_ledger_deltas, 4u * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_ledger_deltas, 0, 4u * sizeof(double)), out_err, -2);
    CUDA_CHECK_PTR(cudaMemset(ctx->d_total_kills, 0, sizeof(uint32_t)), out_err, -2);

    /* Host staging allocations */
    ctx->h_cfg = (CflCudaCfg *)calloc(1, sizeof(CflCudaCfg));
    ctx->h_metas = (CflCudaOrgMeta *)calloc(ctx->max_slots, sizeof(CflCudaOrgMeta));
    ctx->h_counts = (CflCudaPassACounts *)calloc(1, sizeof(CflCudaPassACounts));
    ctx->h_active_slots = (uint32_t *)calloc(ctx->max_slots, sizeof(uint32_t));
    ctx->h_fft_tile_idx = (uint32_t *)calloc(t_slots_ch, sizeof(uint32_t));
    ctx->h_ker_items = (CflCudaKerBuildItem *)calloc(ctx->max_ker_items, sizeof(CflCudaKerBuildItem));
    ctx->h_conv_self = (CflCudaConvItem *)calloc(t_slots_ch, sizeof(CflCudaConvItem));
    ctx->h_conv_fc = (CflCudaConvItem *)calloc(t_slots_ch, sizeof(CflCudaConvItem));
    ctx->h_conv_tc = (CflCudaConvItem *)calloc(t_slots_ch, sizeof(CflCudaConvItem));
    ctx->h_tc_map = (uint32_t *)calloc(t_slots_ch, sizeof(uint32_t));
    ctx->h_pprop_slots = (uint32_t *)calloc(ctx->max_slots, sizeof(uint32_t));
    ctx->h_slot_to_pprop = (uint32_t *)calloc(ctx->max_slots, sizeof(uint32_t));
    ctx->h_other_items = (CflCudaSlotCh *)calloc(t_slots_ch, sizeof(CflCudaSlotCh));
    ctx->h_all_items = (CflCudaSlotCh *)calloc(t_slots_ch, sizeof(CflCudaSlotCh));
    ctx->h_nbrs = (CflCudaNbr *)calloc((size_t)ctx->max_slots * ctx->max_slots, sizeof(CflCudaNbr));
    ctx->h_biting_slots = (uint32_t *)calloc(ctx->max_slots, sizeof(uint32_t));
    ctx->h_A_stage = (float *)calloc(t_slots_ch * ctx->ttot, sizeof(float));
    ctx->h_K_stage = (float2 *)calloc(t_slots_ch * ctx->ttot, sizeof(float2));

    uint32_t *id_tmp = (uint32_t *)malloc((size_t)ctx->max_ker_items * sizeof(uint32_t));
    for (uint32_t i = 0u; i < ctx->max_ker_items; i++) id_tmp[i] = i;
    cudaError_t id_err = cudaMemcpy(ctx->d_identity_idx, id_tmp, (size_t)ctx->max_ker_items * sizeof(uint32_t), cudaMemcpyHostToDevice);
    free(id_tmp);
    if (id_err != cudaSuccess) {
        if (out_err) *out_err = -2;
        cfl_cuda_destroy(ctx);
        return NULL;
    }

    if (cfl_cuda_upload_all(ctx, w) != 0) {
        if (out_err) *out_err = -3;
        cfl_cuda_destroy(ctx);
        return NULL;
    }

    if (out_err) *out_err = 0;
    return ctx;
}

void cfl_cuda_destroy(CflCudaCtx *ctx) {
    if (!ctx) return;
    cudaFree(ctx->d_cfg); cudaFree(ctx->d_metas); cudaFree(ctx->d_wisps);
    cudaFree(ctx->d_active_slots); cudaFree(ctx->d_identity_idx); cudaFree(ctx->d_fft_tile_idx);
    cudaFree(ctx->d_ker_items); cudaFree(ctx->d_conv_self); cudaFree(ctx->d_conv_fc); cudaFree(ctx->d_conv_tc);
    cudaFree(ctx->d_tc_map); cudaFree(ctx->d_pprop_slots); cudaFree(ctx->d_slot_to_pprop);
    cudaFree(ctx->d_slot_ch_other); cudaFree(ctx->d_slot_ch_all);
    cudaFree(ctx->d_counts); cudaFree(ctx->d_any_nbrs); cudaFree(ctx->d_total_kills);
    cudaFree(ctx->d_A); cudaFree(ctx->d_A_next); cudaFree(ctx->d_A_hat); cudaFree(ctx->d_U);
    cudaFree(ctx->d_K_self); cudaFree(ctx->d_K_fc); cudaFree(ctx->d_K_tc); cudaFree(ctx->d_Kpol); cudaFree(ctx->d_tmp_hat);
    cudaFree(ctx->d_M_loc); cudaFree(ctx->d_M_own); cudaFree(ctx->d_M_sh); cudaFree(ctx->d_M_gang);
    cudaFree(ctx->d_o_eff); cudaFree(ctx->d_col_pre); cudaFree(ctx->d_smooth_col); cudaFree(ctx->d_gcol);
    cudaFree(ctx->d_M_tilde_loc); cudaFree(ctx->d_M_tilde_full); cudaFree(ctx->d_gm_loc); cudaFree(ctx->d_gm_full);
    cudaFree(ctx->d_frot); cudaFree(ctx->d_occ); cudaFree(ctx->d_jaw_mask); cudaFree(ctx->d_nbrs); cudaFree(ctx->d_biting_slots);
    cudaFree(ctx->d_prey_preds); cudaFree(ctx->d_prey_M); cudaFree(ctx->d_prey_sh_frac); cudaFree(ctx->d_prey_tox_sat); cudaFree(ctx->d_prey_demand);
    cudaFree(ctx->d_raw_jaw); cudaFree(ctx->d_sm_jaw); cudaFree(ctx->d_prey_bitten_px); cudaFree(ctx->d_pred_venom_px);
    cudaFree(ctx->d_pred_bitten_tot); cudaFree(ctx->d_pred_bite);
    cudaFree(ctx->d_prey_tot_bitten); cudaFree(ctx->d_prey_m_rem);
    cudaFree(ctx->d_F0); cudaFree(ctx->d_F1); cudaFree(ctx->d_Fdet);
    cudaFree(ctx->d_F0_next); cudaFree(ctx->d_F1_next); cudaFree(ctx->d_Fdet_next);
    cudaFree(ctx->d_F0_eff); cudaFree(ctx->d_F1_eff); cudaFree(ctx->d_Fdet_eff);
    cudaFree(ctx->d_F_scale0); cudaFree(ctx->d_F_scale1); cudaFree(ctx->d_F_scale2);
    cudaFree(ctx->d_wisp_field); cudaFree(ctx->d_B); cudaFree(ctx->d_B_wall_gx); cudaFree(ctx->d_B_wall_gy);
    cudaFree(ctx->d_T); cudaFree(ctx->d_T_next); cudaFree(ctx->d_Tk0); cudaFree(ctx->d_Tk0_next); cudaFree(ctx->d_Tk1); cudaFree(ctx->d_Tk1_next);
    cudaFree(ctx->d_u_bg_x); cudaFree(ctx->d_u_bg_y); cudaFree(ctx->d_w_shallows); cudaFree(ctx->d_w_gyre); cudaFree(ctx->d_w_trench);
    cudaFree(ctx->d_Mw); cudaFree(ctx->d_Mw_sh);
    cudaFree(ctx->d_w_dH); cudaFree(ctx->d_w_dS); cudaFree(ctx->d_w_dI);
    cudaFree(ctx->d_blk_H); cudaFree(ctx->d_blk_S); cudaFree(ctx->d_blk_I); cudaFree(ctx->d_ledger_deltas);

    free(ctx->h_cfg); free(ctx->h_metas); free(ctx->h_counts);
    free(ctx->h_active_slots); free(ctx->h_fft_tile_idx); free(ctx->h_ker_items);
    free(ctx->h_conv_self); free(ctx->h_conv_fc); free(ctx->h_conv_tc);
    free(ctx->h_tc_map); free(ctx->h_pprop_slots); free(ctx->h_slot_to_pprop);
    free(ctx->h_other_items); free(ctx->h_all_items); free(ctx->h_nbrs); free(ctx->h_biting_slots);
    free(ctx->h_A_stage); free(ctx->h_K_stage);
    free(ctx);
}

static int cuda_upload_world_env(CflCudaCtx *ctx, const CflWorld *w) {
    sync_cuda_cfg(ctx, w);
    CUDA_CHECK(cudaMemcpy(ctx->d_cfg, ctx->h_cfg, sizeof(CflCudaCfg), cudaMemcpyHostToDevice));

    size_t wbytes = (size_t)ctx->wtot * sizeof(float);
    CUDA_CHECK(cudaMemcpy(ctx->d_F0, w->F0, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_F1, w->F1, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_Fdet, w->Fdet, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_B, w->B, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_B_wall_gx, w->B_wall_gx, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_B_wall_gy, w->B_wall_gy, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_T, w->T, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_Tk0, w->T_k0, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_Tk1, w->T_k1, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_u_bg_x, w->u_bg_x, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_u_bg_y, w->u_bg_y, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_w_shallows, w->w_shallows, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_w_gyre, w->w_gyre, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_w_trench, w->w_trench, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_Mw, w->Mw, wbytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_Mw_sh, w->Mw_sh, wbytes, cudaMemcpyHostToDevice));

    CflCudaWispData wd;
    memset(&wd, 0, sizeof(wd));
    for (int m = 0; m < w->n_wisps && m < CFL_MAX_WISPS; m++) {
        wd.x0[m] = w->wisp_x0[m];
        wd.y0[m] = w->wisp_y0[m];
        wd.phi[m] = w->wisp_phi[m];
        wd.psi[m] = w->wisp_psi[m];
        wd.cradle[m] = w->wisp_cradle[m] ? 1u : 0u;
    }
    CUDA_CHECK(cudaMemcpy(ctx->d_wisps, &wd, sizeof(wd), cudaMemcpyHostToDevice));

    interleave_cplx_cuda(w->Kpol_tile_re, w->Kpol_tile_im, ctx->h_K_stage, ctx->ttot);
    CUDA_CHECK(cudaMemcpy(ctx->d_Kpol, ctx->h_K_stage, (size_t)ctx->ttot * sizeof(float2), cudaMemcpyHostToDevice));
    return 0;
}

static int cuda_upload_orgs(CflCudaCtx *ctx, const CflWorld *w, bool upload_kernels) {
    sync_cuda_cfg(ctx, w);
    CUDA_CHECK(cudaMemcpy(ctx->d_cfg, ctx->h_cfg, sizeof(CflCudaCfg), cudaMemcpyHostToDevice));

    const uint32_t ttot = ctx->ttot;
    const size_t t_slots_ch = (size_t)ctx->max_slots * CFL_MAX_CH;
    const size_t t_slots_m1 = (size_t)ctx->max_slots * (CFL_MAX_CH - 1u);
    memset(ctx->h_A_stage, 0, t_slots_ch * ttot * sizeof(float));

    uint32_t n_active = 0u;
    bool any_k_self = false, any_k_fc = false, any_k_tc = false;
    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        const CflOrg *org = &w->orgs[s];
        CflCudaOrgMeta *m = &ctx->h_metas[s];
        memset(m, 0, sizeof(*m));
        if (!org->alive) {
            ctx->last_id[s] = 0;
            continue;
        }
        ctx->h_active_slots[n_active++] = s;
        bool new_org = (ctx->last_id[s] != org->id);
        m->alive = 1u;
        m->org_id = (uint32_t)org->id;
        m->n_ch = (uint32_t)org->genome.n_ch;
        m->ox = (int32_t)org->ox;
        m->oy = (int32_t)org->oy;
        m->R = org->genome.R;
        m->flow_scale = org->genome.flow_scale;
        m->rep_scale = org->genome.rep_scale;
        m->theta_A = org->genome.theta_A;
        m->n_steric = org->genome.n_steric;
        m->kin_tag0 = org->genome.kin_tag[0];
        m->kin_tag1 = org->genome.kin_tag[1];
        m->bud_mass_thresh = org->genome.bud_mass_thresh;

        uint32_t otype_tmp[CFL_MAX_CH] = {0};
        float tfrac_tmp[CFL_MAX_CH] = {0};
        for (int c = 0; c < org->genome.n_ch; c++) {
            otype_tmp[c] = (uint32_t)org->genome.organs[c].type;
            tfrac_tmp[c] = org->genome.organs[c].target_frac;
        }
        compute_target_fractions_hd(otype_tmp, tfrac_tmp, (uint32_t)org->genome.n_ch, m->fracs);

        uint32_t has_prop = 0u, has_pas = 0u, has_pred = 0u;
        for (int c = 0; c < org->genome.n_ch; c++) {
            const CflOrganSpec *os = &org->genome.organs[c];
            m->organ_expressed[c] = org->organ_expressed[c] ? 1u : 0u;
            m->organ_age[c] = (int32_t)org->organ_age[c];
            m->organ_type[c] = (uint32_t)os->type;
            m->gland_rx[c] = (int32_t)os->gland_rx;
            m->k_self[c] = pack_cuda_kspec(&os->k_self);
            m->k_fc[c] = pack_cuda_kspec(&os->k_from_core);
            m->k_tc[c] = pack_cuda_kspec(&os->k_to_core);
            m->h_from_prop[c] = os->h_from_prop;
            m->h_bilat[c] = os->h_bilat;
            m->asym_a1[c] = os->asym_a1;
            m->asym_a2[c] = os->asym_a2;
            m->dev_mass_thresh[c] = os->dev_mass_thresh;
            m->init_angle[c] = os->init_angle;
            m->init_radius[c] = os->init_radius;
            m->raw_target_frac[c] = os->target_frac;

            if (c >= 1 && org->organ_expressed[c]) {
                if (os->type == ORG_PROPULSOR) has_prop = 1u;
                else has_pas = 1u;
                if (os->type == ORG_GLAND && os->gland_rx == RX_PRED) has_pred = 1u;
            }
            if (org->A[c] && (c == 0 || org->organ_expressed[c])) {
                memcpy(ctx->h_A_stage + ((size_t)s * CFL_MAX_CH + (size_t)c) * ttot, org->A[c], (size_t)ttot * sizeof(float));
            }
            if (upload_kernels || new_org) {
                if (org->K_self_re[c] && org->K_self_im[c]) {
                    any_k_self = true;
                }
                if (c >= 1 && org->K_from_core_re[c] && org->K_from_core_im[c]) {
                    any_k_fc = true;
                }
                if (c >= 1 && os->type == ORG_PROPULSOR && org->K_to_core_re[c] && org->K_to_core_im[c]) {
                    any_k_tc = true;
                }
            }
        }

        m->has_expressed_prop = has_prop;
        m->has_expressed_pas = has_pas;
        m->nn_out0 = org->nn_out[0];
        m->nn_out1 = org->nn_out[1];
        m->nn_out2 = org->nn_out[2];
        m->nn_out3 = org->nn_out[3];
        m->nn_out4 = org->nn_out[4];
        m->nn_out5 = org->nn_out[5];
        m->nn_out6 = org->nn_out[6];
        m->tent_touch = org->tent_touch;
        m->grapple_dx = org->grapple_dx;
        m->grapple_dy = org->grapple_dy;
        m->anchor_damp = (org->anchor_damp > 0.0f && org->anchor_damp <= 1.0f) ? org->anchor_damp : 1.0f;
        memcpy(m->nn_state, org->nn_state, sizeof(m->nn_state));
        memcpy(m->nn_in, org->nn_in, sizeof(m->nn_in));
        m->pain_accum = org->pain_accum;
        m->prev_total_mass = org->prev_total_mass;

        m->embryo_axis_x = org->embryo_axis_x;
        m->embryo_axis_y = org->embryo_axis_y;
        m->heading_x = org->heading_x;
        m->heading_y = org->heading_y;
        m->has_heading = org->has_heading ? 1u : 0u;
        m->core_com_tx = org->core_com_tx;
        m->core_com_ty = org->core_com_ty;
        m->com_wx = org->com_wx;
        m->com_wy = org->com_wy;
        m->eye_com_wx = org->eye_com_wx;
        m->eye_com_wy = org->eye_com_wy;
        m->prev_com_wx = org->prev_com_wx;
        m->prev_com_wy = org->prev_com_wy;
        m->has_prev_com = org->has_prev_com ? 1u : 0u;
        m->last_speed = org->last_speed;
        m->last_swim_fwd = org->last_swim_fwd;
        m->ell_yaw = 0.0f;
        m->form_ex = 0.0f;
        m->mu_hydro = 1.0f;
        m->dipole_dist = org->dipole_dist;
        m->clean_steps = org->clean_steps;
        m->last_mass = org->last_mass;
        m->peak_mass = org->peak_mass;
        m->age = org->age;
        m->bud_cooldown = org->bud_cooldown;

        m->kernels_dirty = org->kernels_dirty ? 1u : 0u;
        m->has_oriented_kernels = org->has_oriented_kernels ? 1u : 0u;
        m->last_kernel_heading_ang = org->last_kernel_heading_ang;

        float u_bite = c_clampf(0.50f + 0.50f * org->nn_out[2], 0.0f, 1.0f);
        m->is_biting = (has_pred && u_bite > 0.10f) ? 1u : 0u;
        m->pred_engulf = m->is_biting;

        m->basal_eff = cfl_org_basal_efficiency(org, w->p.alpha_alloc);
        cfl_org_gland_efficiency(org, w->p.alpha_alloc, m->g_eff);

        m->brain_n_hidden = org->genome.brain.n_hidden;
        memcpy(m->brain_tau, org->genome.brain.tau, sizeof(m->brain_tau));
        memcpy(m->brain_bias_h, org->genome.brain.bias_h, sizeof(m->brain_bias_h));
        memcpy(m->brain_bias_out, org->genome.brain.bias_out, sizeof(m->brain_bias_out));
        memcpy(m->brain_W_in, org->genome.brain.W_in, sizeof(m->brain_W_in));
        memcpy(m->brain_W_rec, org->genome.brain.W_rec, sizeof(m->brain_W_rec));
        memcpy(m->brain_W_out, org->genome.brain.W_out, sizeof(m->brain_W_out));

        ctx->last_id[s] = org->id;
    }

    CUDA_CHECK(cudaMemcpy(ctx->d_metas, ctx->h_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_active_slots, ctx->h_active_slots, (size_t)n_active * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_A, ctx->h_A_stage, t_slots_ch * ttot * sizeof(float), cudaMemcpyHostToDevice));

    if (any_k_self) {
        memset(ctx->h_K_stage, 0, t_slots_ch * ttot * sizeof(float2));
        for (uint32_t s = 0u; s < ctx->max_slots; s++) {
            const CflOrg *org = &w->orgs[s];
            if (!org->alive) continue;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (org->K_self_re[c] && org->K_self_im[c]) {
                    interleave_cplx_cuda(org->K_self_re[c], org->K_self_im[c],
                                         ctx->h_K_stage + ((size_t)s * CFL_MAX_CH + (size_t)c) * ttot, ttot);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(ctx->d_K_self, ctx->h_K_stage, t_slots_ch * ttot * sizeof(float2), cudaMemcpyHostToDevice));
    }
    if (any_k_fc) {
        memset(ctx->h_K_stage, 0, t_slots_m1 * ttot * sizeof(float2));
        for (uint32_t s = 0u; s < ctx->max_slots; s++) {
            const CflOrg *org = &w->orgs[s];
            if (!org->alive) continue;
            for (int c = 1; c < org->genome.n_ch; c++) {
                if (org->K_from_core_re[c] && org->K_from_core_im[c]) {
                    interleave_cplx_cuda(org->K_from_core_re[c], org->K_from_core_im[c],
                                         ctx->h_K_stage + ((size_t)s * (CFL_MAX_CH - 1u) + (size_t)(c - 1)) * ttot, ttot);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(ctx->d_K_fc, ctx->h_K_stage, t_slots_m1 * ttot * sizeof(float2), cudaMemcpyHostToDevice));
    }
    if (any_k_tc) {
        memset(ctx->h_K_stage, 0, t_slots_m1 * ttot * sizeof(float2));
        for (uint32_t s = 0u; s < ctx->max_slots; s++) {
            const CflOrg *org = &w->orgs[s];
            if (!org->alive) continue;
            for (int c = 1; c < org->genome.n_ch; c++) {
                if (org->genome.organs[c].type == ORG_PROPULSOR && org->K_to_core_re[c] && org->K_to_core_im[c]) {
                    interleave_cplx_cuda(org->K_to_core_re[c], org->K_to_core_im[c],
                                         ctx->h_K_stage + ((size_t)s * (CFL_MAX_CH - 1u) + (size_t)(c - 1)) * ttot, ttot);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(ctx->d_K_tc, ctx->h_K_stage, t_slots_m1 * ttot * sizeof(float2), cudaMemcpyHostToDevice));
    }
    return 0;
}

int cfl_cuda_upload_all(CflCudaCtx *ctx, const CflWorld *w) {
    if (!ctx || !w) return -1;
    CUDA_CHECK(cudaMemset(ctx->d_w_dH, 0, (size_t)ctx->wtot * sizeof(double)));
    CUDA_CHECK(cudaMemset(ctx->d_w_dS, 0, (size_t)ctx->wtot * sizeof(double)));
    CUDA_CHECK(cudaMemset(ctx->d_w_dI, 0, (size_t)ctx->wtot * sizeof(double)));
    CUDA_CHECK(cudaMemset(ctx->d_ledger_deltas, 0, 4u * sizeof(double)));
    CUDA_CHECK(cudaMemset(ctx->d_total_kills, 0, sizeof(uint32_t)));
    if (cuda_upload_world_env(ctx, w) != 0) return -1;
    if (cuda_upload_orgs(ctx, w, true) != 0) return -1;
    ctx->gpu_kernels_synced = false;
    return 0;
}

static void apply_host_kinematics_cuda(const CflWorld *w, CflOrg *org, const CflCudaOrgMeta *m, bool update_speed) {
    const int T = CFL_TILE_SIZE;
    const float Nf = (float)w->p.N;
    const double two_pi_T = 2.0 * CFL_PI_D / (double)T;

    if (m->m_tot_post > 1e-9f) {
        double ax = atan2((double)m->tot_sx, (double)m->tot_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
        double ay = atan2((double)m->tot_sy, (double)m->tot_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
        float tx = (float)(ax / two_pi_T), ty = (float)(ay / two_pi_T);
        float wx = c_wrap_pos((float)org->ox + tx, Nf);
        float wy = c_wrap_pos((float)org->oy + ty, Nf);
        if (update_speed && org->has_prev_com) {
            float dx = c_torus_delta(wx, org->prev_com_wx, Nf);
            float dy = c_torus_delta(wy, org->prev_com_wy, Nf);
            org->last_speed = sqrtf(dx * dx + dy * dy);
            org->clean_steps++;
        }
        org->prev_com_wx = org->com_wx = wx;
        org->prev_com_wy = org->com_wy = wy;
        org->has_prev_com = true;
    }

    float ctx = (float)(T / 2), cty = (float)(T / 2);
    if (m->m_cor_post > 1e-9f) {
        double ax = atan2((double)m->cor_sx, (double)m->cor_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
        double ay = atan2((double)m->cor_sy, (double)m->cor_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
        ctx = (float)(ax / two_pi_T); cty = (float)(ay / two_pi_T);
    }
    org->core_com_tx = ctx;
    org->core_com_ty = cty;

    float etx = ctx, ety = cty;
    if (m->m_eye_post > 1e-6f) {
        double ax = atan2((double)m->eye_sx, (double)m->eye_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
        double ay = atan2((double)m->eye_sy, (double)m->eye_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
        etx = (float)(ax / two_pi_T); ety = (float)(ay / two_pi_T);
        org->eye_com_wx = c_wrap_pos((float)org->ox + etx, Nf);
        org->eye_com_wy = c_wrap_pos((float)org->oy + ety, Nf);
    } else {
        org->eye_com_wx = org->com_wx;
        org->eye_com_wy = org->com_wy;
    }

    org->has_heading = false;
    org->heading_x = 0.0f; org->heading_y = 0.0f; org->dipole_dist = 0.0f;
    float dmin = w->p.heading_min_dipole;
    if (m->m_prp_post > 1e-6f && m->m_cor_post > 1e-6f) {
        double ax = atan2((double)m->prp_sx, (double)m->prp_cx); if (ax < 0.0) ax += 2.0 * CFL_PI_D;
        double ay = atan2((double)m->prp_sy, (double)m->prp_cy); if (ay < 0.0) ay += 2.0 * CFL_PI_D;
        float ptx = (float)(ax / two_pi_T), pty = (float)(ay / two_pi_T);
        float hx = c_torus_delta(ctx, ptx, (float)T);
        float hy = c_torus_delta(cty, pty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) { org->heading_x = hx / hn; org->heading_y = hy / hn; org->has_heading = true; }
    } else if (m->m_eye_post > 1e-6f && m->m_cor_post > 1e-6f) {
        float hx = c_torus_delta(etx, ctx, (float)T);
        float hy = c_torus_delta(ety, cty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) { org->heading_x = hx / hn; org->heading_y = hy / hn; org->has_heading = true; }
    }
}

int cfl_cuda_download_orgs(CflCudaCtx *ctx, CflWorld *w, bool download_kinematics) {
    if (!ctx || !w) return -1;
    CUDA_CHECK(cudaDeviceSynchronize());

    const uint32_t ttot = ctx->ttot;
    const size_t t_slots_ch = (size_t)ctx->max_slots * CFL_MAX_CH;
    CUDA_CHECK(cudaMemcpy(ctx->h_metas, ctx->d_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_A_stage, ctx->d_A, t_slots_ch * ttot * sizeof(float), cudaMemcpyDeviceToHost));

    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        CflOrg *org = &w->orgs[s];
        CflCudaOrgMeta *m = &ctx->h_metas[s];
        if (!org->alive) continue;
        if (!m->alive) {
            org->alive = false;
            continue;
        }
        for (int c = 0; c < org->genome.n_ch; c++) {
            org->organ_expressed[c] = (m->organ_expressed[c] != 0u);
            org->organ_age[c] = (int)m->organ_age[c];
            if (org->A[c] && (c == 0 || org->organ_expressed[c])) {
                memcpy(org->A[c], ctx->h_A_stage + ((size_t)s * CFL_MAX_CH + (size_t)c) * ttot, (size_t)ttot * sizeof(float));
            }
        }
        org->dH_org += m->dH_org;
        org->dS_org += m->dS_org;
        org->dRoundoff_org += m->dRoundoff_org;
        m->dH_org = 0.0; m->dS_org = 0.0; m->dRoundoff_org = 0.0;

        org->kernels_dirty = (m->kernels_dirty != 0u);
        org->has_oriented_kernels = (m->has_oriented_kernels != 0u);
        org->last_kernel_heading_ang = m->last_kernel_heading_ang;
        org->last_swim_fwd = m->last_swim_fwd;
        memcpy(org->nn_state, m->nn_state, sizeof(org->nn_state));
        memcpy(org->nn_in, m->nn_in, sizeof(org->nn_in));
        org->nn_out[0] = m->nn_out0; org->nn_out[1] = m->nn_out1; org->nn_out[2] = m->nn_out2;
        org->nn_out[3] = m->nn_out3; org->nn_out[4] = m->nn_out4; org->nn_out[5] = m->nn_out5; org->nn_out[6] = m->nn_out6;
        org->tent_touch = m->tent_touch;
        org->grapple_dx = m->grapple_dx;
        org->grapple_dy = m->grapple_dy;
        org->anchor_damp = (m->anchor_damp > 0.0f && m->anchor_damp <= 1.0f) ? m->anchor_damp : 1.0f;
        org->pain_accum = m->pain_accum;
        org->prev_total_mass = m->prev_total_mass;

        if (download_kinematics) {
            org->ox = (int)m->ox;
            org->oy = (int)m->oy;
            apply_host_kinematics_cuda(w, org, m, true);
            org->age++;
            if (org->bud_cooldown > 0) org->bud_cooldown--;
            float m_now = m->m_tot_post;
            org->last_mass = m_now;
            float decay_pk = expf(-w->p.dt / (w->p.peak_decay_tau > 10.0f ? w->p.peak_decay_tau : 4000.0f));
            org->peak_mass = fmaxf(m_now, org->peak_mass * decay_pk);
        }
    }
    /* Clear downloaded per-org ledger deltas on GPU */
    CUDA_CHECK(cudaMemcpy(ctx->d_metas, ctx->h_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyHostToDevice));
    return 0;
}

int cfl_cuda_download_world(CflCudaCtx *ctx, CflWorld *w) {
    if (!ctx || !w) return -1;
    /* Required by SPEC.md §4.2: call cudaDeviceSynchronize() BEFORE D2H copies! */
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Reduce any pending world/org ledger deltas deterministically before copying */
    k_reduce_world_ledger_pass1<<<ctx->n_reduce_blks, 256>>>(
        ctx->wtot, ctx->d_w_dH, ctx->d_w_dS, ctx->d_w_dI,
        ctx->d_blk_H, ctx->d_blk_S, ctx->d_blk_I);
    CUDA_CHECK(cudaGetLastError());
    k_reduce_ledger_final<<<1, 1>>>(
        ctx->n_reduce_blks, ctx->d_blk_H, ctx->d_blk_S, ctx->d_blk_I,
        ctx->max_slots, ctx->d_metas, ctx->d_ledger_deltas);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    size_t wbytes = (size_t)ctx->wtot * sizeof(float);
    CUDA_CHECK(cudaMemcpy(w->F0, ctx->d_F0, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->F1, ctx->d_F1, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->Fdet, ctx->d_Fdet, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->B, ctx->d_B, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->B_wall_gx, ctx->d_B_wall_gx, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->B_wall_gy, ctx->d_B_wall_gy, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->T, ctx->d_T, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->T_k0, ctx->d_Tk0, wbytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(w->T_k1, ctx->d_Tk1, wbytes, cudaMemcpyDeviceToHost));

    double deltas[4] = {0.0, 0.0, 0.0, 0.0};
    CUDA_CHECK(cudaMemcpy(deltas, ctx->d_ledger_deltas, 4u * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(ctx->d_ledger_deltas, 0, 4u * sizeof(double)));
    w->ledger.H += deltas[0];
    w->ledger.S += deltas[1];
    w->ledger.I += deltas[2];
    w->ledger.reint_roundoff += deltas[3];

    uint32_t gpu_kills = 0u;
    CUDA_CHECK(cudaMemcpy(&gpu_kills, ctx->d_total_kills, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(ctx->d_total_kills, 0, sizeof(uint32_t)));
    w->total_kills += (int)gpu_kills;

    const uint32_t ttot = ctx->ttot;
    const size_t t_slots_ch = (size_t)ctx->max_slots * CFL_MAX_CH;
    CUDA_CHECK(cudaMemcpy(ctx->h_metas, ctx->d_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ctx->h_A_stage, ctx->d_A, t_slots_ch * ttot * sizeof(float), cudaMemcpyDeviceToHost));

    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        CflOrg *org = &w->orgs[s];
        const CflCudaOrgMeta *m = &ctx->h_metas[s];
        if (!org->alive) continue;
        if (!m->alive) {
            org->alive = false;
            continue;
        }
        for (int c = 0; c < org->genome.n_ch; c++) {
            org->organ_expressed[c] = (m->organ_expressed[c] != 0u);
            org->organ_age[c] = (int)m->organ_age[c];
            if (org->A[c] && (c == 0 || org->organ_expressed[c])) {
                memcpy(org->A[c], ctx->h_A_stage + ((size_t)s * CFL_MAX_CH + (size_t)c) * ttot, (size_t)ttot * sizeof(float));
            }
        }
        org->ox = (int)m->ox;
        org->oy = (int)m->oy;
        org->com_wx = m->com_wx; org->com_wy = m->com_wy;
        org->prev_com_wx = m->prev_com_wx; org->prev_com_wy = m->prev_com_wy;
        org->has_prev_com = (m->has_prev_com != 0u);
        org->core_com_tx = m->core_com_tx; org->core_com_ty = m->core_com_ty;
        org->eye_com_wx = m->eye_com_wx; org->eye_com_wy = m->eye_com_wy;
        org->heading_x = m->heading_x; org->heading_y = m->heading_y;
        org->has_heading = (m->has_heading != 0u);
        org->dipole_dist = m->dipole_dist;
        org->last_speed = m->last_speed;
        org->last_swim_fwd = m->last_swim_fwd;
        org->clean_steps = m->clean_steps;
        org->last_mass = m->last_mass;
        org->peak_mass = m->peak_mass;
        org->age = m->age;
        org->bud_cooldown = m->bud_cooldown;
        org->kernels_dirty = (m->kernels_dirty != 0u);
        org->has_oriented_kernels = (m->has_oriented_kernels != 0u);
        org->last_kernel_heading_ang = m->last_kernel_heading_ang;
        org->last_swim_fwd = m->last_swim_fwd;
        memcpy(org->nn_state, m->nn_state, sizeof(org->nn_state));
        memcpy(org->nn_in, m->nn_in, sizeof(org->nn_in));
        org->nn_out[0] = m->nn_out0; org->nn_out[1] = m->nn_out1; org->nn_out[2] = m->nn_out2;
        org->nn_out[3] = m->nn_out3; org->nn_out[4] = m->nn_out4; org->nn_out[5] = m->nn_out5; org->nn_out[6] = m->nn_out6;
        org->tent_touch = m->tent_touch;
        org->grapple_dx = m->grapple_dx;
        org->grapple_dy = m->grapple_dy;
        org->anchor_damp = (m->anchor_damp > 0.0f && m->anchor_damp <= 1.0f) ? m->anchor_damp : 1.0f;
        org->pain_accum = m->pain_accum;
        org->prev_total_mass = m->prev_total_mass;
    }
    return 0;
}

/* Dispatch Pass A kernels using pre-built lists on device */
static int cuda_dispatch_pass_a_core(CflCudaCtx *ctx, uint32_t active_span, uint32_t n_biting) {
    if (active_span == 0u) return 0;
    const uint32_t T = ctx->T, ttot = ctx->ttot;
    const dim3 tg_row(T / 2u, 4u, 1u);
    const dim3 tg_col(8u, T / 2u, 1u);
    const dim3 tg_2d(16u, 16u, 1u);
    const uint32_t g2d = (T + 15u) / 16u;
    const uint32_t g1d = (ttot + 255u) / 256u;
    const size_t smem_row = (size_t)T * 4u * sizeof(float2);
    const size_t smem_col = (size_t)T * 9u * sizeof(float2);

    const CflCudaPassACounts &cnt = *ctx->h_counts;

    /* 1. Steric & Collision Pre-Pass */
    if (cnt.any_nbrs) {
        if (n_biting > 0u) {
            k_mark_jaw_reach<<<dim3(g2d, g2d, n_biting), tg_2d>>>(
                ctx->d_cfg, ctx->d_metas, ctx->d_biting_slots, ctx->d_A, ctx->d_jaw_mask);
            CUDA_CHECK(cudaGetLastError());
        }
        k_steric_pre<<<dim3(g2d, g2d, active_span), tg_2d>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_nbrs,
            ctx->d_M_own, ctx->d_M_sh, ctx->d_M_gang, ctx->d_jaw_mask, ctx->d_occ,
            ctx->d_o_eff, ctx->d_col_pre);
        CUDA_CHECK(cudaGetLastError());
    }

    /* 2. Oriented Kernel Rebuild if needed */
    if (cnt.n_ker > 0u) {
        uint32_t max_chunk = ctx->max_slots * CFL_MAX_CH;
        for (uint32_t k_off = 0u; k_off < cnt.n_ker; k_off += max_chunk) {
            uint32_t k_cnt = (cnt.n_ker - k_off > max_chunk) ? max_chunk : (cnt.n_ker - k_off);
            const CflCudaKerBuildItem *k_ptr = ctx->d_ker_items + k_off;
            k_eval_oriented_kernel<<<k_cnt, 256>>>(ctx->d_cfg, k_ptr, ctx->d_tmp_hat);
            CUDA_CHECK(cudaGetLastError());
            k_fft2d_row_c2c<<<dim3(1, T / 4u, k_cnt), tg_row, smem_row>>>(
                ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, 1);
            CUDA_CHECK(cudaGetLastError());
            k_fft2d_col_c2c<<<dim3(T / 8u, 1, k_cnt), tg_col, smem_col>>>(
                ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, 1);
            CUDA_CHECK(cudaGetLastError());
            k_copy_built_kernels<<<dim3(g1d, 1, k_cnt), 256>>>(
                ctx->d_cfg, ctx->d_metas, k_ptr, ctx->d_tmp_hat,
                ctx->d_K_self, ctx->d_K_fc, ctx->d_K_tc);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    /* 3. Zero U & Forward 2D FFT */
    if (cnt.n_fft > 0u) {
        k_zero_U<<<dim3(g1d, 1, active_span * CFL_MAX_CH), 256>>>(ctx->d_cfg, ctx->d_U);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_fwd_r2c<<<dim3(1, T / 4u, cnt.n_fft), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_fft_tile_idx, ctx->d_A, ctx->d_A_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_c2c<<<dim3(T / 8u, 1, cnt.n_fft), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_fft_tile_idx, ctx->d_A_hat, 1);
        CUDA_CHECK(cudaGetLastError());
    }

    /* 4. Self / FC / TC Convolutions */
    if (cnt.n_self > 0u) {
        k_convolve_mul<<<dim3(g1d, 1, cnt.n_self), 256>>>(
            ctx->d_cfg, ctx->d_conv_self, ctx->d_A_hat,
            ctx->d_K_self, ctx->d_K_fc, ctx->d_K_tc, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_c2c<<<dim3(1, T / 4u, cnt.n_self), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_inv_grow_U<<<dim3(T / 8u, 1, cnt.n_self), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_conv_self, ctx->d_tmp_hat, ctx->d_U);
        CUDA_CHECK(cudaGetLastError());
    }
    if (cnt.n_fc > 0u) {
        k_convolve_mul<<<dim3(g1d, 1, cnt.n_fc), 256>>>(
            ctx->d_cfg, ctx->d_conv_fc, ctx->d_A_hat,
            ctx->d_K_self, ctx->d_K_fc, ctx->d_K_tc, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_c2c<<<dim3(1, T / 4u, cnt.n_fc), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_inv_grow_U<<<dim3(T / 8u, 1, cnt.n_fc), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_conv_fc, ctx->d_tmp_hat, ctx->d_U);
        CUDA_CHECK(cudaGetLastError());
    }
    if (cnt.n_tc > 0u) {
        k_convolve_mul<<<dim3(g1d, 1, cnt.n_tc), 256>>>(
            ctx->d_cfg, ctx->d_conv_tc, ctx->d_A_hat,
            ctx->d_K_self, ctx->d_K_fc, ctx->d_K_tc, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_c2c<<<dim3(1, T / 4u, cnt.n_tc), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_c2c<<<dim3(T / 8u, 1, cnt.n_tc), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_accum_to_core_U<<<dim3(g1d, 1, active_span), 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_tc_map, ctx->d_tmp_hat, ctx->d_U);
        CUDA_CHECK(cudaGetLastError());
    }

    /* 5. P_prop & Passive Fields */
    if (cnt.n_pprop > 0u) {
        k_pprop_mul<<<dim3(g1d, 1, cnt.n_pprop), 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_pprop_slots,
            ctx->d_A_hat, ctx->d_Kpol, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_c2c<<<dim3(1, T / 4u, cnt.n_pprop), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_c2c<<<dim3(T / 8u, 1, cnt.n_pprop), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, -1);
        CUDA_CHECK(cudaGetLastError());
        k_pprop_max<<<cnt.n_pprop, 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_pprop_slots, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
    }
    k_passive_fields_and_seg<<<dim3(g2d, g2d, active_span), tg_2d>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_slot_to_pprop, ctx->d_tmp_hat,
        ctx->d_A, ctx->d_M_loc, ctx->d_M_own, ctx->d_U);
    CUDA_CHECK(cudaGetLastError());

    /* 6. Cushion o_eff & col_pre, Sobel steric & col, F_rot / m=2 */
    float *o_tmp_buf = (float *)ctx->d_tmp_hat;
    if (cnt.any_nbrs) {
        k_smooth_gauss3_pass1<<<dim3(g2d, g2d, active_span), tg_2d>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_o_eff, o_tmp_buf);
        CUDA_CHECK(cudaGetLastError());
    }
    k_smooth_gauss3_pass2_tilde<<<dim3(g2d, g2d, active_span), tg_2d>>>(
        ctx->d_cfg, ctx->d_metas, o_tmp_buf, ctx->d_M_loc, ctx->d_M_own,
        ctx->d_M_tilde_loc, ctx->d_M_tilde_full);
    CUDA_CHECK(cudaGetLastError());

    if (cnt.any_nbrs) {
        /* 1-pass 3x3 Gaussian cushion on col_pre matching CPU smooth_gauss3_tile(org->col_pre, sc->smooth_col) */
        k_smooth_gauss3_pass2_col<<<dim3(g2d, g2d, active_span), tg_2d>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_col_pre, ctx->d_smooth_col);
        CUDA_CHECK(cudaGetLastError());
        k_sobel_col<<<dim3(g2d, g2d, active_span), tg_2d>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_smooth_col, ctx->d_gcol);
        CUDA_CHECK(cudaGetLastError());
    }

    k_sobel_steric<<<dim3(g2d, g2d, active_span), tg_2d>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_M_tilde_loc, ctx->d_M_tilde_full,
        ctx->d_gm_loc, ctx->d_gm_full);
    CUDA_CHECK(cudaGetLastError());

    k_frot_com_and_compute<<<active_span, 256>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_M_loc, ctx->d_M_own, ctx->d_M_sh, ctx->d_A, ctx->d_frot);
    CUDA_CHECK(cudaGetLastError());

    /* 7. Flow displacements (Step a-d) + Gather Reintegration + Work/Caps/Margin */
    float2 *disp_buf = ctx->d_A_hat; /* reuse d_A_hat as d_disp */
    k_flow_disp_core<<<active_span, 256>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_U,
        ctx->d_M_tilde_loc, ctx->d_gm_loc, ctx->d_gcol, ctx->d_frot,
        ctx->d_u_bg_x, ctx->d_u_bg_y, ctx->d_B, ctx->d_B_wall_gx, ctx->d_B_wall_gy,
        disp_buf);
    CUDA_CHECK(cudaGetLastError());

    if (cnt.n_other > 0u) {
        k_flow_disp_other<<<dim3(g2d, g2d, cnt.n_other), tg_2d>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_slot_ch_other, ctx->d_A, ctx->d_U,
            ctx->d_M_tilde_loc, ctx->d_M_tilde_full, ctx->d_gm_loc, ctx->d_gm_full,
            ctx->d_gcol, ctx->d_frot,
            ctx->d_u_bg_x, ctx->d_u_bg_y, ctx->d_B, ctx->d_B_wall_gx, ctx->d_B_wall_gy,
            disp_buf);
        CUDA_CHECK(cudaGetLastError());
    }

    if (cnt.n_all > 0u) {
        k_advect_reintegrate_gather<<<dim3(g2d, g2d, cnt.n_all), tg_2d>>>(
            ctx->d_cfg, ctx->d_slot_ch_all, ctx->d_A, disp_buf, ctx->d_A_next);
        CUDA_CHECK(cudaGetLastError());
        k_post_reint_work_cap_margin<<<active_span, 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next);
        CUDA_CHECK(cudaGetLastError());
    }
    return 0;
}

static int cuda_pass_a_hybrid(CflCudaCtx *ctx, CflWorld *w) {
    if (w->p.enable_reef) {
        size_t wbytes = (size_t)ctx->wtot * sizeof(float);
        CUDA_CHECK(cudaMemcpy(ctx->d_B, w->B, wbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx->d_B_wall_gx, w->B_wall_gx, wbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx->d_B_wall_gy, w->B_wall_gy, wbytes, cudaMemcpyHostToDevice));
    }
    if (cuda_upload_orgs(ctx, w, false) != 0) return -1;

    uint32_t active_span = 0u;
    uint32_t n_biting = 0u;
    uint32_t active_list[CFL_MAX_ORGS];
    uint32_t n_act = 0u;
    bool any_nbrs = false;

    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        if (!ctx->h_metas[s].alive) continue;
        active_span = s + 1u;
        active_list[n_act++] = s;
        if (ctx->h_metas[s].is_biting) ctx->h_biting_slots[n_biting++] = s;
    }
    if (n_act == 0u) return 0;

    const int32_t T = (int32_t)ctx->T, N = (int32_t)ctx->N, maskN = (int32_t)ctx->maskN;
    const float dkin2 = w->p.delta_kin * w->p.delta_kin;
    uint32_t total_nbrs = 0u;
    for (uint32_t ai = 0u; ai < n_act; ai++) {
        uint32_t i = active_list[ai];
        CflCudaOrgMeta *mi = &ctx->h_metas[i];
        mi->nbr_offset = total_nbrs;
        uint32_t cnt = 0u;
        for (uint32_t aj = 0u; aj < n_act; aj++) {
            if (ai == aj) continue;
            uint32_t j = active_list[aj];
            const CflCudaOrgMeta *mj = &ctx->h_metas[j];
            int32_t dxo = (mj->ox - mi->ox) & maskN;
            int32_t dyo = (mj->oy - mi->oy) & maskN;
            if ((dxo >= T && dxo <= N - T) || (dyo >= T && dyo <= N - T)) continue;
            float dk0 = mj->kin_tag0 - mi->kin_tag0;
            float dk1 = mj->kin_tag1 - mi->kin_tag1;
            uint32_t is_kin = (dk0 * dk0 + dk1 * dk1 <= dkin2) ? 1u : 0u;
            ctx->h_nbrs[total_nbrs].nb_slot = j;
            ctx->h_nbrs[total_nbrs].is_kin = is_kin;
            ctx->h_nbrs[total_nbrs].is_biting = (!is_kin && mj->is_biting) ? 1u : 0u;
            total_nbrs++;
            cnt++;
        }
        mi->nbr_count = cnt;
        mi->has_o_eff_pre = (cnt > 0u) ? 1u : 0u;
        mi->has_col_pre = (cnt > 0u) ? 1u : 0u;
        if (cnt > 0u) any_nbrs = true;
    }

    CUDA_CHECK(cudaMemcpy(ctx->d_metas, ctx->h_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyHostToDevice));
    if (total_nbrs > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->d_nbrs, ctx->h_nbrs, (size_t)total_nbrs * sizeof(CflCudaNbr), cudaMemcpyHostToDevice));
    }
    if (n_biting > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->d_biting_slots, ctx->h_biting_slots, (size_t)n_biting * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    if (any_nbrs) {
        k_zero_occ<<<(ctx->wtot + 255u) / 256u, 256>>>(ctx->d_occ, ctx->wtot);
        CUDA_CHECK(cudaGetLastError());
    }

    k_stepA_dust_and_mass<<<active_span, 256>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_A,
        ctx->d_M_loc, ctx->d_M_own, ctx->d_M_sh, ctx->d_M_gang,
        any_nbrs ? ctx->d_occ : NULL);
    CUDA_CHECK(cudaGetLastError());

    k_apply_m2_asym<<<active_span, 256>>>(
        ctx->d_cfg, ctx->d_metas, ctx->d_A, (float *)ctx->d_tmp_hat);
    CUDA_CHECK(cudaGetLastError());

    k_build_passA_lists<<<1, 1>>>(
        ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas,
        ctx->d_ker_items, ctx->d_fft_tile_idx,
        ctx->d_conv_self, ctx->d_conv_fc, ctx->d_conv_tc,
        ctx->d_tc_map, ctx->d_pprop_slots, ctx->d_slot_to_pprop,
        ctx->d_slot_ch_other, ctx->d_slot_ch_all, ctx->d_counts);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(ctx->h_counts, ctx->d_counts, sizeof(CflCudaPassACounts), cudaMemcpyDeviceToHost));
    ctx->h_counts->any_nbrs = any_nbrs ? 1u : 0u;

    if (cuda_dispatch_pass_a_core(ctx, active_span, n_biting) != 0) return -1;
    if (cfl_cuda_download_orgs(ctx, w, false) != 0) return -1;
    return 0;
}

static int cuda_pass_b_hybrid(CflCudaCtx *ctx, CflWorld *w) {
    if (cuda_upload_orgs(ctx, w, false) != 0) return -1;
    uint32_t active_span = 0u;
    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        if (ctx->h_metas[s].alive) active_span = s + 1u;
    }
    if (active_span == 0u) return 0;

    k_passB_prep<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A);
    CUDA_CHECK(cudaGetLastError());
    k_passB_diff<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next);
    CUDA_CHECK(cudaGetLastError());
    k_recenter_com<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next);
    CUDA_CHECK(cudaGetLastError());
    k_recenter_shift_and_kin<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next, 0u);
    CUDA_CHECK(cudaGetLastError());

    if (cfl_cuda_download_orgs(ctx, w, true) != 0) return -1;
    return 0;
}

int cfl_cuda_hybrid_step(CflCudaCtx *ctx, CflWorld *w) {
    if (!ctx || !w) return -1;
    cfl_world_pre_tile_pass(w);
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive) cfl_org_step_ctrnn_only(w, &w->orgs[i]);
    }
    if (cuda_pass_a_hybrid(ctx, w) != 0) return -1;
    cfl_world_ecology_step(w);
    if (cuda_pass_b_hybrid(ctx, w) != 0) return -1;
    cfl_world_end_step(w);
    return 0;
}

/* =========================================================================
 * Full GPU-Resident Step (Ecology + CTRNN + Pass A + Pass B)
 * ========================================================================= */
static int cuda_gpu_single_step(CflCudaCtx *ctx, CflWorld *w) {
    sync_cuda_cfg(ctx, w);
    uint32_t n_act = 0u, active_span = 0u;
    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        if (w->orgs[s].alive) {
            ctx->h_active_slots[n_act++] = s;
            active_span = s + 1u;
        }
    }
    ctx->h_cfg->n_active = n_act;
    CUDA_CHECK(cudaMemcpy(ctx->d_cfg, ctx->h_cfg, sizeof(CflCudaCfg), cudaMemcpyHostToDevice));
    if (n_act > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->d_active_slots, ctx->h_active_slots, (size_t)n_act * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }

    const uint32_t N = ctx->N;
    const dim3 tg_w(16u, 16u, 1u);
    const dim3 gr_w((N + 15u) / 16u, (N + 15u) / 16u, 1u);

    /* 1. World mass scatter (strict slot-ordered gather) + B_wall_grad */
    k_world_scatter<<<gr_w, tg_w>>>(ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_A, ctx->d_Mw, ctx->d_Mw_sh);
    CUDA_CHECK(cudaGetLastError());
    k_wall_grad<<<gr_w, tg_w>>>(ctx->d_cfg, ctx->d_B, ctx->d_B_wall_gx, ctx->d_B_wall_gy);
    CUDA_CHECK(cudaGetLastError());

    if (n_act > 0u) {
        /* 2. CTRNN sensory readout & leaky integration */
        k_ctrnn_step<<<n_act, 256>>>(
            ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_A,
            ctx->d_Mw, ctx->d_B, ctx->d_u_bg_x, ctx->d_u_bg_y,
            ctx->d_F0, ctx->d_F1, ctx->d_Fdet, ctx->d_w_trench,
            ctx->d_T, ctx->d_Tk0, ctx->d_Tk1);
        CUDA_CHECK(cudaGetLastError());

        /* 3. GPU neighbor lists & occupancy mask */
        CUDA_CHECK(cudaMemset(ctx->d_any_nbrs, 0, sizeof(uint32_t)));
        k_build_nbrs_gpu<<<(n_act + 63u) / 64u, 64>>>(
            ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_nbrs, ctx->d_any_nbrs);
        CUDA_CHECK(cudaGetLastError());

        uint32_t any_nbrs = 0u;
        CUDA_CHECK(cudaMemcpy(&any_nbrs, ctx->d_any_nbrs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (any_nbrs) {
            k_zero_occ<<<(ctx->wtot + 255u) / 256u, 256>>>(ctx->d_occ, ctx->wtot);
            CUDA_CHECK(cudaGetLastError());
        }

        /* 4. Pass A: dust + m=2 + lists + steric_pre + FFT + flow + gather + caps */
        k_stepA_dust_and_mass<<<active_span, 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_A,
            ctx->d_M_loc, ctx->d_M_own, ctx->d_M_sh, ctx->d_M_gang,
            any_nbrs ? ctx->d_occ : NULL);
        CUDA_CHECK(cudaGetLastError());

        k_apply_m2_asym<<<active_span, 256>>>(
            ctx->d_cfg, ctx->d_metas, ctx->d_A, (float *)ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());

        k_build_passA_lists<<<1, 1>>>(
            ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas,
            ctx->d_ker_items, ctx->d_fft_tile_idx,
            ctx->d_conv_self, ctx->d_conv_fc, ctx->d_conv_tc,
            ctx->d_tc_map, ctx->d_pprop_slots, ctx->d_slot_to_pprop,
            ctx->d_slot_ch_other, ctx->d_slot_ch_all, ctx->d_counts);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(ctx->h_counts, ctx->d_counts, sizeof(CflCudaPassACounts), cudaMemcpyDeviceToHost));
        ctx->h_counts->any_nbrs = any_nbrs ? 1u : 0u;

        /* Collect biting slots if neighbors present */
        uint32_t n_biting = 0u;
        if (any_nbrs) {
            CUDA_CHECK(cudaMemcpy(ctx->h_metas, ctx->d_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyDeviceToHost));
            for (uint32_t ai = 0u; ai < n_act; ai++) {
                uint32_t s = ctx->h_active_slots[ai];
                if (ctx->h_metas[s].is_biting) ctx->h_biting_slots[n_biting++] = s;
            }
            if (n_biting > 0u) {
                CUDA_CHECK(cudaMemcpy(ctx->d_biting_slots, ctx->h_biting_slots, (size_t)n_biting * sizeof(uint32_t), cudaMemcpyHostToDevice));
            }
        }

        if (cuda_dispatch_pass_a_core(ctx, active_span, n_biting) != 0) return -1;

        /* 5. GPU-Resident Ecology: Metabolism, Upkeep & Reef */
        if (w->p.enable_food) {
            k_meta_pass1_scale<<<gr_w, tg_w>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_A,
                ctx->d_F0, ctx->d_F1, ctx->d_Fdet, ctx->d_B,
                ctx->d_F0_eff, ctx->d_F1_eff, ctx->d_Fdet_eff,
                ctx->d_F_scale0, ctx->d_F_scale1, ctx->d_F_scale2);
            CUDA_CHECK(cudaGetLastError());

            k_meta_pass2_food<<<gr_w, tg_w>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_A,
                ctx->d_F0, ctx->d_F1, ctx->d_Fdet, ctx->d_B,
                ctx->d_F0_eff, ctx->d_F1_eff, ctx->d_Fdet_eff,
                ctx->d_F_scale0, ctx->d_F_scale1, ctx->d_F_scale2,
                ctx->d_w_dH);
            CUDA_CHECK(cudaGetLastError());

            k_meta_coord_upkeep<<<n_act, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_A);
            CUDA_CHECK(cudaGetLastError());

            k_meta_upkeep_and_reef<<<gr_w, tg_w>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_A,
                ctx->d_Fdet, ctx->d_B, ctx->d_T, ctx->d_Tk0, ctx->d_Tk1,
                ctx->d_w_shallows, ctx->d_w_dH, ctx->d_prey_bitten_px);
            CUDA_CHECK(cudaGetLastError());

            if (w->p.enable_toxin) {
                k_tox_pain_reduce<<<n_act, 256>>>(
                    ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_prey_bitten_px);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        /* 6. GPU-Resident Ecology: Two-Pass Predation */
        if (w->p.enable_predation) {
            const uint32_t T = ctx->T;
            const uint32_t g2d = (T + 15u) / 16u;
            k_pred_prep<<<n_act, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_A,
                ctx->d_prey_M, ctx->d_prey_sh_frac, ctx->d_prey_tox_sat,
                ctx->d_raw_jaw, ctx->d_pred_venom_px);
            CUDA_CHECK(cudaGetLastError());

            k_pred_halo<<<dim3(g2d, g2d, n_act), dim3(16, 16, 1)>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_raw_jaw, ctx->d_sm_jaw);
            CUDA_CHECK(cudaGetLastError());

            k_pred_build_pairs<<<(n_act + 63u) / 64u, 64>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_prey_preds);
            CUDA_CHECK(cudaGetLastError());

            k_pred_pass1<<<dim3(g2d, g2d, n_act), dim3(16, 16, 1)>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_prey_preds,
                ctx->d_prey_M, ctx->d_prey_sh_frac, ctx->d_prey_tox_sat, ctx->d_sm_jaw, ctx->d_B, ctx->d_prey_demand);
            CUDA_CHECK(cudaGetLastError());

            k_pred_pass2_world<<<gr_w, tg_w>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_prey_preds,
                ctx->d_prey_M, ctx->d_prey_sh_frac, ctx->d_prey_tox_sat, ctx->d_prey_demand, ctx->d_sm_jaw,
                ctx->d_A, ctx->d_B, ctx->d_Fdet, ctx->d_w_dH, ctx->d_prey_bitten_px, ctx->d_pred_venom_px);
            CUDA_CHECK(cudaGetLastError());

            k_pred_prey_summary<<<n_act, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_prey_preds,
                ctx->d_prey_M, ctx->d_prey_sh_frac, ctx->d_prey_tox_sat, ctx->d_prey_demand, ctx->d_sm_jaw,
                ctx->d_prey_bitten_px, ctx->d_A, ctx->d_B,
                ctx->d_prey_tot_bitten, ctx->d_prey_m_rem, ctx->d_pred_bite);
            CUDA_CHECK(cudaGetLastError());

            k_pred_apply_kills<<<1, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_prey_preds,
                ctx->d_prey_tot_bitten, ctx->d_prey_m_rem, ctx->d_pred_bite,
                ctx->d_A, ctx->d_Fdet, ctx->d_w_dH, ctx->d_w_dS,
                ctx->d_pred_bitten_tot, ctx->d_total_kills);
            CUDA_CHECK(cudaGetLastError());

            k_pred_bite_cost<<<n_act, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_pred_bitten_tot,
                ctx->d_pred_venom_px, ctx->d_A);
            CUDA_CHECK(cudaGetLastError());
        }

        /* 6b. v3.1b ORG_TENTACLE Exact Newton-3rd-Law Contact Grapple & Coral Reef Anchor */
        {
            const uint32_t T = ctx->T;
            const uint32_t g2d = (T + 15u) / 16u;
            k_tent_prep<<<n_act, 256>>>(
                ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_A, ctx->d_B,
                ctx->d_prey_M, ctx->d_raw_jaw);
            CUDA_CHECK(cudaGetLastError());
            if (w->p.enable_tentacle && w->p.k_grapple > 0.0f) {
                k_tent_halo<<<dim3(g2d, g2d, n_act), dim3(16, 16, 1)>>>(
                    ctx->d_cfg, ctx->d_active_slots, ctx->d_metas, ctx->d_raw_jaw, ctx->d_sm_jaw);
                CUDA_CHECK(cudaGetLastError());
                k_tent_grapple_pairs<<<n_act, 256>>>(
                    ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas,
                    ctx->d_prey_M, ctx->d_sm_jaw, ctx->d_pred_bite, ctx->d_A);
                CUDA_CHECK(cudaGetLastError());
                k_tent_apply_and_clamp<<<1, 1>>>(
                    ctx->d_cfg, ctx->d_active_slots, n_act, ctx->d_metas, ctx->d_pred_bite);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    /* 7. Chemical Diffusion, Wisps, Reef Weathering & Toxin Plume Diffusion */
    if (w->p.enable_food) {
        if (w->p.enable_wisps) {
            k_stamp_wisps<<<gr_w, tg_w>>>(ctx->d_cfg, ctx->d_wisps, ctx->d_wisp_field);
            CUDA_CHECK(cudaGetLastError());
        }
        k_diffuse_washout_field<<<gr_w, tg_w>>>(
            ctx->d_cfg, ctx->d_F0, ctx->d_F0_next, ctx->d_B, ctx->d_w_shallows, ctx->d_w_gyre, ctx->d_w_trench,
            ctx->d_F1, ctx->d_Fdet,
            ctx->d_wisp_field, w->p.D_F0, w->p.lam_F0, CFL_G_F0, 1u, 0u, ctx->d_w_dI, ctx->d_w_dS);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(ctx->d_F0, ctx->d_F0_next, (size_t)ctx->wtot * sizeof(float), cudaMemcpyDeviceToDevice));

        if (w->p.enable_cascade) {
            k_diffuse_washout_field<<<gr_w, tg_w>>>(
                ctx->d_cfg, ctx->d_F1, ctx->d_F1_next, ctx->d_B, ctx->d_w_shallows, ctx->d_w_gyre, ctx->d_w_trench,
                ctx->d_F1, ctx->d_Fdet,
                ctx->d_wisp_field, w->p.D_F1, w->p.lam_F1, CFL_G_F1, 0u, 0u, ctx->d_w_dI, ctx->d_w_dS);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(ctx->d_F1, ctx->d_F1_next, (size_t)ctx->wtot * sizeof(float), cudaMemcpyDeviceToDevice));
        }

        k_diffuse_washout_field<<<gr_w, tg_w>>>(
            ctx->d_cfg, ctx->d_Fdet, ctx->d_Fdet_next, ctx->d_B, ctx->d_w_shallows, ctx->d_w_gyre, ctx->d_w_trench,
            ctx->d_F1, ctx->d_Fdet,
            ctx->d_wisp_field, w->p.D_Fdet, w->p.lam_Fdet, CFL_G_FDET, 0u, 1u, ctx->d_w_dI, ctx->d_w_dS);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(ctx->d_Fdet, ctx->d_Fdet_next, (size_t)ctx->wtot * sizeof(float), cudaMemcpyDeviceToDevice));
    }

    if (w->p.enable_reef) {
        k_reef_erode<<<gr_w, tg_w>>>(
            ctx->d_cfg, ctx->d_B, ctx->d_w_shallows, ctx->d_w_gyre, ctx->d_w_trench,
            ctx->d_w_dH, ctx->d_w_dS);
        CUDA_CHECK(cudaGetLastError());
    }

    if (w->p.enable_toxin) {
        k_diffuse_decay_toxin<<<gr_w, tg_w>>>(
            ctx->d_cfg, ctx->d_T, ctx->d_Tk0, ctx->d_Tk1,
            ctx->d_T_next, ctx->d_Tk0_next, ctx->d_Tk1_next,
            ctx->d_w_dH, ctx->d_w_dS);
        CUDA_CHECK(cudaGetLastError());
        size_t wbytes = (size_t)ctx->wtot * sizeof(float);
        CUDA_CHECK(cudaMemcpy(ctx->d_T, ctx->d_T_next, wbytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(ctx->d_Tk0, ctx->d_Tk0_next, wbytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(ctx->d_Tk1, ctx->d_Tk1_next, wbytes, cudaMemcpyDeviceToDevice));
    }

    /* 8. Pass B: Embryogenesis + Recenter + GPU Kinematics */
    if (active_span > 0u) {
        k_passB_prep<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A);
        CUDA_CHECK(cudaGetLastError());
        k_passB_diff<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next);
        CUDA_CHECK(cudaGetLastError());
        k_recenter_com<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next);
        CUDA_CHECK(cudaGetLastError());
        k_recenter_shift_and_kin<<<active_span, 256>>>(ctx->d_cfg, ctx->d_metas, ctx->d_A, ctx->d_A_next, 1u);
        CUDA_CHECK(cudaGetLastError());
    }

    /* 9. Deterministic fixed-order ledger reduction */
    k_reduce_world_ledger_pass1<<<ctx->n_reduce_blks, 256>>>(
        ctx->wtot, ctx->d_w_dH, ctx->d_w_dS, ctx->d_w_dI,
        ctx->d_blk_H, ctx->d_blk_S, ctx->d_blk_I);
    CUDA_CHECK(cudaGetLastError());
    k_reduce_ledger_final<<<1, 1>>>(
        ctx->n_reduce_blks, ctx->d_blk_H, ctx->d_blk_S, ctx->d_blk_I,
        ctx->max_slots, ctx->d_metas, ctx->d_ledger_deltas);
    CUDA_CHECK(cudaGetLastError());

    w->step_count++;
    return 0;
}

static int cuda_rebuild_all_kernels_on_gpu(CflCudaCtx *ctx, const CflWorld *w) {
    uint32_t n_ker = 0u;
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    for (uint32_t s = 0u; s < ctx->max_slots; s++) {
        const CflOrg *org = &w->orgs[s];
        if (!org->alive) continue;
        CflCudaOrgMeta *m = &ctx->h_metas[s];
        bool ori = org->has_oriented_kernels;
        float ang = ori ? org->last_kernel_heading_ang : 0.0f;
        m->rebuild_oriented = ori ? 1u : 0u;
        m->rebuild_ang = ang;
        float R = c_clampf(m->R, 7.0f, 15.0f) * hs;
        float hx = ori ? cosf(ang) : 1.0f;
        float hy = ori ? sinf(ang) : 0.0f;
        for (uint32_t c = 0u; c < m->n_ch; c++) {
            float a1 = ori ? c_clampf(m->asym_a1[c], -0.75f, 0.75f) : 0.0f;
            float a2 = ori ? c_clampf(m->asym_a2[c], -0.75f, 0.75f) : 0.0f;
            ctx->h_ker_items[n_ker++] = { s, c, 0u, a1, a2, hx, hy, R, m->k_self[c] };
            if (c >= 1u) {
                ctx->h_ker_items[n_ker++] = { s, c, 1u, a1, a2, hx, hy, R, m->k_fc[c] };
                if (m->organ_type[c] == ORG_PROPULSOR) {
                    ctx->h_ker_items[n_ker++] = { s, c, 2u, a1, a2, hx, hy, R, m->k_tc[c] };
                }
            }
        }
    }
    if (n_ker == 0u) {
        ctx->gpu_kernels_synced = true;
        return 0;
    }
    CUDA_CHECK(cudaMemcpy(ctx->d_metas, ctx->h_metas, (size_t)ctx->max_slots * sizeof(CflCudaOrgMeta), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_ker_items, ctx->h_ker_items, (size_t)n_ker * sizeof(CflCudaKerBuildItem), cudaMemcpyHostToDevice));

    const uint32_t T = ctx->T, ttot = ctx->ttot;
    const dim3 tg_row(T / 2u, 4u, 1u);
    const dim3 tg_col(8u, T / 2u, 1u);
    const uint32_t g1d = (ttot + 255u) / 256u;
    const size_t smem_row = (size_t)T * 4u * sizeof(float2);
    const size_t smem_col = (size_t)T * 9u * sizeof(float2);

    uint32_t max_chunk = ctx->max_slots * CFL_MAX_CH;
    for (uint32_t k_off = 0u; k_off < n_ker; k_off += max_chunk) {
        uint32_t k_cnt = (n_ker - k_off > max_chunk) ? max_chunk : (n_ker - k_off);
        const CflCudaKerBuildItem *k_ptr = ctx->d_ker_items + k_off;
        k_eval_oriented_kernel<<<k_cnt, 256>>>(ctx->d_cfg, k_ptr, ctx->d_tmp_hat);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_row_c2c<<<dim3(1, T / 4u, k_cnt), tg_row, smem_row>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, 1);
        CUDA_CHECK(cudaGetLastError());
        k_fft2d_col_c2c<<<dim3(T / 8u, 1, k_cnt), tg_col, smem_col>>>(
            ctx->d_cfg, ctx->d_identity_idx, ctx->d_tmp_hat, 1);
        CUDA_CHECK(cudaGetLastError());
        k_copy_built_kernels<<<dim3(g1d, 1, k_cnt), 256>>>(
            ctx->d_cfg, ctx->d_metas, k_ptr, ctx->d_tmp_hat,
            ctx->d_K_self, ctx->d_K_fc, ctx->d_K_tc);
        CUDA_CHECK(cudaGetLastError());
    }
    ctx->gpu_kernels_synced = true;
    return 0;
}

int cfl_cuda_gpu_step_batch(CflCudaCtx *ctx, CflWorld *w, int n_steps) {
    if (!ctx || !w || n_steps < 0) return -1;
    if (!ctx->gpu_kernels_synced) {
        if (cuda_rebuild_all_kernels_on_gpu(ctx, w) != 0) return -1;
    }
    const int L = w->p.bookkeep_interval;
    for (int s = 0; s < n_steps; s++) {
        if (cuda_gpu_single_step(ctx, w) != 0) return -1;
        if (L > 0 && (w->step_count % L) == 0) {
            if (cfl_cuda_download_world(ctx, w) != 0) return -1;
            cfl_bookkeep(w);
            /* Re-upload world & orgs after CPU bookkeeping (deaths/mitoses/budding) */
            if (cuda_upload_world_env(ctx, w) != 0) return -1;
            if (cuda_upload_orgs(ctx, w, true) != 0) return -1;
            if (cuda_rebuild_all_kernels_on_gpu(ctx, w) != 0) return -1;
        }
    }
    return 0;
}

/* =========================================================================
 * Standalone `cfl_cuda` Binary (`--mode evolve|parity|resume_test`)
 * Compiled whenever CFL_CUDA_NO_MAIN is not defined (or CFL_CUDA_MAIN is defined).
 * ========================================================================= */
#if !defined(CFL_CUDA_NO_MAIN) || defined(CFL_CUDA_MAIN)

static double cuda_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void recover_alife_dir(const char *dir) {
    if (!dir || dir[0] == '\0') return;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        size_t len = strlen(de->d_name);
        if (len > 6 && strcmp(de->d_name + len - 6, ".alife") == 0) {
            char full[1024];
            snprintf(full, sizeof(full), "%s/%s", dir, de->d_name);
            int nf = cfl_alife_recover_header(full);
            if (nf >= 0) {
                printf("  [RECOVER] Recovered %s -> %d frames\n", full, nf);
            }
        }
    }
    closedir(dp);
}

static double compare_worlds_exact(const CflWorld *a, const CflWorld *b) {
    if (!a || !b || a->p.N != b->p.N || a->max_orgs != b->max_orgs) return 1e9;
    double mx = 0.0;
    size_t wtot = (size_t)a->p.N * (size_t)a->p.N;
    for (size_t i = 0; i < wtot; i++) {
        double d0 = fabs((double)a->F0[i]   - (double)b->F0[i]);   if (d0 > mx) mx = d0;
        double d1 = fabs((double)a->F1[i]   - (double)b->F1[i]);   if (d1 > mx) mx = d1;
        double d2 = fabs((double)a->Fdet[i] - (double)b->Fdet[i]); if (d2 > mx) mx = d2;
        double d3 = fabs((double)a->B[i]    - (double)b->B[i]);    if (d3 > mx) mx = d3;
        double d4 = fabs((double)a->T[i]    - (double)b->T[i]);    if (d4 > mx) mx = d4;
        double d5 = fabs((double)a->T_k0[i] - (double)b->T_k0[i]); if (d5 > mx) mx = d5;
        double d6 = fabs((double)a->T_k1[i] - (double)b->T_k1[i]); if (d6 > mx) mx = d6;
    }
    size_t ttot = (size_t)CFL_TILE_SIZE * (size_t)CFL_TILE_SIZE;
    for (int i = 0; i < a->max_orgs; i++) {
        if (a->orgs[i].alive != b->orgs[i].alive) return 1e8;
        if (!a->orgs[i].alive) continue;
        if (a->orgs[i].id != b->orgs[i].id || a->orgs[i].ox != b->orgs[i].ox ||
            a->orgs[i].oy != b->orgs[i].oy || a->orgs[i].genome.n_ch != b->orgs[i].genome.n_ch) return 1e8;
        for (int c = 0; c < a->orgs[i].genome.n_ch; c++) {
            for (size_t p = 0; p < ttot; p++) {
                double d = fabs((double)a->orgs[i].A[c][p] - (double)b->orgs[i].A[c][p]);
                if (d > mx) mx = d;
            }
        }
    }
    double dl = fabs(a->ledger.H - b->ledger.H) + fabs(a->ledger.S - b->ledger.S) + fabs(a->ledger.I - b->ledger.I);
    if (dl > mx) mx = dl;
    if (a->rng != b->rng || a->step_count != b->step_count) return 1e8;
    return mx;
}

static int mode_parity(int N, int steps, unsigned int seed, bool swimmer_start) {
    printf("\n=== CFL_CUDA PARITY CHECK (CPU vs CUDA hybrid_step, N=%d, steps=%d) ===\n", N, steps);
    CflParams p = cfl_default_params(N, seed);
    p.n_threads = 1;
    p.enable_mutation = true;
    p.enable_recomb = true;

    CflWorld *wc = cfl_create(&p);
    CflWorld *wg = cfl_create(&p);
    CflGenome g = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_4organ_test();
    if (!swimmer_start) {
        uint32_t prng = seed ^ 0xA5A5u;
        cfl_add_organ(&g, ORG_GANGLION, &prng);
        cfl_add_organ(&g, ORG_TOXIN, &prng);
        cfl_add_organ(&g, ORG_FIN, &prng);
        cfl_add_organ(&g, ORG_TENTACLE, &prng);
        g.brain.bias_out[0] = 0.20f;
        g.brain.bias_out[1] = -0.25f;
    }
    for (int k = 0; k < 6; k++) {
        float wx = 40.0f + 32.0f * (float)k;
        float wy = 64.0f + 24.0f * (float)k;
        cfl_seed_adult(wc, &g, wx, wy, 0.4f * (float)k, 90.0f);
        cfl_seed_adult(wg, &g, wx, wy, 0.4f * (float)k, 90.0f);
    }
    cfl_reset_ledger(wc);
    cfl_reset_ledger(wg);

    int cerr = 0;
    CflCudaCtx *ctx = cfl_cuda_create(wg, &cerr);
    if (!ctx) {
        fprintf(stderr, "[parity] cfl_cuda_create failed (err=%d)\n", cerr);
        cfl_destroy(wc); cfl_destroy(wg);
        return 1;
    }

    for (int t = 0; t < steps; t++) {
        cfl_step(wc);
        if (cfl_cuda_hybrid_step(ctx, wg) != 0) {
            fprintf(stderr, "[parity] cfl_cuda_hybrid_step failed at t=%d\n", t);
            cfl_cuda_destroy(ctx); cfl_destroy(wc); cfl_destroy(wg);
            return 1;
        }
    }

    double num = 0.0, den = 0.0;
    size_t ttot = (size_t)CFL_TILE_SIZE * (size_t)CFL_TILE_SIZE;
    for (int i = 0; i < wc->max_orgs; i++) {
        if (!wc->orgs[i].alive || !wg->orgs[i].alive) continue;
        for (int c = 0; c < wc->orgs[i].genome.n_ch; c++) {
            for (size_t j = 0; j < ttot; j++) {
                double da = (double)wc->orgs[i].A[c][j] - (double)wg->orgs[i].A[c][j];
                num += da * da;
                den += (double)wc->orgs[i].A[c][j] * (double)wc->orgs[i].A[c][j];
            }
        }
    }
    double l2_rel = sqrt(num) / (sqrt(den) + 1e-12);
    double rel_dE_c = cfl_ledger_rel_err(wc);
    double rel_dE_g = cfl_ledger_rel_err(wg);
    int pass = (l2_rel < 1e-4 && rel_dE_g < 1e-6);

    printf("  L2_rel=%.3e (<1e-4) | rel|dE| CPU=%.2e CUDA=%.2e (<1e-6) | %s\n",
           l2_rel, rel_dE_c, rel_dE_g, pass ? "PASS" : "FAIL");

    cfl_cuda_destroy(ctx);
    cfl_destroy(wc);
    cfl_destroy(wg);
    return pass ? 0 : 1;
}

static int mode_resume_test(int N, int steps, unsigned int seed, bool swimmer_start) {
    int half = steps / 2;
    if (half < 1) half = 1;
    steps = half * 2;
    printf("\n=== CFL_CUDA BIT-EXACT RESUME TEST (0->%d vs 0->%d->%d, N=%d) ===\n",
           steps, half, steps, N);

    char tmp_ckpt[256];
    snprintf(tmp_ckpt, sizeof(tmp_ckpt), "/tmp/cfl_cuda_resume_%u.cfl", (unsigned)seed);

    CflParams p = cfl_default_params(N, seed);
    p.enable_mutation = true;
    p.enable_recomb = true;

    CflWorld *w_full = cfl_create(&p);
    CflWorld *w_half = cfl_create(&p);
    CflGenome g = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_proto_cell();
    for (int k = 0; k < 8; k++) {
        int wm = (k * w_full->n_wisps) / 8;
        float r_s = w_full->wisp_cradle[wm] ? 16.0f : w_full->p.wisp_orbit_r;
        float ang = w_full->wisp_psi[wm];
        float wx = w_full->wisp_x0[wm] + r_s * cosf(ang);
        float wy = w_full->wisp_y0[wm] + r_s * sinf(ang);
        cfl_seed_adult(w_full, &g, wx, wy, 0.3f * (float)k, 75.0f);
        cfl_seed_adult(w_half, &g, wx, wy, 0.3f * (float)k, 75.0f);
    }
    cfl_reset_ledger(w_full);
    cfl_reset_ledger(w_half);

    int cerr = 0;
    CflCudaCtx *ctx_full = cfl_cuda_create(w_full, &cerr);
    CflCudaCtx *ctx_half = cfl_cuda_create(w_half, &cerr);
    if (!ctx_full || !ctx_half) {
        fprintf(stderr, "[resume_test] cfl_cuda_create failed (err=%d)\n", cerr);
        cfl_cuda_destroy(ctx_full); cfl_cuda_destroy(ctx_half);
        cfl_destroy(w_full); cfl_destroy(w_half);
        return 1;
    }

    if (cfl_cuda_gpu_step_batch(ctx_full, w_full, steps) != 0 ||
        cfl_cuda_download_world(ctx_full, w_full) != 0) {
        fprintf(stderr, "[resume_test] full run failed\n");
        cfl_cuda_destroy(ctx_full); cfl_cuda_destroy(ctx_half);
        cfl_destroy(w_full); cfl_destroy(w_half);
        return 1;
    }

    if (cfl_cuda_gpu_step_batch(ctx_half, w_half, half) != 0 ||
        cfl_cuda_download_world(ctx_half, w_half) != 0) {
        fprintf(stderr, "[resume_test] half run failed\n");
        cfl_cuda_destroy(ctx_full); cfl_cuda_destroy(ctx_half);
        cfl_destroy(w_full); cfl_destroy(w_half);
        return 1;
    }
    cfl_cuda_destroy(ctx_half);

    if (!cfl_ckpt_save_verified(w_half, tmp_ckpt)) {
        fprintf(stderr, "[resume_test] cfl_ckpt_save_verified failed\n");
        cfl_cuda_destroy(ctx_full); cfl_destroy(w_full); cfl_destroy(w_half);
        return 1;
    }
    cfl_destroy(w_half);

    CflWorld *w_res = cfl_ckpt_load_verified(tmp_ckpt);
    remove(tmp_ckpt);
    if (!w_res) {
        fprintf(stderr, "[resume_test] cfl_ckpt_load_verified failed\n");
        cfl_cuda_destroy(ctx_full); cfl_destroy(w_full);
        return 1;
    }
    CflCudaCtx *ctx_res = cfl_cuda_create(w_res, &cerr);
    if (!ctx_res || cfl_cuda_gpu_step_batch(ctx_res, w_res, steps - half) != 0 ||
        cfl_cuda_download_world(ctx_res, w_res) != 0) {
        fprintf(stderr, "[resume_test] resumed run failed\n");
        cfl_cuda_destroy(ctx_full); cfl_cuda_destroy(ctx_res);
        cfl_destroy(w_full); cfl_destroy(w_res);
        return 1;
    }

    double diff = compare_worlds_exact(w_full, w_res);
    double rel_dE = cfl_ledger_rel_err(w_full);
    int pass = (diff == 0.0 && rel_dE < 1e-6);
    printf("  0->%d vs 0->%d->%d max|diff|=%.3e | rel|dE|=%.2e | %s\n",
           steps, half, steps, diff, rel_dE, pass ? "PASS" : "FAIL");

    cfl_cuda_destroy(ctx_full);
    cfl_cuda_destroy(ctx_res);
    cfl_destroy(w_full);
    cfl_destroy(w_res);
    return pass ? 0 : 1;
}

static int mode_evolve(int N, int steps, int target_steps, unsigned int seed, int max_orgs_arg,
                       bool swimmer_start, bool enable_budding, bool enable_mitosis,
                       bool enable_toxin, bool enable_shocks, bool enable_hydro,
                       bool enable_fin, bool enable_tentacle, bool hd2x,
                       const char *ckpt_dir, const char *resume_dir, int ckpt_interval_sec,
                       int snap_every,
                       const char *tl_prefix, int tl_stride, int tl_res,
                       const char *save_out) {
    const char *done_dir = ckpt_dir ? ckpt_dir : resume_dir;
    if (done_dir && cfl_ckpt_is_done(done_dir)) {
        printf("[cfl_cuda] DONE marker already present in %s; exiting 0 cleanly.\n", done_dir);
        return 0;
    }

    cfl_ckpt_install_signals();

    if (resume_dir) {
        recover_alife_dir(resume_dir);
    }
    if (tl_prefix) {
        char tl_dir[512];
        const char *slash = strrchr(tl_prefix, '/');
        if (slash && slash != tl_prefix) {
            size_t len = (size_t)(slash - tl_prefix);
            if (len >= sizeof(tl_dir)) len = sizeof(tl_dir) - 1;
            memcpy(tl_dir, tl_prefix, len);
            tl_dir[len] = '\0';
            if (!resume_dir || strcmp(tl_dir, resume_dir) != 0) {
                recover_alife_dir(tl_dir);
            }
        }
    }

    CflWorld *w = NULL;
    char used_ckpt[512];
    if (resume_dir) {
        w = cfl_ckpt_load_best(resume_dir, used_ckpt, sizeof(used_ckpt));
        if (w) {
            N = w->p.N;
            w->p.enable_mutation = true;
            w->p.enable_recomb = true;
            printf("[cfl_cuda] Resumed from verified checkpoint %s (t=%d, N=%d, alive=%d)\n",
                   used_ckpt, w->step_count, N, cfl_alive_count(w));
        }
    }

    if (!w) {
        CflParams p = cfl_default_params(N, seed);
        if (max_orgs_arg > 0) p.max_orgs = max_orgs_arg;
        else if (N >= 512 && CFL_MAX_ORGS >= 512) p.max_orgs = 512;
        if (p.max_orgs > CFL_MAX_ORGS) p.max_orgs = CFL_MAX_ORGS;
        p.enable_mutation = true;
        p.enable_recomb = true;
        p.enable_budding = enable_budding;
        p.enable_pde_mitosis = enable_mitosis;
        p.enable_toxin = enable_toxin;
        p.enable_shocks = enable_shocks;
        p.enable_hydro_shape = enable_hydro;
        p.enable_fin = enable_fin;
        p.enable_tentacle = enable_tentacle;
        if (hd2x) cfl_apply_hd_scale(&p, 2.0f);
        float hs = (p.hd_scale > 0.5f) ? p.hd_scale : 1.0f;

        w = cfl_create(&p);
        CflGenome g0 = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_proto_cell();
        int n_init = (N >= 512) ? 32 : 12;
        uint32_t srng = seed ^ 0x517CC1B7u;
        for (int k = 0; k < n_init; k++) {
            int wm = (k * w->n_wisps) / n_init;
            float r_seed = w->wisp_cradle[wm] ? (16.0f * hs) : w->p.wisp_orbit_r;
            float ring_ang = w->wisp_psi[wm] + 0.15f * ((k & 1) ? 1.0f : -1.0f);
            float wx = w->wisp_x0[wm] + r_seed * cosf(ring_ang);
            float wy = w->wisp_y0[wm] + r_seed * sinf(ring_ang);
            srng = srng * 1664525u + 1013904223u;
            float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
            cfl_seed_adult(w, &g0, wx, wy, ang, 75.0f * hs * hs);
        }
        cfl_reset_ledger(w);
        printf("[cfl_cuda] Fresh v3.1 evolution: %dx%d (T=%d, hd=%.1fx), seed=%u, max_orgs=%d, founder=%s, fin=%d, tent=%d\n",
               N, N, CFL_TILE_SIZE, hs, seed, p.max_orgs, swimmer_start ? "SWIMMER(C=2)" : "CELL(C=1)",
               p.enable_fin ? 1 : 0, p.enable_tentacle ? 1 : 0);
    }

    int effective_target = (target_steps > 0) ? target_steps : (w->step_count + steps);
    if (w->step_count >= effective_target) {
        if (ckpt_dir) cfl_ckpt_write_done(ckpt_dir, w->step_count);
        cfl_destroy(w);
        return 0;
    }

    int cerr = 0;
    CflCudaCtx *ctx = cfl_cuda_create(w, &cerr);
    if (!ctx) {
        fprintf(stderr, "[cfl_cuda] Failed to initialize CUDA context (err=%d)\n", cerr);
        cfl_destroy(w);
        return 2;
    }

    CflDualCkpt dc;
    if (ckpt_dir) cfl_ckpt_dual_init(&dc, ckpt_dir);

    CflRecorder *tl_rec = NULL;
    char tl_alife[512], tl_json[512];
    if (tl_prefix) {
        snprintf(tl_alife, sizeof(tl_alife), "%s.alife", tl_prefix);
        snprintf(tl_json,  sizeof(tl_json),  "%s.json",  tl_prefix);
        tl_rec = cfl_rec_open(tl_alife, tl_json, "CFL-v3-CUDA", N, tl_res, tl_stride, w->p.dt);
        if (tl_rec) cfl_rec_capture(tl_rec, w);
    }

    const int batch_sz = (w->p.bookkeep_interval > 0) ? w->p.bookkeep_interval : 20;
    const int log_every = 2000;
    double last_ckpt_t = cuda_now_sec();
    double t0 = last_ckpt_t;
    int next_tl = (tl_stride > 0) ? ((w->step_count / tl_stride + 1) * tl_stride) : effective_target;
    int next_log = (w->step_count / log_every + 1) * log_every;
    int next_snap = (snap_every > 0) ? ((w->step_count / snap_every + 1) * snap_every) : 0;
    bool preempted = false;

    while (w->step_count < effective_target) {
        if (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending()) {
            preempted = true;
            break;
        }
        int rem = effective_target - w->step_count;
        int chunk = (rem < batch_sz) ? rem : batch_sz;
        if (tl_rec && tl_stride > 0 && w->step_count + chunk > next_tl) {
            chunk = next_tl - w->step_count;
            if (chunk < 1) chunk = 1;
        }
        if (snap_every > 0 && w->step_count + chunk > next_snap) {
            int sc = next_snap - w->step_count;
            if (sc < 1) sc = 1;
            if (sc < chunk) chunk = sc;
        }
        if (cfl_cuda_gpu_step_batch(ctx, w, chunk) != 0) {
            fprintf(stderr, "[cfl_cuda] GPU batch error at step %d\n", w->step_count);
            break;
        }

        bool need_sync = (tl_rec && tl_stride > 0 && w->step_count >= next_tl) ||
                         (snap_every > 0 && w->step_count >= next_snap) ||
                         (w->step_count >= next_log) ||
                         (w->step_count >= effective_target) ||
                         (ckpt_dir && ckpt_interval_sec > 0 && (cuda_now_sec() - last_ckpt_t) >= (double)ckpt_interval_sec) ||
                         cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending();

        if (need_sync) {
            if (cfl_cuda_download_world(ctx, w) != 0) break;

            if (tl_rec && tl_stride > 0 && (w->step_count >= next_tl || w->step_count >= effective_target)) {
                cfl_rec_capture(tl_rec, w);
                next_tl = (w->step_count / tl_stride + 1) * tl_stride;
            }
            if (w->step_count >= next_log || w->step_count >= effective_target) {
                printf("  t=%6d | alive=%3d | births=%5d (mit=%4d kills=%4d) | rel|dE|=%.2e\n",
                       w->step_count, cfl_alive_count(w), w->total_births, w->total_mitosis,
                       w->total_kills, cfl_ledger_rel_err(w));
                fflush(stdout);
                next_log = (w->step_count / log_every + 1) * log_every;
            }
            if (snap_every > 0 && w->step_count >= next_snap) {
                char snap_path[512];
                if (ckpt_dir) {
                    snprintf(snap_path, sizeof(snap_path), "%s/snap_t%d.cfl", ckpt_dir, w->step_count);
                } else {
                    snprintf(snap_path, sizeof(snap_path), "snap_t%d.cfl", w->step_count);
                }
                if (cfl_ckpt_save_verified(w, snap_path)) {
                    printf("  [SNAP] Milestone verified save -> %s (t=%d)\n", snap_path, w->step_count);
                    fflush(stdout);
                } else {
                    fprintf(stderr, "  [SNAP] WARNING: failed to save milestone %s\n", snap_path);
                }
                next_snap = (w->step_count / snap_every + 1) * snap_every;
            }
            if (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending()) {
                preempted = true;
                break;
            }
            if (ckpt_dir && ckpt_interval_sec > 0 && (cuda_now_sec() - last_ckpt_t) >= (double)ckpt_interval_sec) {
                char saved[512];
                if (cfl_ckpt_dual_save(&dc, w, saved, sizeof(saved))) {
                    printf("  [CKPT] Periodic verified save -> %s (t=%d)\n", saved, w->step_count);
                    fflush(stdout);
                }
                last_ckpt_t = cuda_now_sec();
            }
        }
    }

    if (cfl_cuda_download_world(ctx, w) != 0) {
        fprintf(stderr, "[cfl_cuda] Final download_world warning\n");
    }

    if (ckpt_dir) {
        char saved[512];
        if (cfl_ckpt_dual_save(&dc, w, saved, sizeof(saved))) {
            printf("  [CKPT] Saved verified checkpoint -> %s (t=%d, preempted=%d)\n",
                   saved, w->step_count, preempted ? 1 : 0);
        }
        if (!preempted && w->step_count >= effective_target) {
            cfl_ckpt_write_done(ckpt_dir, w->step_count);
            printf("  [DONE] Reached target_steps=%d -> wrote DONE marker\n", effective_target);
        }
    }
    if (save_out) cfl_save(w, save_out);
    if (tl_rec) cfl_rec_close(tl_rec);
    if (preempted) cfl_ckpt_clear_signals();

    printf("  Elapsed: %.1fs (t=%d)\n", cuda_now_sec() - t0, w->step_count);
    cfl_cuda_destroy(ctx);
    cfl_destroy(w);
    return 0;
}

int main(int argc, char **argv) {
    const char *mode = "evolve";
    int N = 256;
    int steps = 10000;
    int target_steps = 0;
    unsigned int seed = 19001u;
    int max_orgs = 0;
    bool swimmer_start = false;
    bool enable_budding = false;
    bool enable_mitosis = true;
    bool enable_toxin = true;
    bool enable_shocks = true;
    bool enable_hydro = true;
    bool enable_fin = true;
    bool enable_tentacle = true;
    bool hd2x = (CFL_TILE_SIZE >= 128);
    const char *ckpt_dir = NULL;
    const char *resume_dir = NULL;
    int ckpt_interval_sec = 180;
    int snap_every = 0;
    const char *tl_prefix = NULL;
    int tl_stride = 400;
    int tl_res = 256;
    const char *save_out = NULL;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target-steps") && i + 1 < argc) target_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--max-orgs") && i + 1 < argc) max_orgs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--swimmer")) swimmer_start = true;
        else if (!strcmp(argv[i], "--denovo")) swimmer_start = false;
        else if (!strcmp(argv[i], "--pure-mitosis")) { enable_mitosis = true; enable_budding = false; }
        else if (!strcmp(argv[i], "--budding")) enable_budding = true;
        else if (!strcmp(argv[i], "--no-toxin")) enable_toxin = false;
        else if (!strcmp(argv[i], "--no-shocks")) enable_shocks = false;
        else if (!strcmp(argv[i], "--no-hydro")) enable_hydro = false;
        else if (!strcmp(argv[i], "--no-fin")) enable_fin = false;
        else if (!strcmp(argv[i], "--no-tentacle")) enable_tentacle = false;
        else if (!strcmp(argv[i], "--hd2x")) hd2x = true;
        else if (!strcmp(argv[i], "--hd1x")) hd2x = false;
        else if (!strcmp(argv[i], "--ckpt-dir") && i + 1 < argc) ckpt_dir = argv[++i];
        else if (!strcmp(argv[i], "--resume-dir") && i + 1 < argc) resume_dir = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-interval-sec") && i + 1 < argc) ckpt_interval_sec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--snap-every") && i + 1 < argc) snap_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tl-out") && i + 1 < argc) tl_prefix = argv[++i];
        else if (!strcmp(argv[i], "--tl-stride") && i + 1 < argc) tl_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frame-stride") && i + 1 < argc) tl_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tl-res") && i + 1 < argc) tl_res = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rec-N") && i + 1 < argc) tl_res = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save_out = argv[++i];
    }

    if (!strcmp(mode, "parity")) {
        int p_steps = (steps == 10000) ? 50 : steps;
        return mode_parity(N, p_steps, seed, swimmer_start);
    } else if (!strcmp(mode, "resume_test")) {
        int r_steps = (steps == 10000) ? 400 : steps;
        return mode_resume_test(N, r_steps, seed, swimmer_start);
    } else if (!strcmp(mode, "evolve")) {
        return mode_evolve(N, steps, target_steps, seed, max_orgs,
                           swimmer_start, enable_budding, enable_mitosis,
                           enable_toxin, enable_shocks, enable_hydro,
                           enable_fin, enable_tentacle, hd2x,
                           ckpt_dir, resume_dir, ckpt_interval_sec, snap_every,
                           tl_prefix, tl_stride, tl_res, save_out);
    }
    fprintf(stderr, "Usage: %s --mode evolve|parity|resume_test ...\n", argv[0]);
    return 1;
}

#endif /* !CFL_CUDA_NO_MAIN || CFL_CUDA_MAIN */
