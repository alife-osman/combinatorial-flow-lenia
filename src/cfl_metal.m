#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "cfl_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// =========================================================================
// Shared CPU/Metal Structs (Strictly scalar 4-byte fields for ABI match!)
// =========================================================================
typedef struct {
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
    float    hd_scale;
    float    rep_scale_mult;
    float    theta_A_mult;
    uint32_t smooth_steric_field;
    float    k_col;
    float    col_a_thresh;
    float    col_max_frac;
    float    mitosis_asym_eps;
    uint32_t step_count;
    uint32_t enable_pde_mitosis;
    uint32_t T_mat;
    float    u_bg_scale;
    uint32_t enable_hydro_shape;
    float    kappa_yaw;
    float    k_form;
    uint32_t enable_fin;
    uint32_t enable_tentacle;
    float    kappa_tent_ext;
} CflMetalCfg;

typedef struct {
    int32_t type;
    float R_rel;
    int32_t n_rings;
    float ring_r0, ring_r1, ring_r2;
    float ring_w0, ring_w1, ring_w2;
    float ring_b0, ring_b1, ring_b2;
    float mu;
    float sigma;
    float h;
} CflMetalKernelSpec;

typedef struct {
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

    CflMetalKernelSpec k_self[CFL_MAX_CH];
    CflMetalKernelSpec k_fc[CFL_MAX_CH];
    CflMetalKernelSpec k_tc[CFL_MAX_CH];

    float h_from_prop[CFL_MAX_CH];
    float h_bilat[CFL_MAX_CH];
    float asym_a1[CFL_MAX_CH];
    float asym_a2[CFL_MAX_CH];
    float dev_mass_thresh[CFL_MAX_CH];
    float fracs[CFL_MAX_CH];
    float init_angle[CFL_MAX_CH];
    float init_radius[CFL_MAX_CH];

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
    uint32_t has_shell;
    uint32_t min_x, max_x, min_y, max_y;

    int32_t recenter_dx, recenter_dy;
    float m_tot_post;
    float tot_cx, tot_sx, tot_cy, tot_sy;
    float cor_cx, cor_sx, cor_cy, cor_sy, m_cor_post;
    float prp_cx, prp_sx, prp_cy, prp_sy, m_prp_post;
    float eye_cx, eye_sx, eye_cy, eye_sy, m_eye_post;

    float dH_org;
    float dS_org;
    float dRoundoff_org;

    uint32_t has_col_pre;
    uint32_t org_id;
    float    m_gang_tot;
    uint32_t has_m2_phi;
    float    m2_phi;
    int32_t  age;
    int32_t  bud_cooldown;
    float    last_swim_fwd;
    float    ell_yaw;
    float    form_ex;
    float    mu_hydro;
    float    fin_eff;
    float    nn_out6;
    float    m_tent_tot;
    float    grapple_dx;
    float    grapple_dy;
    float    anchor_damp;
} CflMetalOrgMeta;

typedef struct {
    uint32_t slot;
    uint32_t src_ch;
    uint32_t dst_ch;
    uint32_t ker_kind;
    float mu;
    float inv2s2;
    float h;
} CflMetalConvItem;

typedef struct {
    uint32_t slot;
    uint32_t ch;
    uint32_t kind;
    float a1;
    float a2;
    float hx;
    float hy;
    float R_base;
    CflMetalKernelSpec ks;
} CflMetalKerBuildItem;

typedef struct {
    uint32_t slot;
    uint32_t ch;
} CflMetalSlotCh;

typedef struct {
    uint32_t nb_slot;
    uint32_t is_kin;
    uint32_t is_biting;
} CflMetalNbr;

// =========================================================================
// Helpers
// =========================================================================
static inline float clampf_m(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float wrap_pos_m(float x, float N) {
    float r = fmodf(x, N);
    return r < 0.0f ? (r + N) : r;
}

static inline float torus_delta_m(float a, float b, float N) {
    float d = a - b;
    if (d >  0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

static void compute_target_fractions_m(const CflGenome *g, float fracs[CFL_MAX_CH]) {
    float sum_gland = 0.0f;
    for (int c = 1; c < g->n_ch; c++) {
        if (g->organs[c].type == ORG_GLAND) sum_gland += g->organs[c].target_frac;
    }
    float g_scale = (sum_gland > 0.45f && sum_gland > 1e-6f) ? (0.45f / sum_gland) : 1.0f;

    float sum_org = 0.0f;
    for (int c = 1; c < g->n_ch; c++) {
        float tf = g->organs[c].target_frac * ((g->organs[c].type == ORG_GLAND) ? g_scale : 1.0f);
        fracs[c] = tf;
        sum_org += tf;
    }
    float cap = 0.72f;
    float scale = (sum_org > cap && sum_org > 1e-6f) ? (cap / sum_org) : 1.0f;
    float used = 0.0f;
    for (int c = 1; c < g->n_ch; c++) {
        fracs[c] *= scale;
        used += fracs[c];
    }
    fracs[0] = 1.0f - used;
}

static CflMetalKernelSpec pack_kspec(const KernelSpec *k) {
    CflMetalKernelSpec mk;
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

static void interleave_cplx(const float *re, const float *im, float *dst, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        dst[2 * i]     = re[i];
        dst[2 * i + 1] = im[i];
    }
}

// Embedded fallback kernel source if src/cfl_kernels.metal is not at relative path
static NSString *cfl_embedded_kernel_source(void) {
    return [@[
        @"#include <metal_stdlib>\nusing namespace metal;\n\n#ifndef CFL_MAX_CH\n#define CFL_MAX_CH 12\n#endif\n#define CFL_PI 3.14159265358979323846f\n\nstruct CflMetalCfg {\n    uint T;\n    uint log2T;\n    uint ttot;\n    uint maskT;\n    uint world_N;\n    uint maskN;\n    uint n_slots;\n    uint n_active;\n\n    float dt;\n    float s_reint;\n    float max_disp;\n    float max_local_mass;\n    float mu_move;\n    float c_pas;\n    float kappa_sh;\n    float beta_seg;\n    float kappa_turn;\n    float max_rot_disp;\n    float heading_min_dipole;\n    float shell_drag_mult;\n    float c_visc_reef;\n    float B_crit;\n    float kappa_wall;\n    float gamma_diff;\n    float diff_heat_tax;\n    float delta_kin;\n    uint T_diff;\n    uint disable_steric;\n    uint enable_reef;\n    float hd_scale;\n    float rep_scale_mult;\n    float theta_A_mult;\n    uint smooth_steric_field;\n    float k_col;\n    float col_a_thresh;\n    float col_max_frac;\n    float mitosis_asym_eps;\n    uint step_count;\n    uint enable_pde_mitosis;\n    uint T_mat;\n    float u_bg_scale;\n    uint enable_hydro_shape;\n    float kappa_yaw;\n    float k_form;\n    uint enable_fin;\n    uint enable_tentacle;\n    float kappa_tent_ext;\n};\n\nstruct CflMetalKernelSpec {\n    int type;\n    float R_rel;\n    int n_rings;\n    float ring_r0, ring_r1, ring_r2;\n    float ring_w0, ring_w1, ring_w2;\n    float ring_b0, ring_b1, ring_b2;\n    float mu;\n    float sigma;\n    float h;\n};\n\nstruct CflMetalOrgMeta {\n    uint alive;\n    uint n_ch;\n    int ox, oy;\n    float R;\n    float flow_scale;\n    float rep_scale;\n    float theta_A;\n    float n_steric;\n    float kin_tag0, kin_tag1;\n\n    uint organ_expressed[CFL_MAX_CH];\n    int  organ_age[CFL_MAX_CH];\n    uint organ_type[CFL_MAX_CH];\n    int  gland_rx[CFL_MAX_CH];\n\n    CflMetalKernelSpec k_self[CFL_MAX_CH];\n    CflMetalKernelSpec k_fc[CFL_MAX_CH];\n    CflMetalKernelSpec k_tc[CFL_MAX_CH];\n\n    float h_from_prop[CFL_MAX_CH];\n    float h_bilat[CFL_MAX_CH];\n    float asym_a1[CFL_MAX_CH];\n    float asym_a2[CFL_MAX_CH];\n    float d",
        @"ev_mass_thresh[CFL_MAX_CH];\n    float fracs[CFL_MAX_CH];\n    float init_angle[CFL_MAX_CH];\n    float init_radius[CFL_MAX_CH];\n\n    float nn_out0, nn_out1, nn_out2;\n    float embryo_axis_x, embryo_axis_y;\n    float heading_x, heading_y;\n    uint  has_heading;\n    float core_com_tx, core_com_ty;\n\n    uint  kernels_dirty;\n    uint  has_oriented_kernels;\n    float last_kernel_heading_ang;\n\n    uint  has_expressed_prop;\n    uint  has_expressed_pas;\n    uint  has_o_eff_pre;\n    uint  needs_kernel_rebuild;\n    uint  rebuild_oriented;\n    float rebuild_ang;\n\n    float m_loc_tot;\n    float m_pas_tot;\n    float m_prop_tot;\n    float m_shell_tot;\n    float m_pred_gl_tot;\n    float mu_pas;\n    float phi_bulk;\n    float shell_frac;\n    float prop_throttle;\n    float p_prop_max;\n    float d_core_rel_x, d_core_rel_y;\n    float loc_cx, loc_cy;\n    float frot_off_x, frot_off_y;\n    uint  has_rot;\n    float work_keep;\n    uint  dev_active;\n    uint  dev_phase1[CFL_MAX_CH];\n    float dev_rate[CFL_MAX_CH];\n\n    uint  nbr_offset;\n    uint  nbr_count;\n    uint  pred_engulf;\n    uint  is_biting;\n    uint  has_shell;\n    uint  min_x, max_x, min_y, max_y;\n\n    // Post-recenter kinematics outputs (written by GPU Pass B)\n    int   recenter_dx, recenter_dy;\n    float m_tot_post;\n    float tot_cx, tot_sx, tot_cy, tot_sy;\n    float cor_cx, cor_sx, cor_cy, cor_sy, m_cor_post;\n    float prp_cx, prp_sx, prp_cy, prp_sy, m_prp_post;\n    float eye_cx, eye_sx, eye_cy, eye_sy, m_eye_post;\n\n    float dH_org;\n    float dS_org;\n    float dRoundoff_org;\n\n    uint  has_col_pre;\n    uint  org_id;\n    float m_gang_tot;\n    uint  has_m2_phi;\n    float m2_phi;\n    int   age;\n    int   bud_cooldown;\n    float last_swim_fwd;\n    float ell_yaw;\n    float form_ex;\n    float mu_hydro;\n    float fin_eff;\n    float nn_out6;\n    float m_tent_tot;\n    float grapple_dx;\n    float grapple_dy;\n    float anchor_damp;\n};\n\nstruct CflMetalConvItem {\n    uint slot;\n    uint src_ch;\n    uint dst_ch;\n    uint ker_kind; // 0 = self",
        @", 1 = from_core, 2 = to_core\n    float mu;\n    float inv2s2;\n    float h;\n};\n\nstruct CflMetalNbr {\n    uint nb_slot;\n    uint is_kin;\n    uint is_biting;\n};\n\n// =========================================================================\n// Helpers\n// =========================================================================\ninline float2 cmul(float2 a, float2 b) {\n    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);\n}\n\ninline float torus_delta_f(float a, float b, float N) {\n    float d = a - b;\n    if (d >  0.5f * N) d -= N;\n    if (d < -0.5f * N) d += N;\n    return d;\n}\n\ninline float2 neumaier_add(float2 acc, float v) {\n    float t = acc.x + v;\n    if (fabs(acc.x) >= fabs(v)) {\n        acc.y += (acc.x - t) + v;\n    } else {\n        acc.y += (v - t) + acc.x;\n    }\n    acc.x = t;\n    return acc;\n}\n\ninline float2 neumaier_combine(float2 a, float2 b) {\n    a = neumaier_add(a, b.x);\n    a.y += b.y;\n    return a;\n}\n\ninline float eval_kernel_val_m(CflMetalKernelSpec k, float r_px, float R_base) {\n    float Rk = k.R_rel * R_base;\n    if (Rk <= 1e-5f || r_px >= Rk) return 0.0f;\n    float r = r_px / Rk;\n    if (k.type == 0) {\n        float B = (float)k.n_rings;\n        float Br = B * r;\n        int idx = (int)floor(Br);\n        if (idx < 0 || idx >= k.n_rings) return 0.0f;\n        float frac = Br - (float)idx;\n        if (frac <= 1e-6f || frac >= 1.0f - 1e-6f) return 0.0f;\n        float rb = (idx == 0) ? k.ring_b0 : ((idx == 1) ? k.ring_b1 : k.ring_b2);\n        return rb * exp(4.0f - 1.0f / (frac * (1.0f - frac)));\n    } else {\n        float rr[3] = { k.ring_r0, k.ring_r1, k.ring_r2 };\n        float rw[3] = { k.ring_w0, k.ring_w1, k.ring_w2 };\n        float rb[3] = { k.ring_b0, k.ring_b1, k.ring_b2 };\n        float sum = 0.0f;\n        for (int b = 0; b < k.n_rings; b++) {\n            float w = (rw[b] > 1e-4f) ? rw[b] : 1e-4f;\n            float d = (r - rr[b]) / w;\n            sum += rb[b] * exp(-0.5f * d * d);\n        }\n        return sum;\n    }\n}\n\ninline void box_w",
        @"eights_1d_rel_m(int x, float dx, float s, thread int &j0, thread float w[5], thread int &count) {\n    int dc = (int)floor(dx + 0.5f);\n    int r = (int)ceil(s + 0.5f);\n    if (r > 2) r = 2;\n    j0 = x + dc - r;\n    int n = 2 * r + 1;\n    count = n;\n    float frac = dx - (float)dc;\n    float lo = frac - s, hi = frac + s, inv_w = 1.0f / (2.0f * s);\n    float wsum = 0.0f;\n    for (int k = 0; k < n; k++) {\n        float off = (float)(k - r);\n        float ov = min(hi, off + 0.5f) - max(lo, off - 0.5f);\n        w[k] = (ov > 0.0f) ? (ov * inv_w) : 0.0f;\n        wsum += w[k];\n    }\n    if (wsum > 0.0f) {\n        float inv_s = 1.0f / wsum;\n        for (int k = 0; k < n; k++) w[k] *= inv_s;\n    }\n}\n\n// =========================================================================\n// 1. Batched 2D Radix-2 FFT / IFFT Kernels (T = 64 or 128)\n// =========================================================================\n\n// Forward row FFT from real float buffer A[tile_id] -> complex float2 buffer dst[tile_id]\n// Dispatch: grid=(1, T/4, n_items), tg=(T/2, 4, 1)\nkernel void k_fft2d_row_fwd_r2c(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const uint *tile_idx [[buffer(1)]],\n    device const float *buf_real [[buffer(2)]],\n    device float2 *buf_cplx [[buffer(3)]],\n    threadgroup float2 *smem [[threadgroup(0)]],\n    uint3 tid [[thread_position_in_threadgroup]],\n    uint3 gid [[threadgroup_position_in_grid]])\n{\n    const uint T = cfg.T;\n    const uint log2T = cfg.log2T;\n    const uint halfT = T >> 1;\n    const uint tx = tid.x;\n    const uint ty = tid.y;\n    const uint y = gid.y * 4u + ty;\n    const uint item = gid.z;\n    const uint t_idx = tile_idx[item];\n\n    const uint i0 = tx;\n    const uint i1 = tx + halfT;\n    const uint shift = 32u - log2T;\n    const uint r0 = reverse_bits(i0) >> shift;\n    const uint r1 = reverse_bits(i1) >> shift;\n\n    device const float *src_row = buf_real + (t_idx * cfg.ttot + y * T);\n    const uint row_off = ty * T;\n    smem[row_off + r0] = float2(src",
        @"_row[i0], 0.0f);\n    smem[row_off + r1] = float2(src_row[i1], 0.0f);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    for (uint s = 0; s < log2T; s++) {\n        uint hm = 1u << s;\n        uint m = hm << 1;\n        uint j = tx & (hm - 1u);\n        uint k = (tx >> s) * m;\n        uint idx0 = row_off + k + j;\n        uint idx1 = idx0 + hm;\n        float ang = -2.0f * CFL_PI * (float)j / (float)m;\n        float cs = cos(ang);\n        float sn = sin(ang);\n        float2 u = smem[idx0];\n        float2 v = cmul(smem[idx1], float2(cs, sn));\n        smem[idx0] = u + v;\n        smem[idx1] = u - v;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    device float2 *dst_row = buf_cplx + (t_idx * cfg.ttot + y * T);\n    dst_row[i0] = smem[row_off + i0];\n    dst_row[i1] = smem[row_off + i1];\n}\n\n// In-place complex row FFT/IFFT on buf_cplx[tile_idx[item]] (or item if tile_idx is identity)\n// Dispatch: grid=(1, T/4, n_items), tg=(T/2, 4, 1)\nkernel void k_fft2d_row_c2c(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const uint *tile_idx [[buffer(1)]],\n    device float2 *buf_cplx [[buffer(2)]],\n    constant int &dir [[buffer(3)]], // +1 = forward, -1 = inverse\n    threadgroup float2 *smem [[threadgroup(0)]],\n    uint3 tid [[thread_position_in_threadgroup]],\n    uint3 gid [[threadgroup_position_in_grid]])\n{\n    const uint T = cfg.T;\n    const uint log2T = cfg.log2T;\n    const uint halfT = T >> 1;\n    const uint tx = tid.x;\n    const uint ty = tid.y;\n    const uint y = gid.y * 4u + ty;\n    const uint item = gid.z;\n    const uint t_idx = tile_idx[item];\n\n    const uint i0 = tx;\n    const uint i1 = tx + halfT;\n    const uint shift = 32u - log2T;\n    const uint r0 = reverse_bits(i0) >> shift;\n    const uint r1 = reverse_bits(i1) >> shift;\n\n    device float2 *row = buf_cplx + (t_idx * cfg.ttot + y * T);\n    const uint row_off = ty * T;\n    smem[row_off + r0] = row[i0];\n    smem[row_off + r1] = row[i1];\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n  ",
        @"  float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;\n    for (uint s = 0; s < log2T; s++) {\n        uint hm = 1u << s;\n        uint m = hm << 1;\n        uint j = tx & (hm - 1u);\n        uint k = (tx >> s) * m;\n        uint idx0 = row_off + k + j;\n        uint idx1 = idx0 + hm;\n        float ang = sign_ang * (float)j / (float)m;\n        float cs = cos(ang);\n        float sn = sin(ang);\n        float2 u = smem[idx0];\n        float2 v = cmul(smem[idx1], float2(cs, sn));\n        smem[idx0] = u + v;\n        smem[idx1] = u - v;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    row[i0] = smem[row_off + i0];\n    row[i1] = smem[row_off + i1];\n}\n\n// In-place complex column FFT/IFFT on buf_cplx[tile_idx[item]] (8 columns coalesced per threadgroup!)\n// Dispatch: grid=(T/8, 1, n_items), tg=(8, T/2, 1)\nkernel void k_fft2d_col_c2c(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const uint *tile_idx [[buffer(1)]],\n    device float2 *buf_cplx [[buffer(2)]],\n    constant int &dir [[buffer(3)]],\n    threadgroup float2 *smem [[threadgroup(0)]],\n    uint3 tid [[thread_position_in_threadgroup]],\n    uint3 gid [[threadgroup_position_in_grid]])\n{\n    const uint T = cfg.T;\n    const uint log2T = cfg.log2T;\n    const uint halfT = T >> 1;\n    const uint bx = tid.x;\n    const uint by = tid.y;\n    const uint col = gid.x * 8u + bx;\n    const uint item = gid.z;\n    const uint t_idx = tile_idx[item];\n\n    const uint i0 = by;\n    const uint i1 = by + halfT;\n    const uint shift = 32u - log2T;\n    const uint r0 = reverse_bits(i0) >> shift;\n    const uint r1 = reverse_bits(i1) >> shift;\n\n    device float2 *tile = buf_cplx + t_idx * cfg.ttot;\n    smem[r0 * 9u + bx] = tile[i0 * T + col];\n    smem[r1 * 9u + bx] = tile[i1 * T + col];\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;\n    for (uint s = 0; s < log2T; s++) {\n        uint hm = 1u << s;\n        uint m = hm << 1;\n        uint j = by & (hm",
        @" - 1u);\n        uint k = (by >> s) * m;\n        uint idx0 = k + j;\n        uint idx1 = idx0 + hm;\n        float ang = sign_ang * (float)j / (float)m;\n        float cs = cos(ang);\n        float sn = sin(ang);\n        float2 u = smem[idx0 * 9u + bx];\n        float2 v = cmul(smem[idx1 * 9u + bx], float2(cs, sn));\n        smem[idx0 * 9u + bx] = u + v;\n        smem[idx1 * 9u + bx] = u - v;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    tile[i0 * T + col] = smem[i0 * 9u + bx];\n    tile[i1 * T + col] = smem[i1 * 9u + bx];\n}\n\n// Fused inverse column FFT + Gaussian growth directly into buf_U (for ker_kind 0 or 1)!\n// Dispatch: grid=(T/8, 1, n_items), tg=(8, T/2, 1)\nkernel void k_fft2d_col_inv_grow_U(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalConvItem *items [[buffer(1)]],\n    device const float2 *buf_tmp [[buffer(2)]],\n    device float *buf_U [[buffer(3)]],\n    threadgroup float2 *smem [[threadgroup(0)]],\n    uint3 tid [[thread_position_in_threadgroup]],\n    uint3 gid [[threadgroup_position_in_grid]])\n{\n    const uint T = cfg.T;\n    const uint log2T = cfg.log2T;\n    const uint halfT = T >> 1;\n    const uint bx = tid.x;\n    const uint by = tid.y;\n    const uint col = gid.x * 8u + bx;\n    const uint item_idx = gid.z;\n    const CflMetalConvItem it = items[item_idx];\n\n    const uint i0 = by;\n    const uint i1 = by + halfT;\n    const uint shift = 32u - log2T;\n    const uint r0 = reverse_bits(i0) >> shift;\n    const uint r1 = reverse_bits(i1) >> shift;\n\n    device const float2 *tile = buf_tmp + item_idx * cfg.ttot;\n    smem[r0 * 9u + bx] = tile[i0 * T + col];\n    smem[r1 * 9u + bx] = tile[i1 * T + col];\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    for (uint s = 0; s < log2T; s++) {\n        uint hm = 1u << s;\n        uint m = hm << 1;\n        uint j = by & (hm - 1u);\n        uint k = (by >> s) * m;\n        uint idx0 = k + j;\n        uint idx1 = idx0 + hm;\n        float ang = 2.0f * CFL_PI * (float)j / (float)m;\n        f",
        @"loat cs = cos(ang);\n        float sn = sin(ang);\n        float2 u = smem[idx0 * 9u + bx];\n        float2 v = cmul(smem[idx1 * 9u + bx], float2(cs, sn));\n        smem[idx0 * 9u + bx] = u + v;\n        smem[idx1 * 9u + bx] = u - v;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    const float inv_ttot = 1.0f / (float)cfg.ttot;\n    float d0 = smem[i0 * 9u + bx].x * inv_ttot - it.mu;\n    float d1 = smem[i1 * 9u + bx].x * inv_ttot - it.mu;\n    float g0 = it.h * (2.0f * exp(-d0 * d0 * it.inv2s2) - 1.0f);\n    float g1 = it.h * (2.0f * exp(-d1 * d1 * it.inv2s2) - 1.0f);\n\n    device float *u_tile = buf_U + (it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot;\n    u_tile[i0 * T + col] += g0;\n    u_tile[i1 * T + col] += g1;\n}\n\n// =========================================================================\n// 2. Step A1: Dust Cutoff, Mass Partition, Kernel Rebuild Check\n// =========================================================================\nkernel void k_zero_occ(\n    device uint *buf_occ [[buffer(0)]],\n    uint gid [[thread_position_in_grid]])\n{\n    buf_occ[gid] = 0u;\n}\n\n// 1 threadgroup (256 threads) per slot!\nkernel void k_stepA_dust_and_mass(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device float *buf_A [[buffer(2)]],\n    device float *buf_M_loc [[buffer(3)]],\n    device float *buf_M_own [[buffer(4)]],\n    device float *buf_M_sh [[buffer(5)]],\n    device float *buf_M_gang [[buffer(6)]],\n    device atomic_uint *buf_occ [[buffer(7)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_loc[256];\n    threadgroup float2 s_pas[256];\n    threadgroup float2 s_prp[256];\n    threadgroup float2 s_shl[256];\n    threadgroup float2 s_prd[256];\n    threadgroup float2 s_rf[256];\n    threadgroup float2 s_dS[256];\n    threadgroup float2 s_cor[256];\n    threadgroup float2 s_gang[256];\n    threadgroup float2 s_fi",
        @"n[256];\n    threadgroup float2 s_tent[256];\n    threadgroup uint s_minx[256], s_maxx[256], s_miny[256], s_maxy[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;\n\n    float2 acc_loc = float2(0.0f);\n    float2 acc_pas = float2(0.0f);\n    float2 acc_prp = float2(0.0f);\n    float2 acc_shl = float2(0.0f);\n    float2 acc_prd = float2(0.0f);\n    float2 acc_rf  = float2(0.0f);\n    float2 acc_dS  = float2(0.0f);\n    float2 acc_cor = float2(0.0f);\n    float2 acc_gang = float2(0.0f);\n    float2 acc_fin  = float2(0.0f);\n    float2 acc_tent = float2(0.0f);\n    uint lminx = T, lmaxx = 0u, lminy = T, lmaxy = 0u;\n\n    bool any_sh_ch = false;\n    bool any_rf_ch = false;\n    bool any_soft_ch = false;\n    bool any_fin_ch = false;\n    bool any_sens_ch = false;\n    for (uint c = 1u; c < n_ch; c++) {\n        if (!m.organ_expressed[c]) continue;\n        if (m.organ_type[c] == 2u) any_sh_ch = true;\n        if (m.organ_type[c] == 4u && m.gland_rx[c] == 5) any_rf_ch = true;\n        if (m.organ_type[c] == 5u || m.organ_type[c] == 6u || m.organ_type[c] == 7u || m.organ_type[c] == 8u) any_soft_ch = true;\n        if (m.organ_type[c] == 7u) any_fin_ch = true;\n        if (m.organ_type[c] == 3u || m.organ_type[c] == 5u) any_sens_ch = true;\n    }\n\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float ml = 0.0f;\n        float mp = 0.0f;\n        float msh = 0.0f;\n        float msoft_disc = 0.0f;\n        for (uint c = 0u; c < n_ch; c++) {\n            if (!m.organ_expressed[c]) continue;\n            device float *ac = buf_A + (slot * CFL_MAX_CH + c) * ttot;\n            float a = ac[idx];\n            if (a <= 1e-8f) {\n                if (a > 0.0f) {\n                    acc_dS = neumaier_add(acc_dS, a);\n                    ac[idx] = 0.0f;\n                }\n                continue;\n            }\n            uint tp = m.organ_type[c];\n            if (tp == 0u || tp == 1u) {\n                ml += a;\n       ",
        @"         if (tp == 0u) acc_cor = neumaier_add(acc_cor, a);\n                else          acc_prp = neumaier_add(acc_prp, a);\n            } else {\n                mp += a;\n                if (tp == 2u) { msh += a; acc_shl = neumaier_add(acc_shl, a); }\n                else if (tp == 5u) { msoft_disc += 0.85f * a; acc_gang = neumaier_add(acc_gang, a); }\n                else if (tp == 6u) { msoft_disc += 0.65f * a; }\n                else if (tp == 7u) { msoft_disc += 0.65f * a; acc_fin = neumaier_add(acc_fin, a); }\n                else if (tp == 8u) { msoft_disc += 0.65f * a; acc_tent = neumaier_add(acc_tent, a); }\n                else if (tp == 4u && m.gland_rx[c] == 4) acc_prd = neumaier_add(acc_prd, a);\n                else if (tp == 4u && m.gland_rx[c] == 5) acc_rf  = neumaier_add(acc_rf, a);\n            }\n        }\n        float m_own_px = ml + mp;\n        buf_M_loc[slot * ttot + idx] = ml;\n        buf_M_own[slot * ttot + idx] = m_own_px;\n        if (any_sh_ch) buf_M_sh[slot * ttot + idx] = msh;\n        if (any_soft_ch) buf_M_gang[slot * ttot + idx] = msoft_disc;\n        if (m_own_px > 0.0f) {\n            uint x = idx % T, y = idx / T;\n            lminx = min(lminx, x); lmaxx = max(lmaxx, x);\n            lminy = min(lminy, y); lmaxy = max(lmaxy, y);\n            uint wx = (uint)(m.ox + (int)x) & cfg.maskN;\n            uint wy = (uint)(m.oy + (int)y) & cfg.maskN;\n            atomic_fetch_add_explicit(&buf_occ[wy * cfg.world_N + wx], 1u, memory_order_relaxed);\n        }\n        acc_loc = neumaier_add(acc_loc, ml);\n        acc_pas = neumaier_add(acc_pas, mp);\n    }\n\n    s_loc[tid] = acc_loc;\n    s_pas[tid] = acc_pas;\n    s_prp[tid] = acc_prp;\n    s_shl[tid] = acc_shl;\n    s_prd[tid] = acc_prd;\n    s_rf[tid]  = acc_rf;\n    s_dS[tid]  = acc_dS;\n    s_cor[tid] = acc_cor;\n    s_gang[tid] = acc_gang;\n    s_fin[tid]  = acc_fin;\n    s_tent[tid] = acc_tent;\n    s_minx[tid] = lminx; s_maxx[tid] = lmaxx;\n    s_miny[tid] = lminy; s_maxy[tid] = lmaxy;\n    threadgroup_barrier(mem_f",
        @"lags::mem_threadgroup);\n\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_loc[tid] = neumaier_combine(s_loc[tid], s_loc[tid + s]);\n            s_pas[tid] = neumaier_combine(s_pas[tid], s_pas[tid + s]);\n            s_prp[tid] = neumaier_combine(s_prp[tid], s_prp[tid + s]);\n            s_shl[tid] = neumaier_combine(s_shl[tid], s_shl[tid + s]);\n            s_prd[tid] = neumaier_combine(s_prd[tid], s_prd[tid + s]);\n            s_rf[tid]  = neumaier_combine(s_rf[tid],  s_rf[tid + s]);\n            s_dS[tid]  = neumaier_combine(s_dS[tid],  s_dS[tid + s]);\n            s_cor[tid] = neumaier_combine(s_cor[tid], s_cor[tid + s]);\n            s_gang[tid] = neumaier_combine(s_gang[tid], s_gang[tid + s]);\n            s_fin[tid]  = neumaier_combine(s_fin[tid],  s_fin[tid + s]);\n            s_tent[tid] = neumaier_combine(s_tent[tid], s_tent[tid + s]);\n            s_minx[tid] = min(s_minx[tid], s_minx[tid + s]);\n            s_maxx[tid] = max(s_maxx[tid], s_maxx[tid + s]);\n            s_miny[tid] = min(s_miny[tid], s_miny[tid + s]);\n            s_maxy[tid] = max(s_maxy[tid], s_maxy[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    if (tid == 0) {\n        m.has_shell = (any_sh_ch ? 1u : 0u) | (any_rf_ch ? 2u : 0u) | (any_soft_ch ? 4u : 0u)\n                    | (any_fin_ch ? 8u : 0u) | (any_sens_ch ? 16u : 0u);\n        m.min_x = s_minx[0]; m.max_x = s_maxx[0];\n        m.min_y = s_miny[0]; m.max_y = s_maxy[0];\n        float m_loc_tot = s_loc[0].x + s_loc[0].y;\n        float m_pas_tot = s_pas[0].x + s_pas[0].y;\n        float m_prop_tot = s_prp[0].x + s_prp[0].y;\n        float m_shell_tot = s_shl[0].x + s_shl[0].y;\n        float m_pred_gl_tot = s_prd[0].x + s_prd[0].y;\n        float m_reef_gl_tot = s_rf[0].x + s_rf[0].y;\n        float m_core_tot = s_cor[0].x + s_cor[0].y;\n        float m_gang_tot = s_gang[0].x + s_gang[0].y;\n        float m_fin_tot  = s_fin[0].x  + s_fin[0].y;\n        float m_tent_tot = s_tent[0]",
        @".x + s_tent[0].y;\n        float dS_val = s_dS[0].x + s_dS[0].y;\n\n        m.m_loc_tot = m_loc_tot;\n        m.m_pas_tot = m_pas_tot;\n        m.m_prop_tot = m_prop_tot;\n        m.m_shell_tot = m_shell_tot;\n        m.m_pred_gl_tot = m_pred_gl_tot;\n        m.m_gang_tot = m_gang_tot;\n        m.m_tent_tot = m_tent_tot;\n        m.has_m2_phi = 0u;\n        m.m2_phi = 0.0f;\n        m.dS_org += dS_val;\n\n        float u_bite_drag = clamp(0.50f + 0.50f * m.nn_out2, 0.0f, 1.0f);\n        float sh_mult = max(cfg.shell_drag_mult, 1.0f);\n        float fin_drag_w = (cfg.enable_fin != 0u) ? 0.12f : 1.0f;\n        float u_tent_c = (cfg.enable_tentacle != 0u) ? clamp(m.nn_out6, -1.0f, 1.0f) : 0.0f;\n        float tent_drag_w = (cfg.enable_tentacle != 0u)\n            ? ((u_tent_c >= 0.0f) ? (0.85f + 1.35f * u_tent_c) : (0.85f + 0.55f * u_tent_c)) : 1.0f;\n        float m_pas_drag = (m_pas_tot - m_shell_tot - m_fin_tot - m_tent_tot)\n                         + sh_mult * m_shell_tot + fin_drag_w * m_fin_tot + tent_drag_w * m_tent_tot;\n        float u_jaw_ex = max(0.0f, u_bite_drag - 0.50f);\n        float m_tot = m_loc_tot + m_pas_tot;\n        float jaw_drag = (0.06f * u_bite_drag + 0.35f * u_jaw_ex) * (m_pred_gl_tot / (m_tot + 1e-6f));\n        m.mu_pas = 1.0f / (1.0f + cfg.c_pas * (m_pas_drag / (m_loc_tot + 1e-6f)) + jaw_drag);\n        float fin_frac = (m_tot > 1e-6f) ? (m_fin_tot / m_tot) : 0.0f;\n        m.fin_eff = (cfg.enable_fin != 0u && fin_frac > 1e-6f) ? (fin_frac / (fin_frac + 0.20f)) : 0.0f;\n        m.shell_frac = (m_tot > 1e-6f) ? (m_shell_tot / m_tot) : 0.0f;\n        float reef_gl_frac = (m_tot > 1e-6f) ? (m_reef_gl_tot / m_tot) : 0.0f;\n        m.phi_bulk = clamp(1.15f - 1.6f * (m.shell_frac + 2.5f * reef_gl_frac), 0.20f, 1.15f);\n        m.prop_throttle = m.has_expressed_prop ? clamp(1.0f + 0.45f * m.nn_out0, 0.55f, 1.45f) : 1.0f;\n\n        // Oriented kernel rebuild logic matching cfl_core.c\n        bool prop_oriented = (m.has_expressed_prop && m_prop_tot > 1e-6f && m.has_heading);\n  ",
        @"      bool need = false;\n        bool ori = false;\n        float ang = 0.0f;\n        if (m.kernels_dirty) {\n            need = true;\n            ori = (prop_oriented && m_core_tot > 1e-6f);\n            ang = ori ? atan2(m.heading_y, m.heading_x) : 0.0f;\n        } else if (prop_oriented) {\n            float head_ang = atan2(m.heading_y, m.heading_x);\n            float da = fabs(head_ang - m.last_kernel_heading_ang);\n            if (da > CFL_PI) da = 2.0f * CFL_PI - da;\n            if (!m.has_oriented_kernels || da > 0.11f) {\n                need = true;\n                ori = true;\n                ang = head_ang;\n            }\n        } else if (m.has_oriented_kernels) {\n            need = true;\n            ori = false;\n            ang = 0.0f;\n        }\n        m.needs_kernel_rebuild = need ? 1u : 0u;\n        m.rebuild_oriented = ori ? 1u : 0u;\n        m.rebuild_ang = ang;\n    }\n}\n\n// R3.3 Mass-conserving zero-mean m=2 quadrupolar symmetry-breaking micro-fluctuation\n// Dispatch: grid=(active_span, 1, 1), tg=(256, 1, 1)\nkernel void k_apply_m2_asym(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device float *buf_A [[buffer(2)]],\n    device float *buf_q [[buffer(3)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_mold[256];\n    threadgroup float2 s_sx[256];\n    threadgroup float2 s_sy[256];\n    threadgroup float2 s_sxx[256];\n    threadgroup float2 s_sxy[256];\n    threadgroup float2 s_syy[256];\n    threadgroup float2 s_cxx[256];\n    threadgroup float2 s_cxy[256];\n    threadgroup float2 s_cr2[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    float hs_m2 = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;\n    float hs2_m2 = hs_m2 * hs_m2;\n    float R_cap_scl = max(8.0f, clamp(m.R, 7.0f, 15.0f)) / 8.0f;\n    float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;\n    bool cd_",
        @"ok = (m.age >= (int)cfg.T_mat && m.bud_cooldown == 0);\n    float m_tot_m2 = m.m_loc_tot + m.m_pas_tot;\n    bool stat_m2 = (!m.has_expressed_prop && cd_ok && m.m_loc_tot > 140.0f * hs2_m2);\n    bool swim_m2 = (m.has_expressed_prop && (cd_ok || m_tot_m2 > 1.45f * m_cap_R) && m_tot_m2 > 1.25f * m_cap_R);\n    if (!cfg.enable_pde_mitosis || !(stat_m2 || swim_m2) || cfg.mitosis_asym_eps <= 0.0f) {\n        if (tid == 0) {\n            m.has_m2_phi = 0u;\n            m.m2_phi = 0.0f;\n        }\n        return;\n    }\n\n    const uint T = cfg.T, ttot = cfg.ttot;\n    const float ctx = m.core_com_tx, cty = m.core_com_ty;\n    const float inv_4hs2 = 1.0f / (4.0f * hs2_m2);\n    const float eps_asym = cfg.mitosis_asym_eps;\n    device float *a0 = buf_A + slot * CFL_MAX_CH * ttot;\n    device float *qbuf = buf_q + slot * ttot;\n\n    float2 acc_mold = float2(0.0f), acc_sx = float2(0.0f), acc_sy = float2(0.0f);\n    float2 acc_sxx  = float2(0.0f), acc_sxy = float2(0.0f), acc_syy = float2(0.0f);\n    float2 acc_cxx  = float2(0.0f), acc_cxy = float2(0.0f), acc_cr2 = float2(0.0f);\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float v = a0[idx];\n        if (v > 0.0f) {\n            uint x = idx % T, y = idx / T;\n            float dx = torus_delta_f((float)x, ctx, (float)T);\n            float dy = torus_delta_f((float)y, cty, (float)T);\n            acc_mold = neumaier_add(acc_mold, v);\n            acc_sx   = neumaier_add(acc_sx,   v * dx);\n            acc_sy   = neumaier_add(acc_sy,   v * dy);\n            acc_sxx  = neumaier_add(acc_sxx,  v * (dx * dx));\n            acc_sxy  = neumaier_add(acc_sxy,  v * (dx * dy));\n            acc_syy  = neumaier_add(acc_syy,  v * (dy * dy));\n            acc_cxx  = neumaier_add(acc_cxx,  v * (dx * dx - dy * dy));\n            acc_cxy  = neumaier_add(acc_cxy,  v * (2.0f * dx * dy));\n            acc_cr2  = neumaier_add(acc_cr2,  v * (dx * dx + dy * dy));\n        }\n    }\n    s_mold[tid] = acc_mold;\n    s_sx[tid] = acc_sx;   s_sy[tid] = acc_sy;\n    s_sxx",
        @"[tid] = acc_sxx; s_sxy[tid] = acc_sxy; s_syy[tid] = acc_syy;\n    s_cxx[tid] = acc_cxx; s_cxy[tid] = acc_cxy; s_cr2[tid] = acc_cr2;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_mold[tid] = neumaier_combine(s_mold[tid], s_mold[tid + s]);\n            s_sx[tid]   = neumaier_combine(s_sx[tid],   s_sx[tid + s]);\n            s_sy[tid]   = neumaier_combine(s_sy[tid],   s_sy[tid + s]);\n            s_sxx[tid]  = neumaier_combine(s_sxx[tid],  s_sxx[tid + s]);\n            s_sxy[tid]  = neumaier_combine(s_sxy[tid],  s_sxy[tid + s]);\n            s_syy[tid]  = neumaier_combine(s_syy[tid],  s_syy[tid + s]);\n            s_cxx[tid]  = neumaier_combine(s_cxx[tid],  s_cxx[tid + s]);\n            s_cxy[tid]  = neumaier_combine(s_cxy[tid],  s_cxy[tid + s]);\n            s_cr2[tid]  = neumaier_combine(s_cr2[tid],  s_cr2[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    float m_old = s_mold[0].x + s_mold[0].y;\n    float sx    = s_sx[0].x   + s_sx[0].y;\n    float sy    = s_sy[0].x   + s_sy[0].y;\n    float sxx   = s_sxx[0].x  + s_sxx[0].y;\n    float sxy   = s_sxy[0].x  + s_sxy[0].y;\n    float syy   = s_syy[0].x  + s_syy[0].y;\n    float cxx   = s_cxx[0].x  + s_cxx[0].y;\n    float cxy   = s_cxy[0].x  + s_cxy[0].y;\n    float cr2   = s_cr2[0].x  + s_cr2[0].y;\n    float aniso = sqrt(cxx * cxx + cxy * cxy) / (cr2 + 1e-9f);\n    float phi;\n    if (aniso > 0.04f) {\n        phi = 0.5f * atan2(cxy, cxx);\n    } else {\n        uint h = m.org_id * 747796405u + 2891336453u;\n        phi = (float)(h & 0xFFFFu) * (6.2831853f / 65536.0f);\n    }\n    if (tid == 0) {\n        m.has_m2_phi = 1u;\n        m.m2_phi = phi;\n    }\n\n    float2 acc_b0 = float2(0.0f), acc_b1 = float2(0.0f), acc_b2 = float2(0.0f);\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float v = a0[idx];\n        float q = 0.0f;\n        if (v > 0.0f) {\n            uint x = idx % T, y = idx / T;\n           ",
        @" float dx = torus_delta_f((float)x, ctx, (float)T);\n            float dy = torus_delta_f((float)y, cty, (float)T);\n            float r2 = dx * dx + dy * dy;\n            if (r2 > 1e-12f) {\n                float r_supp = min(1.0f, r2 * inv_4hs2);\n                float ang = atan2(dy, dx);\n                q = cos(2.0f * (ang - phi)) * r_supp;\n                float vq = v * q;\n                acc_b0 = neumaier_add(acc_b0, vq);\n                acc_b1 = neumaier_add(acc_b1, vq * dx);\n                acc_b2 = neumaier_add(acc_b2, vq * dy);\n            }\n        }\n        qbuf[idx] = q;\n    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    s_cxx[tid] = acc_b0; s_cxy[tid] = acc_b1; s_cr2[tid] = acc_b2;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_cxx[tid] = neumaier_combine(s_cxx[tid], s_cxx[tid + s]);\n            s_cxy[tid] = neumaier_combine(s_cxy[tid], s_cxy[tid + s]);\n            s_cr2[tid] = neumaier_combine(s_cr2[tid], s_cr2[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    if (m_old > 1e-9f) {\n        float b0 = s_cxx[0].x + s_cxx[0].y;\n        float b1 = s_cxy[0].x + s_cxy[0].y;\n        float b2 = s_cr2[0].x + s_cr2[0].y;\n\n        float d00 = sxx * syy - sxy * sxy;\n        float d01 = sy  * sxy - sx  * syy;\n        float d02 = sx  * sxy - sy  * sxx;\n        float det = m_old * d00 + sx * d01 + sy * d02;\n        float c0 = b0 / m_old, cx_p = 0.0f, cy_p = 0.0f;\n        if (fabs(det) > 1e-12f * m_old * (sxx * syy + 1.0f)) {\n            float inv_det = 1.0f / det;\n            float i00 = d00 * inv_det, i01 = d01 * inv_det, i02 = d02 * inv_det;\n            float i11 = (m_old * syy - sy * sy) * inv_det;\n            float i12 = (sy * sx - m_old * sxy) * inv_det;\n            float i22 = (m_old * sxx - sx * sx) * inv_det;\n            c0   = i00 * b0 + i01 * b1 + i02 * b2;\n            cx_p = i01 * b0 + i11 * b1 + i12 * b2;\n            c",
        @"y_p = i02 * b0 + i12 * b1 + i22 * b2;\n        }\n\n        float local_max_q = 0.0f;\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            if (a0[idx] > 0.0f) {\n                uint x = idx % T, y = idx / T;\n                float dx = torus_delta_f((float)x, ctx, (float)T);\n                float dy = torus_delta_f((float)y, cty, (float)T);\n                float qe = qbuf[idx] - (c0 + cx_p * dx + cy_p * dy);\n                qbuf[idx] = qe;\n                local_max_q = max(local_max_q, fabs(qe));\n            }\n        }\n        s_sx[tid].x = local_max_q;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) s_sx[tid].x = max(s_sx[tid].x, s_sx[tid + s].x);\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        float max_q = s_sx[0].x;\n        float eps_use = eps_asym;\n        if (eps_use * max_q > 0.009f) eps_use = 0.009f / max_q;\n\n        float2 acc_mnew = float2(0.0f);\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            float v = a0[idx];\n            if (v > 0.0f) {\n                float nv = v * (1.0f + eps_use * qbuf[idx]);\n                a0[idx] = nv;\n                acc_mnew = neumaier_add(acc_mnew, nv);\n            }\n        }\n        s_sy[tid] = acc_mnew;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        float m_new = s_sy[0].x + s_sy[0].y;\n        if (m_new > 1e-9f) {\n            float dm = (s_mold[0].x - s_sy[0].x) + (s_mold[0].y - s_sy[0].y);\n            float rescale = 1.0f + dm / m_new;\n            for (uint idx = tid; idx < ttot; idx += tg_size) {\n                if (a0[idx] > 0.0f) a0[idx] *= rescale;\n            }\n        }\n    }\n}\n\n// Evaluate spatial oriented kernel into buf_tmp[item].x (real) a",
        @"nd sum for normalization\n// Dispatch: grid=(1, 1, n_ker_items), tg=(256, 1, 1)\nstruct CflMetalKerBuildItem {\n    uint slot;\n    uint ch;\n    uint kind; // 0 = self, 1 = from_core, 2 = to_core\n    float a1;\n    float a2;\n    float hx;\n    float hy;\n    float R_base;\n    CflMetalKernelSpec ks;\n};\n\nkernel void k_eval_oriented_kernel(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalKerBuildItem *items [[buffer(1)]],\n    device float2 *buf_dst [[buffer(2)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint item_idx [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_sum[256];\n    const CflMetalKerBuildItem it = items[item_idx];\n    const uint T = cfg.T;\n    const uint ttot = cfg.ttot;\n    const int halfT = (int)(T >> 1);\n    const bool use_asym = (fabs(it.a1) > 1e-6f || fabs(it.a2) > 1e-6f);\n\n    device float2 *dst = buf_dst + item_idx * ttot;\n    float2 acc = float2(0.0f);\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        int y = (int)(idx / T);\n        int x = (int)(idx % T);\n        int dy = (y <= halfT) ? y : (y - (int)T);\n        int dx = (x <= halfT) ? x : (x - (int)T);\n        float dist = sqrt((float)(dx * dx + dy * dy));\n        float v = eval_kernel_val_m(it.ks, dist, it.R_base);\n        if (use_asym && v > 0.0f) {\n            float c1 = ((float)dx * it.hx + (float)dy * it.hy) / (dist + 1e-6f);\n            float c2 = 2.0f * c1 * c1 - 1.0f;\n            v *= max(0.05f, 1.0f + it.a1 * c1 + it.a2 * c2);\n        }\n        dst[idx] = float2(v, 0.0f);\n        acc = neumaier_add(acc, v);\n    }\n    s_sum[tid] = acc;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) s_sum[tid] = neumaier_combine(s_sum[tid], s_sum[tid + s]);\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    float total = s_sum[0].x + s_sum[0].y;\n    if (total > 1e-12f) {\n        float inv = 1.0f / total;\n        for (uint",
        @" idx = tid; idx < ttot; idx += tg_size) {\n            dst[idx].x *= inv;\n        }\n    }\n}\n\nkernel void k_copy_built_kernels(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const CflMetalKerBuildItem *items [[buffer(2)]],\n    device const float2 *buf_built [[buffer(3)]],\n    device float2 *buf_K_self [[buffer(4)]],\n    device float2 *buf_K_fc [[buffer(5)]],\n    device float2 *buf_K_tc [[buffer(6)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint idx = gpos.x;\n    uint item_idx = gpos.z;\n    if (idx >= cfg.ttot) return;\n    const CflMetalKerBuildItem it = items[item_idx];\n    float2 val = buf_built[item_idx * cfg.ttot + idx];\n    if (it.kind == 0u) {\n        buf_K_self[(it.slot * CFL_MAX_CH + it.ch) * cfg.ttot + idx] = val;\n        if (idx == 0u && it.ch == 0u) {\n            metas[it.slot].kernels_dirty = 0u;\n            metas[it.slot].has_oriented_kernels = metas[it.slot].rebuild_oriented;\n            metas[it.slot].last_kernel_heading_ang = metas[it.slot].rebuild_ang;\n            metas[it.slot].needs_kernel_rebuild = 0u;\n        }\n    } else if (it.kind == 1u) {\n        buf_K_fc[(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;\n    } else {\n        buf_K_tc[(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;\n    }\n}\n\n// =========================================================================\n// 3. Convolution & Affinity U[c] Kernels\n// =========================================================================\nkernel void k_zero_U(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device float *buf_U [[buffer(1)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint idx = gpos.x;\n    uint slot_ch = gpos.z;\n    if (idx >= cfg.ttot) return;\n    buf_U[slot_ch * cfg.ttot + idx] = 0.0f;\n}\n\n// Complex multiply A_hat * K_hat -> buf_tmp\nkernel void k_convolve_mul(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalConvItem *items [[buffer(1)]],\n    devi",
        @"ce const float2 *buf_A_hat [[buffer(2)]],\n    device const float2 *buf_K_self [[buffer(3)]],\n    device const float2 *buf_K_fc [[buffer(4)]],\n    device const float2 *buf_K_tc [[buffer(5)]],\n    device float2 *buf_tmp [[buffer(6)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint idx = gpos.x;\n    uint item_idx = gpos.z;\n    if (idx >= cfg.ttot) return;\n    const CflMetalConvItem it = items[item_idx];\n    float2 a = buf_A_hat[(it.slot * CFL_MAX_CH + it.src_ch) * cfg.ttot + idx];\n    float2 k;\n    if (it.ker_kind == 0u) {\n        k = buf_K_self[(it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot + idx];\n    } else if (it.ker_kind == 1u) {\n        k = buf_K_fc[(it.slot * (CFL_MAX_CH - 1) + (it.dst_ch - 1u)) * cfg.ttot + idx];\n    } else {\n        k = buf_K_tc[(it.slot * (CFL_MAX_CH - 1) + (it.src_ch - 1u)) * cfg.ttot + idx];\n    }\n    buf_tmp[item_idx * cfg.ttot + idx] = cmul(a, k);\n}\n\n// Accumulate to_core growth from buf_tmp (after IFFT) into U[0] (1 thread per pixel, loops over items or slot)\n// Actually, for ker_kind == 2, we run k_fft2d_col_c2c(INV) into buf_tmp, then k_accum_to_core per active slot!\nkernel void k_accum_to_core_U(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const uint *tc_item_of_slot_ch [[buffer(2)]], // n_slots * CFL_MAX_CH, UINT_MAX if none\n    device const float2 *buf_tmp [[buffer(3)]],\n    device float *buf_U [[buffer(4)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint idx = gpos.x;\n    uint slot = gpos.z;\n    if (idx >= cfg.ttot) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive || !m.has_expressed_prop) return;\n\n    const float inv_ttot = 1.0f / (float)cfg.ttot;\n    float sum_u0 = 0.0f;\n    for (uint c = 1u; c < m.n_ch; c++) {\n        uint item_idx = tc_item_of_slot_ch[slot * CFL_MAX_CH + c];\n        if (item_idx == 0xFFFFFFFFu) continue;\n        const CflMetalKernelSpec ks = m.k_tc[c];\n        float h = ks.h * m.prop_throttle;\n        float inv2",
        @"s2 = 1.0f / (2.0f * ks.sigma * ks.sigma);\n        float d = buf_tmp[item_idx * cfg.ttot + idx].x * inv_ttot - ks.mu;\n        sum_u0 += h * (2.0f * exp(-d * d * inv2s2) - 1.0f);\n    }\n    buf_U[slot * CFL_MAX_CH * cfg.ttot + idx] += sum_u0;\n}\n\n// Prepare P_prop = sum(A_hat_prop) * Kpol_hat into buf_tmp[item_idx]\nkernel void k_pprop_mul(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const uint *pprop_slots [[buffer(2)]],\n    device const float2 *buf_A_hat [[buffer(3)]],\n    device const float2 *buf_Kpol [[buffer(4)]],\n    device float2 *buf_tmp [[buffer(5)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint idx = gpos.x;\n    uint item_idx = gpos.z;\n    if (idx >= cfg.ttot) return;\n    uint slot = pprop_slots[item_idx];\n    const CflMetalOrgMeta m = metas[slot];\n    float2 sum_a = float2(0.0f);\n    for (uint c = 1u; c < m.n_ch; c++) {\n        if (m.organ_expressed[c] && m.organ_type[c] == 1u) {\n            sum_a += buf_A_hat[(slot * CFL_MAX_CH + c) * cfg.ttot + idx];\n        }\n    }\n    buf_tmp[item_idx * cfg.ttot + idx] = cmul(sum_a, buf_Kpol[idx]);\n}\n\n// Reduce max(0, tmp.x * inv_ttot) -> meta.p_prop_max\nkernel void k_pprop_max(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const uint *pprop_slots [[buffer(2)]],\n    device const float2 *buf_tmp [[buffer(3)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint item_idx [[threadgroup_position_in_grid]])\n{\n    threadgroup float smax[256];\n    uint slot = pprop_slots[item_idx];\n    const uint ttot = cfg.ttot;\n    const float inv_ttot = 1.0f / (float)ttot;\n    device const float2 *src = buf_tmp + item_idx * ttot;\n    float mx = 0.0f;\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float pv = src[idx].x * inv_ttot;\n        if (pv > mx) mx = pv;\n    }\n    smax[tid] = mx;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (",
        @"uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) smax[tid] = max(smax[tid], smax[tid + s]);\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n        metas[slot].p_prop_max = smax[0];\n    }\n}\n\n// Apply P_prop (if any), P_lat (if any), and beta_seg passive segregation (100% fused, zero extra buffers!)\nkernel void k_passive_fields_and_seg(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const uint *slot_to_pprop_item [[buffer(2)]],\n    device const float2 *buf_tmp_pprop [[buffer(3)]],\n    device const float *buf_A [[buffer(4)]],\n    device const float *buf_M_loc [[buffer(5)]],\n    device const float *buf_M_own [[buffer(6)]],\n    device float *buf_U [[buffer(7)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    const uint x = gpos.x;\n    const uint y = gpos.y;\n    const uint slot = gpos.z;\n    const uint T = cfg.T;\n    if (x >= T || y >= T) return;\n\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive || !m.has_expressed_pas) return;\n\n    const uint ttot = cfg.ttot;\n    const uint maskT = cfg.maskT;\n    const uint idx = y * T + x;\n\n    // 1. P_prop\n    float pv = 0.0f;\n    uint pitem = slot_to_pprop_item[slot];\n    if (pitem != 0xFFFFFFFFu) {\n        pv = max(0.0f, buf_tmp_pprop[pitem * ttot + idx].x / (float)ttot);\n        if (m.p_prop_max > 1e-5f) pv /= m.p_prop_max;\n    }\n\n    // 2. P_lat\n    float plat = 0.0f;\n    bool do_plat = (m.has_expressed_prop && m.has_heading);\n    if (do_plat) {\n        float lx = -m.heading_y;\n        float ly =  m.heading_x;\n        float inv_R = 1.0f / ((m.R > 1.0f ? m.R : 10.0f) * cfg.hd_scale);\n        float inv_2w2 = 1.0f / (2.0f * 0.28f * 0.28f);\n        float dx = torus_delta_f((float)x, m.core_com_tx, (float)T);\n        float dy = torus_delta_f((float)y, m.core_com_ty, (float)T);\n        float d_lat = fabs(dx * lx + dy * ly) * inv_R;\n        float dd = d_lat - 0.55f;\n        plat = exp(-dd * dd * inv_2w2);\n    }\n\n ",
        @"   // Preload 3x3 M_loc and M_own for beta_seg\n    float bseg = cfg.beta_seg;\n    bool do_bseg = (bseg > 1e-6f);\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    uint i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;\n    uint i10 = y  * T + xm, i11 = idx,        i12 = y  * T + xp;\n    uint i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;\n\n    float ml00=0, ml01=0, ml02=0, ml10=0, ml11=0, ml12=0, ml20=0, ml21=0, ml22=0;\n    float mo00=0, mo01=0, mo02=0, mo10=0, mo11=0, mo12=0, mo20=0, mo21=0, mo22=0;\n    if (do_bseg) {\n        device const float *ML = buf_M_loc + slot * ttot;\n        device const float *MO = buf_M_own + slot * ttot;\n        ml00 = ML[i00]; ml01 = ML[i01]; ml02 = ML[i02];\n        ml10 = ML[i10]; ml11 = ML[i11]; ml12 = ML[i12];\n        ml20 = ML[i20]; ml21 = ML[i21]; ml22 = ML[i22];\n        mo00 = MO[i00]; mo01 = MO[i01]; mo02 = MO[i02];\n        mo10 = MO[i10]; mo11 = MO[i11]; mo12 = MO[i12];\n        mo20 = MO[i20]; mo21 = MO[i21]; mo22 = MO[i22];\n    }\n\n    const float inv16 = 1.0f / 16.0f;\n    for (uint c = 1u; c < m.n_ch; c++) {\n        if (!m.organ_expressed[c] || m.organ_type[c] == 1u) continue;\n        float du = 0.0f;\n        if (pitem != 0xFFFFFFFFu && fabs(m.h_from_prop[c]) > 1e-6f) {\n            du += m.h_from_prop[c] * pv;\n        }\n        if (do_plat && fabs(m.h_bilat[c]) > 1e-6f) {\n            du += m.h_bilat[c] * plat;\n        }\n        if (do_bseg) {\n            device const float *AC = buf_A + (slot * CFL_MAX_CH + c) * ttot;\n            float t00 = ml00 + 0.48f * max(0.0f, mo00 - ml00 - AC[i00]);\n            float t01 = ml01 + 0.48f * max(0.0f, mo01 - ml01 - AC[i01]);\n            float t02 = ml02 + 0.48f * max(0.0f, mo02 - ml02 - AC[i02]);\n            float t10 = ml10 + 0.48f * max(0.0f, mo10 - ml10 - AC[i10]);\n            float t11 = ml11 + 0.48f * max(0.0f, mo11 - ml11 - AC[i11]);\n            float t12 = ml12 + 0.48f * max(0.0f, mo12 - ml12 - AC[i12]);\n    ",
        @"        float t20 = ml20 + 0.48f * max(0.0f, mo20 - ml20 - AC[i20]);\n            float t21 = ml21 + 0.48f * max(0.0f, mo21 - ml21 - AC[i21]);\n            float t22 = ml22 + 0.48f * max(0.0f, mo22 - ml22 - AC[i22]);\n            float sm = (t00 + 2.0f * t01 + t02 +\n                        2.0f * t10 + 4.0f * t11 + 2.0f * t12 +\n                        t20 + 2.0f * t21 + t22) * inv16;\n            du -= bseg * sm;\n        }\n        if (du != 0.0f) {\n            buf_U[(slot * CFL_MAX_CH + c) * ttot + idx] += du;\n        }\n    }\n}\n\n// =========================================================================\n// 4. Steric Pre-Pass, 2-Pass Gaussian Cushion, & Sobel Gradients\n// =========================================================================\nkernel void k_mark_jaw_reach(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const uint *biting_slots [[buffer(2)]],\n    device const float *buf_A [[buffer(3)]],\n    device uchar *buf_jaw_mask [[buffer(4)]], // indexed by item_idx * ttot + idx (or slot * ttot)\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, item_idx = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    uint slot = biting_slots[item_idx];\n    const CflMetalOrgMeta m = metas[slot];\n    uint ttot = cfg.ttot, maskT = cfg.maskT;\n    uchar reach = 0;\n    for (int dy = -2; dy <= 2 && !reach; dy++) {\n        uint py = (uint)((int)y + dy) & maskT;\n        for (int dx = -2; dx <= 2; dx++) {\n            if (dx * dx + dy * dy > 6) continue;\n            uint px = (uint)((int)x + dx) & maskT;\n            uint pidx = py * T + px;\n            for (uint c = 1u; c < m.n_ch; c++) {\n                if (m.organ_expressed[c] && m.organ_type[c] == 4u && m.gland_rx[c] == 4) {\n                    if (buf_A[(slot * CFL_MAX_CH + c) * ttot + pidx] > 1e-4f) {\n                        reach = 1;\n                        break;\n                    }\n                }\n            }\n       ",
        @"     if (reach) break;\n        }\n    }\n    buf_jaw_mask[slot * ttot + y * T + x] = reach;\n}\n\nkernel void k_steric_pre(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const CflMetalNbr *nbrs [[buffer(2)]],\n    device const float *buf_M_own [[buffer(3)]],\n    device const float *buf_M_sh [[buffer(4)]],\n    device const float *buf_M_gang [[buffer(5)]],\n    device const uchar *buf_jaw_mask [[buffer(6)]],\n    device const uint *buf_occ [[buffer(7)]],\n    device float *buf_o_eff [[buffer(8)]],\n    device float *buf_col_pre [[buffer(9)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint tx = gpos.x, ty = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (tx >= T || ty >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive || m.nbr_count == 0u) return;\n\n    uint ttot = cfg.ttot, maskN = cfg.maskN;\n    uint idx = ty * T + tx;\n\n    float m_own = buf_M_own[slot * ttot + idx];\n    uint wx = (uint)(m.ox + (int)tx) & maskN;\n    uint wy = (uint)(m.oy + (int)ty) & maskN;\n    uint occ = buf_occ[wy * cfg.world_N + wx];\n    if (occ == 0u || (m_own > 1e-8f && occ <= 1u)) {\n        buf_o_eff[slot * ttot + idx] = 0.0f;\n        buf_col_pre[slot * ttot + idx] = 0.0f;\n        return;\n    }\n\n    float o_kin = 0.0f, col_sum = 0.0f;\n    float col_thresh = cfg.col_a_thresh;\n    float ksh = cfg.kappa_sh;\n    for (uint k = 0u; k < m.nbr_count; k++) {\n        CflMetalNbr nb_info = nbrs[m.nbr_offset + k];\n        uint j = nb_info.nb_slot;\n        const CflMetalOrgMeta nb = metas[j];\n        uint ntx = (wx - (uint)nb.ox) & maskN;\n        uint nty = (wy - (uint)nb.oy) & maskN;\n        if (ntx < nb.min_x || ntx > nb.max_x || nty < nb.min_y || nty > nb.max_y) continue;\n        uint nidx = nty * T + ntx;\n        float mj = buf_M_own[j * ttot + nidx];\n        if (mj <= 1e-8f) continue;\n        float msh_j = (nb.has_shell & 1u) ? buf_M_sh[j * ttot + nidx] : 0.0f;\n        float msoft_disc_j = (nb.has_shell & 4u) ? buf_",
        @"M_gang[j * ttot + nidx] : 0.0f;\n        float mj_solid = max(0.0f, mj - msoft_disc_j);\n        float mj_col = max(0.0f, mj_solid - col_thresh);\n        if (nb_info.is_kin) {\n            o_kin += mj;\n            col_sum += mj_col;\n        } else {\n            float sh_w = (1.0f + ksh) * max(0.0f, msh_j - 0.5f * col_thresh);\n            float soft_col = max(0.0f, mj_col - msh_j);\n            bool jaw_reach = (nb_info.is_biting && buf_jaw_mask[j * ttot + nidx] != 0);\n            if (m.pred_engulf || jaw_reach) col_sum += 0.12f * soft_col + sh_w;\n            else                            col_sum += soft_col + sh_w;\n        }\n    }\n    buf_o_eff[slot * ttot + idx] = o_kin;\n    buf_col_pre[slot * ttot + idx] = col_sum;\n}\n\nkernel void k_smooth_gauss3_pass1(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *src [[buffer(2)]],\n    device float *dst [[buffer(3)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive || !m.has_o_eff_pre) return;\n\n    uint maskT = cfg.maskT, ttot = cfg.ttot;\n    device const float *s = src + slot * ttot;\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    float val = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +\n                 2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +\n                 s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);\n    dst[slot * ttot + y * T + x] = val;\n}\n\nkernel void k_smooth_gauss3_pass2_tilde(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *o_tmp [[buffer(2)]],\n    device const float *buf_M_loc [[buffer(3)]],\n    device const float *buf_M_own [[buffer(4)]],\n    device float *buf_M_tilde_loc [[b",
        @"uffer(5)]],\n    device float *buf_M_tilde_full [[buffer(6)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive) return;\n\n    uint ttot = cfg.ttot;\n    uint idx = y * T + x;\n    float o_sm = 0.0f;\n    if (m.has_o_eff_pre) {\n        uint maskT = cfg.maskT;\n        device const float *s = o_tmp + slot * ttot;\n        uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n        uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n        o_sm = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +\n                2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +\n                s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);\n    }\n    buf_M_tilde_loc[slot * ttot + idx]  = buf_M_loc[slot * ttot + idx] + o_sm;\n    buf_M_tilde_full[slot * ttot + idx] = buf_M_own[slot * ttot + idx] + o_sm;\n}\n\nstatic inline float gs3_at(device const float *s, uint x, uint y, uint T, uint maskT) {\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    return (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +\n            2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +\n            s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);\n}\n\nkernel void k_sobel_steric(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_M_tilde_loc [[buffer(2)]],\n    device const float *buf_M_tilde_full [[buffer(3)]],\n    device float2 *buf_gm_loc [[buffer(4)]],\n    device float2 *buf_gm_full [[buffer(5)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive) return;\n\n    uint ma",
        @"skT = cfg.maskT, ttot = cfg.ttot;\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n\n    device const float *f = buf_M_tilde_loc + slot * ttot;\n    float f00, f01, f02, f10, f12, f20, f21, f22;\n    if (cfg.smooth_steric_field != 0u) {\n        f00 = gs3_at(f, xm, ym, T, maskT); f01 = gs3_at(f, x, ym, T, maskT); f02 = gs3_at(f, xp, ym, T, maskT);\n        f10 = gs3_at(f, xm, y,  T, maskT);                                   f12 = gs3_at(f, xp, y,  T, maskT);\n        f20 = gs3_at(f, xm, yp, T, maskT); f21 = gs3_at(f, x, yp, T, maskT); f22 = gs3_at(f, xp, yp, T, maskT);\n    } else {\n        f00 = f[ym * T + xm]; f01 = f[ym * T + x]; f02 = f[ym * T + xp];\n        f10 = f[y  * T + xm];                      f12 = f[y  * T + xp];\n        f20 = f[yp * T + xm]; f21 = f[yp * T + x]; f22 = f[yp * T + xp];\n    }\n    float gx = ((f02 + 2.0f * f12 + f22) - (f00 + 2.0f * f10 + f20)) * 0.125f;\n    float gy = ((f20 + 2.0f * f21 + f22) - (f00 + 2.0f * f01 + f02)) * 0.125f;\n    buf_gm_loc[slot * ttot + y * T + x] = float2(gx, gy);\n\n    if (m.has_expressed_pas) {\n        device const float *ff = buf_M_tilde_full + slot * ttot;\n        float g00, g01, g02, g10, g12, g20, g21, g22;\n        if (cfg.smooth_steric_field != 0u) {\n            g00 = gs3_at(ff, xm, ym, T, maskT); g01 = gs3_at(ff, x, ym, T, maskT); g02 = gs3_at(ff, xp, ym, T, maskT);\n            g10 = gs3_at(ff, xm, y,  T, maskT);                                    g12 = gs3_at(ff, xp, y,  T, maskT);\n            g20 = gs3_at(ff, xm, yp, T, maskT); g21 = gs3_at(ff, x, yp, T, maskT); g22 = gs3_at(ff, xp, yp, T, maskT);\n        } else {\n            g00 = ff[ym * T + xm]; g01 = ff[ym * T + x]; g02 = ff[ym * T + xp];\n            g10 = ff[y  * T + xm];                       g12 = ff[y  * T + xp];\n            g20 = ff[yp * T + xm]; g21 = ff[yp * T + x]; g22 = ff[yp * T + xp];\n        }\n        float fgx = ((g02 + 2.0f * g12 + g22) - (g00 + 2.0f * g10 + g20)) * 0.125f;\n        flo",
        @"at fgy = ((g20 + 2.0f * g21 + g22) - (g00 + 2.0f * g01 + g02)) * 0.125f;\n        buf_gm_full[slot * ttot + y * T + x] = float2(fgx, fgy);\n    }\n}\n\nkernel void k_smooth_gauss3_pass2_col(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *c_tmp [[buffer(2)]],\n    device float *buf_smooth_col [[buffer(3)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive || !m.has_col_pre) return;\n\n    uint ttot = cfg.ttot, maskT = cfg.maskT;\n    device const float *s = c_tmp + slot * ttot;\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    float val = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +\n                 2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +\n                 s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);\n    buf_smooth_col[slot * ttot + y * T + x] = val;\n}\n\nkernel void k_sobel_col(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_smooth_col [[buffer(2)]],\n    device float2 *buf_vcol [[buffer(3)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, slot = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalOrgMeta m = metas[slot];\n    if (!m.alive) return;\n\n    uint ttot = cfg.ttot, idx = y * T + x;\n    if (!m.has_col_pre || cfg.disable_steric != 0u) {\n        buf_vcol[slot * ttot + idx] = float2(0.0f);\n        return;\n    }\n    uint maskT = cfg.maskT;\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    device const float *f = buf_smooth_col + slot * ttot;\n    float f00 = f[ym * T + xm], f01 = f[ym * T + x], f02 = f[ym * T",
        @" + xp];\n    float f10 = f[y  * T + xm],                      f12 = f[y  * T + xp];\n    float f20 = f[yp * T + xm], f21 = f[yp * T + x], f22 = f[yp * T + xp];\n    float gx = ((f02 + 2.0f * f12 + f22) - (f00 + 2.0f * f10 + f20)) * 0.125f;\n    float gy = ((f20 + 2.0f * f21 + f22) - (f00 + 2.0f * f01 + f02)) * 0.125f;\n\n    float dt_vcx = -cfg.dt * cfg.k_col * gx;\n    float dt_vcy = -cfg.dt * cfg.k_col * gy;\n    float max_dt_vcol = cfg.col_max_frac * cfg.max_disp;\n    float vc2 = dt_vcx * dt_vcx + dt_vcy * dt_vcy;\n    if (vc2 > max_dt_vcol * max_dt_vcol) {\n        float sc_v = max_dt_vcol / sqrt(vc2);\n        dt_vcx *= sc_v;\n        dt_vcy *= sc_v;\n    }\n    buf_vcol[slot * ttot + idx] = float2(dt_vcx, dt_vcy);\n}\n\n// =========================================================================\n// 5. F_rot Reduction (Zero-Net-Thrust)\n// =========================================================================\nkernel void k_frot_com_and_compute(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_M_loc [[buffer(2)]],\n    device const float *buf_M_own [[buffer(3)]],\n    device const float *buf_M_sh [[buffer(4)]],\n    device float2 *buf_frot [[buffer(5)]],\n    device const float *buf_A [[buffer(6)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_lx[256];\n    threadgroup float2 s_ly[256];\n    threadgroup float2 s_lm[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n    const uint T = cfg.T, ttot = cfg.ttot;\n    device const float *ML = buf_M_loc + slot * ttot;\n    device const float *MO = buf_M_own + slot * ttot;\n    device const float *MS = buf_M_sh  + slot * ttot;\n    device float2 *frot = buf_frot + slot * ttot;\n\n    float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;\n    float fin_eff = m.fin_eff;\n    float mu_pas_eff = m.mu_pas;\n    float hs_m2 = (cfg.hd_s",
        @"cale > 0.5f) ? cfg.hd_scale : 1.0f;\n    float hs2_m2 = hs_m2 * hs_m2;\n\n    float ell_yaw = 0.0f;\n    float form_ex = 0.0f;\n    float mu_hydro = 1.0f;\n    float u_yaw = 0.0f;\n    float cx = 0.0f, cy = 0.0f, lm = 0.0f;\n    if (m.has_expressed_prop && m.m_loc_tot > 1e-6f) {\n        float2 ax = float2(0.0f), ay = float2(0.0f), am = float2(0.0f);\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            float ml = ML[idx];\n            if (ml <= 0.0f) continue;\n            float x = (float)(idx % T);\n            float y = (float)(idx / T);\n            ax = neumaier_add(ax, ml * x);\n            ay = neumaier_add(ay, ml * y);\n            am = neumaier_add(am, ml);\n        }\n        s_lx[tid] = ax; s_ly[tid] = ay; s_lm[tid] = am;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) {\n                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);\n            }\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        lm = s_lm[0].x + s_lm[0].y;\n        if (lm > 1e-9f) {\n            cx = (s_lx[0].x + s_lx[0].y) / lm;\n            cy = (s_ly[0].x + s_ly[0].y) / lm;\n            if (m.has_heading != 0u && cfg.enable_hydro_shape != 0u) {\n                float R_eff = (m.R > 1.0f ? m.R : 8.0f) * hs_m2;\n                float hx = m.heading_x, hy = m.heading_y;\n                float lx = -hy, ly = hx;\n                float sh_m = max(cfg.shell_drag_mult, 1.0f);\n                bool has_sh = (m.has_shell & 1u) != 0u;\n                bool has_fin = (cfg.enable_fin != 0u) && ((m.has_shell & 8u) != 0u);\n                bool has_sens = (m.has_shell & 16u) != 0u;\n                uint n_ch = m.n_ch;\n                float2 an1 = float2(0.0f), an2 = float2(0.0f), adl = float2(0.0f);\n                float2 axp = float2(0.0f), avp",
        @" = float2(0.0f), adp = float2(0.0f);\n                float2 avl = float2(0.0f), adr = float2(0.0f);\n                for (uint idx = tid; idx < ttot; idx += tg_size) {\n                    float mo = MO[idx];\n                    if (mo <= 0.0f) continue;\n                    float msh = has_sh ? MS[idx] : 0.0f;\n                    float mfin = 0.0f, msens = 0.0f;\n                    if (has_fin || has_sens) {\n                        for (uint c = 1u; c < n_ch; c++) {\n                            if (!m.organ_expressed[c]) continue;\n                            uint tp = m.organ_type[c];\n                            if (tp == 7u && has_fin) mfin += buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];\n                            else if (tp == 3u || tp == 5u) msens += buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];\n                        }\n                    }\n                    float m_hull = mo - msens;\n                    if (m_hull <= 1e-7f) continue;\n                    float m_base = max(0.0f, m_hull - msh - mfin);\n                    float wd_lat  = m_base + sh_m * msh + 2.20f * mfin;\n                    float wd_par  = m_base + sh_m * msh + 1.00f * mfin;\n                    float wd_perp = m_base + sh_m * msh + 0.15f * mfin;\n                    float dx = (float)(idx % T) - cx;\n                    float dy = (float)(idx / T) - cy;\n                    float rp = dx * hx + dy * hy;\n                    float yl = dx * lx + dy * ly;\n                    an1 = neumaier_add(an1, wd_lat  * yl);\n                    an2 = neumaier_add(an2, wd_lat  * yl * fabs(yl));\n                    adl = neumaier_add(adl, wd_lat);\n                    axp = neumaier_add(axp, wd_lat  * rp);\n                    avp = neumaier_add(avp, wd_par  * rp * rp);\n                    adp = neumaier_add(adp, wd_par);\n                    avl = neumaier_add(avl, wd_perp * yl * yl);\n                    adr = neumaier_add(adr, wd_perp);\n                }\n                s_lx[tid] = an1; s_ly[tid] = an2; s_lm[tid] =",
        @" adl;\n                threadgroup_barrier(mem_flags::mem_threadgroup);\n                for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n                    if (tid < s) {\n                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);\n                    }\n                    threadgroup_barrier(mem_flags::mem_threadgroup);\n                }\n                float num1_v  = s_lx[0].x + s_lx[0].y;\n                float num2_v  = s_ly[0].x + s_ly[0].y;\n                float den_lat = s_lm[0].x + s_lm[0].y;\n                threadgroup_barrier(mem_flags::mem_threadgroup);\n                s_lx[tid] = axp; s_ly[tid] = avp; s_lm[tid] = adp;\n                threadgroup_barrier(mem_flags::mem_threadgroup);\n                for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n                    if (tid < s) {\n                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);\n                    }\n                    threadgroup_barrier(mem_flags::mem_threadgroup);\n                }\n                float sum_xp  = s_lx[0].x + s_lx[0].y;\n                float var_par = s_ly[0].x + s_ly[0].y;\n                float den_par = s_lm[0].x + s_lm[0].y;\n                threadgroup_barrier(mem_flags::mem_threadgroup);\n                s_lx[tid] = avl; s_ly[tid] = adr;\n                threadgroup_barrier(mem_flags::mem_threadgroup);\n                for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n                    if (tid < s) {\n                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n                    }\n                    threadgroup_barrier(mem_flags::",
        @"mem_threadgroup);\n                }\n                float var_perp = s_lx[0].x + s_lx[0].y;\n                float den_perp = s_ly[0].x + s_ly[0].y;\n                if (den_lat > 1e-6f && den_par > 1e-6f && den_perp > 1e-6f) {\n                    float ell1 = num1_v / (den_lat * R_eff);\n                    float ell2 = num2_v / (den_lat * R_eff * R_eff);\n                    ell_yaw = clamp(ell1 + 0.65f * ell2, -1.0f, 1.0f);\n                    float x_cp = clamp(sum_xp / (den_lat * R_eff), -1.0f, 1.0f);\n                    float stab_mult = clamp(1.0f + 0.50f * x_cp, 0.55f, 1.45f);\n                    if (cfg.kappa_yaw > 0.0f) {\n                        u_yaw = clamp(cfg.kappa_yaw * stab_mult * m.last_swim_fwd * ell_yaw, -1.25f, 1.25f);\n                    }\n                    float fineness = clamp(sqrt((var_perp / den_perp + 1.0f) / (var_par / den_par + 1.0f)), 0.30f, 3.0f);\n                    form_ex = max(0.0f, fineness - 0.60f);\n                    if (cfg.k_form > 0.0f && form_ex > 0.0f) {\n                        mu_hydro = 1.0f / (1.0f + cfg.k_form * form_ex);\n                    }\n                    if (fin_eff > 1e-6f) {\n                        float sym_f = max(0.0f, 1.0f - fabs(ell_yaw));\n                        mu_pas_eff = min(1.0f,  mu_pas_eff * (1.0f + 0.35f * fin_eff * sym_f));\n                        mu_hydro   = min(1.42f, mu_hydro   * (1.0f + 0.68f * fin_eff * sym_f));\n                    }\n                }\n            }\n        }\n    }\n    if (tid == 0) {\n        m.ell_yaw = ell_yaw;\n        m.form_ex = form_ex;\n        m.mu_hydro = mu_hydro;\n        m.mu_pas = mu_pas_eff;\n    }\n    float u_rot = u_turn * (1.0f + 0.65f * fin_eff) + u_yaw;\n    bool do_rot = (m.has_expressed_prop && fabs(u_rot) > 1e-5f && lm > 1e-9f);\n    float R_cap_scl = max(8.0f, clamp(m.R, 7.0f, 15.0f)) / 8.0f;\n    float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;\n    float m_ext_trig  = m.has_expressed_prop ? (1.35f * m_cap_R) : (185.0f * hs2_m2);\n    float m_check_",
        @"ext = m.has_expressed_prop ? (m.m_loc_tot + m.m_pas_tot) : m.m_loc_tot;\n    bool do_ext = (m.has_m2_phi != 0u && m_check_ext > m_ext_trig);\n    float off_rx = 0.0f, off_ry = 0.0f;\n    if (do_rot) {\n        float prop_ratio = m.m_prop_tot / (m.m_loc_tot + 1e-6f);\n        float gain = cfg.kappa_turn * u_rot * prop_ratio * mu_pas_eff;\n        float max_frot = cfg.max_rot_disp / cfg.dt;\n\n        float2 afx = float2(0.0f), afy = float2(0.0f);\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            float rx = (float)(idx % T) - cx;\n            float ry = (float)(idx / T) - cy;\n            float r = sqrt(rx * rx + ry * ry);\n            float inv = 1.0f / (r + 3.0f);\n            float fx = -ry * inv * gain;\n            float fy =  rx * inv * gain;\n            float fn = sqrt(fx * fx + fy * fy);\n            if (fn > max_frot) {\n                float sc = max_frot / fn;\n                fx *= sc; fy *= sc;\n            }\n            frot[idx] = float2(fx, fy);\n            float ml = ML[idx];\n            afx = neumaier_add(afx, ml * fx);\n            afy = neumaier_add(afy, ml * fy);\n        }\n        s_lx[tid] = afx; s_ly[tid] = afy;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) {\n                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n            }\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        off_rx = (s_lx[0].x + s_lx[0].y) / lm;\n        off_ry = (s_ly[0].x + s_ly[0].y) / lm;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    float off_ex = 0.0f, off_ey = 0.0f;\n    if (do_ext) {\n        float ramp_den = m.has_expressed_prop ? (50.0f * (R_cap_scl * R_cap_scl) * hs2_m2) : (50.0f * hs2_m2);\n        float ext_amp = (m.has_expressed_prop ? 0.35f : 0.25f) * clamp((m_check_ext - m_ext_trig) / ramp_den, 0.0f, 1.0f);\n        float cphi = cos(m.m2_",
        @"phi), sphi = sin(m.m2_phi);\n        float ctx = m.core_com_tx, cty = m.core_com_ty;\n        float max_fext = 0.6f * cfg.max_rot_disp / cfg.dt;\n        float2 afx = float2(0.0f), afy = float2(0.0f), alm = float2(0.0f);\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            float ml = ML[idx];\n            if (ml <= 0.0f) {\n                if (!do_rot) frot[idx] = float2(0.0f);\n                continue;\n            }\n            float dx = torus_delta_f((float)(idx % T), ctx, (float)T);\n            float dy = torus_delta_f((float)(idx / T), cty, (float)T);\n            float x_par = dx * cphi + dy * sphi;\n            float y_perp = -dx * sphi + dy * cphi;\n            float fx = ext_amp * (x_par * cphi + y_perp * sphi);\n            float fy = ext_amp * (x_par * sphi - y_perp * cphi);\n            float fn = sqrt(fx * fx + fy * fy);\n            if (fn > max_fext) {\n                float sc = max_fext / fn;\n                fx *= sc; fy *= sc;\n            }\n            if (do_rot) frot[idx] += float2(fx, fy);\n            else        frot[idx]  = float2(fx, fy);\n            afx = neumaier_add(afx, ml * fx);\n            afy = neumaier_add(afy, ml * fy);\n            alm = neumaier_add(alm, ml);\n        }\n        s_lx[tid] = afx; s_ly[tid] = afy; s_lm[tid] = alm;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) {\n                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);\n                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);\n                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);\n            }\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        float lm_e = s_lm[0].x + s_lm[0].y;\n        if (lm_e > 1e-9f) {\n            off_ex = (s_lx[0].x + s_lx[0].y) / lm_e;\n            off_ey = (s_ly[0].x + s_ly[0].y) / lm_e;\n        }\n    }\n    if (tid == 0) {\n        if (do_rot || do_ext) {\n            m.has_rot = 1u;\n",
        @"            if (do_rot) { m.loc_cx = cx; m.loc_cy = cy; }\n            m.frot_off_x = off_rx + off_ex;\n            m.frot_off_y = off_ry + off_ey;\n        } else {\n            m.has_rot = 0u;\n        }\n    }\n}\n\n// =========================================================================\n// 6. Flow Displacements & Race-Free Gather Conservative Reintegration\n// =========================================================================\ninline float2 sobel_u_at(device const float *U, uint x, uint y, uint T, uint maskT) {\n    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n    float tl = U[ym * T + xm], tc = U[ym * T + x], tr = U[ym * T + xp];\n    float ml = U[y  * T + xm],                    mr = U[y  * T + xp];\n    float bl = U[yp * T + xm], bc = U[yp * T + x], br = U[yp * T + xp];\n    return float2(((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f,\n                  ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f);\n}\n\n// Core (c = 0): computes disp[slot, 0] and reduces d_core_rel_x, d_core_rel_y!\nkernel void k_flow_disp_core(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    device const float *buf_U [[buffer(3)]],\n    device const float *buf_M_tilde_loc [[buffer(4)]],\n    device const float2 *buf_gm_loc [[buffer(5)]],\n    device const float2 *buf_frot [[buffer(6)]],\n    device const float *w_u_bg_x [[buffer(7)]],\n    device const float *w_u_bg_y [[buffer(8)]],\n    device const float *w_B [[buffer(9)]],\n    device const float *w_B_wall_gx [[buffer(10)]],\n    device const float *w_B_wall_gy [[buffer(11)]],\n    device float2 *buf_disp [[buffer(12)]],\n    device const float2 *buf_vcol [[buffer(13)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_sx[256];\n    threadgroup float2 s_sy[256];\n  ",
        @"  threadgroup float2 s_sm[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    const uint T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT;\n    const uint N = cfg.world_N, maskN = cfg.maskN;\n    const float dt = cfg.dt, max_disp = cfg.max_disp;\n    const float fscale = m.flow_scale * cfg.hd_scale;\n    const float rscale = cfg.disable_steric ? 0.0f : (m.rep_scale * cfg.rep_scale_mult * cfg.hd_scale);\n    const float th_eff = m.theta_A * cfg.theta_A_mult;\n    const float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);\n    const float n_st = m.n_steric;\n    const bool no_st = (cfg.disable_steric != 0u);\n    const bool use_vcol = (!no_st && m.has_col_pre != 0u);\n    const bool reef_on = (cfg.enable_reef != 0u);\n    const bool is_reef_builder = (m.has_shell & 2u) != 0u;\n    const float wall_coef = is_reef_builder ? 0.20f : -m.phi_bulk;\n\n    device const float *A0 = buf_A + slot * CFL_MAX_CH * ttot;\n    device const float *U0 = buf_U + slot * CFL_MAX_CH * ttot;\n    device const float *MT = buf_M_tilde_loc + slot * ttot;\n    device const float2 *GM = buf_gm_loc + slot * ttot;\n    device const float2 *FR = buf_frot + slot * ttot;\n    device const float2 *VC = buf_vcol + slot * ttot;\n    device float2 *D0 = buf_disp + slot * CFL_MAX_CH * ttot;\n\n    float2 asx = float2(0.0f), asy = float2(0.0f), asm_m = float2(0.0f);\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float m_cell = A0[idx];\n        if (m_cell <= 1e-8f) {\n            D0[idx] = float2(0.0f);\n            continue;\n        }\n        uint x = idx % T, y = idx / T;\n        float alpha = 0.0f;\n        if (!no_st) {\n            float r = MT[idx] * inv_th;\n            alpha = (r >= 1.0f) ? 1.0f : ((r > 0.0f) ? pow(r, n_st) : 0.0f);\n        }\n        uint wx = (uint)(m.ox + (int)x) & maskN;\n        uint wy = (uint)(m.oy + (int)y) & maskN;\n        uint wi = wy * N + wx;\n\n        float mu_drag = 1.0f, fwx = 0.0f, fwy = 0.0f;\n        if (reef_on) {\n            float bv = w_B[wi];\n ",
        @"           if (bv > cfg.B_crit) {\n                mu_drag = 1.0f / (1.0f + cfg.c_visc_reef * m.phi_bulk * (bv - cfg.B_crit));\n            }\n            fwx = wall_coef * cfg.kappa_wall * w_B_wall_gx[wi];\n            fwy = wall_coef * cfg.kappa_wall * w_B_wall_gy[wi];\n        }\n\n        float2 gu = sobel_u_at(U0, x, y, T, maskT);\n        float2 gm = GM[idx];\n        float mob = mu_drag * m.mu_pas * m.mu_hydro;\n        float fx = mob * ((1.0f - alpha) * fscale * gu.x - alpha * rscale * gm.x + fwx);\n        float fy = mob * ((1.0f - alpha) * fscale * gu.y - alpha * rscale * gm.y + fwy);\n        if (m.has_rot) {\n            float2 fr = FR[idx];\n            fx += (fr.x - m.frot_off_x);\n            fy += (fr.y - m.frot_off_y);\n        }\n\n        float2 dt_vc = use_vcol ? VC[idx] : float2(0.0f);\n        float dx_swim_rel = dt * fx;\n        float dy_swim_rel = dt * fy;\n        float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;\n        if (d2_swim > max_disp * max_disp) {\n            float sc = max_disp / sqrt(d2_swim);\n            dx_swim_rel *= sc; dy_swim_rel *= sc;\n        }\n        float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;\n        float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;\n        float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;\n        float dx = dx_swim_rel + dt_vc.x + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];\n        float dy = dy_swim_rel + dt_vc.y + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];\n        float d2_tot = dx * dx + dy * dy;\n        float hard_cap = 1.90f;\n        if (d2_tot > hard_cap * hard_cap) {\n            float sc = hard_cap / sqrt(d2_tot);\n            dx *= sc; dy *= sc;\n        }\n        D0[idx] = float2(dx, dy);\n        asx = neumaier_add(asx, m_cell * dx_swim_rel);\n        asy = neumaier_add(asy, m_cell * dy_swim_rel);\n        asm_m = neumaier_add(asm_m, m_cell);\n    }\n\n    s_sx[tid] = asx; s_sy[tid] = asy; s_s",
        @"m[tid] = asm_m;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]);\n            s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);\n            s_sm[tid] = neumaier_combine(s_sm[tid], s_sm[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n        float cm = s_sm[0].x + s_sm[0].y;\n        if (cm > 1e-9f) {\n            m.d_core_rel_x = (s_sx[0].x + s_sx[0].y) / cm;\n            m.d_core_rel_y = (s_sy[0].x + s_sy[0].y) / cm;\n        } else {\n            m.d_core_rel_x = 0.0f;\n            m.d_core_rel_y = 0.0f;\n        }\n        // Compute work_keep right here!\n        float vx_com = m.d_core_rel_x / dt;\n        float vy_com = m.d_core_rel_y / dt;\n        float v2_com = vx_com * vx_com + vy_com * vy_com;\n        m.last_swim_fwd = (m.has_heading != 0u) ? (vx_com * m.heading_x + vy_com * m.heading_y) : 0.0f;\n        float fin_sym_red = (m.has_expressed_prop && m.fin_eff > 1e-6f) ? (1.0f - 0.30f * m.fin_eff * max(0.0f, 1.0f - fabs(m.ell_yaw))) : 1.0f;\n        float cd_drag = (1.0f + 0.5f * m.shell_frac + 0.45f * m.form_ex + 2.5f * m.ell_yaw * m.ell_yaw) * fin_sym_red;\n        float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;\n        float rot_rate = m.has_rot ? (0.008f * u_turn * u_turn * (m.m_prop_tot / (m.m_loc_tot + 1e-6f))) : 0.0f;\n        float u_tc = (cfg.enable_tentacle != 0u) ? clamp(m.nn_out6, -1.0f, 1.0f) : 0.0f;\n        float tent_ext_rate = (cfg.enable_tentacle != 0u && u_tc > 0.05f && m.m_tent_tot > 1e-6f)\n            ? (0.004f * u_tc * u_tc * (m.m_tent_tot / (m.m_loc_tot + m.m_pas_tot + 1e-6f))) : 0.0f;\n        float work_frac = clamp((cfg.mu_move * cd_drag * v2_com + rot_rate + tent_ext_rate) * dt, 0.0f, 0.25f);\n        m.work_keep = 1.0f - work_frac;\n    }\n}\n\n// Non-core channels c = 1..n_ch-1 displacement\nstruct CflMetalSlotCh {\n    uint slot;\n    uint ch",
        @";\n};\n\nkernel void k_flow_disp_other(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalOrgMeta *metas [[buffer(1)]],\n    device const CflMetalSlotCh *items [[buffer(2)]],\n    device const float *buf_A [[buffer(3)]],\n    device const float *buf_U [[buffer(4)]],\n    device const float *buf_M_tilde_loc [[buffer(5)]],\n    device const float *buf_M_tilde_full [[buffer(6)]],\n    device const float2 *buf_gm_loc [[buffer(7)]],\n    device const float2 *buf_gm_full [[buffer(8)]],\n    device const float2 *buf_frot [[buffer(9)]],\n    device const float *w_u_bg_x [[buffer(10)]],\n    device const float *w_u_bg_y [[buffer(11)]],\n    device const float *w_B [[buffer(12)]],\n    device const float *w_B_wall_gx [[buffer(13)]],\n    device const float *w_B_wall_gy [[buffer(14)]],\n    device float2 *buf_disp [[buffer(15)]],\n    device const float2 *buf_vcol [[buffer(16)]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    uint x = gpos.x, y = gpos.y, item_idx = gpos.z;\n    uint T = cfg.T;\n    if (x >= T || y >= T) return;\n    const CflMetalSlotCh it = items[item_idx];\n    uint slot = it.slot, c = it.ch;\n    const CflMetalOrgMeta m = metas[slot];\n\n    uint ttot = cfg.ttot, maskT = cfg.maskT, N = cfg.world_N, maskN = cfg.maskN;\n    uint idx = y * T + x;\n    float m_cell = buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];\n    if (m_cell <= 1e-8f) {\n        buf_disp[(slot * CFL_MAX_CH + c) * ttot + idx] = float2(0.0f);\n        return;\n    }\n\n    bool is_pas = (m.organ_type[c] != 0u && m.organ_type[c] != 1u);\n    device const float *MT  = (is_pas ? buf_M_tilde_full : buf_M_tilde_loc) + slot * ttot;\n    device const float2 *GM = (is_pas ? buf_gm_full      : buf_gm_loc)      + slot * ttot;\n    device const float *Uc  = buf_U + (slot * CFL_MAX_CH + c) * ttot;\n\n    float th_eff = m.theta_A * cfg.theta_A_mult;\n    float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);\n    float alpha = 0.0f;\n    if (!cfg.disable_steric) {\n        float r = MT[idx] * inv_th;\n        alpha = (r >= 1.",
        @"0f) ? 1.0f : ((r > 0.0f) ? pow(r, m.n_steric) : 0.0f);\n    }\n\n    uint wx = (uint)(m.ox + (int)x) & maskN;\n    uint wy = (uint)(m.oy + (int)y) & maskN;\n    uint wi = wy * N + wx;\n    float mu_drag = 1.0f, fwx = 0.0f, fwy = 0.0f;\n    if (cfg.enable_reef) {\n        const bool is_reef_builder = (m.has_shell & 2u) != 0u;\n        float wall_coef = is_reef_builder ? 0.20f : -m.phi_bulk;\n        float bv = w_B[wi];\n        if (bv > cfg.B_crit) {\n            mu_drag = 1.0f / (1.0f + cfg.c_visc_reef * m.phi_bulk * (bv - cfg.B_crit));\n        }\n        fwx = wall_coef * cfg.kappa_wall * w_B_wall_gx[wi];\n        fwy = wall_coef * cfg.kappa_wall * w_B_wall_gy[wi];\n    }\n\n    float2 gu = sobel_u_at(Uc, x, y, T, maskT);\n    float2 gm = GM[idx];\n    float fscale = m.flow_scale * cfg.hd_scale;\n    float rscale = cfg.disable_steric ? 0.0f : (m.rep_scale * cfg.rep_scale_mult * cfg.hd_scale);\n    float mob = mu_drag * m.mu_pas * m.mu_hydro;\n    float fx = mob * ((1.0f - alpha) * fscale * gu.x - alpha * rscale * gm.x + fwx);\n    float fy = mob * ((1.0f - alpha) * fscale * gu.y - alpha * rscale * gm.y + fwy);\n    if (m.has_rot) {\n        float2 fr = buf_frot[slot * ttot + idx];\n        fx += (fr.x - m.frot_off_x);\n        fy += (fr.y - m.frot_off_y);\n    }\n    if (m.organ_type[c] == 8u && cfg.enable_tentacle != 0u && cfg.kappa_tent_ext > 0.0f) {\n        float u_tc = clamp(m.nn_out6, -1.0f, 1.0f);\n        if (fabs(u_tc) > 0.05f) {\n            float dxt = torus_delta_f((float)x, m.core_com_tx, (float)T);\n            float dyt = torus_delta_f((float)y, m.core_com_ty, (float)T);\n            float rt  = sqrt(dxt * dxt + dyt * dyt);\n            float R_t = clamp(m.R, 7.0f, 15.0f) * cfg.hd_scale;\n            float k_ext = mob * cfg.kappa_tent_ext * cfg.hd_scale;\n            if (u_tc > 0.0f) {\n                float reach = max(0.0f, 1.0f - rt / (1.85f * R_t));\n                float ux = (rt > 0.5f) ? (dxt / rt) : ((m.has_heading != 0u) ? m.heading_x : 1.0f);\n                float uy = (rt > 0.5",
        @"f) ? (dyt / rt) : ((m.has_heading != 0u) ? m.heading_y : 0.0f);\n                if (m.has_heading != 0u) {\n                    ux += 0.35f * m.heading_x;\n                    uy += 0.35f * m.heading_y;\n                    float un = sqrt(ux * ux + uy * uy);\n                    if (un > 1e-6f) { ux /= un; uy /= un; }\n                }\n                fx += k_ext * u_tc * reach * ux;\n                fy += k_ext * u_tc * reach * uy;\n            } else if (rt > 0.25f) {\n                float pull_in = min(1.0f, rt / (0.45f * R_t));\n                fx += k_ext * u_tc * pull_in * (dxt / rt);\n                fy += k_ext * u_tc * pull_in * (dyt / rt);\n            }\n        }\n    }\n\n    float2 dt_vc = (!cfg.disable_steric && m.has_col_pre != 0u) ? buf_vcol[slot * ttot + idx] : float2(0.0f);\n    float dt = cfg.dt, max_disp = cfg.max_disp;\n    float dx_swim_rel = dt * fx + (is_pas ? m.d_core_rel_x : 0.0f);\n    float dy_swim_rel = dt * fy + (is_pas ? m.d_core_rel_y : 0.0f);\n    float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;\n    if (d2_swim > max_disp * max_disp) {\n        float sc = max_disp / sqrt(d2_swim);\n        dx_swim_rel *= sc; dy_swim_rel *= sc;\n    }\n    float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;\n    float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;\n    float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;\n    float dx = dx_swim_rel + dt_vc.x + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];\n    float dy = dy_swim_rel + dt_vc.y + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];\n    float d2_tot = dx * dx + dy * dy;\n    float hard_cap = 1.90f;\n    if (d2_tot > hard_cap * hard_cap) {\n        float sc = hard_cap / sqrt(d2_tot);\n        dx *= sc; dy *= sc;\n    }\n    buf_disp[(slot * CFL_MAX_CH + c) * ttot + idx] = float2(dx, dy);\n}\n\n// Race-Free Gather-Based Conservative Reintegration (16x16 shared-memory tiled + closed-form box weight)!\nkernel void k_advect",
        @"_reintegrate_gather(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device const CflMetalSlotCh *items [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    device const float2 *buf_disp [[buffer(3)]],\n    device float *buf_A_next [[buffer(4)]],\n    uint3 tid [[thread_position_in_threadgroup]],\n    uint3 gid [[threadgroup_position_in_grid]],\n    uint3 gpos [[thread_position_in_grid]])\n{\n    threadgroup float sm_A[24 * 24];\n    threadgroup float2 sm_D[24 * 24];\n    threadgroup atomic_uint tg_any_mass;\n\n    const uint T = cfg.T;\n    const uint ttot = cfg.ttot, maskT = cfg.maskT;\n    const CflMetalSlotCh it = items[gid.z];\n    const uint ch_off = (it.slot * CFL_MAX_CH + it.ch) * ttot;\n    device const float *Ac = buf_A + ch_off;\n    device const float2 *Dc = buf_disp + ch_off;\n\n    const int base_x = (int)(gid.x * 16u);\n    const int base_y = (int)(gid.y * 16u);\n    const uint ltid = tid.y * 16u + tid.x;\n    if (ltid == 0u) atomic_store_explicit(&tg_any_mass, 0u, memory_order_relaxed);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    bool local_nonempty = false;\n    for (uint k = ltid; k < 576u; k += 256u) {\n        int ly = (int)(k / 24u) - 4;\n        int lx = (int)(k % 24u) - 4;\n        uint gx = (uint)(base_x + lx) & maskT;\n        uint gy = (uint)(base_y + ly) & maskT;\n        uint gidx = gy * T + gx;\n        float av = Ac[gidx];\n        sm_A[k] = av;\n        sm_D[k] = Dc[gidx];\n        if (av > 1e-8f) local_nonempty = true;\n    }\n    if (local_nonempty) atomic_store_explicit(&tg_any_mass, 1u, memory_order_relaxed);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    uint tx = gpos.x, ty = gpos.y;\n    if (tx >= T || ty >= T) return;\n\n    if (atomic_load_explicit(&tg_any_mass, memory_order_relaxed) == 0u) {\n        buf_A_next[ch_off + ty * T + tx] = 0.0f;\n        return;\n    }\n\n    const float s_reint = cfg.s_reint;\n    const float inv_2s = 1.0f / (2.0f * s_reint);\n    const int r_box = min(2, (int)ceil(s_reint + 0.5f));\n    const int rad_",
        @"s = (s_reint <= 0.59f) ? 3 : 4;\n    float sum = 0.0f;\n\n    for (int dy_s = -rad_s; dy_s <= rad_s; dy_s++) {\n        uint row_loc = (uint)((int)tid.y + 4 + dy_s) * 24u;\n        for (int dx_s = -rad_s; dx_s <= rad_s; dx_s++) {\n            uint s_loc = row_loc + (uint)((int)tid.x + 4 + dx_s);\n            float m_scat = sm_A[s_loc];\n            if (m_scat <= 1e-8f) continue;\n\n            float2 d = sm_D[s_loc];\n            int dcx = (int)floor(d.x + 0.5f);\n            int offx_i = -dx_s - dcx;\n            if (abs(offx_i) > r_box) continue;\n\n            int dcy = (int)floor(d.y + 0.5f);\n            int offy_i = -dy_s - dcy;\n            if (abs(offy_i) > r_box) continue;\n\n            float fx = d.x - (float)dcx;\n            float ox = (float)offx_i;\n            float ovx = min(fx + s_reint, ox + 0.5f) - max(fx - s_reint, ox - 0.5f);\n            if (ovx <= 0.0f) continue;\n\n            float fy = d.y - (float)dcy;\n            float oy = (float)offy_i;\n            float ovy = min(fy + s_reint, oy + 0.5f) - max(fy - s_reint, oy - 0.5f);\n            if (ovy <= 0.0f) continue;\n\n            sum += m_scat * (ovx * inv_2s) * (ovy * inv_2s);\n        }\n    }\n    buf_A_next[ch_off + ty * T + tx] = sum;\n}\n\n// Step 5b (work_frac) + Step 6 (4-px margin + decoupled max_local_mass cap) + A_next -> A + exact dH/dS/dRoundoff!\nkernel void k_post_reint_work_cap_margin(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    device const float *buf_A_next [[buffer(3)]],\n    device float *buf_A_out [[buffer(4)]], // same buffer as buf_A (read pre_scatter only from A? Wait: pass buf_A separate or read A first!)\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    // Note: buf_A == buf_A_out in-place is SAFE because each thread only reads/writes its own idx!\n    threadgroup float2 s_dH[256];\n    threadgroup float2 s_dS[",
        @"256];\n    threadgroup float2 s_dR[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;\n    const float work_keep = m.work_keep;\n    const bool apply_work = (1.0f - work_keep > 1e-9f);\n    const float mmax = cfg.max_local_mass;\n    const uint margin = 4u;\n    const float hs_fl = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;\n    const bool apply_peri = ((m.m_loc_tot + m.m_pas_tot) > 1.0f);\n    const float r_lim = 2.2f * clamp(m.R, 7.0f, 15.0f) * hs_fl;\n    const float ctx_p = m.core_com_tx, cty_p = m.core_com_ty;\n\n    float2 acc_dH = float2(0.0f);\n    float2 acc_dS = float2(0.0f);\n    float2 acc_pre = float2(0.0f);\n    float2 acc_post = float2(0.0f);\n\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        uint x = idx % T, y = idx / T;\n        bool in_margin = (y < margin || y >= T - margin || x < margin || x >= T - margin);\n        float peri_keep = 1.0f;\n        if (apply_peri) {\n            float dxp = torus_delta_f((float)x, ctx_p, (float)T);\n            float dyp = torus_delta_f((float)y, cty_p, (float)T);\n            float rr = sqrt(dxp * dxp + dyp * dyp);\n            if (rr > r_lim) {\n                float ex = (rr - r_lim) / r_lim;\n                float fl = clamp(0.030f * ex * ex * cfg.dt, 0.0f, 0.15f);\n                if (fl > 1e-7f) peri_keep = 1.0f - fl;\n            }\n        }\n\n        float vals[CFL_MAX_CH];\n        float m_loc = 0.0f, m_pas = 0.0f;\n        for (uint c = 0u; c < n_ch; c++) {\n            if (!m.organ_expressed[c]) { vals[c] = 0.0f; continue; }\n            uint off = (slot * CFL_MAX_CH + c) * ttot + idx;\n            float pre = buf_A[off];\n            float post = buf_A_next[off];\n            if (pre > 1e-8f) acc_pre = neumaier_add(acc_pre, pre);\n            acc_post = neumaier_add(acc_post, post);\n\n            float v = post;\n            if (peri_keep < 1.0f && v > 0.0f) {\n                float nv = v * peri_keep;\n                acc_dH = neumaier_a",
        @"dd(acc_dH, v - nv);\n                v = nv;\n            }\n            if (apply_work && v > 0.0f) {\n                float nv = v * work_keep;\n                acc_dH = neumaier_add(acc_dH, v - nv);\n                v = nv;\n            }\n            vals[c] = v;\n            if (!in_margin) {\n                uint tp = m.organ_type[c];\n                if (tp == 0u || tp == 1u) m_loc += v;\n                else                      m_pas += v;\n            }\n        }\n\n        if (in_margin) {\n            for (uint c = 0u; c < n_ch; c++) {\n                if (!m.organ_expressed[c]) continue;\n                if (vals[c] > 0.0f) {\n                    acc_dS = neumaier_add(acc_dS, vals[c]);\n                    vals[c] = 0.0f;\n                }\n            }\n        } else {\n            if (m_loc > mmax) {\n                float sc_cap = mmax / m_loc;\n                for (uint c = 0u; c < n_ch; c++) {\n                    if (!m.organ_expressed[c]) continue;\n                    uint tp = m.organ_type[c];\n                    if (tp != 0u && tp != 1u) continue;\n                    float old = vals[c];\n                    float nv = old * sc_cap;\n                    vals[c] = nv;\n                    acc_dS = neumaier_add(acc_dS, old - nv);\n                }\n                m_loc = mmax;\n            }\n            float pas_cap = max(0.0f, mmax - m_loc);\n            if (m_pas > pas_cap) {\n                float sc_cap = (m_pas > 1e-9f) ? (pas_cap / m_pas) : 0.0f;\n                for (uint c = 0u; c < n_ch; c++) {\n                    if (!m.organ_expressed[c]) continue;\n                    uint tp = m.organ_type[c];\n                    if (tp == 0u || tp == 1u) continue;\n                    float old = vals[c];\n                    float nv = old * sc_cap;\n                    vals[c] = nv;\n                    acc_dS = neumaier_add(acc_dS, old - nv);\n                }\n            }\n        }\n\n        for (uint c = 0u; c < n_ch; c++) {\n            if (!m.organ_expressed[c]) continue;\n     ",
        @"       buf_A_out[(slot * CFL_MAX_CH + c) * ttot + idx] = vals[c];\n        }\n    }\n\n    s_dH[tid] = acc_dH;\n    s_dS[tid] = acc_dS;\n    s_dR[tid] = neumaier_combine(acc_pre, float2(-acc_post.x, -acc_post.y));\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_dH[tid] = neumaier_combine(s_dH[tid], s_dH[tid + s]);\n            s_dS[tid] = neumaier_combine(s_dS[tid], s_dS[tid + s]);\n            s_dR[tid] = neumaier_combine(s_dR[tid], s_dR[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n        m.dH_org += (s_dH[0].x + s_dH[0].y);\n        m.dS_org += (s_dS[0].x + s_dS[0].y);\n        m.dRoundoff_org += (s_dR[0].x + s_dR[0].y);\n    }\n}\n\n// =========================================================================\n// 7. Pass B: Two-Phase Embryogenesis + Circular COM Recenter + Kinematics\n// =========================================================================\nkernel void k_passB_prep(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_mc[256];\n    threadgroup float tg_mc_val[CFL_MAX_CH];\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    const uint ttot = cfg.ttot, n_ch = m.n_ch;\n    for (uint c = 0u; c < n_ch; c++) {\n        float2 acc = float2(0.0f);\n        if (c == 0u || m.organ_expressed[c]) {\n            for (uint idx = tid; idx < ttot; idx += tg_size) {\n                acc = neumaier_add(acc, buf_A[(slot * CFL_MAX_CH + c) * ttot + idx]);\n            }\n        }\n        s_mc[tid] = acc;\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n            if (tid < s) s_mc[tid] = neumaier_combine(",
        @"s_mc[tid], s_mc[tid + s]);\n            threadgroup_barrier(mem_flags::mem_threadgroup);\n        }\n        if (tid == 0) {\n            tg_mc_val[c] = m.organ_expressed[c] ? (s_mc[0].x + s_mc[0].y) : 0.0f;\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n\n    if (tid == 0) {\n        float m_tot = 0.0f;\n        float mc_val[CFL_MAX_CH];\n        for (uint c = 0u; c < n_ch; c++) {\n            mc_val[c] = tg_mc_val[c];\n            m_tot += mc_val[c];\n        }\n        float hs2 = cfg.hd_scale * cfg.hd_scale;\n        bool any_diff = false;\n        if (n_ch > 1u && m_tot > 1e-6f) {\n            for (uint c = 1u; c < n_ch; c++) {\n                m.dev_rate[c] = 0.0f;\n                m.dev_phase1[c] = 0u;\n                if (!m.organ_expressed[c]) {\n                    if (m_tot >= m.dev_mass_thresh[c] * hs2) {\n                        m.organ_expressed[c] = 1u;\n                        m.organ_age[c] = 0;\n                    } else {\n                        continue;\n                    }\n                }\n                float mc = mc_val[c];\n                float target_m = m.fracs[c] * m_tot;\n                m.organ_age[c] += 1;\n                bool ph1 = (m.organ_age[c] <= (int)cfg.T_diff) || (mc < 0.05f * target_m);\n                if (!ph1 && mc >= 0.96f * target_m) continue;\n                if (mc >= target_m) continue;\n                float deficit = clamp((target_m - mc) / (target_m + 1.0f), 0.0f, 1.0f);\n                float rate = cfg.gamma_diff * cfg.dt * (0.25f + 0.75f * deficit);\n                m.dev_phase1[c] = ph1 ? 1u : 0u;\n                m.dev_rate[c] = rate;\n                any_diff = true;\n            }\n        }\n        m.dev_active = any_diff ? 1u : 0u;\n    }\n}\n\n// Differentiation kernel: reads buf_A (read-only), writes buf_A_next (only for dev_active orgs!)\n// Also reduces dH_org via per-threadgroup reduction? Dispatch 1 threadgroup per slot (256 threads) so dH_org is cleanly reduced!\nkernel void k_passB_diff(\n    constant CflMet",
        @"alCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    device float *buf_A_next [[buffer(3)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_dH[256];\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive || !m.dev_active) return;\n\n    const uint T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT, n_ch = m.n_ch;\n    const float R = m.R * cfg.hd_scale;\n    const float eps_d = cfg.diff_heat_tax;\n    const float ax_x = m.has_heading ? m.heading_x : m.embryo_axis_x;\n    const float ax_y = m.has_heading ? m.heading_y : m.embryo_axis_y;\n    const float base_ang = atan2(ax_y, ax_x);\n    const float ctx = m.core_com_tx, cty = m.core_com_ty;\n    const float sig_mask = 0.28f * R;\n    const float inv2s2 = 1.0f / (2.0f * sig_mask * sig_mask);\n    const float inv9 = 1.0f / 9.0f;\n\n    float2 acc_dH = float2(0.0f);\n\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        uint x = idx % T, y = idx / T;\n        uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;\n        uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;\n        uint i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;\n        uint i10 = y  * T + xm,                   i12 = y  * T + xp;\n        uint i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;\n\n        float v0 = buf_A[slot * CFL_MAX_CH * ttot + idx];\n        for (uint c = 1u; c < n_ch; c++) {\n            uint coff = (slot * CFL_MAX_CH + c) * ttot;\n            float ac_val = buf_A[coff + idx];\n            float rate = m.dev_rate[c];\n            if (rate > 0.0f && v0 > 1e-7f) {\n                float wm = 0.0f;\n                if (m.dev_phase1[c] != 0u) {\n                    float target_ang = base_ang + m.init_angle[c];\n                    float scx = ctx + cos(target_ang) * m.init_radius[c] * 0.72f * R;\n                    float scy = cty + sin(target_ang) * ",
        @"m.init_radius[c] * 0.72f * R;\n                    float dx = torus_delta_f((float)x, scx, (float)T);\n                    float dy = torus_delta_f((float)y, scy, (float)T);\n                    wm = exp(-(dx * dx + dy * dy) * inv2s2);\n                    if (wm < 0.02f) wm = 0.0f;\n                } else {\n                    device const float *AC = buf_A + coff;\n                    float sa = (AC[i00] + AC[i01] + AC[i02] +\n                                AC[i10] + ac_val  + AC[i12] +\n                                AC[i20] + AC[i21] + AC[i22]) * inv9;\n                    if (sa > 1e-6f) wm = sa / (sa + 0.05f);\n                }\n                if (wm > 0.0f) {\n                    float dm = rate * wm * v0;\n                    if (dm > 0.15f * v0) dm = 0.15f * v0;\n                    v0 -= dm;\n                    ac_val += (1.0f - eps_d) * dm;\n                    acc_dH = neumaier_add(acc_dH, eps_d * dm);\n                }\n            }\n            buf_A_next[coff + idx] = ac_val;\n        }\n        buf_A_next[slot * CFL_MAX_CH * ttot + idx] = v0;\n    }\n\n    s_dH[tid] = acc_dH;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) s_dH[tid] = neumaier_combine(s_dH[tid], s_dH[tid + s]);\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n        m.dH_org += (s_dH[0].x + s_dH[0].y);\n    }\n}\n\n// Compute circular COM of post-diff fields (from buf_A_next if dev_active else buf_A)\nkernel void k_recenter_com(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device const float *buf_A [[buffer(2)]],\n    device const float *buf_A_next [[buffer(3)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_mt[256];\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) retu",
        @"rn;\n\n    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;\n    const float two_pi_T = 2.0f * CFL_PI / (float)T;\n    device const float *src = m.dev_active ? buf_A_next : buf_A;\n\n    float2 acx = float2(0.0f), asx = float2(0.0f), acy = float2(0.0f), asy = float2(0.0f), amt = float2(0.0f);\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        float mp = 0.0f;\n        for (uint c = 0u; c < n_ch; c++) {\n            if (m.organ_expressed[c]) mp += src[(slot * CFL_MAX_CH + c) * ttot + idx];\n        }\n        if (mp <= 0.0f) continue;\n        uint x = idx % T, y = idx / T;\n        float cosx = cos((float)x * two_pi_T);\n        float sinx = sin((float)x * two_pi_T);\n        float cosy = cos((float)y * two_pi_T);\n        float siny = sin((float)y * two_pi_T);\n        acx = neumaier_add(acx, mp * cosx);\n        asx = neumaier_add(asx, mp * sinx);\n        acy = neumaier_add(acy, mp * cosy);\n        asy = neumaier_add(asy, mp * siny);\n        amt = neumaier_add(amt, mp);\n    }\n    s_cx[tid] = acx; s_sx[tid] = asx; s_cy[tid] = acy; s_sy[tid] = asy; s_mt[tid] = amt;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    for (uint s = tg_size >> 1; s > 0; s >>= 1) {\n        if (tid < s) {\n            s_cx[tid] = neumaier_combine(s_cx[tid], s_cx[tid + s]);\n            s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]);\n            s_cy[tid] = neumaier_combine(s_cy[tid], s_cy[tid + s]);\n            s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);\n            s_mt[tid] = neumaier_combine(s_mt[tid], s_mt[tid + s]);\n        }\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    if (tid == 0) {\n        float mtot = s_mt[0].x + s_mt[0].y;\n        int dx = 0, dy = 0;\n        if (mtot > 1e-12f) {\n            float ax = atan2(s_sx[0].x + s_sx[0].y, s_cx[0].x + s_cx[0].y);\n            if (ax < 0.0f) ax += 2.0f * CFL_PI;\n            float ay = atan2(s_sy[0].x + s_sy[0].y, s_cy[0].x + s_cy[0].y);\n            if (ay < 0.0f) ay += 2.0f * CFL_PI;\n          ",
        @"  int mx = ((int)rint(ax / two_pi_T)) & (int)cfg.maskT;\n            int my = ((int)rint(ay / two_pi_T)) & (int)cfg.maskT;\n            int halfT = (int)(T >> 1);\n            dx = mx - halfT;\n            if (dx >= halfT) dx -= (int)T;\n            if (dx < -halfT) dx += (int)T;\n            dy = my - halfT;\n            if (dy >= halfT) dy -= (int)T;\n            if (dy < -halfT) dy += (int)T;\n        }\n        m.recenter_dx = dx;\n        m.recenter_dy = dy;\n        m.ox = (m.ox + dx) & (int)cfg.maskN;\n        m.oy = (m.oy + dy) & (int)cfg.maskN;\n    }\n}\n\n// Shift post-diff fields into buf_A (if dev_active or dx!=0 or dy!=0; note if !dev_active && dx==0 && dy==0, buf_A already holds it!)\n//Wait: if !dev_active && (dx != 0 || dy != 0), we must NOT read/write buf_A in-place! So copy buf_A -> buf_A_next first or let k_recenter_shift read buf_A_next when dev_active, and if !dev_active && (dx!=0||dy!=0) copy to buf_A_next in a small pass or always copy buf_A -> buf_A_next when !dev_active && (dx!=0||dy!=0)!\n// Even simpler: in k_recenter_com, if !m.dev_active && (dx != 0 || dy != 0), copy buf_A -> buf_A_next right inside k_recenter_com before barrier? No, after dx/dy is known!\n// Let's just have k_recenter_copy_if_needed (only copies when !dev_active && (dx!=0||dy!=0)), OR in k_recenter_com after computing dx/dy, if (!m.dev_active && (dx!=0||dy!=0)) copy buf_A -> buf_A_next! Wait: all threads in threadgroup know dx/dy via shared memory!\nkernel void k_recenter_shift_and_kin(\n    constant CflMetalCfg &cfg [[buffer(0)]],\n    device CflMetalOrgMeta *metas [[buffer(1)]],\n    device float *buf_A [[buffer(2)]],\n    device float *buf_A_next [[buffer(3)]],\n    uint tid [[thread_index_in_threadgroup]],\n    uint tg_size [[threads_per_threadgroup]],\n    uint slot [[threadgroup_position_in_grid]])\n{\n    threadgroup float2 s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_m[256];\n\n    device CflMetalOrgMeta &m = metas[slot];\n    if (!m.alive) return;\n\n    const uint T = cfg.T, ttot = cfg.ttot, ",
        @"maskT = cfg.maskT, n_ch = m.n_ch;\n    const int dx = m.recenter_dx, dy = m.recenter_dy;\n    const bool shifted = (dx != 0 || dy != 0);\n\n    if (!m.dev_active && shifted) {\n        for (uint idx = tid; idx < ttot; idx += tg_size) {\n            for (uint c = 0u; c < n_ch; c++) {\n                uint off = (slot * CFL_MAX_CH + c) * ttot + idx;\n                buf_A_next[off] = buf_A[off];\n            }\n        }\n        threadgroup_barrier(mem_flags::mem_device);\n    }\n\n    const bool write_A = (m.dev_active != 0u) || shifted;\n    device const float *src = write_A ? buf_A_next : buf_A;\n\n    const float two_pi_T = 2.0f * CFL_PI / (float)T;\n    float2 t_cx = float2(0), t_sx = float2(0), t_cy = float2(0), t_sy = float2(0), t_m = float2(0);\n    float2 c_cx = float2(0), c_sx = float2(0), c_cy = float2(0), c_sy = float2(0), c_m = float2(0);\n    float2 p_cx = float2(0), p_sx = float2(0), p_cy = float2(0), p_sy = float2(0), p_m = float2(0);\n    float2 e_cx = float2(0), e_sx = float2(0), e_cy = float2(0), e_sy = float2(0), e_m = float2(0);\n\n    for (uint idx = tid; idx < ttot; idx += tg_size) {\n        uint x = idx % T, y = idx / T;\n        uint sx = (uint)((int)x + dx) & maskT;\n        uint sy = (uint)((int)y + dy) & maskT;\n        uint sidx = sy * T + sx;\n\n        float cosx = cos((float)x * two_pi_T);\n        float sinx = sin((float)x * two_pi_T);\n        float cosy = cos((float)y * two_pi_T);\n        float siny = sin((float)y * two_pi_T);\n\n        for (uint c = 0u; c < n_ch; c++) {\n            float v = src[(slot * CFL_MAX_CH + c) * ttot + sidx];\n            if (write_A) {\n                buf_A[(slot * CFL_MAX_CH + c) * ttot + idx] = v;\n            }\n            if (!m.organ_expressed[c] || v <= 0.0f) continue;\n\n            t_m  = neumaier_add(t_m, v);\n            t_cx = neumaier_add(t_cx, v * cosx);\n            t_sx = neumaier_add(t_sx, v * sinx);\n            t_cy = neumaier_add(t_cy, v * cosy);\n            t_sy = neumaier_add(t_sy, v * siny);\n\n            uint tp = m.orga",
        @"n_type[c];\n            if (tp == 0u) {\n                c_m  = neumaier_add(c_m, v);\n                c_cx = neumaier_add(c_cx, v * cosx);\n                c_sx = neumaier_add(c_sx, v * sinx);\n                c_cy = neumaier_add(c_cy, v * cosy);\n                c_sy = neumaier_add(c_sy, v * siny);\n            } else if (tp == 1u) {\n                p_m  = neumaier_add(p_m, v);\n                p_cx = neumaier_add(p_cx, v * cosx);\n                p_sx = neumaier_add(p_sx, v * sinx);\n                p_cy = neumaier_add(p_cy, v * cosy);\n                p_sy = neumaier_add(p_sy, v * siny);\n            } else if (tp == 3u) {\n                e_m  = neumaier_add(e_m, v);\n                e_cx = neumaier_add(e_cx, v * cosx);\n                e_sx = neumaier_add(e_sx, v * sinx);\n                e_cy = neumaier_add(e_cy, v * cosy);\n                e_sy = neumaier_add(e_sy, v * siny);\n            }\n        }\n    }\n\n    #define REDUCE_KIN_GROUP(gx, gsx, gy, gsy, gm, out_cx, out_sx, out_cy, out_sy, out_m) \\\n        s_cx[tid] = (gx); s_sx[tid] = (gsx); s_cy[tid] = (gy); s_sy[tid] = (gsy); s_m[tid] = (gm); \\\n        threadgroup_barrier(mem_flags::mem_threadgroup); \\\n        for (uint s = tg_size >> 1; s > 0; s >>= 1) { \\\n            if (tid < s) { \\\n                s_cx[tid] = neumaier_combine(s_cx[tid], s_cx[tid + s]); \\\n                s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]); \\\n                s_cy[tid] = neumaier_combine(s_cy[tid], s_cy[tid + s]); \\\n                s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]); \\\n                s_m[tid]  = neumaier_combine(s_m[tid],  s_m[tid + s]); \\\n            } \\\n            threadgroup_barrier(mem_flags::mem_threadgroup); \\\n        } \\\n        if (tid == 0) { \\\n            (out_cx) = s_cx[0].x + s_cx[0].y; \\\n            (out_sx) = s_sx[0].x + s_sx[0].y; \\\n            (out_cy) = s_cy[0].x + s_cy[0].y; \\\n            (out_sy) = s_sy[0].x + s_sy[0].y; \\\n            (out_m)  = s_m[0].x  + s_m[0].y; \\\n        } \\\n        threadg",
        @"roup_barrier(mem_flags::mem_threadgroup);\n\n    REDUCE_KIN_GROUP(t_cx, t_sx, t_cy, t_sy, t_m, m.tot_cx, m.tot_sx, m.tot_cy, m.tot_sy, m.m_tot_post)\n    REDUCE_KIN_GROUP(c_cx, c_sx, c_cy, c_sy, c_m, m.cor_cx, m.cor_sx, m.cor_cy, m.cor_sy, m.m_cor_post)\n    REDUCE_KIN_GROUP(p_cx, p_sx, p_cy, p_sy, p_m, m.prp_cx, m.prp_sx, m.prp_cy, m.prp_sy, m.m_prp_post)\n    REDUCE_KIN_GROUP(e_cx, e_sx, e_cy, e_sy, e_m, m.eye_cx, m.eye_sx, m.eye_cy, m.eye_sy, m.m_eye_post)\n    #undef REDUCE_KIN_GROUP\n}\n"
    ] componentsJoinedByString:@""];
}

static NSString *cfl_load_kernel_source(void) {
    NSArray<NSString *> *paths = @[
        @"src/cfl_kernels.metal",
        @"../src/cfl_kernels.metal",
        @"../../src/cfl_kernels.metal"
    ];
    for (NSString *p in paths) {
        NSError *err = nil;
        NSString *s = [NSString stringWithContentsOfFile:p encoding:NSUTF8StringEncoding error:&err];
        if (s != nil && s.length > 0) {
            return s;
        }
    }
    return cfl_embedded_kernel_source();
}

// =========================================================================
// ARC Objective-C Implementation Object
// =========================================================================
@interface CflMetalCtxImpl : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    id<MTLComputePipelineState> pso_fft_row_fwd_r2c;
    id<MTLComputePipelineState> pso_fft_row_c2c;
    id<MTLComputePipelineState> pso_fft_col_c2c;
    id<MTLComputePipelineState> pso_fft_col_inv_grow_U;

    id<MTLComputePipelineState> pso_zero_occ;
    id<MTLComputePipelineState> pso_stepA_dust_and_mass;
    id<MTLComputePipelineState> pso_apply_m2_asym;
    id<MTLComputePipelineState> pso_eval_oriented_kernel;
    id<MTLComputePipelineState> pso_copy_built_kernels;
    id<MTLComputePipelineState> pso_zero_U;
    id<MTLComputePipelineState> pso_convolve_mul;
    id<MTLComputePipelineState> pso_accum_to_core_U;
    id<MTLComputePipelineState> pso_pprop_mul;
    id<MTLComputePipelineState> pso_pprop_max;
    id<MTLComputePipelineState> pso_passive_fields_and_seg;

    id<MTLComputePipelineState> pso_mark_jaw_reach;
    id<MTLComputePipelineState> pso_steric_pre;
    id<MTLComputePipelineState> pso_smooth_gauss3_pass1;
    id<MTLComputePipelineState> pso_smooth_gauss3_pass2_tilde;
    id<MTLComputePipelineState> pso_sobel_steric;
    id<MTLComputePipelineState> pso_smooth_gauss3_pass2_col;
    id<MTLComputePipelineState> pso_sobel_col;
    id<MTLComputePipelineState> pso_frot_com_and_compute;

    id<MTLComputePipelineState> pso_flow_disp_core;
    id<MTLComputePipelineState> pso_flow_disp_other;
    id<MTLComputePipelineState> pso_advect_reintegrate_gather;
    id<MTLComputePipelineState> pso_post_reint_work_cap_margin;

    id<MTLComputePipelineState> pso_passB_prep;
    id<MTLComputePipelineState> pso_passB_diff;
    id<MTLComputePipelineState> pso_recenter_com;
    id<MTLComputePipelineState> pso_recenter_shift_and_kin;

    // Unified StorageModeShared buffers
    id<MTLBuffer> buf_cfg;
    id<MTLBuffer> buf_metas;
    id<MTLBuffer> buf_A;
    id<MTLBuffer> buf_A_next;
    id<MTLBuffer> buf_U;
    id<MTLBuffer> buf_A_hat;      // also aliased as buf_disp after FFTs
    id<MTLBuffer> buf_tmp_hat;    // also aliased as buf_o_tmp in step 4
    id<MTLBuffer> buf_K_self;
    id<MTLBuffer> buf_K_fc;
    id<MTLBuffer> buf_K_tc;
    id<MTLBuffer> buf_Kpol;

    id<MTLBuffer> buf_M_loc;
    id<MTLBuffer> buf_M_own;
    id<MTLBuffer> buf_M_sh;
    id<MTLBuffer> buf_M_gang;
    id<MTLBuffer> buf_M_tilde_loc;
    id<MTLBuffer> buf_M_tilde_full;
    id<MTLBuffer> buf_o_eff;
    id<MTLBuffer> buf_col_pre;
    id<MTLBuffer> buf_vcol;
    id<MTLBuffer> buf_gm_loc;
    id<MTLBuffer> buf_gm_full;
    id<MTLBuffer> buf_frot;
    id<MTLBuffer> buf_jaw_mask;
    id<MTLBuffer> buf_occ;

    id<MTLBuffer> buf_u_bg_x;
    id<MTLBuffer> buf_u_bg_y;
    id<MTLBuffer> buf_B;
    id<MTLBuffer> buf_B_wall_gx;
    id<MTLBuffer> buf_B_wall_gy;

    id<MTLBuffer> buf_fft_tile_idx;
    id<MTLBuffer> buf_identity_idx;
    id<MTLBuffer> buf_conv_items;
    id<MTLBuffer> buf_ker_items;
    id<MTLBuffer> buf_tc_map;
    id<MTLBuffer> buf_pprop_slots;
    id<MTLBuffer> buf_slot_to_pprop;
    id<MTLBuffer> buf_slot_ch_other;
    id<MTLBuffer> buf_slot_ch_all;
    id<MTLBuffer> buf_biting_slots;
    id<MTLBuffer> buf_nbrs;

    uint32_t max_slots;
    uint32_t T;
    uint32_t log2T;
    uint32_t ttot;
    uint32_t world_N;
    uint32_t wtot;
    uint32_t nbr_cap;
    uint32_t max_ker_items;
    int *last_id;
    char dev_name[256];
}
@end

@implementation CflMetalCtxImpl
- (void)dealloc {
    free(last_id);
    last_id = NULL;
}
@end

struct CflMetalCtx {
    void *impl;
};

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, NSError **err) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[cfl_metal] Missing Metal kernel function: %s\n", name.UTF8String);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:err];
    if (!pso) {
        fprintf(stderr, "[cfl_metal] Failed PSO %s: %s\n", name.UTF8String, (*err).localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

CflMetalCtx *cfl_metal_create(const CflWorld *w, int *out_err) {
    if (out_err) *out_err = 0;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            if (out_err) *out_err = -1;
            return NULL;
        }
        NSString *src = cfl_load_kernel_source();
        if (!src) {
            fprintf(stderr, "[cfl_metal] Could not locate src/cfl_kernels.metal\n");
            if (out_err) *out_err = -2;
            return NULL;
        }
        NSError *err = nil;
        MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
        copts.preprocessorMacros = @{ @"CFL_MAX_CH": @(CFL_MAX_CH) };
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:copts error:&err];
        if (!lib) {
            fprintf(stderr, "[cfl_metal] Metal compile error: %s\n", err.localizedDescription.UTF8String);
            if (out_err) *out_err = -2;
            return NULL;
        }

        CflMetalCtxImpl *obj = [[CflMetalCtxImpl alloc] init];
        obj->device = dev;
        obj->queue = [dev newCommandQueue];
        obj->library = lib;
        snprintf(obj->dev_name, sizeof(obj->dev_name), "%s", dev.name.UTF8String);

        #define LOAD_PSO(field, kname) \
            obj->field = make_pso(dev, lib, kname, &err); \
            if (!obj->field) { if (out_err) *out_err = -2; return NULL; }

        LOAD_PSO(pso_fft_row_fwd_r2c, @"k_fft2d_row_fwd_r2c");
        LOAD_PSO(pso_fft_row_c2c, @"k_fft2d_row_c2c");
        LOAD_PSO(pso_fft_col_c2c, @"k_fft2d_col_c2c");
        LOAD_PSO(pso_fft_col_inv_grow_U, @"k_fft2d_col_inv_grow_U");

        LOAD_PSO(pso_zero_occ, @"k_zero_occ");
        LOAD_PSO(pso_stepA_dust_and_mass, @"k_stepA_dust_and_mass");
        LOAD_PSO(pso_apply_m2_asym, @"k_apply_m2_asym");
        LOAD_PSO(pso_eval_oriented_kernel, @"k_eval_oriented_kernel");
        LOAD_PSO(pso_copy_built_kernels, @"k_copy_built_kernels");
        LOAD_PSO(pso_zero_U, @"k_zero_U");
        LOAD_PSO(pso_convolve_mul, @"k_convolve_mul");
        LOAD_PSO(pso_accum_to_core_U, @"k_accum_to_core_U");
        LOAD_PSO(pso_pprop_mul, @"k_pprop_mul");
        LOAD_PSO(pso_pprop_max, @"k_pprop_max");
        LOAD_PSO(pso_passive_fields_and_seg, @"k_passive_fields_and_seg");

        LOAD_PSO(pso_mark_jaw_reach, @"k_mark_jaw_reach");
        LOAD_PSO(pso_steric_pre, @"k_steric_pre");
        LOAD_PSO(pso_smooth_gauss3_pass1, @"k_smooth_gauss3_pass1");
        LOAD_PSO(pso_smooth_gauss3_pass2_tilde, @"k_smooth_gauss3_pass2_tilde");
        LOAD_PSO(pso_sobel_steric, @"k_sobel_steric");
        LOAD_PSO(pso_smooth_gauss3_pass2_col, @"k_smooth_gauss3_pass2_col");
        LOAD_PSO(pso_sobel_col, @"k_sobel_col");
        LOAD_PSO(pso_frot_com_and_compute, @"k_frot_com_and_compute");

        LOAD_PSO(pso_flow_disp_core, @"k_flow_disp_core");
        LOAD_PSO(pso_flow_disp_other, @"k_flow_disp_other");
        LOAD_PSO(pso_advect_reintegrate_gather, @"k_advect_reintegrate_gather");
        LOAD_PSO(pso_post_reint_work_cap_margin, @"k_post_reint_work_cap_margin");

        LOAD_PSO(pso_passB_prep, @"k_passB_prep");
        LOAD_PSO(pso_passB_diff, @"k_passB_diff");
        LOAD_PSO(pso_recenter_com, @"k_recenter_com");
        LOAD_PSO(pso_recenter_shift_and_kin, @"k_recenter_shift_and_kin");
        #undef LOAD_PSO

        uint32_t max_slots = (uint32_t)w->max_orgs;
        uint32_t T = CFL_TILE_SIZE;
        uint32_t log2T = CFL_TILE_LOG2;
        uint32_t ttot = T * T;
        uint32_t world_N = (uint32_t)w->p.N;
        uint32_t wtot = world_N * world_N;

        obj->max_slots = max_slots;
        obj->T = T;
        obj->log2T = log2T;
        obj->ttot = ttot;
        obj->world_N = world_N;
        obj->wtot = wtot;
        obj->nbr_cap = max_slots * 64u;
        if (obj->nbr_cap < 1024u) obj->nbr_cap = 1024u;
        obj->max_ker_items = max_slots * CFL_MAX_CH * 3u;
        obj->last_id = calloc(max_slots, sizeof(int));

        MTLResourceOptions opts = MTLResourceStorageModeShared;
        #define MKBUF(field, bytes) \
            obj->field = [dev newBufferWithLength:(bytes) options:opts]; \
            if (!obj->field) { if (out_err) *out_err = -3; return NULL; }

        size_t sz_slot_ch_f = (size_t)max_slots * CFL_MAX_CH * ttot * sizeof(float);
        size_t sz_slot_ch_c = (size_t)max_slots * CFL_MAX_CH * ttot * 2 * sizeof(float);
        uint32_t max_tmp_tiles = max_slots * CFL_MAX_CH;
        size_t sz_tmp_hat_c = (size_t)max_tmp_tiles * ttot * 2 * sizeof(float);
        size_t sz_slot_c5_c = (size_t)max_slots * (CFL_MAX_CH - 1) * ttot * 2 * sizeof(float);
        size_t sz_slot_f    = (size_t)max_slots * ttot * sizeof(float);
        size_t sz_slot_c    = (size_t)max_slots * ttot * 2 * sizeof(float);

        MKBUF(buf_cfg, sizeof(CflMetalCfg));
        MKBUF(buf_metas, (size_t)max_slots * sizeof(CflMetalOrgMeta));
        MKBUF(buf_A, sz_slot_ch_f);
        MKBUF(buf_A_next, sz_slot_ch_f);
        MKBUF(buf_U, sz_slot_ch_f);
        MKBUF(buf_A_hat, sz_slot_ch_c);
        MKBUF(buf_tmp_hat, sz_tmp_hat_c);
        MKBUF(buf_K_self, sz_slot_ch_c);
        MKBUF(buf_K_fc, sz_slot_c5_c);
        MKBUF(buf_K_tc, sz_slot_c5_c);
        MKBUF(buf_Kpol, (size_t)ttot * 2 * sizeof(float));

        MKBUF(buf_M_loc, sz_slot_f);
        MKBUF(buf_M_own, sz_slot_f);
        MKBUF(buf_M_sh, sz_slot_f);
        MKBUF(buf_M_gang, sz_slot_f);
        MKBUF(buf_M_tilde_loc, sz_slot_f);
        MKBUF(buf_M_tilde_full, sz_slot_f);
        MKBUF(buf_o_eff, sz_slot_f);
        MKBUF(buf_col_pre, sz_slot_f);
        MKBUF(buf_vcol, sz_slot_c);
        MKBUF(buf_gm_loc, sz_slot_c);
        MKBUF(buf_gm_full, sz_slot_c);
        MKBUF(buf_frot, sz_slot_c);
        MKBUF(buf_jaw_mask, (size_t)max_slots * ttot);
        MKBUF(buf_occ, (size_t)wtot * sizeof(uint32_t));

        MKBUF(buf_u_bg_x, (size_t)wtot * sizeof(float));
        MKBUF(buf_u_bg_y, (size_t)wtot * sizeof(float));
        MKBUF(buf_B, (size_t)wtot * sizeof(float));
        MKBUF(buf_B_wall_gx, (size_t)wtot * sizeof(float));
        MKBUF(buf_B_wall_gy, (size_t)wtot * sizeof(float));

        MKBUF(buf_fft_tile_idx, (size_t)max_slots * CFL_MAX_CH * sizeof(uint32_t));
        MKBUF(buf_identity_idx, (size_t)max_slots * CFL_MAX_CH * 3 * sizeof(uint32_t));
        MKBUF(buf_conv_items, (size_t)max_slots * (3u * CFL_MAX_CH) * sizeof(CflMetalConvItem));
        MKBUF(buf_ker_items, (size_t)max_slots * CFL_MAX_CH * 3 * sizeof(CflMetalKerBuildItem));
        MKBUF(buf_tc_map, (size_t)max_slots * CFL_MAX_CH * sizeof(uint32_t));
        MKBUF(buf_pprop_slots, (size_t)max_slots * sizeof(uint32_t));
        MKBUF(buf_slot_to_pprop, (size_t)max_slots * sizeof(uint32_t));
        MKBUF(buf_slot_ch_other, (size_t)max_slots * CFL_MAX_CH * sizeof(CflMetalSlotCh));
        MKBUF(buf_slot_ch_all, (size_t)max_slots * CFL_MAX_CH * sizeof(CflMetalSlotCh));
        MKBUF(buf_biting_slots, (size_t)max_slots * sizeof(uint32_t));
        MKBUF(buf_nbrs, (size_t)obj->nbr_cap * sizeof(CflMetalNbr));
        #undef MKBUF

        uint32_t *id_ptr = (uint32_t *)obj->buf_identity_idx.contents;
        for (uint32_t i = 0; i < max_slots * CFL_MAX_CH * 3u; i++) id_ptr[i] = i;

        CflMetalCtx *ctx = calloc(1, sizeof(CflMetalCtx));
        ctx->impl = (__bridge_retained void *)obj;
        cfl_metal_upload_all(ctx, w);
        return ctx;
    }
}

void cfl_metal_destroy(CflMetalCtx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        CflMetalCtxImpl *obj = (__bridge_transfer CflMetalCtxImpl *)ctx->impl;
        (void)obj;
    }
    free(ctx);
}

const char *cfl_metal_device_name(const CflMetalCtx *ctx) {
    if (!ctx) return "none";
    CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
    return obj->dev_name;
}

static void sync_cfg(CflMetalCtxImpl *obj, const CflWorld *w) {
    CflMetalCfg *cfg = (CflMetalCfg *)obj->buf_cfg.contents;
    memset(cfg, 0, sizeof(*cfg));
    cfg->T = obj->T;
    cfg->log2T = obj->log2T;
    cfg->ttot = obj->ttot;
    cfg->maskT = obj->T - 1u;
    cfg->world_N = (uint32_t)w->p.N;
    cfg->maskN = (uint32_t)(w->p.N - 1);
    cfg->n_slots = (uint32_t)w->max_orgs;
    cfg->dt = w->p.dt;
    cfg->s_reint = w->p.s_reint;
    cfg->max_disp = w->p.max_disp;
    cfg->max_local_mass = w->p.max_local_mass;
    cfg->mu_move = w->p.mu_move;
    cfg->c_pas = w->p.c_pas;
    cfg->kappa_sh = w->p.kappa_sh;
    cfg->beta_seg = w->p.beta_seg;
    cfg->kappa_turn = w->p.kappa_turn;
    cfg->max_rot_disp = w->p.max_rot_disp;
    cfg->heading_min_dipole = w->p.heading_min_dipole;
    cfg->shell_drag_mult = w->p.shell_drag_mult;
    cfg->c_visc_reef = w->p.c_visc_reef;
    cfg->B_crit = w->p.B_crit;
    cfg->kappa_wall = w->p.kappa_wall;
    cfg->gamma_diff = w->p.gamma_diff;
    cfg->diff_heat_tax = w->p.diff_heat_tax;
    cfg->delta_kin = w->p.delta_kin;
    cfg->T_diff = (uint32_t)w->p.T_diff;
    cfg->disable_steric = w->p.disable_steric ? 1u : 0u;
    cfg->enable_reef = w->p.enable_reef ? 1u : 0u;
    cfg->hd_scale = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    cfg->rep_scale_mult = (w->p.rep_scale_mult > 0.0f) ? w->p.rep_scale_mult : 1.0f;
    cfg->theta_A_mult = (w->p.theta_A_mult > 0.0f) ? w->p.theta_A_mult : 1.0f;
    cfg->smooth_steric_field = w->p.smooth_steric_field ? 1u : 0u;
    cfg->k_col = w->p.k_col;
    cfg->col_a_thresh = w->p.col_a_thresh;
    cfg->col_max_frac = w->p.col_max_frac;
    cfg->mitosis_asym_eps = w->p.mitosis_asym_eps;
    cfg->step_count = (uint32_t)w->step_count;
    cfg->enable_pde_mitosis = w->p.enable_pde_mitosis ? 1u : 0u;
    cfg->T_mat = (uint32_t)w->p.T_mat;
    int shock_q = -1;
    int shock_type = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                                    w->p.shock_period, w->p.shock_dur, &shock_q);
    cfg->u_bg_scale = (shock_type == SHOCK_STORM && w->p.storm_mult > 1.0f) ? w->p.storm_mult : 1.0f;
    cfg->enable_hydro_shape = w->p.enable_hydro_shape ? 1u : 0u;
    cfg->kappa_yaw = w->p.kappa_yaw;
    cfg->k_form = w->p.k_form;
    cfg->enable_fin = w->p.enable_fin ? 1u : 0u;
    cfg->enable_tentacle = w->p.enable_tentacle ? 1u : 0u;
    cfg->kappa_tent_ext = w->p.kappa_tent_ext;
}

int cfl_metal_upload_world_env(CflMetalCtx *ctx, const CflWorld *w) {
    CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
    sync_cfg(obj, w);
    size_t wbytes = (size_t)obj->wtot * sizeof(float);
    memcpy(obj->buf_u_bg_x.contents, w->u_bg_x, wbytes);
    memcpy(obj->buf_u_bg_y.contents, w->u_bg_y, wbytes);
    memcpy(obj->buf_B.contents, w->B, wbytes);
    memcpy(obj->buf_B_wall_gx.contents, w->B_wall_gx, wbytes);
    memcpy(obj->buf_B_wall_gy.contents, w->B_wall_gy, wbytes);
    interleave_cplx(w->Kpol_tile_re, w->Kpol_tile_im, (float *)obj->buf_Kpol.contents, obj->ttot);
    return 0;
}

int cfl_metal_upload_orgs(CflMetalCtx *ctx, const CflWorld *w, bool upload_kernels) {
    CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
    sync_cfg(obj, w);

    CflMetalOrgMeta *metas = (CflMetalOrgMeta *)obj->buf_metas.contents;
    float *buf_A = (float *)obj->buf_A.contents;
    float *buf_K_self = (float *)obj->buf_K_self.contents;
    float *buf_K_fc = (float *)obj->buf_K_fc.contents;
    float *buf_K_tc = (float *)obj->buf_K_tc.contents;
    const uint32_t ttot = obj->ttot;

    for (uint32_t s = 0; s < obj->max_slots; s++) {
        const CflOrg *org = &w->orgs[s];
        CflMetalOrgMeta *m = &metas[s];
        if (!org->alive) {
            m->alive = 0u;
            obj->last_id[s] = 0;
            continue;
        }
        bool new_org = (obj->last_id[s] != org->id);
        m->alive = 1u;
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

        float fracs[CFL_MAX_CH];
        compute_target_fractions_m(&org->genome, fracs);

        uint32_t has_prop = 0u, has_pas = 0u, has_pred = 0u;
        for (int c = 0; c < org->genome.n_ch; c++) {
            const CflOrganSpec *os = &org->genome.organs[c];
            m->organ_expressed[c] = org->organ_expressed[c] ? 1u : 0u;
            m->organ_age[c] = (int32_t)org->organ_age[c];
            m->organ_type[c] = (uint32_t)os->type;
            m->gland_rx[c] = (int32_t)os->gland_rx;
            m->k_self[c] = pack_kspec(&os->k_self);
            m->k_fc[c] = pack_kspec(&os->k_from_core);
            m->k_tc[c] = pack_kspec(&os->k_to_core);
            m->h_from_prop[c] = os->h_from_prop;
            m->h_bilat[c] = os->h_bilat;
            m->asym_a1[c] = os->asym_a1;
            m->asym_a2[c] = os->asym_a2;
            m->dev_mass_thresh[c] = os->dev_mass_thresh;
            m->fracs[c] = fracs[c];
            m->init_angle[c] = os->init_angle;
            m->init_radius[c] = os->init_radius;

            if (c >= 1 && org->organ_expressed[c]) {
                if (os->type == ORG_PROPULSOR) has_prop = 1u;
                else has_pas = 1u;
                if (os->type == ORG_GLAND && os->gland_rx == RX_PRED) has_pred = 1u;
            }
            if (org->A[c] && (c == 0 || org->organ_expressed[c])) {
                memcpy(buf_A + (s * CFL_MAX_CH + (uint32_t)c) * ttot, org->A[c], (size_t)ttot * sizeof(float));
            } else {
                memset(buf_A + (s * CFL_MAX_CH + (uint32_t)c) * ttot, 0, (size_t)ttot * sizeof(float));
            }
            if (upload_kernels || new_org) {
                if (org->K_self_re[c] && org->K_self_im[c]) {
                    interleave_cplx(org->K_self_re[c], org->K_self_im[c],
                                    buf_K_self + (s * CFL_MAX_CH + (uint32_t)c) * ttot * 2u, ttot);
                }
                if (c >= 1 && org->K_from_core_re[c] && org->K_from_core_im[c]) {
                    interleave_cplx(org->K_from_core_re[c], org->K_from_core_im[c],
                                    buf_K_fc + (s * (CFL_MAX_CH - 1u) + (uint32_t)(c - 1)) * ttot * 2u, ttot);
                }
                if (c >= 1 && os->type == ORG_PROPULSOR && org->K_to_core_re[c] && org->K_to_core_im[c]) {
                    interleave_cplx(org->K_to_core_re[c], org->K_to_core_im[c],
                                    buf_K_tc + (s * (CFL_MAX_CH - 1u) + (uint32_t)(c - 1)) * ttot * 2u, ttot);
                }
            }
        }

        m->has_expressed_prop = has_prop;
        m->has_expressed_pas = has_pas;
        m->nn_out0 = org->nn_out[0];
        m->nn_out1 = org->nn_out[1];
        m->nn_out2 = org->nn_out[2];
        m->nn_out6 = org->nn_out[6];
        m->grapple_dx = org->grapple_dx;
        m->grapple_dy = org->grapple_dy;
        m->anchor_damp = (org->anchor_damp > 0.0f && org->anchor_damp <= 1.0f) ? org->anchor_damp : 1.0f;
        m->embryo_axis_x = org->embryo_axis_x;
        m->embryo_axis_y = org->embryo_axis_y;
        m->heading_x = org->heading_x;
        m->heading_y = org->heading_y;
        m->has_heading = org->has_heading ? 1u : 0u;
        m->core_com_tx = org->core_com_tx;
        m->core_com_ty = org->core_com_ty;
        m->kernels_dirty = org->kernels_dirty ? 1u : 0u;
        m->has_oriented_kernels = org->has_oriented_kernels ? 1u : 0u;
        m->last_kernel_heading_ang = org->last_kernel_heading_ang;

        float u_bite = clampf_m(0.50f + 0.50f * org->nn_out[2], 0.0f, 1.0f);
        uint32_t biting = 0u;
        if (has_pred && u_bite > 0.10f) {
            float ge[CFL_N_GLAND_RX];
            cfl_org_gland_efficiency(org, w->p.alpha_alloc, ge);
            if (u_bite * ge[RX_PRED] >= 0.25f) biting = 1u;
        }
        m->is_biting = biting;
        m->pred_engulf = biting;
        m->org_id = (uint32_t)org->id;
        m->age = (int32_t)org->age;
        m->bud_cooldown = (int32_t)org->bud_cooldown;
        m->last_swim_fwd = org->last_swim_fwd;
        m->ell_yaw = 0.0f;
        m->form_ex = 0.0f;
        m->mu_hydro = 1.0f;

        m->dH_org = 0.0f;
        m->dS_org = 0.0f;
        m->dRoundoff_org = 0.0f;
        obj->last_id[s] = org->id;
    }
    return 0;
}

int cfl_metal_upload_all(CflMetalCtx *ctx, const CflWorld *w) {
    cfl_metal_upload_world_env(ctx, w);
    cfl_metal_upload_orgs(ctx, w, true);
    return 0;
}

static void apply_host_kinematics(const CflWorld *w, CflOrg *org, const CflMetalOrgMeta *m, bool update_speed) {
    const int T = CFL_TILE_SIZE;
    const float Nf = (float)w->p.N;
    const double two_pi_T = 2.0 * M_PI / (double)T;

    if (m->m_tot_post > 1e-9f) {
        double ax = atan2((double)m->tot_sx, (double)m->tot_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->tot_sy, (double)m->tot_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        float tx = (float)(ax / two_pi_T), ty = (float)(ay / two_pi_T);
        float wx = wrap_pos_m((float)org->ox + tx, Nf);
        float wy = wrap_pos_m((float)org->oy + ty, Nf);
        if (update_speed && org->has_prev_com) {
            float dx = torus_delta_m(wx, org->prev_com_wx, Nf);
            float dy = torus_delta_m(wy, org->prev_com_wy, Nf);
            org->last_speed = sqrtf(dx * dx + dy * dy);
            org->clean_steps++;
        }
        org->prev_com_wx = org->com_wx = wx;
        org->prev_com_wy = org->com_wy = wy;
        org->has_prev_com = true;
    }

    float ctx = (float)(T / 2), cty = (float)(T / 2);
    if (m->m_cor_post > 1e-9f) {
        double ax = atan2((double)m->cor_sx, (double)m->cor_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->cor_sy, (double)m->cor_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        ctx = (float)(ax / two_pi_T);
        cty = (float)(ay / two_pi_T);
    }
    org->core_com_tx = ctx;
    org->core_com_ty = cty;

    float etx = ctx, ety = cty;
    if (m->m_eye_post > 1e-6f) {
        double ax = atan2((double)m->eye_sx, (double)m->eye_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->eye_sy, (double)m->eye_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        etx = (float)(ax / two_pi_T);
        ety = (float)(ay / two_pi_T);
        org->eye_com_wx = wrap_pos_m((float)org->ox + etx, Nf);
        org->eye_com_wy = wrap_pos_m((float)org->oy + ety, Nf);
    } else {
        org->eye_com_wx = org->com_wx;
        org->eye_com_wy = org->com_wy;
    }

    org->has_heading = false;
    org->heading_x = 0.0f;
    org->heading_y = 0.0f;
    org->dipole_dist = 0.0f;
    float dmin = w->p.heading_min_dipole;
    if (m->m_prp_post > 1e-6f && m->m_cor_post > 1e-6f) {
        double ax = atan2((double)m->prp_sx, (double)m->prp_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->prp_sy, (double)m->prp_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        float ptx = (float)(ax / two_pi_T), pty = (float)(ay / two_pi_T);
        float hx = torus_delta_m(ctx, ptx, (float)T);
        float hy = torus_delta_m(cty, pty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) {
            org->heading_x = hx / hn;
            org->heading_y = hy / hn;
            org->has_heading = true;
        }
    } else if (m->m_eye_post > 1e-6f && m->m_cor_post > 1e-6f) {
        float hx = torus_delta_m(etx, ctx, (float)T);
        float hy = torus_delta_m(ety, cty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) {
            org->heading_x = hx / hn;
            org->heading_y = hy / hn;
            org->has_heading = true;
        }
    }
}

static void update_gpu_meta_kinematics(const CflWorld *w, CflMetalOrgMeta *m) {
    const int T = CFL_TILE_SIZE;
    const double two_pi_T = 2.0 * M_PI / (double)T;
    float ctx = (float)(T / 2), cty = (float)(T / 2);
    if (m->m_cor_post > 1e-9f) {
        double ax = atan2((double)m->cor_sx, (double)m->cor_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->cor_sy, (double)m->cor_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        ctx = (float)(ax / two_pi_T);
        cty = (float)(ay / two_pi_T);
    }
    m->core_com_tx = ctx;
    m->core_com_ty = cty;

    uint32_t has_prop = 0u, has_pas = 0u;
    for (uint32_t c = 1u; c < m->n_ch; c++) {
        if (!m->organ_expressed[c]) continue;
        if (m->organ_type[c] == ORG_PROPULSOR) has_prop = 1u;
        else has_pas = 1u;
    }
    m->has_expressed_prop = has_prop;
    m->has_expressed_pas = has_pas;

    m->has_heading = 0u;
    m->heading_x = 0.0f;
    m->heading_y = 0.0f;
    float dmin = w->p.heading_min_dipole;
    if (m->m_prp_post > 1e-6f && m->m_cor_post > 1e-6f) {
        double ax = atan2((double)m->prp_sx, (double)m->prp_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->prp_sy, (double)m->prp_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        float ptx = (float)(ax / two_pi_T), pty = (float)(ay / two_pi_T);
        float hx = torus_delta_m(ctx, ptx, (float)T);
        float hy = torus_delta_m(cty, pty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        if (hn >= dmin) {
            m->heading_x = hx / hn;
            m->heading_y = hy / hn;
            m->has_heading = 1u;
        }
    } else if (m->m_eye_post > 1e-6f && m->m_cor_post > 1e-6f) {
        double ax = atan2((double)m->eye_sx, (double)m->eye_cx);
        if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2((double)m->eye_sy, (double)m->eye_cy);
        if (ay < 0.0) ay += 2.0 * M_PI;
        float etx = (float)(ax / two_pi_T), ety = (float)(ay / two_pi_T);
        float hx = torus_delta_m(etx, ctx, (float)T);
        float hy = torus_delta_m(ety, cty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        if (hn >= dmin) {
            m->heading_x = hx / hn;
            m->heading_y = hy / hn;
            m->has_heading = 1u;
        }
    }
}

int cfl_metal_download_orgs(CflMetalCtx *ctx, CflWorld *w, bool download_kinematics) {
    CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
    CflMetalOrgMeta *metas = (CflMetalOrgMeta *)obj->buf_metas.contents;
    const float *buf_A = (const float *)obj->buf_A.contents;
    const uint32_t ttot = obj->ttot;

    for (uint32_t s = 0; s < obj->max_slots; s++) {
        CflOrg *org = &w->orgs[s];
        CflMetalOrgMeta *m = &metas[s];
        if (!org->alive || !m->alive) continue;

        for (int c = 0; c < org->genome.n_ch; c++) {
            org->organ_expressed[c] = (m->organ_expressed[c] != 0u);
            org->organ_age[c] = (int)m->organ_age[c];
            if (org->A[c] && (c == 0 || org->organ_expressed[c])) {
                memcpy(org->A[c], buf_A + (s * CFL_MAX_CH + (uint32_t)c) * ttot, (size_t)ttot * sizeof(float));
            }
        }
        org->dH_org += CFL_G_A * (double)m->dH_org;
        org->dS_org += CFL_G_A * (double)m->dS_org;
        org->dRoundoff_org += (double)m->dRoundoff_org;
        m->dH_org = 0.0f;
        m->dS_org = 0.0f;
        m->dRoundoff_org = 0.0f;

        org->kernels_dirty = (m->kernels_dirty != 0u);
        org->has_oriented_kernels = (m->has_oriented_kernels != 0u);
        org->last_kernel_heading_ang = m->last_kernel_heading_ang;
        org->last_swim_fwd = m->last_swim_fwd;

        if (download_kinematics) {
            org->ox = (int)m->ox;
            org->oy = (int)m->oy;
            apply_host_kinematics(w, org, m, true);
            org->age++;
            if (org->bud_cooldown > 0) org->bud_cooldown--;
            float m_now = m->m_tot_post;
            org->last_mass = m_now;
            float decay_pk = expf(-w->p.dt / (w->p.peak_decay_tau > 10.0f ? w->p.peak_decay_tau : 4000.0f));
            org->peak_mass = fmaxf(m_now, org->peak_mass * decay_pk);
        }
    }
    return 0;
}

// =========================================================================
// Neighbor List Builder for Steric Pre-Pass
// =========================================================================
static uint32_t build_neighbor_lists(CflMetalCtxImpl *obj) {
    CflMetalCfg *cfg = (CflMetalCfg *)obj->buf_cfg.contents;
    CflMetalOrgMeta *metas = (CflMetalOrgMeta *)obj->buf_metas.contents;
    const int T = (int)obj->T;
    const int N = (int)cfg->world_N;
    const int maskN = (int)cfg->maskN;
    const float dkin2 = cfg->delta_kin * cfg->delta_kin;

    uint32_t *biting_slots = (uint32_t *)obj->buf_biting_slots.contents;
    uint32_t n_biting = 0u;
    uint32_t active_slots[CFL_MAX_ORGS];
    uint32_t n_active = 0u;

    for (uint32_t s = 0; s < obj->max_slots; s++) {
        if (!metas[s].alive) continue;
        active_slots[n_active++] = s;
        if (metas[s].is_biting) {
            biting_slots[n_biting++] = s;
        }
    }

    // Count & append neighbors
    uint32_t total_nbrs = 0u;
    CflMetalNbr *nbrs = (CflMetalNbr *)obj->buf_nbrs.contents;
    for (uint32_t ai = 0; ai < n_active; ai++) {
        uint32_t i = active_slots[ai];
        CflMetalOrgMeta *mi = &metas[i];
        mi->nbr_offset = total_nbrs;
        uint32_t cnt = 0u;
        for (uint32_t aj = 0; aj < n_active; aj++) {
            if (ai == aj) continue;
            uint32_t j = active_slots[aj];
            const CflMetalOrgMeta *mj = &metas[j];
            int dxo = (mj->ox - mi->ox) & maskN;
            int dyo = (mj->oy - mi->oy) & maskN;
            if ((dxo >= T && dxo <= N - T) || (dyo >= T && dyo <= N - T)) continue;

            if (total_nbrs >= obj->nbr_cap) {
                uint32_t new_cap = obj->nbr_cap * 2u;
                id<MTLBuffer> new_buf = [obj->device newBufferWithLength:(size_t)new_cap * sizeof(CflMetalNbr)
                                                                 options:MTLResourceStorageModeShared];
                memcpy(new_buf.contents, obj->buf_nbrs.contents, (size_t)total_nbrs * sizeof(CflMetalNbr));
                obj->buf_nbrs = new_buf;
                obj->nbr_cap = new_cap;
                nbrs = (CflMetalNbr *)obj->buf_nbrs.contents;
            }
            float dk0 = mj->kin_tag0 - mi->kin_tag0;
            float dk1 = mj->kin_tag1 - mi->kin_tag1;
            uint32_t is_kin = (dk0 * dk0 + dk1 * dk1 <= dkin2) ? 1u : 0u;
            nbrs[total_nbrs].nb_slot = j;
            nbrs[total_nbrs].is_kin = is_kin;
            nbrs[total_nbrs].is_biting = (!is_kin && mj->is_biting) ? 1u : 0u;
            total_nbrs++;
            cnt++;
        }
        mi->nbr_count = cnt;
        mi->has_o_eff_pre = (cnt > 0u) ? 1u : 0u;
        mi->has_col_pre = (cnt > 0u) ? 1u : 0u;
    }
    return n_biting;
}

// =========================================================================
// Pass A
// =========================================================================
int cfl_metal_pass_a(CflMetalCtx *ctx, CflWorld *w, bool sync_cpu) {
    @autoreleasepool {
        CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
        if (sync_cpu) {
            if (w->p.enable_reef) {
                size_t wbytes = (size_t)obj->wtot * sizeof(float);
                memcpy(obj->buf_B.contents, w->B, wbytes);
                memcpy(obj->buf_B_wall_gx.contents, w->B_wall_gx, wbytes);
                memcpy(obj->buf_B_wall_gy.contents, w->B_wall_gy, wbytes);
            }
            cfl_metal_upload_orgs(ctx, w, false);
        }

        double tp0 = 0, tp1 = 0, tp2 = 0, tp3 = 0, cb1_gpu = 0;
        bool prof = (getenv("CFL_PROF") != NULL);
        if (prof) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); tp0 = ts.tv_sec + ts.tv_nsec * 1e-9; }
        uint32_t n_biting = build_neighbor_lists(obj);
        if (prof) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); tp1 = ts.tv_sec + ts.tv_nsec * 1e-9; }
        CflMetalOrgMeta *metas = (CflMetalOrgMeta *)obj->buf_metas.contents;
        const uint32_t T = obj->T;
        const uint32_t ttot = obj->ttot;
        const uint32_t n_slots = obj->max_slots;

        bool any_alive = false, any_nbrs = false;
        uint32_t active_span = 0u;
        for (uint32_t s = 0; s < n_slots; s++) {
            if (metas[s].alive) {
                any_alive = true;
                active_span = s + 1u;
                if (metas[s].nbr_count > 0u) any_nbrs = true;
            }
        }
        if (!any_alive) return 0;

        // Command Buffer 1: Step A1 (dust + mass + rebuild check) + steric pre-pass
        {
            id<MTLCommandBuffer> cb1 = [obj->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];

            if (any_nbrs) {
                [enc setComputePipelineState:obj->pso_zero_occ];
                [enc setBuffer:obj->buf_occ offset:0 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(obj->wtot / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc setComputePipelineState:obj->pso_stepA_dust_and_mass];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A offset:0 atIndex:2];
            [enc setBuffer:obj->buf_M_loc offset:0 atIndex:3];
            [enc setBuffer:obj->buf_M_own offset:0 atIndex:4];
            [enc setBuffer:obj->buf_M_sh offset:0 atIndex:5];
            [enc setBuffer:obj->buf_M_gang offset:0 atIndex:6];
            [enc setBuffer:obj->buf_occ offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            if (any_nbrs) {
                MTLSize tg2d = MTLSizeMake(16, 16, 1);
                uint32_t gx = (T + 15u) / 16u;
                if (n_biting > 0u) {
                    [enc setComputePipelineState:obj->pso_mark_jaw_reach];
                    [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                    [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
                    [enc setBuffer:obj->buf_biting_slots offset:0 atIndex:2];
                    [enc setBuffer:obj->buf_A offset:0 atIndex:3];
                    [enc setBuffer:obj->buf_jaw_mask offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(gx, gx, n_biting) threadsPerThreadgroup:tg2d];
                }
                [enc setComputePipelineState:obj->pso_steric_pre];
                [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
                [enc setBuffer:obj->buf_nbrs offset:0 atIndex:2];
                [enc setBuffer:obj->buf_M_own offset:0 atIndex:3];
                [enc setBuffer:obj->buf_M_sh offset:0 atIndex:4];
                [enc setBuffer:obj->buf_M_gang offset:0 atIndex:5];
                [enc setBuffer:obj->buf_jaw_mask offset:0 atIndex:6];
                [enc setBuffer:obj->buf_occ offset:0 atIndex:7];
                [enc setBuffer:obj->buf_o_eff offset:0 atIndex:8];
                [enc setBuffer:obj->buf_col_pre offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(gx, gx, active_span) threadsPerThreadgroup:tg2d];
            }

            [enc endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            if (prof) {
                struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); tp2 = ts.tv_sec + ts.tv_nsec * 1e-9;
                cb1_gpu = cb1.GPUEndTime - cb1.GPUStartTime;
            }
        }

        // Build compact dispatch lists from updated metas
        uint32_t *fft_tile_idx = (uint32_t *)obj->buf_fft_tile_idx.contents;
        uint32_t n_fft = 0u;

        CflMetalKerBuildItem *ker_items = (CflMetalKerBuildItem *)obj->buf_ker_items.contents;
        uint32_t n_ker = 0u;

        CflMetalConvItem *conv_items = (CflMetalConvItem *)obj->buf_conv_items.contents;
        uint32_t n_self = 0u, n_fc = 0u, n_tc = 0u;

        uint32_t *tc_map = (uint32_t *)obj->buf_tc_map.contents;
        memset(tc_map, 0xFF, (size_t)n_slots * CFL_MAX_CH * sizeof(uint32_t));

        uint32_t *pprop_slots = (uint32_t *)obj->buf_pprop_slots.contents;
        uint32_t *slot_to_pprop = (uint32_t *)obj->buf_slot_to_pprop.contents;
        uint32_t n_pprop = 0u;

        CflMetalSlotCh *other_items = (CflMetalSlotCh *)obj->buf_slot_ch_other.contents;
        uint32_t n_other = 0u;
        CflMetalSlotCh *all_items = (CflMetalSlotCh *)obj->buf_slot_ch_all.contents;
        uint32_t n_all = 0u;

        for (uint32_t s = 0; s < n_slots; s++) {
            slot_to_pprop[s] = 0xFFFFFFFFu;
            const CflMetalOrgMeta *m = &metas[s];
            if (!m->alive) continue;

            if (m->needs_kernel_rebuild) {
                float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
                float R = clampf_m(m->R, 7.0f, 15.0f) * hs;
                float hx = m->rebuild_oriented ? cosf(m->rebuild_ang) : 1.0f;
                float hy = m->rebuild_oriented ? sinf(m->rebuild_ang) : 0.0f;
                for (uint32_t c = 0u; c < m->n_ch; c++) {
                    float a1 = m->rebuild_oriented ? clampf_m(m->asym_a1[c], -0.75f, 0.75f) : 0.0f;
                    float a2 = m->rebuild_oriented ? clampf_m(m->asym_a2[c], -0.75f, 0.75f) : 0.0f;
                    if (n_ker >= obj->max_ker_items) {
                        fprintf(stderr, "[cfl_metal] Error: n_ker (%u) exceeds max_ker_items (%u)\n",
                                n_ker, obj->max_ker_items);
                        return -4;
                    }
                    ker_items[n_ker++] = (CflMetalKerBuildItem){ s, c, 0u, a1, a2, hx, hy, R, m->k_self[c] };
                    if (c >= 1u) {
                        if (n_ker >= obj->max_ker_items) {
                            fprintf(stderr, "[cfl_metal] Error: n_ker (%u) exceeds max_ker_items (%u)\n",
                                    n_ker, obj->max_ker_items);
                            return -4;
                        }
                        ker_items[n_ker++] = (CflMetalKerBuildItem){ s, c, 1u, a1, a2, hx, hy, R, m->k_fc[c] };
                        if (m->organ_type[c] == ORG_PROPULSOR) {
                            if (n_ker >= obj->max_ker_items) {
                                fprintf(stderr, "[cfl_metal] Error: n_ker (%u) exceeds max_ker_items (%u)\n",
                                        n_ker, obj->max_ker_items);
                                return -4;
                            }
                            ker_items[n_ker++] = (CflMetalKerBuildItem){ s, c, 2u, a1, a2, hx, hy, R, m->k_tc[c] };
                        }
                    }
                }
            }

            if (m->has_expressed_prop && m->has_expressed_pas) {
                slot_to_pprop[s] = n_pprop;
                pprop_slots[n_pprop++] = s;
            }

            for (uint32_t c = 0u; c < m->n_ch; c++) {
                if (!m->organ_expressed[c]) continue;
                uint32_t sc = s * CFL_MAX_CH + c;
                fft_tile_idx[n_fft++] = sc;
                all_items[n_all++] = (CflMetalSlotCh){ s, c };
                if (c >= 1u) other_items[n_other++] = (CflMetalSlotCh){ s, c };
            }
        }

        // Command Buffer 2: Kernel rebuilds + Forward FFTs + Self/FC/TC/P_prop + P_lat + beta_seg + Cushion + Sobel + F_rot + Flow + Gather + Work/Cap/Margin
        id<MTLCommandBuffer> cb2 = [obj->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];

        const int dir_fwd = 1;
        const int dir_inv = -1;
        MTLSize tg_row = MTLSizeMake(T / 2u, 4u, 1u);
        MTLSize tg_col = MTLSizeMake(8u, T / 2u, 1u);
        MTLSize tg_2d  = MTLSizeMake(16u, 16u, 1u);
        uint32_t g2d   = (T + 15u) / 16u;
        uint32_t g1d   = (ttot + 255u) / 256u;

        const size_t smem_row = (size_t)T * 4u * 2u * sizeof(float);
        const size_t smem_col = (size_t)T * 9u * 2u * sizeof(float);

        // 0a. R3.3 m=2 symmetry-breaking micro-fluctuation (before Forward FFTs!)
        [enc setComputePipelineState:obj->pso_apply_m2_asym];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc setBuffer:obj->buf_A_next offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 0. Rebuild oriented kernels on GPU if any needed (chunked to fit buf_tmp_hat = max_slots * CFL_MAX_CH!)
        if (n_ker > 0u) {
            uint32_t max_chunk = n_slots * CFL_MAX_CH;
            for (uint32_t k_off = 0u; k_off < n_ker; k_off += max_chunk) {
                uint32_t k_cnt = (n_ker - k_off > max_chunk) ? max_chunk : (n_ker - k_off);
                size_t k_byte_off = (size_t)k_off * sizeof(CflMetalKerBuildItem);

                [enc setComputePipelineState:obj->pso_eval_oriented_kernel];
                [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                [enc setBuffer:obj->buf_ker_items offset:k_byte_off atIndex:1];
                [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(k_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:obj->pso_fft_row_c2c];
                [enc setThreadgroupMemoryLength:smem_row atIndex:0];
                [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
                [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
                [enc setBytes:&dir_fwd length:sizeof(int) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, k_cnt) threadsPerThreadgroup:tg_row];

                [enc setComputePipelineState:obj->pso_fft_col_c2c];
                [enc setThreadgroupMemoryLength:smem_col atIndex:0];
                [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
                [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
                [enc setBytes:&dir_fwd length:sizeof(int) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, k_cnt) threadsPerThreadgroup:tg_col];

                [enc setComputePipelineState:obj->pso_copy_built_kernels];
                [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
                [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
                [enc setBuffer:obj->buf_ker_items offset:k_byte_off atIndex:2];
                [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
                [enc setBuffer:obj->buf_K_self offset:0 atIndex:4];
                [enc setBuffer:obj->buf_K_fc offset:0 atIndex:5];
                [enc setBuffer:obj->buf_K_tc offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, k_cnt) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 1. Zero U and Forward 2D FFT of all active channels
        if (n_fft > 0u) {
            [enc setComputePipelineState:obj->pso_zero_U];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_U offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, active_span * CFL_MAX_CH) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:obj->pso_fft_row_fwd_r2c];
            [enc setThreadgroupMemoryLength:smem_row atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_fft_tile_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A offset:0 atIndex:2];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, n_fft) threadsPerThreadgroup:tg_row];

            [enc setComputePipelineState:obj->pso_fft_col_c2c];
            [enc setThreadgroupMemoryLength:smem_col atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_fft_tile_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:2];
            [enc setBytes:&dir_fwd length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, n_fft) threadsPerThreadgroup:tg_col];
        }

        // 2a. k_self convolutions -> U[c]
        n_self = 0u;
        for (uint32_t s = 0; s < n_slots; s++) {
            const CflMetalOrgMeta *m = &metas[s];
            if (!m->alive) continue;
            for (uint32_t c = 0u; c < m->n_ch; c++) {
                if (!m->organ_expressed[c]) continue;
                float h = m->k_self[c].h;
                if (fabsf(h) > 1e-6f) {
                    float sig = m->k_self[c].sigma;
                    conv_items[n_self++] = (CflMetalConvItem){ s, c, c, 0u, m->k_self[c].mu, 1.0f / (2.0f * sig * sig), h };
                }
            }
        }
        if (n_self > 0u) {
            [enc setComputePipelineState:obj->pso_convolve_mul];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_conv_items offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_K_self offset:0 atIndex:3];
            [enc setBuffer:obj->buf_K_fc offset:0 atIndex:4];
            [enc setBuffer:obj->buf_K_tc offset:0 atIndex:5];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, n_self) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:obj->pso_fft_row_c2c];
            [enc setThreadgroupMemoryLength:smem_row atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, n_self) threadsPerThreadgroup:tg_row];

            [enc setComputePipelineState:obj->pso_fft_col_inv_grow_U];
            [enc setThreadgroupMemoryLength:smem_col atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_conv_items offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_U offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, n_self) threadsPerThreadgroup:tg_col];
        }

        size_t off_fc = (size_t)n_self * sizeof(CflMetalConvItem);
        n_fc = 0u;
        for (uint32_t s = 0; s < n_slots; s++) {
            const CflMetalOrgMeta *m = &metas[s];
            if (!m->alive) continue;
            for (uint32_t c = 1u; c < m->n_ch; c++) {
                if (!m->organ_expressed[c]) continue;
                float h = m->k_fc[c].h * ((m->organ_type[c] == ORG_PROPULSOR) ? m->prop_throttle : 1.0f);
                if (fabsf(h) > 1e-6f) {
                    float sig = m->k_fc[c].sigma;
                    conv_items[n_self + n_fc++] = (CflMetalConvItem){ s, 0u, c, 1u, m->k_fc[c].mu, 1.0f / (2.0f * sig * sig), h };
                }
            }
        }
        if (n_fc > 0u) {
            [enc setComputePipelineState:obj->pso_convolve_mul];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_conv_items offset:off_fc atIndex:1];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_K_self offset:0 atIndex:3];
            [enc setBuffer:obj->buf_K_fc offset:0 atIndex:4];
            [enc setBuffer:obj->buf_K_tc offset:0 atIndex:5];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, n_fc) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:obj->pso_fft_row_c2c];
            [enc setThreadgroupMemoryLength:smem_row atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, n_fc) threadsPerThreadgroup:tg_row];

            [enc setComputePipelineState:obj->pso_fft_col_inv_grow_U];
            [enc setThreadgroupMemoryLength:smem_col atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_conv_items offset:off_fc atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_U offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, n_fc) threadsPerThreadgroup:tg_col];
        }

        size_t off_tc = (size_t)(n_self + n_fc) * sizeof(CflMetalConvItem);
        n_tc = 0u;
        for (uint32_t s = 0; s < n_slots; s++) {
            const CflMetalOrgMeta *m = &metas[s];
            if (!m->alive) continue;
            for (uint32_t c = 1u; c < m->n_ch; c++) {
                if (!m->organ_expressed[c] || m->organ_type[c] != ORG_PROPULSOR) continue;
                float h = m->k_tc[c].h * m->prop_throttle;
                if (fabsf(h) > 1e-6f) {
                    float sig = m->k_tc[c].sigma;
                    uint32_t idx_tc = n_tc;
                    tc_map[s * CFL_MAX_CH + c] = idx_tc;
                    conv_items[n_self + n_fc + n_tc++] = (CflMetalConvItem){ s, c, 0u, 2u, m->k_tc[c].mu, 1.0f / (2.0f * sig * sig), h };
                }
            }
        }
        if (n_tc > 0u) {
            [enc setComputePipelineState:obj->pso_convolve_mul];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_conv_items offset:off_tc atIndex:1];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_K_self offset:0 atIndex:3];
            [enc setBuffer:obj->buf_K_fc offset:0 atIndex:4];
            [enc setBuffer:obj->buf_K_tc offset:0 atIndex:5];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, n_tc) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:obj->pso_fft_row_c2c];
            [enc setThreadgroupMemoryLength:smem_row atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, n_tc) threadsPerThreadgroup:tg_row];

            [enc setComputePipelineState:obj->pso_fft_col_c2c];
            [enc setThreadgroupMemoryLength:smem_col atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, n_tc) threadsPerThreadgroup:tg_col];

            [enc setComputePipelineState:obj->pso_accum_to_core_U];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tc_map offset:0 atIndex:2];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
            [enc setBuffer:obj->buf_U offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, active_span) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2d. P_prop (if any)
        if (n_pprop > 0u) {
            [enc setComputePipelineState:obj->pso_pprop_mul];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_pprop_slots offset:0 atIndex:2];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:3];
            [enc setBuffer:obj->buf_Kpol offset:0 atIndex:4];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(g1d, 1, n_pprop) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:obj->pso_fft_row_c2c];
            [enc setThreadgroupMemoryLength:smem_row atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, T / 4u, n_pprop) threadsPerThreadgroup:tg_row];

            [enc setComputePipelineState:obj->pso_fft_col_c2c];
            [enc setThreadgroupMemoryLength:smem_col atIndex:0];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_identity_idx offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBytes:&dir_inv length:sizeof(int) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T / 8u, 1, n_pprop) threadsPerThreadgroup:tg_col];

            [enc setComputePipelineState:obj->pso_pprop_max];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_pprop_slots offset:0 atIndex:2];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_pprop, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2e. P_prop add + P_lat + beta_seg
        [enc setComputePipelineState:obj->pso_passive_fields_and_seg];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_slot_to_pprop offset:0 atIndex:2];
        [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
        [enc setBuffer:obj->buf_A offset:0 atIndex:4];
        [enc setBuffer:obj->buf_M_loc offset:0 atIndex:5];
        [enc setBuffer:obj->buf_M_own offset:0 atIndex:6];
        [enc setBuffer:obj->buf_U offset:0 atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];

        // 3. Cushion o_eff + M_tilde + Sobel(M_tilde) + F_rot
        // Note: buf_tmp_hat is now 100% free, reuse it for o_tmp!
        if (any_nbrs) {
            [enc setComputePipelineState:obj->pso_smooth_gauss3_pass1];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_o_eff offset:0 atIndex:2];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];
        }
        [enc setComputePipelineState:obj->pso_smooth_gauss3_pass2_tilde];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
        [enc setBuffer:obj->buf_M_loc offset:0 atIndex:3];
        [enc setBuffer:obj->buf_M_own offset:0 atIndex:4];
        [enc setBuffer:obj->buf_M_tilde_loc offset:0 atIndex:5];
        [enc setBuffer:obj->buf_M_tilde_full offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];

        [enc setComputePipelineState:obj->pso_sobel_steric];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_M_tilde_loc offset:0 atIndex:2];
        [enc setBuffer:obj->buf_M_tilde_full offset:0 atIndex:3];
        [enc setBuffer:obj->buf_gm_loc offset:0 atIndex:4];
        [enc setBuffer:obj->buf_gm_full offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];

        if (any_nbrs && !w->p.disable_steric) {
            [enc setComputePipelineState:obj->pso_smooth_gauss3_pass2_col];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_col_pre offset:0 atIndex:2];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];

            [enc setComputePipelineState:obj->pso_sobel_col];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_tmp_hat offset:0 atIndex:2];
            [enc setBuffer:obj->buf_vcol offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, active_span) threadsPerThreadgroup:tg_2d];
        }

        [enc setComputePipelineState:obj->pso_frot_com_and_compute];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_M_loc offset:0 atIndex:2];
        [enc setBuffer:obj->buf_M_own offset:0 atIndex:3];
        [enc setBuffer:obj->buf_M_sh offset:0 atIndex:4];
        [enc setBuffer:obj->buf_frot offset:0 atIndex:5];
        [enc setBuffer:obj->buf_A offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        // 4. Flow displacements: Core first -> d_core_rel -> Other channels
        // Reuse buf_A_hat as buf_disp (identical size: max_slots * CFL_MAX_CH * ttot * float2)
        [enc setComputePipelineState:obj->pso_flow_disp_core];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc setBuffer:obj->buf_U offset:0 atIndex:3];
        [enc setBuffer:obj->buf_M_tilde_loc offset:0 atIndex:4];
        [enc setBuffer:obj->buf_gm_loc offset:0 atIndex:5];
        [enc setBuffer:obj->buf_frot offset:0 atIndex:6];
        [enc setBuffer:obj->buf_u_bg_x offset:0 atIndex:7];
        [enc setBuffer:obj->buf_u_bg_y offset:0 atIndex:8];
        [enc setBuffer:obj->buf_B offset:0 atIndex:9];
        [enc setBuffer:obj->buf_B_wall_gx offset:0 atIndex:10];
        [enc setBuffer:obj->buf_B_wall_gy offset:0 atIndex:11];
        [enc setBuffer:obj->buf_A_hat offset:0 atIndex:12];
        [enc setBuffer:obj->buf_vcol offset:0 atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (n_other > 0u) {
            [enc setComputePipelineState:obj->pso_flow_disp_other];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_slot_ch_other offset:0 atIndex:2];
            [enc setBuffer:obj->buf_A offset:0 atIndex:3];
            [enc setBuffer:obj->buf_U offset:0 atIndex:4];
            [enc setBuffer:obj->buf_M_tilde_loc offset:0 atIndex:5];
            [enc setBuffer:obj->buf_M_tilde_full offset:0 atIndex:6];
            [enc setBuffer:obj->buf_gm_loc offset:0 atIndex:7];
            [enc setBuffer:obj->buf_gm_full offset:0 atIndex:8];
            [enc setBuffer:obj->buf_frot offset:0 atIndex:9];
            [enc setBuffer:obj->buf_u_bg_x offset:0 atIndex:10];
            [enc setBuffer:obj->buf_u_bg_y offset:0 atIndex:11];
            [enc setBuffer:obj->buf_B offset:0 atIndex:12];
            [enc setBuffer:obj->buf_B_wall_gx offset:0 atIndex:13];
            [enc setBuffer:obj->buf_B_wall_gy offset:0 atIndex:14];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:15];
            [enc setBuffer:obj->buf_vcol offset:0 atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, n_other) threadsPerThreadgroup:tg_2d];
        }

        // 5. Gather-based conservative reintegration + work_frac + caps + 4-px margin
        if (n_all > 0u) {
            [enc setComputePipelineState:obj->pso_advect_reintegrate_gather];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_slot_ch_all offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A offset:0 atIndex:2];
            [enc setBuffer:obj->buf_A_hat offset:0 atIndex:3];
            [enc setBuffer:obj->buf_A_next offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(g2d, g2d, n_all) threadsPerThreadgroup:tg_2d];

            [enc setComputePipelineState:obj->pso_post_reint_work_cap_margin];
            [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
            [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
            [enc setBuffer:obj->buf_A offset:0 atIndex:2];
            [enc setBuffer:obj->buf_A_next offset:0 atIndex:3];
            [enc setBuffer:obj->buf_A offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        if (prof) {
            struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); tp3 = ts.tv_sec + ts.tv_nsec * 1e-9;
            printf("[PROF PassA] nbr=%.2fms cb1(gpu=%.2fms tot=%.2fms) cb2(gpu=%.2fms tot=%.2fms) n_fft=%u n_self=%u n_fc=%u n_tc=%u n_ker=%u\n",
                   (tp1 - tp0)*1e3, cb1_gpu*1e3, (tp2 - tp1)*1e3,
                   (cb2.GPUEndTime - cb2.GPUStartTime)*1e3, (tp3 - tp2)*1e3,
                   n_fft, n_self, n_fc, n_tc, n_ker);
        }

        if (sync_cpu) {
            cfl_metal_download_orgs(ctx, w, false);
        }
    }
    return 0;
}

// =========================================================================
// Pass B
// =========================================================================
int cfl_metal_pass_b(CflMetalCtx *ctx, CflWorld *w, bool sync_cpu) {
    @autoreleasepool {
        CflMetalCtxImpl *obj = (__bridge CflMetalCtxImpl *)ctx->impl;
        if (sync_cpu) {
            cfl_metal_upload_orgs(ctx, w, false);
        }

        CflMetalOrgMeta *metas = (CflMetalOrgMeta *)obj->buf_metas.contents;
        const uint32_t n_slots = obj->max_slots;
        bool any_alive = false;
        uint32_t active_span = 0u;
        for (uint32_t s = 0; s < n_slots; s++) {
            if (metas[s].alive) { any_alive = true; active_span = s + 1u; }
        }
        if (!any_alive) return 0;

        id<MTLCommandBuffer> cb = [obj->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:obj->pso_passB_prep];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:obj->pso_passB_diff];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc setBuffer:obj->buf_A_next offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:obj->pso_recenter_com];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc setBuffer:obj->buf_A_next offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:obj->pso_recenter_shift_and_kin];
        [enc setBuffer:obj->buf_cfg offset:0 atIndex:0];
        [enc setBuffer:obj->buf_metas offset:0 atIndex:1];
        [enc setBuffer:obj->buf_A offset:0 atIndex:2];
        [enc setBuffer:obj->buf_A_next offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(active_span, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (getenv("CFL_PROF") != NULL) {
            printf("[PROF PassB] cb(gpu=%.2fms)\n", (cb.GPUEndTime - cb.GPUStartTime)*1e3);
        }

        if (sync_cpu) {
            cfl_metal_download_orgs(ctx, w, true);
        } else {
            for (uint32_t s = 0; s < n_slots; s++) {
                if (metas[s].alive) update_gpu_meta_kinematics(w, &metas[s]);
            }
        }
    }
    return 0;
}

// =========================================================================
// Full Hybrid Step & Pure GPU Tile Step
// =========================================================================
int cfl_metal_hybrid_step(CflMetalCtx *ctx, CflWorld *w) {
    cfl_world_pre_tile_pass(w);
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive) cfl_org_step_ctrnn_only(w, &w->orgs[i]);
    }
    cfl_metal_pass_a(ctx, w, true);
    cfl_world_ecology_step(w);
    cfl_metal_pass_b(ctx, w, true);
    cfl_world_end_step(w);
    return 0;
}

int cfl_metal_bench_tile_step(CflMetalCtx *ctx, CflWorld *w) {
    cfl_metal_pass_a(ctx, w, false);
    cfl_metal_pass_b(ctx, w, false);
    return 0;
}
