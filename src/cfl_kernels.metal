#include <metal_stdlib>
using namespace metal;

#ifndef CFL_MAX_CH
#define CFL_MAX_CH 12
#endif
#define CFL_PI 3.14159265358979323846f

struct CflMetalCfg {
    uint T;
    uint log2T;
    uint ttot;
    uint maskT;
    uint world_N;
    uint maskN;
    uint n_slots;
    uint n_active;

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
    uint T_diff;
    uint disable_steric;
    uint enable_reef;
    float hd_scale;
    float rep_scale_mult;
    float theta_A_mult;
    uint smooth_steric_field;
    float k_col;
    float col_a_thresh;
    float col_max_frac;
    float mitosis_asym_eps;
    uint step_count;
    uint enable_pde_mitosis;
    uint T_mat;
    float u_bg_scale;
    uint enable_hydro_shape;
    float kappa_yaw;
    float k_form;
    uint enable_fin;
    uint enable_tentacle;
    float kappa_tent_ext;
};

struct CflMetalKernelSpec {
    int type;
    float R_rel;
    int n_rings;
    float ring_r0, ring_r1, ring_r2;
    float ring_w0, ring_w1, ring_w2;
    float ring_b0, ring_b1, ring_b2;
    float mu;
    float sigma;
    float h;
};

struct CflMetalOrgMeta {
    uint alive;
    uint n_ch;
    int ox, oy;
    float R;
    float flow_scale;
    float rep_scale;
    float theta_A;
    float n_steric;
    float kin_tag0, kin_tag1;

    uint organ_expressed[CFL_MAX_CH];
    int  organ_age[CFL_MAX_CH];
    uint organ_type[CFL_MAX_CH];
    int  gland_rx[CFL_MAX_CH];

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
    uint  has_heading;
    float core_com_tx, core_com_ty;

    uint  kernels_dirty;
    uint  has_oriented_kernels;
    float last_kernel_heading_ang;

    uint  has_expressed_prop;
    uint  has_expressed_pas;
    uint  has_o_eff_pre;
    uint  needs_kernel_rebuild;
    uint  rebuild_oriented;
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
    uint  has_rot;
    float work_keep;
    uint  dev_active;
    uint  dev_phase1[CFL_MAX_CH];
    float dev_rate[CFL_MAX_CH];

    uint  nbr_offset;
    uint  nbr_count;
    uint  pred_engulf;
    uint  is_biting;
    uint  has_shell;
    uint  min_x, max_x, min_y, max_y;

    // Post-recenter kinematics outputs (written by GPU Pass B)
    int   recenter_dx, recenter_dy;
    float m_tot_post;
    float tot_cx, tot_sx, tot_cy, tot_sy;
    float cor_cx, cor_sx, cor_cy, cor_sy, m_cor_post;
    float prp_cx, prp_sx, prp_cy, prp_sy, m_prp_post;
    float eye_cx, eye_sx, eye_cy, eye_sy, m_eye_post;

    float dH_org;
    float dS_org;
    float dRoundoff_org;

    uint  has_col_pre;
    uint  org_id;
    float m_gang_tot;
    uint  has_m2_phi;
    float m2_phi;
    int   age;
    int   bud_cooldown;
    float last_swim_fwd;
    float ell_yaw;
    float form_ex;
    float mu_hydro;
    float fin_eff;
    float nn_out6;
    float m_tent_tot;
    float grapple_dx;
    float grapple_dy;
    float anchor_damp;
};

struct CflMetalConvItem {
    uint slot;
    uint src_ch;
    uint dst_ch;
    uint ker_kind; // 0 = self, 1 = from_core, 2 = to_core
    float mu;
    float inv2s2;
    float h;
};

struct CflMetalNbr {
    uint nb_slot;
    uint is_kin;
    uint is_biting;
};

// =========================================================================
// Helpers
// =========================================================================
inline float2 cmul(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

inline float torus_delta_f(float a, float b, float N) {
    float d = a - b;
    if (d >  0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

inline float2 neumaier_add(float2 acc, float v) {
    float t = acc.x + v;
    if (fabs(acc.x) >= fabs(v)) {
        acc.y += (acc.x - t) + v;
    } else {
        acc.y += (v - t) + acc.x;
    }
    acc.x = t;
    return acc;
}

inline float2 neumaier_combine(float2 a, float2 b) {
    a = neumaier_add(a, b.x);
    a.y += b.y;
    return a;
}

inline float eval_kernel_val_m(CflMetalKernelSpec k, float r_px, float R_base) {
    float Rk = k.R_rel * R_base;
    if (Rk <= 1e-5f || r_px >= Rk) return 0.0f;
    float r = r_px / Rk;
    if (k.type == 0) {
        float B = (float)k.n_rings;
        float Br = B * r;
        int idx = (int)floor(Br);
        if (idx < 0 || idx >= k.n_rings) return 0.0f;
        float frac = Br - (float)idx;
        if (frac <= 1e-6f || frac >= 1.0f - 1e-6f) return 0.0f;
        float rb = (idx == 0) ? k.ring_b0 : ((idx == 1) ? k.ring_b1 : k.ring_b2);
        return rb * exp(4.0f - 1.0f / (frac * (1.0f - frac)));
    } else {
        float rr[3] = { k.ring_r0, k.ring_r1, k.ring_r2 };
        float rw[3] = { k.ring_w0, k.ring_w1, k.ring_w2 };
        float rb[3] = { k.ring_b0, k.ring_b1, k.ring_b2 };
        float sum = 0.0f;
        for (int b = 0; b < k.n_rings; b++) {
            float w = (rw[b] > 1e-4f) ? rw[b] : 1e-4f;
            float d = (r - rr[b]) / w;
            sum += rb[b] * exp(-0.5f * d * d);
        }
        return sum;
    }
}

inline void box_weights_1d_rel_m(int x, float dx, float s, thread int &j0, thread float w[5], thread int &count) {
    int dc = (int)floor(dx + 0.5f);
    int r = (int)ceil(s + 0.5f);
    if (r > 2) r = 2;
    j0 = x + dc - r;
    int n = 2 * r + 1;
    count = n;
    float frac = dx - (float)dc;
    float lo = frac - s, hi = frac + s, inv_w = 1.0f / (2.0f * s);
    float wsum = 0.0f;
    for (int k = 0; k < n; k++) {
        float off = (float)(k - r);
        float ov = min(hi, off + 0.5f) - max(lo, off - 0.5f);
        w[k] = (ov > 0.0f) ? (ov * inv_w) : 0.0f;
        wsum += w[k];
    }
    if (wsum > 0.0f) {
        float inv_s = 1.0f / wsum;
        for (int k = 0; k < n; k++) w[k] *= inv_s;
    }
}

// =========================================================================
// 1. Batched 2D Radix-2 FFT / IFFT Kernels (T = 64 or 128)
// =========================================================================

// Forward row FFT from real float buffer A[tile_id] -> complex float2 buffer dst[tile_id]
// Dispatch: grid=(1, T/4, n_items), tg=(T/2, 4, 1)
kernel void k_fft2d_row_fwd_r2c(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const uint *tile_idx [[buffer(1)]],
    device const float *buf_real [[buffer(2)]],
    device float2 *buf_cplx [[buffer(3)]],
    threadgroup float2 *smem [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    const uint T = cfg.T;
    const uint log2T = cfg.log2T;
    const uint halfT = T >> 1;
    const uint tx = tid.x;
    const uint ty = tid.y;
    const uint y = gid.y * 4u + ty;
    const uint item = gid.z;
    const uint t_idx = tile_idx[item];

    const uint i0 = tx;
    const uint i1 = tx + halfT;
    const uint shift = 32u - log2T;
    const uint r0 = reverse_bits(i0) >> shift;
    const uint r1 = reverse_bits(i1) >> shift;

    device const float *src_row = buf_real + (t_idx * cfg.ttot + y * T);
    const uint row_off = ty * T;
    smem[row_off + r0] = float2(src_row[i0], 0.0f);
    smem[row_off + r1] = float2(src_row[i1], 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < log2T; s++) {
        uint hm = 1u << s;
        uint m = hm << 1;
        uint j = tx & (hm - 1u);
        uint k = (tx >> s) * m;
        uint idx0 = row_off + k + j;
        uint idx1 = idx0 + hm;
        float ang = -2.0f * CFL_PI * (float)j / (float)m;
        float cs = cos(ang);
        float sn = sin(ang);
        float2 u = smem[idx0];
        float2 v = cmul(smem[idx1], float2(cs, sn));
        smem[idx0] = u + v;
        smem[idx1] = u - v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float2 *dst_row = buf_cplx + (t_idx * cfg.ttot + y * T);
    dst_row[i0] = smem[row_off + i0];
    dst_row[i1] = smem[row_off + i1];
}

// In-place complex row FFT/IFFT on buf_cplx[tile_idx[item]] (or item if tile_idx is identity)
// Dispatch: grid=(1, T/4, n_items), tg=(T/2, 4, 1)
kernel void k_fft2d_row_c2c(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const uint *tile_idx [[buffer(1)]],
    device float2 *buf_cplx [[buffer(2)]],
    constant int &dir [[buffer(3)]], // +1 = forward, -1 = inverse
    threadgroup float2 *smem [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    const uint T = cfg.T;
    const uint log2T = cfg.log2T;
    const uint halfT = T >> 1;
    const uint tx = tid.x;
    const uint ty = tid.y;
    const uint y = gid.y * 4u + ty;
    const uint item = gid.z;
    const uint t_idx = tile_idx[item];

    const uint i0 = tx;
    const uint i1 = tx + halfT;
    const uint shift = 32u - log2T;
    const uint r0 = reverse_bits(i0) >> shift;
    const uint r1 = reverse_bits(i1) >> shift;

    device float2 *row = buf_cplx + (t_idx * cfg.ttot + y * T);
    const uint row_off = ty * T;
    smem[row_off + r0] = row[i0];
    smem[row_off + r1] = row[i1];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;
    for (uint s = 0; s < log2T; s++) {
        uint hm = 1u << s;
        uint m = hm << 1;
        uint j = tx & (hm - 1u);
        uint k = (tx >> s) * m;
        uint idx0 = row_off + k + j;
        uint idx1 = idx0 + hm;
        float ang = sign_ang * (float)j / (float)m;
        float cs = cos(ang);
        float sn = sin(ang);
        float2 u = smem[idx0];
        float2 v = cmul(smem[idx1], float2(cs, sn));
        smem[idx0] = u + v;
        smem[idx1] = u - v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    row[i0] = smem[row_off + i0];
    row[i1] = smem[row_off + i1];
}

// In-place complex column FFT/IFFT on buf_cplx[tile_idx[item]] (8 columns coalesced per threadgroup!)
// Dispatch: grid=(T/8, 1, n_items), tg=(8, T/2, 1)
kernel void k_fft2d_col_c2c(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const uint *tile_idx [[buffer(1)]],
    device float2 *buf_cplx [[buffer(2)]],
    constant int &dir [[buffer(3)]],
    threadgroup float2 *smem [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    const uint T = cfg.T;
    const uint log2T = cfg.log2T;
    const uint halfT = T >> 1;
    const uint bx = tid.x;
    const uint by = tid.y;
    const uint col = gid.x * 8u + bx;
    const uint item = gid.z;
    const uint t_idx = tile_idx[item];

    const uint i0 = by;
    const uint i1 = by + halfT;
    const uint shift = 32u - log2T;
    const uint r0 = reverse_bits(i0) >> shift;
    const uint r1 = reverse_bits(i1) >> shift;

    device float2 *tile = buf_cplx + t_idx * cfg.ttot;
    smem[r0 * 9u + bx] = tile[i0 * T + col];
    smem[r1 * 9u + bx] = tile[i1 * T + col];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sign_ang = (dir >= 0) ? -2.0f * CFL_PI : 2.0f * CFL_PI;
    for (uint s = 0; s < log2T; s++) {
        uint hm = 1u << s;
        uint m = hm << 1;
        uint j = by & (hm - 1u);
        uint k = (by >> s) * m;
        uint idx0 = k + j;
        uint idx1 = idx0 + hm;
        float ang = sign_ang * (float)j / (float)m;
        float cs = cos(ang);
        float sn = sin(ang);
        float2 u = smem[idx0 * 9u + bx];
        float2 v = cmul(smem[idx1 * 9u + bx], float2(cs, sn));
        smem[idx0 * 9u + bx] = u + v;
        smem[idx1 * 9u + bx] = u - v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    tile[i0 * T + col] = smem[i0 * 9u + bx];
    tile[i1 * T + col] = smem[i1 * 9u + bx];
}

// Fused inverse column FFT + Gaussian growth directly into buf_U (for ker_kind 0 or 1)!
// Dispatch: grid=(T/8, 1, n_items), tg=(8, T/2, 1)
kernel void k_fft2d_col_inv_grow_U(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalConvItem *items [[buffer(1)]],
    device const float2 *buf_tmp [[buffer(2)]],
    device float *buf_U [[buffer(3)]],
    threadgroup float2 *smem [[threadgroup(0)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]])
{
    const uint T = cfg.T;
    const uint log2T = cfg.log2T;
    const uint halfT = T >> 1;
    const uint bx = tid.x;
    const uint by = tid.y;
    const uint col = gid.x * 8u + bx;
    const uint item_idx = gid.z;
    const CflMetalConvItem it = items[item_idx];

    const uint i0 = by;
    const uint i1 = by + halfT;
    const uint shift = 32u - log2T;
    const uint r0 = reverse_bits(i0) >> shift;
    const uint r1 = reverse_bits(i1) >> shift;

    device const float2 *tile = buf_tmp + item_idx * cfg.ttot;
    smem[r0 * 9u + bx] = tile[i0 * T + col];
    smem[r1 * 9u + bx] = tile[i1 * T + col];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = 0; s < log2T; s++) {
        uint hm = 1u << s;
        uint m = hm << 1;
        uint j = by & (hm - 1u);
        uint k = (by >> s) * m;
        uint idx0 = k + j;
        uint idx1 = idx0 + hm;
        float ang = 2.0f * CFL_PI * (float)j / (float)m;
        float cs = cos(ang);
        float sn = sin(ang);
        float2 u = smem[idx0 * 9u + bx];
        float2 v = cmul(smem[idx1 * 9u + bx], float2(cs, sn));
        smem[idx0 * 9u + bx] = u + v;
        smem[idx1 * 9u + bx] = u - v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_ttot = 1.0f / (float)cfg.ttot;
    float d0 = smem[i0 * 9u + bx].x * inv_ttot - it.mu;
    float d1 = smem[i1 * 9u + bx].x * inv_ttot - it.mu;
    float g0 = it.h * (2.0f * exp(-d0 * d0 * it.inv2s2) - 1.0f);
    float g1 = it.h * (2.0f * exp(-d1 * d1 * it.inv2s2) - 1.0f);

    device float *u_tile = buf_U + (it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot;
    u_tile[i0 * T + col] += g0;
    u_tile[i1 * T + col] += g1;
}

// =========================================================================
// 2. Step A1: Dust Cutoff, Mass Partition, Kernel Rebuild Check
// =========================================================================
kernel void k_zero_occ(
    device uint *buf_occ [[buffer(0)]],
    uint gid [[thread_position_in_grid]])
{
    buf_occ[gid] = 0u;
}

// 1 threadgroup (256 threads) per slot!
kernel void k_stepA_dust_and_mass(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device float *buf_A [[buffer(2)]],
    device float *buf_M_loc [[buffer(3)]],
    device float *buf_M_own [[buffer(4)]],
    device float *buf_M_sh [[buffer(5)]],
    device float *buf_M_gang [[buffer(6)]],
    device atomic_uint *buf_occ [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_loc[256];
    threadgroup float2 s_pas[256];
    threadgroup float2 s_prp[256];
    threadgroup float2 s_shl[256];
    threadgroup float2 s_prd[256];
    threadgroup float2 s_rf[256];
    threadgroup float2 s_dS[256];
    threadgroup float2 s_cor[256];
    threadgroup float2 s_gang[256];
    threadgroup float2 s_fin[256];
    threadgroup float2 s_tent[256];
    threadgroup uint s_minx[256], s_maxx[256], s_miny[256], s_maxy[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;

    float2 acc_loc = float2(0.0f);
    float2 acc_pas = float2(0.0f);
    float2 acc_prp = float2(0.0f);
    float2 acc_shl = float2(0.0f);
    float2 acc_prd = float2(0.0f);
    float2 acc_rf  = float2(0.0f);
    float2 acc_dS  = float2(0.0f);
    float2 acc_cor = float2(0.0f);
    float2 acc_gang = float2(0.0f);
    float2 acc_fin  = float2(0.0f);
    float2 acc_tent = float2(0.0f);
    uint lminx = T, lmaxx = 0u, lminy = T, lmaxy = 0u;

    bool any_sh_ch = false;
    bool any_rf_ch = false;
    bool any_soft_ch = false;
    bool any_fin_ch = false;
    bool any_sens_ch = false;
    for (uint c = 1u; c < n_ch; c++) {
        if (!m.organ_expressed[c]) continue;
        if (m.organ_type[c] == 2u) any_sh_ch = true;
        if (m.organ_type[c] == 4u && m.gland_rx[c] == 5) any_rf_ch = true;
        if (m.organ_type[c] == 5u || m.organ_type[c] == 6u || m.organ_type[c] == 7u || m.organ_type[c] == 8u) any_soft_ch = true;
        if (m.organ_type[c] == 7u) any_fin_ch = true;
        if (m.organ_type[c] == 3u || m.organ_type[c] == 5u) any_sens_ch = true;
    }

    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float ml = 0.0f;
        float mp = 0.0f;
        float msh = 0.0f;
        float msoft_disc = 0.0f;
        for (uint c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            device float *ac = buf_A + (slot * CFL_MAX_CH + c) * ttot;
            float a = ac[idx];
            if (a <= 1e-8f) {
                if (a > 0.0f) {
                    acc_dS = neumaier_add(acc_dS, a);
                    ac[idx] = 0.0f;
                }
                continue;
            }
            uint tp = m.organ_type[c];
            if (tp == 0u || tp == 1u) {
                ml += a;
                if (tp == 0u) acc_cor = neumaier_add(acc_cor, a);
                else          acc_prp = neumaier_add(acc_prp, a);
            } else {
                mp += a;
                if (tp == 2u) { msh += a; acc_shl = neumaier_add(acc_shl, a); }
                else if (tp == 5u) { msoft_disc += 0.85f * a; acc_gang = neumaier_add(acc_gang, a); }
                else if (tp == 6u) { msoft_disc += 0.65f * a; }
                else if (tp == 7u) { msoft_disc += 0.65f * a; acc_fin = neumaier_add(acc_fin, a); }
                else if (tp == 8u) { msoft_disc += 0.65f * a; acc_tent = neumaier_add(acc_tent, a); }
                else if (tp == 4u && m.gland_rx[c] == 4) acc_prd = neumaier_add(acc_prd, a);
                else if (tp == 4u && m.gland_rx[c] == 5) acc_rf  = neumaier_add(acc_rf, a);
            }
        }
        float m_own_px = ml + mp;
        buf_M_loc[slot * ttot + idx] = ml;
        buf_M_own[slot * ttot + idx] = m_own_px;
        if (any_sh_ch) buf_M_sh[slot * ttot + idx] = msh;
        if (any_soft_ch) buf_M_gang[slot * ttot + idx] = msoft_disc;
        if (m_own_px > 0.0f) {
            uint x = idx % T, y = idx / T;
            lminx = min(lminx, x); lmaxx = max(lmaxx, x);
            lminy = min(lminy, y); lmaxy = max(lmaxy, y);
            uint wx = (uint)(m.ox + (int)x) & cfg.maskN;
            uint wy = (uint)(m.oy + (int)y) & cfg.maskN;
            atomic_fetch_add_explicit(&buf_occ[wy * cfg.world_N + wx], 1u, memory_order_relaxed);
        }
        acc_loc = neumaier_add(acc_loc, ml);
        acc_pas = neumaier_add(acc_pas, mp);
    }

    s_loc[tid] = acc_loc;
    s_pas[tid] = acc_pas;
    s_prp[tid] = acc_prp;
    s_shl[tid] = acc_shl;
    s_prd[tid] = acc_prd;
    s_rf[tid]  = acc_rf;
    s_dS[tid]  = acc_dS;
    s_cor[tid] = acc_cor;
    s_gang[tid] = acc_gang;
    s_fin[tid]  = acc_fin;
    s_tent[tid] = acc_tent;
    s_minx[tid] = lminx; s_maxx[tid] = lmaxx;
    s_miny[tid] = lminy; s_maxy[tid] = lmaxy;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_loc[tid] = neumaier_combine(s_loc[tid], s_loc[tid + s]);
            s_pas[tid] = neumaier_combine(s_pas[tid], s_pas[tid + s]);
            s_prp[tid] = neumaier_combine(s_prp[tid], s_prp[tid + s]);
            s_shl[tid] = neumaier_combine(s_shl[tid], s_shl[tid + s]);
            s_prd[tid] = neumaier_combine(s_prd[tid], s_prd[tid + s]);
            s_rf[tid]  = neumaier_combine(s_rf[tid],  s_rf[tid + s]);
            s_dS[tid]  = neumaier_combine(s_dS[tid],  s_dS[tid + s]);
            s_cor[tid] = neumaier_combine(s_cor[tid], s_cor[tid + s]);
            s_gang[tid] = neumaier_combine(s_gang[tid], s_gang[tid + s]);
            s_fin[tid]  = neumaier_combine(s_fin[tid],  s_fin[tid + s]);
            s_tent[tid] = neumaier_combine(s_tent[tid], s_tent[tid + s]);
            s_minx[tid] = min(s_minx[tid], s_minx[tid + s]);
            s_maxx[tid] = max(s_maxx[tid], s_maxx[tid + s]);
            s_miny[tid] = min(s_miny[tid], s_miny[tid + s]);
            s_maxy[tid] = max(s_maxy[tid], s_maxy[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        m.has_shell = (any_sh_ch ? 1u : 0u) | (any_rf_ch ? 2u : 0u) | (any_soft_ch ? 4u : 0u)
                    | (any_fin_ch ? 8u : 0u) | (any_sens_ch ? 16u : 0u);
        m.min_x = s_minx[0]; m.max_x = s_maxx[0];
        m.min_y = s_miny[0]; m.max_y = s_maxy[0];
        float m_loc_tot = s_loc[0].x + s_loc[0].y;
        float m_pas_tot = s_pas[0].x + s_pas[0].y;
        float m_prop_tot = s_prp[0].x + s_prp[0].y;
        float m_shell_tot = s_shl[0].x + s_shl[0].y;
        float m_pred_gl_tot = s_prd[0].x + s_prd[0].y;
        float m_reef_gl_tot = s_rf[0].x + s_rf[0].y;
        float m_core_tot = s_cor[0].x + s_cor[0].y;
        float m_gang_tot = s_gang[0].x + s_gang[0].y;
        float m_fin_tot  = s_fin[0].x  + s_fin[0].y;
        float m_tent_tot = s_tent[0].x + s_tent[0].y;
        float dS_val = s_dS[0].x + s_dS[0].y;

        m.m_loc_tot = m_loc_tot;
        m.m_pas_tot = m_pas_tot;
        m.m_prop_tot = m_prop_tot;
        m.m_shell_tot = m_shell_tot;
        m.m_pred_gl_tot = m_pred_gl_tot;
        m.m_gang_tot = m_gang_tot;
        m.m_tent_tot = m_tent_tot;
        m.has_m2_phi = 0u;
        m.m2_phi = 0.0f;
        m.dS_org += dS_val;

        float u_bite_drag = clamp(0.50f + 0.50f * m.nn_out2, 0.0f, 1.0f);
        float sh_mult = max(cfg.shell_drag_mult, 1.0f);
        float fin_drag_w = (cfg.enable_fin != 0u) ? 0.12f : 1.0f;
        float u_tent_c = (cfg.enable_tentacle != 0u) ? clamp(m.nn_out6, -1.0f, 1.0f) : 0.0f;
        float tent_drag_w = (cfg.enable_tentacle != 0u)
            ? ((u_tent_c >= 0.0f) ? (0.85f + 1.35f * u_tent_c) : (0.85f + 0.55f * u_tent_c)) : 1.0f;
        float m_pas_drag = (m_pas_tot - m_shell_tot - m_fin_tot - m_tent_tot)
                         + sh_mult * m_shell_tot + fin_drag_w * m_fin_tot + tent_drag_w * m_tent_tot;
        float u_jaw_ex = max(0.0f, u_bite_drag - 0.50f);
        float m_tot = m_loc_tot + m_pas_tot;
        float jaw_drag = (0.06f * u_bite_drag + 0.35f * u_jaw_ex) * (m_pred_gl_tot / (m_tot + 1e-6f));
        m.mu_pas = 1.0f / (1.0f + cfg.c_pas * (m_pas_drag / (m_loc_tot + 1e-6f)) + jaw_drag);
        float fin_frac = (m_tot > 1e-6f) ? (m_fin_tot / m_tot) : 0.0f;
        m.fin_eff = (cfg.enable_fin != 0u && fin_frac > 1e-6f) ? (fin_frac / (fin_frac + 0.20f)) : 0.0f;
        m.shell_frac = (m_tot > 1e-6f) ? (m_shell_tot / m_tot) : 0.0f;
        float reef_gl_frac = (m_tot > 1e-6f) ? (m_reef_gl_tot / m_tot) : 0.0f;
        m.phi_bulk = clamp(1.15f - 1.6f * (m.shell_frac + 2.5f * reef_gl_frac), 0.20f, 1.15f);
        m.prop_throttle = m.has_expressed_prop ? clamp(1.0f + 0.45f * m.nn_out0, 0.55f, 1.45f) : 1.0f;

        // Oriented kernel rebuild logic matching cfl_core.c
        bool prop_oriented = (m.has_expressed_prop && m_prop_tot > 1e-6f && m.has_heading);
        bool need = false;
        bool ori = false;
        float ang = 0.0f;
        if (m.kernels_dirty) {
            need = true;
            ori = (prop_oriented && m_core_tot > 1e-6f);
            ang = ori ? atan2(m.heading_y, m.heading_x) : 0.0f;
        } else if (prop_oriented) {
            float head_ang = atan2(m.heading_y, m.heading_x);
            float da = fabs(head_ang - m.last_kernel_heading_ang);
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

// R3.3 Mass-conserving zero-mean m=2 quadrupolar symmetry-breaking micro-fluctuation
// Dispatch: grid=(active_span, 1, 1), tg=(256, 1, 1)
kernel void k_apply_m2_asym(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device float *buf_A [[buffer(2)]],
    device float *buf_q [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_mold[256];
    threadgroup float2 s_sx[256];
    threadgroup float2 s_sy[256];
    threadgroup float2 s_sxx[256];
    threadgroup float2 s_sxy[256];
    threadgroup float2 s_syy[256];
    threadgroup float2 s_cxx[256];
    threadgroup float2 s_cxy[256];
    threadgroup float2 s_cr2[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    float hs_m2 = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    float hs2_m2 = hs_m2 * hs_m2;
    float R_cap_scl = max(8.0f, clamp(m.R, 7.0f, 15.0f)) / 8.0f;
    float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;
    bool cd_ok = (m.age >= (int)cfg.T_mat && m.bud_cooldown == 0);
    float m_tot_m2 = m.m_loc_tot + m.m_pas_tot;
    bool stat_m2 = (!m.has_expressed_prop && cd_ok && m.m_loc_tot > 140.0f * hs2_m2);
    bool swim_m2 = (m.has_expressed_prop && (cd_ok || m_tot_m2 > 1.45f * m_cap_R) && m_tot_m2 > 1.25f * m_cap_R);
    if (!cfg.enable_pde_mitosis || !(stat_m2 || swim_m2) || cfg.mitosis_asym_eps <= 0.0f) {
        if (tid == 0) {
            m.has_m2_phi = 0u;
            m.m2_phi = 0.0f;
        }
        return;
    }

    const uint T = cfg.T, ttot = cfg.ttot;
    const float ctx = m.core_com_tx, cty = m.core_com_ty;
    const float inv_4hs2 = 1.0f / (4.0f * hs2_m2);
    const float eps_asym = cfg.mitosis_asym_eps;
    device float *a0 = buf_A + slot * CFL_MAX_CH * ttot;
    device float *qbuf = buf_q + slot * ttot;

    float2 acc_mold = float2(0.0f), acc_sx = float2(0.0f), acc_sy = float2(0.0f);
    float2 acc_sxx  = float2(0.0f), acc_sxy = float2(0.0f), acc_syy = float2(0.0f);
    float2 acc_cxx  = float2(0.0f), acc_cxy = float2(0.0f), acc_cr2 = float2(0.0f);
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float v = a0[idx];
        if (v > 0.0f) {
            uint x = idx % T, y = idx / T;
            float dx = torus_delta_f((float)x, ctx, (float)T);
            float dy = torus_delta_f((float)y, cty, (float)T);
            acc_mold = neumaier_add(acc_mold, v);
            acc_sx   = neumaier_add(acc_sx,   v * dx);
            acc_sy   = neumaier_add(acc_sy,   v * dy);
            acc_sxx  = neumaier_add(acc_sxx,  v * (dx * dx));
            acc_sxy  = neumaier_add(acc_sxy,  v * (dx * dy));
            acc_syy  = neumaier_add(acc_syy,  v * (dy * dy));
            acc_cxx  = neumaier_add(acc_cxx,  v * (dx * dx - dy * dy));
            acc_cxy  = neumaier_add(acc_cxy,  v * (2.0f * dx * dy));
            acc_cr2  = neumaier_add(acc_cr2,  v * (dx * dx + dy * dy));
        }
    }
    s_mold[tid] = acc_mold;
    s_sx[tid] = acc_sx;   s_sy[tid] = acc_sy;
    s_sxx[tid] = acc_sxx; s_sxy[tid] = acc_sxy; s_syy[tid] = acc_syy;
    s_cxx[tid] = acc_cxx; s_cxy[tid] = acc_cxy; s_cr2[tid] = acc_cr2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_mold[tid] = neumaier_combine(s_mold[tid], s_mold[tid + s]);
            s_sx[tid]   = neumaier_combine(s_sx[tid],   s_sx[tid + s]);
            s_sy[tid]   = neumaier_combine(s_sy[tid],   s_sy[tid + s]);
            s_sxx[tid]  = neumaier_combine(s_sxx[tid],  s_sxx[tid + s]);
            s_sxy[tid]  = neumaier_combine(s_sxy[tid],  s_sxy[tid + s]);
            s_syy[tid]  = neumaier_combine(s_syy[tid],  s_syy[tid + s]);
            s_cxx[tid]  = neumaier_combine(s_cxx[tid],  s_cxx[tid + s]);
            s_cxy[tid]  = neumaier_combine(s_cxy[tid],  s_cxy[tid + s]);
            s_cr2[tid]  = neumaier_combine(s_cr2[tid],  s_cr2[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_old = s_mold[0].x + s_mold[0].y;
    float sx    = s_sx[0].x   + s_sx[0].y;
    float sy    = s_sy[0].x   + s_sy[0].y;
    float sxx   = s_sxx[0].x  + s_sxx[0].y;
    float sxy   = s_sxy[0].x  + s_sxy[0].y;
    float syy   = s_syy[0].x  + s_syy[0].y;
    float cxx   = s_cxx[0].x  + s_cxx[0].y;
    float cxy   = s_cxy[0].x  + s_cxy[0].y;
    float cr2   = s_cr2[0].x  + s_cr2[0].y;
    float aniso = sqrt(cxx * cxx + cxy * cxy) / (cr2 + 1e-9f);
    float phi;
    if (aniso > 0.04f) {
        phi = 0.5f * atan2(cxy, cxx);
    } else {
        uint h = m.org_id * 747796405u + 2891336453u;
        phi = (float)(h & 0xFFFFu) * (6.2831853f / 65536.0f);
    }
    if (tid == 0) {
        m.has_m2_phi = 1u;
        m.m2_phi = phi;
    }

    float2 acc_b0 = float2(0.0f), acc_b1 = float2(0.0f), acc_b2 = float2(0.0f);
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float v = a0[idx];
        float q = 0.0f;
        if (v > 0.0f) {
            uint x = idx % T, y = idx / T;
            float dx = torus_delta_f((float)x, ctx, (float)T);
            float dy = torus_delta_f((float)y, cty, (float)T);
            float r2 = dx * dx + dy * dy;
            if (r2 > 1e-12f) {
                float r_supp = min(1.0f, r2 * inv_4hs2);
                float ang = atan2(dy, dx);
                q = cos(2.0f * (ang - phi)) * r_supp;
                float vq = v * q;
                acc_b0 = neumaier_add(acc_b0, vq);
                acc_b1 = neumaier_add(acc_b1, vq * dx);
                acc_b2 = neumaier_add(acc_b2, vq * dy);
            }
        }
        qbuf[idx] = q;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_cxx[tid] = acc_b0; s_cxy[tid] = acc_b1; s_cr2[tid] = acc_b2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_cxx[tid] = neumaier_combine(s_cxx[tid], s_cxx[tid + s]);
            s_cxy[tid] = neumaier_combine(s_cxy[tid], s_cxy[tid + s]);
            s_cr2[tid] = neumaier_combine(s_cr2[tid], s_cr2[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_old > 1e-9f) {
        float b0 = s_cxx[0].x + s_cxx[0].y;
        float b1 = s_cxy[0].x + s_cxy[0].y;
        float b2 = s_cr2[0].x + s_cr2[0].y;

        float d00 = sxx * syy - sxy * sxy;
        float d01 = sy  * sxy - sx  * syy;
        float d02 = sx  * sxy - sy  * sxx;
        float det = m_old * d00 + sx * d01 + sy * d02;
        float c0 = b0 / m_old, cx_p = 0.0f, cy_p = 0.0f;
        if (fabs(det) > 1e-12f * m_old * (sxx * syy + 1.0f)) {
            float inv_det = 1.0f / det;
            float i00 = d00 * inv_det, i01 = d01 * inv_det, i02 = d02 * inv_det;
            float i11 = (m_old * syy - sy * sy) * inv_det;
            float i12 = (sy * sx - m_old * sxy) * inv_det;
            float i22 = (m_old * sxx - sx * sx) * inv_det;
            c0   = i00 * b0 + i01 * b1 + i02 * b2;
            cx_p = i01 * b0 + i11 * b1 + i12 * b2;
            cy_p = i02 * b0 + i12 * b1 + i22 * b2;
        }

        float local_max_q = 0.0f;
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            if (a0[idx] > 0.0f) {
                uint x = idx % T, y = idx / T;
                float dx = torus_delta_f((float)x, ctx, (float)T);
                float dy = torus_delta_f((float)y, cty, (float)T);
                float qe = qbuf[idx] - (c0 + cx_p * dx + cy_p * dy);
                qbuf[idx] = qe;
                local_max_q = max(local_max_q, fabs(qe));
            }
        }
        s_sx[tid].x = local_max_q;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_sx[tid].x = max(s_sx[tid].x, s_sx[tid + s].x);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float max_q = s_sx[0].x;
        float eps_use = eps_asym;
        if (eps_use * max_q > 0.009f) eps_use = 0.009f / max_q;

        float2 acc_mnew = float2(0.0f);
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            float v = a0[idx];
            if (v > 0.0f) {
                float nv = v * (1.0f + eps_use * qbuf[idx]);
                a0[idx] = nv;
                acc_mnew = neumaier_add(acc_mnew, nv);
            }
        }
        s_sy[tid] = acc_mnew;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float m_new = s_sy[0].x + s_sy[0].y;
        if (m_new > 1e-9f) {
            float dm = (s_mold[0].x - s_sy[0].x) + (s_mold[0].y - s_sy[0].y);
            float rescale = 1.0f + dm / m_new;
            for (uint idx = tid; idx < ttot; idx += tg_size) {
                if (a0[idx] > 0.0f) a0[idx] *= rescale;
            }
        }
    }
}

// Evaluate spatial oriented kernel into buf_tmp[item].x (real) and sum for normalization
// Dispatch: grid=(1, 1, n_ker_items), tg=(256, 1, 1)
struct CflMetalKerBuildItem {
    uint slot;
    uint ch;
    uint kind; // 0 = self, 1 = from_core, 2 = to_core
    float a1;
    float a2;
    float hx;
    float hy;
    float R_base;
    CflMetalKernelSpec ks;
};

kernel void k_eval_oriented_kernel(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalKerBuildItem *items [[buffer(1)]],
    device float2 *buf_dst [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint item_idx [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_sum[256];
    const CflMetalKerBuildItem it = items[item_idx];
    const uint T = cfg.T;
    const uint ttot = cfg.ttot;
    const int halfT = (int)(T >> 1);
    const bool use_asym = (fabs(it.a1) > 1e-6f || fabs(it.a2) > 1e-6f);

    device float2 *dst = buf_dst + item_idx * ttot;
    float2 acc = float2(0.0f);
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        int y = (int)(idx / T);
        int x = (int)(idx % T);
        int dy = (y <= halfT) ? y : (y - (int)T);
        int dx = (x <= halfT) ? x : (x - (int)T);
        float dist = sqrt((float)(dx * dx + dy * dy));
        float v = eval_kernel_val_m(it.ks, dist, it.R_base);
        if (use_asym && v > 0.0f) {
            float c1 = ((float)dx * it.hx + (float)dy * it.hy) / (dist + 1e-6f);
            float c2 = 2.0f * c1 * c1 - 1.0f;
            v *= max(0.05f, 1.0f + it.a1 * c1 + it.a2 * c2);
        }
        dst[idx] = float2(v, 0.0f);
        acc = neumaier_add(acc, v);
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] = neumaier_combine(s_sum[tid], s_sum[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = s_sum[0].x + s_sum[0].y;
    if (total > 1e-12f) {
        float inv = 1.0f / total;
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            dst[idx].x *= inv;
        }
    }
}

kernel void k_copy_built_kernels(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const CflMetalKerBuildItem *items [[buffer(2)]],
    device const float2 *buf_built [[buffer(3)]],
    device float2 *buf_K_self [[buffer(4)]],
    device float2 *buf_K_fc [[buffer(5)]],
    device float2 *buf_K_tc [[buffer(6)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint idx = gpos.x;
    uint item_idx = gpos.z;
    if (idx >= cfg.ttot) return;
    const CflMetalKerBuildItem it = items[item_idx];
    float2 val = buf_built[item_idx * cfg.ttot + idx];
    if (it.kind == 0u) {
        buf_K_self[(it.slot * CFL_MAX_CH + it.ch) * cfg.ttot + idx] = val;
        if (idx == 0u && it.ch == 0u) {
            metas[it.slot].kernels_dirty = 0u;
            metas[it.slot].has_oriented_kernels = metas[it.slot].rebuild_oriented;
            metas[it.slot].last_kernel_heading_ang = metas[it.slot].rebuild_ang;
            metas[it.slot].needs_kernel_rebuild = 0u;
        }
    } else if (it.kind == 1u) {
        buf_K_fc[(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;
    } else {
        buf_K_tc[(it.slot * (CFL_MAX_CH - 1) + (it.ch - 1u)) * cfg.ttot + idx] = val;
    }
}

// =========================================================================
// 3. Convolution & Affinity U[c] Kernels
// =========================================================================
kernel void k_zero_U(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device float *buf_U [[buffer(1)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint idx = gpos.x;
    uint slot_ch = gpos.z;
    if (idx >= cfg.ttot) return;
    buf_U[slot_ch * cfg.ttot + idx] = 0.0f;
}

// Complex multiply A_hat * K_hat -> buf_tmp
kernel void k_convolve_mul(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalConvItem *items [[buffer(1)]],
    device const float2 *buf_A_hat [[buffer(2)]],
    device const float2 *buf_K_self [[buffer(3)]],
    device const float2 *buf_K_fc [[buffer(4)]],
    device const float2 *buf_K_tc [[buffer(5)]],
    device float2 *buf_tmp [[buffer(6)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint idx = gpos.x;
    uint item_idx = gpos.z;
    if (idx >= cfg.ttot) return;
    const CflMetalConvItem it = items[item_idx];
    float2 a = buf_A_hat[(it.slot * CFL_MAX_CH + it.src_ch) * cfg.ttot + idx];
    float2 k;
    if (it.ker_kind == 0u) {
        k = buf_K_self[(it.slot * CFL_MAX_CH + it.dst_ch) * cfg.ttot + idx];
    } else if (it.ker_kind == 1u) {
        k = buf_K_fc[(it.slot * (CFL_MAX_CH - 1) + (it.dst_ch - 1u)) * cfg.ttot + idx];
    } else {
        k = buf_K_tc[(it.slot * (CFL_MAX_CH - 1) + (it.src_ch - 1u)) * cfg.ttot + idx];
    }
    buf_tmp[item_idx * cfg.ttot + idx] = cmul(a, k);
}

// Accumulate to_core growth from buf_tmp (after IFFT) into U[0] (1 thread per pixel, loops over items or slot)
// Actually, for ker_kind == 2, we run k_fft2d_col_c2c(INV) into buf_tmp, then k_accum_to_core per active slot!
kernel void k_accum_to_core_U(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const uint *tc_item_of_slot_ch [[buffer(2)]], // n_slots * CFL_MAX_CH, UINT_MAX if none
    device const float2 *buf_tmp [[buffer(3)]],
    device float *buf_U [[buffer(4)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint idx = gpos.x;
    uint slot = gpos.z;
    if (idx >= cfg.ttot) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive || !m.has_expressed_prop) return;

    const float inv_ttot = 1.0f / (float)cfg.ttot;
    float sum_u0 = 0.0f;
    for (uint c = 1u; c < m.n_ch; c++) {
        uint item_idx = tc_item_of_slot_ch[slot * CFL_MAX_CH + c];
        if (item_idx == 0xFFFFFFFFu) continue;
        const CflMetalKernelSpec ks = m.k_tc[c];
        float h = ks.h * m.prop_throttle;
        float inv2s2 = 1.0f / (2.0f * ks.sigma * ks.sigma);
        float d = buf_tmp[item_idx * cfg.ttot + idx].x * inv_ttot - ks.mu;
        sum_u0 += h * (2.0f * exp(-d * d * inv2s2) - 1.0f);
    }
    buf_U[slot * CFL_MAX_CH * cfg.ttot + idx] += sum_u0;
}

// Prepare P_prop = sum(A_hat_prop) * Kpol_hat into buf_tmp[item_idx]
kernel void k_pprop_mul(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const uint *pprop_slots [[buffer(2)]],
    device const float2 *buf_A_hat [[buffer(3)]],
    device const float2 *buf_Kpol [[buffer(4)]],
    device float2 *buf_tmp [[buffer(5)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint idx = gpos.x;
    uint item_idx = gpos.z;
    if (idx >= cfg.ttot) return;
    uint slot = pprop_slots[item_idx];
    const CflMetalOrgMeta m = metas[slot];
    float2 sum_a = float2(0.0f);
    for (uint c = 1u; c < m.n_ch; c++) {
        if (m.organ_expressed[c] && m.organ_type[c] == 1u) {
            sum_a += buf_A_hat[(slot * CFL_MAX_CH + c) * cfg.ttot + idx];
        }
    }
    buf_tmp[item_idx * cfg.ttot + idx] = cmul(sum_a, buf_Kpol[idx]);
}

// Reduce max(0, tmp.x * inv_ttot) -> meta.p_prop_max
kernel void k_pprop_max(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const uint *pprop_slots [[buffer(2)]],
    device const float2 *buf_tmp [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint item_idx [[threadgroup_position_in_grid]])
{
    threadgroup float smax[256];
    uint slot = pprop_slots[item_idx];
    const uint ttot = cfg.ttot;
    const float inv_ttot = 1.0f / (float)ttot;
    device const float2 *src = buf_tmp + item_idx * ttot;
    float mx = 0.0f;
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float pv = src[idx].x * inv_ttot;
        if (pv > mx) mx = pv;
    }
    smax[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smax[tid] = max(smax[tid], smax[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        metas[slot].p_prop_max = smax[0];
    }
}

// Apply P_prop (if any), P_lat (if any), and beta_seg passive segregation (100% fused, zero extra buffers!)
kernel void k_passive_fields_and_seg(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const uint *slot_to_pprop_item [[buffer(2)]],
    device const float2 *buf_tmp_pprop [[buffer(3)]],
    device const float *buf_A [[buffer(4)]],
    device const float *buf_M_loc [[buffer(5)]],
    device const float *buf_M_own [[buffer(6)]],
    device float *buf_U [[buffer(7)]],
    uint3 gpos [[thread_position_in_grid]])
{
    const uint x = gpos.x;
    const uint y = gpos.y;
    const uint slot = gpos.z;
    const uint T = cfg.T;
    if (x >= T || y >= T) return;

    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive || !m.has_expressed_pas) return;

    const uint ttot = cfg.ttot;
    const uint maskT = cfg.maskT;
    const uint idx = y * T + x;

    // 1. P_prop
    float pv = 0.0f;
    uint pitem = slot_to_pprop_item[slot];
    if (pitem != 0xFFFFFFFFu) {
        pv = max(0.0f, buf_tmp_pprop[pitem * ttot + idx].x / (float)ttot);
        if (m.p_prop_max > 1e-5f) pv /= m.p_prop_max;
    }

    // 2. P_lat
    float plat = 0.0f;
    bool do_plat = (m.has_expressed_prop && m.has_heading);
    if (do_plat) {
        float lx = -m.heading_y;
        float ly =  m.heading_x;
        float inv_R = 1.0f / ((m.R > 1.0f ? m.R : 10.0f) * cfg.hd_scale);
        float inv_2w2 = 1.0f / (2.0f * 0.28f * 0.28f);
        float dx = torus_delta_f((float)x, m.core_com_tx, (float)T);
        float dy = torus_delta_f((float)y, m.core_com_ty, (float)T);
        float d_lat = fabs(dx * lx + dy * ly) * inv_R;
        float dd = d_lat - 0.55f;
        plat = exp(-dd * dd * inv_2w2);
    }

    // Preload 3x3 M_loc and M_own for beta_seg
    float bseg = cfg.beta_seg;
    bool do_bseg = (bseg > 1e-6f);
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    uint i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;
    uint i10 = y  * T + xm, i11 = idx,        i12 = y  * T + xp;
    uint i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;

    float ml00=0, ml01=0, ml02=0, ml10=0, ml11=0, ml12=0, ml20=0, ml21=0, ml22=0;
    float mo00=0, mo01=0, mo02=0, mo10=0, mo11=0, mo12=0, mo20=0, mo21=0, mo22=0;
    if (do_bseg) {
        device const float *ML = buf_M_loc + slot * ttot;
        device const float *MO = buf_M_own + slot * ttot;
        ml00 = ML[i00]; ml01 = ML[i01]; ml02 = ML[i02];
        ml10 = ML[i10]; ml11 = ML[i11]; ml12 = ML[i12];
        ml20 = ML[i20]; ml21 = ML[i21]; ml22 = ML[i22];
        mo00 = MO[i00]; mo01 = MO[i01]; mo02 = MO[i02];
        mo10 = MO[i10]; mo11 = MO[i11]; mo12 = MO[i12];
        mo20 = MO[i20]; mo21 = MO[i21]; mo22 = MO[i22];
    }

    const float inv16 = 1.0f / 16.0f;
    for (uint c = 1u; c < m.n_ch; c++) {
        if (!m.organ_expressed[c] || m.organ_type[c] == 1u) continue;
        float du = 0.0f;
        if (pitem != 0xFFFFFFFFu && fabs(m.h_from_prop[c]) > 1e-6f) {
            du += m.h_from_prop[c] * pv;
        }
        if (do_plat && fabs(m.h_bilat[c]) > 1e-6f) {
            du += m.h_bilat[c] * plat;
        }
        if (do_bseg) {
            device const float *AC = buf_A + (slot * CFL_MAX_CH + c) * ttot;
            float t00 = ml00 + 0.48f * max(0.0f, mo00 - ml00 - AC[i00]);
            float t01 = ml01 + 0.48f * max(0.0f, mo01 - ml01 - AC[i01]);
            float t02 = ml02 + 0.48f * max(0.0f, mo02 - ml02 - AC[i02]);
            float t10 = ml10 + 0.48f * max(0.0f, mo10 - ml10 - AC[i10]);
            float t11 = ml11 + 0.48f * max(0.0f, mo11 - ml11 - AC[i11]);
            float t12 = ml12 + 0.48f * max(0.0f, mo12 - ml12 - AC[i12]);
            float t20 = ml20 + 0.48f * max(0.0f, mo20 - ml20 - AC[i20]);
            float t21 = ml21 + 0.48f * max(0.0f, mo21 - ml21 - AC[i21]);
            float t22 = ml22 + 0.48f * max(0.0f, mo22 - ml22 - AC[i22]);
            float sm = (t00 + 2.0f * t01 + t02 +
                        2.0f * t10 + 4.0f * t11 + 2.0f * t12 +
                        t20 + 2.0f * t21 + t22) * inv16;
            du -= bseg * sm;
        }
        if (du != 0.0f) {
            buf_U[(slot * CFL_MAX_CH + c) * ttot + idx] += du;
        }
    }
}

// =========================================================================
// 4. Steric Pre-Pass, 2-Pass Gaussian Cushion, & Sobel Gradients
// =========================================================================
kernel void k_mark_jaw_reach(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const uint *biting_slots [[buffer(2)]],
    device const float *buf_A [[buffer(3)]],
    device uchar *buf_jaw_mask [[buffer(4)]], // indexed by item_idx * ttot + idx (or slot * ttot)
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, item_idx = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    uint slot = biting_slots[item_idx];
    const CflMetalOrgMeta m = metas[slot];
    uint ttot = cfg.ttot, maskT = cfg.maskT;
    uchar reach = 0;
    for (int dy = -2; dy <= 2 && !reach; dy++) {
        uint py = (uint)((int)y + dy) & maskT;
        for (int dx = -2; dx <= 2; dx++) {
            if (dx * dx + dy * dy > 6) continue;
            uint px = (uint)((int)x + dx) & maskT;
            uint pidx = py * T + px;
            for (uint c = 1u; c < m.n_ch; c++) {
                if (m.organ_expressed[c] && m.organ_type[c] == 4u && m.gland_rx[c] == 4) {
                    if (buf_A[(slot * CFL_MAX_CH + c) * ttot + pidx] > 1e-4f) {
                        reach = 1;
                        break;
                    }
                }
            }
            if (reach) break;
        }
    }
    buf_jaw_mask[slot * ttot + y * T + x] = reach;
}

kernel void k_steric_pre(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const CflMetalNbr *nbrs [[buffer(2)]],
    device const float *buf_M_own [[buffer(3)]],
    device const float *buf_M_sh [[buffer(4)]],
    device const float *buf_M_gang [[buffer(5)]],
    device const uchar *buf_jaw_mask [[buffer(6)]],
    device const uint *buf_occ [[buffer(7)]],
    device float *buf_o_eff [[buffer(8)]],
    device float *buf_col_pre [[buffer(9)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint tx = gpos.x, ty = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (tx >= T || ty >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive || m.nbr_count == 0u) return;

    uint ttot = cfg.ttot, maskN = cfg.maskN;
    uint idx = ty * T + tx;

    float m_own = buf_M_own[slot * ttot + idx];
    uint wx = (uint)(m.ox + (int)tx) & maskN;
    uint wy = (uint)(m.oy + (int)ty) & maskN;
    uint occ = buf_occ[wy * cfg.world_N + wx];
    if (occ == 0u || (m_own > 1e-8f && occ <= 1u)) {
        buf_o_eff[slot * ttot + idx] = 0.0f;
        buf_col_pre[slot * ttot + idx] = 0.0f;
        return;
    }

    float o_kin = 0.0f, col_sum = 0.0f;
    float col_thresh = cfg.col_a_thresh;
    float ksh = cfg.kappa_sh;
    for (uint k = 0u; k < m.nbr_count; k++) {
        CflMetalNbr nb_info = nbrs[m.nbr_offset + k];
        uint j = nb_info.nb_slot;
        const CflMetalOrgMeta nb = metas[j];
        uint ntx = (wx - (uint)nb.ox) & maskN;
        uint nty = (wy - (uint)nb.oy) & maskN;
        if (ntx < nb.min_x || ntx > nb.max_x || nty < nb.min_y || nty > nb.max_y) continue;
        uint nidx = nty * T + ntx;
        float mj = buf_M_own[j * ttot + nidx];
        if (mj <= 1e-8f) continue;
        float msh_j = (nb.has_shell & 1u) ? buf_M_sh[j * ttot + nidx] : 0.0f;
        float msoft_disc_j = (nb.has_shell & 4u) ? buf_M_gang[j * ttot + nidx] : 0.0f;
        float mj_solid = max(0.0f, mj - msoft_disc_j);
        float mj_col = max(0.0f, mj_solid - col_thresh);
        if (nb_info.is_kin) {
            o_kin += mj;
            col_sum += mj_col;
        } else {
            float sh_w = (1.0f + ksh) * max(0.0f, msh_j - 0.5f * col_thresh);
            float soft_col = max(0.0f, mj_col - msh_j);
            bool jaw_reach = (nb_info.is_biting && buf_jaw_mask[j * ttot + nidx] != 0);
            if (m.pred_engulf || jaw_reach) col_sum += 0.12f * soft_col + sh_w;
            else                            col_sum += soft_col + sh_w;
        }
    }
    buf_o_eff[slot * ttot + idx] = o_kin;
    buf_col_pre[slot * ttot + idx] = col_sum;
}

kernel void k_smooth_gauss3_pass1(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *src [[buffer(2)]],
    device float *dst [[buffer(3)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive || !m.has_o_eff_pre) return;

    uint maskT = cfg.maskT, ttot = cfg.ttot;
    device const float *s = src + slot * ttot;
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    float val = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
                 2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
                 s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
    dst[slot * ttot + y * T + x] = val;
}

kernel void k_smooth_gauss3_pass2_tilde(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *o_tmp [[buffer(2)]],
    device const float *buf_M_loc [[buffer(3)]],
    device const float *buf_M_own [[buffer(4)]],
    device float *buf_M_tilde_loc [[buffer(5)]],
    device float *buf_M_tilde_full [[buffer(6)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive) return;

    uint ttot = cfg.ttot;
    uint idx = y * T + x;
    float o_sm = 0.0f;
    if (m.has_o_eff_pre) {
        uint maskT = cfg.maskT;
        device const float *s = o_tmp + slot * ttot;
        uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
        uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
        o_sm = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
                2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
                s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
    }
    buf_M_tilde_loc[slot * ttot + idx]  = buf_M_loc[slot * ttot + idx] + o_sm;
    buf_M_tilde_full[slot * ttot + idx] = buf_M_own[slot * ttot + idx] + o_sm;
}

static inline float gs3_at(device const float *s, uint x, uint y, uint T, uint maskT) {
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    return (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
            2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
            s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
}

kernel void k_sobel_steric(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_M_tilde_loc [[buffer(2)]],
    device const float *buf_M_tilde_full [[buffer(3)]],
    device float2 *buf_gm_loc [[buffer(4)]],
    device float2 *buf_gm_full [[buffer(5)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive) return;

    uint maskT = cfg.maskT, ttot = cfg.ttot;
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;

    device const float *f = buf_M_tilde_loc + slot * ttot;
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
    buf_gm_loc[slot * ttot + y * T + x] = float2(gx, gy);

    if (m.has_expressed_pas) {
        device const float *ff = buf_M_tilde_full + slot * ttot;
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
        buf_gm_full[slot * ttot + y * T + x] = float2(fgx, fgy);
    }
}

kernel void k_smooth_gauss3_pass2_col(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *c_tmp [[buffer(2)]],
    device float *buf_smooth_col [[buffer(3)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive || !m.has_col_pre) return;

    uint ttot = cfg.ttot, maskT = cfg.maskT;
    device const float *s = c_tmp + slot * ttot;
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    float val = (s[ym * T + xm] + 2.0f * s[ym * T + x] + s[ym * T + xp] +
                 2.0f * s[y  * T + xm] + 4.0f * s[y  * T + x] + 2.0f * s[y  * T + xp] +
                 s[yp * T + xm] + 2.0f * s[yp * T + x] + s[yp * T + xp]) * (1.0f / 16.0f);
    buf_smooth_col[slot * ttot + y * T + x] = val;
}

kernel void k_sobel_col(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_smooth_col [[buffer(2)]],
    device float2 *buf_vcol [[buffer(3)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, slot = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalOrgMeta m = metas[slot];
    if (!m.alive) return;

    uint ttot = cfg.ttot, idx = y * T + x;
    if (!m.has_col_pre || cfg.disable_steric != 0u) {
        buf_vcol[slot * ttot + idx] = float2(0.0f);
        return;
    }
    uint maskT = cfg.maskT;
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    device const float *f = buf_smooth_col + slot * ttot;
    float f00 = f[ym * T + xm], f01 = f[ym * T + x], f02 = f[ym * T + xp];
    float f10 = f[y  * T + xm],                      f12 = f[y  * T + xp];
    float f20 = f[yp * T + xm], f21 = f[yp * T + x], f22 = f[yp * T + xp];
    float gx = ((f02 + 2.0f * f12 + f22) - (f00 + 2.0f * f10 + f20)) * 0.125f;
    float gy = ((f20 + 2.0f * f21 + f22) - (f00 + 2.0f * f01 + f02)) * 0.125f;

    float dt_vcx = -cfg.dt * cfg.k_col * gx;
    float dt_vcy = -cfg.dt * cfg.k_col * gy;
    float max_dt_vcol = cfg.col_max_frac * cfg.max_disp;
    float vc2 = dt_vcx * dt_vcx + dt_vcy * dt_vcy;
    if (vc2 > max_dt_vcol * max_dt_vcol) {
        float sc_v = max_dt_vcol / sqrt(vc2);
        dt_vcx *= sc_v;
        dt_vcy *= sc_v;
    }
    buf_vcol[slot * ttot + idx] = float2(dt_vcx, dt_vcy);
}

// =========================================================================
// 5. F_rot Reduction (Zero-Net-Thrust)
// =========================================================================
kernel void k_frot_com_and_compute(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_M_loc [[buffer(2)]],
    device const float *buf_M_own [[buffer(3)]],
    device const float *buf_M_sh [[buffer(4)]],
    device float2 *buf_frot [[buffer(5)]],
    device const float *buf_A [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_lx[256];
    threadgroup float2 s_ly[256];
    threadgroup float2 s_lm[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;
    const uint T = cfg.T, ttot = cfg.ttot;
    device const float *ML = buf_M_loc + slot * ttot;
    device const float *MO = buf_M_own + slot * ttot;
    device const float *MS = buf_M_sh  + slot * ttot;
    device float2 *frot = buf_frot + slot * ttot;

    float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;
    float fin_eff = m.fin_eff;
    float mu_pas_eff = m.mu_pas;
    float hs_m2 = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    float hs2_m2 = hs_m2 * hs_m2;

    float ell_yaw = 0.0f;
    float form_ex = 0.0f;
    float mu_hydro = 1.0f;
    float u_yaw = 0.0f;
    float cx = 0.0f, cy = 0.0f, lm = 0.0f;
    if (m.has_expressed_prop && m.m_loc_tot > 1e-6f) {
        float2 ax = float2(0.0f), ay = float2(0.0f), am = float2(0.0f);
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            float ml = ML[idx];
            if (ml <= 0.0f) continue;
            float x = (float)(idx % T);
            float y = (float)(idx / T);
            ax = neumaier_add(ax, ml * x);
            ay = neumaier_add(ay, ml * y);
            am = neumaier_add(am, ml);
        }
        s_lx[tid] = ax; s_ly[tid] = ay; s_lm[tid] = am;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        lm = s_lm[0].x + s_lm[0].y;
        if (lm > 1e-9f) {
            cx = (s_lx[0].x + s_lx[0].y) / lm;
            cy = (s_ly[0].x + s_ly[0].y) / lm;
            if (m.has_heading != 0u && cfg.enable_hydro_shape != 0u) {
                float R_eff = (m.R > 1.0f ? m.R : 8.0f) * hs_m2;
                float hx = m.heading_x, hy = m.heading_y;
                float lx = -hy, ly = hx;
                float sh_m = max(cfg.shell_drag_mult, 1.0f);
                bool has_sh = (m.has_shell & 1u) != 0u;
                bool has_fin = (cfg.enable_fin != 0u) && ((m.has_shell & 8u) != 0u);
                bool has_sens = (m.has_shell & 16u) != 0u;
                uint n_ch = m.n_ch;
                float2 an1 = float2(0.0f), an2 = float2(0.0f), adl = float2(0.0f);
                float2 axp = float2(0.0f), avp = float2(0.0f), adp = float2(0.0f);
                float2 avl = float2(0.0f), adr = float2(0.0f);
                for (uint idx = tid; idx < ttot; idx += tg_size) {
                    float mo = MO[idx];
                    if (mo <= 0.0f) continue;
                    float msh = has_sh ? MS[idx] : 0.0f;
                    float mfin = 0.0f, msens = 0.0f;
                    if (has_fin || has_sens) {
                        for (uint c = 1u; c < n_ch; c++) {
                            if (!m.organ_expressed[c]) continue;
                            uint tp = m.organ_type[c];
                            if (tp == 7u && has_fin) mfin += buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];
                            else if (tp == 3u || tp == 5u) msens += buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];
                        }
                    }
                    float m_hull = mo - msens;
                    if (m_hull <= 1e-7f) continue;
                    float m_base = max(0.0f, m_hull - msh - mfin);
                    float wd_lat  = m_base + sh_m * msh + 2.20f * mfin;
                    float wd_par  = m_base + sh_m * msh + 1.00f * mfin;
                    float wd_perp = m_base + sh_m * msh + 0.15f * mfin;
                    float dx = (float)(idx % T) - cx;
                    float dy = (float)(idx / T) - cy;
                    float rp = dx * hx + dy * hy;
                    float yl = dx * lx + dy * ly;
                    an1 = neumaier_add(an1, wd_lat  * yl);
                    an2 = neumaier_add(an2, wd_lat  * yl * fabs(yl));
                    adl = neumaier_add(adl, wd_lat);
                    axp = neumaier_add(axp, wd_lat  * rp);
                    avp = neumaier_add(avp, wd_par  * rp * rp);
                    adp = neumaier_add(adp, wd_par);
                    avl = neumaier_add(avl, wd_perp * yl * yl);
                    adr = neumaier_add(adr, wd_perp);
                }
                s_lx[tid] = an1; s_ly[tid] = an2; s_lm[tid] = adl;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float num1_v  = s_lx[0].x + s_lx[0].y;
                float num2_v  = s_ly[0].x + s_ly[0].y;
                float den_lat = s_lm[0].x + s_lm[0].y;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s_lx[tid] = axp; s_ly[tid] = avp; s_lm[tid] = adp;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                        s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sum_xp  = s_lx[0].x + s_lx[0].y;
                float var_par = s_ly[0].x + s_ly[0].y;
                float den_par = s_lm[0].x + s_lm[0].y;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                s_lx[tid] = avl; s_ly[tid] = adr;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = tg_size >> 1; s > 0; s >>= 1) {
                    if (tid < s) {
                        s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                        s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float var_perp = s_lx[0].x + s_lx[0].y;
                float den_perp = s_ly[0].x + s_ly[0].y;
                if (den_lat > 1e-6f && den_par > 1e-6f && den_perp > 1e-6f) {
                    float ell1 = num1_v / (den_lat * R_eff);
                    float ell2 = num2_v / (den_lat * R_eff * R_eff);
                    ell_yaw = clamp(ell1 + 0.65f * ell2, -1.0f, 1.0f);
                    float x_cp = clamp(sum_xp / (den_lat * R_eff), -1.0f, 1.0f);
                    float stab_mult = clamp(1.0f + 0.50f * x_cp, 0.55f, 1.45f);
                    if (cfg.kappa_yaw > 0.0f) {
                        u_yaw = clamp(cfg.kappa_yaw * stab_mult * m.last_swim_fwd * ell_yaw, -1.25f, 1.25f);
                    }
                    float fineness = clamp(sqrt((var_perp / den_perp + 1.0f) / (var_par / den_par + 1.0f)), 0.30f, 3.0f);
                    form_ex = max(0.0f, fineness - 0.60f);
                    if (cfg.k_form > 0.0f && form_ex > 0.0f) {
                        mu_hydro = 1.0f / (1.0f + cfg.k_form * form_ex);
                    }
                    if (fin_eff > 1e-6f) {
                        float sym_f = max(0.0f, 1.0f - fabs(ell_yaw));
                        mu_pas_eff = min(1.0f,  mu_pas_eff * (1.0f + 0.35f * fin_eff * sym_f));
                        mu_hydro   = min(1.42f, mu_hydro   * (1.0f + 0.68f * fin_eff * sym_f));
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
    float u_rot = u_turn * (1.0f + 0.65f * fin_eff) + u_yaw;
    bool do_rot = (m.has_expressed_prop && fabs(u_rot) > 1e-5f && lm > 1e-9f);
    float R_cap_scl = max(8.0f, clamp(m.R, 7.0f, 15.0f)) / 8.0f;
    float m_cap_R = 135.0f * (R_cap_scl * R_cap_scl) * hs2_m2;
    float m_ext_trig  = m.has_expressed_prop ? (1.35f * m_cap_R) : (185.0f * hs2_m2);
    float m_check_ext = m.has_expressed_prop ? (m.m_loc_tot + m.m_pas_tot) : m.m_loc_tot;
    bool do_ext = (m.has_m2_phi != 0u && m_check_ext > m_ext_trig);
    float off_rx = 0.0f, off_ry = 0.0f;
    if (do_rot) {
        float prop_ratio = m.m_prop_tot / (m.m_loc_tot + 1e-6f);
        float gain = cfg.kappa_turn * u_rot * prop_ratio * mu_pas_eff;
        float max_frot = cfg.max_rot_disp / cfg.dt;

        float2 afx = float2(0.0f), afy = float2(0.0f);
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            float rx = (float)(idx % T) - cx;
            float ry = (float)(idx / T) - cy;
            float r = sqrt(rx * rx + ry * ry);
            float inv = 1.0f / (r + 3.0f);
            float fx = -ry * inv * gain;
            float fy =  rx * inv * gain;
            float fn = sqrt(fx * fx + fy * fy);
            if (fn > max_frot) {
                float sc = max_frot / fn;
                fx *= sc; fy *= sc;
            }
            frot[idx] = float2(fx, fy);
            float ml = ML[idx];
            afx = neumaier_add(afx, ml * fx);
            afy = neumaier_add(afy, ml * fy);
        }
        s_lx[tid] = afx; s_ly[tid] = afy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        off_rx = (s_lx[0].x + s_lx[0].y) / lm;
        off_ry = (s_ly[0].x + s_ly[0].y) / lm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float off_ex = 0.0f, off_ey = 0.0f;
    if (do_ext) {
        float ramp_den = m.has_expressed_prop ? (50.0f * (R_cap_scl * R_cap_scl) * hs2_m2) : (50.0f * hs2_m2);
        float ext_amp = (m.has_expressed_prop ? 0.35f : 0.25f) * clamp((m_check_ext - m_ext_trig) / ramp_den, 0.0f, 1.0f);
        float cphi = cos(m.m2_phi), sphi = sin(m.m2_phi);
        float ctx = m.core_com_tx, cty = m.core_com_ty;
        float max_fext = 0.6f * cfg.max_rot_disp / cfg.dt;
        float2 afx = float2(0.0f), afy = float2(0.0f), alm = float2(0.0f);
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            float ml = ML[idx];
            if (ml <= 0.0f) {
                if (!do_rot) frot[idx] = float2(0.0f);
                continue;
            }
            float dx = torus_delta_f((float)(idx % T), ctx, (float)T);
            float dy = torus_delta_f((float)(idx / T), cty, (float)T);
            float x_par = dx * cphi + dy * sphi;
            float y_perp = -dx * sphi + dy * cphi;
            float fx = ext_amp * (x_par * cphi + y_perp * sphi);
            float fy = ext_amp * (x_par * sphi - y_perp * cphi);
            float fn = sqrt(fx * fx + fy * fy);
            if (fn > max_fext) {
                float sc = max_fext / fn;
                fx *= sc; fy *= sc;
            }
            if (do_rot) frot[idx] += float2(fx, fy);
            else        frot[idx]  = float2(fx, fy);
            afx = neumaier_add(afx, ml * fx);
            afy = neumaier_add(afy, ml * fy);
            alm = neumaier_add(alm, ml);
        }
        s_lx[tid] = afx; s_ly[tid] = afy; s_lm[tid] = alm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                s_lx[tid] = neumaier_combine(s_lx[tid], s_lx[tid + s]);
                s_ly[tid] = neumaier_combine(s_ly[tid], s_ly[tid + s]);
                s_lm[tid] = neumaier_combine(s_lm[tid], s_lm[tid + s]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float lm_e = s_lm[0].x + s_lm[0].y;
        if (lm_e > 1e-9f) {
            off_ex = (s_lx[0].x + s_lx[0].y) / lm_e;
            off_ey = (s_ly[0].x + s_ly[0].y) / lm_e;
        }
    }
    if (tid == 0) {
        if (do_rot || do_ext) {
            m.has_rot = 1u;
            if (do_rot) { m.loc_cx = cx; m.loc_cy = cy; }
            m.frot_off_x = off_rx + off_ex;
            m.frot_off_y = off_ry + off_ey;
        } else {
            m.has_rot = 0u;
        }
    }
}

// =========================================================================
// 6. Flow Displacements & Race-Free Gather Conservative Reintegration
// =========================================================================
inline float2 sobel_u_at(device const float *U, uint x, uint y, uint T, uint maskT) {
    uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
    uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
    float tl = U[ym * T + xm], tc = U[ym * T + x], tr = U[ym * T + xp];
    float ml = U[y  * T + xm],                    mr = U[y  * T + xp];
    float bl = U[yp * T + xm], bc = U[yp * T + x], br = U[yp * T + xp];
    return float2(((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f,
                  ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f);
}

// Core (c = 0): computes disp[slot, 0] and reduces d_core_rel_x, d_core_rel_y!
kernel void k_flow_disp_core(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    device const float *buf_U [[buffer(3)]],
    device const float *buf_M_tilde_loc [[buffer(4)]],
    device const float2 *buf_gm_loc [[buffer(5)]],
    device const float2 *buf_frot [[buffer(6)]],
    device const float *w_u_bg_x [[buffer(7)]],
    device const float *w_u_bg_y [[buffer(8)]],
    device const float *w_B [[buffer(9)]],
    device const float *w_B_wall_gx [[buffer(10)]],
    device const float *w_B_wall_gy [[buffer(11)]],
    device float2 *buf_disp [[buffer(12)]],
    device const float2 *buf_vcol [[buffer(13)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_sx[256];
    threadgroup float2 s_sy[256];
    threadgroup float2 s_sm[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT;
    const uint N = cfg.world_N, maskN = cfg.maskN;
    const float dt = cfg.dt, max_disp = cfg.max_disp;
    const float fscale = m.flow_scale * cfg.hd_scale;
    const float rscale = cfg.disable_steric ? 0.0f : (m.rep_scale * cfg.rep_scale_mult * cfg.hd_scale);
    const float th_eff = m.theta_A * cfg.theta_A_mult;
    const float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);
    const float n_st = m.n_steric;
    const bool no_st = (cfg.disable_steric != 0u);
    const bool use_vcol = (!no_st && m.has_col_pre != 0u);
    const bool reef_on = (cfg.enable_reef != 0u);
    const bool is_reef_builder = (m.has_shell & 2u) != 0u;
    const float wall_coef = is_reef_builder ? 0.20f : -m.phi_bulk;

    device const float *A0 = buf_A + slot * CFL_MAX_CH * ttot;
    device const float *U0 = buf_U + slot * CFL_MAX_CH * ttot;
    device const float *MT = buf_M_tilde_loc + slot * ttot;
    device const float2 *GM = buf_gm_loc + slot * ttot;
    device const float2 *FR = buf_frot + slot * ttot;
    device const float2 *VC = buf_vcol + slot * ttot;
    device float2 *D0 = buf_disp + slot * CFL_MAX_CH * ttot;

    float2 asx = float2(0.0f), asy = float2(0.0f), asm_m = float2(0.0f);
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float m_cell = A0[idx];
        if (m_cell <= 1e-8f) {
            D0[idx] = float2(0.0f);
            continue;
        }
        uint x = idx % T, y = idx / T;
        float alpha = 0.0f;
        if (!no_st) {
            float r = MT[idx] * inv_th;
            alpha = (r >= 1.0f) ? 1.0f : ((r > 0.0f) ? pow(r, n_st) : 0.0f);
        }
        uint wx = (uint)(m.ox + (int)x) & maskN;
        uint wy = (uint)(m.oy + (int)y) & maskN;
        uint wi = wy * N + wx;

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

        float2 dt_vc = use_vcol ? VC[idx] : float2(0.0f);
        float dx_swim_rel = dt * fx;
        float dy_swim_rel = dt * fy;
        float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;
        if (d2_swim > max_disp * max_disp) {
            float sc = max_disp / sqrt(d2_swim);
            dx_swim_rel *= sc; dy_swim_rel *= sc;
        }
        float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;
        float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;
        float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;
        float dx = dx_swim_rel + dt_vc.x + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];
        float dy = dy_swim_rel + dt_vc.y + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];
        float d2_tot = dx * dx + dy * dy;
        float hard_cap = 1.90f;
        if (d2_tot > hard_cap * hard_cap) {
            float sc = hard_cap / sqrt(d2_tot);
            dx *= sc; dy *= sc;
        }
        D0[idx] = float2(dx, dy);
        asx = neumaier_add(asx, m_cell * dx_swim_rel);
        asy = neumaier_add(asy, m_cell * dy_swim_rel);
        asm_m = neumaier_add(asm_m, m_cell);
    }

    s_sx[tid] = asx; s_sy[tid] = asy; s_sm[tid] = asm_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]);
            s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);
            s_sm[tid] = neumaier_combine(s_sm[tid], s_sm[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
        // Compute work_keep right here!
        float vx_com = m.d_core_rel_x / dt;
        float vy_com = m.d_core_rel_y / dt;
        float v2_com = vx_com * vx_com + vy_com * vy_com;
        m.last_swim_fwd = (m.has_heading != 0u) ? (vx_com * m.heading_x + vy_com * m.heading_y) : 0.0f;
        float fin_sym_red = (m.has_expressed_prop && m.fin_eff > 1e-6f) ? (1.0f - 0.30f * m.fin_eff * max(0.0f, 1.0f - fabs(m.ell_yaw))) : 1.0f;
        float cd_drag = (1.0f + 0.5f * m.shell_frac + 0.45f * m.form_ex + 2.5f * m.ell_yaw * m.ell_yaw) * fin_sym_red;
        float u_turn = m.has_expressed_prop ? m.nn_out1 : 0.0f;
        float rot_rate = m.has_rot ? (0.008f * u_turn * u_turn * (m.m_prop_tot / (m.m_loc_tot + 1e-6f))) : 0.0f;
        float u_tc = (cfg.enable_tentacle != 0u) ? clamp(m.nn_out6, -1.0f, 1.0f) : 0.0f;
        float tent_ext_rate = (cfg.enable_tentacle != 0u && u_tc > 0.05f && m.m_tent_tot > 1e-6f)
            ? (0.004f * u_tc * u_tc * (m.m_tent_tot / (m.m_loc_tot + m.m_pas_tot + 1e-6f))) : 0.0f;
        float work_frac = clamp((cfg.mu_move * cd_drag * v2_com + rot_rate + tent_ext_rate) * dt, 0.0f, 0.25f);
        m.work_keep = 1.0f - work_frac;
    }
}

// Non-core channels c = 1..n_ch-1 displacement
struct CflMetalSlotCh {
    uint slot;
    uint ch;
};

kernel void k_flow_disp_other(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalOrgMeta *metas [[buffer(1)]],
    device const CflMetalSlotCh *items [[buffer(2)]],
    device const float *buf_A [[buffer(3)]],
    device const float *buf_U [[buffer(4)]],
    device const float *buf_M_tilde_loc [[buffer(5)]],
    device const float *buf_M_tilde_full [[buffer(6)]],
    device const float2 *buf_gm_loc [[buffer(7)]],
    device const float2 *buf_gm_full [[buffer(8)]],
    device const float2 *buf_frot [[buffer(9)]],
    device const float *w_u_bg_x [[buffer(10)]],
    device const float *w_u_bg_y [[buffer(11)]],
    device const float *w_B [[buffer(12)]],
    device const float *w_B_wall_gx [[buffer(13)]],
    device const float *w_B_wall_gy [[buffer(14)]],
    device float2 *buf_disp [[buffer(15)]],
    device const float2 *buf_vcol [[buffer(16)]],
    uint3 gpos [[thread_position_in_grid]])
{
    uint x = gpos.x, y = gpos.y, item_idx = gpos.z;
    uint T = cfg.T;
    if (x >= T || y >= T) return;
    const CflMetalSlotCh it = items[item_idx];
    uint slot = it.slot, c = it.ch;
    const CflMetalOrgMeta m = metas[slot];

    uint ttot = cfg.ttot, maskT = cfg.maskT, N = cfg.world_N, maskN = cfg.maskN;
    uint idx = y * T + x;
    float m_cell = buf_A[(slot * CFL_MAX_CH + c) * ttot + idx];
    if (m_cell <= 1e-8f) {
        buf_disp[(slot * CFL_MAX_CH + c) * ttot + idx] = float2(0.0f);
        return;
    }

    bool is_pas = (m.organ_type[c] != 0u && m.organ_type[c] != 1u);
    device const float *MT  = (is_pas ? buf_M_tilde_full : buf_M_tilde_loc) + slot * ttot;
    device const float2 *GM = (is_pas ? buf_gm_full      : buf_gm_loc)      + slot * ttot;
    device const float *Uc  = buf_U + (slot * CFL_MAX_CH + c) * ttot;

    float th_eff = m.theta_A * cfg.theta_A_mult;
    float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);
    float alpha = 0.0f;
    if (!cfg.disable_steric) {
        float r = MT[idx] * inv_th;
        alpha = (r >= 1.0f) ? 1.0f : ((r > 0.0f) ? pow(r, m.n_steric) : 0.0f);
    }

    uint wx = (uint)(m.ox + (int)x) & maskN;
    uint wy = (uint)(m.oy + (int)y) & maskN;
    uint wi = wy * N + wx;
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
        float2 fr = buf_frot[slot * ttot + idx];
        fx += (fr.x - m.frot_off_x);
        fy += (fr.y - m.frot_off_y);
    }
    if (m.organ_type[c] == 8u && cfg.enable_tentacle != 0u && cfg.kappa_tent_ext > 0.0f) {
        float u_tc = clamp(m.nn_out6, -1.0f, 1.0f);
        if (fabs(u_tc) > 0.05f) {
            float dxt = torus_delta_f((float)x, m.core_com_tx, (float)T);
            float dyt = torus_delta_f((float)y, m.core_com_ty, (float)T);
            float rt  = sqrt(dxt * dxt + dyt * dyt);
            float R_t = clamp(m.R, 7.0f, 15.0f) * cfg.hd_scale;
            float k_ext = mob * cfg.kappa_tent_ext * cfg.hd_scale;
            if (u_tc > 0.0f) {
                float reach = max(0.0f, 1.0f - rt / (1.85f * R_t));
                float ux = (rt > 0.5f) ? (dxt / rt) : ((m.has_heading != 0u) ? m.heading_x : 1.0f);
                float uy = (rt > 0.5f) ? (dyt / rt) : ((m.has_heading != 0u) ? m.heading_y : 0.0f);
                if (m.has_heading != 0u) {
                    ux += 0.35f * m.heading_x;
                    uy += 0.35f * m.heading_y;
                    float un = sqrt(ux * ux + uy * uy);
                    if (un > 1e-6f) { ux /= un; uy /= un; }
                }
                fx += k_ext * u_tc * reach * ux;
                fy += k_ext * u_tc * reach * uy;
            } else if (rt > 0.25f) {
                float pull_in = min(1.0f, rt / (0.45f * R_t));
                fx += k_ext * u_tc * pull_in * (dxt / rt);
                fy += k_ext * u_tc * pull_in * (dyt / rt);
            }
        }
    }

    float2 dt_vc = (!cfg.disable_steric && m.has_col_pre != 0u) ? buf_vcol[slot * ttot + idx] : float2(0.0f);
    float dt = cfg.dt, max_disp = cfg.max_disp;
    float dx_swim_rel = dt * fx + (is_pas ? m.d_core_rel_x : 0.0f);
    float dy_swim_rel = dt * fy + (is_pas ? m.d_core_rel_y : 0.0f);
    float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;
    if (d2_swim > max_disp * max_disp) {
        float sc = max_disp / sqrt(d2_swim);
        dx_swim_rel *= sc; dy_swim_rel *= sc;
    }
    float anch = (cfg.enable_tentacle != 0u && m.anchor_damp > 0.0f && m.anchor_damp <= 1.0f) ? m.anchor_damp : 1.0f;
    float gdx = (cfg.enable_tentacle != 0u) ? m.grapple_dx : 0.0f;
    float gdy = (cfg.enable_tentacle != 0u) ? m.grapple_dy : 0.0f;
    float dx = dx_swim_rel + dt_vc.x + gdx + dt * cfg.u_bg_scale * anch * w_u_bg_x[wi];
    float dy = dy_swim_rel + dt_vc.y + gdy + dt * cfg.u_bg_scale * anch * w_u_bg_y[wi];
    float d2_tot = dx * dx + dy * dy;
    float hard_cap = 1.90f;
    if (d2_tot > hard_cap * hard_cap) {
        float sc = hard_cap / sqrt(d2_tot);
        dx *= sc; dy *= sc;
    }
    buf_disp[(slot * CFL_MAX_CH + c) * ttot + idx] = float2(dx, dy);
}

// Race-Free Gather-Based Conservative Reintegration (16x16 shared-memory tiled + closed-form box weight)!
kernel void k_advect_reintegrate_gather(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device const CflMetalSlotCh *items [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    device const float2 *buf_disp [[buffer(3)]],
    device float *buf_A_next [[buffer(4)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 gpos [[thread_position_in_grid]])
{
    threadgroup float sm_A[24 * 24];
    threadgroup float2 sm_D[24 * 24];
    threadgroup atomic_uint tg_any_mass;

    const uint T = cfg.T;
    const uint ttot = cfg.ttot, maskT = cfg.maskT;
    const CflMetalSlotCh it = items[gid.z];
    const uint ch_off = (it.slot * CFL_MAX_CH + it.ch) * ttot;
    device const float *Ac = buf_A + ch_off;
    device const float2 *Dc = buf_disp + ch_off;

    const int base_x = (int)(gid.x * 16u);
    const int base_y = (int)(gid.y * 16u);
    const uint ltid = tid.y * 16u + tid.x;
    if (ltid == 0u) atomic_store_explicit(&tg_any_mass, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool local_nonempty = false;
    for (uint k = ltid; k < 576u; k += 256u) {
        int ly = (int)(k / 24u) - 4;
        int lx = (int)(k % 24u) - 4;
        uint gx = (uint)(base_x + lx) & maskT;
        uint gy = (uint)(base_y + ly) & maskT;
        uint gidx = gy * T + gx;
        float av = Ac[gidx];
        sm_A[k] = av;
        sm_D[k] = Dc[gidx];
        if (av > 1e-8f) local_nonempty = true;
    }
    if (local_nonempty) atomic_store_explicit(&tg_any_mass, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint tx = gpos.x, ty = gpos.y;
    if (tx >= T || ty >= T) return;

    if (atomic_load_explicit(&tg_any_mass, memory_order_relaxed) == 0u) {
        buf_A_next[ch_off + ty * T + tx] = 0.0f;
        return;
    }

    const float s_reint = cfg.s_reint;
    const float inv_2s = 1.0f / (2.0f * s_reint);
    const int r_box = min(2, (int)ceil(s_reint + 0.5f));
    const int rad_s = (s_reint <= 0.59f) ? 3 : 4;
    float sum = 0.0f;

    for (int dy_s = -rad_s; dy_s <= rad_s; dy_s++) {
        uint row_loc = (uint)((int)tid.y + 4 + dy_s) * 24u;
        for (int dx_s = -rad_s; dx_s <= rad_s; dx_s++) {
            uint s_loc = row_loc + (uint)((int)tid.x + 4 + dx_s);
            float m_scat = sm_A[s_loc];
            if (m_scat <= 1e-8f) continue;

            float2 d = sm_D[s_loc];
            int dcx = (int)floor(d.x + 0.5f);
            int offx_i = -dx_s - dcx;
            if (abs(offx_i) > r_box) continue;

            int dcy = (int)floor(d.y + 0.5f);
            int offy_i = -dy_s - dcy;
            if (abs(offy_i) > r_box) continue;

            float fx = d.x - (float)dcx;
            float ox = (float)offx_i;
            float ovx = min(fx + s_reint, ox + 0.5f) - max(fx - s_reint, ox - 0.5f);
            if (ovx <= 0.0f) continue;

            float fy = d.y - (float)dcy;
            float oy = (float)offy_i;
            float ovy = min(fy + s_reint, oy + 0.5f) - max(fy - s_reint, oy - 0.5f);
            if (ovy <= 0.0f) continue;

            sum += m_scat * (ovx * inv_2s) * (ovy * inv_2s);
        }
    }
    buf_A_next[ch_off + ty * T + tx] = sum;
}

// Step 5b (work_frac) + Step 6 (4-px margin + decoupled max_local_mass cap) + A_next -> A + exact dH/dS/dRoundoff!
kernel void k_post_reint_work_cap_margin(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    device const float *buf_A_next [[buffer(3)]],
    device float *buf_A_out [[buffer(4)]], // same buffer as buf_A (read pre_scatter only from A? Wait: pass buf_A separate or read A first!)
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    // Note: buf_A == buf_A_out in-place is SAFE because each thread only reads/writes its own idx!
    threadgroup float2 s_dH[256];
    threadgroup float2 s_dS[256];
    threadgroup float2 s_dR[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;
    const float work_keep = m.work_keep;
    const bool apply_work = (1.0f - work_keep > 1e-9f);
    const float mmax = cfg.max_local_mass;
    const uint margin = 4u;
    const float hs_fl = (cfg.hd_scale > 0.5f) ? cfg.hd_scale : 1.0f;
    const bool apply_peri = ((m.m_loc_tot + m.m_pas_tot) > 1.0f);
    const float r_lim = 2.2f * clamp(m.R, 7.0f, 15.0f) * hs_fl;
    const float ctx_p = m.core_com_tx, cty_p = m.core_com_ty;

    float2 acc_dH = float2(0.0f);
    float2 acc_dS = float2(0.0f);
    float2 acc_pre = float2(0.0f);
    float2 acc_post = float2(0.0f);

    for (uint idx = tid; idx < ttot; idx += tg_size) {
        uint x = idx % T, y = idx / T;
        bool in_margin = (y < margin || y >= T - margin || x < margin || x >= T - margin);
        float peri_keep = 1.0f;
        if (apply_peri) {
            float dxp = torus_delta_f((float)x, ctx_p, (float)T);
            float dyp = torus_delta_f((float)y, cty_p, (float)T);
            float rr = sqrt(dxp * dxp + dyp * dyp);
            if (rr > r_lim) {
                float ex = (rr - r_lim) / r_lim;
                float fl = clamp(0.030f * ex * ex * cfg.dt, 0.0f, 0.15f);
                if (fl > 1e-7f) peri_keep = 1.0f - fl;
            }
        }

        float vals[CFL_MAX_CH];
        float m_loc = 0.0f, m_pas = 0.0f;
        for (uint c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) { vals[c] = 0.0f; continue; }
            uint off = (slot * CFL_MAX_CH + c) * ttot + idx;
            float pre = buf_A[off];
            float post = buf_A_next[off];
            if (pre > 1e-8f) acc_pre = neumaier_add(acc_pre, pre);
            acc_post = neumaier_add(acc_post, post);

            float v = post;
            if (peri_keep < 1.0f && v > 0.0f) {
                float nv = v * peri_keep;
                acc_dH = neumaier_add(acc_dH, v - nv);
                v = nv;
            }
            if (apply_work && v > 0.0f) {
                float nv = v * work_keep;
                acc_dH = neumaier_add(acc_dH, v - nv);
                v = nv;
            }
            vals[c] = v;
            if (!in_margin) {
                uint tp = m.organ_type[c];
                if (tp == 0u || tp == 1u) m_loc += v;
                else                      m_pas += v;
            }
        }

        if (in_margin) {
            for (uint c = 0u; c < n_ch; c++) {
                if (!m.organ_expressed[c]) continue;
                if (vals[c] > 0.0f) {
                    acc_dS = neumaier_add(acc_dS, vals[c]);
                    vals[c] = 0.0f;
                }
            }
        } else {
            if (m_loc > mmax) {
                float sc_cap = mmax / m_loc;
                for (uint c = 0u; c < n_ch; c++) {
                    if (!m.organ_expressed[c]) continue;
                    uint tp = m.organ_type[c];
                    if (tp != 0u && tp != 1u) continue;
                    float old = vals[c];
                    float nv = old * sc_cap;
                    vals[c] = nv;
                    acc_dS = neumaier_add(acc_dS, old - nv);
                }
                m_loc = mmax;
            }
            float pas_cap = max(0.0f, mmax - m_loc);
            if (m_pas > pas_cap) {
                float sc_cap = (m_pas > 1e-9f) ? (pas_cap / m_pas) : 0.0f;
                for (uint c = 0u; c < n_ch; c++) {
                    if (!m.organ_expressed[c]) continue;
                    uint tp = m.organ_type[c];
                    if (tp == 0u || tp == 1u) continue;
                    float old = vals[c];
                    float nv = old * sc_cap;
                    vals[c] = nv;
                    acc_dS = neumaier_add(acc_dS, old - nv);
                }
            }
        }

        for (uint c = 0u; c < n_ch; c++) {
            if (!m.organ_expressed[c]) continue;
            buf_A_out[(slot * CFL_MAX_CH + c) * ttot + idx] = vals[c];
        }
    }

    s_dH[tid] = acc_dH;
    s_dS[tid] = acc_dS;
    s_dR[tid] = neumaier_combine(acc_pre, float2(-acc_post.x, -acc_post.y));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_dH[tid] = neumaier_combine(s_dH[tid], s_dH[tid + s]);
            s_dS[tid] = neumaier_combine(s_dS[tid], s_dS[tid + s]);
            s_dR[tid] = neumaier_combine(s_dR[tid], s_dR[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        m.dH_org += (s_dH[0].x + s_dH[0].y);
        m.dS_org += (s_dS[0].x + s_dS[0].y);
        m.dRoundoff_org += (s_dR[0].x + s_dR[0].y);
    }
}

// =========================================================================
// 7. Pass B: Two-Phase Embryogenesis + Circular COM Recenter + Kinematics
// =========================================================================
kernel void k_passB_prep(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_mc[256];
    threadgroup float tg_mc_val[CFL_MAX_CH];
    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint ttot = cfg.ttot, n_ch = m.n_ch;
    for (uint c = 0u; c < n_ch; c++) {
        float2 acc = float2(0.0f);
        if (c == 0u || m.organ_expressed[c]) {
            for (uint idx = tid; idx < ttot; idx += tg_size) {
                acc = neumaier_add(acc, buf_A[(slot * CFL_MAX_CH + c) * ttot + idx]);
            }
        }
        s_mc[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) s_mc[tid] = neumaier_combine(s_mc[tid], s_mc[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            tg_mc_val[c] = m.organ_expressed[c] ? (s_mc[0].x + s_mc[0].y) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        float m_tot = 0.0f;
        float mc_val[CFL_MAX_CH];
        for (uint c = 0u; c < n_ch; c++) {
            mc_val[c] = tg_mc_val[c];
            m_tot += mc_val[c];
        }
        float hs2 = cfg.hd_scale * cfg.hd_scale;
        bool any_diff = false;
        if (n_ch > 1u && m_tot > 1e-6f) {
            for (uint c = 1u; c < n_ch; c++) {
                m.dev_rate[c] = 0.0f;
                m.dev_phase1[c] = 0u;
                if (!m.organ_expressed[c]) {
                    if (m_tot >= m.dev_mass_thresh[c] * hs2) {
                        m.organ_expressed[c] = 1u;
                        m.organ_age[c] = 0;
                    } else {
                        continue;
                    }
                }
                float mc = mc_val[c];
                float target_m = m.fracs[c] * m_tot;
                m.organ_age[c] += 1;
                bool ph1 = (m.organ_age[c] <= (int)cfg.T_diff) || (mc < 0.05f * target_m);
                if (!ph1 && mc >= 0.96f * target_m) continue;
                if (mc >= target_m) continue;
                float deficit = clamp((target_m - mc) / (target_m + 1.0f), 0.0f, 1.0f);
                float rate = cfg.gamma_diff * cfg.dt * (0.25f + 0.75f * deficit);
                m.dev_phase1[c] = ph1 ? 1u : 0u;
                m.dev_rate[c] = rate;
                any_diff = true;
            }
        }
        m.dev_active = any_diff ? 1u : 0u;
    }
}

// Differentiation kernel: reads buf_A (read-only), writes buf_A_next (only for dev_active orgs!)
// Also reduces dH_org via per-threadgroup reduction? Dispatch 1 threadgroup per slot (256 threads) so dH_org is cleanly reduced!
kernel void k_passB_diff(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    device float *buf_A_next [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_dH[256];
    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive || !m.dev_active) return;

    const uint T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT, n_ch = m.n_ch;
    const float R = m.R * cfg.hd_scale;
    const float eps_d = cfg.diff_heat_tax;
    const float ax_x = m.has_heading ? m.heading_x : m.embryo_axis_x;
    const float ax_y = m.has_heading ? m.heading_y : m.embryo_axis_y;
    const float base_ang = atan2(ax_y, ax_x);
    const float ctx = m.core_com_tx, cty = m.core_com_ty;
    const float sig_mask = 0.28f * R;
    const float inv2s2 = 1.0f / (2.0f * sig_mask * sig_mask);
    const float inv9 = 1.0f / 9.0f;

    float2 acc_dH = float2(0.0f);

    for (uint idx = tid; idx < ttot; idx += tg_size) {
        uint x = idx % T, y = idx / T;
        uint xm = (x - 1u) & maskT, xp = (x + 1u) & maskT;
        uint ym = (y - 1u) & maskT, yp = (y + 1u) & maskT;
        uint i00 = ym * T + xm, i01 = ym * T + x, i02 = ym * T + xp;
        uint i10 = y  * T + xm,                   i12 = y  * T + xp;
        uint i20 = yp * T + xm, i21 = yp * T + x, i22 = yp * T + xp;

        float v0 = buf_A[slot * CFL_MAX_CH * ttot + idx];
        for (uint c = 1u; c < n_ch; c++) {
            uint coff = (slot * CFL_MAX_CH + c) * ttot;
            float ac_val = buf_A[coff + idx];
            float rate = m.dev_rate[c];
            if (rate > 0.0f && v0 > 1e-7f) {
                float wm = 0.0f;
                if (m.dev_phase1[c] != 0u) {
                    float target_ang = base_ang + m.init_angle[c];
                    float scx = ctx + cos(target_ang) * m.init_radius[c] * 0.72f * R;
                    float scy = cty + sin(target_ang) * m.init_radius[c] * 0.72f * R;
                    float dx = torus_delta_f((float)x, scx, (float)T);
                    float dy = torus_delta_f((float)y, scy, (float)T);
                    wm = exp(-(dx * dx + dy * dy) * inv2s2);
                    if (wm < 0.02f) wm = 0.0f;
                } else {
                    device const float *AC = buf_A + coff;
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
                    acc_dH = neumaier_add(acc_dH, eps_d * dm);
                }
            }
            buf_A_next[coff + idx] = ac_val;
        }
        buf_A_next[slot * CFL_MAX_CH * ttot + idx] = v0;
    }

    s_dH[tid] = acc_dH;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) s_dH[tid] = neumaier_combine(s_dH[tid], s_dH[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        m.dH_org += (s_dH[0].x + s_dH[0].y);
    }
}

// Compute circular COM of post-diff fields (from buf_A_next if dev_active else buf_A)
kernel void k_recenter_com(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device const float *buf_A [[buffer(2)]],
    device const float *buf_A_next [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_mt[256];
    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint T = cfg.T, ttot = cfg.ttot, n_ch = m.n_ch;
    const float two_pi_T = 2.0f * CFL_PI / (float)T;
    device const float *src = m.dev_active ? buf_A_next : buf_A;

    float2 acx = float2(0.0f), asx = float2(0.0f), acy = float2(0.0f), asy = float2(0.0f), amt = float2(0.0f);
    for (uint idx = tid; idx < ttot; idx += tg_size) {
        float mp = 0.0f;
        for (uint c = 0u; c < n_ch; c++) {
            if (m.organ_expressed[c]) mp += src[(slot * CFL_MAX_CH + c) * ttot + idx];
        }
        if (mp <= 0.0f) continue;
        uint x = idx % T, y = idx / T;
        float cosx = cos((float)x * two_pi_T);
        float sinx = sin((float)x * two_pi_T);
        float cosy = cos((float)y * two_pi_T);
        float siny = sin((float)y * two_pi_T);
        acx = neumaier_add(acx, mp * cosx);
        asx = neumaier_add(asx, mp * sinx);
        acy = neumaier_add(acy, mp * cosy);
        asy = neumaier_add(asy, mp * siny);
        amt = neumaier_add(amt, mp);
    }
    s_cx[tid] = acx; s_sx[tid] = asx; s_cy[tid] = acy; s_sy[tid] = asy; s_mt[tid] = amt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_cx[tid] = neumaier_combine(s_cx[tid], s_cx[tid + s]);
            s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]);
            s_cy[tid] = neumaier_combine(s_cy[tid], s_cy[tid + s]);
            s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]);
            s_mt[tid] = neumaier_combine(s_mt[tid], s_mt[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        float mtot = s_mt[0].x + s_mt[0].y;
        int dx = 0, dy = 0;
        if (mtot > 1e-12f) {
            float ax = atan2(s_sx[0].x + s_sx[0].y, s_cx[0].x + s_cx[0].y);
            if (ax < 0.0f) ax += 2.0f * CFL_PI;
            float ay = atan2(s_sy[0].x + s_sy[0].y, s_cy[0].x + s_cy[0].y);
            if (ay < 0.0f) ay += 2.0f * CFL_PI;
            int mx = ((int)rint(ax / two_pi_T)) & (int)cfg.maskT;
            int my = ((int)rint(ay / two_pi_T)) & (int)cfg.maskT;
            int halfT = (int)(T >> 1);
            dx = mx - halfT;
            if (dx >= halfT) dx -= (int)T;
            if (dx < -halfT) dx += (int)T;
            dy = my - halfT;
            if (dy >= halfT) dy -= (int)T;
            if (dy < -halfT) dy += (int)T;
        }
        m.recenter_dx = dx;
        m.recenter_dy = dy;
        m.ox = (m.ox + dx) & (int)cfg.maskN;
        m.oy = (m.oy + dy) & (int)cfg.maskN;
    }
}

// Shift post-diff fields into buf_A (if dev_active or dx!=0 or dy!=0; note if !dev_active && dx==0 && dy==0, buf_A already holds it!)
//Wait: if !dev_active && (dx != 0 || dy != 0), we must NOT read/write buf_A in-place! So copy buf_A -> buf_A_next first or let k_recenter_shift read buf_A_next when dev_active, and if !dev_active && (dx!=0||dy!=0) copy to buf_A_next in a small pass or always copy buf_A -> buf_A_next when !dev_active && (dx!=0||dy!=0)!
// Even simpler: in k_recenter_com, if !m.dev_active && (dx != 0 || dy != 0), copy buf_A -> buf_A_next right inside k_recenter_com before barrier? No, after dx/dy is known!
// Let's just have k_recenter_copy_if_needed (only copies when !dev_active && (dx!=0||dy!=0)), OR in k_recenter_com after computing dx/dy, if (!m.dev_active && (dx!=0||dy!=0)) copy buf_A -> buf_A_next! Wait: all threads in threadgroup know dx/dy via shared memory!
kernel void k_recenter_shift_and_kin(
    constant CflMetalCfg &cfg [[buffer(0)]],
    device CflMetalOrgMeta *metas [[buffer(1)]],
    device float *buf_A [[buffer(2)]],
    device float *buf_A_next [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint slot [[threadgroup_position_in_grid]])
{
    threadgroup float2 s_cx[256], s_sx[256], s_cy[256], s_sy[256], s_m[256];

    device CflMetalOrgMeta &m = metas[slot];
    if (!m.alive) return;

    const uint T = cfg.T, ttot = cfg.ttot, maskT = cfg.maskT, n_ch = m.n_ch;
    const int dx = m.recenter_dx, dy = m.recenter_dy;
    const bool shifted = (dx != 0 || dy != 0);

    if (!m.dev_active && shifted) {
        for (uint idx = tid; idx < ttot; idx += tg_size) {
            for (uint c = 0u; c < n_ch; c++) {
                uint off = (slot * CFL_MAX_CH + c) * ttot + idx;
                buf_A_next[off] = buf_A[off];
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    const bool write_A = (m.dev_active != 0u) || shifted;
    device const float *src = write_A ? buf_A_next : buf_A;

    const float two_pi_T = 2.0f * CFL_PI / (float)T;
    float2 t_cx = float2(0), t_sx = float2(0), t_cy = float2(0), t_sy = float2(0), t_m = float2(0);
    float2 c_cx = float2(0), c_sx = float2(0), c_cy = float2(0), c_sy = float2(0), c_m = float2(0);
    float2 p_cx = float2(0), p_sx = float2(0), p_cy = float2(0), p_sy = float2(0), p_m = float2(0);
    float2 e_cx = float2(0), e_sx = float2(0), e_cy = float2(0), e_sy = float2(0), e_m = float2(0);

    for (uint idx = tid; idx < ttot; idx += tg_size) {
        uint x = idx % T, y = idx / T;
        uint sx = (uint)((int)x + dx) & maskT;
        uint sy = (uint)((int)y + dy) & maskT;
        uint sidx = sy * T + sx;

        float cosx = cos((float)x * two_pi_T);
        float sinx = sin((float)x * two_pi_T);
        float cosy = cos((float)y * two_pi_T);
        float siny = sin((float)y * two_pi_T);

        for (uint c = 0u; c < n_ch; c++) {
            float v = src[(slot * CFL_MAX_CH + c) * ttot + sidx];
            if (write_A) {
                buf_A[(slot * CFL_MAX_CH + c) * ttot + idx] = v;
            }
            if (!m.organ_expressed[c] || v <= 0.0f) continue;

            t_m  = neumaier_add(t_m, v);
            t_cx = neumaier_add(t_cx, v * cosx);
            t_sx = neumaier_add(t_sx, v * sinx);
            t_cy = neumaier_add(t_cy, v * cosy);
            t_sy = neumaier_add(t_sy, v * siny);

            uint tp = m.organ_type[c];
            if (tp == 0u) {
                c_m  = neumaier_add(c_m, v);
                c_cx = neumaier_add(c_cx, v * cosx);
                c_sx = neumaier_add(c_sx, v * sinx);
                c_cy = neumaier_add(c_cy, v * cosy);
                c_sy = neumaier_add(c_sy, v * siny);
            } else if (tp == 1u) {
                p_m  = neumaier_add(p_m, v);
                p_cx = neumaier_add(p_cx, v * cosx);
                p_sx = neumaier_add(p_sx, v * sinx);
                p_cy = neumaier_add(p_cy, v * cosy);
                p_sy = neumaier_add(p_sy, v * siny);
            } else if (tp == 3u) {
                e_m  = neumaier_add(e_m, v);
                e_cx = neumaier_add(e_cx, v * cosx);
                e_sx = neumaier_add(e_sx, v * sinx);
                e_cy = neumaier_add(e_cy, v * cosy);
                e_sy = neumaier_add(e_sy, v * siny);
            }
        }
    }

    #define REDUCE_KIN_GROUP(gx, gsx, gy, gsy, gm, out_cx, out_sx, out_cy, out_sy, out_m) \
        s_cx[tid] = (gx); s_sx[tid] = (gsx); s_cy[tid] = (gy); s_sy[tid] = (gsy); s_m[tid] = (gm); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint s = tg_size >> 1; s > 0; s >>= 1) { \
            if (tid < s) { \
                s_cx[tid] = neumaier_combine(s_cx[tid], s_cx[tid + s]); \
                s_sx[tid] = neumaier_combine(s_sx[tid], s_sx[tid + s]); \
                s_cy[tid] = neumaier_combine(s_cy[tid], s_cy[tid + s]); \
                s_sy[tid] = neumaier_combine(s_sy[tid], s_sy[tid + s]); \
                s_m[tid]  = neumaier_combine(s_m[tid],  s_m[tid + s]); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        if (tid == 0) { \
            (out_cx) = s_cx[0].x + s_cx[0].y; \
            (out_sx) = s_sx[0].x + s_sx[0].y; \
            (out_cy) = s_cy[0].x + s_cy[0].y; \
            (out_sy) = s_sy[0].x + s_sy[0].y; \
            (out_m)  = s_m[0].x  + s_m[0].y; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup);

    REDUCE_KIN_GROUP(t_cx, t_sx, t_cy, t_sy, t_m, m.tot_cx, m.tot_sx, m.tot_cy, m.tot_sy, m.m_tot_post)
    REDUCE_KIN_GROUP(c_cx, c_sx, c_cy, c_sy, c_m, m.cor_cx, m.cor_sx, m.cor_cy, m.cor_sy, m.m_cor_post)
    REDUCE_KIN_GROUP(p_cx, p_sx, p_cy, p_sy, p_m, m.prp_cx, m.prp_sx, m.prp_cy, m.prp_sy, m.m_prp_post)
    REDUCE_KIN_GROUP(e_cx, e_sx, e_cy, e_sy, e_m, m.eye_cx, m.eye_sx, m.eye_cy, m.eye_sy, m.m_eye_post)
    #undef REDUCE_KIN_GROUP
}
