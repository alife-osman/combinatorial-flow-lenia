#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cfl_core.h"
#include <stdlib.h>
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <pthread.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#if !defined(__APPLE__) || defined(CFL_NO_ACCELERATE)
struct CflFftPlan {
    unsigned long max_log2n;
    unsigned long max_n;
    float *cos_tab;
    float *sin_tab;
};

FFTSetup vDSP_create_fftsetup(unsigned long log2n, int radix) {
    (void)radix;
    struct CflFftPlan *p = (struct CflFftPlan *)calloc(1, sizeof(struct CflFftPlan));
    if (!p) return NULL;
    p->max_log2n = log2n;
    p->max_n = (log2n < 30) ? (1ul << log2n) : (1ul << 16);
    unsigned long half = p->max_n >> 1;
    if (half > 0) {
        p->cos_tab = (float *)malloc(half * sizeof(float));
        p->sin_tab = (float *)malloc(half * sizeof(float));
        if (p->cos_tab && p->sin_tab) {
            const double two_pi_n = 2.0 * M_PI / (double)p->max_n;
            for (unsigned long k = 0; k < half; k++) {
                double a = (double)k * two_pi_n;
                p->cos_tab[k] = (float)cos(a);
                p->sin_tab[k] = (float)sin(a);
            }
        }
    }
    return p;
}

void vDSP_destroy_fftsetup(FFTSetup setup) {
    if (!setup) return;
    free(setup->cos_tab);
    free(setup->sin_tab);
    free(setup);
}

static inline unsigned long cfl_bitrev_u(unsigned long x, unsigned long bits) {
    unsigned long r = 0;
    for (unsigned long b = 0; b < bits; b++) {
        r = (r << 1) | (x & 1ul);
        x >>= 1;
    }
    return r;
}

static void cfl_fft1d_strided(FFTSetup setup, float *re, float *im,
                              unsigned long log2n, unsigned long stride, int direction) {
    unsigned long n = 1ul << log2n;
    for (unsigned long i = 0; i < n; i++) {
        unsigned long rev = cfl_bitrev_u(i, log2n);
        if (i < rev) {
            unsigned long i0 = i * stride;
            unsigned long i1 = rev * stride;
            float tr = re[i0], ti = im[i0];
            re[i0] = re[i1]; im[i0] = im[i1];
            re[i1] = tr;     im[i1] = ti;
        }
    }
    float dir_sign = (direction == FFT_FORWARD) ? -1.0f : 1.0f;
    bool use_tab = (setup && setup->cos_tab && setup->sin_tab && log2n <= setup->max_log2n);
    unsigned long tab_scale = use_tab ? (setup->max_n >> log2n) : 1ul;
    for (unsigned long s = 0; s < log2n; s++) {
        unsigned long hm = 1ul << s;
        unsigned long m = hm << 1;
        unsigned long step_tab = use_tab ? ((setup->max_n / m) * tab_scale / tab_scale) : 0ul;
        if (use_tab) step_tab = (1ul << (setup->max_log2n - (s + 1ul)));
        double ang_base = (double)dir_sign * 2.0 * M_PI / (double)m;
        for (unsigned long j = 0; j < hm; j++) {
            float cs, sn;
            if (use_tab) {
                unsigned long idx = j * step_tab;
                cs = setup->cos_tab[idx];
                sn = dir_sign * setup->sin_tab[idx];
            } else {
                double a = (double)j * ang_base;
                cs = (float)cos(a);
                sn = (float)sin(a);
            }
            for (unsigned long k = j; k < n; k += m) {
                unsigned long i0 = k * stride;
                unsigned long i1 = (k + hm) * stride;
                float ur = re[i0], ui = im[i0];
                float vr = re[i1] * cs - im[i1] * sn;
                float vi = re[i1] * sn + im[i1] * cs;
                re[i0] = ur + vr;
                im[i0] = ui + vi;
                re[i1] = ur - vr;
                im[i1] = ui - vi;
            }
        }
    }
}

void vDSP_fft2d_zip(FFTSetup setup, const DSPSplitComplex *c, long ic, long iz,
                    unsigned long log2n_x, unsigned long log2n_y, int direction) {
    (void)iz;
    unsigned long nx = 1ul << log2n_x;
    unsigned long ny = 1ul << log2n_y;
    unsigned long step = (unsigned long)(ic > 0 ? ic : 1);
    for (unsigned long y = 0; y < ny; y++) {
        unsigned long off = y * nx * step;
        cfl_fft1d_strided(setup, c->realp + off, c->imagp + off, log2n_x, step, direction);
    }
    for (unsigned long x = 0; x < nx; x++) {
        unsigned long off = x * step;
        cfl_fft1d_strided(setup, c->realp + off, c->imagp + off, log2n_y, nx * step, direction);
    }
}

void vDSP_zvmul(const DSPSplitComplex *a, long ia, const DSPSplitComplex *b, long ib,
                const DSPSplitComplex *c, long ic, unsigned long n, int conjugate) {
    float sgn = (conjugate < 0) ? -1.0f : 1.0f;
    unsigned long sa = (unsigned long)(ia > 0 ? ia : 1);
    unsigned long sb = (unsigned long)(ib > 0 ? ib : 1);
    unsigned long sc = (unsigned long)(ic > 0 ? ic : 1);
    for (unsigned long k = 0; k < n; k++) {
        float ar = a->realp[k * sa];
        float ai = sgn * a->imagp[k * sa];
        float br = b->realp[k * sb];
        float bi = b->imagp[k * sb];
        c->realp[k * sc] = ar * br - ai * bi;
        c->imagp[k * sc] = ar * bi + ai * br;
    }
}
#endif

// =========================================================================
// Low-level deterministic math & RNG helpers
// =========================================================================
static inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline float cfl_rand01(uint32_t *state) {
    uint32_t x = *state;
    if (x == 0u) x = 0x6D2B79F5u;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return (float)(x & 0xFFFFFFu) / 16777216.0f;
}

static float cfl_randn(uint32_t *state) {
    float u1 = cfl_rand01(state);
    float u2 = cfl_rand01(state);
    return sqrtf(-2.0f * logf(u1 + 1e-7f)) * cosf(6.28318530718f * u2);
}

static void *alloc_f32(size_t n) {
    size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
    if (bytes == 0) bytes = 64;
    void *p = aligned_alloc(64, bytes);
    if (p) memset(p, 0, bytes);
    return p;
}

static inline float torus_delta(float a, float b, float N) {
    float d = a - b;
    if (d >  0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

static inline float wrap_pos(float x, float N) {
    float r = fmodf(x, N);
    return r < 0.0f ? (r + N) : r;
}

// =========================================================================
// Kernel evaluation, Sobel gradient, displacement-relative box weights
// =========================================================================
static float eval_kernel_val(const KernelSpec *k, float r_px, float R_base) {
    float Rk = k->R_rel * R_base;
    if (Rk <= 1e-5f || r_px >= Rk) return 0.0f;
    float r = r_px / Rk;
    if (k->type == KERNEL_EXP_BUMP) {
        float B = (float)k->n_rings;
        float Br = B * r;
        int idx = (int)floorf(Br);
        if (idx < 0 || idx >= k->n_rings) return 0.0f;
        float frac = Br - (float)idx;
        if (frac <= 1e-6f || frac >= 1.0f - 1e-6f) return 0.0f;
        float bump = expf(4.0f - 1.0f / (frac * (1.0f - frac)));
        return k->ring_b[idx] * bump;
    } else {
        float sum = 0.0f;
        for (int b = 0; b < k->n_rings; b++) {
            float d = (r - k->ring_r[b]) / (k->ring_w[b] > 1e-4f ? k->ring_w[b] : 1e-4f);
            sum += k->ring_b[b] * expf(-0.5f * d * d);
        }
        return sum;
    }
}

static void build_kernel_fft_tile_oriented(FFTSetup setup, const KernelSpec *ks, float R_base,
                                           float a1, float a2, float hx, float hy,
                                           float *kre, float *kim) {
    int T = CFL_TILE_SIZE, ttot = T * T, half = T / 2;
    memset(kre, 0, ttot * sizeof(float));
    memset(kim, 0, ttot * sizeof(float));
    bool use_asym = (fabsf(a1) > 1e-6f || fabsf(a2) > 1e-6f);
    double sum = 0.0;
    for (int y = 0; y < T; y++) {
        int dy = (y <= half) ? y : (y - T);
        for (int x = 0; x < T; x++) {
            int dx = (x <= half) ? x : (x - T);
            float dist = sqrtf((float)(dx * dx + dy * dy));
            float v = eval_kernel_val(ks, dist, R_base);
            if (use_asym && v > 0.0f) {
                float c1 = ((float)dx * hx + (float)dy * hy) / (dist + 1e-6f);
                float c2 = 2.0f * c1 * c1 - 1.0f;
                v *= fmaxf(0.05f, 1.0f + a1 * c1 + a2 * c2);
            }
            kre[y * T + x] = v;
            sum += (double)v;
        }
    }
    if (sum > 1e-12) {
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < ttot; i++) kre[i] *= inv;
    }
    DSPSplitComplex kbuf = { kre, kim };
    vDSP_fft2d_zip(setup, &kbuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_FORWARD);
}

static void build_gaussian_fft(FFTSetup setup, int N, int log2N, float sig, float max_r,
                               float *re, float *im) {
    int total = N * N, half = N / 2;
    memset(re, 0, total * sizeof(float));
    memset(im, 0, total * sizeof(float));
    float inv2s2 = 1.0f / (2.0f * sig * sig);
    double sum = 0.0;
    for (int y = 0; y < N; y++) {
        int dy = (y <= half) ? y : (y - N);
        for (int x = 0; x < N; x++) {
            int dx = (x <= half) ? x : (x - N);
            float r2 = (float)(dx * dx + dy * dy);
            if (max_r > 0.0f && r2 > max_r * max_r) continue;
            float v = expf(-r2 * inv2s2);
            re[y * N + x] = v;
            sum += (double)v;
        }
    }
    if (sum > 1e-12) {
        float inv = (float)(1.0 / sum);
        for (int i = 0; i < total; i++) re[i] *= inv;
    }
    DSPSplitComplex buf = { re, im };
    vDSP_fft2d_zip(setup, &buf, 1, 0, log2N, log2N, FFT_FORWARD);
}

static void compute_sobel_grad(const float *f, float *gx, float *gy, int N) {
    int mask = N - 1;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = f + ym * N, *r0 = f + y * N, *rp = f + yp * N;
        float *ogx = gx + y * N, *ogy = gy + y * N;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            float tl = rm[xm], tc = rm[x], tr = rm[xp];
            float ml = r0[xm],             mr = r0[xp];
            float bl = rp[xm], bc = rp[x], br = rp[xp];
            ogx[x] = ((tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl)) * 0.125f;
            ogy[x] = ((bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr)) * 0.125f;
        }
    }
}

static inline void box_weights_1d_rel(int x, float dx, float s, int *j0, float w[5], int *count) {
    int dc = (int)floorf(dx + 0.5f);
    int r = (int)ceilf(s + 0.5f);
    if (r > 2) r = 2;
    *j0 = x + dc - r;
    int n = 2 * r + 1;
    *count = n;
    float frac = dx - (float)dc;
    float lo = frac - s, hi = frac + s, inv_w = 1.0f / (2.0f * s);
    float wsum = 0.0f;
    for (int k = 0; k < n; k++) {
        float off = (float)(k - r);
        float ov = fminf(hi, off + 0.5f) - fmaxf(lo, off - 0.5f);
        w[k] = ov > 0.0f ? ov * inv_w : 0.0f;
        wsum += w[k];
    }
    if (wsum > 0.0f) {
        float inv_s = 1.0f / wsum;
        for (int k = 0; k < n; k++) w[k] *= inv_s;
    }
}

static void smooth_gauss3_tile(const float *src, float *dst) {
    // 1-pass 3x3 Gaussian [1 2 1; 2 4 2; 1 2 1] / 16: exact 0.000 response at Nyquist (kills 2-px standing waves!)
    const int T = CFL_TILE_SIZE, mask = T - 1;
    const float inv16 = 1.0f / 16.0f;
    for (int y = 0; y < T; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = src + ym * T, *r0 = src + y * T, *rp = src + yp * T;
        float *out = dst + y * T;
        for (int x = 0; x < T; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            out[x] = (rm[xm] + 2.0f * rm[x] + rm[xp] +
                      2.0f * r0[xm] + 4.0f * r0[x] + 2.0f * r0[xp] +
                      rp[xm] + 2.0f * rp[x] + rp[xp]) * inv16;
        }
    }
}

static void contact_reach_halo_tile(const float *raw, float *halo) {
    // Non-diluting 2-3 px contact-reach halo (r <= 2.5 px, dx^2 + dy^2 <= 6):
    // preserves raw jaw peak while extending smooth 0.85x membrane reach!
    const int T = CFL_TILE_SIZE, ttot = T * T, mask = T - 1;
    memcpy(halo, raw, (size_t)ttot * sizeof(float));
    for (int y = 0; y < T; y++) {
        const float *rrow = raw + y * T;
        for (int x = 0; x < T; x++) {
            float v = rrow[x];
            if (v <= 1e-8f) continue;
            float hv = 0.85f * v;
            for (int dy = -2; dy <= 2; dy++) {
                float *hrow = halo + ((y + dy) & mask) * T;
                for (int dx = -2; dx <= 2; dx++) {
                    int r2 = dx * dx + dy * dy;
                    if (r2 == 0 || r2 > 6) continue;
                    int nx = (x + dx) & mask;
                    if (hv > hrow[nx]) hrow[nx] = hv;
                }
            }
        }
    }
}

static void smooth_3x3_tile(const float *src, float *dst) {
    const int T = CFL_TILE_SIZE, mask = T - 1;
    const float inv9 = 1.0f / 9.0f;
    for (int y = 0; y < T; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        const float *rm = src + ym * T, *r0 = src + y * T, *rp = src + yp * T;
        float *out = dst + y * T;
        for (int x = 0; x < T; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            out[x] = (rm[xm] + rm[x] + rm[xp] +
                      r0[xm] + r0[x] + r0[xp] +
                      rp[xm] + rp[x] + rp[xp]) * inv9;
        }
    }
}

// =========================================================================
// Default Parameters & Founder Genomes
// =========================================================================
CflParams cfl_default_params(int N, unsigned int seed) {
    CflParams p;
    memset(&p, 0, sizeof(p));
    p.N = N;
    int l2 = 0, t = N;
    while (t > 1) { t >>= 1; l2++; }
    p.log2N = l2;
    p.max_orgs = 256;
    p.n_threads = 1;
    p.seed = seed ? seed : 19001u;

    // Physics & CFL bounds (v2.7 Silky Smooth HD default: silky_F)
    p.dt = 0.15f;
    p.s_reint = 0.90f;
    p.max_disp = 1.5f;
    p.max_local_mass = 6.0f;
    p.mu_move = 0.003f;
    p.c_pas = 0.45f;
    p.kappa_sh = 1.5f;
    p.beta_seg = 0.75f;          // One-way passive inter-organ phase segregation (non-overlapping anatomy!)
    p.kappa_turn = 1.2f;
    p.max_rot_disp = 0.45f;
    p.heading_min_dipole = 0.5f;
    p.disable_steric = false;

    // Ecology feature toggles (all ON by default for evolution; toggleable for unit tests)
    p.enable_food = true;
    p.enable_wisps = true;
    p.enable_biomes = true;
    p.enable_reef = true;
    p.enable_cascade = true;
    p.enable_predation = true;
    p.enable_budding = false;     // v2.2: Pure Physical PDE Mitosis is default! (--budding opt-in)
    p.enable_pde_mitosis = true;
    p.pde_mitosis_mode = 0;       // 0 = Variant A (preserve organ fields), 1 = Variant B (reset to A_0)
    p.enable_senescence = true;
    p.enable_mutation = false;
    p.enable_recomb = false;

    // Food, cascade & wisps
    p.alpha_alloc = 1.75f;
    p.Km = 0.25f;
    p.F_max = 1.0f;
    p.B_max = 1.0f;
    p.r_F_uniform = 0.0050f;
    p.r_bg = 0.00008f;
    p.n_wisps = (N >= 512) ? 144 : 36;
    p.wisp_sigma = 7.5f;
    p.wisp_orbit_r = 22.0f;
    p.wisp_bloom_period = 1600.0f;
    p.wisp_orbit_period = 1400.0f;
    p.wisp_amp = 0.020f;
    p.D_F0 = 0.015f;
    p.D_F1 = 0.012f;
    p.D_Fdet = 0.008f;
    p.lam_F0 = 0.0040f;
    p.lam_F1 = 0.0055f;
    p.lam_Fdet = 0.0065f;
    p.food_circ_radius = 6.0f;

    // Biomes & Reef (v3.0: dynamic reefs with saturating cover cap & faster weathering/chipping)
    p.u0_gyre = 0.09f;           // Gentle ocean current (peak 0.0225 px/step ~ 15% of swimmer speed!)
    p.lam_B_crumb = 0.0014f;
    p.lam_B_reef = 0.00022f;
    p.B_crit = 0.03f;
    p.B_wall_thresh = 0.09f;
    p.gamma_B_trap = 6.0f;
    p.beta_B_cover = 8.0f;
    p.kappa_wall = 8.0f;
    p.c_visc_reef = 2.2f;
    p.kappa_sec = 0.045f;
    p.kappa_chip = 0.055f;

    // Predation & Shell (v2.7: true specialist hunter vs armored prey vs grazer RPS; Lindeman pred_eff <= 0.75)
    p.lam_eat = 8.50f;
    p.pred_eff = 0.75f;
    p.c_bite = 0.011f;           // Real continuous armed-jaw & active bite metabolic cost
    p.gamma_sh = 24.0f;          // Strong carapace armor attenuation -> Shell invades cleanly under Pr!
    p.shell_drag_mult = 1.15f;   // Mild bluff-body mobility drag on Shell (+ 0.5x shell_frac quadratic drag work!)
    p.delta_kin = 0.12f;         // Tight kin guard: protects parent/siblings while allowing diverged clades to be non-kin!

    // Upkeep, CTRNN & Optics (3x metabolic time ratio -> t_starve >= 2.5 * t_transit!)
    p.mu_core = 0.008f;
    p.mu_prop = 0.004f;          // <= 0.5 * mu_core (Kleiber low marginal motility tax)
    p.mu_shell = 0.0080f;        // == mu_core (never cheaper than Core; enables Turtle-vs-Gazelle coexistence!)
    p.mu_eye = 0.003f;
    p.mu_gland = 0.007f;
    p.mu_ch = 0.003f;            // Per-expressed-extra-channel coordination upkeep
    p.mu_ch_quad = 0.0030f;      // Gentle O(C^2) cross-channel coupling upkeep above C > 4 (blocks neutral bloat!)
    p.mu_H = 0.008f;             // Marginal cost per EXTRA hidden neuron (H > CFL_BASE_H = 2)
    p.mu_syn = 0.00010f;         // Light synapse upkeep so recurrent & visual circuits wire without drag!
    p.eye_R_max = 48.0f;

    // Budding, Embryogenesis, Starvation & Senescence
    p.bookkeep_interval = 20;
    p.T_mat = 250;
    p.bud_cooldown_steps = 120;
    p.bud_heat_tax = 0.10f;
    p.bud_m_min = 22.0f;
    p.mitosis_min_ratio = 0.25f; // Guard 1: balanced fission on small cells, capped at 1.8*bud_m_min on large adults!
    p.mitosis_min_sep_R = 1.50f; // Guard 2: COM separation >= 1.5*R (no neck-flicker ping-pong!)
    p.gamma_diff = 0.45f;
    p.diff_heat_tax = 0.02f;
    p.T_diff = 40;
    p.starve_frac = 0.40f;
    p.peak_decay_tau = 4000.0f;
    p.starve_hold_steps = 200;
    p.tiny_death_mass = 12.0f;
    p.T_max_age = 12000;

    // Heredity & Mutation (strictly unbiased: p_drop >= p_add + p_dup -> zero mutational ratchet!)
    p.r_mate = 48.0f;
    p.p_recomb = 0.50f;
    p.mut_sigma = 0.07f;
    p.p_add_organ = 0.035f;
    p.p_dup_organ = 0.020f;
    p.p_drop_organ = 0.055f;
    p.p_add_neuron = 0.025f;
    p.p_drop_neuron = 0.040f;
    p.hd_scale = 1.0f;
    p.rep_scale_mult = 0.65f;
    p.theta_A_mult = 0.90f;
    p.smooth_steric_field = false;

    // v3.0 Phase 1 physics, brain-tissue & reef upgrades (CFLSNAP1 v6)
    p.k_col = 32.0f;
    p.col_a_thresh = 0.13f;
    p.col_max_frac = 0.35f;
    p.gape_floor = 0.72f;
    p.reef_cover_cap = 7.0f;
    p.mu_ganglion = 0.0028f;
    p.ganglion_m_target = 8.0f;
    p.mitosis_asym_eps = 1.6e-3f;
    p.enable_bleaching = false;
    p.bleach_period = 35000;
    p.bleach_dur = 4000;
    p.bleach_mult = 5.5f;

    // v3.0 Phase 2: ORG_TOXIN chemical warfare & Aperiodic Selective Shocks (CFLSNAP1 v7)
    p.enable_toxin = true;
    p.mu_toxin = 0.0045f;
    p.kappa_tox = 0.060f;
    p.D_tox = 0.060f;
    p.lam_tox = 0.18f;   // dt=0.15 -> half-life ~25 steps (crisp 10-25px trails, zero acid dead zones!)
    p.lam_venom = 0.65f;
    p.lam_plume_dmg = 0.18f;
    p.tox_max = 1.0f;
    p.enable_shocks = true;
    p.shock_period = 32000;
    p.shock_dur = 4000;
    p.storm_mult = 2.5f;
    p.upwell_frac = 0.45f;
    p.enable_hydro_shape = true;
    p.kappa_yaw = 4.50f;
    p.k_form = 0.35f;

    // v3.0p3 / v3.1a: ORG_FIN anisotropic hydrofoil/keel & Toxin/Eye polish (CFLSNAP1 v8)
    p.enable_fin = true;
    p.mu_fin = 0.0033f;

    // v3.1b: ORG_TENTACLE 1-DOF octopus deploy/retract + Newton-3rd-law grapple & reef anchor (CFLSNAP1 v9)
    p.enable_tentacle = true;
    p.mu_tentacle = 0.0040f;
    p.k_grapple = 1.60f;
    p.kappa_tent_ext = 3.20f;

    return p;
}

void cfl_apply_hd_scale(CflParams *p, float scale) {
    if (!p || scale <= 1.01f) { if (p) p->hd_scale = 1.0f; return; }
    float s = scale;
    float s2 = s * s;
    float inv_s = 1.0f / s;
    p->hd_scale = s;
    if (s > 1.5f && p->N <= 512) p->n_wisps = 36; // 512^2 at 2x HD = exact geometric mirror of 256^2 at 1x!
    // Spatial lengths scale by s (e.g. 2x -> 4x native PDE pixels per organism!)
    p->wisp_sigma       *= s;
    p->wisp_orbit_r     *= s;
    p->food_circ_radius *= s;
    p->eye_R_max        *= s;
    p->r_mate           *= s;
    // Area-integrated masses scale by s^2; biological time per step scales by 1/s (keeps CFL/gather exact!)
    p->bud_m_min        *= s2;
    p->tiny_death_mass  *= s2;
    p->wisp_bloom_period *= s;
    p->wisp_orbit_period *= s;
    p->T_mat             = (int)lroundf((float)p->T_mat * s);
    p->T_max_age         = (int)lroundf((float)p->T_max_age * s);
    p->starve_hold_steps = (int)lroundf((float)p->starve_hold_steps * s);
    p->bud_cooldown_steps = (int)lroundf((float)p->bud_cooldown_steps * s);
    p->T_diff            = (int)lroundf((float)p->T_diff * s);
    p->peak_decay_tau   *= s;
    // Per-step intensive rates scale by 1/s; diffusion D ~ dx^2/dt scales by s; mass-integrated costs scale by s^2/s = s
    p->r_F_uniform      *= inv_s;
    p->r_bg             *= inv_s;
    p->wisp_amp         *= inv_s;
    p->lam_F0           *= inv_s;
    p->lam_F1           *= inv_s;
    p->lam_Fdet         *= inv_s;
    p->D_F0             *= s;
    p->D_F1             *= s;
    p->D_Fdet           *= s;
    p->lam_B_crumb      *= inv_s;
    p->lam_B_reef       *= inv_s;
    p->kappa_sec        *= inv_s;
    p->kappa_chip       *= inv_s;
    p->lam_eat          *= inv_s;
    p->gamma_diff       *= inv_s;
    p->mu_core          *= inv_s;
    p->mu_prop          *= inv_s;
    p->mu_shell         *= inv_s;
    p->mu_eye           *= inv_s;
    p->mu_gland         *= inv_s;
    p->mu_ganglion      *= inv_s;
    p->mu_toxin         *= inv_s;
    p->mu_fin           *= inv_s;
    p->mu_tentacle      *= inv_s;
    p->kappa_tox        *= inv_s;
    p->D_tox            *= s;
    p->lam_tox          *= inv_s;
    p->lam_plume_dmg    *= inv_s;
    p->mu_ch            *= s;
    p->mu_ch_quad       *= s;
    p->mu_H             *= s;
    p->mu_syn           *= s;
    p->c_bite           *= inv_s;
    p->bleach_period     = (int)lroundf((float)p->bleach_period * s);
    p->bleach_dur        = (int)lroundf((float)p->bleach_dur * s);
    p->shock_period      = (int)lroundf((float)p->shock_period * s);
    p->shock_dur         = (int)lroundf((float)p->shock_dur * s);
}

static KernelSpec make_gauss_kernel(float R_rel, float rr, float rw, float mu, float sig, float h) {
    KernelSpec k;
    memset(&k, 0, sizeof(k));
    k.type = KERNEL_GAUSS_RINGS;
    k.R_rel = R_rel;
    k.n_rings = 1;
    k.ring_r[0] = rr;
    k.ring_w[0] = rw;
    k.ring_b[0] = 1.0f;
    k.mu = mu;
    k.sigma = sig;
    k.h = h;
    return k;
}

static KernelSpec make_gauss_kernel2(float R_rel, float rr0, float rw0, float rb0,
                                     float rr1, float rw1, float rb1,
                                     float mu, float sig, float h) {
    KernelSpec k = make_gauss_kernel(R_rel, rr0, rw0, mu, sig, h);
    k.n_rings = 2;
    k.ring_b[0] = rb0;
    k.ring_r[1] = rr1;
    k.ring_w[1] = rw1;
    k.ring_b[1] = rb1;
    return k;
}

static CflOrganSpec make_default_organ(CflOrganType type, bool calibrated_swimmer, uint32_t *rng) {
    CflOrganSpec o;
    memset(&o, 0, sizeof(o));
    o.type = type;
    if (type == ORG_CORE) {
        // Tuned 2-ring C=1 founder: viable at M=75..150, undergoes pure PDE m=2 cleavage above M ~ 220..280!
        o.k_self = make_gauss_kernel2(0.83f, 0.38f, 0.13f, 1.0f, 0.72f, 0.12f, 0.25f, 0.320f, 0.090f, 1.25f);
        o.dev_mass_thresh = 0.0f;
        o.target_frac = 1.0f;
    } else if (type == ORG_PROPULSOR) {
        if (calibrated_swimmer) {
            // Validated Medusa dipole with multi-ring crescent + bilateral fin lobes scaled cleanly to R=10 on 64x64
            o.k_self      = make_gauss_kernel2(0.7006f, 0.3873f, 0.2282f, 1.0f, 0.72f, 0.14f, 0.10f, 0.4224f, 0.1145f, 1.0802f);
            o.k_from_core = make_gauss_kernel(0.8584f, 0.6224f, 0.2320f, 0.2715f, 0.1159f, 1.2694f);
            o.k_to_core   = make_gauss_kernel(0.9411f, 0.2780f, 0.2791f, 0.1131f, 0.1726f, 0.9802f);
            o.asym_a1     = -0.12f; // crescent posterior tail
            o.asym_a2     = -0.14f; // bilateral fin lobes (cos(2*(theta - theta_h)) < 0 at +-pi/2)
            o.target_frac = 0.48f;
        } else {
            // Honest de novo seeding: symmetric adhesion + small N(0, 0.15) perturbation!
            float dh1 = rng ? (0.15f * cfl_randn(rng)) : 0.05f;
            float dh2 = rng ? (0.15f * cfl_randn(rng)) : -0.05f;
            o.k_self      = make_gauss_kernel2(0.72f, 0.38f, 0.21f, 1.0f, 0.72f, 0.14f, 0.18f, 0.32f, 0.13f, 0.90f);
            o.k_from_core = make_gauss_kernel(0.85f, 0.45f, 0.24f, 0.24f, 0.14f, clampf(0.85f + dh1, 0.20f, 2.20f));
            o.k_to_core   = make_gauss_kernel(0.85f, 0.45f, 0.24f, 0.24f, 0.14f, clampf(0.85f + dh2, 0.20f, 2.20f));
            o.target_frac = 0.22f;
        }
        o.dev_mass_thresh = 30.0f;
        o.init_angle = (float)M_PI; // posterior
        o.init_radius = 0.55f;
    } else if (type == ORG_SHELL) {
        o.k_self      = make_gauss_kernel2(0.65f, 0.30f, 0.19f, 1.0f, 0.55f, 0.14f, 0.20f, 0.12f, 0.09f, 0.95f);
        o.k_from_core = make_gauss_kernel(0.92f, 0.46f, 0.23f, 0.28f, 0.15f, 1.26f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = 0.22f;  // gentle posterior shield bias (evolvable in [-1.5, 1.5])
        o.h_bilat     = 0.30f;  // carapace flank wrap (evolvable in [-1.2, 1.2])
        o.asym_a1     = -0.15f; // posterior crescent carapace
        o.asym_a2     = -0.18f; // lateral carapace ribs (+-pi/2)
        o.dev_mass_thresh = 22.0f;
        o.target_frac = 0.16f;
        o.init_angle = (float)M_PI;
        o.init_radius = 0.65f;
    } else if (type == ORG_EYESPOT) {
        o.k_self      = make_gauss_kernel(0.55f, 0.12f, 0.30f, 0.16f, 0.14f, 1.15f);
        o.k_from_core = make_gauss_kernel(0.88f, 0.38f, 0.24f, 0.24f, 0.18f, 1.48f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = -1.15f; // repulsion from posterior Propulsor -> compact anterior nose!
        o.h_bilat     = -0.25f; // midline anterior nose (can evolve > 0 into paired stereo bilateral eyes!)
        o.asym_a1     = 0.20f;  // anterior focus
        o.dev_mass_thresh = 24.0f;
        o.target_frac = 0.08f;
        o.init_angle = 0.0f; // anterior
        o.init_radius = 0.62f;
    } else if (type == ORG_GLAND) {
        o.k_self      = make_gauss_kernel2(0.62f, 0.30f, 0.19f, 1.0f, 0.55f, 0.14f, 0.20f, 0.14f, 0.10f, 0.95f);
        o.k_from_core = make_gauss_kernel(0.85f, 0.35f, 0.22f, 0.32f, 0.15f, 1.05f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = 0.0f;
        o.h_bilat     = 0.55f; // paired bilateral lateral gland wings/ribs!
        o.asym_a2     = -0.40f; // bilateral wing asymmetry (+-pi/2)
        o.dev_mass_thresh = 24.0f;
        o.target_frac = 0.18f;
        o.init_angle = 0.0f;
        o.init_radius = 0.35f;
        // Discrete 1-enzyme role drawn uniformly across all 6 pathways (zero softmax leakage!)
        if (rng) {
            int rx = (int)(cfl_rand01(rng) * (float)CFL_N_GLAND_RX);
            if (rx >= CFL_N_GLAND_RX) rx = CFL_N_GLAND_RX - 1;
            o.gland_rx = rx;
        } else {
            o.gland_rx = RX_F0_TO_F1;
        }
        if (o.gland_rx == RX_REEF) o.target_frac = 0.10f;
    } else if (type == ORG_GANGLION) {
        o.k_self      = make_gauss_kernel(0.58f, 0.16f, 0.28f, 0.16f, 0.13f, 1.10f);
        o.k_from_core = make_gauss_kernel(0.86f, 0.36f, 0.23f, 0.25f, 0.16f, 1.35f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = -1.10f; // anterior cephalization
        o.h_bilat     = 0.25f;  // paired cerebral ganglia
        o.asym_a1     = 0.15f;
        o.dev_mass_thresh = 26.0f;
        o.target_frac = 0.10f;
        o.init_angle  = 0.0f;
        o.init_radius = 0.45f;
    } else if (type == ORG_TOXIN) {
        o.k_self      = make_gauss_kernel(0.60f, 0.18f, 0.26f, 0.18f, 0.14f, 1.05f);
        o.k_from_core = make_gauss_kernel(0.88f, 0.44f, 0.24f, 0.24f, 0.16f, 1.30f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = 0.35f;  // posterior/lateral defensive venom sacs & ink gland
        o.h_bilat     = 0.45f;
        o.asym_a1     = -0.20f;
        o.dev_mass_thresh = 24.0f;
        o.target_frac = 0.10f;
        o.init_angle  = (float)M_PI;
        o.init_radius = 0.60f;
    } else if (type == ORG_FIN) {
        o.k_self      = make_gauss_kernel(0.62f, 0.22f, 0.22f, 0.14f, 0.11f, 0.95f);
        o.k_from_core = make_gauss_kernel(0.92f, 0.48f, 0.22f, 0.22f, 0.15f, 1.32f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = 0.40f;  // posterior/mid-body hydrofoil fairing & caudal keel
        o.h_bilat     = 0.70f;  // bilateral paired pectoral wings
        o.asym_a1     = -0.20f;
        o.asym_a2     = -0.35f; // paired lateral blade anisotropy
        o.dev_mass_thresh = 24.0f;
        o.target_frac = 0.14f;
        o.init_angle  = (float)M_PI;
        o.init_radius = 0.68f;
    } else if (type == ORG_TENTACLE) {
        o.k_self      = make_gauss_kernel(0.64f, 0.20f, 0.24f, 0.15f, 0.12f, 0.98f);
        o.k_from_core = make_gauss_kernel(0.94f, 0.50f, 0.24f, 0.22f, 0.16f, 1.28f);
        o.k_to_core   = make_gauss_kernel(0.80f, 0.40f, 0.20f, 0.25f, 0.15f, 0.0f); // Strictly 0!
        o.h_from_prop = -0.85f; // anterior predatory / exploratory reach
        o.h_bilat     = 0.55f;  // paired bilateral gripping arms
        o.asym_a1     = 0.35f;
        o.asym_a2     = 0.30f;
        o.dev_mass_thresh = 24.0f;
        o.target_frac = 0.14f;
        o.init_angle  = 0.0f;
        o.init_radius = 0.65f;
    }
    return o;
}

void cfl_sort_organs(CflGenome *g) {
    // Keep ch 0 as ORG_CORE; canonically sort 1..n_ch-1 by (type, dev_mass_thresh)
    for (int i = 1; i < g->n_ch; i++) {
        CflOrganSpec key = g->organs[i];
        int j = i - 1;
        while (j >= 1 && (g->organs[j].type > key.type ||
               (g->organs[j].type == key.type && g->organs[j].dev_mass_thresh > key.dev_mass_thresh))) {
            g->organs[j + 1] = g->organs[j];
            j--;
        }
        g->organs[j + 1] = key;
    }
    // Enforce zero back-reaction invariant on all non-propulsor organs
    for (int c = 1; c < g->n_ch; c++) {
        if (g->organs[c].type != ORG_PROPULSOR) {
            g->organs[c].k_to_core.h = 0.0f;
        }
    }
}

// Organism-wide shared x^alpha specialization budget across ALL expressed ORG_GLAND channels!
// Throughput on role r = (X_r * M_gland_tot) * X_r^(alpha - 1) = X_r^alpha * M_gland_tot!
void cfl_org_gland_efficiency(const CflOrg *org, float alpha, float out_eff[CFL_N_GLAND_RX]) {
    float role_w[CFL_N_GLAND_RX] = {0, 0, 0, 0, 0, 0};
    float tot_w = 0.0f;
    bool has_reef = false;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_GLAND) continue;
        int rx = org->genome.organs[c].gland_rx;
        if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
        if (rx == RX_REEF) { has_reef = true; continue; } // Structural calcification does not dilute digestive/predation enzymes
        float w = org->genome.organs[c].target_frac;
        if (w < 0.01f) w = 0.01f;
        role_w[rx] += w;
        tot_w += w;
    }
    // Convex specialist enzyme-pool allocation across distinct active digestive/predation gland reactions
    float exp_m1 = alpha + 5.00f; // alpha_gland = alpha + 6.00 -> pure specialists stay 1.00; split 50/50 omnivores drop to ~0.016!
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
}

// Shared basal-F0 proteome competition: ALL expressed digestive/predation glands compete with basal F0!
// Pure C=1/C=2 keep 1.00x; RX_PRED enforces an obligate >=0.25 commitment floor (blocks 5% mini-jaw omnivore exploit!);
// RX_REEF gets 0.05x (already pays mu_gland+mu_ch+kappa_sec).
float cfl_org_basal_efficiency(const CflOrg *org, float alpha) {
    float w_gland = 0.0f;
    float w_pred  = 0.0f;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_GLAND) continue;
        int rx = org->genome.organs[c].gland_rx;
        float w = org->genome.organs[c].target_frac;
        if (w < 0.01f) w = 0.01f;
        if (rx == RX_PRED) {
            w_pred += w;
        } else {
            if (rx == RX_REEF) w *= 0.05f;
            w_gland += w;
        }
    }
    if (w_pred > 0.0f) {
        if (w_pred < 0.25f) w_pred = 0.25f; // Obligate predator commitment floor: blocks tiny 5% mini-jaw F0 freeloading!
        w_gland += 1.56f * w_pred;
    }
    if (w_gland <= 1e-6f) return 1.0f;
    const float w_basal = 0.72f;
    float share = w_basal / (w_basal + w_gland);
    return powf(share, 0.58f * alpha);
}

CflGenome cfl_founder_proto_cell(void) {
    CflGenome g;
    memset(&g, 0, sizeof(g));
    g.n_ch = 1;
    g.R = 9.5f;
    g.flow_scale = 26.0f;
    g.rep_scale = 12.0f;
    g.theta_A = 1.75f;
    g.n_steric = 2.0f;
    g.bud_mass_thresh = 110.0f;
    g.bud_frac = 0.30f;
    g.kin_tag[0] = 0.5f; g.kin_tag[1] = 0.5f;
    g.neut[0] = 1.0f; g.neut[1] = 1.0f; g.neut[2] = 1.0f;
    g.organs[0] = make_default_organ(ORG_CORE, false, NULL);
    // Baseline H = CFL_BASE_H (2) recurrent core with fast (4) + slow (16) timescales, zero initial weights!
    g.brain.n_hidden = CFL_BASE_H;
    g.brain.tau[0] = 4.0f;
    g.brain.tau[1] = 16.0f;
    return g;
}

CflGenome cfl_founder_proto_swimmer(void) {
    CflGenome g = cfl_founder_proto_cell();
    g.n_ch = 2;
    g.R = 10.0f;
    g.flow_scale = 22.5024f;
    g.rep_scale = 9.9429f;
    g.theta_A = 1.8352f;
    g.bud_mass_thresh = 105.0f;
    g.bud_frac = 0.28f;
    g.organs[0].k_self = make_gauss_kernel(0.7699f, 0.3704f, 0.1350f, 0.4311f, 0.1629f, 0.6122f);
    g.organs[1] = make_default_organ(ORG_PROPULSOR, true, NULL);
    cfl_sort_organs(&g);
    return g;
}

CflGenome cfl_founder_4organ_test(void) {
    CflGenome g = cfl_founder_proto_swimmer();
    g.n_ch = 4;
    g.bud_mass_thresh = 115.0f;
    g.organs[1].target_frac = 0.34f;
    g.organs[2] = make_default_organ(ORG_SHELL, false, NULL);
    g.organs[2].target_frac = 0.16f;
    g.organs[3] = make_default_organ(ORG_EYESPOT, false, NULL);
    g.organs[3].target_frac = 0.10f;
    cfl_sort_organs(&g);
    return g;
}

// =========================================================================
// Structural Mutations (Ohno Exact-Invariance, Add/Drop Organ/Neuron, Recomb)
// =========================================================================
static bool genome_has_organ_type(const CflGenome *g, CflOrganType type) {
    for (int c = 0; c < g->n_ch; c++) {
        if (g->organs[c].type == type) return true;
    }
    return false;
}

static int count_organ_type(const CflGenome *g, CflOrganType type) {
    int cnt = 0;
    for (int c = 0; c < g->n_ch; c++) {
        if (g->organs[c].type == type) cnt++;
    }
    return cnt;
}

static void init_zero_mean_ganglion_neuron(CflGenome *g, int h, uint32_t *rng) {
    bool has_eye  = genome_has_organ_type(g, ORG_EYESPOT);
    bool has_tent = genome_has_organ_type(g, ORG_TENTACLE);
    g->brain.tau[h] = rng ? clampf(6.0f * expf(0.6f * cfl_randn(rng)), 1.5f, 40.0f) : 8.0f;
    g->brain.bias_h[h] = 0.0f;
    for (int j = 0; j < CFL_N_IN; j++) {
        if ((j >= 9 && j <= 13) || j == 17) {
            g->brain.W_in[h][j] = (has_eye && rng) ? (0.20f * cfl_randn(rng)) : 0.0f;
        } else if (j == 18) {
            g->brain.W_in[h][j] = (has_tent && rng) ? (0.20f * cfl_randn(rng)) : 0.0f;
        } else {
            g->brain.W_in[h][j] = rng ? (0.20f * cfl_randn(rng)) : 0.0f;
        }
    }
    for (int k = 0; k < CFL_MAX_H; k++) {
        g->brain.W_rec[h][k] = 0.0f;
        g->brain.W_rec[k][h] = 0.0f;
    }
    for (int m = 0; m < CFL_N_OUT; m++) {
        g->brain.W_out[m][h] = 0.0f;
    }
}

static void gate_unexpressed_synapses(CflGenome *g) {
    bool has_eye   = genome_has_organ_type(g, ORG_EYESPOT);
    bool has_prop  = genome_has_organ_type(g, ORG_PROPULSOR);
    bool has_gland = genome_has_organ_type(g, ORG_GLAND);
    bool has_toxin = genome_has_organ_type(g, ORG_TOXIN);
    bool has_tent  = genome_has_organ_type(g, ORG_TENTACLE);
    // v1.6: strictly zero stateless W_dir bypass (100% sensorimotor control flows through recurrent H!)
    memset(g->brain.W_dir, 0, sizeof(g->brain.W_dir));
    if (!has_eye) {
        for (int h = 0; h < g->brain.n_hidden; h++) {
            for (int j = 9; j <= 13; j++) g->brain.W_in[h][j] = 0.0f;
            g->brain.W_in[h][17] = 0.0f;
        }
    }
    if (!has_prop) {
        for (int m = 0; m <= 1; m++) {
            g->brain.bias_out[m] = 0.0f;
            for (int h = 0; h < g->brain.n_hidden; h++) g->brain.W_out[m][h] = 0.0f;
        }
    }
    if (!has_gland) {
        for (int m = 2; m <= 3; m++) {
            g->brain.bias_out[m] = 0.0f;
            for (int h = 0; h < g->brain.n_hidden; h++) g->brain.W_out[m][h] = 0.0f;
        }
    }
    if (!has_toxin) {
        g->brain.bias_out[5] = 0.0f;
        for (int h = 0; h < g->brain.n_hidden; h++) g->brain.W_out[5][h] = 0.0f;
    }
    if (!has_tent) {
        g->brain.bias_out[6] = 0.0f;
        for (int h = 0; h < g->brain.n_hidden; h++) {
            g->brain.W_in[h][18] = 0.0f;
            g->brain.W_out[6][h] = 0.0f;
        }
    }
}

void cfl_ohno_duplicate_organ(CflGenome *g, int src_ch) {
    if (g->n_ch >= CFL_MAX_CH || src_ch < 1 || src_ch >= g->n_ch) return;
    CflOrganSpec *orig = &g->organs[src_ch];
    CflOrganType dup_type = orig->type;
    // Halve target_frac & scale (mu, sigma) <- (mu/2, sigma/2) on source-A_c kernels!
    orig->target_frac = clampf(0.5f * orig->target_frac, 0.05f, 0.45f);
    orig->k_self.mu    = clampf(0.5f * orig->k_self.mu,    0.015f, 0.90f);
    orig->k_self.sigma = clampf(0.5f * orig->k_self.sigma, 0.015f, 0.50f);
    if (orig->type == ORG_PROPULSOR) {
        orig->k_to_core.mu    = clampf(0.5f * orig->k_to_core.mu,    0.015f, 0.90f);
        orig->k_to_core.sigma = clampf(0.5f * orig->k_to_core.sigma, 0.015f, 0.50f);
        orig->k_to_core.h     = clampf(0.5f * orig->k_to_core.h,     0.05f,  2.50f);
    }
    // k_from_core & h_from_prop unchanged (Core mass & total Propulsor mass unchanged!)
    g->organs[g->n_ch] = *orig;
    g->n_ch++;
    cfl_sort_organs(g);
    if (dup_type == ORG_GANGLION) {
        int n_gang = count_organ_type(g, ORG_GANGLION);
        if (g->brain.n_hidden < CFL_MAX_H && g->brain.n_hidden < CFL_BASE_H + n_gang) {
            int h = g->brain.n_hidden++;
            init_zero_mean_ganglion_neuron(g, h, NULL);
        }
    }
    gate_unexpressed_synapses(g);
}

void cfl_add_organ(CflGenome *g, CflOrganType type, uint32_t *rng) {
    if (g->n_ch >= CFL_MAX_CH || type == ORG_CORE) return;
    bool had_type = genome_has_organ_type(g, type);
    g->organs[g->n_ch] = make_default_organ(type, false, rng);
    g->n_ch++;
    cfl_sort_organs(g);
    if (type == ORG_GANGLION) {
        int n_gang = count_organ_type(g, ORG_GANGLION);
        if (g->brain.n_hidden < CFL_MAX_H && g->brain.n_hidden < CFL_BASE_H + n_gang) {
            int h = g->brain.n_hidden++;
            init_zero_mean_ganglion_neuron(g, h, rng);
        }
    } else if (!had_type && type == ORG_TOXIN) {
        // Strictly silent at rest (u_tox_raw <= 0.19 < 0.20 deadzone), yet only +0.11 below threshold
        // so evolution easily tunes active ink clouds, AND fires a 3x stronger squid-ink blast on predator bite!
        g->brain.bias_out[5] = -0.80f;
        if (g->brain.n_hidden > 0) {
            int h_tox = (g->brain.n_hidden > CFL_BASE_H) ? CFL_BASE_H : (g->brain.n_hidden - 1);
            float best_sc = 1e9f;
            int h_start = (g->brain.n_hidden > CFL_BASE_H) ? CFL_BASE_H : 0;
            for (int h = h_start; h < g->brain.n_hidden; h++) {
                float sc = fabsf(g->brain.W_out[0][h]) + fabsf(g->brain.W_out[1][h])
                         + fabsf(g->brain.W_in[h][0]) + fabsf(g->brain.W_in[h][1]);
                if (sc < best_sc) { best_sc = sc; h_tox = h; }
            }
            if (h_tox >= CFL_BASE_H) g->brain.bias_h[h_tox] = -0.25f;
            g->brain.W_in[h_tox][3]  = 4.50f; // pain (in[3]) -> fast defensive squid-ink reflex!
            g->brain.W_out[5][h_tox] = 1.35f;
        }
    } else if (!had_type && type == ORG_TENTACLE) {
        // Birth synaptogenesis: gentle default deployed feeler posture (bias_out[6]=+0.35),
        // and tactile contact (tent_touch in[18]) triggers negative u_tent -> instant octopus reel-in!
        g->brain.bias_out[6] = +0.35f;
        if (g->brain.n_hidden > 0) {
            int h_tent = (g->brain.n_hidden > CFL_BASE_H) ? (g->brain.n_hidden - 1) : (g->brain.n_hidden - 1);
            float best_sc = 1e9f;
            int h_start = (g->brain.n_hidden > CFL_BASE_H) ? CFL_BASE_H : 0;
            for (int h = h_start; h < g->brain.n_hidden; h++) {
                float sc = fabsf(g->brain.W_out[0][h]) + fabsf(g->brain.W_out[1][h])
                         + fabsf(g->brain.W_out[5][h]) + fabsf(g->brain.W_in[h][3]);
                if (sc < best_sc) { best_sc = sc; h_tent = h; }
            }
            if (h_tent >= CFL_BASE_H) g->brain.bias_h[h_tent] = -0.15f;
            g->brain.W_in[h_tent][18] = +3.50f; // tactile tent_touch -> excite reel neuron
            g->brain.W_out[6][h_tent] = -1.60f; // negative u_tent -> retract & reel prey into jaws!
        }
    } else if (!had_type && rng && type == ORG_EYESPOT) {
        // Wire optic weights onto an existing neuron (preferring h >= CFL_BASE_H if ORG_GANGLION exists, else least-used h=0..1)
        int h_eye = -1;
        int h_start = (g->brain.n_hidden > CFL_BASE_H) ? CFL_BASE_H : 0;
        float best_score = 1e9f;
        for (int h = h_start; h < g->brain.n_hidden; h++) {
            float sc = fabsf(g->brain.W_out[0][h]) + fabsf(g->brain.W_out[2][h]);
            if (sc < best_score) { best_score = sc; h_eye = h; }
        }
        if (h_eye >= 0) {
            float sgn = (cfl_rand01(rng) < 0.5f) ? 1.0f : -1.0f;
            for (int j = 9; j <= 11; j++) g->brain.W_in[h_eye][j] = 0.35f * cfl_randn(rng);
            g->brain.W_in[h_eye][12] = 2.50f * sgn;
            g->brain.W_in[h_eye][13] = 0.35f * cfl_randn(rng);
            if (genome_has_organ_type(g, ORG_PROPULSOR)) {
                g->brain.W_out[1][h_eye] = 1.60f * ((cfl_rand01(rng) < 0.5f) ? 1.0f : -1.0f);
            }
        }
    }
    gate_unexpressed_synapses(g);
}

void cfl_drop_organ(CflGenome *g, int ch) {
    if (g->n_ch <= 1 || ch < 1 || ch >= g->n_ch) return;
    CflOrganType dropped_type = g->organs[ch].type;
    for (int i = ch; i < g->n_ch - 1; i++) g->organs[i] = g->organs[i + 1];
    memset(&g->organs[g->n_ch - 1], 0, sizeof(CflOrganSpec));
    g->n_ch--;
    if (dropped_type == ORG_GANGLION) {
        int n_gang = count_organ_type(g, ORG_GANGLION);
        while (g->brain.n_hidden > CFL_BASE_H + n_gang && g->brain.n_hidden > CFL_BASE_H) {
            cfl_drop_neuron(g, g->brain.n_hidden - 1);
        }
    }
    gate_unexpressed_synapses(g);
}

void cfl_add_neuron(CflGenome *g, uint32_t *rng) {
    if (g->brain.n_hidden >= CFL_MAX_H) return;
    int n_gang = count_organ_type(g, ORG_GANGLION);
    if (g->brain.n_hidden >= CFL_BASE_H + n_gang) {
        if (g->n_ch >= CFL_MAX_CH) return;
        g->organs[g->n_ch] = make_default_organ(ORG_GANGLION, false, rng);
        g->n_ch++;
        cfl_sort_organs(g);
    }
    int h = g->brain.n_hidden++;
    init_zero_mean_ganglion_neuron(g, h, rng);
    gate_unexpressed_synapses(g);
}

void cfl_drop_neuron(CflGenome *g, int h_idx) {
    int H = g->brain.n_hidden;
    if (H <= CFL_BASE_H || h_idx < 0 || h_idx >= H) return;
    for (int i = h_idx; i < H - 1; i++) {
        g->brain.tau[i] = g->brain.tau[i + 1];
        g->brain.bias_h[i] = g->brain.bias_h[i + 1];
        memcpy(g->brain.W_in[i], g->brain.W_in[i + 1], sizeof(g->brain.W_in[i]));
        for (int m = 0; m < CFL_N_OUT; m++) g->brain.W_out[m][i] = g->brain.W_out[m][i + 1];
        for (int k = 0; k < H; k++) g->brain.W_rec[i][k] = g->brain.W_rec[i + 1][k];
    }
    for (int i = 0; i < H - 1; i++) {
        for (int k = h_idx; k < H - 1; k++) g->brain.W_rec[i][k] = g->brain.W_rec[i][k + 1];
        g->brain.W_rec[i][H - 1] = 0.0f;
    }
    g->brain.n_hidden--;
    int n_gang = count_organ_type(g, ORG_GANGLION);
    if (g->brain.n_hidden < CFL_BASE_H + n_gang) {
        for (int c = g->n_ch - 1; c >= 1; c--) {
            if (g->organs[c].type == ORG_GANGLION) {
                for (int i = c; i < g->n_ch - 1; i++) g->organs[i] = g->organs[i + 1];
                memset(&g->organs[g->n_ch - 1], 0, sizeof(CflOrganSpec));
                g->n_ch--;
                break;
            }
        }
    }
}

// Type-aligned size-neutral 80/10/10 kin-matched modular recombination (v5.1 fix!)
void cfl_recombine_genomes(const CflGenome *p1, const CflGenome *p2, CflGenome *child, uint32_t *rng) {
    *child = *p1;
    // 1. Linked global physical block (50% swap)
    if (cfl_rand01(rng) < 0.50f) {
        child->R = p2->R;
        child->flow_scale = p2->flow_scale;
        child->rep_scale = p2->rep_scale;
        child->theta_A = p2->theta_A;
        child->organs[0] = p2->organs[0];
    }
    if (cfl_rand01(rng) < 0.50f) {
        child->bud_mass_thresh = p2->bud_mass_thresh;
        child->bud_frac = p2->bud_frac;
    }
    // 2. Organ list: 80% type-aligned homologous swap, 10% bounded grow, 10% bounded prune
    float r_org = cfl_rand01(rng);
    if (r_org < 0.80f) {
        // Pair organs by matching CflOrganType (1st with 1st, 2nd with 2nd, etc.)
        for (int t = ORG_PROPULSOR; t < CFL_N_ORG_TYPES; t++) {
            int idx1[CFL_MAX_CH], n1 = 0, idx2[CFL_MAX_CH], n2 = 0;
            for (int c = 1; c < child->n_ch; c++) if ((int)child->organs[c].type == t) idx1[n1++] = c;
            for (int c = 1; c < p2->n_ch; c++)    if ((int)p2->organs[c].type == t)    idx2[n2++] = c;
            int np = (n1 < n2) ? n1 : n2;
            for (int k = 0; k < np; k++) {
                if (cfl_rand01(rng) < 0.50f) child->organs[idx1[k]] = p2->organs[idx2[k]];
            }
        }
    } else if (r_org < 0.90f) {
        if (child->n_ch < p2->n_ch && child->n_ch < CFL_MAX_CH && p2->n_ch > 1) {
            int pick = 1 + (int)(cfl_rand01(rng) * (float)(p2->n_ch - 1));
            if (pick >= p2->n_ch) pick = p2->n_ch - 1;
            child->organs[child->n_ch++] = p2->organs[pick];
        }
    } else {
        if (child->n_ch > p2->n_ch && child->n_ch > 1) {
            int drop = 1 + (int)(cfl_rand01(rng) * (float)(child->n_ch - 1));
            if (drop >= child->n_ch) drop = child->n_ch - 1;
            cfl_drop_organ(child, drop);
        }
    }
    cfl_sort_organs(child);

    // 3. CTRNN: 80% homologous atomic neuron-unit swap, 10% bounded grow, 10% bounded prune
    int H1 = child->brain.n_hidden, H2 = p2->brain.n_hidden;
    int donor[CFL_MAX_H];
    for (int h = 0; h < CFL_MAX_H; h++) donor[h] = 0;
    float r_nn = cfl_rand01(rng);
    if (r_nn < 0.80f) {
        int nh = (H1 < H2) ? H1 : H2;
        for (int h = 0; h < nh; h++) {
            if (cfl_rand01(rng) < 0.50f) {
                donor[h] = 1;
                child->brain.tau[h] = p2->brain.tau[h];
                child->brain.bias_h[h] = p2->brain.bias_h[h];
                memcpy(child->brain.W_in[h], p2->brain.W_in[h], sizeof(child->brain.W_in[h]));
                for (int m = 0; m < CFL_N_OUT; m++) child->brain.W_out[m][h] = p2->brain.W_out[m][h];
                child->brain.W_rec[h][h] = p2->brain.W_rec[h][h];
            }
        }
        // Copy cross-recurrent weights where both neurons came from p2
        for (int h = 0; h < nh; h++) {
            for (int k = 0; k < nh; k++) {
                if (h != k && donor[h] == 1 && donor[k] == 1) {
                    child->brain.W_rec[h][k] = p2->brain.W_rec[h][k];
                }
            }
        }
    } else if (r_nn < 0.90f) {
        if (H1 < H2 && H1 < CFL_MAX_H) {
            int src = (int)(cfl_rand01(rng) * (float)H2);
            if (src >= H2) src = H2 - 1;
            int dst = child->brain.n_hidden++;
            child->brain.tau[dst] = p2->brain.tau[src];
            child->brain.bias_h[dst] = p2->brain.bias_h[src];
            memcpy(child->brain.W_in[dst], p2->brain.W_in[src], sizeof(child->brain.W_in[dst]));
            for (int m = 0; m < CFL_N_OUT; m++) child->brain.W_out[m][dst] = p2->brain.W_out[m][src];
            for (int k = 0; k < child->brain.n_hidden; k++) {
                child->brain.W_rec[dst][k] = 0.0f;
                child->brain.W_rec[k][dst] = 0.0f;
            }
            child->brain.W_rec[dst][dst] = p2->brain.W_rec[src][src];
        }
    } else {
        if (H1 > H2 && H1 > CFL_BASE_H) {
            int drop = (int)(cfl_rand01(rng) * (float)H1);
            if (drop >= H1) drop = H1 - 1;
            cfl_drop_neuron(child, drop);
        }
    }
    // Independent 50% swap of output biases and neutral control genes
    for (int m = 0; m < CFL_N_OUT; m++) {
        if (cfl_rand01(rng) < 0.50f) {
            child->brain.bias_out[m] = p2->brain.bias_out[m];
        }
    }
    for (int j = 0; j < 3; j++) {
        if (cfl_rand01(rng) < 0.50f) child->neut[j] = p2->neut[j];
    }
    // Reconcile n_hidden to min(CFL_MAX_H, CFL_BASE_H + n_gang) post-recombination
    {
        int n_gang = count_organ_type(child, ORG_GANGLION);
        int target_H = CFL_BASE_H + n_gang;
        if (target_H > CFL_MAX_H) target_H = CFL_MAX_H;
        while (child->brain.n_hidden > target_H && child->brain.n_hidden > CFL_BASE_H) {
            cfl_drop_neuron(child, child->brain.n_hidden - 1);
        }
        while (child->brain.n_hidden < target_H && child->brain.n_hidden < CFL_MAX_H) {
            int h = child->brain.n_hidden++;
            init_zero_mean_ganglion_neuron(child, h, rng);
        }
    }
    gate_unexpressed_synapses(child);
}

static void mutate_kernel_spec(KernelSpec *k, float p_gene, float sig, bool allow_h, uint32_t *rng) {
    if (k->n_rings < 1) k->n_rings = 1;
    if (k->n_rings > 3) k->n_rings = 3;
    // Bert-Chan multi-ring structural evolution (n_rings = 1..3, symmetric add/drop, smooth b=0.15 entry!)
    if (k->n_rings < 3 && cfl_rand01(rng) < 0.30f * p_gene) {
        int nr = k->n_rings++;
        k->ring_r[nr] = clampf(0.20f + 0.65f * cfl_rand01(rng), 0.12f, 0.88f);
        k->ring_w[nr] = clampf(0.10f + 0.12f * cfl_rand01(rng), 0.06f, 0.30f);
        k->ring_b[nr] = 0.15f;
    } else if (k->n_rings > 1 && cfl_rand01(rng) < 0.30f * p_gene) {
        k->n_rings--;
    }
    if (cfl_rand01(rng) < p_gene) k->R_rel = clampf(k->R_rel * expf(sig * cfl_randn(rng)), 0.40f, 1.25f);
    for (int b = 0; b < k->n_rings; b++) {
        float pb = p_gene / (float)k->n_rings;
        if (cfl_rand01(rng) < pb) {
            float r_lo = (b == 0) ? 0.08f : 0.12f;
            float base_r = (k->ring_r[b] < 0.05f) ? 0.10f : k->ring_r[b];
            k->ring_r[b] = clampf(base_r * expf(sig * cfl_randn(rng)), r_lo, 0.88f);
        }
        if (cfl_rand01(rng) < pb) k->ring_w[b] = clampf(k->ring_w[b] * expf(sig * cfl_randn(rng)), 0.06f, 0.38f);
        if (b > 0 && cfl_rand01(rng) < pb) k->ring_b[b] = clampf(k->ring_b[b] * expf(1.5f * sig * cfl_randn(rng)), 0.05f, 1.0f);
    }
    if (cfl_rand01(rng) < p_gene) k->mu    = clampf(k->mu    * expf(sig * cfl_randn(rng)), 0.015f, 0.90f);
    if (cfl_rand01(rng) < p_gene) k->sigma = clampf(k->sigma * expf(sig * cfl_randn(rng)), 0.015f, 0.50f);
    if (allow_h && cfl_rand01(rng) < p_gene) {
        k->h = clampf(k->h * expf(sig * cfl_randn(rng)), 0.08f, 2.50f);
    }
}

void cfl_mutate_genome(CflGenome *g, const CflParams *p, uint32_t *rng) {
    float sig = p->mut_sigma;
    if (sig <= 0.0f) return;

    // 1. Macro-structural mutations (constant per-birth rates, decoupled from Drake scaling!)
    if (g->n_ch < CFL_MAX_CH && cfl_rand01(rng) < p->p_add_organ) {
        CflOrganType avail[CFL_N_ORG_TYPES];
        int n_av = 0;
        for (int t = ORG_PROPULSOR; t < CFL_N_ORG_TYPES; t++) {
            if (t == ORG_TOXIN    && !p->enable_toxin)    continue;
            if (t == ORG_FIN      && !p->enable_fin)      continue;
            if (t == ORG_TENTACLE && !p->enable_tentacle) continue;
            avail[n_av++] = (CflOrganType)t;
        }
        if (n_av > 0) {
            int idx = (int)(cfl_rand01(rng) * (float)n_av);
            if (idx >= n_av) idx = n_av - 1;
            cfl_add_organ(g, avail[idx], rng);
        }
    }
    if (g->n_ch > 1 && g->n_ch < CFL_MAX_CH && cfl_rand01(rng) < p->p_dup_organ) {
        int src = 1 + (int)(cfl_rand01(rng) * (float)(g->n_ch - 1));
        if (src >= g->n_ch) src = g->n_ch - 1;
        cfl_ohno_duplicate_organ(g, src);
    }
    float p_drop_eff = p->p_drop_organ * (1.0f + 0.12f * (float)(g->n_ch > 4 ? (g->n_ch - 4) : 0));
    if (p_drop_eff > 0.25f) p_drop_eff = 0.25f;
    if (g->n_ch > 1 && cfl_rand01(rng) < p_drop_eff) {
        int ch = 1 + (int)(cfl_rand01(rng) * (float)(g->n_ch - 1));
        if (ch >= g->n_ch) ch = g->n_ch - 1;
        cfl_drop_organ(g, ch);
    }
    if (g->brain.n_hidden < CFL_MAX_H && cfl_rand01(rng) < p->p_add_neuron) {
        cfl_add_neuron(g, rng);
    }
    if (g->brain.n_hidden > CFL_BASE_H && cfl_rand01(rng) < p->p_drop_neuron) {
        int h = CFL_BASE_H + (int)(cfl_rand01(rng) * (float)(g->brain.n_hidden - CFL_BASE_H));
        if (h >= g->brain.n_hidden) h = g->brain.n_hidden - 1;
        cfl_drop_neuron(g, h);
    }

    // 2. Drake's Rule parameter scaling (~2.5 expected physical mutations/birth regardless of n_ch)
    int n_phys_genes = 9 + 8; // global + core self kernel + asym_a1/a2
    for (int c = 1; c < g->n_ch; c++) {
        n_phys_genes += (g->organs[c].type == ORG_PROPULSOR) ? 24 : 19;
        if (g->organs[c].type == ORG_GLAND) n_phys_genes += 1;
    }
    float p_gene = clampf(2.5f / (float)n_phys_genes, 0.01f, 0.30f);

    if (cfl_rand01(rng) < p_gene) g->R               = clampf(g->R * expf(sig * cfl_randn(rng)), 7.0f, 15.0f);
    if (cfl_rand01(rng) < p_gene) g->flow_scale      = clampf(g->flow_scale * expf(sig * cfl_randn(rng)), 6.0f, 32.0f);
    if (cfl_rand01(rng) < p_gene) g->rep_scale       = clampf(g->rep_scale  * expf(sig * cfl_randn(rng)), 2.5f, 16.0f);
    if (cfl_rand01(rng) < p_gene) g->theta_A         = clampf(g->theta_A    * expf(sig * cfl_randn(rng)), 0.70f, 3.60f);
    if (cfl_rand01(rng) < p_gene) g->bud_mass_thresh = clampf(g->bud_mass_thresh * expf(sig * cfl_randn(rng)), 50.0f, 220.0f);
    if (cfl_rand01(rng) < p_gene) g->bud_frac        = clampf(g->bud_frac   * expf(sig * cfl_randn(rng)), 0.18f, 0.40f);
    float p_kin = fmaxf(0.12f, 3.0f * p_gene);
    if (cfl_rand01(rng) < p_kin)  g->kin_tag[0]      = clampf(g->kin_tag[0] + 0.14f * cfl_randn(rng), 0.0f, 1.0f);
    if (cfl_rand01(rng) < p_kin)  g->kin_tag[1]      = clampf(g->kin_tag[1] + 0.14f * cfl_randn(rng), 0.0f, 1.0f);

    mutate_kernel_spec(&g->organs[0].k_self, p_gene, sig, true, rng);
    if (cfl_rand01(rng) < p_gene) g->organs[0].asym_a1 = clampf(g->organs[0].asym_a1 + 0.18f * cfl_randn(rng), -0.75f, 0.75f);
    if (cfl_rand01(rng) < p_gene) g->organs[0].asym_a2 = clampf(g->organs[0].asym_a2 + 0.18f * cfl_randn(rng), -0.75f, 0.75f);
    for (int c = 1; c < g->n_ch; c++) {
        CflOrganSpec *o = &g->organs[c];
        mutate_kernel_spec(&o->k_self, p_gene, sig, true, rng);
        mutate_kernel_spec(&o->k_from_core, p_gene, sig, true, rng);
        if (o->type == ORG_PROPULSOR) {
            mutate_kernel_spec(&o->k_to_core, p_gene, sig, true, rng);
        } else {
            o->k_to_core.h = 0.0f;
            if (cfl_rand01(rng) < p_gene) o->h_from_prop = clampf(o->h_from_prop + 0.25f * cfl_randn(rng), -1.5f, 1.5f);
            if (cfl_rand01(rng) < p_gene) o->h_bilat     = clampf(o->h_bilat     + 0.25f * cfl_randn(rng), -1.2f, 1.2f);
        }
        if (cfl_rand01(rng) < p_gene) o->asym_a1 = clampf(o->asym_a1 + 0.18f * cfl_randn(rng), -0.75f, 0.75f);
        if (cfl_rand01(rng) < p_gene) o->asym_a2 = clampf(o->asym_a2 + 0.18f * cfl_randn(rng), -0.75f, 0.75f);
        if (cfl_rand01(rng) < p_gene) o->dev_mass_thresh = clampf(o->dev_mass_thresh * expf(sig * cfl_randn(rng)), 20.0f, 140.0f);
        if (cfl_rand01(rng) < p_gene) o->target_frac     = clampf(o->target_frac * expf(sig * cfl_randn(rng)), 0.05f, 0.45f);
        if (cfl_rand01(rng) < p_gene) {
            o->init_angle += 0.35f * cfl_randn(rng);
            if (o->init_angle >  (float)M_PI) o->init_angle -= 2.0f * (float)M_PI;
            if (o->init_angle < -(float)M_PI) o->init_angle += 2.0f * (float)M_PI;
        }
        if (cfl_rand01(rng) < p_gene) o->init_radius = clampf(o->init_radius + 0.12f * cfl_randn(rng), 0.0f, 1.0f);
        if (o->type == ORG_GLAND) {
            // Discrete 1-enzyme role mutation at matched per-gene rate
            if (cfl_rand01(rng) < p_gene) {
                int nr = (int)(cfl_rand01(rng) * (float)CFL_N_GLAND_RX);
                if (nr >= CFL_N_GLAND_RX) nr = CFL_N_GLAND_RX - 1;
                o->gland_rx = nr;
            }
        }
    }

    // 3. Drake's Rule recurrent CTRNN scaling (ZERO W_dir bypass!): p_syn ~ 1/H, p_rec ~ 1/H^2
    int H = g->brain.n_hidden;
    float p_bout = 0.08f;
    float p_syn = (H > 0) ? clampf(0.24f / (float)H, 0.03f, 0.14f) : 0.0f;
    float p_rec = (H > 0) ? clampf(0.32f / (float)(H * H), 0.02f, 0.12f) : 0.0f;
    for (int m = 0; m < CFL_N_OUT; m++) {
        if (cfl_rand01(rng) < p_bout) g->brain.bias_out[m] = clampf(g->brain.bias_out[m] + 0.22f * cfl_randn(rng), -3.0f, 3.0f);
    }
    for (int h = 0; h < H; h++) {
        if (cfl_rand01(rng) < p_syn) g->brain.tau[h]    = clampf(g->brain.tau[h] * expf(0.22f * cfl_randn(rng)), 1.5f, 40.0f);
        if (cfl_rand01(rng) < p_syn) g->brain.bias_h[h] = clampf(g->brain.bias_h[h] + 0.22f * cfl_randn(rng), -3.0f, 3.0f);
        for (int j = 0; j < CFL_N_IN; j++) {
            if (cfl_rand01(rng) < p_syn) g->brain.W_in[h][j] = clampf(g->brain.W_in[h][j] + 0.28f * cfl_randn(rng), -4.0f, 4.0f);
        }
        for (int m = 0; m < CFL_N_OUT; m++) {
            if (cfl_rand01(rng) < p_syn) g->brain.W_out[m][h] = clampf(g->brain.W_out[m][h] + 0.28f * cfl_randn(rng), -4.0f, 4.0f);
        }
        for (int k = 0; k < H; k++) {
            if (cfl_rand01(rng) < p_rec) g->brain.W_rec[h][k] = clampf(g->brain.W_rec[h][k] + 0.28f * cfl_randn(rng), -4.0f, 4.0f);
        }
    }
    // Matched neutral control drift!
    for (int j = 0; j < 3; j++) {
        if (cfl_rand01(rng) < p_gene) g->neut[j] = clampf(g->neut[j] * expf(sig * cfl_randn(rng)), 0.10f, 10.0f);
    }
    cfl_sort_organs(g);
    gate_unexpressed_synapses(g);
}

// =========================================================================
// World Lifecycle, Biomes & Wisps Initialization
// =========================================================================
static void alloc_scratch(CflScratch *s) {
    int tt = CFL_TILE_SIZE * CFL_TILE_SIZE;
    for (int c = 0; c < CFL_MAX_CH; c++) {
        s->A_next[c] = alloc_f32(tt);
        s->A_re[c]   = alloc_f32(tt);
        s->A_im[c]   = alloc_f32(tt);
        s->U[c]      = alloc_f32(tt);
    }
    s->M_loc        = alloc_f32(tt);
    s->M_own        = alloc_f32(tt);
    s->M_tilde_loc  = alloc_f32(tt);
    s->M_tilde_full = alloc_f32(tt);
    s->P_prop       = alloc_f32(tt);
    s->gx = alloc_f32(tt); s->gy = alloc_f32(tt);
    s->gmx_loc = alloc_f32(tt); s->gmy_loc = alloc_f32(tt);
    s->gmx_full = alloc_f32(tt); s->gmy_full = alloc_f32(tt);
    s->frot_x = alloc_f32(tt); s->frot_y = alloc_f32(tt);
    s->wall_x = alloc_f32(tt); s->wall_y = alloc_f32(tt);
    s->tmp_re = alloc_f32(tt); s->tmp_im = alloc_f32(tt);
    s->smooth_ac = alloc_f32(tt);
    s->smooth_col = alloc_f32(tt);
    s->gcol_x = alloc_f32(tt);
    s->gcol_y = alloc_f32(tt);
}

static void free_scratch(CflScratch *s) {
    for (int c = 0; c < CFL_MAX_CH; c++) {
        free(s->A_next[c]); free(s->A_re[c]); free(s->A_im[c]); free(s->U[c]);
    }
    free(s->M_loc); free(s->M_own); free(s->M_tilde_loc); free(s->M_tilde_full);
    free(s->P_prop);
    free(s->gx); free(s->gy); free(s->gmx_loc); free(s->gmy_loc);
    free(s->gmx_full); free(s->gmy_full);
    free(s->frot_x); free(s->frot_y); free(s->wall_x); free(s->wall_y);
    free(s->tmp_re); free(s->tmp_im); free(s->smooth_ac);
    free(s->smooth_col); free(s->gcol_x); free(s->gcol_y);
}

static void init_biomes_and_wisps(CflWorld *w) {
    int N = w->p.N, wtot = N * N, mask = N - 1;
    float *psi = alloc_f32(wtot);
    const float two_pi_N = (float)(2.0 * M_PI / (double)N);

    for (int y = 0; y < N; y++) {
        float v = (float)y * two_pi_N;
        for (int x = 0; x < N; x++) {
            float u = (float)x * two_pi_N;
            int wi = y * N + x;
            if (w->p.enable_biomes) {
                float z = 0.60f * sinf(u) + 0.45f * cosf(v) + 0.25f * sinf(u - v);
                float ws = clampf((z - 0.10f) / 0.45f, 0.0f, 1.0f);
                float wt = clampf((-z - 0.20f) / 0.45f, 0.0f, 1.0f);
                float wg = clampf(1.0f - ws - wt, 0.0f, 1.0f);
                float sum = ws + wt + wg;
                float inv = (sum > 1e-6f) ? (1.0f / sum) : 1.0f;
                w->w_shallows[wi] = ws * inv;
                w->w_trench[wi]   = wt * inv;
                w->w_gyre[wi]     = wg * inv;
                // Masked streamfunction -> central-diff curl is strictly divergence-free!
                psi[wi] = w->w_gyre[wi] * cosf(u) * cosf(v);
            } else {
                w->w_shallows[wi] = 1.0f;
                w->w_trench[wi]   = 0.0f;
                w->w_gyre[wi]     = 0.0f;
                psi[wi] = 0.0f;
            }
        }
    }

    // Numerical central-diff curl: u_bg = (-dPsi/dy, +dPsi/dx), normalized to peak u0_gyre
    float max_u = 0.0f;
    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & mask, yp = (y + 1) & mask;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & mask, xp = (x + 1) & mask;
            int wi = y * N + x;
            float dpsi_dx = 0.5f * (psi[y * N + xp] - psi[y * N + xm]);
            float dpsi_dy = 0.5f * (psi[yp * N + x] - psi[ym * N + x]);
            w->u_bg_x[wi] = -dpsi_dy;
            w->u_bg_y[wi] =  dpsi_dx;
            float spd = sqrtf(dpsi_dx * dpsi_dx + dpsi_dy * dpsi_dy);
            if (spd > max_u) max_u = spd;
        }
    }
    if (max_u > 1e-9f && w->p.u0_gyre > 0.0f) {
        float sc = w->p.u0_gyre / max_u;
        for (int i = 0; i < wtot; i++) {
            w->u_bg_x[i] *= sc;
            w->u_bg_y[i] *= sc;
        }
    }
    free(psi);

    // Initialize wisp orbit lattice (deterministic from seed)
    int nw = w->p.n_wisps;
    if (nw < 1) nw = 16;
    if (nw > CFL_MAX_WISPS) nw = CFL_MAX_WISPS;
    w->n_wisps = nw;
    int side = (int)roundf(sqrtf((float)nw));
    if (side < 1) side = 1;
    float spacing = (float)N / (float)side;
    uint32_t wrng = w->p.seed ^ 0xA5A5F00Du;
    for (int m = 0; m < nw; m++) {
        int gx = m % side, gy = m / side;
        w->wisp_x0[m] = ((float)gx + 0.5f) * spacing;
        w->wisp_y0[m] = ((float)gy + 0.5f) * spacing;
        w->wisp_phi[m] = 6.2831853f * cfl_rand01(&wrng);
        w->wisp_psi[m] = 6.2831853f * cfl_rand01(&wrng);
        // Nursery cradles: 3/36 on 256x256, 6/144 on 512x512 (evenly spaced across torus)
        int c_step = (nw >= 100) ? 24 : ((nw >= 30) ? 12 : (nw / 2 > 0 ? nw / 2 : 1));
        w->wisp_cradle[m] = (m % c_step == 0);
    }
}

CflWorld *cfl_create(const CflParams *params) {
    CflWorld *w = calloc(1, sizeof(CflWorld));
    w->p = *params;
    if (w->p.max_orgs <= 0) w->p.max_orgs = (256 < CFL_MAX_ORGS) ? 256 : CFL_MAX_ORGS;
    if (w->p.max_orgs > CFL_MAX_ORGS) w->p.max_orgs = CFL_MAX_ORGS;
    if (w->p.n_threads < 1) w->p.n_threads = 1;
    if (w->p.n_threads > 3) w->p.n_threads = 3;

    int N = w->p.N, wtot = N * N;
    int T = CFL_TILE_SIZE, ttot = T * T;
    w->rng = w->p.seed ? w->p.seed : 19001u;
    w->next_id = 1;

    w->fft_world = vDSP_create_fftsetup(w->p.log2N, FFT_RADIX2);
    w->fft_tile  = vDSP_create_fftsetup(CFL_TILE_LOG2, FFT_RADIX2);

    w->F0 = alloc_f32(wtot); w->F1 = alloc_f32(wtot); w->Fdet = alloc_f32(wtot);
    w->F0_next = alloc_f32(wtot); w->F1_next = alloc_f32(wtot); w->Fdet_next = alloc_f32(wtot);
    w->F0_eff = alloc_f32(wtot); w->F1_eff = alloc_f32(wtot); w->Fdet_eff = alloc_f32(wtot);
    w->B = alloc_f32(wtot);
    w->B_wall_gx = alloc_f32(wtot); w->B_wall_gy = alloc_f32(wtot);
    w->T = alloc_f32(wtot); w->T_next = alloc_f32(wtot);
    w->T_k0 = alloc_f32(wtot); w->T_k0_next = alloc_f32(wtot);
    w->T_k1 = alloc_f32(wtot); w->T_k1_next = alloc_f32(wtot);

    w->w_gyre = alloc_f32(wtot); w->w_shallows = alloc_f32(wtot); w->w_trench = alloc_f32(wtot);
    w->u_bg_x = alloc_f32(wtot); w->u_bg_y = alloc_f32(wtot);

    w->Mw = alloc_f32(wtot); w->Mw_sh = alloc_f32(wtot); w->Mw_nonkin_tmp = alloc_f32(wtot);
    for (int k = 0; k < 3; k++) {
        w->F_demand[k] = alloc_f32(wtot);
        w->F_scale[k]  = alloc_f32(wtot);
    }

    w->Kc_world_re = alloc_f32(wtot); w->Kc_world_im = alloc_f32(wtot);
    w->wtmp_re = alloc_f32(wtot); w->wtmp_im = alloc_f32(wtot);
    w->Kpol_tile_re = alloc_f32(ttot); w->Kpol_tile_im = alloc_f32(ttot);

    // Default initial F0: lean + pre-bloomed wisps when enable_wisps is ON, else uniform 0.55
    for (int i = 0; i < wtot; i++) w->F0[i] = w->p.enable_wisps ? 0.10f : 0.55f;

    float csig = w->p.food_circ_radius > 0.5f ? w->p.food_circ_radius : 6.0f;
    build_gaussian_fft(w->fft_world, N, w->p.log2N, csig, 0.0f, w->Kc_world_re, w->Kc_world_im);
    // Broad Gaussian polarity kernel K_pol (sigma = 10*hs px, support r <= 24*hs px)
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    build_gaussian_fft(w->fft_tile, T, CFL_TILE_LOG2, 10.0f * hs, 24.0f * hs, w->Kpol_tile_re, w->Kpol_tile_im);

    init_biomes_and_wisps(w);

    // Pre-bloom active wisps at t=0 so patchy gradient exists immediately on step 1!
    if (w->p.enable_wisps) {
        float inv2sw2 = 1.0f / (2.0f * w->p.wisp_sigma * w->p.wisp_sigma);
        float Nf = (float)N;
        for (int m = 0; m < w->n_wisps; m++) {
            float amp = w->wisp_cradle[m] ? 0.45f : ((sinf(w->wisp_phi[m]) >= 0.30f) ? 0.65f : 0.0f);
            if (amp <= 0.0f) continue;
            float cx = wrap_pos(w->wisp_x0[m] + w->p.wisp_orbit_r * cosf(w->wisp_psi[m]), Nf);
            float cy = wrap_pos(w->wisp_y0[m] + w->p.wisp_orbit_r * sinf(w->wisp_psi[m]), Nf);
            for (int y = 0; y < N; y++) {
                float dy = torus_delta((float)y, cy, Nf);
                if (fabsf(dy) > 3.0f * w->p.wisp_sigma) continue;
                for (int x = 0; x < N; x++) {
                    float dx = torus_delta((float)x, cx, Nf);
                    float r2 = dx * dx + dy * dy;
                    if (r2 < 9.0f * w->p.wisp_sigma * w->p.wisp_sigma) {
                        w->F0[y * N + x] = clampf(w->F0[y * N + x] + amp * expf(-r2 * inv2sw2), 0.0f, w->p.F_max);
                    }
                }
            }
        }
    }

    w->max_orgs = w->p.max_orgs;
    w->orgs = calloc((size_t)w->max_orgs, sizeof(CflOrg));

    w->n_scratch = w->p.n_threads;
    for (int s = 0; s < w->n_scratch; s++) alloc_scratch(&w->scratch[s]);
    w->debris_labels = calloc((size_t)ttot, sizeof(int));
    w->debris_queue  = calloc((size_t)ttot, sizeof(int));

    cfl_reset_ledger(w);
    return w;
}

static void free_org_buffers(CflOrg *org) {
    for (int c = 0; c < CFL_MAX_CH; c++) {
        free(org->A[c]); org->A[c] = NULL;
        free(org->K_self_re[c]); org->K_self_re[c] = NULL;
        free(org->K_self_im[c]); org->K_self_im[c] = NULL;
        free(org->K_from_core_re[c]); org->K_from_core_re[c] = NULL;
        free(org->K_from_core_im[c]); org->K_from_core_im[c] = NULL;
        free(org->K_to_core_re[c]); org->K_to_core_re[c] = NULL;
        free(org->K_to_core_im[c]); org->K_to_core_im[c] = NULL;
    }
    free(org->o_eff_pre); org->o_eff_pre = NULL;
    org->has_o_eff_pre = false;
    free(org->col_pre); org->col_pre = NULL;
    org->has_col_pre = false;
}

void cfl_destroy(CflWorld *w) {
    if (!w) return;
    if (w->fft_world) vDSP_destroy_fftsetup(w->fft_world);
    if (w->fft_tile)  vDSP_destroy_fftsetup(w->fft_tile);
    free(w->F0); free(w->F1); free(w->Fdet);
    free(w->F0_next); free(w->F1_next); free(w->Fdet_next);
    free(w->F0_eff); free(w->F1_eff); free(w->Fdet_eff);
    free(w->B); free(w->B_wall_gx); free(w->B_wall_gy);
    free(w->T); free(w->T_next);
    free(w->T_k0); free(w->T_k0_next);
    free(w->T_k1); free(w->T_k1_next);
    free(w->w_gyre); free(w->w_shallows); free(w->w_trench);
    free(w->u_bg_x); free(w->u_bg_y);
    free(w->Mw); free(w->Mw_sh); free(w->Mw_nonkin_tmp);
    for (int k = 0; k < 3; k++) { free(w->F_demand[k]); free(w->F_scale[k]); }
    free(w->Kc_world_re); free(w->Kc_world_im);
    free(w->wtmp_re); free(w->wtmp_im);
    free(w->Kpol_tile_re); free(w->Kpol_tile_im);
    for (int i = 0; i < w->max_orgs; i++) free_org_buffers(&w->orgs[i]);
    free(w->orgs);
    for (int s = 0; s < w->n_scratch; s++) free_scratch(&w->scratch[s]);
    free(w->debris_labels);
    free(w->debris_queue);
    free(w);
}

// =========================================================================
// Diagnostics & Conservation Ledger
// =========================================================================
double cfl_org_ch_mass(const CflOrg *org, int c) {
    if (!org || !org->alive || c < 0 || c >= org->genome.n_ch || !org->A[c]) return 0.0;
    int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    double s = 0.0;
    const float *a = org->A[c];
    for (int i = 0; i < ttot; i++) s += (double)a[i];
    return s;
}

double cfl_org_mass(const CflOrg *org) {
    if (!org || !org->alive) return 0.0;
    double s = 0.0;
    for (int c = 0; c < org->genome.n_ch; c++) s += cfl_org_ch_mass(org, c);
    return s;
}

double cfl_total_biomass(const CflWorld *w) {
    double s = 0.0;
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive) s += cfl_org_mass(&w->orgs[i]);
    }
    return s;
}

double cfl_total_energy(const CflWorld *w) {
    int wtot = w->p.N * w->p.N;
    double e_bio = CFL_G_A * cfl_total_biomass(w);
    double sf0 = 0.0, sf1 = 0.0, sfd = 0.0, sb = 0.0, stox = 0.0;
    for (int i = 0; i < wtot; i++) {
        sf0  += (double)w->F0[i];
        sf1  += (double)w->F1[i];
        sfd  += (double)w->Fdet[i];
        sb   += (double)w->B[i];
        stox += (double)w->T[i];
    }
    return e_bio + CFL_G_F0 * sf0 + CFL_G_F1 * sf1 + CFL_G_FDET * sfd + CFL_G_B * sb + CFL_G_TOX * stox;
}

void cfl_reset_ledger(CflWorld *w) {
    memset(&w->ledger, 0, sizeof(w->ledger));
    w->ledger.E0 = cfl_total_energy(w);
}

double cfl_ledger_current(const CflWorld *w) {
    return cfl_total_energy(w) + w->ledger.H + w->ledger.S - w->ledger.I;
}

double cfl_ledger_rel_err(const CflWorld *w) {
    double cur = cfl_ledger_current(w);
    double denom = w->ledger.E0 + w->ledger.I;
    if (denom < 1e-9) denom = 1.0;
    return fabs(cur - w->ledger.E0) / denom;
}

int cfl_alive_count(const CflWorld *w) {
    int cnt = 0;
    for (int i = 0; i < w->max_orgs; i++) if (w->orgs[i].alive) cnt++;
    return cnt;
}

// =========================================================================
// Organism Kernel Rebuild, Spawning, Seeding & Circular-COM Recentering
// =========================================================================
static void rebuild_org_kernels_at(CflWorld *w, CflOrg *org, bool oriented, float ang) {
    int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float R = clampf(org->genome.R, 7.0f, 15.0f) * hs;
    float hx = oriented ? cosf(ang) : 1.0f;
    float hy = oriented ? sinf(ang) : 0.0f;
    for (int c = 0; c < org->genome.n_ch; c++) {
        const CflOrganSpec *os = &org->genome.organs[c];
        float a1 = oriented ? clampf(os->asym_a1, -0.75f, 0.75f) : 0.0f;
        float a2 = oriented ? clampf(os->asym_a2, -0.75f, 0.75f) : 0.0f;
        if (!org->K_self_re[c]) org->K_self_re[c] = alloc_f32(ttot);
        if (!org->K_self_im[c]) org->K_self_im[c] = alloc_f32(ttot);
        build_kernel_fft_tile_oriented(w->fft_tile, &os->k_self, R, a1, a2, hx, hy,
                                       org->K_self_re[c], org->K_self_im[c]);
        if (c >= 1) {
            if (!org->K_from_core_re[c]) org->K_from_core_re[c] = alloc_f32(ttot);
            if (!org->K_from_core_im[c]) org->K_from_core_im[c] = alloc_f32(ttot);
            build_kernel_fft_tile_oriented(w->fft_tile, &os->k_from_core, R, a1, a2, hx, hy,
                                           org->K_from_core_re[c], org->K_from_core_im[c]);
            if (os->type == ORG_PROPULSOR) {
                if (!org->K_to_core_re[c]) org->K_to_core_re[c] = alloc_f32(ttot);
                if (!org->K_to_core_im[c]) org->K_to_core_im[c] = alloc_f32(ttot);
                build_kernel_fft_tile_oriented(w->fft_tile, &os->k_to_core, R, a1, a2, hx, hy,
                                               org->K_to_core_re[c], org->K_to_core_im[c]);
            }
        }
    }
    org->kernels_dirty = false;
    org->has_oriented_kernels = oriented;
    org->last_kernel_heading_ang = oriented ? ang : 0.0f;
}

void cfl_rebuild_org_kernels(CflWorld *w, CflOrg *org) {
    // Strictly gate ALL asym_a1 / asym_a2 orientation on expressed ORG_PROPULSOR (m_prp > 1e-6), NEVER EyeSpot!
    bool has_prop_mass = false;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (org->organ_expressed[c] && org->genome.organs[c].type == ORG_PROPULSOR &&
            cfl_org_ch_mass(org, c) > 1e-6) {
            has_prop_mass = true;
            break;
        }
    }
    bool oriented = (has_prop_mass && org->has_heading && cfl_org_ch_mass(org, 0) > 1e-6);
    float ang = oriented ? atan2f(org->heading_y, org->heading_x) : 0.0f;
    rebuild_org_kernels_at(w, org, oriented, ang);
}

static void update_org_kinematics(const CflWorld *w, CflOrg *org, bool update_speed) {
    const int T = CFL_TILE_SIZE;
    const float Nf = (float)w->p.N;
    const double two_pi_T = 2.0 * M_PI / (double)T;
    double cos_t[CFL_TILE_SIZE], sin_t[CFL_TILE_SIZE];
    for (int i = 0; i < T; i++) {
        cos_t[i] = cos((double)i * two_pi_T);
        sin_t[i] = sin((double)i * two_pi_T);
    }

    double tot_c_x = 0, tot_s_x = 0, tot_c_y = 0, tot_s_y = 0, m_tot = 0;
    double cor_c_x = 0, cor_s_x = 0, cor_c_y = 0, cor_s_y = 0, m_cor = 0;
    double prp_c_x = 0, prp_s_x = 0, prp_c_y = 0, prp_s_y = 0, m_prp = 0;
    double eye_c_x = 0, eye_s_x = 0, eye_c_y = 0, eye_s_y = 0, m_eye = 0;

    for (int c = 0; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c] || !org->A[c]) continue;
        CflOrganType tp = org->genome.organs[c].type;
        const float *ac = org->A[c];
        for (int y = 0; y < T; y++) {
            const float *row = ac + y * T;
            double rm = 0.0, rcx = 0.0, rsx = 0.0;
            for (int x = 0; x < T; x++) {
                double m = (double)row[x];
                if (m <= 0.0) continue;
                rm += m; rcx += m * cos_t[x]; rsx += m * sin_t[x];
            }
            if (rm <= 0.0) continue;
            double cy = rm * cos_t[y], sy = rm * sin_t[y];
            m_tot += rm; tot_c_x += rcx; tot_s_x += rsx; tot_c_y += cy; tot_s_y += sy;
            if (tp == ORG_CORE) {
                m_cor += rm; cor_c_x += rcx; cor_s_x += rsx; cor_c_y += cy; cor_s_y += sy;
            } else if (tp == ORG_PROPULSOR) {
                m_prp += rm; prp_c_x += rcx; prp_s_x += rsx; prp_c_y += cy; prp_s_y += sy;
            } else if (tp == ORG_EYESPOT) {
                m_eye += rm; eye_c_x += rcx; eye_s_x += rsx; eye_c_y += cy; eye_s_y += sy;
            }
        }
    }

    if (m_tot > 1e-9) {
        double ax = atan2(tot_s_x, tot_c_x); if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2(tot_s_y, tot_c_y); if (ay < 0.0) ay += 2.0 * M_PI;
        float tx = (float)(ax / two_pi_T), ty = (float)(ay / two_pi_T);
        float wx = wrap_pos((float)org->ox + tx, Nf);
        float wy = wrap_pos((float)org->oy + ty, Nf);
        if (update_speed && org->has_prev_com) {
            float dx = torus_delta(wx, org->prev_com_wx, Nf);
            float dy = torus_delta(wy, org->prev_com_wy, Nf);
            org->last_speed = sqrtf(dx * dx + dy * dy);
            org->clean_steps++;
        }
        org->prev_com_wx = org->com_wx = wx;
        org->prev_com_wy = org->com_wy = wy;
        org->has_prev_com = true;
    }

    float ctx = (float)(T / 2), cty = (float)(T / 2);
    if (m_cor > 1e-9) {
        double ax = atan2(cor_s_x, cor_c_x); if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2(cor_s_y, cor_c_y); if (ay < 0.0) ay += 2.0 * M_PI;
        ctx = (float)(ax / two_pi_T); cty = (float)(ay / two_pi_T);
    }
    org->core_com_tx = ctx;
    org->core_com_ty = cty;

    float etx = ctx, ety = cty;
    if (m_eye > 1e-6) {
        double ax = atan2(eye_s_x, eye_c_x); if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2(eye_s_y, eye_c_y); if (ay < 0.0) ay += 2.0 * M_PI;
        etx = (float)(ax / two_pi_T); ety = (float)(ay / two_pi_T);
        org->eye_com_wx = wrap_pos((float)org->ox + etx, Nf);
        org->eye_com_wy = wrap_pos((float)org->oy + ety, Nf);
    } else {
        org->eye_com_wx = org->com_wx;
        org->eye_com_wy = org->com_wy;
    }

    // Physical dipole heading & proprioceptive dipole stretch (strict min_dipole = 0.5 px!)
    org->has_heading = false;
    org->heading_x = 0.0f; org->heading_y = 0.0f;
    org->dipole_dist = 0.0f;
    float dmin = w->p.heading_min_dipole;
    if (m_prp > 1e-6 && m_cor > 1e-6) {
        double ax = atan2(prp_s_x, prp_c_x); if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2(prp_s_y, prp_c_y); if (ay < 0.0) ay += 2.0 * M_PI;
        float ptx = (float)(ax / two_pi_T), pty = (float)(ay / two_pi_T);
        float hx = torus_delta(ctx, ptx, (float)T);
        float hy = torus_delta(cty, pty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) {
            org->heading_x = hx / hn;
            org->heading_y = hy / hn;
            org->has_heading = true;
        }
    } else if (m_eye > 1e-6 && m_cor > 1e-6) {
        float hx = torus_delta(etx, ctx, (float)T);
        float hy = torus_delta(ety, cty, (float)T);
        float hn = sqrtf(hx * hx + hy * hy);
        org->dipole_dist = hn;
        if (hn >= dmin) {
            org->heading_x = hx / hn;
            org->heading_y = hy / hn;
            org->has_heading = true;
        }
    }
}

static void recenter_org_with_buf(const CflWorld *w, CflOrg *org, float *tmp) {
    const int T = CFL_TILE_SIZE, maskT = T - 1, maskN = w->p.N - 1;
    const double two_pi_T = 2.0 * M_PI / (double)T;
    double cos_t[CFL_TILE_SIZE], sin_t[CFL_TILE_SIZE];
    for (int i = 0; i < T; i++) {
        cos_t[i] = cos((double)i * two_pi_T);
        sin_t[i] = sin((double)i * two_pi_T);
    }
    double cx_c = 0, cx_s = 0, cy_c = 0, cy_s = 0, mtot = 0;
    for (int y = 0; y < T; y++) {
        double row_m = 0;
        for (int x = 0; x < T; x++) {
            double m = 0;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (org->organ_expressed[c] && org->A[c]) m += (double)org->A[c][y * T + x];
            }
            if (m <= 0.0) continue;
            row_m += m;
            cx_c += m * cos_t[x];
            cx_s += m * sin_t[x];
        }
        mtot += row_m;
        cy_c += row_m * cos_t[y];
        cy_s += row_m * sin_t[y];
    }
    if (mtot <= 1e-12) return;

    double ax = atan2(cx_s, cx_c); if (ax < 0.0) ax += 2.0 * M_PI;
    double ay = atan2(cy_s, cy_c); if (ay < 0.0) ay += 2.0 * M_PI;
    int mx = (int)llround(ax / two_pi_T) & maskT;
    int my = (int)llround(ay / two_pi_T) & maskT;
    int dx = mx - (T / 2);
    if (dx >= T / 2) dx -= T;
    if (dx < -T / 2) dx += T;
    int dy = my - (T / 2);
    if (dy >= T / 2) dy -= T;
    if (dy < -T / 2) dy += T;
    if (dx == 0 && dy == 0) return;

    for (int c = 0; c < org->genome.n_ch; c++) {
        if (!org->A[c]) continue;
        const float *src = org->A[c];
        for (int y = 0; y < T; y++) {
            int sy = (y + dy) & maskT;
            const float *srow = src + sy * T;
            float *drow = tmp + y * T;
            for (int x = 0; x < T; x++) drow[x] = srow[(x + dx) & maskT];
        }
        memcpy(org->A[c], tmp, (size_t)T * T * sizeof(float));
    }
    org->ox = (org->ox + dx) & maskN;
    org->oy = (org->oy + dy) & maskN;
}

void cfl_recenter_org(CflWorld *w, CflOrg *org) {
    recenter_org_with_buf(w, org, w->scratch[0].tmp_re);
}

int cfl_spawn_empty(CflWorld *w, const CflGenome *g, int ox, int oy, int parent_id, int generation) {
    int slot = -1;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) { slot = i; break; }
    }
    if (slot < 0) {
        w->slot_overflows++;
        return -1;
    }
    int maskN = w->p.N - 1;
    int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    CflOrg *org = &w->orgs[slot];
    for (int c = 0; c < CFL_MAX_CH; c++) {
        if (!org->A[c]) org->A[c] = alloc_f32(ttot);
        else memset(org->A[c], 0, (size_t)ttot * sizeof(float));
    }
    org->alive = true;
    org->id = w->next_id++;
    org->parent_id = parent_id;
    org->founder_id = (parent_id == 0) ? org->id : 0;
    org->lineage_tag = 0;
    org->generation = generation;
    org->birth_step = w->step_count;
    org->age = 0;
    org->ox = ox & maskN;
    org->oy = oy & maskN;

    org->genome = *g;
    cfl_sort_organs(&org->genome);
    gate_unexpressed_synapses(&org->genome);
    org->kernels_dirty = true;
    org->has_oriented_kernels = false;
    org->last_kernel_heading_ang = 0.0f;
    org->has_o_eff_pre = false;
    org->has_col_pre = false;

    memset(org->organ_expressed, 0, sizeof(org->organ_expressed));
    memset(org->organ_age, 0, sizeof(org->organ_age));
    org->organ_expressed[0] = true;
    org->embryo_axis_x = 1.0f; org->embryo_axis_y = 0.0f;

    memset(org->nn_state, 0, sizeof(org->nn_state));
    memset(org->nn_in, 0, sizeof(org->nn_in));
    memset(org->nn_out, 0, sizeof(org->nn_out));
    org->pain_accum = 0.0f;
    org->prev_total_mass = 0.0f;

    org->heading_x = 0.0f; org->heading_y = 0.0f; org->dipole_dist = 0.0f; org->has_heading = false;
    org->com_wx = wrap_pos((float)(org->ox + CFL_TILE_SIZE / 2), (float)w->p.N);
    org->com_wy = wrap_pos((float)(org->oy + CFL_TILE_SIZE / 2), (float)w->p.N);
    org->core_com_tx = (float)(CFL_TILE_SIZE / 2);
    org->core_com_ty = (float)(CFL_TILE_SIZE / 2);
    org->eye_com_wx = org->com_wx; org->eye_com_wy = org->com_wy;
    org->has_prev_com = false;
    org->last_speed = 0.0f;
    org->last_swim_fwd = 0.0f;
    org->last_aspect = 1.0f;
    org->last_asym = 0.0f;
    org->clean_steps = 0;
    org->last_mass = 0.0f;
    org->peak_mass = 0.0f;
    org->starve_steps = 0;
    org->bud_cooldown = 0;
    org->detach_steps = 0;
    org->tent_touch = 0.0f;
    org->grapple_dx = 0.0f;
    org->grapple_dy = 0.0f;
    org->anchor_damp = 1.0f;
    org->dH_org = 0.0;
    org->dS_org = 0.0;
    org->dRoundoff_org = 0.0;

    cfl_rebuild_org_kernels(w, org);
    return slot;
}

static void paint_gaussian_blob(float *field, float cx, float cy, float sig, float total_mass) {
    const int T = CFL_TILE_SIZE, maskT = T - 1;
    int rad = (int)ceilf(sig * 3.0f);
    float inv2s2 = 1.0f / (2.0f * sig * sig);
    double sum = 0.0;
    int icx = (int)roundf(cx), icy = (int)roundf(cy);
    for (int dy = -rad; dy <= rad; dy++) {
        for (int dx = -rad; dx <= rad; dx++) {
            float fx = (float)(icx + dx) - cx;
            float fy = (float)(icy + dy) - cy;
            sum += (double)expf(-(fx * fx + fy * fy) * inv2s2);
        }
    }
    if (sum <= 1e-12) return;
    float scale = (float)((double)total_mass / sum);
    for (int dy = -rad; dy <= rad; dy++) {
        int ty = (icy + dy) & maskT;
        for (int dx = -rad; dx <= rad; dx++) {
            int tx = (icx + dx) & maskT;
            float fx = (float)(icx + dx) - cx;
            float fy = (float)(icy + dy) - cy;
            field[ty * T + tx] += scale * expf(-(fx * fx + fy * fy) * inv2s2);
        }
    }
}

int cfl_seed_zygote(CflWorld *w, const CflGenome *g, float wx, float wy, float mass, float axis_angle) {
    int T = CFL_TILE_SIZE, half = T / 2, maskN = w->p.N - 1;
    int ox = ((int)roundf(wx) - half) & maskN;
    int oy = ((int)roundf(wy) - half) & maskN;
    int slot = cfl_spawn_empty(w, g, ox, oy, 0, 0);
    if (slot < 0) return -1;
    CflOrg *org = &w->orgs[slot];
    org->embryo_axis_x = cosf(axis_angle);
    org->embryo_axis_y = sinf(axis_angle);
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    paint_gaussian_blob(org->A[0], (float)half, (float)half, 3.2f * hs, mass);
    cfl_recenter_org(w, org);
    update_org_kinematics(w, org, false);
    float m = (float)cfl_org_mass(org);
    org->last_mass = m;
    org->peak_mass = m;
    org->prev_total_mass = m;
    return slot;
}

static void compute_target_fractions(const CflGenome *g, float fracs[CFL_MAX_CH]) {
    // Cap total ORG_GLAND share <= 0.45 (prevents redundant multi-gland grazing bloat!)
    // and total non-Core organs <= 0.72 (preserving >= 28% Core).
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

int cfl_seed_adult(CflWorld *w, const CflGenome *g, float wx, float wy, float angle, float total_mass) {
    int T = CFL_TILE_SIZE, half = T / 2, maskN = w->p.N - 1;
    int ox = ((int)roundf(wx) - half) & maskN;
    int oy = ((int)roundf(wy) - half) & maskN;
    int slot = cfl_spawn_empty(w, g, ox, oy, 0, 0);
    if (slot < 0) return -1;
    CflOrg *org = &w->orgs[slot];
    float hx = cosf(angle), hy = sinf(angle);
    org->embryo_axis_x = hx;
    org->embryo_axis_y = hy;

    float fracs[CFL_MAX_CH];
    compute_target_fractions(&org->genome, fracs);
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float R = org->genome.R * hs;

    // Seed Core slightly forward if Propulsor exists (matching Medusa dipole geometry!)
    bool has_prop = genome_has_organ_type(&org->genome, ORG_PROPULSOR);
    float core_off = has_prop ? (0.28f * R) : 0.0f;
    paint_gaussian_blob(org->A[0], (float)half + core_off * hx, (float)half + core_off * hy,
                        0.30f * R, total_mass * fracs[0]);
    for (int c = 1; c < org->genome.n_ch; c++) {
        org->organ_expressed[c] = true;
        org->organ_age[c] = w->p.T_diff; // Already differentiated
        const CflOrganSpec *os = &org->genome.organs[c];
        float a = angle + os->init_angle;
        float dist = (os->type == ORG_PROPULSOR) ? (0.28f * R) : (os->init_radius * 0.55f * R);
        float sig = (os->type == ORG_PROPULSOR) ? (0.30f * R) :
                    (os->type == ORG_EYESPOT)   ? (0.22f * R) : (0.28f * R);
        paint_gaussian_blob(org->A[c], (float)half + dist * cosf(a), (float)half + dist * sinf(a),
                            sig, total_mass * fracs[c]);
    }
    cfl_recenter_org(w, org);
    update_org_kinematics(w, org, false);
    float m = (float)cfl_org_mass(org);
    org->last_mass = m;
    org->peak_mass = m;
    org->prev_total_mass = m;
    return slot;
}

// =========================================================================
// World Mass Scatter & Reef Wall Gradient
// =========================================================================
static void scatter_world_mass(CflWorld *w) {
    int N = w->p.N, wtot = N * N, maskN = N - 1, T = CFL_TILE_SIZE;
    memset(w->Mw, 0, (size_t)wtot * sizeof(float));
    memset(w->Mw_sh, 0, (size_t)wtot * sizeof(float));
    // Strict ascending slot order for determinism!
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *org = &w->orgs[i];
        if (!org->alive) continue;
        int ox = org->ox, oy = org->oy;
        for (int c = 0; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c] || !org->A[c]) continue;
            bool is_sh = (org->genome.organs[c].type == ORG_SHELL);
            const float *ac = org->A[c];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                float *mrow = w->Mw + wy * N;
                float *srow = w->Mw_sh + wy * N;
                const float *arow = ac + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float v = arow[tx];
                    if (v > 0.0f) {
                        int wx = (ox + tx) & maskN;
                        mrow[wx] += v;
                        if (is_sh) srow[wx] += v;
                    }
                }
            }
        }
    }
}

static void update_reef_wall_grad(CflWorld *w) {
    int N = w->p.N, wtot = N * N;
    if (!w->p.enable_reef) {
        memset(w->B_wall_gx, 0, (size_t)wtot * sizeof(float));
        memset(w->B_wall_gy, 0, (size_t)wtot * sizeof(float));
        return;
    }
    float th = w->p.B_wall_thresh;
    for (int i = 0; i < wtot; i++) {
        float ex = w->B[i] - th;
        w->Mw_nonkin_tmp[i] = ex > 0.0f ? ex : 0.0f;
    }
    compute_sobel_grad(w->Mw_nonkin_tmp, w->B_wall_gx, w->B_wall_gy, N);
}

// =========================================================================
// CTRNN Sensory Readout & Leaky Integration (Per-Organism, Thread-Safe Read)
// =========================================================================
static void org_step_ctrnn(const CflWorld *w, CflOrg *org) {
    int N = w->p.N, maskN = N - 1;
    float Nf = (float)N;
    float M_tot = (float)cfl_org_mass(org);
    float dM = M_tot - org->prev_total_mass;
    org->prev_total_mass = M_tot;

    // Locate Core world coordinate
    float cwx = wrap_pos((float)org->ox + org->core_com_tx, Nf);
    float cwy = wrap_pos((float)org->oy + org->core_com_ty, Nf);
    int icx = ((int)roundf(cwx)) & maskN;
    int icy = ((int)roundf(cwy)) & maskN;
    int cwi = icy * N + icx;

    // Mean overlap over organism pixels
    double ov_sum = 0.0, m_sum = 0.0;
    const int T = CFL_TILE_SIZE;
    for (int ty = 0; ty < T; ty++) {
        int wy = (org->oy + ty) & maskN;
        const float *mwrow = w->Mw + wy * N;
        for (int tx = 0; tx < T; tx++) {
            float m_own = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (org->organ_expressed[c]) m_own += org->A[c][ty * T + tx];
            }
            if (m_own <= 1e-5f) continue;
            float oi = mwrow[(org->ox + tx) & maskN] - m_own;
            if (oi > 0.0f) ov_sum += (double)(oi * m_own);
            m_sum += (double)m_own;
        }
    }
    float mean_ov = (m_sum > 1e-6) ? (float)(ov_sum / m_sum) : 0.0f;

    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float hs2 = hs * hs;
    float in[CFL_N_IN];
    memset(in, 0, sizeof(in));
    float mbud = (org->genome.bud_mass_thresh > 1.0f ? org->genome.bud_mass_thresh : 90.0f) * hs2;
    in[0] = tanhf((M_tot - mbud) / mbud);
    in[1] = tanhf(20.0f * dM / (M_tot + 1.0f));
    in[2] = tanhf(3.0f * mean_ov);
    in[3] = tanhf(15.0f * org->pain_accum / (M_tot + 1.0f));
    in[4] = w->p.enable_reef ? clampf(w->B[cwi], 0.0f, 1.0f) : 0.0f;
    float u0 = w->p.u0_gyre > 1e-4f ? w->p.u0_gyre : 0.18f;
    in[5] = w->p.enable_biomes ? clampf(sqrtf(w->u_bg_x[cwi]*w->u_bg_x[cwi] + w->u_bg_y[cwi]*w->u_bg_y[cwi]) / u0, 0.0f, 1.5f) : 0.0f;

    // Preferred food field (Core defaults to F0; if Gland specializes in F1/Fdet, read that)
    const float *Fpref = w->F0;
    float g_eff[CFL_N_GLAND_RX];
    cfl_org_gland_efficiency(org, w->p.alpha_alloc, g_eff);
    float s_f0 = 0.35f + g_eff[RX_F0_TO_F1] + g_eff[RX_F0_TO_FDET];
    float s_f1 = g_eff[RX_F1_TO_FDET];
    float s_fd = g_eff[RX_FDET_TO_H];
    if (w->p.enable_cascade && s_f1 > s_f0 && s_f1 >= s_fd) Fpref = w->F1;
    else if (s_fd > s_f0 && s_fd > s_f1) Fpref = w->Fdet;

    // Strictly scalar local food right under body (NO free spatial gradient -> forces temporal memory in H or EyeSpot!)
    in[6] = clampf(Fpref[cwi], 0.0f, 1.0f);
    // Internal proprioception routed into recurrent hidden layer H (analogous to hinge-bend feedback!)
    in[7] = tanhf(5.0f * org->last_speed);
    in[8] = org->has_heading ? tanhf(2.0f * (org->dipole_dist / (0.55f * org->genome.R * hs + 1e-4f) - 1.0f)) : 0.0f;
    in[14] = (w->p.enable_food && w->p.enable_cascade) ? clampf(w->F1[cwi], 0.0f, 1.0f) : 0.0f;
    in[15] = w->p.enable_food ? clampf(w->Fdet[cwi], 0.0f, 1.0f) : 0.0f;
    // Local non-kin toxin concentration (100% kin-immune via winner-take-all T_k0/T_k1!)
    if (w->p.enable_toxin && w->T[cwi] > 1e-5f) {
        float dk0 = w->T_k0[cwi] - org->genome.kin_tag[0];
        float dk1 = w->T_k1[cwi] - org->genome.kin_tag[1];
        float dkin2 = w->p.delta_kin * w->p.delta_kin;
        in[16] = (dk0 * dk0 + dk1 * dk1 > dkin2) ? tanhf(4.0f * w->T[cwi]) : 0.0f;
    }
    // 1-DOF tactile tentacle contact sensor in[18] (strictly gated on expressed ORG_TENTACLE)
    if (w->p.enable_tentacle && org->tent_touch > 1e-6f) {
        bool has_tent = false;
        for (int c = 1; c < org->genome.n_ch; c++) {
            if (org->organ_expressed[c] && org->genome.organs[c].type == ORG_TENTACLE) { has_tent = true; break; }
        }
        if (has_tent) in[18] = clampf(org->tent_touch, 0.0f, 1.0f);
    }

    // Directional EyeSpot optics (strictly gated on expressed ORG_EYESPOT + defined heading!)
    double m_eye = 0.0;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (org->organ_expressed[c] && org->genome.organs[c].type == ORG_EYESPOT) {
            m_eye += cfl_org_ch_mass(org, c);
        }
    }
    if (m_eye > 0.5 * (double)hs2 && org->has_heading) {
        int eix = ((int)roundf(org->eye_com_wx)) & maskN;
        int eiy = ((int)roundf(org->eye_com_wy)) & maskN;
        int ewi = eiy * N + eix;
        float biome_opt = w->p.enable_biomes ? (1.0f - 0.65f * w->w_trench[ewi]) : 1.0f;
        float b_ex = w->p.enable_reef ? fmaxf(0.0f, w->B[ewi] - w->p.B_wall_thresh) : 0.0f;
        float reef_occ  = 1.0f / (1.0f + 3.0f * b_ex);
        float ink_occ   = w->p.enable_toxin ? (1.0f / (1.0f + 4.0f * w->T[ewi])) : 1.0f;
        float R_eye = w->p.eye_R_max * ((float)m_eye / ((float)m_eye + 2.5f * hs2)) * biome_opt * reef_occ * ink_occ;

        float base_ang = atan2f(org->heading_y, org->heading_x);
        const float cone_ang[3] = { -0.26f, 0.0f, +0.26f }; // Tight +/-15 deg visual fan (eliminates 24-px blind gaps!)
        float bio_c[3] = {0, 0, 0}, food_c[3] = {0, 0, 0}, reef_center = 0.0f, tox_center = 0.0f;
        const int n_steps = 4;
        for (int k = 0; k < 3; k++) {
            float ca = cosf(base_ang + cone_ang[k]), sa = sinf(base_ang + cone_ang[k]);
            float wsum = 0.0f;
            float wall_occ = 1.0f;
            for (int s = 1; s <= n_steps; s++) {
                float dist = 5.0f + (R_eye - 5.0f) * ((float)s / (float)n_steps);
                if (dist < 5.0f) dist = 5.0f;
                int sx = ((int)roundf(org->eye_com_wx + dist * ca)) & maskN;
                int sy = ((int)roundf(org->eye_com_wy + dist * sa)) & maskN;
                int swi = sy * N + sx;
                float wt = 1.0f / (float)s;
                if (w->p.enable_reef && w->B[swi] > w->p.B_wall_thresh) {
                    wall_occ *= 1.0f / (1.0f + 2.5f * (w->B[swi] - w->p.B_wall_thresh));
                }
                if (w->p.enable_toxin && w->T[swi] > 1e-4f) {
                    wall_occ *= 1.0f / (1.0f + 3.0f * w->T[swi]);
                }
                // Subtract own mass if sample falls inside own tile
                int ltx = (sx - org->ox) & maskN, lty = (sy - org->oy) & maskN;
                float own_here = 0.0f;
                if (ltx < T && lty < T) {
                    int ti = lty * T + ltx;
                    for (int c = 0; c < org->genome.n_ch; c++) {
                        if (org->organ_expressed[c]) own_here += org->A[c][ti];
                    }
                }
                float non_self = w->Mw[swi] - own_here;
                if (non_self < 0.0f) non_self = 0.0f;
                bio_c[k]  += wt * wall_occ * non_self;
                food_c[k] += wt * wall_occ * Fpref[swi];
                if (k == 1 && w->p.enable_reef) reef_center += wt * w->B[swi];
                if (k == 1 && w->p.enable_toxin) tox_center += wt * w->T[swi];
                wsum += wt;
            }
            if (wsum > 0.0f) {
                bio_c[k] /= wsum; food_c[k] /= wsum;
                if (k == 1) { reef_center /= wsum; tox_center /= wsum; }
            }
        }
        in[9]  = tanhf(6.0f * (bio_c[0] - bio_c[2])); // Opponent-stereo left-vs-right biomass gradient
        in[10] = tanhf(4.0f * bio_c[1]);               // Direct forward target/threat proximity
        in[11] = tanhf(2.0f * (bio_c[0] + bio_c[2])); // Peripheral flank density (full invertible 3-ch basis!)
        in[12] = tanhf(12.0f * (food_c[0] - food_c[2]));
        in[13] = tanhf(2.0f * reef_center);
        in[17] = tanhf(4.0f * tox_center);             // Forward ink/toxin cloud visibility
    }

    memcpy(org->nn_in, in, sizeof(in));

    if (w->p.force_ctrnn_override) {
        memcpy(org->nn_out, w->p.forced_nn_out, sizeof(org->nn_out));
        return;
    }

    // Continuous-time leaky integration with live ORG_GANGLION physical mass gain
    double m_gang = 0.0, gang_frac_sum = 0.0;
    float fracs[CFL_MAX_CH];
    compute_target_fractions(&org->genome, fracs);
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (org->genome.organs[c].type == ORG_GANGLION) {
            gang_frac_sum += (double)fracs[c];
            if (org->organ_expressed[c]) m_gang += cfl_org_ch_mass(org, c);
        }
    }
    double M_target = fmax((double)w->p.ganglion_m_target * (double)hs2, 0.85 * gang_frac_sum * (double)M_tot);
    float gang_gain = (gang_frac_sum > 1e-6 && M_target > 1e-6) ? clampf((float)(m_gang / M_target), 0.0f, 1.0f) : 0.0f;

    const CflCtrnnGenome *br = &org->genome.brain;
    int H = br->n_hidden;
    float act[CFL_MAX_H];
    for (int h = 0; h < H; h++) {
        act[h] = (h < CFL_BASE_H) ? tanhf(org->nn_state[h]) : (gang_gain * tanhf(org->nn_state[h]));
    }

    float dt = w->p.dt;
    for (int h = 0; h < H; h++) {
        float drive = br->bias_h[h];
        for (int j = 0; j < CFL_N_IN; j++) drive += br->W_in[h][j] * in[j];
        for (int k = 0; k < H; k++)        drive += br->W_rec[h][k] * act[k];
        float tau_eff = (br->tau[h] >= dt) ? br->tau[h] : dt;
        float inv_tau = 1.0f / tau_eff;
        org->nn_state[h] = clampf(org->nn_state[h] + dt * inv_tau * (-org->nn_state[h] + drive), -10.0f, 10.0f);
    }
    for (int h = 0; h < H; h++) {
        act[h] = (h < CFL_BASE_H) ? tanhf(org->nn_state[h]) : (gang_gain * tanhf(org->nn_state[h]));
    }

    for (int m = 0; m < CFL_N_OUT; m++) {
        float z = br->bias_out[m];
        for (int h = 0; h < H; h++) z += br->W_out[m][h] * act[h];
        // v1.6: zero W_dir bypass — all sensorimotor control flows through recurrent hidden layer H!
        org->nn_out[m] = tanhf(z);
    }

    // Clamp CTRNN upkeep <= 0.25 * M_core, routed 100% to Heat H!
    // Baseline H <= CFL_BASE_H (2) pays zero neuron overhead; extra expansion H > 2 pays mu_H!
    int extra_H = (H > CFL_BASE_H) ? (H - CFL_BASE_H) : 0;
    int n_syn = 0;
    for (int h = 0; h < H; h++) {
        for (int j = 0; j < CFL_N_IN; j++) if (fabsf(br->W_in[h][j]) > 0.02f) n_syn++;
        for (int m = 0; m < CFL_N_OUT; m++) if (fabsf(br->W_out[m][h]) > 0.02f) n_syn++;
        for (int k = 0; k < H; k++) if (fabsf(br->W_rec[h][k]) > 0.02f) n_syn++;
    }
    if (extra_H > 0 || n_syn > 0) {
        double m_core = cfl_org_ch_mass(org, 0);
        if (m_core > 1e-6) {
            // Tiered neural upkeep: light for 1st ganglion (H=3), quadratic O(H^2) barrier for H >= 5!
            double h_rate = 0.0;
            if (extra_H == 1)      h_rate = 0.00025;
            else if (extra_H == 2) h_rate = 0.0010;
            else if (extra_H > 2)  h_rate = 0.0010 + 0.0040 * (double)(extra_H - 2) * (double)(extra_H - 2);
            double h_scale = (double)w->p.mu_H / 0.008;
            double req = (h_rate * h_scale + (double)w->p.mu_syn * (double)n_syn) * (double)dt;
            double max_pay = 0.25 * m_core;
            if (req > max_pay) req = max_pay;
            float keep = (float)((m_core - req) / m_core);
            int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
            double removed = 0.0;
            float *a0 = org->A[0];
            for (int i = 0; i < ttot; i++) {
                float old = a0[i];
                if (old > 0.0f) {
                    float nv = old * keep;
                    a0[i] = nv;
                    removed += (double)(old - nv);
                }
            }
            org->dH_org += CFL_G_A * removed;
        }
    }
}

// =========================================================================
// Precompute Kin/Predator-Aware External Steric Overlap (Thread-Safe Read-Only!)
// =========================================================================
static void org_compute_steric_pre(const CflWorld *w, CflOrg *org) {
    const int T = CFL_TILE_SIZE, ttot = T * T, maskT = T - 1;
    const int N = w->p.N, maskN = N - 1;
    const float dkin2 = w->p.delta_kin * w->p.delta_kin;
    int ox = org->ox, oy = org->oy;

    int nbrs[CFL_MAX_ORGS], n_nbrs = 0;
    bool nbr_is_kin[CFL_MAX_ORGS];
    bool nbr_is_biting[CFL_MAX_ORGS];
    for (int j = 0; j < w->max_orgs; j++) {
        const CflOrg *nb = &w->orgs[j];
        if (nb == org || !nb->alive) continue;
        int dxo = (nb->ox - ox) & maskN;
        int dyo = (nb->oy - oy) & maskN;
        if ((dxo >= T && dxo <= N - T) || (dyo >= T && dyo <= N - T)) continue;
        float dk0 = nb->genome.kin_tag[0] - org->genome.kin_tag[0];
        float dk1 = nb->genome.kin_tag[1] - org->genome.kin_tag[1];
        bool is_kin = (dk0 * dk0 + dk1 * dk1 <= dkin2);
        bool is_biting = false;
        if (!is_kin) {
            float u_b = clampf(0.50f + 0.50f * nb->nn_out[2], 0.0f, 1.0f);
            if (u_b > 0.10f) {
                float nb_ge[CFL_N_GLAND_RX];
                cfl_org_gland_efficiency(nb, w->p.alpha_alloc, nb_ge);
                if (u_b * nb_ge[RX_PRED] >= 0.25f) {
                    is_biting = true;
                }
            }
        }
        nbr_is_kin[n_nbrs] = is_kin;
        nbr_is_biting[n_nbrs] = is_biting;
        nbrs[n_nbrs++] = j;
    }
    if (n_nbrs == 0) {
        org->has_o_eff_pre = false;
        org->has_col_pre = false;
        return;
    }
    if (!org->o_eff_pre) org->o_eff_pre = alloc_f32(ttot);
    if (!org->col_pre)   org->col_pre   = alloc_f32(ttot);
    org->has_o_eff_pre = true;
    org->has_col_pre = true;

    float org_ge[CFL_N_GLAND_RX];
    cfl_org_gland_efficiency(org, w->p.alpha_alloc, org_ge);
    float u_bite_i = clampf(0.50f + 0.50f * org->nn_out[2], 0.0f, 1.0f);
    bool pred_engulf_i = (u_bite_i > 0.10f && u_bite_i * org_ge[RX_PRED] >= 0.25f);
    float ksh = w->p.kappa_sh;
    float col_thresh = w->p.col_a_thresh;

    for (int ty = 0; ty < T; ty++) {
        int wy = (oy + ty) & maskN;
        const float *mwrow = w->Mw + wy * N;
        int row = ty * T;
        for (int tx = 0; tx < T; tx++) {
            int idx = row + tx;
            float m_own = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c]) continue;
                float a = org->A[c][idx];
                if (a <= 1e-8f) continue;
                m_own += a;
            }
            int wx = (ox + tx) & maskN;
            float oi = mwrow[wx] - m_own;
            if (oi <= 1e-8f) {
                org->o_eff_pre[idx] = 0.0f;
                org->col_pre[idx]   = 0.0f;
                continue;
            }

            float o_kin = 0.0f, col_sum = 0.0f;
            for (int k = 0; k < n_nbrs; k++) {
                const CflOrg *nb = &w->orgs[nbrs[k]];
                int ntx = (wx - nb->ox) & maskN;
                int nty = (wy - nb->oy) & maskN;
                if (ntx >= T || nty >= T) continue;
                int nidx = nty * T + ntx;
                float mj = 0.0f, msh_j = 0.0f, m_gang_j = 0.0f, m_tox_j = 0.0f;
                for (int c = 0; c < nb->genome.n_ch; c++) {
                    if (!nb->organ_expressed[c]) continue;
                    float a = nb->A[c][nidx];
                    if (a <= 1e-8f) continue;
                    mj += a;
                    CflOrganType tp = nb->genome.organs[c].type;
                    if (tp == ORG_SHELL) msh_j += a;
                    else if (tp == ORG_GANGLION) m_gang_j += a;
                    else if (tp == ORG_TOXIN || tp == ORG_FIN || tp == ORG_TENTACLE) m_tox_j += a;
                }
                if (mj <= 1e-8f) continue;
                float mj_solid = fmaxf(0.0f, (mj - m_gang_j - m_tox_j) + 0.15f * m_gang_j + 0.35f * m_tox_j);
                float mj_col   = fmaxf(0.0f, mj_solid - col_thresh);
                if (nbr_is_kin[k]) {
                    o_kin += mj;
                    col_sum += mj_col;
                } else {
                    float sh_w = (1.0f + ksh) * fmaxf(0.0f, msh_j - 0.5f * col_thresh);
                    float soft_col = fmaxf(0.0f, mj_col - msh_j);
                    bool jaw_reach = false;
                    if (nbr_is_biting[k] && !pred_engulf_i) {
                        for (int dy = -2; dy <= 2 && !jaw_reach; dy++) {
                            int py = (nty + dy) & maskT;
                            for (int dx = -2; dx <= 2; dx++) {
                                if (dx * dx + dy * dy > 6) continue;
                                int px = (ntx + dx) & maskT;
                                int pidx = py * T + px;
                                for (int c = 1; c < nb->genome.n_ch; c++) {
                                    if (nb->organ_expressed[c] && nb->genome.organs[c].type == ORG_GLAND &&
                                        nb->genome.organs[c].gland_rx == RX_PRED &&
                                        nb->A[c][pidx] > 1e-4f) {
                                        jaw_reach = true;
                                        break;
                                    }
                                }
                                if (jaw_reach) break;
                            }
                        }
                    }
                    if (pred_engulf_i || jaw_reach) col_sum += 0.12f * soft_col + sh_w;
                    else                             col_sum += soft_col + sh_w;
                }
            }
            // Decouple non-kin repulsion strictly out of o_eff_pre into coherent col_pre -> v_col(x,y)
            org->o_eff_pre[idx] = o_kin;
            org->col_pre[idx]   = col_sum;
        }
    }
}

// =========================================================================
// Per-Organism Flow-Lenia Step (Pass A: Strictly Independent Per Tile!)
// =========================================================================
static void org_step_flow(CflWorld *w, CflOrg *org, CflScratch *sc) {
    const int T = CFL_TILE_SIZE, ttot = T * T, maskT = T - 1;
    const int N = w->p.N, maskN = N - 1;
    const float inv_ttot = 1.0f / (float)ttot;
    const float dt = w->p.dt, s_reint = w->p.s_reint, max_disp = w->p.max_disp;

    // 1. Dust cutoff (exact to dS_org) & locomotor vs passive mass partition
    int ox = org->ox, oy = org->oy;
    double m_loc_tot = 0.0, m_pas_tot = 0.0, m_prop_tot = 0.0, m_shell_tot = 0.0, m_fin_tot = 0.0, m_tent_tot = 0.0, m_sens_tot = 0.0, m_pred_gl_tot = 0.0, m_reef_gl_tot = 0.0;
    bool has_expressed_prop = false, has_expressed_pas = false;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c]) continue;
        if (org->genome.organs[c].type == ORG_PROPULSOR) has_expressed_prop = true;
        else has_expressed_pas = true;
    }
    float u_bite_drag = clampf(0.50f + 0.50f * org->nn_out[2], 0.0f, 1.0f);

    for (int ty = 0; ty < T; ty++) {
        int row = ty * T;
        for (int tx = 0; tx < T; tx++) {
            int idx = row + tx;
            float m_loc = 0.0f, m_pas = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c]) continue;
                float a = org->A[c][idx];
                if (a <= 1e-8f) {
                    if (a > 0.0f) { org->dS_org += CFL_G_A * (double)a; org->A[c][idx] = 0.0f; }
                    continue;
                }
                CflOrganType tp = org->genome.organs[c].type;
                if (tp == ORG_CORE || tp == ORG_PROPULSOR) {
                    m_loc += a;
                    if (tp == ORG_PROPULSOR) m_prop_tot += (double)a;
                } else {
                    m_pas += a;
                    if (tp == ORG_SHELL) m_shell_tot += (double)a;
                    else if (tp == ORG_FIN) m_fin_tot += (double)a;
                    else if (tp == ORG_TENTACLE) m_tent_tot += (double)a;
                    else if (tp == ORG_EYESPOT || tp == ORG_GANGLION) m_sens_tot += (double)a;
                    else if (tp == ORG_GLAND && org->genome.organs[c].gland_rx == RX_PRED) {
                        m_pred_gl_tot += (double)a;
                    } else if (tp == ORG_GLAND && org->genome.organs[c].gland_rx == RX_REEF) {
                        m_reef_gl_tot += (double)a;
                    }
                }
            }
            float m_own = m_loc + m_pas;
            sc->M_loc[idx] = m_loc;
            sc->M_own[idx] = m_own;
            m_loc_tot += (double)m_loc;
            m_pas_tot += (double)m_pas;
        }
    }

    // 1b. R3.3 / v3.1a Mass-conserving zero-mean m=2 quadrupolar symmetry-breaking micro-fluctuation:
    //     stationary C=1 cells (> 140*hs^2) AND overstuffed swimmers past scale-relative M_cap(R) (floor R>=8)!
    bool has_m2_phi = false;
    float m2_phi = 0.0f;
    float hs_m2 = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float hs2_m2 = hs_m2 * hs_m2;
    float R_cap_scl = fmaxf(8.0f, clampf(org->genome.R, 7.0f, 15.0f)) / 8.0f;
    double m_cap_R = 135.0 * (double)(R_cap_scl * R_cap_scl) * (double)hs2_m2;
    {
        bool cd_ok = (org->age >= w->p.T_mat && org->bud_cooldown == 0);
        double m_tot_m2 = m_loc_tot + m_pas_tot;
        bool stat_m2 = (!has_expressed_prop && cd_ok && m_loc_tot > 140.0 * (double)hs2_m2);
        bool swim_m2 = (has_expressed_prop && (cd_ok || m_tot_m2 > 1.45 * m_cap_R) && m_tot_m2 > 1.25 * m_cap_R);
        if (w->p.enable_pde_mitosis && (stat_m2 || swim_m2) && w->p.mitosis_asym_eps > 0.0f) {
            float ctx = org->core_com_tx, cty = org->core_com_ty;
            float inv_4hs2 = 1.0f / (4.0f * hs2_m2);
            float eps_asym = w->p.mitosis_asym_eps;
            float *a0 = org->A[0];
            float *qbuf = sc->tmp_re;
            double m_old = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
            double cxx = 0.0, cxy = 0.0, cr2 = 0.0;
            for (int y = 0; y < T; y++) {
                float dy = torus_delta((float)y, cty, (float)T);
                int row = y * T;
                for (int x = 0; x < T; x++) {
                    float v = a0[row + x];
                    if (v > 0.0f) {
                        float dx = torus_delta((float)x, ctx, (float)T);
                        double dv = (double)v;
                        m_old += dv;
                        sx  += dv * (double)dx;
                        sy  += dv * (double)dy;
                        sxx += dv * (double)(dx * dx);
                        sxy += dv * (double)(dx * dy);
                        syy += dv * (double)(dy * dy);
                        cxx += dv * (double)(dx * dx - dy * dy);
                        cxy += dv * (double)(2.0f * dx * dy);
                        cr2 += dv * (double)(dx * dx + dy * dy);
                    }
                }
            }
            double aniso = sqrt(cxx * cxx + cxy * cxy) / (cr2 + 1e-9);
            float phi;
            if (aniso > 0.04) {
                phi = 0.5f * atan2f((float)cxy, (float)cxx);
            } else {
                uint32_t h = (uint32_t)org->id * 747796405u + 2891336453u;
                phi = (float)(h & 0xFFFFu) * (6.2831853f / 65536.0f);
            }
            has_m2_phi = true;
            m2_phi = phi;
            double b0 = 0.0, b1 = 0.0, b2 = 0.0;
            for (int y = 0; y < T; y++) {
                float dy = torus_delta((float)y, cty, (float)T);
                int row = y * T;
                for (int x = 0; x < T; x++) {
                    int idx = row + x;
                    float v = a0[idx];
                    float q = 0.0f;
                    if (v > 0.0f) {
                        float dx = torus_delta((float)x, ctx, (float)T);
                        float r2 = dx * dx + dy * dy;
                        float r_supp = fminf(1.0f, r2 * inv_4hs2);
                        float ang = atan2f(dy, dx);
                        q = cosf(2.0f * (ang - phi)) * r_supp;
                        double dvq = (double)v * (double)q;
                        b0 += dvq;
                        b1 += dvq * (double)dx;
                        b2 += dvq * (double)dy;
                    }
                    qbuf[idx] = q;
                }
            }
            if (m_old > 1e-9) {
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
                float max_q = 0.0f;
                for (int y = 0; y < T; y++) {
                    float dy = torus_delta((float)y, cty, (float)T);
                    int row = y * T;
                    for (int x = 0; x < T; x++) {
                        int idx = row + x;
                        if (a0[idx] > 0.0f) {
                            float dx = torus_delta((float)x, ctx, (float)T);
                            float qe = qbuf[idx] - (float)(c0 + cx_p * (double)dx + cy_p * (double)dy);
                            qbuf[idx] = qe;
                            float aq = fabsf(qe);
                            if (aq > max_q) max_q = aq;
                        }
                    }
                }
                float eps_use = eps_asym;
                if (eps_use * max_q > 0.009f) eps_use = 0.009f / max_q;
                double m_new = 0.0;
                for (int i = 0; i < ttot; i++) {
                    float v = a0[i];
                    if (v > 0.0f) {
                        float nv = v * (1.0f + eps_use * qbuf[i]);
                        a0[i] = nv;
                        m_new += (double)nv;
                    }
                }
                if (m_new > 1e-9) {
                    float rescale = (float)(m_old / m_new);
                    for (int i = 0; i < ttot; i++) {
                        if (a0[i] > 0.0f) a0[i] *= rescale;
                    }
                }
            }
        }
    }

    // Oriented kernel rebuild (STRICTLY gated on expressed ORG_PROPULSOR m_prop_tot > 1e-6, NEVER EyeSpot!)
    bool prop_oriented = (has_expressed_prop && m_prop_tot > 1e-6 && org->has_heading);
    if (org->kernels_dirty) {
        cfl_rebuild_org_kernels(w, org);
    } else if (prop_oriented) {
        float head_ang = atan2f(org->heading_y, org->heading_x);
        float da = fabsf(head_ang - org->last_kernel_heading_ang);
        if (da > (float)M_PI) da = 2.0f * (float)M_PI - da;
        if (!org->has_oriented_kernels || da > 0.11f) {
            rebuild_org_kernels_at(w, org, true, head_ang);
        }
    } else if (org->has_oriented_kernels) {
        rebuild_org_kernels_at(w, org, false, 0.0f);
    }

    if (org->has_o_eff_pre && org->o_eff_pre) {
        // 2-pass 3x3 Gaussian cushion on external overlap o_eff (sigma ~ 1.4 px):
        // annihilates 2-px standing-wave ripples when organisms collide while leaving solo self-steric 100% sharp!
        smooth_gauss3_tile(org->o_eff_pre, sc->tmp_im);
        smooth_gauss3_tile(sc->tmp_im, sc->smooth_ac);
        for (int i = 0; i < ttot; i++) {
            float o_sm = sc->smooth_ac[i];
            // Critical anti-fake-propulsor decoupling:
            // Core & Propulsor feel M_loc + smoothed external O_eff (NEVER internal passive mass!)
            sc->M_tilde_loc[i]  = sc->M_loc[i] + o_sm;
            sc->M_tilde_full[i] = sc->M_own[i] + o_sm;
        }
    } else {
        for (int i = 0; i < ttot; i++) {
            sc->M_tilde_loc[i]  = sc->M_loc[i];
            sc->M_tilde_full[i] = sc->M_own[i];
        }
    }

    // Dissipative passive mass drag factor mu_pas in (0, 1]:
    // Turtle-vs-Gazelle Shell bluff-body drag, ultra-sleek 0.12x Fin drag, deploy/tuck Tentacle drag, & open-jaw drag!
    float sh_mult = w->p.shell_drag_mult > 1.0f ? w->p.shell_drag_mult : 1.0f;
    double fin_drag_w = w->p.enable_fin ? 0.12 : 1.0;
    float u_tent_ctrl = w->p.enable_tentacle ? clampf(org->nn_out[6], -1.0f, 1.0f) : 0.0f;
    double tent_drag_w = w->p.enable_tentacle
        ? ((u_tent_ctrl >= 0.0f) ? (0.85 + 1.35 * (double)u_tent_ctrl) : (0.85 + 0.55 * (double)u_tent_ctrl))
        : 1.0;
    double m_pas_drag = (m_pas_tot - m_shell_tot - m_fin_tot - m_tent_tot)
                      + (double)sh_mult * m_shell_tot + fin_drag_w * m_fin_tot + tent_drag_w * m_tent_tot;
    float u_jaw_ex = fmaxf(0.0f, u_bite_drag - 0.50f);
    double jaw_drag = (0.06 * (double)u_bite_drag + 0.35 * (double)u_jaw_ex) * (m_pred_gl_tot / (m_loc_tot + m_pas_tot + 1e-6));
    float mu_pas = 1.0f / (1.0f + w->p.c_pas * (float)(m_pas_drag / (m_loc_tot + 1e-6)) + (float)jaw_drag);
    float fin_frac = (m_loc_tot + m_pas_tot > 1e-6) ? (float)(m_fin_tot / (m_loc_tot + m_pas_tot)) : 0.0f;
    float fin_eff  = (w->p.enable_fin && fin_frac > 1e-6f) ? (fin_frac / (fin_frac + 0.20f)) : 0.0f;
    float shell_frac = (m_loc_tot + m_pas_tot > 1e-6) ? (float)(m_shell_tot / (m_loc_tot + m_pas_tot)) : 0.0f;
    float reef_gl_frac = (m_loc_tot + m_pas_tot > 1e-6) ? (float)(m_reef_gl_tot / (m_loc_tot + m_pas_tot)) : 0.0f;
    bool is_reef_builder = false;
    for (int c = 1; c < org->genome.n_ch; c++) {
        if (org->organ_expressed[c] && org->genome.organs[c].type == ORG_GLAND && org->genome.organs[c].gland_rx == RX_REEF) {
            is_reef_builder = true; break;
        }
    }
    // Bulkiness factor for reef viscosity & pelagic wall repulsion: Shell/Reef reduce drag while RX_REEF builders adhere onto coral mounds!
    float phi_bulk = clampf(1.15f - 1.6f * (shell_frac + 2.5f * reef_gl_frac), 0.20f, 1.15f);

    // 2. Forward FFTs for all expressed channels
    for (int c = 0; c < org->genome.n_ch; c++) {
        memset(sc->U[c], 0, (size_t)ttot * sizeof(float));
        if (!org->organ_expressed[c]) continue;
        memcpy(sc->A_re[c], org->A[c], (size_t)ttot * sizeof(float));
        memset(sc->A_im[c], 0, (size_t)ttot * sizeof(float));
        DSPSplitComplex abuf = { sc->A_re[c], sc->A_im[c] };
        vDSP_fft2d_zip(w->fft_tile, &abuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_FORWARD);
    }

    // CTRNN bounded Propulsor throttle modulation in [0.55x, 1.45x]
    float prop_throttle = has_expressed_prop ? clampf(1.0f + 0.45f * org->nn_out[0], 0.55f, 1.45f) : 1.0f;

    // 3. Affinity accumulation U[c] (STRICT one-way passive rule: h_{0<-pas} == 0!)
    DSPSplitComplex tbuf = { sc->tmp_re, sc->tmp_im };
    for (int c = 0; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c]) continue;
        const CflOrganSpec *os = &org->genome.organs[c];

        // 3a. Self-kernel c <- c
        {
            const KernelSpec *ks = &os->k_self;
            if (fabsf(ks->h) > 1e-6f) {
                DSPSplitComplex abuf = { sc->A_re[c], sc->A_im[c] };
                DSPSplitComplex kbuf = { org->K_self_re[c], org->K_self_im[c] };
                vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, ttot, 1);
                vDSP_fft2d_zip(w->fft_tile, &tbuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_INVERSE);
                float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma), h = ks->h;
                float *dstU = sc->U[c];
                for (int i = 0; i < ttot; i++) {
                    float d = sc->tmp_re[i] * inv_ttot - mu;
                    dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
                }
            }
        }
        // 3b. From-Core kernel c <- 0 (for c >= 1)
        if (c >= 1) {
            const KernelSpec *ks = &os->k_from_core;
            float h = ks->h * ((os->type == ORG_PROPULSOR) ? prop_throttle : 1.0f);
            if (fabsf(h) > 1e-6f) {
                DSPSplitComplex abuf = { sc->A_re[0], sc->A_im[0] };
                DSPSplitComplex kbuf = { org->K_from_core_re[c], org->K_from_core_im[c] };
                vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, ttot, 1);
                vDSP_fft2d_zip(w->fft_tile, &tbuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_INVERSE);
                float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma);
                float *dstU = sc->U[c];
                for (int i = 0; i < ttot; i++) {
                    float d = sc->tmp_re[i] * inv_ttot - mu;
                    dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
                }
            }
        }
        // 3c. To-Core kernel 0 <- c (STRICTLY ONLY for ORG_PROPULSOR!)
        if (c >= 1 && os->type == ORG_PROPULSOR) {
            const KernelSpec *ks = &os->k_to_core;
            float h = ks->h * prop_throttle;
            if (fabsf(h) > 1e-6f) {
                DSPSplitComplex abuf = { sc->A_re[c], sc->A_im[c] };
                DSPSplitComplex kbuf = { org->K_to_core_re[c], org->K_to_core_im[c] };
                vDSP_zvmul(&abuf, 1, &kbuf, 1, &tbuf, 1, ttot, 1);
                vDSP_fft2d_zip(w->fft_tile, &tbuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_INVERSE);
                float mu = ks->mu, inv2s2 = 1.0f / (2.0f * ks->sigma * ks->sigma);
                float *dstU = sc->U[0];
                for (int i = 0; i < ttot; i++) {
                    float d = sc->tmp_re[i] * inv_ttot - mu;
                    dstU[i] += h * (2.0f * expf(-d * d * inv2s2) - 1.0f);
                }
            }
        }
    }

    // 3d. Shared linear polarity field P_prop = K_pol * sum(A_prop) for passive organs!
    if (has_expressed_prop && has_expressed_pas) {
        memset(sc->tmp_re, 0, (size_t)ttot * sizeof(float));
        memset(sc->tmp_im, 0, (size_t)ttot * sizeof(float));
        for (int c = 1; c < org->genome.n_ch; c++) {
            if (org->organ_expressed[c] && org->genome.organs[c].type == ORG_PROPULSOR) {
                for (int i = 0; i < ttot; i++) {
                    sc->tmp_re[i] += sc->A_re[c][i];
                    sc->tmp_im[i] += sc->A_im[c][i];
                }
            }
        }
        DSPSplitComplex kpol = { w->Kpol_tile_re, w->Kpol_tile_im };
        vDSP_zvmul(&tbuf, 1, &kpol, 1, &tbuf, 1, ttot, 1);
        vDSP_fft2d_zip(w->fft_tile, &tbuf, 1, 0, CFL_TILE_LOG2, CFL_TILE_LOG2, FFT_INVERSE);
        float max_p = 0.0f;
        for (int i = 0; i < ttot; i++) {
            float pv = sc->tmp_re[i] * inv_ttot;
            if (pv < 0.0f) pv = 0.0f;
            sc->P_prop[i] = pv;
            if (pv > max_p) max_p = pv;
        }
        // Normalize P_prop to [0, 1] so h_from_prop has genuine O(1) whole-body steering authority!
        if (max_p > 1e-5f) {
            float inv_p = 1.0f / max_p;
            for (int i = 0; i < ttot; i++) sc->P_prop[i] *= inv_p;
        }

        for (int c = 1; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c] || org->genome.organs[c].type == ORG_PROPULSOR) continue;
            float hp = org->genome.organs[c].h_from_prop;
            if (fabsf(hp) <= 1e-6f) continue;
            float *dstU = sc->U[c];
            for (int i = 0; i < ttot; i++) dstU[i] += hp * sc->P_prop[i];
        }
    }

    // 3e. Dipole-oriented bilateral flank field P_lat(x,y) (Bilateria: requires locomotor axis!) & passive phase segregation
    // Strictly passive organs only -> ZERO back-reaction on Core/Propulsor (exact Gate 2 & Gate 3)!
    if (has_expressed_pas) {
        if (has_expressed_prop && org->has_heading) {
            float lx = -org->heading_y, ly = org->heading_x; // Unit vector perpendicular to heading
            float ctx = org->core_com_tx, cty = org->core_com_ty;
            float hs_lat = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
            float inv_R = 1.0f / ((org->genome.R > 1.0f ? org->genome.R : 10.0f) * hs_lat);
            float inv_2w2 = 1.0f / (2.0f * 0.28f * 0.28f);
            for (int y = 0; y < T; y++) {
                float dy = torus_delta((float)y, cty, (float)T);
                int row = y * T;
                for (int x = 0; x < T; x++) {
                    float dx = torus_delta((float)x, ctx, (float)T);
                    float d_lat = fabsf(dx * lx + dy * ly) * inv_R;
                    float dd = d_lat - 0.55f;
                    sc->tmp_re[row + x] = expf(-dd * dd * inv_2w2);
                }
            }
            for (int c = 1; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c] || org->genome.organs[c].type == ORG_PROPULSOR) continue;
                float hb = org->genome.organs[c].h_bilat;
                if (fabsf(hb) <= 1e-6f) continue;
                float *dstU = sc->U[c];
                for (int i = 0; i < ttot; i++) dstU[i] += hb * sc->tmp_re[i];
            }
        }
        // One-way passive immiscibility: strongly expel passive organs out of Core/Prop interior (M_loc),
        // plus 0.48x passive-vs-passive demixing for crisp non-overlapping organ compartments!
        float bseg = w->p.beta_seg;
        if (bseg > 1e-6f) {
            for (int c = 1; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c] || org->genome.organs[c].type == ORG_PROPULSOR) continue;
                const float *ac = org->A[c];
                for (int i = 0; i < ttot; i++) {
                    float other_pas = sc->M_own[i] - sc->M_loc[i] - ac[i];
                    if (other_pas < 0.0f) other_pas = 0.0f;
                    sc->tmp_im[i] = sc->M_loc[i] + 0.48f * other_pas;
                }
                smooth_gauss3_tile(sc->tmp_im, sc->smooth_ac);
                float *dstU = sc->U[c];
                for (int i = 0; i < ttot; i++) dstU[i] -= bseg * sc->smooth_ac[i];
            }
        }
    }

    // 4. Precompute steric gradients (external overlap o_eff & collision col_pre both 2-pass Gaussian cushioned!)
    bool has_col = (org->has_col_pre && org->col_pre && !w->p.disable_steric);
    if (has_col) {
        smooth_gauss3_tile(org->col_pre, sc->smooth_col);
        compute_sobel_grad(sc->smooth_col, sc->gcol_x, sc->gcol_y, T);
    }
    if (w->p.smooth_steric_field) {
        smooth_gauss3_tile(sc->M_tilde_loc, sc->smooth_ac);
        compute_sobel_grad(sc->smooth_ac, sc->gmx_loc, sc->gmy_loc, T);
        if (has_expressed_pas) {
            smooth_gauss3_tile(sc->M_tilde_full, sc->smooth_ac);
            compute_sobel_grad(sc->smooth_ac, sc->gmx_full, sc->gmy_full, T);
        }
    } else {
        compute_sobel_grad(sc->M_tilde_loc, sc->gmx_loc, sc->gmy_loc, T);
        if (has_expressed_pas) {
            compute_sobel_grad(sc->M_tilde_full, sc->gmx_full, sc->gmy_full, T);
        }
    }

    // Compute 3-Moment Shape-Coupled Hydrodynamics & exact zero-net-thrust F_rot:
    //   1. Lateral drag offset & camber yaw torque (ell_yaw -> u_yaw, bilateral symmetry selection)
    //   2. Frontal cross-section fineness form drag (W_perp/L_par -> mu_hydro & cd_drag, torpedo streamlining)
    //   3. Weathercock / tail-keel stability (x_cp < 0 damps wobble, x_cp > 0 amplifies front-heavy yaw)
    bool has_rot = false;
    float u_turn = has_expressed_prop ? org->nn_out[1] : 0.0f;
    float ell_yaw = 0.0f;
    float form_ex = 0.0f;
    float mu_hydro = 1.0f;
    float u_yaw = 0.0f;
    float cx = 0.0f, cy = 0.0f;
    double lm = 0.0;
    org->last_aspect = 1.0f;
    org->last_asym = 0.0f;
    if (has_expressed_prop && m_loc_tot > 1e-6) {
        double lcx = 0.0, lcy = 0.0;
        for (int y = 0; y < T; y++) {
            for (int x = 0; x < T; x++) {
                double m = (double)sc->M_loc[y * T + x];
                if (m <= 0.0) continue;
                lcx += m * (double)x;
                lcy += m * (double)y;
                lm  += m;
            }
        }
        if (lm > 1e-9) {
            cx = (float)(lcx / lm);
            cy = (float)(lcy / lm);
            if (org->has_heading && w->p.enable_hydro_shape) {
                float hs_y = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
                float R_eff = (org->genome.R > 1.0f ? org->genome.R : 8.0f) * hs_y;
                float hx = org->heading_x, hy = org->heading_y;
                float lx = -hy, ly = hx;
                float sh_m = fmaxf(w->p.shell_drag_mult, 1.0f);
                bool has_sh = (m_shell_tot > 1e-6);
                bool has_fin = (w->p.enable_fin && m_fin_tot > 1e-6);
                bool has_sens = (m_sens_tot > 1e-6);
                double num1 = 0.0, num2 = 0.0, sum_xp = 0.0, den_lat = 0.0;
                double var_par = 0.0, den_par = 0.0, var_perp = 0.0, den_perp = 0.0;
                for (int y = 0; y < T; y++) {
                    float dy = (float)y - cy;
                    int row = y * T;
                    for (int x = 0; x < T; x++) {
                        int idx = row + x;
                        float mo = sc->M_own[idx];
                        if (mo <= 0.0f) continue;
                        float msh = 0.0f, mfin = 0.0f, msens = 0.0f;
                        if (has_sh || has_fin || has_sens) {
                            for (int c = 1; c < org->genome.n_ch; c++) {
                                if (!org->organ_expressed[c]) continue;
                                CflOrganType tp = org->genome.organs[c].type;
                                if (tp == ORG_SHELL) msh += org->A[c][idx];
                                else if (tp == ORG_FIN && has_fin) mfin += org->A[c][idx];
                                else if (tp == ORG_EYESPOT || tp == ORG_GANGLION) msens += org->A[c][idx];
                            }
                        }
                        // Exclude lightweight sensory/neural tissue (EyeSpot, Ganglion) from hydro hull moments!
                        float m_hull = mo - msens;
                        if (m_hull <= 1e-7f) continue;
                        float m_base = fmaxf(0.0f, m_hull - msh - mfin);
                        double wd_lat  = (double)(m_base + sh_m * msh + 2.20f * mfin);
                        double wd_par  = (double)(m_base + sh_m * msh + 1.00f * mfin);
                        double wd_perp = (double)(m_base + sh_m * msh + 0.15f * mfin);
                        float dx = (float)x - cx;
                        double rp = (double)(dx * hx + dy * hy);
                        double yl = (double)(dx * lx + dy * ly);
                        num1     += wd_lat  * yl;
                        num2     += wd_lat  * yl * fabs(yl);
                        sum_xp   += wd_lat  * rp;
                        den_lat  += wd_lat;
                        var_par  += wd_par  * rp * rp;
                        den_par  += wd_par;
                        var_perp += wd_perp * yl * yl;
                        den_perp += wd_perp;
                    }
                }
                if (den_lat > 1e-6 && den_par > 1e-6 && den_perp > 1e-6) {
                    float ell1 = (float)(num1 / (den_lat * (double)R_eff));
                    float ell2 = (float)(num2 / (den_lat * (double)R_eff * (double)R_eff));
                    ell_yaw = clampf(ell1 + 0.65f * ell2, -1.0f, 1.0f);
                    float x_cp = clampf((float)(sum_xp / (den_lat * (double)R_eff)), -1.0f, 1.0f);
                    float stab_mult = clampf(1.0f + 0.50f * x_cp, 0.55f, 1.45f);
                    if (w->p.kappa_yaw > 0.0f) {
                        u_yaw = clampf(w->p.kappa_yaw * stab_mult * org->last_swim_fwd * ell_yaw, -1.25f, 1.25f);
                    }
                    float vp_n = (float)(var_par / den_par);
                    float vl_n = (float)(var_perp / den_perp);
                    float fineness = clampf(sqrtf((vl_n + 1.0f) / (vp_n + 1.0f)), 0.30f, 3.0f);
                    form_ex = fmaxf(0.0f, fineness - 0.60f);
                    if (w->p.k_form > 0.0f && form_ex > 0.0f) {
                        mu_hydro = 1.0f / (1.0f + w->p.k_form * form_ex);
                    }
                    // Symmetric bilateral Fin hydrofoil efficiency & boundary-layer drag relief (requires Propulsor -> zero free thrust!)
                    if (fin_eff > 1e-6f) {
                        float sym_f = fmaxf(0.0f, 1.0f - fabsf(ell_yaw));
                        mu_pas   = fminf(1.0f,  mu_pas   * (1.0f + 0.35f * fin_eff * sym_f));
                        mu_hydro = fminf(1.42f, mu_hydro * (1.0f + 0.68f * fin_eff * sym_f));
                    }
                    org->last_aspect = 1.0f / fineness;
                    org->last_asym = ell_yaw;
                }
            }
        }
    }
    float u_rot = u_turn * (1.0f + 0.65f * fin_eff) + u_yaw;
    if (has_expressed_prop && fabsf(u_rot) > 1e-5f && lm > 1e-9) {
        has_rot = true;
        float prop_ratio = (float)(m_prop_tot / (m_loc_tot + 1e-6));
        float gain = w->p.kappa_turn * u_rot * prop_ratio * mu_pas;
        float max_frot = w->p.max_rot_disp / dt;
        double mean_fx = 0.0, mean_fy = 0.0;
        for (int y = 0; y < T; y++) {
            float ry = (float)y - cy;
            for (int x = 0; x < T; x++) {
                float rx = (float)x - cx;
                float r = sqrtf(rx * rx + ry * ry);
                float inv = 1.0f / (r + 3.0f);
                float fx = -ry * inv * gain;
                float fy =  rx * inv * gain;
                float fn = sqrtf(fx * fx + fy * fy);
                if (fn > max_frot) {
                    float s = max_frot / fn;
                    fx *= s; fy *= s;
                }
                int idx = y * T + x;
                sc->frot_x[idx] = fx;
                sc->frot_y[idx] = fy;
                double ml = (double)sc->M_loc[idx];
                mean_fx += ml * (double)fx;
                mean_fy += ml * (double)fy;
            }
        }
        // Project out exact post-clamp mass-weighted mean over M_loc -> ZERO net COM thrust!
        float off_x = (float)(mean_fx / lm), off_y = (float)(mean_fy / lm);
        for (int i = 0; i < ttot; i++) {
            sc->frot_x[i] -= off_x;
            sc->frot_y[i] -= off_y;
        }
    }
    {
        double m_ext_trig  = has_expressed_prop ? (1.35 * m_cap_R) : (185.0 * (double)hs2_m2);
        double m_check_ext = has_expressed_prop ? (m_loc_tot + m_pas_tot) : m_loc_tot;
        if (has_m2_phi && m_check_ext > m_ext_trig) {
            bool was_rot = has_rot;
            has_rot = true;
            double ramp_den = has_expressed_prop ? (50.0 * (double)(R_cap_scl * R_cap_scl) * (double)hs2_m2)
                                                 : (50.0 * (double)hs2_m2);
            float ext_amp = (has_expressed_prop ? 0.35f : 0.25f) *
                clampf((float)((m_check_ext - m_ext_trig) / ramp_den), 0.0f, 1.0f);
            float cphi = cosf(m2_phi), sphi = sinf(m2_phi);
            float ctx = org->core_com_tx, cty = org->core_com_ty;
            float max_fext = 0.6f * w->p.max_rot_disp / dt;
            double mean_fx = 0.0, mean_fy = 0.0, lm_e = 0.0;
            for (int y = 0; y < T; y++) {
                float dy = torus_delta((float)y, cty, (float)T);
                int row = y * T;
                for (int x = 0; x < T; x++) {
                    int idx = row + x;
                    double ml = (double)sc->M_loc[idx];
                    if (ml <= 0.0) {
                        if (!was_rot) { sc->frot_x[idx] = 0.0f; sc->frot_y[idx] = 0.0f; }
                        continue;
                    }
                    float dx = torus_delta((float)x, ctx, (float)T);
                    float x_par = dx * cphi + dy * sphi;
                    float y_perp = -dx * sphi + dy * cphi;
                    float fx = ext_amp * (x_par * cphi + y_perp * sphi);
                    float fy = ext_amp * (x_par * sphi - y_perp * cphi);
                    float fn = sqrtf(fx * fx + fy * fy);
                    if (fn > max_fext) {
                        float s = max_fext / fn;
                        fx *= s; fy *= s;
                    }
                    if (was_rot) { sc->frot_x[idx] += fx; sc->frot_y[idx] += fy; }
                    else         { sc->frot_x[idx]  = fx; sc->frot_y[idx]  = fy; }
                    mean_fx += ml * (double)fx;
                    mean_fy += ml * (double)fy;
                    lm_e += ml;
                }
            }
            if (lm_e > 1e-9) {
                float off_x = (float)(mean_fx / lm_e), off_y = (float)(mean_fy / lm_e);
                for (int i = 0; i < ttot; i++) {
                    sc->frot_x[i] -= off_x;
                    sc->frot_y[i] -= off_y;
                }
            }
        }
    }

    // 5. Conservative advection + paid kinetic work (Core first so we get fluid-relative d_core_rel!)
    float hs_fl = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float rep_mult = (w->p.rep_scale_mult > 0.0f) ? w->p.rep_scale_mult : 1.0f;
    float th_mult  = (w->p.theta_A_mult > 0.0f)  ? w->p.theta_A_mult  : 1.0f;
    float fscale = org->genome.flow_scale * hs_fl;
    float rscale = w->p.disable_steric ? 0.0f : (org->genome.rep_scale * rep_mult * hs_fl);
    float th_eff = org->genome.theta_A * th_mult;
    float inv_th = 1.0f / (th_eff > 1e-5f ? th_eff : 1.0f);
    float n_st   = org->genome.n_steric;
    bool no_st   = w->p.disable_steric;
    float mu_move = w->p.mu_move;

    float d_core_rel_x = 0.0f, d_core_rel_y = 0.0f;

    for (int c = 0; c < org->genome.n_ch; c++) {
        if (!org->organ_expressed[c]) continue;
        CflOrganType tp = org->genome.organs[c].type;
        bool is_pas = (tp != ORG_CORE && tp != ORG_PROPULSOR);
        const float *M_tilde = is_pas ? sc->M_tilde_full : sc->M_tilde_loc;
        const float *gmx = is_pas ? sc->gmx_full : sc->gmx_loc;
        const float *gmy = is_pas ? sc->gmy_full : sc->gmy_loc;

        compute_sobel_grad(sc->U[c], sc->gx, sc->gy, T);
        memset(sc->A_next[c], 0, (size_t)ttot * sizeof(float));

        const float *Ac = org->A[c];
        float *An = sc->A_next[c];
        double core_rel_sx = 0.0, core_rel_sy = 0.0, core_m_sum = 0.0;
        double m_pre_scatter = 0.0;

        for (int y = 0; y < T; y++) {
            int wy = (oy + y) & maskN;
            const float *ubx_row = w->u_bg_x + wy * N;
            const float *uby_row = w->u_bg_y + wy * N;
            const float *b_row   = w->B + wy * N;
            const float *wgx_row = w->B_wall_gx + wy * N;
            const float *wgy_row = w->B_wall_gy + wy * N;
            int row = y * T;
            for (int x = 0; x < T; x++) {
                int idx = row + x;
                float m_cell = Ac[idx];
                if (m_cell <= 1e-8f) continue;

                float alpha = 0.0f;
                if (!no_st) {
                    float r = M_tilde[idx] * inv_th;
                    alpha = (r >= 1.0f) ? 1.0f : powf(r, n_st);
                }

                int wx = (ox + x) & maskN;
                float mu_drag = 1.0f;
                float fwx = 0.0f, fwy = 0.0f;
                if (w->p.enable_reef) {
                    float bv = b_row[wx];
                    if (bv > w->p.B_crit) {
                        mu_drag = 1.0f / (1.0f + w->p.c_visc_reef * phi_bulk * (bv - w->p.B_crit));
                    }
                    float wall_coef = is_reef_builder ? 0.20f : -phi_bulk;
                    fwx = wall_coef * w->p.kappa_wall * wgx_row[wx];
                    fwy = wall_coef * w->p.kappa_wall * wgy_row[wx];
                }

                float mob = mu_drag * mu_pas * mu_hydro;
                float fx = mob * ((1.0f - alpha) * fscale * sc->gx[idx] - alpha * rscale * gmx[idx] + fwx);
                float fy = mob * ((1.0f - alpha) * fscale * sc->gy[idx] - alpha * rscale * gmy[idx] + fwy);
                if (has_rot) {
                    fx += sc->frot_x[idx];
                    fy += sc->frot_y[idx];
                }
                // v3.1b: 1-DOF octopus tentacle deploy/retract radial flow (strictly passive channel -> zero free thrust on Core!)
                if (tp == ORG_TENTACLE && w->p.enable_tentacle && fabsf(u_tent_ctrl) > 0.05f && w->p.kappa_tent_ext > 0.0f) {
                    float dxt = torus_delta((float)x, org->core_com_tx, (float)T);
                    float dyt = torus_delta((float)y, org->core_com_ty, (float)T);
                    float rt  = sqrtf(dxt * dxt + dyt * dyt);
                    float R_t = clampf(org->genome.R, 7.0f, 15.0f) * hs_fl;
                    float k_ext = mob * w->p.kappa_tent_ext * hs_fl;
                    if (u_tent_ctrl > 0.0f) {
                        float reach = fmaxf(0.0f, 1.0f - rt / (1.85f * R_t));
                        float ux = (rt > 0.5f) ? (dxt / rt) : (org->has_heading ? org->heading_x : 1.0f);
                        float uy = (rt > 0.5f) ? (dyt / rt) : (org->has_heading ? org->heading_y : 0.0f);
                        if (org->has_heading) {
                            ux += 0.35f * org->heading_x;
                            uy += 0.35f * org->heading_y;
                            float un = sqrtf(ux * ux + uy * uy);
                            if (un > 1e-6f) { ux /= un; uy /= un; }
                        }
                        fx += k_ext * u_tent_ctrl * reach * ux;
                        fy += k_ext * u_tent_ctrl * reach * uy;
                    } else if (rt > 0.25f) {
                        float pull_in = fminf(1.0f, rt / (0.45f * R_t));
                        fx += k_ext * u_tent_ctrl * pull_in * (dxt / rt);
                        fy += k_ext * u_tent_ctrl * pull_in * (dyt / rt);
                    }
                }

                int sh_quad_fl = -1;
                int sh_type_fl = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                                                w->p.shock_period, w->p.shock_dur, &sh_quad_fl);
                float storm_sc = (sh_type_fl == SHOCK_STORM && w->p.storm_mult > 1.0f) ? w->p.storm_mult : 1.0f;
                float anch = (w->p.enable_tentacle && org->anchor_damp > 0.0f && org->anchor_damp <= 1.0f) ? org->anchor_damp : 1.0f;
                float ubx_dt = dt * storm_sc * anch * ubx_row[wx];
                float uby_dt = dt * storm_sc * anch * uby_row[wx];

                // Step (a): Compute & clamp coherent inter-ID collision impulse dt * v_col(x, y)
                float dt_vcx = (!no_st && has_col) ? (-dt * w->p.k_col * sc->gcol_x[idx]) : 0.0f;
                float dt_vcy = (!no_st && has_col) ? (-dt * w->p.k_col * sc->gcol_y[idx]) : 0.0f;
                float max_dt_vcol = w->p.col_max_frac * max_disp;
                float vc2 = dt_vcx * dt_vcx + dt_vcy * dt_vcy;
                if (vc2 > max_dt_vcol * max_dt_vcol) {
                    float sc_v = max_dt_vcol / sqrtf(vc2);
                    dt_vcx *= sc_v;
                    dt_vcy *= sc_v;
                }

                // Step (b): Compute fluid-relative swimming displacement (excluding v_col), clamp to max_disp
                float dx_swim_rel = dt * fx + (is_pas ? d_core_rel_x : 0.0f);
                float dy_swim_rel = dt * fy + (is_pas ? d_core_rel_y : 0.0f);
                float d2_swim = dx_swim_rel * dx_swim_rel + dy_swim_rel * dy_swim_rel;
                if (d2_swim > max_disp * max_disp) {
                    float s = max_disp / sqrtf(d2_swim);
                    dx_swim_rel *= s; dy_swim_rel *= s;
                }

                if (c == 0) {
                    core_rel_sx += (double)m_cell * (double)dx_swim_rel;
                    core_rel_sy += (double)m_cell * (double)dy_swim_rel;
                    core_m_sum  += (double)m_cell;
                }

                // Step (c): Add dt * v_col(x, y) + coherent Newton-3rd-law tentacle grapple to ALL channels c = 0..n_ch-1
                float gdx = w->p.enable_tentacle ? org->grapple_dx : 0.0f;
                float gdy = w->p.enable_tentacle ? org->grapple_dy : 0.0f;
                float dx_rel_tot = dx_swim_rel + dt_vcx + gdx;
                float dy_rel_tot = dy_swim_rel + dt_vcy + gdy;

                // Step (d): Add background flow and apply hard_cap = 1.90f
                float dx = dx_rel_tot + ubx_dt;
                float dy = dy_rel_tot + uby_dt;
                float d2_tot = dx * dx + dy * dy;
                float hard_cap = 1.90f; // Safely inside 5-tap r=2 stencil
                if (d2_tot > hard_cap * hard_cap) {
                    float s = hard_cap / sqrtf(d2_tot);
                    dx *= s; dy *= s;
                }

                // Reintegration scatter (coherent swimming & CTRNN steering work paid in step 5b!)
                float m_scat = m_cell;
                m_pre_scatter += (double)m_scat;

                int ix0, iy0, nx, ny;
                float wx_b[5], wy_b[5];
                box_weights_1d_rel(x, dx, s_reint, &ix0, wx_b, &nx);
                box_weights_1d_rel(y, dy, s_reint, &iy0, wy_b, &ny);
                for (int ky = 0; ky < ny; ky++) {
                    float wyk = wy_b[ky];
                    if (wyk <= 0.0f) continue;
                    int tty = (iy0 + ky) & maskT;
                    float *drow = An + tty * T;
                    float m_wy = m_scat * wyk;
                    for (int kx = 0; kx < nx; kx++) {
                        float wxk = wx_b[kx];
                        if (wxk <= 0.0f) continue;
                        drow[(ix0 + kx) & maskT] += m_wy * wxk;
                    }
                }
            }
        }

        if (c == 0 && core_m_sum > 1e-9) {
            d_core_rel_x = (float)(core_rel_sx / core_m_sum);
            d_core_rel_y = (float)(core_rel_sy / core_m_sum);
        }

        double m_post_scatter = 0.0;
        for (int i = 0; i < ttot; i++) m_post_scatter += (double)An[i];
        org->dRoundoff_org += (m_pre_scatter - m_post_scatter);

        memcpy(org->A[c], An, (size_t)ttot * sizeof(float));
    }

    // 5a-extra. Scale-relative peripheral-lobe diffusive transport upkeep (r > 2.2 * R * hs -> 100% Heat H!)
    //           Penalizes sprawling multi-lobe labyrinths while leaving compact single-bodied creatures of ANY R untouched!
    if (m_loc_tot + m_pas_tot > 1.0) {
        float r_lim = 2.2f * clampf(org->genome.R, 7.0f, 15.0f) * hs_fl;
        float ctx_p = org->core_com_tx, cty_p = org->core_com_ty;
        double dH_peri = 0.0;
        for (int y = 0; y < T; y++) {
            float dy = torus_delta((float)y, cty_p, (float)T);
            int row = y * T;
            for (int x = 0; x < T; x++) {
                float dx = torus_delta((float)x, ctx_p, (float)T);
                float rr = sqrtf(dx * dx + dy * dy);
                if (rr <= r_lim) continue;
                float ex = (rr - r_lim) / r_lim;
                float fl = clampf(0.030f * ex * ex * dt, 0.0f, 0.15f);
                if (fl <= 1e-7f) continue;
                int idx = row + x;
                for (int c = 0; c < org->genome.n_ch; c++) {
                    if (!org->organ_expressed[c]) continue;
                    float a = org->A[c][idx];
                    if (a <= 0.0f) continue;
                    float na = a * (1.0f - fl);
                    org->A[c][idx] = na;
                    dH_peri += CFL_G_A * ((double)a - (double)na);
                }
            }
        }
        org->dH_org += dH_peri;
    }

    // 5b. Coherent swimming kinetic work (mu_move * |v_com_rel|^2 * dt) + CTRNN steering work (dt-invariant!)
    {
        float vx_com = d_core_rel_x / dt;
        float vy_com = d_core_rel_y / dt;
        float v2_com = vx_com * vx_com + vy_com * vy_com;
        org->last_swim_fwd = org->has_heading ? (vx_com * org->heading_x + vy_com * org->heading_y) : 0.0f;
        // Bluff-body hydrodynamic drag power: Shell + frontal fineness + lateral asymmetry increase drag; symmetric Fin fairings reduce it!
        float fin_sym_red = (has_expressed_prop && fin_eff > 1e-6f) ? (1.0f - 0.30f * fin_eff * fmaxf(0.0f, 1.0f - fabsf(ell_yaw))) : 1.0f;
        float cd_drag = (1.0f + 0.5f * shell_frac + 0.45f * form_ex + 2.5f * ell_yaw * ell_yaw) * fin_sym_red;
        float rot_rate = has_rot ? (0.008f * u_turn * u_turn * (float)(m_prop_tot / (m_loc_tot + 1e-6))) : 0.0f;
        float tent_ext_rate = (w->p.enable_tentacle && u_tent_ctrl > 0.05f && m_tent_tot > 1e-6)
            ? (0.004f * u_tent_ctrl * u_tent_ctrl * (float)(m_tent_tot / (m_loc_tot + m_pas_tot + 1e-6))) : 0.0f;
        float work_frac = clampf((mu_move * cd_drag * v2_com + rot_rate + tent_ext_rate) * dt, 0.0f, 0.25f);
        if (work_frac > 1e-9f) {
            float keep = 1.0f - work_frac;
            double removed = 0.0;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c]) continue;
                float *ac = org->A[c];
                for (int i = 0; i < ttot; i++) {
                    float old = ac[i];
                    if (old > 0.0f) {
                        float nv = old * keep;
                        ac[i] = nv;
                        removed += (double)(old - nv);
                    }
                }
            }
            org->dH_org += CFL_G_A * removed;
        }
    }

    // 6. Decoupled local mass cap + outer 4-px tile-margin absorption (kills 64x64 tile-filling fog exploit!)
    float mmax = w->p.max_local_mass;
    const int margin = 4;
    for (int y = 0; y < T; y++) {
        bool y_edge = (y < margin || y >= T - margin);
        int row = y * T;
        for (int x = 0; x < T; x++) {
            int i = row + x;
            if (y_edge || x < margin || x >= T - margin) {
                double shed = 0.0;
                for (int c = 0; c < org->genome.n_ch; c++) {
                    if (!org->organ_expressed[c]) continue;
                    float a = org->A[c][i];
                    if (a > 0.0f) { shed += (double)a; org->A[c][i] = 0.0f; }
                }
                if (shed > 0.0) org->dS_org += CFL_G_A * shed;
                continue;
            }
            float m_loc = 0.0f, m_pas = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c]) continue;
                CflOrganType tp = org->genome.organs[c].type;
                if (tp == ORG_CORE || tp == ORG_PROPULSOR) m_loc += org->A[c][i];
                else m_pas += org->A[c][i];
            }
            if (m_loc > mmax) {
                float sc_cap = mmax / m_loc;
                double removed = 0.0;
                for (int c = 0; c < org->genome.n_ch; c++) {
                    if (!org->organ_expressed[c]) continue;
                    CflOrganType tp = org->genome.organs[c].type;
                    if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
                    float old = org->A[c][i];
                    float nv = old * sc_cap;
                    org->A[c][i] = nv;
                    removed += (double)(old - nv);
                }
                org->dS_org += CFL_G_A * removed;
                m_loc = mmax;
            }
            float pas_cap = fmaxf(0.0f, mmax - m_loc);
            if (m_pas > pas_cap) {
                float sc_cap = (m_pas > 1e-9f) ? (pas_cap / m_pas) : 0.0f;
                double removed = 0.0;
                for (int c = 0; c < org->genome.n_ch; c++) {
                    if (!org->organ_expressed[c]) continue;
                    CflOrganType tp = org->genome.organs[c].type;
                    if (tp == ORG_CORE || tp == ORG_PROPULSOR) continue;
                    float old = org->A[c][i];
                    float nv = old * sc_cap;
                    org->A[c][i] = nv;
                    removed += (double)(old - nv);
                }
                org->dS_org += CFL_G_A * removed;
            }
        }
    }
}

// =========================================================================
// Per-Organism Pass B: Two-Phase Embryogenesis + Recenter (Independent!)
// =========================================================================
static void org_step_dev_and_recenter(CflWorld *w, CflOrg *org, CflScratch *sc) {
    const int T = CFL_TILE_SIZE, ttot = T * T;
    const float dt = w->p.dt;
    double m_tot = cfl_org_mass(org);

    if (org->genome.n_ch > 1 && m_tot > 1e-6) {
        float fracs[CFL_MAX_CH];
        compute_target_fractions(&org->genome, fracs);
        float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        float hs2 = hs * hs;
        float R = org->genome.R * hs;

        // Determine embryo orientation axis (prefer actual heading if defined, else embryo_axis)
        float ax_x = org->has_heading ? org->heading_x : org->embryo_axis_x;
        float ax_y = org->has_heading ? org->heading_y : org->embryo_axis_y;
        float base_ang = atan2f(ax_y, ax_x);
        float ctx = org->core_com_tx, cty = org->core_com_ty;

        for (int c = 1; c < org->genome.n_ch; c++) {
            const CflOrganSpec *os = &org->genome.organs[c];
            if (!org->organ_expressed[c]) {
                if ((float)m_tot >= os->dev_mass_thresh * hs2) {
                    org->organ_expressed[c] = true;
                    org->organ_age[c] = 0;
                } else {
                    continue;
                }
            }
            double mc = cfl_org_ch_mass(org, c);
            double target_m = (double)fracs[c] * m_tot;
            org->organ_age[c]++;

            // 4% deadband in Phase 2 prevents tiny rounding/dust jitter from carving Core asymmetrically!
            bool phase1 = (org->organ_age[c] <= w->p.T_diff) || (mc < 0.05 * target_m);
            if (!phase1 && mc >= 0.96 * target_m) continue;
            if (mc >= target_m) continue;
            float *a0 = org->A[0], *ac = org->A[c];
            float eps_d = w->p.diff_heat_tax;
            float rate = w->p.gamma_diff * dt;
            // Scale down smoothly as mc approaches target_m
            float deficit = clampf((float)((target_m - mc) / (target_m + 1.0)), 0.0f, 1.0f);
            rate *= (0.25f + 0.75f * deficit);

            if (phase1) {
                // Phase 1: Crisp directional polar-sector mask W_seed(r, theta) around Core COM
                // Tight sig_mask = 0.28*R guarantees immediate head-tail dipole polarization on day 1!
                float target_ang = base_ang + os->init_angle;
                float tdx = cosf(target_ang) * os->init_radius * 0.72f * R;
                float tdy = sinf(target_ang) * os->init_radius * 0.72f * R;
                float scx = ctx + tdx, scy = cty + tdy;
                float sig_mask = 0.28f * R;
                float inv2s2 = 1.0f / (2.0f * sig_mask * sig_mask);
                for (int y = 0; y < T; y++) {
                    float dy = torus_delta((float)y, scy, (float)T);
                    for (int x = 0; x < T; x++) {
                        int idx = y * T + x;
                        float v0 = a0[idx];
                        if (v0 <= 1e-7f) continue;
                        float dx = torus_delta((float)x, scx, (float)T);
                        float wm = expf(-(dx * dx + dy * dy) * inv2s2);
                        if (wm < 0.02f) continue;
                        float dm = rate * wm * v0;
                        if (dm > 0.15f * v0) dm = 0.15f * v0;
                        a0[idx] = v0 - dm;
                        ac[idx] += (1.0f - eps_d) * dm;
                        org->dH_org += CFL_G_A * (double)(eps_d * dm);
                    }
                }
            } else {
                // Phase 2: Contact-localized replenishment via smooth_3x3(A_c) (ZERO ectopic blobs!)
                smooth_3x3_tile(ac, sc->smooth_ac);
                for (int i = 0; i < ttot; i++) {
                    float v0 = a0[i];
                    if (v0 <= 1e-7f) continue;
                    float sa = sc->smooth_ac[i];
                    if (sa <= 1e-6f) continue;
                    float wm = sa / (sa + 0.05f);
                    float dm = rate * wm * v0;
                    if (dm > 0.15f * v0) dm = 0.15f * v0;
                    a0[i] = v0 - dm;
                    ac[i] += (1.0f - eps_d) * dm;
                    org->dH_org += CFL_G_A * (double)(eps_d * dm);
                }
            }
        }
    }

    // Recenter on full M_own circular COM & update kinematics
    recenter_org_with_buf(w, org, sc->tmp_re);
    update_org_kinematics(w, org, true);
    org->age++;
    if (org->bud_cooldown > 0) org->bud_cooldown--;

    // Update peak_mass with slow relaxation tau = 4000 steps (prevents budding starvation cliff!)
    float m_now = (float)cfl_org_mass(org);
    org->last_mass = m_now;
    float decay_pk = expf(-dt / (w->p.peak_decay_tau > 10.0f ? w->p.peak_decay_tau : 4000.0f));
    org->peak_mass = fmaxf(m_now, org->peak_mass * decay_pk);
}

// =========================================================================
// Bit-Exact Parallel Worker Dispatch (Independent Tile Passes Only!)
// =========================================================================
typedef struct {
    CflWorld *w;
    int tid;
    int n_threads;
    int phase; // 0 = flow, 1 = dev+recenter, 2 = ctrnn, 3 = steric_pre
} CflWorkerArg;

static void reduce_org_ledgers(CflWorld *w) {
    for (int i = 0; i < w->max_orgs; i++) {
        CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        w->ledger.H += o->dH_org; o->dH_org = 0.0;
        w->ledger.S += o->dS_org; o->dS_org = 0.0;
        w->ledger.reint_roundoff += o->dRoundoff_org; o->dRoundoff_org = 0.0;
    }
}

static void *cfl_worker(void *arg) {
    CflWorkerArg *a = (CflWorkerArg *)arg;
    CflWorld *w = a->w;
    CflScratch *sc = &w->scratch[a->tid];
    for (int i = a->tid; i < w->max_orgs; i += a->n_threads) {
        if (!w->orgs[i].alive) continue;
        if (a->phase == 0)      org_step_flow(w, &w->orgs[i], sc);
        else if (a->phase == 1) org_step_dev_and_recenter(w, &w->orgs[i], sc);
        else if (a->phase == 2) cfl_org_step_ctrnn_only(w, &w->orgs[i]);
        else                    org_compute_steric_pre(w, &w->orgs[i]);
    }
    return NULL;
}

static void run_parallel_phase(CflWorld *w, int phase) {
    int nt = w->n_scratch;
    if (nt <= 1) {
        CflWorkerArg a = { w, 0, 1, phase };
        cfl_worker(&a);
    } else {
        pthread_t th[3];
        CflWorkerArg args[3];
        for (int t = 0; t < nt; t++) {
            args[t] = (CflWorkerArg){ w, t, nt, phase };
            pthread_create(&th[t], NULL, cfl_worker, &args[t]);
        }
        for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    }
    // Deterministic slot-order reduction of per-organism ledger accumulators!
    reduce_org_ledgers(w);
}

// =========================================================================
// Main-Thread World Ecology: Exact Two-Pass Metabolism, Predation, Reef, Diffusion
// =========================================================================
static void world_step_metabolism_and_upkeep(CflWorld *w) {
    const int N = w->p.N, wtot = N * N, maskN = N - 1, T = CFL_TILE_SIZE;
    const float dt = w->p.dt, Km = w->p.Km, alpha = w->p.alpha_alloc;
    const bool casc = w->p.enable_cascade;

    // Pfeiffer-Schuster rate-yield kinetics (spec §3.3 #1):
    // F0->F1 (fast low-yield): kappa=0.24, eta=0.55, dG=2.0 -> dA=1.10/mol, rate=0.264
    // F0->Fdet (slow high-yield): kappa=0.09, eta=0.50, dG=4.5 -> dA=2.25/mol, rate=0.2025
    // F1->Fdet (cross-feeder): kappa=0.18, eta=0.55, dG=2.5 -> dA=1.375/mol, rate=0.2475
    // Fdet->H (scavenger): kappa=0.16, eta=0.50, dG=1.5 -> dA=0.75/mol, rate=0.120
    // Playbook Section 3 #2 & Entry #4 (True Pfeiffer-Schuster rate-yield, ZERO fake carrion from F0!):
    // 01 (F0->F1 fast primary fermenter): k=0.22, eta=0.55, dG=2.0 -> dA=1.10/mol, rate=0.242 (feeds F1 to 1d!)
    // 0d (F0->H slow complete oxidizer, 0 fake Fdet!): k=0.042, eta=0.30, dG=6.0 -> dA=1.80/mol, rate=0.076
    // 1d (F1->Fdet secondary cross-feeder): k=0.16, eta=0.55, dG=2.5 -> dA=1.375/mol, rate=0.220
    // dH (Fdet->H true scavenger): k=0.14, eta=0.55, dG=1.5 -> dA=0.825/mol, rate=0.116
    const float k_core_01 = 0.068f;
    const float k_prop_01 = 0.041f; // 0.60x basal membrane uptake on Propulsor (deposited to Core)
    const float k_01 = 0.33f, eta_01 = 0.55f;
    const float k_02 = 0.042f, eta_02 = 0.30f;
    const float k_12 = 0.20f, eta_12 = 0.55f;
    const float k_2H = 0.18f, eta_2H = 0.55f;

    for (int k = 0; k < 3; k++) memset(w->F_demand[k], 0, (size_t)wtot * sizeof(float));

    // Cooperative Allee density gate M0 = 0.30: compact solitons (~1.2) keep 94% uptake,
    // while diffuse 0.10-density tile-filling fog drops to 10% uptake and immediately starves!
    const float allee_m0_sq = 0.30f * 0.30f;
    float *m_own_tile = w->scratch[0].M_own;

    // PASS 1: Accumulate raw substrate demands in ascending slot order
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *org = &w->orgs[i];
        if (!org->alive) continue;
        int ox = org->ox, oy = org->oy;
        // Neutral CTRNN gland default = 1.0 at y_2 = 0 (only inhibits when y_2 < 0, no free penalty!)
        float u_gland = clampf(1.0f + 0.30f * org->nn_out[2], 0.50f, 1.0f);
        float g_eff[CFL_N_GLAND_RX];
        cfl_org_gland_efficiency(org, alpha, g_eff);
        const bool has_reef = (g_eff[RX_REEF] > 0.5f);
        const bool reef_occ_on = (w->p.enable_reef && !has_reef);
        const float B_crit_occ = w->p.B_crit;

        // Compute local M_own(tx, ty) for Allee gate
        for (int ti = 0; ti < T * T; ti++) {
            float mo = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) if (org->organ_expressed[c]) mo += org->A[c][ti];
            m_own_tile[ti] = mo;
        }

        // Core + mild Propulsor basal F0 grazing (shared x^alpha proteome trade-off vs non-primary glands!)
        float basal_eff = cfl_org_basal_efficiency(org, alpha);
        for (int c = 0; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c]) continue;
            CflOrganType tp = org->genome.organs[c].type;
            if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
            float kc = ((tp == ORG_CORE) ? k_core_01 : k_prop_01) * basal_eff;
            const float *ac = org->A[c];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                const float *f0row = w->F0 + wy * N;
                const float *brow_occ = reef_occ_on ? (w->B + wy * N) : NULL;
                float *d0row = w->F_demand[0] + wy * N;
                const float *arow = ac + ty * T;
                const float *mrow = m_own_tile + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = arow[tx];
                    if (a <= 1e-7f) continue;
                    int wx = (ox + tx) & maskN;
                    float f0 = f0row[wx];
                    if (f0 <= 1e-9f) continue;
                    float mo = mrow[tx];
                    float gate = (mo * mo) / (mo * mo + allee_m0_sq);
                    float f_occ = 1.0f;
                    if (brow_occ) {
                        float bv = brow_occ[wx];
                        if (bv > B_crit_occ) f_occ = 1.0f / (1.0f + 2.5f * (bv - B_crit_occ));
                    }
                    d0row[wx] += kc * gate * f_occ * a * (f0 / (Km + f0)) * dt;
                }
            }
        }
        // Expressed 1-enzyme ORG_GLAND pathways (organism-wide x^alpha budget, Allee-gated!)
        for (int c = 1; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_GLAND) continue;
            int rx = org->genome.organs[c].gland_rx;
            if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
            float eff_r = g_eff[rx] * u_gland;
            if (eff_r <= 1e-6f) continue;
            float r01 = (rx == RX_F0_TO_F1)   ? (k_01 * eff_r) : 0.0f;
            float r02 = (rx == RX_F0_TO_FDET) ? (k_02 * eff_r) : 0.0f;
            float r12 = (rx == RX_F1_TO_FDET && casc) ? (k_12 * eff_r) : 0.0f;
            float r2H = (rx == RX_FDET_TO_H)  ? (k_2H * eff_r) : 0.0f;
            if (!casc && r01 > 0.0f) { r02 = r01; r01 = 0.0f; }
            if (r01 + r02 + r12 + r2H <= 1e-7f) continue;
            const float *ag = org->A[c];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                const float *f0r = w->F0 + wy * N, *f1r = w->F1 + wy * N, *fdr = w->Fdet + wy * N;
                const float *brow_occ = reef_occ_on ? (w->B + wy * N) : NULL;
                float *d0r = w->F_demand[0] + wy * N, *d1r = w->F_demand[1] + wy * N, *ddr = w->F_demand[2] + wy * N;
                const float *arow = ag + ty * T;
                const float *mrow = m_own_tile + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = arow[tx];
                    if (a <= 1e-7f) continue;
                    int wx = (ox + tx) & maskN;
                    float mo = mrow[tx];
                    float gate = (mo * mo) / (mo * mo + allee_m0_sq);
                    float f_occ = 1.0f;
                    if (brow_occ) {
                        float bv = brow_occ[wx];
                        if (bv > B_crit_occ) f_occ = 1.0f / (1.0f + 2.5f * (bv - B_crit_occ));
                    }
                    float ag_eff = gate * f_occ * a;
                    if (r01 + r02 > 1e-7f && f0r[wx] > 1e-9f) {
                        d0r[wx] += (r01 + r02) * ag_eff * (f0r[wx] / (Km + f0r[wx])) * dt;
                    }
                    if (r12 > 1e-7f && f1r[wx] > 1e-9f) {
                        d1r[wx] += r12 * ag_eff * (f1r[wx] / (Km + f1r[wx])) * dt;
                    }
                    if (r2H > 1e-7f && fdr[wx] > 1e-9f) {
                        ddr[wx] += r2H * ag_eff * (fdr[wx] / (Km + fdr[wx])) * dt;
                    }
                }
            }
        }
    }

    // Compute exact per-pixel conservation scale factors
    const float *Fs[3] = { w->F0, w->F1, w->Fdet };
    for (int k = 0; k < 3; k++) {
        for (int wi = 0; wi < wtot; wi++) {
            float dem = w->F_demand[k][wi];
            float avail = Fs[k][wi];
            if (dem > avail && dem > 1e-12f) {
                // Leave tiny float margin so sum never dips below 0
                w->F_scale[k][wi] = (0.99999f * avail) / dem;
            } else {
                w->F_scale[k][wi] = 1.0f;
            }
        }
    }

    // PASS 2: Apply exact scaled fluxes (ALL synthesized dA deposited into Core A[0]!)
    // Read F from Fs_snap (original values before in-place modification) so J_raw matches Pass 1!
    memcpy(w->F0_eff,   w->F0,   (size_t)wtot * sizeof(float));
    memcpy(w->F1_eff,   w->F1,   (size_t)wtot * sizeof(float));
    memcpy(w->Fdet_eff, w->Fdet, (size_t)wtot * sizeof(float));

    for (int i = 0; i < w->max_orgs; i++) {
        CflOrg *org = &w->orgs[i];
        if (!org->alive) continue;
        int ox = org->ox, oy = org->oy;
        float u_gland = clampf(1.0f + 0.30f * org->nn_out[2], 0.50f, 1.0f);
        float g_eff[CFL_N_GLAND_RX];
        cfl_org_gland_efficiency(org, alpha, g_eff);
        const bool has_reef = (g_eff[RX_REEF] > 0.5f);
        const bool reef_occ_on = (w->p.enable_reef && !has_reef);
        const float B_crit_occ = w->p.B_crit;

        // Recompute exact pre-update M_own(tx, ty) for identical Allee gate as Pass 1!
        for (int ti = 0; ti < T * T; ti++) {
            float mo = 0.0f;
            for (int c = 0; c < org->genome.n_ch; c++) if (org->organ_expressed[c]) mo += org->A[c][ti];
            m_own_tile[ti] = mo;
        }

        // Core + mild Propulsor basal F0 grazing (shared x^alpha proteome trade-off; all dA deposited to Core A[0]!)
        float basal_eff = cfl_org_basal_efficiency(org, alpha);
        for (int c = 0; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c]) continue;
            CflOrganType tp = org->genome.organs[c].type;
            if (tp != ORG_CORE && tp != ORG_PROPULSOR) continue;
            float kc = ((tp == ORG_CORE) ? k_core_01 : k_prop_01) * basal_eff;
            const float *ac = org->A[c];
            float *a0 = org->A[0];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                const float *f0_snap = w->F0_eff + wy * N;
                const float *sc0 = w->F_scale[0] + wy * N;
                const float *brow_occ = reef_occ_on ? (w->B + wy * N) : NULL;
                float *f0_mut = w->F0 + wy * N;
                float *f1_mut = casc ? (w->F1 + wy * N) : (w->Fdet + wy * N);
                const float *ac_row = ac + ty * T;
                const float *mrow = m_own_tile + ty * T;
                float *a0_row = a0 + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = ac_row[tx];
                    if (a <= 1e-7f) continue;
                    int wx = (ox + tx) & maskN;
                    float f0 = f0_snap[wx];
                    if (f0 <= 1e-9f) continue;
                    float mo = mrow[tx];
                    float gate = (mo * mo) / (mo * mo + allee_m0_sq);
                    float f_occ = 1.0f;
                    if (brow_occ) {
                        float bv = brow_occ[wx];
                        if (bv > B_crit_occ) f_occ = 1.0f / (1.0f + 2.5f * (bv - B_crit_occ));
                    }
                    float J = sc0[wx] * kc * gate * f_occ * a * (f0 / (Km + f0)) * dt;
                    if (J > f0_mut[wx]) J = f0_mut[wx];
                    f0_mut[wx] -= J;
                    f1_mut[wx] += J;
                    double dG = casc ? (CFL_G_F0 - CFL_G_F1) : (CFL_G_F0 - CFL_G_FDET);
                    double eta = casc ? (double)eta_01 : (double)eta_02;
                    double dA = eta * dG * (double)J / CFL_G_A;
                    a0_row[tx] += (float)dA;
                    w->ledger.H += (1.0 - eta) * dG * (double)J;
                }
            }
        }

        // Expressed 1-enzyme ORG_GLAND reactions (ALL dA -> Core A[0]!)
        for (int c = 1; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_GLAND) continue;
            int rx = org->genome.organs[c].gland_rx;
            if (rx < 0 || rx >= CFL_N_GLAND_RX) rx = RX_F0_TO_F1;
            float eff_r = g_eff[rx] * u_gland;
            if (eff_r <= 1e-6f) continue;
            float r01 = (rx == RX_F0_TO_F1)   ? (k_01 * eff_r) : 0.0f;
            float r02 = (rx == RX_F0_TO_FDET) ? (k_02 * eff_r) : 0.0f;
            float r12 = (rx == RX_F1_TO_FDET && casc) ? (k_12 * eff_r) : 0.0f;
            float r2H = (rx == RX_FDET_TO_H)  ? (k_2H * eff_r) : 0.0f;
            if (!casc && r01 > 0.0f) { r02 = r01; r01 = 0.0f; }
            if (r01 + r02 + r12 + r2H <= 1e-7f) continue;

            const float *ag = org->A[c];
            float *a0 = org->A[0];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                const float *f0_s = w->F0_eff + wy * N, *f1_s = w->F1_eff + wy * N, *fd_s = w->Fdet_eff + wy * N;
                const float *sc0 = w->F_scale[0] + wy * N, *sc1 = w->F_scale[1] + wy * N, *scd = w->F_scale[2] + wy * N;
                const float *brow_occ = reef_occ_on ? (w->B + wy * N) : NULL;
                float *f0_m = w->F0 + wy * N, *f1_m = w->F1 + wy * N, *fd_m = w->Fdet + wy * N;
                const float *ag_row = ag + ty * T;
                const float *mrow = m_own_tile + ty * T;
                float *a0_row = a0 + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = ag_row[tx];
                    if (a <= 1e-7f) continue;
                    int wx = (ox + tx) & maskN;
                    float mo = mrow[tx];
                    float gate = (mo * mo) / (mo * mo + allee_m0_sq);
                    float f_occ = 1.0f;
                    if (brow_occ) {
                        float bv = brow_occ[wx];
                        if (bv > B_crit_occ) f_occ = 1.0f / (1.0f + 2.5f * (bv - B_crit_occ));
                    }
                    float ag_eff = gate * f_occ * a;
                    if (r01 > 1e-7f && f0_s[wx] > 1e-9f) {
                        float J = sc0[wx] * r01 * ag_eff * (f0_s[wx] / (Km + f0_s[wx])) * dt;
                        if (J > f0_m[wx]) J = f0_m[wx];
                        f0_m[wx] -= J;
                        f1_m[wx] += J;
                        double dG = CFL_G_F0 - CFL_G_F1;
                        a0_row[tx] += (float)((double)eta_01 * dG * (double)J / CFL_G_A);
                        w->ledger.H += (1.0 - (double)eta_01) * dG * (double)J;
                    }
                    if (r02 > 1e-7f && f0_s[wx] > 1e-9f) {
                        // Playbook #4: F0 complete oxidation dumps waste strictly to Heat H (ZERO fake carrion Fdet!)
                        float J = sc0[wx] * r02 * ag_eff * (f0_s[wx] / (Km + f0_s[wx])) * dt;
                        if (J > f0_m[wx]) J = f0_m[wx];
                        f0_m[wx] -= J;
                        double dG = CFL_G_F0;
                        a0_row[tx] += (float)((double)eta_02 * dG * (double)J / CFL_G_A);
                        w->ledger.H += (1.0 - (double)eta_02) * dG * (double)J;
                    }
                    if (r12 > 1e-7f && f1_s[wx] > 1e-9f) {
                        float J = sc1[wx] * r12 * ag_eff * (f1_s[wx] / (Km + f1_s[wx])) * dt;
                        if (J > f1_m[wx]) J = f1_m[wx];
                        f1_m[wx] -= J;
                        fd_m[wx] += J;
                        double dG = CFL_G_F1 - CFL_G_FDET;
                        a0_row[tx] += (float)((double)eta_12 * dG * (double)J / CFL_G_A);
                        w->ledger.H += (1.0 - (double)eta_12) * dG * (double)J;
                    }
                    if (r2H > 1e-7f && fd_s[wx] > 1e-9f) {
                        float J = scd[wx] * r2H * ag_eff * (fd_s[wx] / (Km + fd_s[wx])) * dt;
                        if (J > fd_m[wx]) J = fd_m[wx];
                        fd_m[wx] -= J;
                        double dG = CFL_G_FDET;
                        a0_row[tx] += (float)((double)eta_2H * dG * (double)J / CFL_G_A);
                        w->ledger.H += (1.0 - (double)eta_2H) * dG * (double)J;
                    }
                }
            }
        }

        // Per-extra-channel coordination + gentle O(C^2) cross-channel coupling upkeep above C > 4
        if (org->genome.n_ch > 1 && (w->p.mu_ch > 0.0f || w->p.mu_ch_quad > 0.0f)) {
            int n_extra = 0;
            for (int c = 1; c < org->genome.n_ch; c++) if (org->organ_expressed[c]) n_extra++;
            if (n_extra > 0) {
                double m_core = cfl_org_ch_mass(org, 0);
                if (m_core > 1e-6) {
                    int n_over = (n_extra > 3) ? (n_extra - 3) : 0; // Zero quadratic tax for C = 1..4!
                    double req = ((double)w->p.mu_ch * (double)n_extra +
                                  (double)w->p.mu_ch_quad * (double)(n_over * n_over)) * (double)dt;
                    if (req > 0.15 * m_core) req = 0.15 * m_core;
                    float keep = (float)((m_core - req) / m_core);
                    double removed = 0.0;
                    float *a0 = org->A[0];
                    for (int ti = 0; ti < T * T; ti++) {
                        float old = a0[ti];
                        if (old > 0.0f) {
                            float nv = old * keep;
                            a0[ti] = nv;
                            removed += (double)(old - nv);
                        }
                    }
                    w->ledger.H += CFL_G_A * removed;
                }
            }
        }

        // Basal per-organ metabolic upkeep (50% F_det, 50% Heat H!)
        const float mu_tab[CFL_N_ORG_TYPES] = {
            w->p.mu_core, w->p.mu_prop, w->p.mu_shell, w->p.mu_eye, w->p.mu_gland,
            w->p.mu_ganglion, w->p.mu_toxin, w->p.mu_fin, w->p.mu_tentacle
        };
        for (int c = 0; c < org->genome.n_ch; c++) {
            if (!org->organ_expressed[c]) continue;
            float mu_c = mu_tab[org->genome.organs[c].type];
            float frac_loss = clampf(mu_c * dt, 0.0f, 0.25f);
            float *ac = org->A[c];
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                float *fd_m = w->Fdet + wy * N;
                float *arow = ac + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = arow[tx];
                    if (a <= 1e-8f) continue;
                    float da = a * frac_loss;
                    arow[tx] = a - da;
                    int wx = (ox + tx) & maskN;
                    double e_da = CFL_G_A * (double)da;
                    fd_m[wx] += (float)(0.50 * e_da / CFL_G_FDET);
                    w->ledger.H += 0.50 * e_da;
                }
            }
        }

        // Active Reef Secretion (STRICTLY RX_REEF glands!) & Zero-Energy Predator Reef Chipping (STRICTLY RX_PRED!)
        if (w->p.enable_reef) {
            float u_reef = clampf(0.75f + 0.25f * org->nn_out[3], 0.0f, 1.0f);
            const float B_reef_cap = 0.72f;
            const bool biomes_on_rf = w->p.enable_biomes;
            float hs_rf = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
            float m_tot_rf = (float)cfl_org_mass(org);
            float m_surp = clampf((m_tot_rf - 35.0f * hs_rf * hs_rf) / (40.0f * hs_rf * hs_rf), 0.18f, 1.0f);
            for (int c = 1; c < org->genome.n_ch; c++) {
                if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_GLAND) continue;
                int rx = org->genome.organs[c].gland_rx;
                float p_reef = (rx == RX_REEF) ? g_eff[RX_REEF] : 0.0f;
                float p_pred = (rx == RX_PRED) ? g_eff[RX_PRED] : 0.0f;
                if (p_reef < 1e-4f && p_pred < 1e-4f) continue;
                float *ag = org->A[c], *a0 = org->A[0];
                for (int ty = 0; ty < T; ty++) {
                    int wy = (oy + ty) & maskN;
                    float *brow = w->B + wy * N;
                    float *ag_r = ag + ty * T, *a0_r = a0 + ty * T;
                    for (int tx = 0; tx < T; tx++) {
                        float a = ag_r[tx];
                        if (a <= 1e-6f) continue;
                        int wx = (ox + tx) & maskN;
                        float bv = brow[wx];
                        // Active photic coral secretion (paid from biomass -> 80% B, 20% H; bounded to sunlit Shallows!)
                        if (p_reef >= 1e-4f && bv < B_reef_cap) {
                            float photic = biomes_on_rf ? clampf((w->w_shallows[wy * N + wx] - 0.35f) / 0.45f, 0.0f, 1.0f) : 1.0f;
                            if (photic > 1e-4f) {
                                float dm = w->p.kappa_sec * photic * u_reef * m_surp * p_reef * a * (B_reef_cap - bv) * dt;
                                float avail = a0_r[tx] + a;
                                if (dm > 0.20f * avail) dm = 0.20f * avail;
                                float from0 = fminf(dm, a0_r[tx]);
                                float fromg = dm - from0;
                                a0_r[tx] -= from0;
                                ag_r[tx] -= fromg;
                                double e_dm = CFL_G_A * (double)dm;
                                float db = (float)(0.80 * e_dm / CFL_G_B);
                                brow[wx] += db;
                                w->ledger.H += 0.20 * e_dm;
                            }
                        }
                        // Predator reef-tunneling / chipping (strictly 0 E -> 100% H!)
                        if (p_pred >= 1e-4f && brow[wx] > 1e-7f) {
                            float dchip = fminf(brow[wx], w->p.kappa_chip * p_pred * a * brow[wx] * dt);
                            brow[wx] -= dchip;
                            w->ledger.H += CFL_G_B * (double)dchip;
                        }
                    }
                }
            }
        }

        // Phase 2: CTRNN-gated (u_tox) Kin-Immune Toxin / Squid-Ink Plume Secretion & Foreign-Plume Burn
        if (w->p.enable_toxin) {
            // (a) Active ink/toxin plume secretion (paid 1:1 from biomass -> T; scaled by local A_tox saturation!)
            float u_tox_raw = clampf(0.50f + 0.50f * org->nn_out[5], 0.0f, 1.0f);
            float u_tox = (u_tox_raw > 0.20f) ? ((u_tox_raw - 0.20f) / 0.80f) : 0.0f;
            if (u_tox > 1e-4f && w->p.kappa_tox > 0.0f) {
                float k0 = org->genome.kin_tag[0], k1 = org->genome.kin_tag[1];
                float tmax = w->p.tox_max > 0.0f ? w->p.tox_max : 1.0f;
                for (int c = 1; c < org->genome.n_ch; c++) {
                    if (!org->organ_expressed[c] || org->genome.organs[c].type != ORG_TOXIN) continue;
                    float *at = org->A[c], *a0 = org->A[0];
                    for (int ty = 0; ty < T; ty++) {
                        int wy = (oy + ty) & maskN;
                        float *trow = w->T + wy * N;
                        float *tk0r = w->T_k0 + wy * N;
                        float *tk1r = w->T_k1 + wy * N;
                        float *at_r = at + ty * T, *a0_r = a0 + ty * T;
                        for (int tx = 0; tx < T; tx++) {
                            float a = at_r[tx];
                            if (a <= 1e-6f) continue;
                            int wx = (ox + tx) & maskN;
                            float head = tmax - trow[wx];
                            if (head <= 1e-6f) continue;
                            // Local physical saturation prevents 5% mini-toxin speck from emitting full plumes!
                            float sat = a / (a + 0.20f);
                            float dm = w->p.kappa_tox * u_tox * sat * a * dt;
                            float avail = a0_r[tx] + a;
                            if (dm > 0.20f * avail) dm = 0.20f * avail;
                            if (dm > head) dm = head;
                            if (dm <= 1e-8f) continue;
                            float from0 = fminf(dm, a0_r[tx]);
                            float fromt = dm - from0;
                            a0_r[tx] -= from0;
                            at_r[tx] -= fromt;
                            float old_t = trow[wx];
                            trow[wx] = old_t + dm;
                            // Winner-take-all kin-tag assignment (never float-average rival species tags!)
                            if (dm >= old_t || old_t <= 1e-5f) {
                                tk0r[wx] = k0;
                                tk1r[wx] = k1;
                            }
                            double e_err = (CFL_G_A - CFL_G_TOX) * (double)dm;
                            if (e_err != 0.0) w->ledger.H += e_err;
                        }
                    }
                }
            }

            // (b) Foreign toxin plume burn (100% -> Heat H, zero Fdet farming; kin-immune via delta_kin!)
            if (w->p.lam_plume_dmg > 0.0f) {
                float k0 = org->genome.kin_tag[0], k1 = org->genome.kin_tag[1];
                float dkin2 = w->p.delta_kin * w->p.delta_kin;
                float gsh = w->p.gamma_sh;
                for (int ty = 0; ty < T; ty++) {
                    int wy = (oy + ty) & maskN;
                    const float *trow = w->T + wy * N;
                    const float *tk0r = w->T_k0 + wy * N;
                    const float *tk1r = w->T_k1 + wy * N;
                    for (int tx = 0; tx < T; tx++) {
                        int wx = (ox + tx) & maskN;
                        float tv = trow[wx];
                        if (tv <= 1e-4f) continue;
                        float dk0 = tk0r[wx] - k0, dk1 = tk1r[wx] - k1;
                        if (dk0 * dk0 + dk1 * dk1 <= dkin2) continue; // Kin-immune!
                        int idx = ty * T + tx;
                        float mt = 0.0f, msh = 0.0f;
                        for (int c = 0; c < org->genome.n_ch; c++) {
                            if (!org->organ_expressed[c]) continue;
                            float v = org->A[c][idx];
                            mt += v;
                            if (org->genome.organs[c].type == ORG_SHELL) msh += v;
                        }
                        if (mt <= 1e-7f) continue;
                        float sh_f = msh / mt;
                        float frac = clampf((w->p.lam_plume_dmg * tv * dt) / (1.0f + 0.5f * gsh * sh_f), 0.0f, 0.25f);
                        double burned = 0.0;
                        for (int c = 0; c < org->genome.n_ch; c++) {
                            if (!org->organ_expressed[c]) continue;
                            float old = org->A[c][idx];
                            if (old <= 0.0f) continue;
                            float loss = old * frac;
                            org->A[c][idx] = old - loss;
                            burned += (double)loss;
                        }
                        if (burned > 0.0) {
                            w->ledger.H += CFL_G_A * burned;
                            org->pain_accum += (float)(2.0 * burned); // Strong danger signal to ORG_GANGLION!
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Two-Pass Spatial Shell-Attenuated Contact Predation (Slot-Order Invariant!)
// =========================================================================
static void world_step_predation(CflWorld *w) {
    if (!w->p.enable_predation) return;
    const int N = w->p.N, maskN = N - 1, T = CFL_TILE_SIZE, ttot = T * T;
    const float Nf = (float)N, dt = w->p.dt, alpha = w->p.alpha_alloc;
    const float dkin2 = w->p.delta_kin * w->p.delta_kin;
    const float lam_eat = w->p.lam_eat, gamma_sh = w->p.gamma_sh, beta_B = w->p.beta_B_cover;
    const float eff = w->p.pred_eff;
    const bool reef_on = w->p.enable_reef;

    // Precompute predator gland capabilities & Holling Type II satiation; defer c_bite until after contact!
    bool is_pred[CFL_MAX_ORGS];
    float pred_u_bite[CFL_MAX_ORGS];
    double pred_mass[CFL_MAX_ORGS];
    double pred_gl_mass[CFL_MAX_ORGS];
    double pred_bitten_tot[CFL_MAX_ORGS];
    float pred_sh_frac[CFL_MAX_ORGS];
    float pred_pow_ch[CFL_MAX_ORGS][CFL_MAX_CH];
    for (int i = 0; i < w->max_orgs; i++) {
        is_pred[i] = false;
        pred_u_bite[i] = 0.0f;
        pred_mass[i] = 0.0;
        pred_gl_mass[i] = 0.0;
        pred_bitten_tot[i] = 0.0;
        pred_sh_frac[i] = 0.0f;
        CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        float u_bite = clampf(0.50f + 0.50f * o->nn_out[2], 0.0f, 1.0f);
        pred_u_bite[i] = u_bite;
        float g_eff[CFL_N_GLAND_RX];
        cfl_org_gland_efficiency(o, alpha, g_eff);
        double m_pr = cfl_org_mass(o);
        pred_mass[i] = m_pr;
        double m_pr_sh = 0.0;
        for (int c = 1; c < o->genome.n_ch; c++) {
            if (o->organ_expressed[c] && o->genome.organs[c].type == ORG_SHELL) m_pr_sh += cfl_org_ch_mass(o, c);
        }
        pred_sh_frac[i] = (m_pr > 1e-6) ? (float)(m_pr_sh / m_pr) : 0.0f;
        float hs_pr = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        float sat_thresh = fmaxf(240.0f, 1.85f * o->genome.bud_mass_thresh) * hs_pr * hs_pr;
        float sat_scale = (m_pr > (double)sat_thresh) ? (1.0f / (1.0f + ((float)m_pr - sat_thresh) / 60.0f)) : 1.0f;
        double m_pred_gl = 0.0;
        for (int c = 1; c < o->genome.n_ch; c++) {
            pred_pow_ch[i][c] = 0.0f;
            if (o->organ_expressed[c] && o->genome.organs[c].type == ORG_GLAND &&
                o->genome.organs[c].gland_rx == RX_PRED && g_eff[RX_PRED] > 0.01f) {
                pred_pow_ch[i][c] = u_bite * g_eff[RX_PRED] * sat_scale;
                if (u_bite > 1e-4f) is_pred[i] = true;
                m_pred_gl += cfl_org_ch_mass(o, c);
            }
        }
        pred_gl_mass[i] = m_pred_gl;
    }

    float *prey_demand  = w->scratch[0].U[0];
    float *prey_M       = w->scratch[0].U[1];
    float *prey_sh_frac = w->scratch[0].U[2];
    float *raw_jaw      = w->scratch[0].U[3];
    float *sm_jaw       = w->scratch[0].U[4];
    float *prey_tox_sat = w->scratch[0].U[5];
    const float max_dist2 = (float)CFL_TILE_SIZE * (float)CFL_TILE_SIZE;

    // For each prey j, gather all overlapping non-kin predators in ascending order
    for (int j = 0; j < w->max_orgs; j++) {
        CflOrg *prey = &w->orgs[j];
        if (!prey->alive) continue;

        int preds[CFL_MAX_ORGS], n_preds = 0;
        double pred_bite[CFL_MAX_ORGS];
        for (int i = 0; i < w->max_orgs; i++) {
            if (i == j || !is_pred[i]) continue;
            const CflOrg *pr = &w->orgs[i];
            float dx = torus_delta(pr->com_wx, prey->com_wx, Nf);
            float dy = torus_delta(pr->com_wy, prey->com_wy, Nf);
            if (dx * dx + dy * dy > max_dist2) continue;
            float dk0 = pr->genome.kin_tag[0] - prey->genome.kin_tag[0];
            float dk1 = pr->genome.kin_tag[1] - prey->genome.kin_tag[1];
            if (dk0 * dk0 + dk1 * dk1 <= dkin2) continue;
            pred_bite[n_preds] = 0.0;
            preds[n_preds++] = i;
        }
        if (n_preds == 0) continue;

        // Precompute prey local total mass, spatial shell fraction, & physical contact-venom saturation
        double prey_tot_mass = 0.0;
        for (int idx = 0; idx < ttot; idx++) {
            float mj = 0.0f, msh = 0.0f, mtox = 0.0f;
            for (int c = 0; c < prey->genome.n_ch; c++) {
                if (!prey->organ_expressed[c]) continue;
                float v = prey->A[c][idx];
                mj += v;
                CflOrganType tp = prey->genome.organs[c].type;
                if (tp == ORG_SHELL) msh += v;
                else if (tp == ORG_TOXIN) mtox += v;
            }
            prey_M[idx] = mj;
            prey_tot_mass += (double)mj;
            prey_sh_frac[idx] = (mj > 1e-7f) ? (msh / mj) : 0.0f;
            // Physical local A_tox saturation (blocks 5% mini-venom free shield exploit!)
            prey_tox_sat[idx] = (mtox > 1e-6f && mj > 1e-7f) ? ((mtox / (mtox + 0.20f)) * (mtox / mj)) : 0.0f;
            prey_demand[idx] = 0.0f;
        }

        bool prey_is_rf = false;
        for (int c = 1; c < prey->genome.n_ch; c++) {
            if (prey->organ_expressed[c] && prey->genome.organs[c].type == ORG_GLAND &&
                prey->genome.organs[c].gland_rx == RX_REEF) { prey_is_rf = true; break; }
        }
        const float rf_cov_mult = prey_is_rf ? 1.35f : 0.55f;

        // PASS 1: Sum raw predation demand on prey j (with non-diluting 2.5-px contact-reach halo!)
        for (int pi = 0; pi < n_preds; pi++) {
            const CflOrg *pr = &w->orgs[preds[pi]];
            float gape = clampf(powf((float)(pred_mass[preds[pi]] / (prey_tot_mass + 1e-6)), 0.35f), w->p.gape_floor, 1.30f);
            for (int ti = 0; ti < ttot; ti++) {
                float aj = 0.0f;
                for (int c = 1; c < pr->genome.n_ch; c++) {
                    if (pred_pow_ch[preds[pi]][c] > 0.0f) aj += pred_pow_ch[preds[pi]][c] * pr->A[c][ti];
                }
                raw_jaw[ti] = aj;
            }
            contact_reach_halo_tile(raw_jaw, sm_jaw);
            for (int ty = 0; ty < T; ty++) {
                int wy = (prey->oy + ty) & maskN;
                int pty = (wy - pr->oy) & maskN;
                if (pty >= T) continue;
                const float *brow = w->B + wy * N;
                for (int tx = 0; tx < T; tx++) {
                    int idx = ty * T + tx;
                    float mj = prey_M[idx];
                    if (mj <= 1e-7f) continue;
                    int wx = (prey->ox + tx) & maskN;
                    int ptx = (wx - pr->ox) & maskN;
                    if (ptx >= T) continue;
                    int pidx = pty * T + ptx;
                    float ag_eff = sm_jaw[pidx];
                    if (ag_eff <= 1e-8f) continue;
                    float b_sat = brow[wx] / (brow[wx] + 0.25f);
                    float bcov = reef_on ? fminf(rf_cov_mult * beta_B * b_sat, w->p.reef_cover_cap) : 0.0f;
                    float tox_det = w->p.enable_toxin ? (1.0f + 4.5f * prey_tox_sat[idx]) : 1.0f;
                    float atten = (1.0f + gamma_sh * prey_sh_frac[idx]) * tox_det * (1.0f + bcov);
                    prey_demand[idx] += (lam_eat * gape * ag_eff * mj * dt) / atten;
                }
            }
        }

        // PASS 2: Proportional cap (<= 0.85 * M_j) & exact symmetric transfer!
        double total_bitten = 0.0;
        for (int pi = 0; pi < n_preds; pi++) {
            CflOrg *pr = &w->orgs[preds[pi]];
            float gape = clampf(powf((float)(pred_mass[preds[pi]] / (prey_tot_mass + 1e-6)), 0.35f), w->p.gape_floor, 1.30f);
            for (int ti = 0; ti < ttot; ti++) {
                float aj = 0.0f;
                for (int c = 1; c < pr->genome.n_ch; c++) {
                    if (pred_pow_ch[preds[pi]][c] > 0.0f) aj += pred_pow_ch[preds[pi]][c] * pr->A[c][ti];
                }
                raw_jaw[ti] = aj;
            }
            contact_reach_halo_tile(raw_jaw, sm_jaw);
            for (int ty = 0; ty < T; ty++) {
                int wy = (prey->oy + ty) & maskN;
                int pty = (wy - pr->oy) & maskN;
                if (pty >= T) continue;
                const float *brow = w->B + wy * N;
                float *fdmut = w->Fdet + wy * N;
                for (int tx = 0; tx < T; tx++) {
                    int idx = ty * T + tx;
                    float mj = prey_M[idx];
                    float dem = prey_demand[idx];
                    if (mj <= 1e-7f || dem <= 1e-12f) continue;
                    int wx = (prey->ox + tx) & maskN;
                    int ptx = (wx - pr->ox) & maskN;
                    if (ptx >= T) continue;
                    int pidx = pty * T + ptx;
                    float ag_eff = sm_jaw[pidx];
                    if (ag_eff <= 1e-8f) continue;
                    float b_sat = brow[wx] / (brow[wx] + 0.25f);
                    float bcov = reef_on ? fminf(rf_cov_mult * beta_B * b_sat, w->p.reef_cover_cap) : 0.0f;
                    float tox_det = w->p.enable_toxin ? (1.0f + 4.5f * prey_tox_sat[idx]) : 1.0f;
                    float atten = (1.0f + gamma_sh * prey_sh_frac[idx]) * tox_det * (1.0f + bcov);
                    float dm_raw = (lam_eat * gape * ag_eff * mj * dt) / atten;
                    float sc = (dem > 0.85f * mj) ? (0.85f * mj / dem) : 1.0f;
                    float dm = sc * dm_raw;
                    float frac_rem = dm / mj;
                    // Subtract proportionally across prey channels & measure exact removed mass
                    double dm_act = 0.0;
                    for (int c = 0; c < prey->genome.n_ch; c++) {
                        if (!prey->organ_expressed[c]) continue;
                        float cur = prey->A[c][idx];
                        float take = fminf(cur, cur * frac_rem);
                        prey->A[c][idx] = cur - take;
                        dm_act += (double)take;
                    }
                    if (dm_act <= 0.0) continue;
                    pred_bite[pi] += dm_act;
                    pred_bitten_tot[preds[pi]] += dm_act;
                    total_bitten  += dm_act;
                    prey->pain_accum += (float)dm_act;
                    pr->A[0][pidx] += (float)((double)eff * dm_act);
                    // Exact 100% energy partition for ANY pred_eff: eff -> pred, (1-eff) -> Fdet + B + H
                    double e_tot = CFL_G_A * dm_act;
                    double rem = 1.0 - (double)eff;
                    // Sloppy predation crumbs go strictly to organic detritus Fdet (2/3) + Heat H (1/3)
                    // (ZERO fake reef bunker B under soft-bodied prey!)
                    fdmut[wx] += (float)((2.0 / 3.0) * rem * e_tot / CFL_G_FDET);
                    w->ledger.H += (1.0 / 3.0) * rem * e_tot;

                    // Phase 2: Pre-bite contact venom burn against biting hunter (attenuated by hunter Shell, 100% -> Heat H!)
                    if (w->p.enable_toxin && w->p.lam_venom > 0.0f && prey_tox_sat[idx] > 1e-5f) {
                        float v_atten = 1.0f + gamma_sh * pred_sh_frac[preds[pi]];
                        float v_req = (float)((double)w->p.lam_venom * (double)prey_tox_sat[idx] * dm_act / (double)v_atten);
                        float p_a0 = pr->A[0][pidx];
                        float v_burn = fminf(v_req, 0.60f * p_a0);
                        if (v_burn > 1e-8f) {
                            pr->A[0][pidx] = p_a0 - v_burn;
                            w->ledger.H += CFL_G_A * (double)v_burn;
                            pr->pain_accum += 4.0f * v_burn;
                        }
                    }
                }
            }
        }

        // Direct Fatal Kill Capture: if bitten prey drops below tiny_death_mass, killer(s) directly
        // harvest eff (75%) of remaining carcass instead of leaking it to scavengers!
        if (total_bitten > 1e-6) {
            double m_rem_tot = cfl_org_mass(prey);
            if (m_rem_tot < (double)w->p.tiny_death_mass) {
                double m_cleared = 0.0;
                for (int c = 0; c < prey->genome.n_ch; c++) {
                    if (!prey->A[c]) continue;
                    float *ac = prey->A[c];
                    for (int idx = 0; idx < ttot; idx++) {
                        float v = ac[idx];
                        if (v > 0.0f) { m_cleared += (double)v; ac[idx] = 0.0f; }
                    }
                }
                prey->alive = false;
                w->total_kills++;
                if (m_cleared > 0.0) {
                    double target_capture = (double)eff * m_cleared;
                    double actual_captured = 0.0;
                    for (int pi = 0; pi < n_preds; pi++) {
                        if (pred_bite[pi] <= 0.0) continue;
                        CflOrg *pr = &w->orgs[preds[pi]];
                        if (!pr->alive) continue;
                        double share_m = target_capture * (pred_bite[pi] / total_bitten);
                        double mc = cfl_org_ch_mass(pr, 0);
                        if (mc > 1e-6) {
                            float sc_add = (float)(1.0 + share_m / mc);
                            float *a0 = pr->A[0];
                            for (int ti = 0; ti < ttot; ti++) {
                                float old = a0[ti];
                                if (old > 0.0f) {
                                    float nv = old * sc_add;
                                    a0[ti] = nv;
                                    actual_captured += (double)(nv - old);
                                }
                            }
                        }
                    }
                    double e_rem = CFL_G_A * (m_cleared - actual_captured);
                    if (e_rem > 0.0) {
                        int kwi = (((int)roundf(prey->com_wy)) & maskN) * N + (((int)roundf(prey->com_wx)) & maskN);
                        if (w->p.enable_food) {
                            float add_f = (float)(0.60 * e_rem / CFL_G_FDET);
                            float nf = w->Fdet[kwi] + add_f;
                            if (nf > w->p.F_max) { w->ledger.S += CFL_G_FDET * (double)(nf - w->p.F_max); nf = w->p.F_max; }
                            w->Fdet[kwi] = nf;
                            w->ledger.H += 0.40 * e_rem;
                        } else {
                            w->ledger.H += e_rem;
                        }
                    } else if (e_rem < 0.0) {
                        w->ledger.H += e_rem; // Exact sub-1e-7 float rounding compensation
                    }
                }
            }
        }
    }

    // Pay continuous armed-jaw maintenance + active bite-clamping metabolic cost!
    if (w->p.c_bite > 0.0f) {
        for (int i = 0; i < w->max_orgs; i++) {
            if (!is_pred[i] || pred_gl_mass[i] <= 1e-6) continue;
            CflOrg *o = &w->orgs[i];
            if (!o->alive) continue;
            float u_bite = pred_u_bite[i];
            float drive_sq = (pred_bitten_tot[i] > 1e-6) ? (u_bite * u_bite) : (0.22f * u_bite * u_bite);
            if (drive_sq <= 1e-6f) continue;
            double m_core = cfl_org_ch_mass(o, 0);
            if (m_core > 1e-6) {
                double req = (double)w->p.c_bite * (double)drive_sq * pred_gl_mass[i] * (double)dt;
                if (req > 0.20 * m_core) req = 0.20 * m_core;
                float keep = (float)((m_core - req) / m_core);
                double removed = 0.0;
                float *a0 = o->A[0];
                for (int ti = 0; ti < ttot; ti++) {
                    float old = a0[ti];
                    if (old > 0.0f) {
                        float nv = old * keep;
                        a0[ti] = nv;
                        removed += (double)(old - nv);
                    }
                }
                w->ledger.H += CFL_G_A * removed;
            }
        }
    }
}

// =========================================================================
// v3.1b ORG_TENTACLE Exact Newton-3rd-Law Contact Grapple & Coral Reef Anchor
// =========================================================================
static void world_step_tentacle_grapple(CflWorld *w) {
    const int N = w->p.N, maskN = N - 1, T = CFL_TILE_SIZE, ttot = T * T, maskT = T - 1;
    const float Nf = (float)N;
    const float dt = w->p.dt;
    const float dkin2 = w->p.delta_kin * w->p.delta_kin;
    const float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    const float hs2 = hs * hs;

    for (int i = 0; i < w->max_orgs; i++) {
        w->orgs[i].tent_touch = 0.0f;
        w->orgs[i].grapple_dx = 0.0f;
        w->orgs[i].grapple_dy = 0.0f;
        w->orgs[i].anchor_damp = 1.0f;
    }
    if (!w->p.enable_tentacle || w->p.k_grapple <= 0.0f) return;

    // Precompute per-organism masses, Shell/Toxin fractions, and identify tentacle-bearers
    bool has_tent[CFL_MAX_ORGS];
    double tot_m[CFL_MAX_ORGS], tent_m[CFL_MAX_ORGS];
    float sh_frac[CFL_MAX_ORGS], tox_frac[CFL_MAX_ORGS];
    int n_tent_orgs = 0;
    for (int i = 0; i < w->max_orgs; i++) {
        has_tent[i] = false;
        tot_m[i] = 0.0; tent_m[i] = 0.0;
        sh_frac[i] = 0.0f; tox_frac[i] = 0.0f;
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        double mt = 0.0, msh = 0.0, mtox = 0.0, mtn = 0.0;
        for (int c = 0; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            double cm = cfl_org_ch_mass(o, c);
            mt += cm;
            CflOrganType tp = o->genome.organs[c].type;
            if (tp == ORG_SHELL) msh += cm;
            else if (tp == ORG_TOXIN) mtox += cm;
            else if (tp == ORG_TENTACLE) mtn += cm;
        }
        tot_m[i] = mt;
        tent_m[i] = mtn;
        if (mt > 1e-6) {
            sh_frac[i] = (float)(msh / mt);
            tox_frac[i] = (float)(mtox / mt);
        }
        if (mtn > 0.5 * (double)hs2) {
            has_tent[i] = true;
            n_tent_orgs++;
        }
    }
    if (n_tent_orgs == 0) return;

    float *raw_tent = w->scratch[0].tmp_re;
    float *halo_tent = w->scratch[0].tmp_im;
    double gdx_acc[CFL_MAX_ORGS], gdy_acc[CFL_MAX_ORGS];
    for (int i = 0; i < w->max_orgs; i++) { gdx_acc[i] = 0.0; gdy_acc[i] = 0.0; }

    for (int i = 0; i < w->max_orgs; i++) {
        if (!has_tent[i]) continue;
        CflOrg *oi = &w->orgs[i];
        if (!oi->alive) continue;

        memset(raw_tent, 0, (size_t)ttot * sizeof(float));
        for (int c = 1; c < oi->genome.n_ch; c++) {
            if (!oi->organ_expressed[c] || oi->genome.organs[c].type != ORG_TENTACLE) continue;
            const float *ac = oi->A[c];
            for (int idx = 0; idx < ttot; idx++) raw_tent[idx] += ac[idx];
        }

        // 2.5-px reach halo (matching RX_PRED halo so tentacles latch right outside soft collision shell!)
        double ov_reef = 0.0;
        for (int y = 0; y < T; y++) {
            int wy = (oi->oy + y) & maskN;
            const float *b_row = w->p.enable_reef ? (w->B + wy * N) : NULL;
            for (int x = 0; x < T; x++) {
                float best = raw_tent[y * T + x];
                if (b_row && best > 1e-6f) {
                    float bv = b_row[(oi->ox + x) & maskN];
                    if (bv > 0.12f) ov_reef += (double)best * (double)(bv - 0.12f);
                }
                for (int dy = -2; dy <= 2; dy++) {
                    int sy = (y + dy) & maskT;
                    for (int dx = -2; dx <= 2; dx++) {
                        int r2 = dx * dx + dy * dy;
                        if (r2 == 0 || r2 > 6) continue;
                        float hv = 0.85f * raw_tent[sy * T + ((x + dx) & maskT)];
                        if (hv > best) best = hv;
                    }
                }
                halo_tent[y * T + x] = best;
            }
        }

        float u_tent = clampf(oi->nn_out[6], -1.0f, 1.0f);
        float pull = (u_tent >= 0.0f) ? (0.25f * u_tent) : (0.80f * (-u_tent));
        float tent_str = sqrtf((float)tent_m[i] / ((float)tent_m[i] + 8.0f * hs2));
        double touch_sum = 0.0;
        double work_sum = 0.0;

        for (int j = 0; j < w->max_orgs; j++) {
            if (j == i || !w->orgs[j].alive || tot_m[j] <= 1e-6) continue;
            const CflOrg *oj = &w->orgs[j];
            float dcx = torus_delta(oj->com_wx, oi->com_wx, Nf);
            float dcy = torus_delta(oj->com_wy, oi->com_wy, Nf);
            if (dcx * dcx + dcy * dcy > (float)(T * T)) continue;
            float dk0 = oi->genome.kin_tag[0] - oj->genome.kin_tag[0];
            float dk1 = oi->genome.kin_tag[1] - oj->genome.kin_tag[1];
            if (dk0 * dk0 + dk1 * dk1 <= dkin2) continue;

            double ov_ij = 0.0;
            for (int ty = 0; ty < T; ty++) {
                int wy = (oi->oy + ty) & maskN;
                int jty = (wy - oj->oy) & maskN;
                if (jty >= T) continue;
                int irow = ty * T, jrow = jty * T;
                for (int tx = 0; tx < T; tx++) {
                    float ht = halo_tent[irow + tx];
                    if (ht <= 1e-6f) continue;
                    int wx = (oi->ox + tx) & maskN;
                    int jtx = (wx - oj->ox) & maskN;
                    if (jtx >= T) continue;
                    int jidx = jrow + jtx;
                    float mj = 0.0f;
                    for (int c = 0; c < oj->genome.n_ch; c++) {
                        if (oj->organ_expressed[c]) mj += oj->A[c][jidx];
                    }
                    if (mj > 1e-6f) ov_ij += (double)ht * (double)mj;
                }
            }
            if (ov_ij <= 1e-6) continue;
            float c_ij = (float)(ov_ij / (ov_ij + 1.5 * (double)hs2));
            touch_sum += (double)c_ij;

            float dist = sqrtf(dcx * dcx + dcy * dcy);
            if (dist > 1.5f && pull > 1e-4f) {
                float slip = 1.0f / (1.0f + 2.5f * sh_frac[j]);
                float tox_brk = 1.0f / (1.0f + 4.0f * tox_frac[j] + 0.5f * oi->pain_accum);
                double J = (double)w->p.k_grapple * (double)c_ij * (double)pull * (double)slip * (double)tox_brk * (double)tent_str * (double)dt;
                double ux = (double)(dcx / dist);
                double uy = (double)(dcy / dist);
                double msum = tot_m[i] + tot_m[j] + 1e-6;
                // Exact Newton's 3rd law inverse-mass split: M_i * dv_i + M_j * dv_j = 0!
                double di =  J * (tot_m[j] / msum);
                double dj = -J * (tot_m[i] / msum);
                gdx_acc[i] += di * ux;
                gdy_acc[i] += di * uy;
                gdx_acc[j] += dj * ux;
                gdy_acc[j] += dj * uy;
                work_sum += J;
            }
        }

        float c_reef = (w->p.enable_reef && ov_reef > 1e-6) ? (float)(ov_reef / (ov_reef + 1.5 * (double)hs2)) : 0.0f;
        oi->tent_touch = clampf((float)touch_sum + 0.6f * c_reef, 0.0f, 1.0f);
        if (c_reef > 1e-4f && u_tent > 0.05f) {
            oi->anchor_damp = 1.0f / (1.0f + 4.5f * u_tent * c_reef);
            work_sum += 0.20 * (double)u_tent * (double)c_reef * (double)dt;
        }
        if (work_sum > 1e-7) {
            double m_core = cfl_org_ch_mass(oi, 0);
            if (m_core > 1e-6) {
                double req = 0.008 * work_sum * m_core;
                if (req > 0.10 * m_core) req = 0.10 * m_core;
                float keep = (float)((m_core - req) / m_core);
                double removed = 0.0;
                float *a0 = oi->A[0];
                for (int ti = 0; ti < ttot; ti++) {
                    float old = a0[ti];
                    if (old > 0.0f) {
                        float nv = old * keep;
                        a0[ti] = nv;
                        removed += (double)(old - nv);
                    }
                }
                w->ledger.H += CFL_G_A * removed;
            }
        }
    }

    float max_g = 0.30f * w->p.max_disp;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        float gx = (float)gdx_acc[i];
        float gy = (float)gdy_acc[i];
        float g2 = gx * gx + gy * gy;
        if (g2 > max_g * max_g) {
            float sc = max_g / sqrtf(g2);
            gx *= sc; gy *= sc;
        }
        w->orgs[i].grapple_dx = gx;
        w->orgs[i].grapple_dy = gy;
    }
}

// =========================================================================
// World Chemical Diffusion (Exact Harmonic Divergence), Wisps, Washout & Reef Weathering
// =========================================================================
static void diffuse_and_washout_field(CflWorld *w, float *F, float *Fn, float D0, float lam0,
                                      double g_pot, bool is_f0, bool is_fdet) {
    const int N = w->p.N, wtot = N * N, maskN = N - 1;
    const float dt = w->p.dt, Fmax = w->p.F_max;
    const bool reef_on = w->p.enable_reef;
    const bool biomes_on = w->p.enable_biomes;
    const float gB = w->p.gamma_B_trap;

    // Precompute wisp inflow field via fast +/-3*sigma bounding-box stamping (50-100x faster on 512x512!)
    float *s_in_field = w->wtmp_re;
    if (is_f0 && w->p.enable_wisps) {
        float bg = w->p.r_bg;
        for (int i = 0; i < wtot; i++) s_in_field[i] = bg;
        float t = (float)w->step_count;
        float w_orb = 6.2831853f / w->p.wisp_orbit_period;
        float w_blm = 6.2831853f / w->p.wisp_bloom_period;
        float r_orb = w->p.wisp_orbit_r;
        float Nf = (float)N;
        float sig = w->p.wisp_sigma;
        float inv2sw2 = 1.0f / (2.0f * sig * sig);
        float max_r2 = 9.0f * sig * sig;
        int rad = (int)ceilf(3.0f * sig);
        bool grace = (w->step_count <= 1600);
        for (int m = 0; m < w->n_wisps; m++) {
            float amp = 0.0f;
            float r_use = r_orb;
            float w_use = w_orb;
            if (w->wisp_cradle[m]) {
                // Permanent nursery cradles: r=15, 2x orbit speed, 1.15x amp -> steady C=1 nursery
                // continuously budding mutations, while >90% outer wisps (r=22, period=1400) force swimming!
                amp = 1.15f * w->p.wisp_amp;
                r_use = 15.0f;
                w_use = 2.0f * w_orb;
            } else if (grace) {
                amp = 0.75f * w->p.wisp_amp;
            } else if (sinf(w_blm * t + w->wisp_phi[m]) >= 0.25f) {
                amp = w->p.wisp_amp;
            }
            if (amp <= 0.0f) continue;
            float cx = wrap_pos(w->wisp_x0[m] + r_use * cosf(w_use * t + w->wisp_psi[m]), Nf);
            float cy = wrap_pos(w->wisp_y0[m] + r_use * sinf(w_use * t + w->wisp_psi[m]), Nf);
            int ix0 = (int)floorf(cx), iy0 = (int)floorf(cy);
            for (int dy = -rad; dy <= rad; dy++) {
                int wy = (iy0 + dy) & maskN;
                float ddy = torus_delta((float)wy, cy, Nf);
                float dy2 = ddy * ddy;
                if (dy2 >= max_r2) continue;
                float *row = s_in_field + wy * N;
                for (int dx = -rad; dx <= rad; dx++) {
                    int wx = (ix0 + dx) & maskN;
                    float ddx = torus_delta((float)wx, cx, Nf);
                    float r2 = ddx * ddx + dy2;
                    if (r2 < max_r2) {
                        row[wx] += amp * expf(-r2 * inv2sw2);
                    }
                }
            }
        }
    }

    for (int y = 0; y < N; y++) {
        int ym = (y - 1) & maskN, yp = (y + 1) & maskN;
        for (int x = 0; x < N; x++) {
            int xm = (x - 1) & maskN, xp = (x + 1) & maskN;
            int wi = y * N + x;
            float fv = F[wi];
            bool trap_f = (reef_on && !is_f0); // Reefs retain biological metabolites (F1/Fdet) while staying porous to abiotic F0!
            float d_c = trap_f ? (D0 / (1.0f + gB * w->B[wi])) : D0;
            float d_e = trap_f ? (D0 / (1.0f + gB * w->B[y * N + xp])) : D0;
            float d_w = trap_f ? (D0 / (1.0f + gB * w->B[y * N + xm])) : D0;
            float d_n = trap_f ? (D0 / (1.0f + gB * w->B[ym * N + x])) : D0;
            float d_s = trap_f ? (D0 / (1.0f + gB * w->B[yp * N + x])) : D0;

            // Exact conservative face-averaged divergence form: sum(div) == 0!
            float flux = 0.5f * (d_c + d_e) * (F[y * N + xp] - fv)
                       + 0.5f * (d_c + d_w) * (F[y * N + xm] - fv)
                       + 0.5f * (d_c + d_s) * (F[yp * N + x] - fv)
                       + 0.5f * (d_c + d_n) * (F[ym * N + x] - fv);
            float f_new = fv + dt * flux;

            // Abiotic inflow (strictly on F0, with mild seasonal Shallows<->Trench upwelling tilt
            // + Phase 2 aperiodic shocks: opposite-quadrant bloom during SHOCK_BLEACH,
            //   iso-energetic F1/Fdet marine-snow redirection during SHOCK_UPWELL!)
            if (is_f0) {
                int sh_q = -1;
                int sh_t = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                                          w->p.shock_period, w->p.shock_dur, &sh_q);
                float s_in = w->p.enable_wisps ? s_in_field[wi] : w->p.r_F_uniform;
                if (w->p.enable_wisps && biomes_on) {
                    s_in += 0.00012f * w->w_shallows[wi]; // Photic Shallows shelf baseline -> genuine living coral reef niche!
                    float seas = sinf(6.2831853f * (float)w->step_count / 28000.0f);
                    s_in *= (1.0f + 0.22f * seas * (w->w_shallows[wi] - w->w_trench[wi]));
                    if (sh_t == SHOCK_BLEACH && sh_q >= 0) {
                        int halfN = N / 2;
                        int pq = ((x >= halfN) ? 1 : 0) | ((y >= halfN) ? 2 : 0);
                        if (pq == (sh_q ^ 3)) s_in *= 1.35f; // Opposite quadrant F0 bloom drives coral migration!
                    }
                    if (s_in < 0.0f) s_in = 0.0f;
                }
                float headroom = Fmax - f_new;
                if (headroom > 0.0f) {
                    float dF_in = fminf(headroom, s_in * headroom * dt);
                    if (sh_t == SHOCK_UPWELL && w->p.enable_cascade && biomes_on && w->p.upwell_frac > 0.0f) {
                        float w_up = clampf(w->w_trench[wi] + 0.50f * w->w_gyre[wi], 0.0f, 1.0f);
                        float frac_redir = clampf(w->p.upwell_frac * w_up, 0.0f, 0.65f); // Always keep >=35% F0!
                        float dF0_keep = dF_in * (1.0f - frac_redir);
                        double e_redir = CFL_G_F0 * (double)(dF_in - dF0_keep);
                        f_new += dF0_keep;
                        w->ledger.I += CFL_G_F0 * (double)dF0_keep;
                        // Iso-energetic split: 60% -> F1, 40% -> Fdet (strictly ledger-accounted!)
                        float add_f1 = (float)(0.60 * e_redir / CFL_G_F1);
                        float add_fd = (float)(0.40 * e_redir / CFL_G_FDET);
                        float h1 = Fmax - w->F1[wi];
                        if (h1 > 0.0f) {
                            float a1 = fminf(h1, add_f1);
                            w->F1[wi] += a1;
                            w->ledger.I += CFL_G_F1 * (double)a1;
                        }
                        float hd = Fmax - w->Fdet[wi];
                        if (hd > 0.0f) {
                            float ad = fminf(hd, add_fd);
                            w->Fdet[wi] += ad;
                            w->ledger.I += CFL_G_FDET * (double)ad;
                        }
                    } else {
                        f_new += dF_in;
                        w->ledger.I += g_pot * (double)dF_in;
                    }
                }
            }

            // Washout -> Sink S (porous coral boundary-layer retention on F1/Fdet ONLY, strictly conserving energy/mass)
            float lam_eff = lam0;
            if (trap_f) {
                lam_eff /= (1.0f + 2.0f * w->B[wi]);
            }
            if (is_fdet && biomes_on) {
                lam_eff *= (1.0f - 0.55f * w->w_trench[wi]); // 0.45x in Trench
            }
            if (f_new > 0.0f && lam_eff > 0.0f) {
                float d_wash = fminf(f_new, lam_eff * f_new * dt);
                f_new -= d_wash;
                w->ledger.S += g_pot * (double)d_wash;
            }

            // Stoichiometric cap clipping -> Sink S (weighted by g_pot!)
            if (f_new > Fmax) {
                w->ledger.S += g_pot * (double)(f_new - Fmax);
                f_new = Fmax;
            } else if (f_new < 0.0f) {
                w->ledger.S += g_pot * (double)f_new; // Shouldn't trigger under CFL
                f_new = 0.0f;
            }
            Fn[wi] = f_new;
        }
    }
    memcpy(F, Fn, (size_t)wtot * sizeof(float));
}

static void world_step_fields_and_reef(CflWorld *w) {
    if (w->p.enable_food) {
        diffuse_and_washout_field(w, w->F0, w->F0_next, w->p.D_F0, w->p.lam_F0, CFL_G_F0, true, false);
        if (w->p.enable_cascade) {
            diffuse_and_washout_field(w, w->F1, w->F1_next, w->p.D_F1, w->p.lam_F1, CFL_G_F1, false, false);
        }
        diffuse_and_washout_field(w, w->Fdet, w->Fdet_next, w->p.D_Fdet, w->p.lam_Fdet, CFL_G_FDET, false, true);
    }

    if (w->p.enable_reef) {
        int N = w->p.N, wtot = N * N, halfN = N / 2;
        float dt = w->p.dt, Bmax = w->p.B_max, Bcrit = w->p.B_crit;
        bool biomes_on = w->p.enable_biomes;
        int sh_q = -1;
        int sh_t = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                                  w->p.shock_period, w->p.shock_dur, &sh_q);
        bool bleach_active = (sh_t == SHOCK_BLEACH) ||
                             (w->p.enable_bleaching && w->p.bleach_period > 0 &&
                              (w->step_count % w->p.bleach_period) < w->p.bleach_dur);
        int bleach_q = (sh_t == SHOCK_BLEACH) ? sh_q :
                       (bleach_active ? ((w->step_count / w->p.bleach_period) & 3) : -1);
        float bleach_mult = (w->p.bleach_mult > 1.0f) ? w->p.bleach_mult : 5.5f;
        for (int wi = 0; wi < wtot; wi++) {
            float bv = w->B[wi];
            if (bv > Bmax) {
                w->ledger.S += CFL_G_B * (double)(bv - Bmax);
                bv = Bmax;
            }
            if (bv > 1e-8f) {
                float w_erode = biomes_on ? (0.45f * w->w_shallows[wi] + 4.00f * w->w_gyre[wi] + 3.00f * w->w_trench[wi]) : 1.0f;
                if (bleach_active) {
                    int x = wi & (N - 1), y = wi / N;
                    int pq = ((x >= halfN) ? 1 : 0) | ((y >= halfN) ? 2 : 0);
                    if (pq == bleach_q) w_erode *= bleach_mult;
                }
                float lam = w_erode * ((bv < Bcrit) ? w->p.lam_B_crumb : (w->p.lam_B_reef * (1.0f + 0.5f * bv)));
                float dB = fminf(bv, lam * bv * dt);
                bv -= dB;
                // Strictly 100% to Heat H (ZERO detritus subsidy — prevents rock-eating loops!)
                w->ledger.H += CFL_G_B * (double)dB;
            } else if (bv > 0.0f) {
                w->ledger.S += CFL_G_B * (double)bv;
                bv = 0.0f;
            }
            w->B[wi] = bv;
        }
    }

    // Phase 2: Toxin / Squid-Ink Plume conservative diffusion, Winner-Take-All kin-tag propagation & fast 100%->Heat decay!
    if (w->p.enable_toxin) {
        int N = w->p.N, wtot = N * N, maskN = N - 1;
        float dt = w->p.dt, D0 = w->p.D_tox, lam0 = w->p.lam_tox;
        float Tmax = (w->p.tox_max > 0.0f) ? w->p.tox_max : 1.0f;
        const float *T = w->T, *Tk0 = w->T_k0, *Tk1 = w->T_k1;
        float *Tn = w->T_next, *Tk0n = w->T_k0_next, *Tk1n = w->T_k1_next;
        for (int y = 0; y < N; y++) {
            int ym = (y - 1) & maskN, yp = (y + 1) & maskN;
            for (int x = 0; x < N; x++) {
                int xm = (x - 1) & maskN, xp = (x + 1) & maskN;
                int wi = y * N + x;
                int ie = y * N + xp, iw = y * N + xm, is = yp * N + x, in_ = ym * N + x;
                float tc = T[wi], te = T[ie], tw = T[iw], ts = T[is], tn = T[in_];
                float flux = D0 * ((te - tc) + (tw - tc) + (ts - tc) + (tn - tc));
                float t_new = tc + dt * flux;

                // Winner-take-all kin-tag propagation: largest positive source contributor owns the pixel's tag!
                float best_w = tc;
                float best_k0 = Tk0[wi], best_k1 = Tk1[wi];
                float fe = dt * D0 * te; if (fe > best_w) { best_w = fe; best_k0 = Tk0[ie]; best_k1 = Tk1[ie]; }
                float fw = dt * D0 * tw; if (fw > best_w) { best_w = fw; best_k0 = Tk0[iw]; best_k1 = Tk1[iw]; }
                float fs = dt * D0 * ts; if (fs > best_w) { best_w = fs; best_k0 = Tk0[is]; best_k1 = Tk1[is]; }
                float fn = dt * D0 * tn; if (fn > best_w) { best_w = fn; best_k0 = Tk0[in_]; best_k1 = Tk1[in_]; }

                if (t_new > 1e-8f) {
                    float d_dec = fminf(t_new, lam0 * t_new * dt);
                    t_new -= d_dec;
                    w->ledger.H += CFL_G_TOX * (double)d_dec; // Strictly 100% -> Heat H!
                } else if (t_new > 0.0f) {
                    w->ledger.H += CFL_G_TOX * (double)t_new;
                    t_new = 0.0f;
                } else if (t_new < 0.0f) {
                    w->ledger.S += CFL_G_TOX * (double)t_new;
                    t_new = 0.0f;
                }
                if (t_new > Tmax) {
                    w->ledger.S += CFL_G_TOX * (double)(t_new - Tmax);
                    t_new = Tmax;
                }
                Tn[wi] = t_new;
                Tk0n[wi] = (t_new > 1e-8f) ? best_k0 : 0.0f;
                Tk1n[wi] = (t_new > 1e-8f) ? best_k1 : 0.0f;
            }
        }
        memcpy(w->T, Tn, (size_t)wtot * sizeof(float));
        memcpy(w->T_k0, Tk0n, (size_t)wtot * sizeof(float));
        memcpy(w->T_k1, Tk1n, (size_t)wtot * sizeof(float));
    }
}

// =========================================================================
// Bookkeeping: Death Partition, D33 Senescence, Severed Debris, Zygote Budding
// =========================================================================
static void kill_org_conservative(CflWorld *w, CflOrg *org, bool is_senescence) {
    const int T = CFL_TILE_SIZE, N = w->p.N, maskN = N - 1;
    const bool reef_on = w->p.enable_reef;
    const float Fmax = w->p.F_max, Bmax = w->p.B_max;

    for (int c = 0; c < org->genome.n_ch; c++) {
        if (!org->A[c]) continue;
        bool is_sh = (org->genome.organs[c].type == ORG_SHELL);
        float *ac = org->A[c];
        for (int ty = 0; ty < T; ty++) {
            int wy = (org->oy + ty) & maskN;
            float *fdr = w->Fdet + wy * N;
            float *br  = w->B + wy * N;
            for (int tx = 0; tx < T; tx++) {
                float m = ac[ty * T + tx];
                if (m <= 0.0f) continue;
                ac[ty * T + tx] = 0.0f;
                double e_m = CFL_G_A * (double)m;
                if (is_senescence || !w->p.enable_food) {
                    // D33 Senescence-to-Sink: 100% strictly to Sink S!
                    w->ledger.S += e_m;
                } else {
                    int wx = (org->ox + tx) & maskN;
                    // Exact 100% partition per channel!
                    if (is_sh && reef_on) {
                        // Shell: 30% B, 40% F_det, 30% H (prevents dead-shell concrete lock-in)
                        float add_b = (float)(0.30 * e_m / CFL_G_B);
                        float nb = br[wx] + add_b;
                        if (nb > Bmax) { w->ledger.S += CFL_G_B * (double)(nb - Bmax); nb = Bmax; }
                        br[wx] = nb;

                        float add_f = (float)(0.40 * e_m / CFL_G_FDET);
                        float nf = fdr[wx] + add_f;
                        if (nf > Fmax) { w->ledger.S += CFL_G_FDET * (double)(nf - Fmax); nf = Fmax; }
                        fdr[wx] = nf;

                        w->ledger.H += 0.30 * e_m;
                    } else {
                        // Non-shell: 70% F_det, 30% H
                        float add_f = (float)(0.70 * e_m / CFL_G_FDET);
                        float nf = fdr[wx] + add_f;
                        if (nf > Fmax) { w->ledger.S += CFL_G_FDET * (double)(nf - Fmax); nf = Fmax; }
                        fdr[wx] = nf;

                        w->ledger.H += 0.30 * e_m;
                    }
                }
            }
        }
    }
    org->alive = false;
}

static bool promote_mitosis_component(CflWorld *w, int parent_slot, int *assign_buf,
                                      int best_k, float sep_x, float sep_y) {
    CflOrg *org = &w->orgs[parent_slot];
    const int T = CFL_TILE_SIZE, ttot = T * T;
    int free_slot = -1;
    for (int s = 0; s < w->max_orgs; s++) {
        if (!w->orgs[s].alive) { free_slot = s; break; }
    }
    if (free_slot < 0) {
        w->slot_overflows++;
        return false;
    }

    CflGenome dg = org->genome;
    if (w->p.enable_recomb && cfl_rand01(&w->rng) < w->p.p_recomb) {
        int mate_slot = -1, n_cand = 0;
        float r2_max = w->p.r_mate * w->p.r_mate;
        float dk2_max = w->p.delta_kin * w->p.delta_kin;
        float Nf = (float)w->p.N;
        for (int j = 0; j < w->max_orgs; j++) {
            if (j == parent_slot || !w->orgs[j].alive) continue;
            const CflOrg *m = &w->orgs[j];
            if (m->age < w->p.T_mat || m->last_mass < 0.70f * m->peak_mass) continue;
            float dx = torus_delta(m->com_wx, org->com_wx, Nf);
            float dy = torus_delta(m->com_wy, org->com_wy, Nf);
            if (dx * dx + dy * dy > r2_max) continue;
            float dk0 = m->genome.kin_tag[0] - org->genome.kin_tag[0];
            float dk1 = m->genome.kin_tag[1] - org->genome.kin_tag[1];
            if (dk0 * dk0 + dk1 * dk1 > dk2_max) continue;
            n_cand++;
            if (cfl_rand01(&w->rng) < (1.0f / (float)n_cand)) mate_slot = j;
        }
        if (mate_slot >= 0) {
            cfl_recombine_genomes(&org->genome, &w->orgs[mate_slot].genome, &dg, &w->rng);
            w->total_recomb++;
        }
    }
    if (w->p.enable_mutation) {
        cfl_mutate_genome(&dg, &w->p, &w->rng);
    }

    int dslot = cfl_spawn_empty(w, &dg, org->ox, org->oy, org->id, org->generation + 1);
    if (dslot < 0) return false;
    CflOrg *d = &w->orgs[dslot];
    d->founder_id  = org->founder_id;
    d->lineage_tag = org->lineage_tag;

    int ch_map[CFL_MAX_CH];
    bool d_used[CFL_MAX_CH];
    for (int c = 0; c < CFL_MAX_CH; c++) { ch_map[c] = 0; d_used[c] = false; }
    d_used[0] = true;
    if (w->p.pde_mitosis_mode == 0) {
        for (int pc = 1; pc < org->genome.n_ch; pc++) {
            CflOrganType pt = org->genome.organs[pc].type;
            for (int dc = 1; dc < d->genome.n_ch; dc++) {
                if (!d_used[dc] && d->genome.organs[dc].type == pt) {
                    ch_map[pc] = dc;
                    d_used[dc] = true;
                    d->organ_expressed[dc] = true;
                    d->organ_age[dc] = w->p.T_diff;
                    break;
                }
            }
        }
    }

    float keep = 1.0f - w->p.bud_heat_tax;
    double cut_total = 0.0, kept_total = 0.0;
    for (int idx = 0; idx < ttot; idx++) {
        if (assign_buf[idx] != best_k) continue;
        for (int pc = 0; pc < org->genome.n_ch; pc++) {
            if (!org->A[pc]) continue;
            float v = org->A[pc][idx];
            if (v <= 0.0f) continue;
            org->A[pc][idx] = 0.0f;
            cut_total += (double)v;
            float vd = v * keep;
            int dc = (w->p.pde_mitosis_mode == 0) ? ch_map[pc] : 0;
            d->A[dc][idx] += vd;
            kept_total += (double)vd;
        }
        assign_buf[idx] = -2;
    }
    w->ledger.H += CFL_G_A * (cut_total - kept_total);

    float sep_n = sqrtf(sep_x * sep_x + sep_y * sep_y);
    if (sep_n > 1e-4f) {
        d->embryo_axis_x = sep_x / sep_n;
        d->embryo_axis_y = sep_y / sep_n;
    }
    cfl_recenter_org(w, d);
    update_org_kinematics(w, d, false);
    float dm = (float)cfl_org_mass(d);
    d->last_mass = dm; d->peak_mass = dm; d->prev_total_mass = dm;
    d->bud_cooldown = w->p.bud_cooldown_steps;

    cfl_recenter_org(w, org);
    update_org_kinematics(w, org, false);
    float pm = (float)cfl_org_mass(org);
    org->last_mass = pm; org->prev_total_mass = pm;
    org->peak_mass = fmaxf(pm, 0.75f * org->peak_mass);
    org->bud_cooldown = w->p.bud_cooldown_steps;
    org->detach_steps = 0;
    org->clean_steps = 0;
    w->total_births++;
    w->total_mitosis++;
    return true;
}

static void dissolve_detached_debris(CflWorld *w, int parent_slot, int L) {
    CflOrg *org = &w->orgs[parent_slot];
    const int T = CFL_TILE_SIZE, ttot = T * T, maskT = T - 1;
    const int N = w->p.N, maskN = N - 1;
    const int bband = 6;
    // Low 0.03 bridge threshold ensures peripheral organs (e.g. anterior EyeSpot) and outer
    // 2-ring halos are not falsely severed while separating genuinely fissioned lobes.
    const float thresh = 0.02f;
    static const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy8[8] = {-1,-1,-1,  0, 0,  1, 1, 1};

    int *labels = w->debris_labels;
    int *queue  = w->debris_queue;
    float *m_tot_px = w->scratch[0].M_own;
    double total_org_mass = 0.0;
    for (int i = 0; i < ttot; i++) {
        labels[i] = -1;
        float mt = 0.0f;
        for (int c = 0; c < org->genome.n_ch; c++) if (org->organ_expressed[c]) mt += org->A[c][i];
        m_tot_px[i] = mt;
        total_org_mass += (double)mt;
    }

    const double two_pi_T = 2.0 * M_PI / (double)T;
    double cos_t[CFL_TILE_SIZE], sin_t[CFL_TILE_SIZE];
    for (int i = 0; i < T; i++) {
        cos_t[i] = cos((double)i * two_pi_T);
        sin_t[i] = sin((double)i * two_pi_T);
    }

    double comp_core[64], comp_mass[64], comp_cx[64], comp_sx[64], comp_cy[64], comp_sy[64];
    float  comp_peak[64], comp_tx[64], comp_ty[64];
    bool   comp_border[64];
    int n_comp = 0;
    for (int y = 0; y < T; y++) {
        for (int x = 0; x < T; x++) {
            int idx = y * T + x;
            if (labels[idx] >= 0 || m_tot_px[idx] <= thresh) continue;
            int cid = (n_comp < 64) ? n_comp++ : 63;
            if (cid == n_comp - 1) {
                comp_core[cid] = 0.0; comp_mass[cid] = 0.0; comp_peak[cid] = 0.0f;
                comp_cx[cid] = 0.0; comp_sx[cid] = 0.0; comp_cy[cid] = 0.0; comp_sy[cid] = 0.0;
                comp_border[cid] = false;
            }
            int qh = 0, qt = 0;
            labels[idx] = cid; queue[qt++] = idx;
            while (qh < qt) {
                int cur = queue[qh++];
                int cy = cur / T, cx = cur % T;
                double mv = (double)m_tot_px[cur];
                comp_mass[cid] += mv;
                comp_core[cid] += (double)org->A[0][cur];
                if (m_tot_px[cur] > comp_peak[cid]) comp_peak[cid] = m_tot_px[cur];
                comp_cx[cid] += mv * cos_t[cx];
                comp_sx[cid] += mv * sin_t[cx];
                comp_cy[cid] += mv * cos_t[cy];
                comp_sy[cid] += mv * sin_t[cy];
                if (cx < bband || cx >= T - bband || cy < bband || cy >= T - bband) comp_border[cid] = true;
                for (int d = 0; d < 8; d++) {
                    int nx = (cx + dx8[d]) & maskT, ny = (cy + dy8[d]) & maskT;
                    int ni = ny * T + nx;
                    if (labels[ni] >= 0 || m_tot_px[ni] <= thresh) continue;
                    labels[ni] = cid; queue[qt++] = ni;
                }
            }
        }
    }
    // -------------------------------------------------------------------------
    // v3.1a Core-Neck Voronoi Fission Pass (A[0] > 0.07f) BEFORE 0.02f halo pass:
    // Separates genuinely distinct Core bodies even across faint 0.03 halos while
    // keeping peripheral organs (EyeSpot/Shell/Fin) attached via nearest-Core Voronoi!
    // Allows emergency adult separation when overstuffed > 1.75 * M_cap(R) during cooldown.
    // -------------------------------------------------------------------------
    if (w->p.enable_pde_mitosis) {
        float hs_mit = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        float R_scl_m = fmaxf(8.0f, clampf(org->genome.R, 7.0f, 15.0f)) / 8.0f;
        double m_cap_Rm = 135.0 * (double)(R_scl_m * R_scl_m) * (double)(hs_mit * hs_mit);
        bool normal_ready = (org->age >= w->p.T_mat && org->bud_cooldown == 0);
        bool emerg_ready  = (total_org_mass > 1.75 * m_cap_Rm);
        if (normal_ready || emerg_ready) {
            const float c_thresh = 0.07f;
            int clab[CFL_TILE_SIZE * CFL_TILE_SIZE];
            for (int i = 0; i < ttot; i++) clab[i] = -1;
            double cc_core[32], cc_cx[32], cc_sx[32], cc_cy[32], cc_sy[32];
            float  cc_tx[32], cc_ty[32], cc_pk[32];
            int n_cc = 0;
            for (int y = 0; y < T; y++) {
                for (int x = 0; x < T; x++) {
                    int idx = y * T + x;
                    if (clab[idx] >= 0 || org->A[0][idx] <= c_thresh) continue;
                    int cid = (n_cc < 32) ? n_cc++ : 31;
                    if (cid == n_cc - 1) {
                        cc_core[cid] = 0.0; cc_cx[cid] = 0.0; cc_sx[cid] = 0.0;
                        cc_cy[cid] = 0.0; cc_sy[cid] = 0.0; cc_pk[cid] = 0.0f;
                    }
                    int qh = 0, qt = 0;
                    clab[idx] = cid; queue[qt++] = idx;
                    while (qh < qt) {
                        int cur = queue[qh++];
                        int cy = cur / T, cx = cur % T;
                        float cv = org->A[0][cur];
                        cc_core[cid] += (double)cv;
                        if (cv > cc_pk[cid]) cc_pk[cid] = cv;
                        cc_cx[cid] += (double)cv * cos_t[cx];
                        cc_sx[cid] += (double)cv * sin_t[cx];
                        cc_cy[cid] += (double)cv * cos_t[cy];
                        cc_sy[cid] += (double)cv * sin_t[cy];
                        for (int d = 0; d < 8; d++) {
                            int nx = (cx + dx8[d]) & maskT, ny = (cy + dy8[d]) & maskT;
                            int ni = ny * T + nx;
                            if (clab[ni] >= 0 || org->A[0][ni] <= c_thresh) continue;
                            clab[ni] = cid; queue[qt++] = ni;
                        }
                    }
                }
            }
            if (n_cc >= 2) {
                for (int k = 0; k < n_cc; k++) {
                    double ax = atan2(cc_sx[k], cc_cx[k]); if (ax < 0.0) ax += 2.0 * M_PI;
                    double ay = atan2(cc_sy[k], cc_cy[k]); if (ay < 0.0) ay += 2.0 * M_PI;
                    cc_tx[k] = (float)(ax / two_pi_T);
                    cc_ty[k] = (float)(ay / two_pi_T);
                }
                int main_cc = 0;
                for (int k = 1; k < n_cc; k++) {
                    if (cc_core[k] > cc_core[main_cc]) main_cc = k;
                }
                double cc_tot[32];
                for (int k = 0; k < n_cc; k++) cc_tot[k] = 0.0;
                int v_assign[CFL_TILE_SIZE * CFL_TILE_SIZE];
                for (int y = 0; y < T; y++) {
                    for (int x = 0; x < T; x++) {
                        int idx = y * T + x;
                        float mt = m_tot_px[idx];
                        if (mt <= 0.0f) { v_assign[idx] = -1; continue; }
                        int best = clab[idx];
                        if (best < 0) {
                            float best_d2 = 1e30f;
                            for (int k = 0; k < n_cc; k++) {
                                float dx = torus_delta((float)x, cc_tx[k], (float)T);
                                float dy = torus_delta((float)y, cc_ty[k], (float)T);
                                float d2 = dx * dx + dy * dy;
                                if (d2 < best_d2) { best_d2 = d2; best = k; }
                            }
                        }
                        v_assign[idx] = best;
                        if (best >= 0) cc_tot[best] += (double)mt;
                    }
                }
                double min_m   = (double)w->p.bud_m_min;
                double min_rat = (double)w->p.mitosis_min_ratio * total_org_mass;
                if (min_rat > 1.8 * min_m) min_rat = 1.8 * min_m;
                double min_req = (min_m > min_rat) ? min_m : min_rat;
                if (!normal_ready && emerg_ready && min_req < 1.8 * min_m) min_req = 1.8 * min_m;
                double min_core = (!normal_ready && emerg_ready) ? (0.50 * min_m) : (0.35 * min_m);
                float min_sep = w->p.mitosis_min_sep_R * org->genome.R * hs_mit;
                if (cc_tot[main_cc] >= min_req && cc_core[main_cc] >= min_core) {
                    int best_k = -1;
                    for (int k = 0; k < n_cc; k++) {
                        if (k == main_cc) continue;
                        if (cc_pk[k] < 0.14f) continue;
                        if (cc_tot[k] < min_req || cc_core[k] < min_core) continue;
                        float dtx = torus_delta(cc_tx[k], cc_tx[main_cc], (float)T);
                        float dty = torus_delta(cc_ty[k], cc_ty[main_cc], (float)T);
                        if (sqrtf(dtx * dtx + dty * dty) < min_sep) continue;
                        if (best_k < 0 || cc_tot[k] > cc_tot[best_k]) best_k = k;
                    }
                    if (best_k >= 0) {
                        float sep_x = torus_delta(cc_tx[best_k], cc_tx[main_cc], (float)T);
                        float sep_y = torus_delta(cc_ty[best_k], cc_ty[main_cc], (float)T);
                        if (promote_mitosis_component(w, parent_slot, v_assign, best_k, sep_x, sep_y)) {
                            return;
                        }
                    }
                }
            }
        }
    }

    if (n_comp <= 1) { org->detach_steps = 0; return; }

    for (int k = 0; k < n_comp; k++) {
        double ax = atan2(comp_sx[k], comp_cx[k]); if (ax < 0.0) ax += 2.0 * M_PI;
        double ay = atan2(comp_sy[k], comp_cy[k]); if (ay < 0.0) ay += 2.0 * M_PI;
        comp_tx[k] = (float)(ax / two_pi_T);
        comp_ty[k] = (float)(ay / two_pi_T);
    }

    // Main body = component with largest Core mass (tie-break by total mass)
    int main_c = 0;
    for (int k = 1; k < n_comp; k++) {
        if (comp_core[k] > comp_core[main_c] + 1e-6 ||
            (fabs(comp_core[k] - comp_core[main_c]) <= 1e-6 && comp_mass[k] > comp_mass[main_c])) {
            main_c = k;
        }
    }

    // -------------------------------------------------------------------------
    // Physical Flow-Lenia PDE Mitosis (v2.0): promote a genuine fissioned twin!
    // All 4 anti-exploit guards: (1) mass/ratio/Core floor, (2) hysteresis +
    // COM sep >= 1.5*R + age/cooldown, (3) full genome heritability, (4) exact
    // 10% heat tax + conservative debris closure.
    // -------------------------------------------------------------------------
    if (w->p.enable_pde_mitosis && org->age >= w->p.T_mat && org->bud_cooldown == 0) {
        double min_m   = (double)w->p.bud_m_min;
        double min_rat = (double)w->p.mitosis_min_ratio * total_org_mass;
        if (min_rat > 1.8 * min_m) min_rat = 1.8 * min_m;
        double min_req = (min_m > min_rat) ? min_m : min_rat;
        float hs_mit = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        float  min_sep = w->p.mitosis_min_sep_R * org->genome.R * hs_mit;

        // Check main body stays viable after fission, then find best qualifying daughter component
        if (comp_mass[main_c] >= min_req && comp_core[main_c] >= 0.35 * min_m) {
            int best_k = -1;
            for (int k = 0; k < n_comp; k++) {
                if (k == main_c) continue;
                if (comp_peak[k] < 0.12f) continue; // Hysteresis peak check (ignore faint halo)
                if (comp_mass[k] < min_req) continue;
                if (comp_core[k] < 0.35 * min_m) continue;
                float dtx = torus_delta(comp_tx[k], comp_tx[main_c], (float)T);
                float dty = torus_delta(comp_ty[k], comp_ty[main_c], (float)T);
                if (sqrtf(dtx * dtx + dty * dty) < min_sep) continue;
                if (best_k < 0 || comp_mass[k] > comp_mass[best_k]) best_k = k;
            }
            if (best_k >= 0) {
                float sep_x = torus_delta(comp_tx[best_k], comp_tx[main_c], (float)T);
                float sep_y = torus_delta(comp_ty[best_k], comp_ty[main_c], (float)T);
                if (promote_mitosis_component(w, parent_slot, labels, best_k, sep_x, sep_y)) {
                    comp_mass[best_k] = 0.0;
                }
            }
        }
    }

    // Dissolve any remaining non-viable detached fragments conservatively to 70% Fdet + 30% H
    // Trace < 1.5 wake dust specks dissolve conservatively at border without triggering organ-tear detach_steps!
    // Co-centered concentric outer halos / proximate anterior organs (< 0.52*R from main_c COM, off border) are NOT severed debris!
    float hs_deb = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float co_rad = 0.80f * org->genome.R * hs_deb;
    double bcx = 0.0, bsx = 0.0, bcy = 0.0, bsy = 0.0;
    for (int k = 0; k < n_comp; k++) {
        if (comp_mass[k] <= 0.0) continue;
        bcx += comp_cx[k]; bsx += comp_sx[k];
        bcy += comp_cy[k]; bsy += comp_sy[k];
    }
    double bax = atan2(bsx, bcx); if (bax < 0.0) bax += 2.0 * M_PI;
    double bay = atan2(bsy, bcy); if (bay < 0.0) bay += 2.0 * M_PI;
    float body_tx = (float)(bax / two_pi_T), body_ty = (float)(bay / two_pi_T);
    bool has_real_debris = false;
    bool has_trace_dust = false;
    for (int k = 0; k < n_comp; k++) {
        if (k == main_c || comp_mass[k] <= 0.0) continue;
        if (!comp_border[k]) {
            float dtx = torus_delta(comp_tx[k], comp_tx[main_c], (float)T);
            float dty = torus_delta(comp_ty[k], comp_ty[main_c], (float)T);
            float bdx = torus_delta(comp_tx[k], body_tx, (float)T);
            float bdy = torus_delta(comp_ty[k], body_ty, (float)T);
            if (dtx * dtx + dty * dty < co_rad * co_rad || bdx * bdx + bdy * bdy < co_rad * co_rad) {
                comp_mass[k] = 0.0;
                continue;
            }
        }
        if (comp_mass[k] >= 1.5) has_real_debris = true;
        else has_trace_dust = true;
    }
    if (!has_real_debris) org->detach_steps = 0;
    if (!has_real_debris && !has_trace_dust) return;

    if (has_real_debris) org->detach_steps += L;
    bool dissolve_all_detached = (org->detach_steps >= 40);

    for (int k = 0; k < n_comp; k++) {
        if (k == main_c || comp_mass[k] <= 0.0) continue;
        bool is_trace = (comp_mass[k] < 1.5);
        if (comp_border[k] || (!is_trace && dissolve_all_detached) || (is_trace && comp_mass[k] < 0.8)) {
            for (int idx = 0; idx < ttot; idx++) {
                if (labels[idx] != k) continue;
                int tx = idx % T, ty = idx / T;
                int wx = (org->ox + tx) & maskN, wy = (org->oy + ty) & maskN;
                int wi = wy * N + wx;
                double m_rem = 0.0;
                for (int c = 0; c < org->genome.n_ch; c++) {
                    if (!org->A[c]) continue;
                    m_rem += (double)org->A[c][idx];
                    org->A[c][idx] = 0.0f;
                }
                if (m_rem > 0.0) {
                    double e_m = CFL_G_A * m_rem;
                    if (w->p.enable_food) {
                        float add_f = (float)(0.70 * e_m / CFL_G_FDET);
                        float nf = w->Fdet[wi] + add_f;
                        if (nf > w->p.F_max) { w->ledger.S += CFL_G_FDET * (double)(nf - w->p.F_max); nf = w->p.F_max; }
                        w->Fdet[wi] = nf;
                        w->ledger.H += 0.30 * e_m;
                    } else {
                        w->ledger.S += e_m;
                    }
                }
            }
        }
    }
    if (dissolve_all_detached) org->detach_steps = 0;
}

static void attempt_zygote_bud(CflWorld *w, int parent_slot) {
    CflOrg *parent = &w->orgs[parent_slot];
    if (!w->p.enable_budding || parent->age < w->p.T_mat || parent->bud_cooldown > 0) return;

    double m_tot = cfl_org_mass(parent);
    float hs_bud = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float m_bud_eff = parent->genome.bud_mass_thresh * hs_bud * hs_bud * (1.0f - 0.25f * parent->nn_out[4]);
    float min_trig = 2.2f * w->p.bud_m_min;
    if (m_bud_eff < min_trig) m_bud_eff = min_trig;
    if (m_tot < (double)m_bud_eff) return;

    // Check free slot before pinching
    int free_slot = -1;
    for (int s = 0; s < w->max_orgs; s++) {
        if (!w->orgs[s].alive) { free_slot = s; break; }
    }
    if (free_slot < 0) { w->slot_overflows++; return; }

    // Exact mass-conserving pinch
    double m_pinch = clampf((float)(parent->genome.bud_frac * m_tot), w->p.bud_m_min, (float)(0.45 * m_tot));
    double m_core = cfl_org_ch_mass(parent, 0);
    const int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    double actual_pinched = 0.0;

    if (m_core >= 1.15 * m_pinch) {
        float keep = (float)((m_core - m_pinch) / m_core);
        float *a0 = parent->A[0];
        for (int i = 0; i < ttot; i++) {
            float old = a0[i];
            if (old > 0.0f) {
                float nv = old * keep;
                a0[i] = nv;
                actual_pinched += (double)(old - nv);
            }
        }
    } else {
        // Draw proportionally across all active channels so Core never collapses
        float keep = (float)((m_tot - m_pinch) / m_tot);
        for (int c = 0; c < parent->genome.n_ch; c++) {
            if (!parent->organ_expressed[c]) continue;
            float *ac = parent->A[c];
            for (int i = 0; i < ttot; i++) {
                float old = ac[i];
                if (old > 0.0f) {
                    float nv = old * keep;
                    ac[i] = nv;
                    actual_pinched += (double)(old - nv);
                }
            }
        }
    }

    // Pay budding heat tax (10% -> H)
    double heat_loss = (double)w->p.bud_heat_tax * actual_pinched;
    double m_zygote  = actual_pinched - heat_loss;
    w->ledger.H += CFL_G_A * heat_loss;

    // Prepare daughter genome: optional size-neutral kin-matched recombination + mutation
    CflGenome dg = parent->genome;
    if (w->p.enable_recomb && cfl_rand01(&w->rng) < w->p.p_recomb) {
        int mate_slot = -1, n_cand = 0;
        float r2_max = w->p.r_mate * w->p.r_mate;
        float dk2_max = w->p.delta_kin * w->p.delta_kin;
        float Nf = (float)w->p.N;
        for (int j = 0; j < w->max_orgs; j++) {
            if (j == parent_slot || !w->orgs[j].alive) continue;
            const CflOrg *m = &w->orgs[j];
            if (m->age < w->p.T_mat || m->last_mass < 0.70f * m->peak_mass) continue;
            float dx = torus_delta(m->com_wx, parent->com_wx, Nf);
            float dy = torus_delta(m->com_wy, parent->com_wy, Nf);
            if (dx * dx + dy * dy > r2_max) continue;
            float dk0 = m->genome.kin_tag[0] - parent->genome.kin_tag[0];
            float dk1 = m->genome.kin_tag[1] - parent->genome.kin_tag[1];
            if (dk0 * dk0 + dk1 * dk1 > dk2_max) continue;
            n_cand++;
            if (cfl_rand01(&w->rng) < (1.0f / (float)n_cand)) mate_slot = j;
        }
        if (mate_slot >= 0) {
            cfl_recombine_genomes(&parent->genome, &w->orgs[mate_slot].genome, &dg, &w->rng);
            w->total_recomb++;
        }
    }
    if (w->p.enable_mutation) {
        cfl_mutate_genome(&dg, &w->p, &w->rng);
    }

    // Place zygote posterior to parent (-heading) at r_eject = 14 px
    float eject_ang;
    if (parent->has_heading) {
        eject_ang = atan2f(-parent->heading_y, -parent->heading_x);
    } else {
        eject_ang = 6.2831853f * cfl_rand01(&w->rng);
    }
    float Nf = (float)w->p.N;
    float zwx = wrap_pos(parent->com_wx + 14.0f * cosf(eject_ang), Nf);
    float zwy = wrap_pos(parent->com_wy + 14.0f * sinf(eject_ang), Nf);
    int dslot = cfl_seed_zygote(w, &dg, zwx, zwy, (float)m_zygote, eject_ang);
    if (dslot >= 0) {
        CflOrg *d = &w->orgs[dslot];
        d->parent_id   = parent->id;
        d->founder_id  = parent->founder_id;
        d->lineage_tag = parent->lineage_tag;
        d->generation  = parent->generation + 1;
        // Account any sub-1e-6 float paint rounding into reint_roundoff
        double actual_z = cfl_org_mass(d);
        w->ledger.reint_roundoff += (m_zygote - actual_z);
        w->total_births++;
    } else {
        // Fallback safety (shouldn't happen since we checked free_slot)
        w->ledger.S += CFL_G_A * m_zygote;
    }

    // Relax parent peak_mass on budding (eliminates budding-starvation cliff!)
    float m_post = (float)cfl_org_mass(parent);
    parent->last_mass = m_post;
    parent->prev_total_mass = m_post;
    parent->peak_mass = fmaxf(m_post, 0.75f * parent->peak_mass);
    parent->bud_cooldown = w->p.bud_cooldown_steps;
    parent->clean_steps = 0;
}

void cfl_bookkeep(CflWorld *w) {
    int L = w->p.bookkeep_interval > 0 ? w->p.bookkeep_interval : 20;
    // Snapshot currently alive slots so newborns created this tick aren't processed twice
    int active[CFL_MAX_ORGS], n_active = 0;
    for (int i = 0; i < w->max_orgs; i++) if (w->orgs[i].alive) active[n_active++] = i;

    for (int ai = 0; ai < n_active; ai++) {
        int slot = active[ai];
        CflOrg *org = &w->orgs[slot];
        if (!org->alive) continue;

        double mtot = cfl_org_mass(org);
        org->last_mass = (float)mtot;

        // 1. D33 Senescence-to-Sink
        if (w->p.enable_senescence && org->age >= w->p.T_max_age) {
            kill_org_conservative(w, org, true);
            w->total_deaths_senesce++;
            continue;
        }
        // 2. Immediate tiny death
        if (mtot < (double)w->p.tiny_death_mass) {
            kill_org_conservative(w, org, false);
            w->total_deaths_tiny++;
            continue;
        }
        // 3. Relative starvation death (< 0.40 * peak_mass for >= 200 steps)
        double starve_th = fmax((double)w->p.tiny_death_mass, (double)(w->p.starve_frac * org->peak_mass));
        if (mtot < starve_th) {
            org->starve_steps += L;
            if (org->starve_steps >= w->p.starve_hold_steps) {
                kill_org_conservative(w, org, false);
                w->total_deaths_starve++;
                continue;
            }
        } else {
            org->starve_steps = 0;
        }

        // 4. Physical PDE Mitosis (if enabled) + conservative dissolution of severed debris
        dissolve_detached_debris(w, slot, L);

        // 5. Zygote budding
        attempt_zygote_bud(w, slot);
    }
}

// =========================================================================
// Master Step & Modular CPU/GPU Hybrid Hooks
// =========================================================================
void cfl_world_pre_tile_pass(CflWorld *w) {
    scatter_world_mass(w);
    update_reef_wall_grad(w);
}

void cfl_org_step_ctrnn_only(const CflWorld *w, CflOrg *org) {
    org_step_ctrnn(w, org);
    org->pain_accum = 0.0f;
}

void cfl_world_ecology_step(CflWorld *w) {
    reduce_org_ledgers(w);
    if (w->p.enable_food) {
        world_step_metabolism_and_upkeep(w);
    }
    if (w->p.enable_predation) {
        world_step_predation(w);
    }
    world_step_tentacle_grapple(w);
    world_step_fields_and_reef(w);
}

void cfl_world_end_step(CflWorld *w) {
    reduce_org_ledgers(w);
    w->step_count++;
    if (w->p.bookkeep_interval > 0 && (w->step_count % w->p.bookkeep_interval) == 0) {
        cfl_bookkeep(w);
    }
}

void cfl_step(CflWorld *w) {
    // 1. World scatter Mw, Mw_sh & reef wall gradient
    cfl_world_pre_tile_pass(w);

    // 2. Parallel CTRNN + pain reset (all orgs finalized before steric pre-pass!)
    run_parallel_phase(w, 2);

    // 3. Parallel kin/predator-aware external steric pre-pass (100% read-only over neighbors)
    run_parallel_phase(w, 3);

    // 4. Parallel Pass A: Flow-Lenia advection + paid kinetic work
    run_parallel_phase(w, 0);

    // 5. Main-thread deterministic ecology: Two-pass metabolism/upkeep, predation, diffusion/wisps/reef
    cfl_world_ecology_step(w);

    // 6. Parallel Pass B: Two-phase embryogenesis + circular-COM recenter + kinematics
    run_parallel_phase(w, 1);

    // 7. End step: step_count++ & bookkeeping (death, senescence, PDE mitosis, debris)
    cfl_world_end_step(w);
}

// =========================================================================
// Bit-Exact Binary Save / Load (`CFLSNAP1`)
// =========================================================================
typedef struct {
    int N, log2N, max_orgs, n_threads;
    unsigned int seed;
    float dt, s_reint, max_disp, max_local_mass, mu_move, c_pas, kappa_sh, beta_seg;
    float kappa_turn, max_rot_disp, heading_min_dipole;
    bool disable_steric;
    bool enable_food, enable_wisps, enable_biomes, enable_reef, enable_cascade;
    bool enable_predation, enable_budding, enable_pde_mitosis;
    int pde_mitosis_mode;
    bool enable_senescence, enable_mutation, enable_recomb;
    float alpha_alloc, Km, F_max, B_max, r_F_uniform, r_bg;
    int n_wisps;
    float wisp_sigma, wisp_orbit_r, wisp_bloom_period, wisp_orbit_period, wisp_amp;
    float D_F0, D_F1, D_Fdet, lam_F0, lam_F1, lam_Fdet, food_circ_radius;
    float u0_gyre, lam_B_crumb, lam_B_reef, B_crit, B_wall_thresh, gamma_B_trap, beta_B_cover;
    float kappa_wall, c_visc_reef, kappa_sec, kappa_chip;
    float lam_eat, pred_eff, c_bite, gamma_sh, shell_drag_mult, delta_kin;
    float mu_core, mu_prop, mu_shell, mu_eye, mu_gland, mu_ch, mu_ch_quad, mu_H, mu_syn, eye_R_max;
    int bookkeep_interval, T_mat, bud_cooldown_steps;
    float bud_heat_tax, bud_m_min, mitosis_min_ratio, mitosis_min_sep_R, gamma_diff, diff_heat_tax;
    int T_diff;
    float starve_frac, peak_decay_tau;
    int starve_hold_steps;
    float tiny_death_mass;
    int T_max_age;
    float r_mate, p_recomb, mut_sigma, p_add_organ, p_dup_organ, p_drop_organ, p_add_neuron, p_drop_neuron;
    float hd_scale;
    bool force_ctrnn_override;
    float forced_nn_out[5];
} CflParamsV4;

typedef struct {
    int N, log2N, max_orgs, n_threads;
    unsigned int seed;
    float dt, s_reint, max_disp, max_local_mass, mu_move, c_pas, kappa_sh, beta_seg;
    float kappa_turn, max_rot_disp, heading_min_dipole;
    bool disable_steric;
    bool enable_food, enable_wisps, enable_biomes, enable_reef, enable_cascade;
    bool enable_predation, enable_budding, enable_pde_mitosis;
    int pde_mitosis_mode;
    bool enable_senescence, enable_mutation, enable_recomb;
    float alpha_alloc, Km, F_max, B_max, r_F_uniform, r_bg;
    int n_wisps;
    float wisp_sigma, wisp_orbit_r, wisp_bloom_period, wisp_orbit_period, wisp_amp;
    float D_F0, D_F1, D_Fdet, lam_F0, lam_F1, lam_Fdet, food_circ_radius;
    float u0_gyre, lam_B_crumb, lam_B_reef, B_crit, B_wall_thresh, gamma_B_trap, beta_B_cover;
    float kappa_wall, c_visc_reef, kappa_sec, kappa_chip;
    float lam_eat, pred_eff, c_bite, gamma_sh, shell_drag_mult, delta_kin;
    float mu_core, mu_prop, mu_shell, mu_eye, mu_gland, mu_ch, mu_ch_quad, mu_H, mu_syn, eye_R_max;
    int bookkeep_interval, T_mat, bud_cooldown_steps;
    float bud_heat_tax, bud_m_min, mitosis_min_ratio, mitosis_min_sep_R, gamma_diff, diff_heat_tax;
    int T_diff;
    float starve_frac, peak_decay_tau;
    int starve_hold_steps;
    float tiny_death_mass;
    int T_max_age;
    float r_mate, p_recomb, mut_sigma, p_add_organ, p_dup_organ, p_drop_organ, p_add_neuron, p_drop_neuron;
    float hd_scale;
    bool force_ctrnn_override;
    float forced_nn_out[5];
    float rep_scale_mult, theta_A_mult;
    bool smooth_steric_field;
} CflParamsV5;

typedef struct {
    CflParamsV5 v5;
    float k_col, col_a_thresh, col_max_frac, gape_floor, reef_cover_cap, mu_ganglion, ganglion_m_target, mitosis_asym_eps;
    bool enable_bleaching;
    int bleach_period, bleach_dur;
    float bleach_mult;
} CflParamsV6;

_Static_assert(offsetof(CflParams, forced_nn_out) == offsetof(CflParamsV4, forced_nn_out),
               "CflParamsV4 prefix must match CflParams up to forced_nn_out");

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t max_orgs, next_id, step_count;
    uint32_t rng;
    int32_t total_births, total_mitosis, total_recomb, total_deaths_starve, total_deaths_tiny, total_deaths_senesce, total_kills, slot_overflows;
    CflLedger ledger;
    CflParamsV4 params;
} CflSnapHeaderV4;

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t max_orgs, next_id, step_count;
    uint32_t rng;
    int32_t total_births, total_mitosis, total_recomb, total_deaths_starve, total_deaths_tiny, total_deaths_senesce, total_kills, slot_overflows;
    CflLedger ledger;
    CflParamsV5 params;
} CflSnapHeaderV5;

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t max_orgs, next_id, step_count;
    uint32_t rng;
    int32_t total_births, total_mitosis, total_recomb, total_deaths_starve, total_deaths_tiny, total_deaths_senesce, total_kills, slot_overflows;
    CflLedger ledger;
    CflParamsV6 params;
} CflSnapHeaderV6;

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t max_orgs;
    int32_t next_id;
    int32_t step_count;
    uint32_t rng;
    int32_t total_births;
    int32_t total_mitosis;
    int32_t total_recomb;
    int32_t total_deaths_starve;
    int32_t total_deaths_tiny;
    int32_t total_deaths_senesce;
    int32_t total_kills;
    int32_t slot_overflows;
    CflLedger ledger;
    CflParams params;
} CflSnapHeader;

typedef struct {
    int32_t slot;
    int32_t id, parent_id, founder_id, lineage_tag, generation, birth_step, age;
    int32_t ox, oy;
    CflGenome genome;
    uint8_t organ_expressed[CFL_MAX_CH];
    int32_t organ_age[CFL_MAX_CH];
    float embryo_axis_x, embryo_axis_y;
    float nn_state[CFL_MAX_H];
    float nn_in[CFL_N_IN];
    float nn_out[CFL_N_OUT];
    float pain_accum, prev_total_mass;
    float heading_x, heading_y, dipole_dist;
    uint8_t has_heading, has_prev_com;
    float com_wx, com_wy, core_com_tx, core_com_ty, eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy, last_speed, last_swim_fwd;
    int32_t clean_steps;
    float last_mass, peak_mass;
    int32_t starve_steps, bud_cooldown, detach_steps;
    float last_kernel_heading_ang;
    uint8_t has_oriented_kernels;
    float tent_touch, grapple_dx, grapple_dy, anchor_damp;
} CflSnapOrg;

typedef struct {
    int n_hidden;
    float tau[CFL_MAX_H];
    float bias_h[CFL_MAX_H];
    float bias_out[6];
    float W_in[CFL_MAX_H][18];
    float W_rec[CFL_MAX_H][CFL_MAX_H];
    float W_out[6][CFL_MAX_H];
    float W_dir[6][18];
} CflCtrnnGenomeV8;

typedef struct {
    int n_ch;
    float R, flow_scale, rep_scale, theta_A, n_steric;
    float bud_mass_thresh, bud_frac;
    float kin_tag[2], neut[3];
    CflOrganSpec organs[CFL_MAX_CH];
    CflCtrnnGenomeV8 brain;
} CflGenomeV8;

typedef struct {
    int N, log2N, max_orgs, n_threads;
    unsigned int seed;
    float dt, s_reint, max_disp, max_local_mass, mu_move, c_pas, kappa_sh, beta_seg;
    float kappa_turn, max_rot_disp, heading_min_dipole;
    bool disable_steric;
    bool enable_food, enable_wisps, enable_biomes, enable_reef, enable_cascade;
    bool enable_predation, enable_budding, enable_pde_mitosis;
    int pde_mitosis_mode;
    bool enable_senescence, enable_mutation, enable_recomb;
    float alpha_alloc, Km, F_max, B_max, r_F_uniform, r_bg;
    int n_wisps;
    float wisp_sigma, wisp_orbit_r, wisp_bloom_period, wisp_orbit_period, wisp_amp;
    float D_F0, D_F1, D_Fdet, lam_F0, lam_F1, lam_Fdet, food_circ_radius;
    float u0_gyre, lam_B_crumb, lam_B_reef, B_crit, B_wall_thresh, gamma_B_trap, beta_B_cover;
    float kappa_wall, c_visc_reef, kappa_sec, kappa_chip;
    float lam_eat, pred_eff, c_bite, gamma_sh, shell_drag_mult, delta_kin;
    float mu_core, mu_prop, mu_shell, mu_eye, mu_gland, mu_ch, mu_ch_quad, mu_H, mu_syn, eye_R_max;
    int bookkeep_interval, T_mat, bud_cooldown_steps;
    float bud_heat_tax, bud_m_min, mitosis_min_ratio, mitosis_min_sep_R, gamma_diff, diff_heat_tax;
    int T_diff;
    float starve_frac, peak_decay_tau;
    int starve_hold_steps;
    float tiny_death_mass;
    int T_max_age;
    float r_mate, p_recomb, mut_sigma, p_add_organ, p_dup_organ, p_drop_organ, p_add_neuron, p_drop_neuron;
    float hd_scale;
    bool force_ctrnn_override;
    float forced_nn_out[6];
    float rep_scale_mult, theta_A_mult;
    bool smooth_steric_field;
    float k_col, col_a_thresh, col_max_frac, gape_floor, reef_cover_cap, mu_ganglion, ganglion_m_target, mitosis_asym_eps;
    bool enable_bleaching;
    int bleach_period, bleach_dur;
    float bleach_mult;
    bool enable_toxin;
    float mu_toxin, kappa_tox, D_tox, lam_tox, lam_venom, lam_plume_dmg, tox_max;
    bool enable_shocks;
    int shock_period, shock_dur;
    float storm_mult, upwell_frac;
    bool enable_hydro_shape;
    float kappa_yaw, k_form;
    bool enable_fin;
    float mu_fin;
} CflParamsV8;

_Static_assert(offsetof(CflParams, forced_nn_out) == offsetof(CflParamsV8, forced_nn_out),
               "CflParamsV8 prefix must match CflParams up to forced_nn_out");

typedef struct {
    char magic[8];
    uint32_t version;
    int32_t max_orgs, next_id, step_count;
    uint32_t rng;
    int32_t total_births, total_mitosis, total_recomb, total_deaths_starve, total_deaths_tiny, total_deaths_senesce, total_kills, slot_overflows;
    CflLedger ledger;
    CflParamsV8 params;
} CflSnapHeaderV8;

typedef struct {
    int32_t slot;
    int32_t id, parent_id, founder_id, lineage_tag, generation, birth_step, age;
    int32_t ox, oy;
    CflGenomeV8 genome;
    uint8_t organ_expressed[CFL_MAX_CH];
    int32_t organ_age[CFL_MAX_CH];
    float embryo_axis_x, embryo_axis_y;
    float nn_state[CFL_MAX_H];
    float nn_in[18];
    float nn_out[6];
    float pain_accum, prev_total_mass;
    float heading_x, heading_y, dipole_dist;
    uint8_t has_heading, has_prev_com;
    float com_wx, com_wy, core_com_tx, core_com_ty, eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy, last_speed, last_swim_fwd;
    int32_t clean_steps;
    float last_mass, peak_mass;
    int32_t starve_steps, bud_cooldown, detach_steps;
    float last_kernel_heading_ang;
    uint8_t has_oriented_kernels;
} CflSnapOrgV8;

typedef struct {
    CflOrganType type;
    KernelSpec k_self;
    KernelSpec k_from_core;
    KernelSpec k_to_core;
    float h_from_prop;
    float h_bilat;
    float dev_mass_thresh;
    float target_frac;
    float init_angle;
    float init_radius;
    int   gland_rx;
} CflOrganSpecV2;

typedef struct {
    int n_hidden;
    float tau[CFL_MAX_H];
    float bias_h[CFL_MAX_H];
    float bias_out[5];
    float W_in[CFL_MAX_H][14];
    float W_rec[CFL_MAX_H][CFL_MAX_H];
    float W_out[5][CFL_MAX_H];
    float W_dir[5][14];
} CflCtrnnGenomeV5;

typedef struct {
    int n_hidden;
    float tau[CFL_MAX_H];
    float bias_h[CFL_MAX_H];
    float bias_out[5];
    float W_in[CFL_MAX_H][16];
    float W_rec[CFL_MAX_H][CFL_MAX_H];
    float W_out[5][CFL_MAX_H];
    float W_dir[5][16];
} CflCtrnnGenomeV6;

typedef struct {
    int n_ch;
    float R, flow_scale, rep_scale, theta_A, n_steric;
    float bud_mass_thresh, bud_frac;
    float kin_tag[2], neut[3];
    CflOrganSpec organs[CFL_MAX_CH];
    CflCtrnnGenomeV5 brain;
} CflGenomeV5;

typedef struct {
    int n_ch;
    float R, flow_scale, rep_scale, theta_A, n_steric;
    float bud_mass_thresh, bud_frac;
    float kin_tag[2], neut[3];
    CflOrganSpec organs[CFL_MAX_CH];
    CflCtrnnGenomeV6 brain;
} CflGenomeV6;

typedef struct {
    int32_t slot;
    int32_t id, parent_id, founder_id, lineage_tag, generation, birth_step, age;
    int32_t ox, oy;
    CflGenomeV5 genome;
    uint8_t organ_expressed[CFL_MAX_CH];
    int32_t organ_age[CFL_MAX_CH];
    float embryo_axis_x, embryo_axis_y;
    float nn_state[CFL_MAX_H];
    float nn_in[14];
    float nn_out[5];
    float pain_accum, prev_total_mass;
    float heading_x, heading_y, dipole_dist;
    uint8_t has_heading, has_prev_com;
    float com_wx, com_wy, core_com_tx, core_com_ty, eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy, last_speed;
    int32_t clean_steps;
    float last_mass, peak_mass;
    int32_t starve_steps, bud_cooldown, detach_steps;
    float last_kernel_heading_ang;
    uint8_t has_oriented_kernels;
} CflSnapOrgV5;

typedef struct {
    int32_t slot;
    int32_t id, parent_id, founder_id, lineage_tag, generation, birth_step, age;
    int32_t ox, oy;
    CflGenomeV6 genome;
    uint8_t organ_expressed[CFL_MAX_CH];
    int32_t organ_age[CFL_MAX_CH];
    float embryo_axis_x, embryo_axis_y;
    float nn_state[CFL_MAX_H];
    float nn_in[16];
    float nn_out[5];
    float pain_accum, prev_total_mass;
    float heading_x, heading_y, dipole_dist;
    uint8_t has_heading, has_prev_com;
    float com_wx, com_wy, core_com_tx, core_com_ty, eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy, last_speed;
    int32_t clean_steps;
    float last_mass, peak_mass;
    int32_t starve_steps, bud_cooldown, detach_steps;
    float last_kernel_heading_ang;
    uint8_t has_oriented_kernels;
} CflSnapOrgV6;

typedef struct {
    int n_ch;
    float R, flow_scale, rep_scale, theta_A, n_steric;
    float bud_mass_thresh, bud_frac;
    float kin_tag[2], neut[3];
    CflOrganSpecV2 organs[CFL_MAX_CH];
    CflCtrnnGenomeV5 brain;
} CflGenomeV2;

typedef struct {
    int32_t slot;
    int32_t id, parent_id, founder_id, lineage_tag, generation, birth_step, age;
    int32_t ox, oy;
    CflGenomeV2 genome;
    uint8_t organ_expressed[CFL_MAX_CH];
    int32_t organ_age[CFL_MAX_CH];
    float embryo_axis_x, embryo_axis_y;
    float nn_state[CFL_MAX_H];
    float nn_in[14];
    float nn_out[5];
    float pain_accum, prev_total_mass;
    float heading_x, heading_y, dipole_dist;
    uint8_t has_heading, has_prev_com;
    float com_wx, com_wy, core_com_tx, core_com_ty, eye_com_wx, eye_com_wy;
    float prev_com_wx, prev_com_wy, last_speed;
    int32_t clean_steps;
    float last_mass, peak_mass;
    int32_t starve_steps, bud_cooldown, detach_steps;
} CflSnapOrgV2;

static void init_v31b_param_defaults(CflParams *p) {
    p->enable_tentacle = true;
    p->mu_tentacle = 0.0040f;
    p->k_grapple = 1.60f;
    p->kappa_tent_ext = 3.20f;
}

static void init_v3p2_param_defaults(CflParams *p) {
    p->enable_toxin = true;
    p->mu_toxin = 0.0045f;
    p->kappa_tox = 0.060f;
    p->D_tox = 0.060f;
    p->lam_tox = 0.18f;
    p->lam_venom = 0.65f;
    p->lam_plume_dmg = 0.18f;
    p->tox_max = 1.0f;
    p->enable_shocks = true;
    p->shock_period = 32000;
    p->shock_dur = 4000;
    p->storm_mult = 2.5f;
    p->upwell_frac = 0.45f;
    p->enable_hydro_shape = true;
    p->kappa_yaw = 4.50f;
    p->k_form = 0.35f;
    p->enable_fin = true;
    p->mu_fin = 0.0033f;
    init_v31b_param_defaults(p);
}

static void init_v3_param_defaults(CflParams *p) {
    p->k_col = 32.0f;
    p->col_a_thresh = 0.13f;
    p->col_max_frac = 0.35f;
    p->gape_floor = 0.72f;
    p->reef_cover_cap = 7.0f;
    p->mu_ganglion = 0.0028f;
    p->ganglion_m_target = 8.0f;
    p->mitosis_asym_eps = 1.6e-3f;
    p->enable_bleaching = false;
    p->bleach_period = 35000;
    p->bleach_dur = 4000;
    p->bleach_mult = 5.5f;
    init_v3p2_param_defaults(p);
}

static void migrate_ctrnn_v5_to_v7(const CflCtrnnGenomeV5 *src, CflCtrnnGenome *dst) {
    memset(dst, 0, sizeof(*dst));
    dst->n_hidden = src->n_hidden;
    memcpy(dst->tau, src->tau, sizeof(dst->tau));
    memcpy(dst->bias_h, src->bias_h, sizeof(dst->bias_h));
    memcpy(dst->bias_out, src->bias_out, 5 * sizeof(float));
    for (int h = 0; h < CFL_MAX_H; h++) {
        memcpy(dst->W_in[h], src->W_in[h], 14 * sizeof(float));
        memcpy(dst->W_rec[h], src->W_rec[h], sizeof(dst->W_rec[h]));
    }
    for (int m = 0; m < 5; m++) {
        memcpy(dst->W_out[m], src->W_out[m], sizeof(dst->W_out[m]));
        memcpy(dst->W_dir[m], src->W_dir[m], 14 * sizeof(float));
    }
}

static void migrate_ctrnn_v6_to_v7(const CflCtrnnGenomeV6 *src, CflCtrnnGenome *dst) {
    memset(dst, 0, sizeof(*dst));
    dst->n_hidden = src->n_hidden;
    memcpy(dst->tau, src->tau, sizeof(dst->tau));
    memcpy(dst->bias_h, src->bias_h, sizeof(dst->bias_h));
    memcpy(dst->bias_out, src->bias_out, 5 * sizeof(float));
    for (int h = 0; h < CFL_MAX_H; h++) {
        memcpy(dst->W_in[h], src->W_in[h], 16 * sizeof(float));
        memcpy(dst->W_rec[h], src->W_rec[h], sizeof(dst->W_rec[h]));
    }
    for (int m = 0; m < 5; m++) {
        memcpy(dst->W_out[m], src->W_out[m], sizeof(dst->W_out[m]));
        memcpy(dst->W_dir[m], src->W_dir[m], 16 * sizeof(float));
    }
}

static void migrate_ctrnn_v8_to_v9(const CflCtrnnGenomeV8 *src, CflCtrnnGenome *dst) {
    memset(dst, 0, sizeof(*dst));
    dst->n_hidden = src->n_hidden;
    memcpy(dst->tau, src->tau, sizeof(dst->tau));
    memcpy(dst->bias_h, src->bias_h, sizeof(dst->bias_h));
    memcpy(dst->bias_out, src->bias_out, 6 * sizeof(float));
    for (int h = 0; h < CFL_MAX_H; h++) {
        memcpy(dst->W_in[h], src->W_in[h], 18 * sizeof(float));
        memcpy(dst->W_rec[h], src->W_rec[h], sizeof(dst->W_rec[h]));
    }
    for (int m = 0; m < 6; m++) {
        memcpy(dst->W_out[m], src->W_out[m], sizeof(dst->W_out[m]));
        memcpy(dst->W_dir[m], src->W_dir[m], 18 * sizeof(float));
    }
}

static void copy_params_v8_into_v9(const CflParamsV8 *src, CflParams *dst) {
    memset(dst, 0, sizeof(*dst));
    memcpy(dst, src, offsetof(CflParamsV8, forced_nn_out));
    memcpy(dst->forced_nn_out, src->forced_nn_out, 6 * sizeof(float));
    dst->rep_scale_mult = src->rep_scale_mult;
    dst->theta_A_mult = src->theta_A_mult;
    dst->smooth_steric_field = src->smooth_steric_field;
    dst->k_col = src->k_col;
    dst->col_a_thresh = src->col_a_thresh;
    dst->col_max_frac = src->col_max_frac;
    dst->gape_floor = src->gape_floor;
    dst->reef_cover_cap = src->reef_cover_cap;
    dst->mu_ganglion = src->mu_ganglion;
    dst->ganglion_m_target = src->ganglion_m_target;
    dst->mitosis_asym_eps = src->mitosis_asym_eps;
    dst->enable_bleaching = src->enable_bleaching;
    dst->bleach_period = src->bleach_period;
    dst->bleach_dur = src->bleach_dur;
    dst->bleach_mult = src->bleach_mult;
    dst->enable_toxin = src->enable_toxin;
    dst->mu_toxin = src->mu_toxin;
    dst->kappa_tox = src->kappa_tox;
    dst->D_tox = src->D_tox;
    dst->lam_tox = src->lam_tox;
    dst->lam_venom = src->lam_venom;
    dst->lam_plume_dmg = src->lam_plume_dmg;
    dst->tox_max = src->tox_max;
    dst->enable_shocks = src->enable_shocks;
    dst->shock_period = src->shock_period;
    dst->shock_dur = src->shock_dur;
    dst->storm_mult = src->storm_mult;
    dst->upwell_frac = src->upwell_frac;
    dst->enable_hydro_shape = src->enable_hydro_shape;
    dst->kappa_yaw = src->kappa_yaw;
    dst->k_form = src->k_form;
    dst->enable_fin = src->enable_fin;
    dst->mu_fin = src->mu_fin;
    init_v31b_param_defaults(dst);
}

static void copy_params_v5_into_v7(const CflParamsV5 *src, CflParams *dst) {
    memset(dst, 0, sizeof(*dst));
    memcpy(dst, src, offsetof(CflParamsV5, forced_nn_out));
    memcpy(dst->forced_nn_out, src->forced_nn_out, 5 * sizeof(float));
    dst->rep_scale_mult = src->rep_scale_mult;
    dst->theta_A_mult = src->theta_A_mult;
    dst->smooth_steric_field = src->smooth_steric_field;
}

int cfl_save(const CflWorld *w, const char *path) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;

    CflSnapHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "CFLSNAP1", 8);
    h.version = 9;
    h.max_orgs = w->max_orgs;
    h.next_id = w->next_id;
    h.step_count = w->step_count;
    h.rng = w->rng;
    h.total_births = w->total_births;
    h.total_mitosis = w->total_mitosis;
    h.total_recomb = w->total_recomb;
    h.total_deaths_starve = w->total_deaths_starve;
    h.total_deaths_tiny = w->total_deaths_tiny;
    h.total_deaths_senesce = w->total_deaths_senesce;
    h.total_kills = w->total_kills;
    h.slot_overflows = w->slot_overflows;
    h.ledger = w->ledger;
    h.params = w->p;
    fwrite(&h, sizeof(h), 1, fp);

    size_t wtot = (size_t)w->p.N * (size_t)w->p.N;
    fwrite(w->F0,   sizeof(float), wtot, fp);
    fwrite(w->F1,   sizeof(float), wtot, fp);
    fwrite(w->Fdet, sizeof(float), wtot, fp);
    fwrite(w->B,    sizeof(float), wtot, fp);
    fwrite(w->T,    sizeof(float), wtot, fp);
    fwrite(w->T_k0, sizeof(float), wtot, fp);
    fwrite(w->T_k1, sizeof(float), wtot, fp);

    int32_t n_alive = cfl_alive_count(w);
    fwrite(&n_alive, sizeof(n_alive), 1, fp);
    size_t ttot = (size_t)CFL_TILE_SIZE * (size_t)CFL_TILE_SIZE;
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        CflSnapOrg so;
        memset(&so, 0, sizeof(so));
        so.slot = i;
        so.id = o->id; so.parent_id = o->parent_id; so.founder_id = o->founder_id;
        so.lineage_tag = o->lineage_tag; so.generation = o->generation;
        so.birth_step = o->birth_step; so.age = o->age;
        so.ox = o->ox; so.oy = o->oy;
        so.genome = o->genome;
        for (int c = 0; c < CFL_MAX_CH; c++) {
            so.organ_expressed[c] = o->organ_expressed[c] ? 1 : 0;
            so.organ_age[c] = o->organ_age[c];
        }
        so.embryo_axis_x = o->embryo_axis_x; so.embryo_axis_y = o->embryo_axis_y;
        memcpy(so.nn_state, o->nn_state, sizeof(so.nn_state));
        memcpy(so.nn_in, o->nn_in, sizeof(so.nn_in));
        memcpy(so.nn_out, o->nn_out, sizeof(so.nn_out));
        so.pain_accum = o->pain_accum; so.prev_total_mass = o->prev_total_mass;
        so.heading_x = o->heading_x; so.heading_y = o->heading_y; so.dipole_dist = o->dipole_dist;
        so.has_heading = o->has_heading ? 1 : 0;
        so.has_prev_com = o->has_prev_com ? 1 : 0;
        so.com_wx = o->com_wx; so.com_wy = o->com_wy;
        so.core_com_tx = o->core_com_tx; so.core_com_ty = o->core_com_ty;
        so.eye_com_wx = o->eye_com_wx; so.eye_com_wy = o->eye_com_wy;
        so.prev_com_wx = o->prev_com_wx; so.prev_com_wy = o->prev_com_wy;
        so.last_speed = o->last_speed; so.last_swim_fwd = o->last_swim_fwd; so.clean_steps = o->clean_steps;
        so.last_mass = o->last_mass; so.peak_mass = o->peak_mass;
        so.starve_steps = o->starve_steps; so.bud_cooldown = o->bud_cooldown;
        so.detach_steps = o->detach_steps;
        so.last_kernel_heading_ang = o->last_kernel_heading_ang;
        so.has_oriented_kernels = o->has_oriented_kernels ? 1 : 0;
        so.tent_touch = o->tent_touch;
        so.grapple_dx = o->grapple_dx;
        so.grapple_dy = o->grapple_dy;
        so.anchor_damp = o->anchor_damp;
        fwrite(&so, sizeof(so), 1, fp);
        for (int c = 0; c < o->genome.n_ch; c++) {
            fwrite(o->A[c], sizeof(float), ttot, fp);
        }
    }
    fclose(fp);
    return 1;
}

CflWorld *cfl_load(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;

    CflSnapHeader h;
    memset(&h, 0, sizeof(h));
    char magic[8];
    uint32_t ver = 0;
    if (fread(magic, 1, 8, fp) != 8 || fread(&ver, sizeof(ver), 1, fp) != 1 ||
        memcmp(magic, "CFLSNAP1", 8) != 0 || (ver < 2 || ver > 9)) {
        fclose(fp);
        return NULL;
    }
    fseek(fp, 0, SEEK_SET);
    if (ver == 9) {
        if (fread(&h, sizeof(h), 1, fp) != 1) { fclose(fp); return NULL; }
    } else if (ver == 8 || ver == 7) {
        CflSnapHeaderV8 hv8;
        memset(&hv8, 0, sizeof(hv8));
        if (ver == 8) {
            if (fread(&hv8, sizeof(hv8), 1, fp) != 1) { fclose(fp); return NULL; }
        } else {
            size_t v7_hdr_sz = (offsetof(CflSnapHeaderV8, params) + offsetof(CflParamsV8, enable_fin) + 7u) & ~7u;
            if (fread(&hv8, 1, v7_hdr_sz, fp) != v7_hdr_sz) { fclose(fp); return NULL; }
            hv8.params.enable_fin = true;
            hv8.params.mu_fin = 0.0033f;
        }
        memcpy(h.magic, hv8.magic, 8);
        h.version = hv8.version;
        h.max_orgs = hv8.max_orgs; h.next_id = hv8.next_id; h.step_count = hv8.step_count;
        h.rng = hv8.rng; h.total_births = hv8.total_births; h.total_mitosis = hv8.total_mitosis;
        h.total_recomb = hv8.total_recomb; h.total_deaths_starve = hv8.total_deaths_starve;
        h.total_deaths_tiny = hv8.total_deaths_tiny; h.total_deaths_senesce = hv8.total_deaths_senesce;
        h.total_kills = hv8.total_kills; h.slot_overflows = hv8.slot_overflows;
        h.ledger = hv8.ledger;
        copy_params_v8_into_v9(&hv8.params, &h.params);
    } else if (ver == 6) {
        CflSnapHeaderV6 hv6;
        if (fread(&hv6, sizeof(hv6), 1, fp) != 1) { fclose(fp); return NULL; }
        memcpy(h.magic, hv6.magic, 8);
        h.version = hv6.version;
        h.max_orgs = hv6.max_orgs; h.next_id = hv6.next_id; h.step_count = hv6.step_count;
        h.rng = hv6.rng; h.total_births = hv6.total_births; h.total_mitosis = hv6.total_mitosis;
        h.total_recomb = hv6.total_recomb; h.total_deaths_starve = hv6.total_deaths_starve;
        h.total_deaths_tiny = hv6.total_deaths_tiny; h.total_deaths_senesce = hv6.total_deaths_senesce;
        h.total_kills = hv6.total_kills; h.slot_overflows = hv6.slot_overflows;
        h.ledger = hv6.ledger;
        copy_params_v5_into_v7(&hv6.params.v5, &h.params);
        h.params.k_col = hv6.params.k_col;
        h.params.col_a_thresh = hv6.params.col_a_thresh;
        h.params.col_max_frac = hv6.params.col_max_frac;
        h.params.gape_floor = hv6.params.gape_floor;
        h.params.reef_cover_cap = hv6.params.reef_cover_cap;
        h.params.mu_ganglion = hv6.params.mu_ganglion;
        h.params.ganglion_m_target = hv6.params.ganglion_m_target;
        h.params.mitosis_asym_eps = hv6.params.mitosis_asym_eps;
        h.params.enable_bleaching = hv6.params.enable_bleaching;
        h.params.bleach_period = hv6.params.bleach_period;
        h.params.bleach_dur = hv6.params.bleach_dur;
        h.params.bleach_mult = hv6.params.bleach_mult;
        init_v3p2_param_defaults(&h.params);
    } else if (ver == 5) {
        CflSnapHeaderV5 hv5;
        if (fread(&hv5, sizeof(hv5), 1, fp) != 1) { fclose(fp); return NULL; }
        memcpy(h.magic, hv5.magic, 8);
        h.version = hv5.version;
        h.max_orgs = hv5.max_orgs; h.next_id = hv5.next_id; h.step_count = hv5.step_count;
        h.rng = hv5.rng; h.total_births = hv5.total_births; h.total_mitosis = hv5.total_mitosis;
        h.total_recomb = hv5.total_recomb; h.total_deaths_starve = hv5.total_deaths_starve;
        h.total_deaths_tiny = hv5.total_deaths_tiny; h.total_deaths_senesce = hv5.total_deaths_senesce;
        h.total_kills = hv5.total_kills; h.slot_overflows = hv5.slot_overflows;
        h.ledger = hv5.ledger;
        copy_params_v5_into_v7(&hv5.params, &h.params);
        init_v3_param_defaults(&h.params);
    } else {
        CflSnapHeaderV4 hv4;
        if (fread(&hv4, sizeof(hv4), 1, fp) != 1) { fclose(fp); return NULL; }
        memcpy(h.magic, hv4.magic, 8);
        h.version = hv4.version;
        h.max_orgs = hv4.max_orgs; h.next_id = hv4.next_id; h.step_count = hv4.step_count;
        h.rng = hv4.rng; h.total_births = hv4.total_births; h.total_mitosis = hv4.total_mitosis;
        h.total_recomb = hv4.total_recomb; h.total_deaths_starve = hv4.total_deaths_starve;
        h.total_deaths_tiny = hv4.total_deaths_tiny; h.total_deaths_senesce = hv4.total_deaths_senesce;
        h.total_kills = hv4.total_kills; h.slot_overflows = hv4.slot_overflows;
        h.ledger = hv4.ledger;
        memset(&h.params, 0, sizeof(h.params));
        memcpy(&h.params, &hv4.params, offsetof(CflParamsV4, forced_nn_out));
        memcpy(h.params.forced_nn_out, hv4.params.forced_nn_out, 5 * sizeof(float));
        h.params.rep_scale_mult = 1.0f;
        h.params.theta_A_mult = 1.0f;
        h.params.smooth_steric_field = false;
        init_v3_param_defaults(&h.params);
    }
    CflWorld *w = cfl_create(&h.params);
    w->next_id = h.next_id;
    w->step_count = h.step_count;
    w->rng = h.rng;
    w->total_births = h.total_births;
    w->total_mitosis = h.total_mitosis;
    w->total_recomb = h.total_recomb;
    w->total_deaths_starve = h.total_deaths_starve;
    w->total_deaths_tiny = h.total_deaths_tiny;
    w->total_deaths_senesce = h.total_deaths_senesce;
    w->total_kills = h.total_kills;
    w->slot_overflows = h.slot_overflows;
    w->ledger = h.ledger;

    size_t wtot = (size_t)w->p.N * (size_t)w->p.N;
    if (fread(w->F0,   sizeof(float), wtot, fp) != wtot ||
        fread(w->F1,   sizeof(float), wtot, fp) != wtot ||
        fread(w->Fdet, sizeof(float), wtot, fp) != wtot ||
        fread(w->B,    sizeof(float), wtot, fp) != wtot) {
        fclose(fp); cfl_destroy(w); return NULL;
    }
    if (h.version >= 7) {
        if (fread(w->T,    sizeof(float), wtot, fp) != wtot ||
            fread(w->T_k0, sizeof(float), wtot, fp) != wtot ||
            fread(w->T_k1, sizeof(float), wtot, fp) != wtot) {
            fclose(fp); cfl_destroy(w); return NULL;
        }
    }

    int32_t n_alive = 0;
    if (fread(&n_alive, sizeof(n_alive), 1, fp) != 1) {
        fclose(fp); cfl_destroy(w); return NULL;
    }
    size_t ttot = (size_t)CFL_TILE_SIZE * (size_t)CFL_TILE_SIZE;
    for (int k = 0; k < n_alive; k++) {
        CflSnapOrg so;
        memset(&so, 0, sizeof(so));
        if (h.version >= 9) {
            if (fread(&so, sizeof(so), 1, fp) != 1 || so.slot < 0 || so.slot >= w->max_orgs) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
        } else if (h.version >= 7) {
            CflSnapOrgV8 sv8;
            if (fread(&sv8, sizeof(sv8), 1, fp) != 1 || sv8.slot < 0 || sv8.slot >= w->max_orgs) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
            so.slot = sv8.slot;
            so.id = sv8.id; so.parent_id = sv8.parent_id; so.founder_id = sv8.founder_id;
            so.lineage_tag = sv8.lineage_tag; so.generation = sv8.generation;
            so.birth_step = sv8.birth_step; so.age = sv8.age;
            so.ox = sv8.ox; so.oy = sv8.oy;
            so.genome.n_ch = sv8.genome.n_ch;
            so.genome.R = sv8.genome.R;
            so.genome.flow_scale = sv8.genome.flow_scale;
            so.genome.rep_scale = sv8.genome.rep_scale;
            so.genome.theta_A = sv8.genome.theta_A;
            so.genome.n_steric = sv8.genome.n_steric;
            so.genome.bud_mass_thresh = sv8.genome.bud_mass_thresh;
            so.genome.bud_frac = sv8.genome.bud_frac;
            memcpy(so.genome.kin_tag, sv8.genome.kin_tag, sizeof(so.genome.kin_tag));
            memcpy(so.genome.neut, sv8.genome.neut, sizeof(so.genome.neut));
            memcpy(so.genome.organs, sv8.genome.organs, sizeof(so.genome.organs));
            migrate_ctrnn_v8_to_v9(&sv8.genome.brain, &so.genome.brain);
            memcpy(so.organ_expressed, sv8.organ_expressed, sizeof(so.organ_expressed));
            memcpy(so.organ_age, sv8.organ_age, sizeof(so.organ_age));
            so.embryo_axis_x = sv8.embryo_axis_x; so.embryo_axis_y = sv8.embryo_axis_y;
            memcpy(so.nn_state, sv8.nn_state, sizeof(so.nn_state));
            memcpy(so.nn_in, sv8.nn_in, 18 * sizeof(float));
            memcpy(so.nn_out, sv8.nn_out, 6 * sizeof(float));
            so.pain_accum = sv8.pain_accum; so.prev_total_mass = sv8.prev_total_mass;
            so.heading_x = sv8.heading_x; so.heading_y = sv8.heading_y; so.dipole_dist = sv8.dipole_dist;
            so.has_heading = sv8.has_heading; so.has_prev_com = sv8.has_prev_com;
            so.com_wx = sv8.com_wx; so.com_wy = sv8.com_wy;
            so.core_com_tx = sv8.core_com_tx; so.core_com_ty = sv8.core_com_ty;
            so.eye_com_wx = sv8.eye_com_wx; so.eye_com_wy = sv8.eye_com_wy;
            so.prev_com_wx = sv8.prev_com_wx; so.prev_com_wy = sv8.prev_com_wy;
            so.last_speed = sv8.last_speed; so.last_swim_fwd = sv8.last_swim_fwd; so.clean_steps = sv8.clean_steps;
            so.last_mass = sv8.last_mass; so.peak_mass = sv8.peak_mass;
            so.starve_steps = sv8.starve_steps; so.bud_cooldown = sv8.bud_cooldown;
            so.detach_steps = sv8.detach_steps;
            so.last_kernel_heading_ang = sv8.last_kernel_heading_ang;
            so.has_oriented_kernels = sv8.has_oriented_kernels;
            so.anchor_damp = 1.0f;
        } else if (h.version == 6) {
            CflSnapOrgV6 sv6;
            if (fread(&sv6, sizeof(sv6), 1, fp) != 1 || sv6.slot < 0 || sv6.slot >= w->max_orgs) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
            so.slot = sv6.slot;
            so.id = sv6.id; so.parent_id = sv6.parent_id; so.founder_id = sv6.founder_id;
            so.lineage_tag = sv6.lineage_tag; so.generation = sv6.generation;
            so.birth_step = sv6.birth_step; so.age = sv6.age;
            so.ox = sv6.ox; so.oy = sv6.oy;
            so.genome.n_ch = sv6.genome.n_ch;
            so.genome.R = sv6.genome.R;
            so.genome.flow_scale = sv6.genome.flow_scale;
            so.genome.rep_scale = sv6.genome.rep_scale;
            so.genome.theta_A = sv6.genome.theta_A;
            so.genome.n_steric = sv6.genome.n_steric;
            so.genome.bud_mass_thresh = sv6.genome.bud_mass_thresh;
            so.genome.bud_frac = sv6.genome.bud_frac;
            memcpy(so.genome.kin_tag, sv6.genome.kin_tag, sizeof(so.genome.kin_tag));
            memcpy(so.genome.neut, sv6.genome.neut, sizeof(so.genome.neut));
            memcpy(so.genome.organs, sv6.genome.organs, sizeof(so.genome.organs));
            migrate_ctrnn_v6_to_v7(&sv6.genome.brain, &so.genome.brain);
            memcpy(so.organ_expressed, sv6.organ_expressed, sizeof(so.organ_expressed));
            memcpy(so.organ_age, sv6.organ_age, sizeof(so.organ_age));
            so.embryo_axis_x = sv6.embryo_axis_x; so.embryo_axis_y = sv6.embryo_axis_y;
            memcpy(so.nn_state, sv6.nn_state, sizeof(so.nn_state));
            memcpy(so.nn_in, sv6.nn_in, 16 * sizeof(float));
            memcpy(so.nn_out, sv6.nn_out, 5 * sizeof(float));
            so.pain_accum = sv6.pain_accum; so.prev_total_mass = sv6.prev_total_mass;
            so.heading_x = sv6.heading_x; so.heading_y = sv6.heading_y; so.dipole_dist = sv6.dipole_dist;
            so.has_heading = sv6.has_heading; so.has_prev_com = sv6.has_prev_com;
            so.com_wx = sv6.com_wx; so.com_wy = sv6.com_wy;
            so.core_com_tx = sv6.core_com_tx; so.core_com_ty = sv6.core_com_ty;
            so.eye_com_wx = sv6.eye_com_wx; so.eye_com_wy = sv6.eye_com_wy;
            so.prev_com_wx = sv6.prev_com_wx; so.prev_com_wy = sv6.prev_com_wy;
            so.last_speed = sv6.last_speed; so.clean_steps = sv6.clean_steps;
            so.last_mass = sv6.last_mass; so.peak_mass = sv6.peak_mass;
            so.starve_steps = sv6.starve_steps; so.bud_cooldown = sv6.bud_cooldown;
            so.detach_steps = sv6.detach_steps;
            so.last_kernel_heading_ang = sv6.last_kernel_heading_ang;
            so.has_oriented_kernels = sv6.has_oriented_kernels;
        } else if (h.version >= 3) {
            CflSnapOrgV5 sv5;
            if (fread(&sv5, sizeof(sv5), 1, fp) != 1 || sv5.slot < 0 || sv5.slot >= w->max_orgs) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
            so.slot = sv5.slot;
            so.id = sv5.id; so.parent_id = sv5.parent_id; so.founder_id = sv5.founder_id;
            so.lineage_tag = sv5.lineage_tag; so.generation = sv5.generation;
            so.birth_step = sv5.birth_step; so.age = sv5.age;
            so.ox = sv5.ox; so.oy = sv5.oy;
            so.genome.n_ch = sv5.genome.n_ch;
            so.genome.R = sv5.genome.R;
            so.genome.flow_scale = sv5.genome.flow_scale;
            so.genome.rep_scale = sv5.genome.rep_scale;
            so.genome.theta_A = sv5.genome.theta_A;
            so.genome.n_steric = sv5.genome.n_steric;
            so.genome.bud_mass_thresh = sv5.genome.bud_mass_thresh;
            so.genome.bud_frac = sv5.genome.bud_frac;
            memcpy(so.genome.kin_tag, sv5.genome.kin_tag, sizeof(so.genome.kin_tag));
            memcpy(so.genome.neut, sv5.genome.neut, sizeof(so.genome.neut));
            memcpy(so.genome.organs, sv5.genome.organs, sizeof(so.genome.organs));
            migrate_ctrnn_v5_to_v7(&sv5.genome.brain, &so.genome.brain);
            memcpy(so.organ_expressed, sv5.organ_expressed, sizeof(so.organ_expressed));
            memcpy(so.organ_age, sv5.organ_age, sizeof(so.organ_age));
            so.embryo_axis_x = sv5.embryo_axis_x; so.embryo_axis_y = sv5.embryo_axis_y;
            memcpy(so.nn_state, sv5.nn_state, sizeof(so.nn_state));
            memcpy(so.nn_in, sv5.nn_in, 14 * sizeof(float));
            memcpy(so.nn_out, sv5.nn_out, 5 * sizeof(float));
            so.pain_accum = sv5.pain_accum; so.prev_total_mass = sv5.prev_total_mass;
            so.heading_x = sv5.heading_x; so.heading_y = sv5.heading_y; so.dipole_dist = sv5.dipole_dist;
            so.has_heading = sv5.has_heading; so.has_prev_com = sv5.has_prev_com;
            so.com_wx = sv5.com_wx; so.com_wy = sv5.com_wy;
            so.core_com_tx = sv5.core_com_tx; so.core_com_ty = sv5.core_com_ty;
            so.eye_com_wx = sv5.eye_com_wx; so.eye_com_wy = sv5.eye_com_wy;
            so.prev_com_wx = sv5.prev_com_wx; so.prev_com_wy = sv5.prev_com_wy;
            so.last_speed = sv5.last_speed; so.clean_steps = sv5.clean_steps;
            so.last_mass = sv5.last_mass; so.peak_mass = sv5.peak_mass;
            so.starve_steps = sv5.starve_steps; so.bud_cooldown = sv5.bud_cooldown;
            so.detach_steps = sv5.detach_steps;
            so.last_kernel_heading_ang = sv5.last_kernel_heading_ang;
            so.has_oriented_kernels = sv5.has_oriented_kernels;
        } else {
            CflSnapOrgV2 sv2;
            if (fread(&sv2, sizeof(sv2), 1, fp) != 1 || sv2.slot < 0 || sv2.slot >= w->max_orgs) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
            so.slot = sv2.slot;
            so.id = sv2.id; so.parent_id = sv2.parent_id; so.founder_id = sv2.founder_id;
            so.lineage_tag = sv2.lineage_tag; so.generation = sv2.generation;
            so.birth_step = sv2.birth_step; so.age = sv2.age;
            so.ox = sv2.ox; so.oy = sv2.oy;
            so.genome.n_ch = sv2.genome.n_ch;
            so.genome.R = sv2.genome.R;
            so.genome.flow_scale = sv2.genome.flow_scale;
            so.genome.rep_scale = sv2.genome.rep_scale;
            so.genome.theta_A = sv2.genome.theta_A;
            so.genome.n_steric = sv2.genome.n_steric;
            so.genome.bud_mass_thresh = sv2.genome.bud_mass_thresh;
            so.genome.bud_frac = sv2.genome.bud_frac;
            memcpy(so.genome.kin_tag, sv2.genome.kin_tag, sizeof(so.genome.kin_tag));
            memcpy(so.genome.neut, sv2.genome.neut, sizeof(so.genome.neut));
            for (int c = 0; c < CFL_MAX_CH; c++) {
                so.genome.organs[c].type = sv2.genome.organs[c].type;
                so.genome.organs[c].k_self = sv2.genome.organs[c].k_self;
                so.genome.organs[c].k_from_core = sv2.genome.organs[c].k_from_core;
                so.genome.organs[c].k_to_core = sv2.genome.organs[c].k_to_core;
                so.genome.organs[c].h_from_prop = sv2.genome.organs[c].h_from_prop;
                so.genome.organs[c].h_bilat = sv2.genome.organs[c].h_bilat;
                so.genome.organs[c].dev_mass_thresh = sv2.genome.organs[c].dev_mass_thresh;
                so.genome.organs[c].target_frac = sv2.genome.organs[c].target_frac;
                so.genome.organs[c].init_angle = sv2.genome.organs[c].init_angle;
                so.genome.organs[c].init_radius = sv2.genome.organs[c].init_radius;
                so.genome.organs[c].gland_rx = sv2.genome.organs[c].gland_rx;
            }
            migrate_ctrnn_v5_to_v7(&sv2.genome.brain, &so.genome.brain);
            memcpy(so.organ_expressed, sv2.organ_expressed, sizeof(so.organ_expressed));
            memcpy(so.organ_age, sv2.organ_age, sizeof(so.organ_age));
            so.embryo_axis_x = sv2.embryo_axis_x; so.embryo_axis_y = sv2.embryo_axis_y;
            memcpy(so.nn_state, sv2.nn_state, sizeof(so.nn_state));
            memcpy(so.nn_in, sv2.nn_in, 14 * sizeof(float));
            memcpy(so.nn_out, sv2.nn_out, 5 * sizeof(float));
            so.pain_accum = sv2.pain_accum; so.prev_total_mass = sv2.prev_total_mass;
            so.heading_x = sv2.heading_x; so.heading_y = sv2.heading_y; so.dipole_dist = sv2.dipole_dist;
            so.has_heading = sv2.has_heading; so.has_prev_com = sv2.has_prev_com;
            so.com_wx = sv2.com_wx; so.com_wy = sv2.com_wy;
            so.core_com_tx = sv2.core_com_tx; so.core_com_ty = sv2.core_com_ty;
            so.eye_com_wx = sv2.eye_com_wx; so.eye_com_wy = sv2.eye_com_wy;
            so.prev_com_wx = sv2.prev_com_wx; so.prev_com_wy = sv2.prev_com_wy;
            so.last_speed = sv2.last_speed; so.clean_steps = sv2.clean_steps;
            so.last_mass = sv2.last_mass; so.peak_mass = sv2.peak_mass;
            so.starve_steps = sv2.starve_steps; so.bud_cooldown = sv2.bud_cooldown;
            so.detach_steps = sv2.detach_steps;
        }
        CflOrg *o = &w->orgs[so.slot];
        for (int c = 0; c < CFL_MAX_CH; c++) {
            if (!o->A[c]) o->A[c] = alloc_f32(ttot);
            else memset(o->A[c], 0, ttot * sizeof(float));
        }
        o->alive = true;
        o->id = so.id; o->parent_id = so.parent_id; o->founder_id = so.founder_id;
        o->lineage_tag = so.lineage_tag; o->generation = so.generation;
        o->birth_step = so.birth_step; o->age = so.age;
        o->ox = so.ox; o->oy = so.oy;
        o->genome = so.genome;
        for (int c = 0; c < CFL_MAX_CH; c++) {
            o->organ_expressed[c] = so.organ_expressed[c] != 0;
            o->organ_age[c] = so.organ_age[c];
        }
        o->embryo_axis_x = so.embryo_axis_x; o->embryo_axis_y = so.embryo_axis_y;
        memcpy(o->nn_state, so.nn_state, sizeof(o->nn_state));
        memcpy(o->nn_in, so.nn_in, sizeof(o->nn_in));
        memcpy(o->nn_out, so.nn_out, sizeof(o->nn_out));
        o->pain_accum = so.pain_accum; o->prev_total_mass = so.prev_total_mass;
        o->heading_x = so.heading_x; o->heading_y = so.heading_y; o->dipole_dist = so.dipole_dist;
        o->has_heading = so.has_heading != 0;
        o->has_prev_com = so.has_prev_com != 0;
        o->com_wx = so.com_wx; o->com_wy = so.com_wy;
        o->core_com_tx = so.core_com_tx; o->core_com_ty = so.core_com_ty;
        o->eye_com_wx = so.eye_com_wx; o->eye_com_wy = so.eye_com_wy;
        o->prev_com_wx = so.prev_com_wx; o->prev_com_wy = so.prev_com_wy;
        o->last_speed = so.last_speed; o->last_swim_fwd = so.last_swim_fwd; o->clean_steps = so.clean_steps;
        o->last_mass = so.last_mass; o->peak_mass = so.peak_mass;
        o->starve_steps = so.starve_steps; o->bud_cooldown = so.bud_cooldown;
        o->detach_steps = so.detach_steps;
        o->last_kernel_heading_ang = so.last_kernel_heading_ang;
        o->has_oriented_kernels = so.has_oriented_kernels != 0;
        o->tent_touch = so.tent_touch;
        o->grapple_dx = so.grapple_dx;
        o->grapple_dy = so.grapple_dy;
        o->anchor_damp = (so.anchor_damp > 0.0f && so.anchor_damp <= 1.0f) ? so.anchor_damp : 1.0f;
        o->has_o_eff_pre = false;
        o->has_col_pre = false;
        o->dH_org = 0.0; o->dS_org = 0.0; o->dRoundoff_org = 0.0;

        for (int c = 0; c < o->genome.n_ch; c++) {
            if (fread(o->A[c], sizeof(float), ttot, fp) != ttot) {
                fclose(fp); cfl_destroy(w); return NULL;
            }
        }
        if (h.version >= 3) {
            rebuild_org_kernels_at(w, o, o->has_oriented_kernels, o->last_kernel_heading_ang);
        } else {
            cfl_rebuild_org_kernels(w, o);
        }
    }
    fclose(fp);
    return w;
}

// =========================================================================
// `.alife` Replay Export (compatible with web/replay.html!)
// =========================================================================
typedef struct __attribute__((packed)) {
    char     magic[8];
    uint32_t version;
    uint32_t sim_N;
    uint32_t rec_N;
    uint32_t n_channels;
    uint32_t n_frames;
    uint32_t frame_stride;
    float    dt;
    float    max_A;
    float    max_W;
    uint32_t flags;
    uint8_t  reserved[24];
} CflAlifeHeader;

static inline uint8_t q8(float v) {
    int x = (int)lroundf(clampf(v, 0.0f, 1.0f) * 255.0f);
    return (uint8_t)(x < 0 ? 0 : (x > 255 ? 255 : x));
}

struct CflRecorder {
    FILE    *fp;
    FILE    *jfp;
    int      sim_N;
    int      rec_N;
    int      n_frames;
    bool     is_closeup;
    bool     is_quad;
    bool     export_orgs;
    int      crop_N;
    int      tracked_founder_id;
    int      quad_founder_ids[4];
    CflAlifeHeader hdr;
    uint8_t *buf;
    float   *cCore, *cProp, *cShell, *cEye, *cGland, *cPredGl, *cGang, *cTox, *cFin, *cTent, *cM, *cLin;
};

void cfl_rec_set_export_orgs(CflRecorder *r, bool enable) {
    if (r) r->export_orgs = enable;
}

static void rec_write_hists_and_orgs(FILE *jfp, const CflWorld *w,
                                     const int c_hist[CFL_MAX_CH + 1],
                                     const int h_hist[CFL_MAX_H + 1],
                                     bool export_orgs) {
    fprintf(jfp, ",\"c_hist\":[");
    for (int c = 1; c <= CFL_MAX_CH; c++) fprintf(jfp, "%s%d", c > 1 ? "," : "", c_hist[c]);
    fprintf(jfp, "],\"h_hist\":[");
    for (int h = 0; h <= CFL_MAX_H; h++) fprintf(jfp, "%s%d", h > 0 ? "," : "", h_hist[h]);
    fprintf(jfp, "]");
    if (!export_orgs) return;
    fprintf(jfp, ",\"orgs\":[");
    int emitted = 0;
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        int rx = -1;
        float best_tf = -1.0f;
        uint32_t flg = 0;
        for (int c = 1; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            if (tp == ORG_PROPULSOR) flg |= 1u;
            else if (tp == ORG_SHELL) flg |= 2u;
            else if (tp == ORG_EYESPOT) flg |= 4u;
            else if (tp == ORG_GANGLION) flg |= 32u;
            else if (tp == ORG_TOXIN) flg |= 64u;
            else if (tp == ORG_FIN) flg |= 128u;
            else if (tp == ORG_TENTACLE) flg |= 256u;
            else if (tp == ORG_GLAND) {
                int grx = o->genome.organs[c].gland_rx;
                if (grx == RX_PRED) flg |= 8u;
                if (grx == RX_REEF) flg |= 16u;
                if (o->genome.organs[c].target_frac > best_tf) {
                    best_tf = o->genome.organs[c].target_frac;
                    rx = grx;
                }
            }
        }
        fprintf(jfp, "%s[%d,%d,%d,%d,%d,%u,%.1f,%.1f,%.1f]",
                emitted ? "," : "",
                o->id, o->generation, o->genome.n_ch, o->genome.brain.n_hidden,
                rx, flg, o->com_wx, o->com_wy, cfl_org_mass(o));
        emitted++;
    }
    fprintf(jfp, "]");
}

CflRecorder *cfl_rec_open(const char *alife_path, const char *json_path,
                          const char *label, int sim_N, int rec_N, int frame_stride, float dt) {
    if (rec_N <= 0 || rec_N > sim_N || (sim_N % rec_N) != 0) rec_N = sim_N;
    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    if (!fp || !jfp) { if (fp) fclose(fp); if (jfp) fclose(jfp); return NULL; }

    CflRecorder *r = calloc(1, sizeof(CflRecorder));
    r->fp = fp; r->jfp = jfp; r->sim_N = sim_N; r->rec_N = rec_N; r->n_frames = 0;

    memset(&r->hdr, 0, sizeof(r->hdr));
    memcpy(r->hdr.magic, "ALIFE01", 8);
    r->hdr.version = 1;
    r->hdr.sim_N = (uint32_t)sim_N;
    r->hdr.rec_N = (uint32_t)rec_N;
    r->hdr.n_channels = 20;
    r->hdr.n_frames = 0;
    r->hdr.frame_stride = (uint32_t)(frame_stride > 0 ? frame_stride : 1);
    r->hdr.dt = dt;
    r->hdr.max_A = 3.0f;
    r->hdr.max_W = 1.5f;
    r->hdr.flags = 15u | 0x20u | 0x80u;
    fwrite(&r->hdr, sizeof(r->hdr), 1, fp);

    fprintf(jfp, "{\"label\":\"%s\",\"sim_N\":%d,\"rec_N\":%d,\"frame_stride\":%d,\"frames\":[\n",
            label ? label : "CFL", sim_N, rec_N, frame_stride);

    size_t tot = (size_t)sim_N * (size_t)sim_N;
    size_t pbytes = (size_t)rec_N * (size_t)rec_N * 4;
    r->buf     = malloc(pbytes * 5);
    r->cCore   = calloc(tot, sizeof(float));
    r->cProp   = calloc(tot, sizeof(float));
    r->cShell  = calloc(tot, sizeof(float));
    r->cEye    = calloc(tot, sizeof(float));
    r->cGland  = calloc(tot, sizeof(float));
    r->cPredGl = calloc(tot, sizeof(float));
    r->cGang   = calloc(tot, sizeof(float));
    r->cTox    = calloc(tot, sizeof(float));
    r->cFin    = calloc(tot, sizeof(float));
    r->cTent   = calloc(tot, sizeof(float));
    r->cM      = calloc(tot, sizeof(float));
    r->cLin    = calloc(tot, sizeof(float));
    return r;
}

int cfl_rec_capture(CflRecorder *r, const CflWorld *w) {
    if (!r || !w) return 0;
    int N = w->p.N, tot = N * N, T = CFL_TILE_SIZE, maskN = N - 1;
    int RN = r->rec_N, ds = N / RN;
    size_t pbytes = (size_t)RN * (size_t)RN * 4;

    uint32_t step = (uint32_t)w->step_count;
    fwrite(&step, 4, 1, r->fp);

    memset(r->cCore,   0, (size_t)tot * 4); memset(r->cProp,   0, (size_t)tot * 4);
    memset(r->cShell,  0, (size_t)tot * 4); memset(r->cEye,    0, (size_t)tot * 4);
    memset(r->cGland,  0, (size_t)tot * 4); memset(r->cPredGl, 0, (size_t)tot * 4);
    memset(r->cGang,   0, (size_t)tot * 4);
    memset(r->cTox,    0, (size_t)tot * 4);
    memset(r->cFin,    0, (size_t)tot * 4);
    memset(r->cTent,   0, (size_t)tot * 4);
    memset(r->cM,      0, (size_t)tot * 4); memset(r->cLin,    0, (size_t)tot * 4);

    double m_sum = 0.0, ch_sum = 0.0, h_sum = 0.0;
    int n_alive = 0, max_gen = 0, n_headed = 0;
    int n_prop = 0, n_sh = 0, n_eye = 0, n_gl = 0, n_brn = 0, n_tox = 0, n_fin = 0, n_tent = 0;
    int c_hist[CFL_MAX_CH + 1] = {0};
    int h_hist[CFL_MAX_H + 1] = {0};
    double asp_sum = 0.0, asym_sum = 0.0;
    float hs_rec = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float sh_m_rec = fmaxf(w->p.shell_drag_mult, 1.0f);
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        n_alive++;
        if (o->generation > max_gen) max_gen = o->generation;
        if (o->genome.n_ch >= 1 && o->genome.n_ch <= CFL_MAX_CH) c_hist[o->genome.n_ch]++;
        if (o->genome.brain.n_hidden >= 0 && o->genome.brain.n_hidden <= CFL_MAX_H) h_hist[o->genome.brain.n_hidden]++;
        ch_sum += (double)o->genome.n_ch;
        h_sum += (double)o->genome.brain.n_hidden;
        m_sum += cfl_org_mass(o);
        if (o->genome.brain.n_hidden > CFL_BASE_H) n_brn++;
        bool hp = false, hs = false, he = false, hg = false, ht = false, hfn = false, htn = false;
        float lin_n = (float)((o->founder_id - 1) & 7) / 7.0f;
        double lcx = 0.0, lcy = 0.0, lm = 0.0;
        for (int c = 0; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            if (tp == ORG_PROPULSOR) hp = true;
            else if (tp == ORG_SHELL) hs = true;
            else if (tp == ORG_EYESPOT) he = true;
            else if (tp == ORG_GLAND) hg = true;
            else if (tp == ORG_TOXIN) ht = true;
            else if (tp == ORG_FIN) hfn = true;
            else if (tp == ORG_TENTACLE) htn = true;
            float pred_w = (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_PRED) ? 1.0f : 0.0f;
            bool is_loc = (tp == ORG_CORE || tp == ORG_PROPULSOR);
            const float *ac = o->A[c];
            for (int ty = 0; ty < T; ty++) {
                int wy = (o->oy + ty) & maskN;
                for (int tx = 0; tx < T; tx++) {
                    float v = ac[ty * T + tx];
                    if (v <= 1e-6f) continue;
                    if (is_loc) { lcx += (double)v * (double)tx; lcy += (double)v * (double)ty; lm += (double)v; }
                    int wi = wy * N + ((o->ox + tx) & maskN);
                    r->cM[wi] += v; r->cLin[wi] += v * lin_n;
                    if (tp == ORG_CORE)           r->cCore[wi]  += v;
                    else if (tp == ORG_PROPULSOR) r->cProp[wi]  += v;
                    else if (tp == ORG_SHELL)     r->cShell[wi] += v;
                    else if (tp == ORG_EYESPOT)   r->cEye[wi]   += v;
                    else if (tp == ORG_GANGLION)  r->cGang[wi]  += v;
                    else if (tp == ORG_TOXIN)     r->cTox[wi]   += v;
                    else if (tp == ORG_FIN)       r->cFin[wi]   += v;
                    else if (tp == ORG_TENTACLE)  r->cTent[wi]  += v;
                    else if (tp == ORG_GLAND) {
                        r->cGland[wi]  += v;
                        r->cPredGl[wi] += v * pred_w;
                    }
                }
            }
        }
        if (o->has_heading && hp && lm > 1e-6) {
            float cx = (float)(lcx / lm), cy = (float)(lcy / lm);
            float hx = o->heading_x, hy = o->heading_y, lx = -hy, ly = hx;
            float R_eff = (o->genome.R > 1.0f ? o->genome.R : 8.0f) * hs_rec;
            double n1 = 0.0, n2 = 0.0, den_lat = 0.0, vp = 0.0, den_par = 0.0, vl = 0.0, den_perp = 0.0;
            for (int c = 0; c < o->genome.n_ch; c++) {
                if (!o->organ_expressed[c] || !o->A[c]) continue;
                CflOrganType tp = o->genome.organs[c].type;
                if (tp == ORG_EYESPOT || tp == ORG_GANGLION) continue;
                double w_lat  = (tp == ORG_SHELL) ? (double)sh_m_rec : ((tp == ORG_FIN && w->p.enable_fin) ? 2.20 : 1.0);
                double w_par  = (tp == ORG_SHELL) ? (double)sh_m_rec : 1.0;
                double w_perp = (tp == ORG_SHELL) ? (double)sh_m_rec : ((tp == ORG_FIN && w->p.enable_fin) ? 0.15 : 1.0);
                const float *ac = o->A[c];
                for (int ty = 0; ty < T; ty++) {
                    float dy = (float)ty - cy;
                    for (int tx = 0; tx < T; tx++) {
                        float v = ac[ty * T + tx];
                        if (v <= 1e-6f) continue;
                        float dx = (float)tx - cx;
                        double rp = (double)(dx * hx + dy * hy);
                        double yl = (double)(dx * lx + dy * ly);
                        double wl = w_lat * (double)v, wp = w_par * (double)v, wr = w_perp * (double)v;
                        n1 += wl * yl; n2 += wl * yl * fabs(yl); den_lat += wl;
                        vp += wp * rp * rp; den_par += wp;
                        vl += wr * yl * yl; den_perp += wr;
                    }
                }
            }
            if (den_lat > 1e-6 && den_par > 1e-6 && den_perp > 1e-6) {
                float e1 = (float)(n1 / (den_lat * (double)R_eff));
                float e2 = (float)(n2 / (den_lat * (double)R_eff * (double)R_eff));
                float ey = clampf(e1 + 0.65f * e2, -1.0f, 1.0f);
                float fin = clampf(sqrtf(((float)(vl / den_perp) + 1.0f) / ((float)(vp / den_par) + 1.0f)), 0.30f, 3.0f);
                asp_sum += (double)(1.0f / fin);
                asym_sum += (double)fabsf(ey);
                n_headed++;
            }
        }
        if (hp) n_prop++;
        if (hs) n_sh++;
        if (he) n_eye++;
        if (hg) n_gl++;
        if (ht) n_tox++;
        if (hfn) n_fin++;
        if (htn) n_tent++;
    }

    double f0_s = 0.0, f1_s = 0.0, fd_s = 0.0;
    int mat_px = 0, rf_px = 0;
    for (int i = 0; i < tot; i++) {
        f0_s += (double)w->F0[i]; f1_s += (double)w->F1[i]; fd_s += (double)w->Fdet[i];
        if (w->B[i] >= 0.05f) mat_px++;
        if (w->B[i] >= 0.35f) rf_px++;
    }

    uint8_t *t0 = r->buf, *t1 = r->buf + pbytes, *t2 = r->buf + 2 * pbytes, *t3 = r->buf + 3 * pbytes, *t4 = r->buf + 4 * pbytes;
    float inv_box = 1.0f / (float)(ds * ds);
    for (int ry = 0; ry < RN; ry++) {
        for (int rx = 0; rx < RN; rx++) {
            float sc = 0, sp = 0, ss = 0, se = 0, sg = 0, spr = 0, sgn = 0, stx = 0, sfn = 0, stn = 0, sm = 0, sl = 0;
            float sf0 = 0, sf1 = 0, sfd = 0, sb = 0, stp = 0, sbz = 0;
            for (int dy = 0; dy < ds; dy++) {
                int y = ry * ds + dy;
                for (int dx = 0; dx < ds; dx++) {
                    int wi = y * N + (rx * ds + dx);
                    sc  += r->cCore[wi];   sp  += r->cProp[wi];
                    ss  += r->cShell[wi];  se  += r->cEye[wi];
                    sg  += r->cGland[wi];  spr += r->cPredGl[wi];
                    sgn += r->cGang[wi];   stx += r->cTox[wi];
                    sfn += r->cFin[wi];    stn += r->cTent[wi];
                    sm  += r->cM[wi];      sl  += r->cLin[wi];
                    sf0 += w->F0[wi];      sf1 += w->F1[wi];
                    sfd += w->Fdet[wi];    sb  += w->B[wi];
                    stp += w->T[wi];
                    sbz += 0.5f + 0.5f * (w->w_shallows[wi] - w->w_trench[wi]);
                }
            }
            int o = (ry * RN + rx) * 4;
            float lin_v = (sm > 1e-6f) ? (sl / sm) : 0.0f;
            t0[o+0] = q8((sc  * inv_box) / 2.5f);
            t0[o+1] = q8((sp  * inv_box) / 2.5f);
            t0[o+2] = q8(sf0  * inv_box);
            t0[o+3] = q8(sb   * inv_box);
            t1[o+0] = q8(lin_v);
            t1[o+1] = q8(sf1  * inv_box);
            t1[o+2] = q8((ss  * inv_box) / 2.0f);
            t1[o+3] = q8((se  * inv_box) / 1.5f);
            t2[o+0] = q8(sfd  * inv_box);
            t2[o+1] = q8((sg  * inv_box) / 2.0f);
            t2[o+2] = q8((spr * inv_box) / 2.0f);
            t2[o+3] = q8(sbz  * inv_box);
            t3[o+0] = q8((sgn * inv_box) / 1.5f);
            t3[o+1] = q8((stx * inv_box) / 1.5f);
            t3[o+2] = q8((stp * inv_box) * 2.0f);
            t3[o+3] = q8((sfn * inv_box) / 1.5f);
            t4[o+0] = q8((stn * inv_box) / 1.5f);
            t4[o+1] = 0; t4[o+2] = 0; t4[o+3] = 0;
        }
    }
    fwrite(r->buf, 1, pbytes * 5, r->fp);

    double inv_n = n_alive > 0 ? 1.0 / (double)n_alive : 0.0;
    int sh_q_rec = -1;
    int sh_t_rec = cfl_eval_shock(w->step_count, w->p.seed, w->p.enable_shocks,
                                  w->p.shock_period, w->p.shock_dur, &sh_q_rec);
    double mean_asp  = (n_headed > 0) ? (asp_sum  / (double)n_headed) : 1.0;
    double mean_asym = (n_headed > 0) ? (asym_sum / (double)n_headed) : 0.0;
    fprintf(r->jfp,
        "%s  {\"step\":%u,\"mass\":%.1f,\"alive\":%d,\"max_gen\":%d,\"mean_C\":%.2f,\"mean_H\":%.2f,"
        "\"prop_pct\":%.1f,\"shell_pct\":%.1f,\"eye_pct\":%.1f,\"gland_pct\":%.1f,\"brn_pct\":%.1f,\"tox_pct\":%.1f,\"fin_pct\":%.1f,\"tent_pct\":%.1f,\"shock\":%d,"
        "\"mean_aspect\":%.3f,\"mean_asym\":%.4f,"
        "\"mat_pct\":%.2f,\"rf_pct\":%.2f,\"mean_F0\":%.3f,\"mean_F1\":%.3f,\"mean_Fdet\":%.3f,\"rel_dE\":%.2e",
        (r->n_frames > 0) ? ",\n" : "",
        step, m_sum, n_alive, max_gen,
        ch_sum * inv_n, h_sum * inv_n,
        100.0 * n_prop * inv_n, 100.0 * n_sh * inv_n, 100.0 * n_eye * inv_n,
        100.0 * n_gl * inv_n, 100.0 * n_brn * inv_n, 100.0 * n_tox * inv_n, 100.0 * n_fin * inv_n, 100.0 * n_tent * inv_n, sh_t_rec,
        mean_asp, mean_asym,
        100.0 * mat_px / tot, 100.0 * rf_px / tot,
        f0_s / tot, f1_s / tot, fd_s / tot,
        cfl_ledger_rel_err(w));
    rec_write_hists_and_orgs(r->jfp, w, c_hist, h_hist, r->export_orgs);
    fprintf(r->jfp, "}");
    r->n_frames++;
    return 1;
}

CflRecorder *cfl_rec_open_closeup(const char *alife_path, const char *json_path,
                                  const char *label, int sim_N, int crop_N,
                                  int frame_stride, float dt) {
    if (crop_N <= 0) crop_N = 64;
    if (crop_N > sim_N) crop_N = sim_N;
    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    if (!fp || !jfp) { if (fp) fclose(fp); if (jfp) fclose(jfp); return NULL; }

    CflRecorder *r = calloc(1, sizeof(CflRecorder));
    r->fp = fp; r->jfp = jfp; r->sim_N = sim_N; r->rec_N = crop_N; r->n_frames = 0;
    r->is_closeup = true; r->crop_N = crop_N; r->tracked_founder_id = 0;

    memset(&r->hdr, 0, sizeof(r->hdr));
    memcpy(r->hdr.magic, "ALIFE01", 8);
    r->hdr.version = 1;
    r->hdr.sim_N = (uint32_t)sim_N;
    r->hdr.rec_N = (uint32_t)crop_N;
    r->hdr.n_channels = 20;
    r->hdr.n_frames = 0;
    r->hdr.frame_stride = (uint32_t)(frame_stride > 0 ? frame_stride : 1);
    r->hdr.dt = dt;
    r->hdr.max_A = 3.0f;
    r->hdr.max_W = 1.5f;
    r->hdr.flags = 15u | 0x10u | 0x20u | 0x80u; // 0x10 = closeup, 0x20 = 16-ch, 0x80 = 20-ch tentacle
    fwrite(&r->hdr, sizeof(r->hdr), 1, fp);

    fprintf(jfp, "{\"label\":\"%s\",\"sim_N\":%d,\"rec_N\":%d,\"frame_stride\":%d,\"closeup\":true,\"crop_N\":%d,\"frames\":[\n",
            label ? label : "CFL-Closeup", sim_N, crop_N, frame_stride, crop_N);

    size_t ctot = (size_t)crop_N * (size_t)crop_N;
    size_t pbytes = ctot * 4;
    r->buf     = malloc(pbytes * 5);
    r->cCore   = calloc(ctot, sizeof(float));
    r->cProp   = calloc(ctot, sizeof(float));
    r->cShell  = calloc(ctot, sizeof(float));
    r->cEye    = calloc(ctot, sizeof(float));
    r->cGland  = calloc(ctot, sizeof(float));
    r->cPredGl = calloc(ctot, sizeof(float));
    r->cGang   = calloc(ctot, sizeof(float));
    r->cTox    = calloc(ctot, sizeof(float));
    r->cFin    = calloc(ctot, sizeof(float));
    r->cTent   = calloc(ctot, sizeof(float));
    r->cM      = calloc(ctot, sizeof(float));
    r->cLin    = calloc(ctot, sizeof(float));
    return r;
}

int cfl_rec_capture_closeup(CflRecorder *r, const CflWorld *w, int *target_org_id) {
    if (!r || !w || !r->is_closeup) return 0;
    int N = w->p.N, tot = N * N, T = CFL_TILE_SIZE, maskN = N - 1;
    int CN = r->crop_N, halfC = CN / 2;
    size_t ctot = (size_t)CN * (size_t)CN;
    size_t pbytes = ctot * 4;

    // Locate target organism (or select highest-complexity/fastest alive organism, preferring same founder_id)
    const CflOrg *target = NULL;
    int wanted_id = target_org_id ? *target_org_id : 0;
    if (wanted_id > 0) {
        for (int i = 0; i < w->max_orgs; i++) {
            if (w->orgs[i].alive && w->orgs[i].id == wanted_id) {
                target = &w->orgs[i];
                break;
            }
        }
    }
    if (!target) {
        double best_score = -1e18;
        int pref_fid = r->tracked_founder_id;
        for (int pass = 0; pass < 2 && !target; pass++) {
            for (int i = 0; i < w->max_orgs; i++) {
                const CflOrg *o = &w->orgs[i];
                if (!o->alive) continue;
                if (pass == 0 && pref_fid > 0 && o->founder_id != pref_fid) continue;
                double sc = (double)o->genome.n_ch * 100.0 + (double)o->last_speed * 200.0 + 0.01 * (double)o->last_mass;
                if (sc > best_score) {
                    best_score = sc;
                    target = o;
                }
            }
            if (pass == 0 && !target && pref_fid <= 0) break;
        }
    }
    if (target) {
        if (target_org_id) *target_org_id = target->id;
        r->tracked_founder_id = target->founder_id;
    }

    int tid = target ? target->id : 0;
    float twx = target ? target->com_wx : (0.5f * (float)N);
    float twy = target ? target->com_wy : (0.5f * (float)N);
    int tC = target ? target->genome.n_ch : 0;
    int tgen = target ? target->generation : 0;
    int cx = ((int)lroundf(twx)) & maskN;
    int cy = ((int)lroundf(twy)) & maskN;
    int x0 = (cx - halfC) & maskN;
    int y0 = (cy - halfC) & maskN;

    uint32_t step = (uint32_t)w->step_count;
    fwrite(&step, 4, 1, r->fp);

    memset(r->cCore,   0, ctot * 4); memset(r->cProp,   0, ctot * 4);
    memset(r->cShell,  0, ctot * 4); memset(r->cEye,    0, ctot * 4);
    memset(r->cGland,  0, ctot * 4); memset(r->cPredGl, 0, ctot * 4);
    memset(r->cGang,   0, ctot * 4);
    memset(r->cTox,    0, ctot * 4);
    memset(r->cFin,    0, ctot * 4);
    memset(r->cTent,   0, ctot * 4);
    memset(r->cM,      0, ctot * 4); memset(r->cLin,    0, ctot * 4);

    double m_sum = 0.0, ch_sum = 0.0, h_sum = 0.0;
    int n_alive = 0, max_gen = 0;
    int n_prop = 0, n_sh = 0, n_eye = 0, n_gl = 0, n_brn = 0, n_tox = 0;
    int c_hist[CFL_MAX_CH + 1] = {0};
    int h_hist[CFL_MAX_H + 1] = {0};
    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        n_alive++;
        if (o->generation > max_gen) max_gen = o->generation;
        if (o->genome.n_ch >= 1 && o->genome.n_ch <= CFL_MAX_CH) c_hist[o->genome.n_ch]++;
        if (o->genome.brain.n_hidden >= 0 && o->genome.brain.n_hidden <= CFL_MAX_H) h_hist[o->genome.brain.n_hidden]++;
        ch_sum += (double)o->genome.n_ch;
        h_sum += (double)o->genome.brain.n_hidden;
        m_sum += cfl_org_mass(o);
        if (o->genome.brain.n_hidden > CFL_BASE_H) n_brn++;
        bool hp = false, hs = false, he = false, hg = false, ht = false;
        for (int c = 1; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            if (tp == ORG_PROPULSOR) hp = true;
            else if (tp == ORG_SHELL) hs = true;
            else if (tp == ORG_EYESPOT) he = true;
            else if (tp == ORG_GLAND) hg = true;
            else if (tp == ORG_TOXIN) ht = true;
        }
        if (hp) n_prop++;
        if (hs) n_sh++;
        if (he) n_eye++;
        if (hg) n_gl++;
        if (ht) n_tox++;

        // Check if organism tile overlaps the [x0, x0+CN) x [y0, y0+CN) crop window
        int dxo = (o->ox - x0) & maskN;
        int dyo = (o->oy - y0) & maskN;
        if ((dxo >= CN && dxo <= N - T) || (dyo >= CN && dyo <= N - T)) continue;

        float lin_n = (float)((o->founder_id - 1) & 7) / 7.0f;
        for (int c = 0; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            float pred_w = (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_PRED) ? 1.0f : 0.0f;
            const float *ac = o->A[c];
            for (int ry = 0; ry < CN; ry++) {
                int wy = (y0 + ry) & maskN;
                int ty = (wy - o->oy) & maskN;
                if (ty >= T) continue;
                for (int rx = 0; rx < CN; rx++) {
                    int wx = (x0 + rx) & maskN;
                    int tx = (wx - o->ox) & maskN;
                    if (tx >= T) continue;
                    float v = ac[ty * T + tx];
                    if (v <= 1e-6f) continue;
                    int ci = ry * CN + rx;
                    r->cM[ci] += v; r->cLin[ci] += v * lin_n;
                    if (tp == ORG_CORE)           r->cCore[ci]  += v;
                    else if (tp == ORG_PROPULSOR) r->cProp[ci]  += v;
                    else if (tp == ORG_SHELL)     r->cShell[ci] += v;
                    else if (tp == ORG_EYESPOT)   r->cEye[ci]   += v;
                    else if (tp == ORG_GANGLION)  r->cGang[ci]  += v;
                    else if (tp == ORG_TOXIN)     r->cTox[ci]   += v;
                    else if (tp == ORG_FIN)       r->cFin[ci]   += v;
                    else if (tp == ORG_TENTACLE)  r->cTent[ci]  += v;
                    else if (tp == ORG_GLAND) {
                        r->cGland[ci]  += v;
                        r->cPredGl[ci] += v * pred_w;
                    }
                }
            }
        }
    }

    double f0_s = 0.0, f1_s = 0.0, fd_s = 0.0;
    int mat_px = 0, rf_px = 0;
    for (int i = 0; i < tot; i++) {
        f0_s += (double)w->F0[i]; f1_s += (double)w->F1[i]; fd_s += (double)w->Fdet[i];
        if (w->B[i] >= 0.05f) mat_px++;
        if (w->B[i] >= 0.35f) rf_px++;
    }

    uint8_t *t0 = r->buf, *t1 = r->buf + pbytes, *t2 = r->buf + 2 * pbytes, *t3 = r->buf + 3 * pbytes, *t4 = r->buf + 4 * pbytes;
    for (int ry = 0; ry < CN; ry++) {
        int wy = (y0 + ry) & maskN;
        for (int rx = 0; rx < CN; rx++) {
            int wx = (x0 + rx) & maskN;
            int wi = wy * N + wx;
            int ci = ry * CN + rx;
            int o = ci * 4;
            float sm = r->cM[ci];
            float lin_v = (sm > 1e-6f) ? (r->cLin[ci] / sm) : 0.0f;
            float sbz = 0.5f + 0.5f * (w->w_shallows[wi] - w->w_trench[wi]);
            t0[o+0] = q8(r->cCore[ci] / 2.5f);
            t0[o+1] = q8(r->cProp[ci] / 2.5f);
            t0[o+2] = q8(w->F0[wi]);
            t0[o+3] = q8(w->B[wi]);
            t1[o+0] = q8(lin_v);
            t1[o+1] = q8(w->F1[wi]);
            t1[o+2] = q8(r->cShell[ci] / 2.0f);
            t1[o+3] = q8(r->cEye[ci] / 1.5f);
            t2[o+0] = q8(w->Fdet[wi]);
            t2[o+1] = q8(r->cGland[ci] / 2.0f);
            t2[o+2] = q8(r->cPredGl[ci] / 2.0f);
            t2[o+3] = q8(sbz);
            t3[o+0] = q8(r->cGang[ci] / 1.5f);
            t3[o+1] = q8(r->cTox[ci] / 1.5f);
            t3[o+2] = q8(w->T[wi] * 2.0f);
            t3[o+3] = q8(r->cFin[ci] / 1.5f);
            t4[o+0] = q8(r->cTent[ci] / 1.5f);
            t4[o+1] = 0; t4[o+2] = 0; t4[o+3] = 0;
        }
    }
    fwrite(r->buf, 1, pbytes * 5, r->fp);

    double inv_n = n_alive > 0 ? 1.0 / (double)n_alive : 0.0;
    fprintf(r->jfp,
        "%s  {\"step\":%u,\"mass\":%.1f,\"alive\":%d,\"max_gen\":%d,\"mean_C\":%.2f,\"mean_H\":%.2f,"
        "\"prop_pct\":%.1f,\"shell_pct\":%.1f,\"eye_pct\":%.1f,\"gland_pct\":%.1f,\"brn_pct\":%.1f,\"tox_pct\":%.1f,"
        "\"mat_pct\":%.2f,\"rf_pct\":%.2f,\"mean_F0\":%.3f,\"mean_F1\":%.3f,\"mean_Fdet\":%.3f,\"rel_dE\":%.2e,"
        "\"tracked_id\":%d,\"tracked_x\":%.2f,\"tracked_y\":%.2f,\"tracked_C\":%d,\"tracked_gen\":%d",
        (r->n_frames > 0) ? ",\n" : "",
        step, m_sum, n_alive, max_gen,
        ch_sum * inv_n, h_sum * inv_n,
        100.0 * n_prop * inv_n, 100.0 * n_sh * inv_n, 100.0 * n_eye * inv_n,
        100.0 * n_gl * inv_n, 100.0 * n_brn * inv_n, 100.0 * n_tox * inv_n,
        100.0 * mat_px / tot, 100.0 * rf_px / tot,
        f0_s / tot, f1_s / tot, fd_s / tot,
        cfl_ledger_rel_err(w),
        tid, twx, twy, tC, tgen);
    rec_write_hists_and_orgs(r->jfp, w, c_hist, h_hist, false);
    fprintf(r->jfp, "}");
    r->n_frames++;
    return 1;
}

CflRecorder *cfl_rec_open_quad(const char *alife_path, const char *json_path,
                               const char *label, int sim_N, int pane_crop_N,
                               int frame_stride, float dt) {
    if (pane_crop_N <= 0) pane_crop_N = 64;
    if (pane_crop_N > sim_N / 2) pane_crop_N = sim_N / 2;
    int rec_N = pane_crop_N * 2;
    FILE *fp = fopen(alife_path, "wb");
    FILE *jfp = fopen(json_path, "w");
    if (!fp || !jfp) { if (fp) fclose(fp); if (jfp) fclose(jfp); return NULL; }

    CflRecorder *r = calloc(1, sizeof(CflRecorder));
    r->fp = fp; r->jfp = jfp; r->sim_N = sim_N; r->rec_N = rec_N; r->n_frames = 0;
    r->is_closeup = true; r->is_quad = true; r->crop_N = pane_crop_N;

    memset(&r->hdr, 0, sizeof(r->hdr));
    memcpy(r->hdr.magic, "ALIFE01", 8);
    r->hdr.version = 1;
    r->hdr.sim_N = (uint32_t)sim_N;
    r->hdr.rec_N = (uint32_t)rec_N;
    r->hdr.n_channels = 20;
    r->hdr.n_frames = 0;
    r->hdr.frame_stride = (uint32_t)(frame_stride > 0 ? frame_stride : 1);
    r->hdr.dt = dt;
    r->hdr.max_A = 3.0f;
    r->hdr.max_W = 1.5f;
    r->hdr.flags = 15u | 0x10u | 0x20u | 0x40u | 0x80u; // 0x40 = 2x2 quad, 0x80 = 20-ch tentacle
    fwrite(&r->hdr, sizeof(r->hdr), 1, fp);

    fprintf(jfp, "{\"label\":\"%s\",\"sim_N\":%d,\"rec_N\":%d,\"frame_stride\":%d,\"closeup\":true,\"quad\":true,\"crop_N\":%d,\"frames\":[\n",
            label ? label : "CFL-Quad", sim_N, rec_N, frame_stride, pane_crop_N);

    size_t qtot = (size_t)rec_N * (size_t)rec_N;
    size_t pbytes = qtot * 4;
    r->buf     = malloc(pbytes * 5);
    r->cCore   = calloc(qtot, sizeof(float));
    r->cProp   = calloc(qtot, sizeof(float));
    r->cShell  = calloc(qtot, sizeof(float));
    r->cEye    = calloc(qtot, sizeof(float));
    r->cGland  = calloc(qtot, sizeof(float));
    r->cPredGl = calloc(qtot, sizeof(float));
    r->cGang   = calloc(qtot, sizeof(float));
    r->cTox    = calloc(qtot, sizeof(float));
    r->cFin    = calloc(qtot, sizeof(float));
    r->cTent   = calloc(qtot, sizeof(float));
    r->cM      = calloc(qtot, sizeof(float));
    r->cLin    = calloc(qtot, sizeof(float));
    return r;
}

int cfl_rec_capture_quad(CflRecorder *r, const CflWorld *w, int target_org_ids[4]) {
    if (!r || !w || !r->is_quad) return 0;
    int N = w->p.N, tot = N * N, T = CFL_TILE_SIZE, maskN = N - 1;
    int CN = r->crop_N, halfC = CN / 2, RN = r->rec_N;
    size_t qtot = (size_t)RN * (size_t)RN;
    size_t pbytes = qtot * 4;

    int x0s[4], y0s[4], tids[4] = {0, 0, 0, 0};
    for (int q = 0; q < 4; q++) {
        const CflOrg *target = NULL;
        int want = target_org_ids ? target_org_ids[q] : 0;
        if (want > 0) {
            for (int i = 0; i < w->max_orgs; i++) {
                if (w->orgs[i].alive && w->orgs[i].id == want) { target = &w->orgs[i]; break; }
            }
        }
        if (!target) {
            double best = -1e18;
            int pfid = r->quad_founder_ids[q];
            for (int pass = 0; pass < 2 && !target; pass++) {
                for (int i = 0; i < w->max_orgs; i++) {
                    const CflOrg *o = &w->orgs[i];
                    if (!o->alive) continue;
                    if (pass == 0 && pfid > 0 && o->founder_id != pfid) continue;
                    bool used = false;
                    for (int j = 0; j < q; j++) if (o->id == tids[j]) used = true;
                    if (used) continue;
                    double sc = (double)o->genome.n_ch * 100.0 + (double)o->last_speed * 200.0 + 0.05 * cfl_org_mass(o);
                    if (sc > best) { best = sc; target = o; }
                }
                if (pass == 0 && pfid <= 0) break;
            }
        }
        if (target) {
            tids[q] = target->id;
            if (target_org_ids) target_org_ids[q] = target->id;
            r->quad_founder_ids[q] = target->founder_id;
            x0s[q] = (((int)lroundf(target->com_wx)) - halfC) & maskN;
            y0s[q] = (((int)lroundf(target->com_wy)) - halfC) & maskN;
        } else {
            x0s[q] = (N / 2 - halfC) & maskN;
            y0s[q] = (N / 2 - halfC) & maskN;
        }
    }

    uint32_t step = (uint32_t)w->step_count;
    fwrite(&step, 4, 1, r->fp);

    memset(r->cCore,   0, qtot * 4); memset(r->cProp,   0, qtot * 4);
    memset(r->cShell,  0, qtot * 4); memset(r->cEye,    0, qtot * 4);
    memset(r->cGland,  0, qtot * 4); memset(r->cPredGl, 0, qtot * 4);
    memset(r->cGang,   0, qtot * 4); memset(r->cTox,    0, qtot * 4);
    memset(r->cFin,    0, qtot * 4);
    memset(r->cTent,   0, qtot * 4);
    memset(r->cM,      0, qtot * 4); memset(r->cLin,    0, qtot * 4);

    double m_sum = 0.0, ch_sum = 0.0, h_sum = 0.0;
    int n_alive = 0, max_gen = 0;
    int n_prop = 0, n_sh = 0, n_eye = 0, n_gl = 0, n_brn = 0, n_tox = 0;
    int c_hist[CFL_MAX_CH + 1] = {0};
    int h_hist[CFL_MAX_H + 1] = {0};

    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        n_alive++;
        if (o->generation > max_gen) max_gen = o->generation;
        if (o->genome.n_ch >= 1 && o->genome.n_ch <= CFL_MAX_CH) c_hist[o->genome.n_ch]++;
        if (o->genome.brain.n_hidden >= 0 && o->genome.brain.n_hidden <= CFL_MAX_H) h_hist[o->genome.brain.n_hidden]++;
        ch_sum += (double)o->genome.n_ch;
        h_sum += (double)o->genome.brain.n_hidden;
        m_sum += cfl_org_mass(o);
        if (o->genome.brain.n_hidden > CFL_BASE_H) n_brn++;
        bool hp = false, hs = false, he = false, hg = false, ht = false;
        for (int c = 1; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            if (tp == ORG_PROPULSOR) hp = true;
            else if (tp == ORG_SHELL) hs = true;
            else if (tp == ORG_EYESPOT) he = true;
            else if (tp == ORG_GLAND) hg = true;
            else if (tp == ORG_TOXIN) ht = true;
        }
        if (hp) n_prop++;
        if (hs) n_sh++;
        if (he) n_eye++;
        if (hg) n_gl++;
        if (ht) n_tox++;

        float lin_n = (float)((o->founder_id - 1) & 7) / 7.0f;
        for (int q = 0; q < 4; q++) {
            int x0 = x0s[q], y0 = y0s[q];
            int dxo = (o->ox - x0) & maskN;
            int dyo = (o->oy - y0) & maskN;
            if ((dxo >= CN && dxo <= N - T) || (dyo >= CN && dyo <= N - T)) continue;
            int qx = (q & 1) * CN;
            int qy = ((q >> 1) == 0 ? 1 : 0) * CN; // top panes at higher y in WebGL UV
            for (int c = 0; c < o->genome.n_ch; c++) {
                if (!o->organ_expressed[c]) continue;
                CflOrganType tp = o->genome.organs[c].type;
                float pred_w = (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_PRED) ? 1.0f : 0.0f;
                const float *ac = o->A[c];
                for (int ry = 0; ry < CN; ry++) {
                    int wy = (y0 + ry) & maskN;
                    int ty = (wy - o->oy) & maskN;
                    if (ty >= T) continue;
                    for (int rx = 0; rx < CN; rx++) {
                        int wx = (x0 + rx) & maskN;
                        int tx = (wx - o->ox) & maskN;
                        if (tx >= T) continue;
                        float v = ac[ty * T + tx];
                        if (v <= 1e-6f) continue;
                        int ci = (qy + ry) * RN + (qx + rx);
                        r->cM[ci] += v; r->cLin[ci] += v * lin_n;
                        if (tp == ORG_CORE)           r->cCore[ci]  += v;
                        else if (tp == ORG_PROPULSOR) r->cProp[ci]  += v;
                        else if (tp == ORG_SHELL)     r->cShell[ci] += v;
                        else if (tp == ORG_EYESPOT)   r->cEye[ci]   += v;
                        else if (tp == ORG_GANGLION)  r->cGang[ci]  += v;
                        else if (tp == ORG_TOXIN)     r->cTox[ci]   += v;
                        else if (tp == ORG_FIN)       r->cFin[ci]   += v;
                        else if (tp == ORG_TENTACLE)  r->cTent[ci]  += v;
                        else if (tp == ORG_GLAND) {
                            r->cGland[ci]  += v;
                            r->cPredGl[ci] += v * pred_w;
                        }
                    }
                }
            }
        }
    }

    double f0_s = 0.0, f1_s = 0.0, fd_s = 0.0;
    int mat_px = 0, rf_px = 0;
    for (int i = 0; i < tot; i++) {
        f0_s += (double)w->F0[i]; f1_s += (double)w->F1[i]; fd_s += (double)w->Fdet[i];
        if (w->B[i] >= 0.05f) mat_px++;
        if (w->B[i] >= 0.35f) rf_px++;
    }

    uint8_t *t0 = r->buf, *t1 = r->buf + pbytes, *t2 = r->buf + 2 * pbytes, *t3 = r->buf + 3 * pbytes, *t4 = r->buf + 4 * pbytes;
    for (int q = 0; q < 4; q++) {
        int x0 = x0s[q], y0 = y0s[q];
        int qx = (q & 1) * CN;
        int qy = ((q >> 1) == 0 ? 1 : 0) * CN;
        for (int ry = 0; ry < CN; ry++) {
            int wy = (y0 + ry) & maskN;
            for (int rx = 0; rx < CN; rx++) {
                int wx = (x0 + rx) & maskN;
                int wi = wy * N + wx;
                int ci = (qy + ry) * RN + (qx + rx);
                int o = ci * 4;
                float sm = r->cM[ci];
                float lin_v = (sm > 1e-6f) ? (r->cLin[ci] / sm) : 0.0f;
                float sbz = 0.5f + 0.5f * (w->w_shallows[wi] - w->w_trench[wi]);
                t0[o+0] = q8(r->cCore[ci] / 2.5f);
                t0[o+1] = q8(r->cProp[ci] / 2.5f);
                t0[o+2] = q8(w->F0[wi]);
                t0[o+3] = q8(w->B[wi]);
                t1[o+0] = q8(lin_v);
                t1[o+1] = q8(w->F1[wi]);
                t1[o+2] = q8(r->cShell[ci] / 2.0f);
                t1[o+3] = q8(r->cEye[ci] / 1.5f);
                t2[o+0] = q8(w->Fdet[wi]);
                t2[o+1] = q8(r->cGland[ci] / 2.0f);
                t2[o+2] = q8(r->cPredGl[ci] / 2.0f);
                t2[o+3] = q8(sbz);
                t3[o+0] = q8(r->cGang[ci] / 1.5f);
                t3[o+1] = q8(r->cTox[ci] / 1.5f);
                t3[o+2] = q8(w->T[wi] * 2.0f);
                t3[o+3] = q8(r->cFin[ci] / 1.5f);
                t4[o+0] = q8(r->cTent[ci] / 1.5f);
                t4[o+1] = 0; t4[o+2] = 0; t4[o+3] = 0;
            }
        }
    }
    fwrite(r->buf, 1, pbytes * 5, r->fp);

    double inv_n = n_alive > 0 ? 1.0 / (double)n_alive : 0.0;
    fprintf(r->jfp,
        "%s  {\"step\":%u,\"mass\":%.1f,\"alive\":%d,\"max_gen\":%d,\"mean_C\":%.2f,\"mean_H\":%.2f,"
        "\"prop_pct\":%.1f,\"shell_pct\":%.1f,\"eye_pct\":%.1f,\"gland_pct\":%.1f,\"brn_pct\":%.1f,\"tox_pct\":%.1f,"
        "\"mat_pct\":%.2f,\"rf_pct\":%.2f,\"mean_F0\":%.3f,\"mean_F1\":%.3f,\"mean_Fdet\":%.3f,\"rel_dE\":%.2e,"
        "\"quad_ids\":[%d,%d,%d,%d]",
        (r->n_frames > 0) ? ",\n" : "",
        step, m_sum, n_alive, max_gen,
        ch_sum * inv_n, h_sum * inv_n,
        100.0 * n_prop * inv_n, 100.0 * n_sh * inv_n, 100.0 * n_eye * inv_n,
        100.0 * n_gl * inv_n, 100.0 * n_brn * inv_n, 100.0 * n_tox * inv_n,
        100.0 * mat_px / tot, 100.0 * rf_px / tot,
        f0_s / tot, f1_s / tot, fd_s / tot,
        cfl_ledger_rel_err(w),
        tids[0], tids[1], tids[2], tids[3]);
    rec_write_hists_and_orgs(r->jfp, w, c_hist, h_hist, false);
    fprintf(r->jfp, "}");
    r->n_frames++;
    return 1;
}

int cfl_rec_close(CflRecorder *r) {
    if (!r) return 0;
    r->hdr.n_frames = (uint32_t)r->n_frames;
    fseek(r->fp, 0, SEEK_SET);
    fwrite(&r->hdr, sizeof(r->hdr), 1, r->fp);
    fclose(r->fp);
    fprintf(r->jfp, "\n]}\n");
    fclose(r->jfp);
    free(r->buf);
    free(r->cCore); free(r->cProp); free(r->cShell); free(r->cEye);
    free(r->cGland); free(r->cPredGl); free(r->cGang); free(r->cTox); free(r->cFin); free(r->cTent); free(r->cM); free(r->cLin);
    int nf = r->n_frames;
    free(r);
    return nf;
}

int cfl_record_alife(CflWorld *w, const char *alife_path, const char *json_path,
                     const char *label, int n_frames, int stride) {
    CflRecorder *r = cfl_rec_open(alife_path, json_path, label, w->p.N, w->p.N, stride, w->p.dt);
    if (!r) return 0;
    for (int fr = 0; fr < n_frames; fr++) {
        if (fr > 0) for (int s = 0; s < stride; s++) cfl_step(w);
        cfl_rec_capture(r, w);
    }
    return cfl_rec_close(r) > 0;
}
