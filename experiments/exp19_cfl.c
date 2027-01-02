#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "../src/cfl_core.h"
#include "../src/cfl_ckpt.h"
#ifdef CFL_USE_METAL
#include "../src/cfl_metal.h"
#endif
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static inline void step_world_ex(CflWorld *w, void *mctx) {
#ifdef CFL_USE_METAL
    if (mctx) { cfl_metal_hybrid_step((CflMetalCtx *)mctx, w); return; }
#else
    (void)mctx;
#endif
    cfl_step(w);
}

static void *maybe_create_metal(const CflWorld *w, bool use_metal) {
    if (!use_metal) return NULL;
#ifdef CFL_USE_METAL
    int err = 0;
    CflMetalCtx *ctx = cfl_metal_create(w, &err);
    if (!ctx) {
        fprintf(stderr, "  [METAL] WARNING: Metal unavailable (err=%d) — falling back to CPU (%d threads)!\n", err, w->p.n_threads);
        return NULL;
    }
    printf("  [METAL] Active on %s (T=%d, max_orgs=%d, max_ch=%d, hd_scale=%.1fx)\n",
           cfl_metal_device_name(ctx), CFL_TILE_SIZE, w->max_orgs, CFL_MAX_CH, w->p.hd_scale);
    fflush(stdout);
    return (void *)ctx;
#else
    (void)w;
    fprintf(stderr, "  [METAL] WARNING: binary built without -DCFL_USE_METAL — running on CPU!\n");
    return NULL;
#endif
}

static bool g_comp_metal = false;

static void maybe_destroy_metal(void *mctx) {
#ifdef CFL_USE_METAL
    if (mctx) cfl_metal_destroy((CflMetalCtx *)mctx);
#else
    (void)mctx;
#endif
}

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static float torus_dist(float x1, float y1, float x2, float y2, float N) {
    float dx = x1 - x2, dy = y1 - y2;
    if (dx >  0.5f * N) dx -= N;
    if (dx < -0.5f * N) dx += N;
    if (dy >  0.5f * N) dy -= N;
    if (dy < -0.5f * N) dy += N;
    return sqrtf(dx * dx + dy * dy);
}

static void get_channel_world_com(const CflWorld *w, const CflOrg *org, int c, float *wx_out, float *wy_out) {
    const int T = CFL_TILE_SIZE;
    const double two_pi_T = 2.0 * M_PI / (double)T;
    double cx = 0, sx = 0, cy = 0, sy = 0, mt = 0;
    const float *ac = org->A[c];
    for (int y = 0; y < T; y++) {
        double rm = 0;
        for (int x = 0; x < T; x++) {
            double m = (double)ac[y * T + x];
            if (m <= 0.0) continue;
            rm += m;
            cx += m * cos((double)x * two_pi_T);
            sx += m * sin((double)x * two_pi_T);
        }
        mt += rm;
        cy += rm * cos((double)y * two_pi_T);
        sy += rm * sin((double)y * two_pi_T);
    }
    if (mt <= 1e-12) { *wx_out = org->com_wx; *wy_out = org->com_wy; return; }
    double ax = atan2(sx, cx); if (ax < 0.0) ax += 2.0 * M_PI;
    double ay = atan2(sy, cy); if (ay < 0.0) ay += 2.0 * M_PI;
    float Nf = (float)w->p.N;
    float tx = (float)(ax / two_pi_T), ty = (float)(ay / two_pi_T);
    *wx_out = fmodf((float)org->ox + tx, Nf); if (*wx_out < 0) *wx_out += Nf;
    *wy_out = fmodf((float)org->oy + ty, Nf); if (*wy_out < 0) *wy_out += Nf;
}

static int count_channel_blobs(const CflOrg *org, int c, float thresh) {
    const int T = CFL_TILE_SIZE, ttot = T * T, mask = T - 1;
    static const int dx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int dy8[8] = {-1,-1,-1,  0, 0,  1, 1, 1};
    int *vis = calloc((size_t)ttot, sizeof(int));
    int *q   = malloc((size_t)ttot * sizeof(int));
    const float *ac = org->A[c];
    int n_blobs = 0;
    for (int i = 0; i < ttot; i++) {
        if (vis[i] || ac[i] <= thresh) continue;
        int qh = 0, qt = 0;
        vis[i] = 1; q[qt++] = i;
        double bm = 0.0;
        while (qh < qt) {
            int cur = q[qh++];
            bm += (double)ac[cur];
            int cy = cur / T, cx = cur % T;
            for (int d = 0; d < 8; d++) {
                int ni = ((cy + dy8[d]) & mask) * T + ((cx + dx8[d]) & mask);
                if (!vis[ni] && ac[ni] > thresh) { vis[ni] = 1; q[qt++] = ni; }
            }
        }
        if (bm > 0.5) n_blobs++;
    }
    free(vis);
    free(q);
    return n_blobs;
}

static CflGenome make_predator_gland_genome(float kin0, float kin1) {
    CflGenome g = cfl_founder_proto_swimmer();
    cfl_add_organ(&g, ORG_GLAND, NULL);
    for (int c = 1; c < g.n_ch; c++) {
        if (g.organs[c].type == ORG_GLAND) {
            g.organs[c].target_frac = 0.25f;
            g.organs[c].gland_rx = RX_PRED; // Discrete predator gland
            g.organs[c].init_angle = 0.0f; // Anterior mouth!
            g.organs[c].init_radius = 0.50f;
        }
    }
    g.kin_tag[0] = kin0; g.kin_tag[1] = kin1;
    cfl_sort_organs(&g);
    return g;
}

static CflGenome make_reef_gland_genome(float kin0, float kin1) {
    CflGenome g = cfl_founder_proto_swimmer();
    cfl_add_organ(&g, ORG_GLAND, NULL);
    for (int c = 1; c < g.n_ch; c++) {
        if (g.organs[c].type == ORG_GLAND) {
            g.organs[c].target_frac = 0.22f;
            g.organs[c].gland_rx = RX_REEF; // Discrete reef secretor
        }
    }
    g.kin_tag[0] = kin0; g.kin_tag[1] = kin1;
    cfl_sort_organs(&g);
    return g;
}

// =========================================================================
// GATE 1: Closed Mass-Energy Ledger (ALL Ecology, Predation, Budding, Senescence ON)
// =========================================================================
static int gate1_closed_ledger(void) {
    printf("\n[GATE 1] Closed Mass-Energy Ledger (500 steps, ALL ecology/predation/reef/budding/D33 ON)\n");
    CflParams p = cfl_default_params(256, 19001u);
    p.enable_budding = true;     // Exercise BOTH budding & PDE mitosis + predation + D33 in Gate 1!
    p.enable_pde_mitosis = true;
    p.enable_mutation = true;
    p.enable_recomb = true;
    p.T_max_age = 380; // Force D33 senescence to fire during the 500-step test!
    p.T_mat = 80;
    CflWorld *w = cfl_create(&p);

    // Seed diverse mix: 4-organ prey, 3 overlapping predators, reef builders, CTRNN orgs
    CflGenome g_prey = cfl_founder_4organ_test();
    g_prey.kin_tag[0] = 0.1f; g_prey.kin_tag[1] = 0.1f;
    g_prey.bud_mass_thresh = 75.0f;
    cfl_add_neuron(&g_prey, &w->rng);
    cfl_seed_adult(w, &g_prey, 128.0f, 128.0f, 0.0f, 105.0f);
    cfl_seed_adult(w, &g_prey, 64.0f, 64.0f, 1.2f, 110.0f);

    // 3 non-kin predators right on top of prey at (128, 128) -> tests multi-predator cap!
    CflGenome g_pred = make_predator_gland_genome(0.9f, 0.9f);
    cfl_seed_adult(w, &g_pred, 125.0f, 128.0f, 0.0f, 95.0f);
    cfl_seed_adult(w, &g_pred, 131.0f, 128.0f, (float)M_PI, 95.0f);
    cfl_seed_adult(w, &g_pred, 128.0f, 125.0f, 1.57f, 95.0f);

    // Reef builder + cross-feeder
    CflGenome g_reef = make_reef_gland_genome(0.5f, 0.5f);
    cfl_seed_adult(w, &g_reef, 192.0f, 192.0f, 0.5f, 100.0f);
    // Low-mass starving shelled org to test Shell death calcification partition!
    CflGenome g_starve = cfl_founder_4organ_test();
    int st_slot = cfl_seed_adult(w, &g_starve, 200.0f, 50.0f, 0.0f, 11.5f);
    (void)st_slot;

    cfl_reset_ledger(w);

    double max_rel = 0.0;
    int neg_count = 0;
    for (int t = 1; t <= 500; t++) {
        cfl_step(w);
        double re = cfl_ledger_rel_err(w);
        if (re > max_rel) max_rel = re;
    }
    int wtot = p.N * p.N;
    for (int i = 0; i < wtot; i++) {
        if (w->F0[i] < -1e-7f || w->F1[i] < -1e-7f || w->Fdet[i] < -1e-7f || w->B[i] < -1e-7f) neg_count++;
    }
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        for (int c = 0; c < w->orgs[i].genome.n_ch; c++) {
            for (int j = 0; j < CFL_TILE_SIZE * CFL_TILE_SIZE; j++) {
                if (w->orgs[i].A[c][j] < -1e-7f) neg_count++;
            }
        }
    }
    int pass = (max_rel < 1e-6 && neg_count == 0 && w->total_deaths_senesce > 0 && w->total_deaths_tiny > 0);
    printf("  max_rel|dE|=%.3e | neg=%d | births=%d | tiny=%d | D33_sen=%d | roundoff=%.2e | %s\n",
           max_rel, neg_count, w->total_births, w->total_deaths_tiny, w->total_deaths_senesce,
           w->ledger.reint_roundoff, pass ? "PASS" : "FAIL");
    cfl_destroy(w);
    return pass;
}

// =========================================================================
// GATE 2: Zero-Propulsor Stillness & Gyre Drift Parity
// =========================================================================
static int gate2_zero_propulsor_stillness(void) {
    printf("\n[GATE 2] Zero-Propulsor Stillness (Calm) & Gyre Drift Parity (No Double-Advection)\n");
    // Build Core + Shell + EyeSpot + Gland (ZERO Propulsors!) with asymmetric placements!
    CflGenome g = cfl_founder_proto_cell();
    cfl_add_organ(&g, ORG_SHELL, NULL);
    cfl_add_organ(&g, ORG_EYESPOT, NULL);
    cfl_add_organ(&g, ORG_GLAND, NULL);
    // Deliberately place EyeSpot anteriorly (+x) and Shell posteriorly (-x) to try to break symmetry!
    for (int c = 1; c < g.n_ch; c++) {
        if (g.organs[c].type == ORG_EYESPOT) { g.organs[c].init_angle = 0.0f; g.organs[c].init_radius = 0.80f; }
        if (g.organs[c].type == ORG_SHELL)   { g.organs[c].init_angle = (float)M_PI; g.organs[c].init_radius = 0.80f; }
        if (g.organs[c].type == ORG_GLAND)   { g.organs[c].init_angle = 1.57f; g.organs[c].init_radius = 0.50f; }
    }

    // (2a) Calm tank: settle 100 steps then run 400 steps -> Core drift < 0.05 px & post-settle COM drift < 0.10 px!
    CflParams p = cfl_default_params(256, 2001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_reef = false; p.enable_predation = false; p.enable_budding = false;
    p.enable_senescence = false;
    CflWorld *w = cfl_create(&p);
    int s = cfl_seed_adult(w, &g, 128.0f, 128.0f, 0.0f, 95.0f);
    for (int t = 0; t < 250; t++) cfl_step(w); // Settle initial passive-organ relaxation around motionless Core
    float cx0, cy0;
    get_channel_world_com(w, &w->orgs[s], 0, &cx0, &cy0);
    float x0 = w->orgs[s].com_wx, y0 = w->orgs[s].com_wy;
    for (int t = 0; t < 400; t++) cfl_step(w);
    float cx1, cy1;
    get_channel_world_com(w, &w->orgs[s], 0, &cx1, &cy1);
    float core_drift = torus_dist(cx1, cy1, cx0, cy0, 256.0f);
    float drift_calm = torus_dist(w->orgs[s].com_wx, w->orgs[s].com_wy, x0, y0, 256.0f);
    cfl_destroy(w);

    // (2b) Active Gyre: 200 steps -> passive organs stay co-localized with Core (no 2x rip-off!)
    p.enable_biomes = true;
    p.u0_gyre = 0.25f; // Strong gyre current!
    w = cfl_create(&p);
    // Find pixel with peak gyre current
    int best_x = 64, best_y = 64; float best_u = -1.0f;
    for (int y = 0; y < 256; y++) {
        for (int x = 0; x < 256; x++) {
            int wi = y * 256 + x;
            float sp = sqrtf(w->u_bg_x[wi]*w->u_bg_x[wi] + w->u_bg_y[wi]*w->u_bg_y[wi]);
            if (sp > best_u) { best_u = sp; best_x = x; best_y = y; }
        }
    }
    s = cfl_seed_adult(w, &g, (float)best_x, (float)best_y, 0.0f, 95.0f);
    for (int t = 0; t < 40; t++) cfl_step(w); // Brief settle
    cfl_reset_ledger(w);
    float gx0 = w->orgs[s].com_wx, gy0 = w->orgs[s].com_wy;
    for (int t = 0; t < 300; t++) cfl_step(w);
    float gyre_travel = torus_dist(w->orgs[s].com_wx, w->orgs[s].com_wy, gx0, gy0, 256.0f);
    float core_x, core_y, max_pas_sep = 0.0f;
    get_channel_world_com(w, &w->orgs[s], 0, &core_x, &core_y);
    for (int c = 1; c < w->orgs[s].genome.n_ch; c++) {
        float px, py;
        get_channel_world_com(w, &w->orgs[s], c, &px, &py);
        float d = torus_dist(px, py, core_x, core_y, 256.0f);
        if (d > max_pas_sep) max_pas_sep = d;
    }
    double work_heat = w->ledger.H; // Should be ~0 (zero spurious u_bg drift work!)
    cfl_destroy(w);

    int pass = (core_drift < 0.05f && drift_calm < 0.10f && gyre_travel > 5.0f && max_pas_sep < 6.5f && work_heat < 0.2);
    printf("  (2a) core_drift=%.4f, calm_drift=%.4f px (<0.10) | (2b) gyre=%.1f px, pas_sep=%.2f px, work_H=%.4f | %s\n",
           core_drift, drift_calm, gyre_travel, max_pas_sep, work_heat, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 3: Zero-Net-Thrust Steering, Coherent Turning & Dissipative Mass Drag
// =========================================================================
static int gate3_steering_and_drag(void) {
    printf("\n[GATE 3] Zero-Net-Thrust Steering, Coherent Rotation & Dissipative Mass Drag\n");
    CflParams p = cfl_default_params(256, 3001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_reef = false; p.enable_predation = false; p.enable_budding = false;
    p.enable_senescence = false;
    p.mu_move = 0.004f; // Keep mass stable during 300-step no-food kinematics test

    // (3a) Symmetric Core+Propulsor (center-peaked stable droplet kernels, 50/50 mass -> zero linear propulsion) + max u_turn = +1.0!
    // Must rotate in place with ZERO net COM translation (< 0.10 px)!
    CflGenome g_sym = cfl_founder_proto_cell();
    g_sym.flow_scale = 10.0f; g_sym.theta_A = 1.60f;
    g_sym.organs[0].k_self.n_rings = 1;
    g_sym.organs[0].k_self.R_rel = 0.90f;
    g_sym.organs[0].k_self.ring_r[0] = 0.0f;
    g_sym.organs[0].k_self.ring_w[0] = 0.45f;
    g_sym.organs[0].k_self.mu = 0.28f;
    g_sym.organs[0].k_self.sigma = 0.28f;
    g_sym.organs[0].k_self.h = 0.55f;
    cfl_add_organ(&g_sym, ORG_PROPULSOR, NULL);
    g_sym.organs[1].k_self      = g_sym.organs[0].k_self;
    g_sym.organs[1].k_from_core = g_sym.organs[0].k_self;
    g_sym.organs[1].k_to_core   = g_sym.organs[0].k_self;
    g_sym.organs[1].target_frac = 0.50f;
    p.force_ctrnn_override = true;
    p.forced_nn_out[0] = 0.0f; p.forced_nn_out[1] = 1.0f;
    CflWorld *w = cfl_create(&p);
    int s = cfl_seed_adult(w, &g_sym, 128.0f, 128.0f, 0.0f, 95.0f);
    for (int t = 0; t < 40; t++) cfl_step(w);
    float x0 = w->orgs[s].com_wx, y0 = w->orgs[s].com_wy;
    for (int t = 0; t < 300; t++) cfl_step(w);
    float rot_drift = torus_dist(w->orgs[s].com_wx, w->orgs[s].com_wy, x0, y0, 256.0f);
    cfl_destroy(w);

    // (3b) Swimming 4-organ body with u_turn = +1.0 vs -1.0 -> turns left/right cleanly + EyeSpot stays attached!
    CflGenome g4 = cfl_founder_4organ_test();
    float ang_end[2] = {0, 0};
    float eye_sep_turn = 0.0f;
    double turn_heat = 0.0;
    for (int dir = 0; dir < 2; dir++) {
        p.forced_nn_out[1] = (dir == 0) ? 1.0f : -1.0f;
        w = cfl_create(&p);
        s = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 95.0f);
        // Settle 40 steps straight first
        p.forced_nn_out[1] = 0.0f;
        w->p.forced_nn_out[1] = 0.0f;
        for (int t = 0; t < 40; t++) cfl_step(w);
        float a_start = atan2f(w->orgs[s].heading_y, w->orgs[s].heading_x);
        w->p.forced_nn_out[1] = (dir == 0) ? 1.0f : -1.0f;
        cfl_reset_ledger(w);
        for (int t = 0; t < 160; t++) cfl_step(w);
        float a_fin = atan2f(w->orgs[s].heading_y, w->orgs[s].heading_x);
        float da = a_fin - a_start;
        while (da >  (float)M_PI) da -= 2.0f * (float)M_PI;
        while (da < -(float)M_PI) da += 2.0f * (float)M_PI;
        ang_end[dir] = da;
        if (dir == 0) {
            turn_heat = w->ledger.H;
            float cx, cy, ex, ey;
            get_channel_world_com(w, &w->orgs[s], 0, &cx, &cy);
            int eye_ch = -1;
            for (int c = 1; c < w->orgs[s].genome.n_ch; c++)
                if (w->orgs[s].genome.organs[c].type == ORG_EYESPOT) eye_ch = c;
            if (eye_ch >= 0) {
                get_channel_world_com(w, &w->orgs[s], eye_ch, &ex, &ey);
                eye_sep_turn = torus_dist(ex, ey, cx, cy, 256.0f);
            }
        }
        cfl_destroy(w);
    }

    // (3c) Dissipative Mass Drag: speed(Core+Prop+Shell) <= speed(Core+Prop)!
    p.force_ctrnn_override = false;
    CflGenome g_bare = cfl_founder_proto_swimmer();
    CflGenome g_sh   = cfl_founder_proto_swimmer();
    cfl_add_organ(&g_sh, ORG_SHELL, NULL);
    float spd_bare = 0.0f, spd_sh = 0.0f;
    for (int k = 0; k < 2; k++) {
        w = cfl_create(&p);
        s = cfl_seed_adult(w, (k == 0) ? &g_bare : &g_sh, 128.0f, 128.0f, 0.0f, 95.0f);
        for (int t = 0; t < 100; t++) cfl_step(w);
        float sx = w->orgs[s].com_wx, sy = w->orgs[s].com_wy;
        for (int t = 0; t < 300; t++) cfl_step(w);
        float dist = torus_dist(w->orgs[s].com_wx, w->orgs[s].com_wy, sx, sy, 256.0f);
        if (k == 0) spd_bare = dist / 200.0f;
        else        spd_sh   = dist / 200.0f;
        cfl_destroy(w);
    }

    int pass = (rot_drift < 0.10f && ang_end[0] > 0.25f && ang_end[1] < -0.25f &&
                turn_heat > 0.05 && eye_sep_turn < 10.0f && spd_bare > 0.12f && spd_sh <= spd_bare);
    printf("  (3a) zero_thrust_drift=%.4f px | (3b) dAng=+%.2f/-%.2f rad, eye_sep=%.1f, H=%.2f | (3c) v_bare=%.3f >= v_shell=%.3f | %s\n",
           rot_drift, ang_end[0], -ang_end[1], eye_sep_turn, turn_heat, spd_bare, spd_sh, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 4: dt/2 Numerical Convergence & CFL Stability
// =========================================================================
static int gate4_dt_half_convergence(void) {
    CflParams pbase = cfl_default_params(256, 4001u);
    float dt0 = pbase.dt;
    int steps0 = (int)lroundf(50.0f / dt0);
    printf("\n[GATE 4] dt/2 Numerical Convergence & CFL Stability (T=50.0 time units: %d@%.3f vs %d@%.4f)\n",
           steps0, dt0, 2 * steps0, 0.5f * dt0);
    CflGenome g4 = cfl_founder_4organ_test();
    float end_x[2], end_y[2];
    double end_m[2];

    for (int k = 0; k < 2; k++) {
        CflParams p = cfl_default_params(256, 4001u);
        p.dt = (k == 0) ? dt0 : (0.5f * dt0);
        // Test dt vs dt/2 using the engine's actual reintegration width p.s_reint!
        p.enable_food = false; p.enable_wisps = false; p.enable_budding = false;
        p.enable_predation = false; p.enable_senescence = false;
        p.enable_biomes = true; p.enable_reef = true;
        p.force_ctrnn_override = true;
        p.forced_nn_out[1] = 0.15f; // Gentle curve across smooth reef gradient (no 180-deg loop-back)
        CflWorld *w = cfl_create(&p);
        // Smooth reef patch along trajectory so reef drag & wall repulsion are exercised smoothly!
        for (int y = 100; y < 156; y++) {
            for (int x = 136; x < 176; x++) {
                float dx = (float)(x - 156) / 16.0f, dy = (float)(y - 128) / 22.0f;
                float bv = 0.45f * expf(-0.5f * (dx * dx + dy * dy));
                w->B[y * 256 + x] = bv;
            }
        }
        int s = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 95.0f);
        int steps = (k == 0) ? steps0 : (2 * steps0);
        for (int t = 0; t < steps; t++) cfl_step(w);
        end_x[k] = w->orgs[s].com_wx;
        end_y[k] = w->orgs[s].com_wy;
        end_m[k] = cfl_org_mass(&w->orgs[s]);
        cfl_destroy(w);
    }
    float travel = torus_dist(end_x[1], end_y[1], 128.0f, 128.0f, 256.0f);
    float diff   = torus_dist(end_x[0], end_y[0], end_x[1], end_y[1], 256.0f);
    float rel_pos = diff / (travel + 1.0f);
    double rel_m  = fabs(end_m[0] - end_m[1]) / (end_m[1] + 1e-6);
    int pass = (travel > 8.0f && rel_pos < 0.15f && rel_m < 0.05);
    printf("  travel=%.1f px | pos_diff=%.2f px (%.1f%%) | M: %.2f vs %.2f (%.2f%%) | %s\n",
           travel, diff, 100.0f * rel_pos, end_m[0], end_m[1], 100.0 * rel_m, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 5a: Pure-A0 Zygote Budding & Two-Phase Soft-Matter Embryogenesis
// =========================================================================
static int gate5a_zygote_embryogenesis(void) {
    printf("\n[GATE 5a] Pure-A0 Zygote Budding & Two-Phase Soft-Matter Embryogenesis\n");
    CflParams p = cfl_default_params(256, 5001u);
    p.enable_budding = true; p.enable_pde_mitosis = false; // Specifically tests optional Zygote Budding pathway!
    p.enable_wisps = false; p.enable_biomes = false; p.enable_reef = false;
    p.enable_predation = false; p.enable_senescence = false;
    p.r_F_uniform = 0.0085f; // Balanced food under v1.4 kinetics so 4-organ daughter develops cleanly
    p.T_mat = 60;
    p.bud_cooldown_steps = 600;
    CflWorld *w = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) w->F0[i] = 0.85f;

    CflGenome g4 = cfl_founder_4organ_test();
    g4.bud_mass_thresh = 95.0f;
    g4.bud_frac = 0.35f;
    // Sequential dev thresholds so Propulsor polarizes the body axis FIRST, then Shell & EyeSpot!
    for (int c = 1; c < g4.n_ch; c++) {
        if (g4.organs[c].type == ORG_PROPULSOR) g4.organs[c].dev_mass_thresh = 30.0f;
        if (g4.organs[c].type == ORG_SHELL)     g4.organs[c].dev_mass_thresh = 44.0f;
        if (g4.organs[c].type == ORG_EYESPOT)   g4.organs[c].dev_mass_thresh = 54.0f;
    }
    int pslot = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 105.0f);
    cfl_reset_ledger(w);

    int dslot = -1;
    bool zygote_was_pure_a0 = false;
    int d_mature_steps = 0;
    int max_steps5a = (int)lroundf(1400.0f * (0.25f / p.dt));
    int need_mature = (int)lroundf(330.0f * (0.25f / p.dt));
    for (int t = 1; t <= max_steps5a; t++) {
        cfl_step(w);
        if (dslot < 0) {
            for (int i = 0; i < w->max_orgs; i++) {
                if (i != pslot && w->orgs[i].alive) {
                    dslot = i;
                    double m0 = cfl_org_ch_mass(&w->orgs[i], 0);
                    double mt = cfl_org_mass(&w->orgs[i]);
                    zygote_was_pure_a0 = (fabs(m0 - mt) < 1e-5 && mt > 18.0);
                    break;
                }
            }
        } else if (w->orgs[dslot].alive && w->orgs[dslot].has_heading &&
                   w->orgs[dslot].organ_expressed[1] && w->orgs[dslot].organ_expressed[2] &&
                   w->orgs[dslot].organ_expressed[3]) {
            d_mature_steps++;
            if (d_mature_steps >= need_mature && w->orgs[dslot].last_speed > 0.05f) break;
        }
    }
    double rel_dE = cfl_ledger_rel_err(w);
    bool parent_alive = w->orgs[pslot].alive;
    bool daughter_alive = (dslot >= 0 && w->orgs[dslot].alive);
    int organs_diff = 0, max_blobs = 0;
    float eye_fwd_dot = -1.0f, d_spd = 0.0f;
    if (daughter_alive) {
        const CflOrg *d = &w->orgs[dslot];
        d_spd = d->last_speed;
        int eye_ch = -1;
        for (int c = 0; c < d->genome.n_ch; c++) {
            if (cfl_org_ch_mass(d, c) > 2.0) organs_diff++;
            // Check no ectopic second blobs on compact organs (Core, Propulsor, EyeSpot)
            if (d->genome.organs[c].type != ORG_SHELL) {
                int nb = count_channel_blobs(d, c, 0.12f);
                if (nb > max_blobs) max_blobs = nb;
            }
            if (d->genome.organs[c].type == ORG_EYESPOT) eye_ch = c;
        }
        if (eye_ch >= 0 && d->has_heading) {
            float cx, cy, ex, ey;
            get_channel_world_com(w, d, 0, &cx, &cy);
            get_channel_world_com(w, d, eye_ch, &ex, &ey);
            float dx = ex - cx, dy = ey - cy;
            if (dx > 128.0f) dx -= 256.0f;
            if (dx < -128.0f) dx += 256.0f;
            if (dy > 128.0f) dy -= 256.0f;
            if (dy < -128.0f) dy += 256.0f;
            float n = sqrtf(dx * dx + dy * dy);
            if (n > 0.2f) eye_fwd_dot = (dx * d->heading_x + dy * d->heading_y) / n;
        }
    }
    int pass = (rel_dE < 1e-6 && zygote_was_pure_a0 && parent_alive && daughter_alive &&
                organs_diff == 4 && max_blobs <= 2 && eye_fwd_dot > 0.30f && d_spd > 0.05f);
    printf("  pure_A0=%d | parent_ok=%d | d_organs=%d/4 | max_blobs=%d | eye_fwd_dot=%+.2f | d_v=%.3f | rel|dE|=%.2e | %s\n",
           zygote_was_pure_a0, parent_alive, organs_diff, max_blobs, eye_fwd_dot, d_spd, rel_dE, pass ? "PASS" : "FAIL");
    cfl_destroy(w);
    return pass;
}

// =========================================================================
// GATE 5b: De Novo C=1 Cradle Viability + Ohno Exact-Invariance Duplication
// =========================================================================
static int gate5b_cradle_and_ohno(void) {
    printf("\n[GATE 5b] De Novo C=1 Cradle Viability (Wisps ON) & Ohno Exact-Invariance Duplication\n");
    // (a) C=1 Proto-Cell survives & buds >= 2 generations in Wisps!
    CflParams p = cfl_default_params(256, 5501u);
    p.enable_biomes = false; p.enable_reef = false; p.enable_predation = false;
    p.enable_senescence = false; p.enable_wisps = true;
    p.T_mat = 150;
    CflWorld *w = cfl_create(&p);
    CflGenome g1 = cfl_founder_proto_cell();
    g1.bud_mass_thresh = 70.0f;
    // Seed 6 proto-cells right on the 2 permanent nursery cradle orbit rings (r=16)!
    for (int k = 0; k < 6; k++) {
        int wm = (k < 3) ? 0 : (w->n_wisps / 2);
        float ang = w->wisp_psi[wm] + 0.35f * (float)((k % 3) - 1);
        float wx = w->wisp_x0[wm] + 16.0f * cosf(ang);
        float wy = w->wisp_y0[wm] + 16.0f * sinf(ang);
        cfl_seed_adult(w, &g1, wx, wy, 0.0f, 62.0f);
    }
    int max_gen = 0;
    for (int t = 1; t <= 3000; t++) {
        cfl_step(w);
        for (int i = 0; i < w->max_orgs; i++) {
            if (w->orgs[i].alive && w->orgs[i].generation > max_gen) max_gen = w->orgs[i].generation;
        }
    }
    int alive_c1 = cfl_alive_count(w), births_c1 = w->total_births;
    cfl_destroy(w);

    // (b) Ohno Exact-Invariance Duplication on Propulsor: mass & speed stay stable (zero explosion!)
    CflParams po = cfl_default_params(256, 5502u);
    po.enable_food = false; po.enable_wisps = false; po.enable_biomes = false;
    po.enable_reef = false; po.enable_predation = false; po.enable_budding = false;
    po.enable_senescence = false; po.mu_move = 0.002f;

    CflGenome g_orig = cfl_founder_proto_swimmer();
    CflGenome g_dup  = g_orig;
    cfl_ohno_duplicate_organ(&g_dup, 1); // Duplicates Propulsor with (mu/2, sigma/2, h/2, frac/2)!

    float v_orig = 0, v_dup = 0;
    double m_orig = 0, m_dup = 0;
    for (int k = 0; k < 2; k++) {
        w = cfl_create(&po);
        int s = cfl_seed_adult(w, (k == 0) ? &g_orig : &g_dup, 128.0f, 128.0f, 0.0f, 95.0f);
        // For exact invariance test, initialize both copies identically on top of each other!
        if (k == 1) {
            int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
            for (int i = 0; i < ttot; i++) {
                float avg = 0.5f * (w->orgs[s].A[1][i] + w->orgs[s].A[2][i]);
                w->orgs[s].A[1][i] = avg;
                w->orgs[s].A[2][i] = avg;
            }
        }
        for (int t = 0; t < 80; t++) cfl_step(w);
        float sx = w->orgs[s].com_wx, sy = w->orgs[s].com_wy;
        for (int t = 0; t < 160; t++) cfl_step(w);
        float dist = torus_dist(w->orgs[s].com_wx, w->orgs[s].com_wy, sx, sy, 256.0f);
        if (k == 0) { v_orig = dist / 160.0f; m_orig = cfl_org_mass(&w->orgs[s]); }
        else        { v_dup  = dist / 160.0f; m_dup  = cfl_org_mass(&w->orgs[s]); }
        cfl_destroy(w);
    }
    float dv = fabsf(v_dup - v_orig) / (v_orig + 1e-6f);
    double dm = fabs(m_dup - m_orig) / (m_orig + 1e-6);
    int pass = (alive_c1 >= 4 && max_gen >= 2 && v_orig > 0.12f && dv < 0.10f && dm < 0.05);
    printf("  (a) C1_wisps: alive=%d births=%d maxG=%d | (b) Ohno: v=%.3f vs %.3f (%.1f%%), M=%.1f vs %.1f | %s\n",
           alive_c1, births_c1, max_gen, v_orig, v_dup, 100.0f * dv, m_orig, m_dup, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 6: Spatial Shell Armor, Reef Cover & Zero-Rock-Eating Audit
// =========================================================================
static int gate6_shell_reef_and_rock_audit(void) {
    printf("\n[GATE 6] Spatial Shell Armor, Reef Refugia & Zero-Rock-Eating Audit\n");
    CflParams p = cfl_default_params(256, 6001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_budding = false; p.enable_senescence = false;
    p.enable_predation = true; p.enable_reef = true;
    p.mu_move = 0.0f;

    // Build prey with posterior Shell (facing +x -> Shell sits at -x rear, open Core at +x front!)
    CflGenome g_prey = cfl_founder_proto_cell();
    cfl_add_organ(&g_prey, ORG_SHELL, NULL);
    g_prey.organs[1].target_frac = 0.45f;
    g_prey.organs[1].init_angle = (float)M_PI; // Rear (-x)
    g_prey.organs[1].init_radius = 0.75f;
    g_prey.kin_tag[0] = 0.1f; g_prey.kin_tag[1] = 0.1f;

    CflGenome g_pred = make_predator_gland_genome(0.9f, 0.9f);
    g_pred.organs[1].k_to_core.h = 0.0f; g_pred.organs[1].k_from_core.h = 0.0f; // Hold stationary for exact bite geometry

    // (a) Matched overlap geometry: compare Unarmored Prey (Core-only) vs Armored Prey (Core+Shell) vs Dense Reef (B=0.6)
    //     AND compare rear armored side vs front unarmored side on a polarized Core+Shell prey!
    double dmg_front = 0, dmg_rear = 0, dmg_reef = 0;
    for (int mode = 0; mode < 3; mode++) {
        CflWorld *w = cfl_create(&p);
        if (mode == 2) {
            for (int i = 0; i < 256 * 256; i++) w->B[i] = 0.60f;
        }
        // Seed prey at (128,128) with exact matched total mass at bite zone (128,128):
        // mode 0: unarmored Core-only prey; mode 1: armored Core+Shell prey (Shell centered right at bite); mode 2: unarmored inside B=0.6 reef!
        CflGenome gp_use = (mode == 1) ? g_prey : cfl_founder_proto_cell();
        gp_use.kin_tag[0] = 0.1f; gp_use.kin_tag[1] = 0.1f;
        if (mode == 1) { gp_use.organs[1].init_radius = 0.0f; gp_use.organs[1].target_frac = 0.65f; }
        int s_prey = cfl_seed_adult(w, &gp_use, 128.0f, 128.0f, 0.0f, 100.0f);
        cfl_seed_adult(w, &g_pred, 128.0f, 128.0f, 0.0f, 100.0f);
        double m0 = cfl_org_mass(&w->orgs[s_prey]);
        for (int t = 0; t < 5; t++) cfl_step(w);
        double lost = m0 - cfl_org_mass(&w->orgs[s_prey]);
        if (mode == 0) dmg_front = lost;
        else if (mode == 1) dmg_rear = lost;
        else dmg_reef = lost;
        cfl_destroy(w);
    }

    // (b) Zero-Rock-Eating Audit: weathering + predator chipping must put 0.0 into Fdet & 100% into H!
    p.enable_food = true; p.enable_predation = false;
    p.bookkeep_interval = 0;
    p.r_F_uniform = 0.0f; p.r_bg = 0.0f; // Zero external F0 inflow so Fdet tests strictly B->Fdet!
    p.mu_core = 0.0f; p.mu_prop = 0.0f; p.mu_gland = 0.0f;
    p.D_Fdet = 0.0f; p.lam_Fdet = 0.0f;
    CflWorld *w = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) { w->F0[i] = 0.0f; w->F1[i] = 0.0f; w->Fdet[i] = 0.0f; w->B[i] = 0.50f; }
    cfl_seed_adult(w, &g_pred, 128.0f, 128.0f, 0.0f, 90.0f);
    cfl_reset_ledger(w);
    double b0 = 0.0;
    for (int i = 0; i < 256 * 256; i++) b0 += (double)w->B[i];
    for (int t = 0; t < 50; t++) cfl_step(w);
    double b1 = 0.0, fdet_sum = 0.0;
    for (int i = 0; i < 256 * 256; i++) { b1 += (double)w->B[i]; fdet_sum += (double)w->Fdet[i]; }
    double rel_rock = cfl_ledger_rel_err(w);
    cfl_destroy(w);

    double rear_ratio = (dmg_front > 1e-6) ? (dmg_rear / dmg_front) : 1.0;
    double reef_ratio = (dmg_front > 1e-6) ? (dmg_reef / dmg_front) : 1.0;
    int pass = (dmg_front > 2.0 && rear_ratio < 0.45 && reef_ratio < 0.50 &&
                b1 < b0 - 1.0 && fdet_sum == 0.0 && rel_rock < 1e-6);
    printf("  dmg(front/rear/reef)=%.2f/%.2f/%.2f (rear=%.2fx, reef=%.2fx) | dB=%.1f -> Fdet=%.1e, rel|dE|=%.2e | %s\n",
           dmg_front, dmg_rear, dmg_reef, rear_ratio, reef_ratio, b0 - b1, fdet_sum, rel_rock, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 7: Bit-Exact Save/Load Round-Trip & 1-Thread vs 3-Thread Determinism
// =========================================================================
static double compare_worlds_bit_exact(const CflWorld *a, const CflWorld *b) {
    double md = 0.0;
    int wtot = a->p.N * a->p.N;
    for (int i = 0; i < wtot; i++) {
        double d0 = fabs((double)a->F0[i]   - (double)b->F0[i]);   if (d0 > md) md = d0;
        double d1 = fabs((double)a->F1[i]   - (double)b->F1[i]);   if (d1 > md) md = d1;
        double d2 = fabs((double)a->Fdet[i] - (double)b->Fdet[i]); if (d2 > md) md = d2;
        double d3 = fabs((double)a->B[i]    - (double)b->B[i]);    if (d3 > md) md = d3;
    }
    int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    for (int i = 0; i < a->max_orgs; i++) {
        if (a->orgs[i].alive != b->orgs[i].alive) return 1e9;
        if (!a->orgs[i].alive) continue;
        if (a->orgs[i].ox != b->orgs[i].ox || a->orgs[i].oy != b->orgs[i].oy) return 1e9;
        for (int c = 0; c < a->orgs[i].genome.n_ch; c++) {
            for (int j = 0; j < ttot; j++) {
                double d = fabs((double)a->orgs[i].A[c][j] - (double)b->orgs[i].A[c][j]);
                if (d > md) md = d;
            }
        }
    }
    double dl = fabs(a->ledger.H - b->ledger.H) + fabs(a->ledger.S - b->ledger.S) + fabs(a->ledger.I - b->ledger.I);
    if (dl > md) md = dl;
    if (a->rng != b->rng) return 1e9;
    return md;
}

static int gate7_determinism_and_saveload(void) {
    printf("\n[GATE 7] Bit-Exact Save/Load Round-Trip & 1-Thread vs 3-Thread Determinism\n");
    CflParams p1 = cfl_default_params(256, 7001u);
    p1.n_threads = 1; p1.enable_mutation = true; p1.enable_recomb = true; p1.T_mat = 60;
    CflParams p3 = p1; p3.n_threads = 3;

    CflWorld *w1 = cfl_create(&p1);
    CflWorld *w3 = cfl_create(&p3);
    CflGenome g4 = cfl_founder_4organ_test();
    CflGenome gp = make_predator_gland_genome(0.9f, 0.9f);
    for (int k = 0; k < 6; k++) {
        float wx = 40.0f + 35.0f * (float)k, wy = 60.0f + 25.0f * (float)k;
        cfl_seed_adult(w1, (k % 2 == 0) ? &g4 : &gp, wx, wy, 0.5f * (float)k, 95.0f);
        cfl_seed_adult(w3, (k % 2 == 0) ? &g4 : &gp, wx, wy, 0.5f * (float)k, 95.0f);
    }
    cfl_reset_ledger(w1);
    cfl_reset_ledger(w3);

    for (int t = 0; t < 150; t++) { cfl_step(w1); cfl_step(w3); }
    const char *snap_path = "/tmp/cfl_gate7_test.snap";
    int saved = cfl_save(w1, snap_path);
    CflWorld *w_reload = cfl_load(snap_path);

    for (int t = 0; t < 150; t++) {
        cfl_step(w1);
        cfl_step(w3);
        if (w_reload) cfl_step(w_reload);
    }

    double diff_mt   = compare_worlds_bit_exact(w1, w3);
    double diff_snap = w_reload ? compare_worlds_bit_exact(w1, w_reload) : 1e9;
    remove(snap_path);
    int pass = (saved && w_reload && diff_mt == 0.0 && diff_snap == 0.0);
    printf("  1-vs-3 threads max|diff|=%.1e | save/load max|diff|=%.1e | %s\n",
           diff_mt, diff_snap, pass ? "PASS" : "FAIL");
    cfl_destroy(w1); cfl_destroy(w3); if (w_reload) cfl_destroy(w_reload);
    return pass;
}

// =========================================================================
// Automated Common-Garden Competition, Time-Shift & Causal Knockout Harness
// =========================================================================
typedef enum {
    KO_NONE  = 0,
    KO_CTRNN = 1, // Zero all W_in, W_rec, W_out, bias_h, bias_out (dead brain, matched H_base)
    KO_REC   = 2, // Zero W_rec AND collapse leaky memory tau -> dt (tests pure recurrence & temporal memory!)
    KO_EYE   = 3, // Drop ORG_EYESPOT
    KO_SHELL = 4, // Drop ORG_SHELL
    KO_PROP  = 5, // Drop ORG_PROPULSOR
    KO_BIO      = 6, // Drop RX_REEF gland
    KO_PRED     = 7, // Drop RX_PRED gland
    KO_SMALL_CH = 8, // Drop smallest-target_frac non-Core organ (if n_ch > 2) -> neutral bloat check!
    KO_H2_FUNC  = 9, // Zero H >= 2 hidden neuron weights/biases while keeping mu_H & ORG_GANGLION upkeep
    KO_H2_NET   = 10, // Truncate n_hidden -> CFL_BASE_H (2), removing both H > 2 function & mu_H upkeep
    KO_GANGLION = 11, // Drop all ORG_GANGLION channels & truncate n_hidden -> CFL_BASE_H (2)
    KO_TOXIN    = 12, // Drop all ORG_TOXIN channels & zero u_tox output head
    KO_FIN      = 13, // Drop all ORG_FIN hydrofoil channels
    KO_TENTACLE = 14  // Drop all ORG_TENTACLE channels & zero tentacle sensor/motor weights
} CflKnockout;

static CflGenome apply_knockout(CflGenome g, CflKnockout ko) {
    if (ko == KO_CTRNN) {
        memset(&g.brain, 0, sizeof(g.brain));
        g.brain.n_hidden = CFL_BASE_H;
        g.brain.tau[0] = 4.0f; g.brain.tau[1] = 16.0f;
    } else if (ko == KO_REC) {
        memset(g.brain.W_rec, 0, sizeof(g.brain.W_rec));
        for (int h = 0; h < g.brain.n_hidden; h++) g.brain.tau[h] = 0.25f; // Memoryless instantaneous step!
    } else if (ko == KO_EYE) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_EYESPOT) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_SHELL) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_SHELL) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_PROP) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_PROPULSOR) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_BIO) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_GLAND && g.organs[c].gland_rx == RX_REEF) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_PRED) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_GLAND && g.organs[c].gland_rx == RX_PRED) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_SMALL_CH) {
        if (g.n_ch > 2) {
            int sm = 1;
            for (int c = 2; c < g.n_ch; c++) {
                if (g.organs[c].target_frac < g.organs[sm].target_frac) sm = c;
            }
            cfl_drop_organ(&g, sm);
        }
    } else if (ko == KO_H2_FUNC) {
        for (int h = CFL_BASE_H; h < CFL_MAX_H; h++) {
            g.brain.bias_h[h] = 0.0f;
            for (int j = 0; j < CFL_N_IN; j++) g.brain.W_in[h][j] = 0.0f;
            for (int k = 0; k < CFL_MAX_H; k++) {
                g.brain.W_rec[h][k] = 0.0f;
                g.brain.W_rec[k][h] = 0.0f;
            }
            for (int m = 0; m < CFL_N_OUT; m++) g.brain.W_out[m][h] = 0.0f;
        }
    } else if (ko == KO_H2_NET) {
        for (int h = CFL_BASE_H; h < CFL_MAX_H; h++) {
            g.brain.bias_h[h] = 0.0f;
            for (int j = 0; j < CFL_N_IN; j++) g.brain.W_in[h][j] = 0.0f;
            for (int k = 0; k < CFL_MAX_H; k++) {
                g.brain.W_rec[h][k] = 0.0f;
                g.brain.W_rec[k][h] = 0.0f;
            }
            for (int m = 0; m < CFL_N_OUT; m++) g.brain.W_out[m][h] = 0.0f;
        }
        if (g.brain.n_hidden > CFL_BASE_H) g.brain.n_hidden = CFL_BASE_H;
    } else if (ko == KO_GANGLION) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_GANGLION) cfl_drop_organ(&g, c);
        }
        if (g.brain.n_hidden > CFL_BASE_H) g.brain.n_hidden = CFL_BASE_H;
    } else if (ko == KO_TOXIN) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_TOXIN) cfl_drop_organ(&g, c);
        }
        g.brain.bias_out[5] = 0.0f;
        for (int h = 0; h < CFL_MAX_H; h++) g.brain.W_out[5][h] = 0.0f;
    } else if (ko == KO_FIN) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_FIN) cfl_drop_organ(&g, c);
        }
    } else if (ko == KO_TENTACLE) {
        for (int c = g.n_ch - 1; c >= 1; c--) {
            if (g.organs[c].type == ORG_TENTACLE) cfl_drop_organ(&g, c);
        }
        g.brain.bias_out[6] = 0.0f;
        for (int h = 0; h < CFL_MAX_H; h++) {
            g.brain.W_in[h][18] = 0.0f;
            g.brain.W_out[6][h] = 0.0f;
        }
    }
    return g;
}

static double run_competition_once_ex(const CflParams *base_p,
                                      const CflGenome *popA, int nA_pool, int nA_seed,
                                      const CflGenome *popB, int nB_pool, int nB_seed,
                                      int steps, unsigned int seed, int *kills_out) {
    CflParams p = *base_p;
    p.seed = seed;
    p.enable_mutation = false;
    p.enable_recomb = false;
    CflWorld *w = cfl_create(&p);

    int total_seed = nA_seed + nB_seed;
    int side = (int)ceilf(sqrtf((float)total_seed));
    float spacing = (float)p.N / (float)side;
    uint32_t srng = seed ^ 0x9E3779B9u;

    // Interleaved checkerboard placement so A and B experience identical spatial environments!
    int idxA = 0, idxB = 0;
    for (int k = 0; k < total_seed; k++) {
        bool pickA;
        if (idxA < nA_seed && idxB < nB_seed) {
            pickA = ((k * nA_seed) / total_seed >= idxA);
        } else {
            pickA = (idxA < nA_seed);
        }
        int gx = k % side, gy = k / side;
        srng = srng * 1664525u + 1013904223u;
        float jx = ((float)(srng >> 16) / 65536.0f - 0.5f) * 8.0f;
        srng = srng * 1664525u + 1013904223u;
        float jy = ((float)(srng >> 16) / 65536.0f - 0.5f) * 8.0f;
        srng = srng * 1664525u + 1013904223u;
        float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
        float wx = ((float)gx + 0.5f) * spacing + jx;
        float wy = ((float)gy + 0.5f) * spacing + jy;
        const CflGenome *g = pickA ? &popA[idxA++ % nA_pool] : &popB[idxB++ % nB_pool];
        float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        int s = cfl_seed_adult(w, g, wx, wy, ang, 85.0f * hs * hs);
        if (s >= 0) w->orgs[s].lineage_tag = pickA ? 1 : 2;
    }

    double mA0 = 0, mB0 = 0;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        if (w->orgs[i].lineage_tag == 1) mA0 += cfl_org_mass(&w->orgs[i]);
        else if (w->orgs[i].lineage_tag == 2) mB0 += cfl_org_mass(&w->orgs[i]);
    }
    void *mctx = NULL;
#ifdef CFL_USE_METAL
    if (g_comp_metal) {
        int merr = 0;
        mctx = (void *)cfl_metal_create(w, &merr);
    }
#endif
    for (int t = 0; t < steps; t++) step_world_ex(w, mctx);
    maybe_destroy_metal(mctx);

    double mAT = 0, mBT = 0;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        if (w->orgs[i].lineage_tag == 1) mAT += cfl_org_mass(&w->orgs[i]);
        else if (w->orgs[i].lineage_tag == 2) mBT += cfl_org_mass(&w->orgs[i]);
    }
    if (kills_out) *kills_out = w->total_kills;
    float hs_e = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    cfl_destroy(w);
    const double eps = 20.0 * (double)(hs_e * hs_e);
    double ratio_end = (mAT + eps) / (mBT + eps);
    double ratio_beg = (mA0 + eps) / (mB0 + eps);
    return (10000.0 / (double)steps) * log(ratio_end / ratio_beg);
}

static double run_competition_mean_ex(const CflParams *base_p,
                                      const CflGenome *popA, int nA_pool, int nA_seed,
                                      const CflGenome *popB, int nB_pool, int nB_seed,
                                      int steps, int reps, unsigned int base_seed, double *avg_kills) {
    double sum = 0.0;
    int ksum = 0;
    for (int r = 0; r < reps; r++) {
        // Pair each seed (r/2) with exact A/B swap on the SAME seed to cancel spatial wisp variance!
        unsigned int rseed = base_seed + (unsigned)(r / 2) * 131u;
        int kr = 0;
        if ((r & 1) == 0) {
            sum += run_competition_once_ex(base_p, popA, nA_pool, nA_seed, popB, nB_pool, nB_seed, steps, rseed, &kr);
        } else {
            sum -= run_competition_once_ex(base_p, popB, nB_pool, nB_seed, popA, nA_pool, nA_seed, steps, rseed, &kr);
        }
        ksum += kr;
    }
    if (avg_kills) *avg_kills = (double)ksum / (double)reps;
    return sum / (double)reps;
}

static double run_competition_mean(const CflParams *base_p,
                                   const CflGenome *popA, int nA_pool, int nA_seed,
                                   const CflGenome *popB, int nB_pool, int nB_seed,
                                   int steps, int reps, unsigned int base_seed) {
    return run_competition_mean_ex(base_p, popA, nA_pool, nA_seed, popB, nB_pool, nB_seed, steps, reps, base_seed, NULL);
}

// =========================================================================
// GATE 8: Assay Harness Calibration (SELF Negative Control + Synthetic Propulsor KO)
// =========================================================================
static int gate8_assay_calibration(void) {
    printf("\n[GATE 8] Assay Harness Calibration (SELF Negative Control + Synthetic Propulsor KO)\n");
    CflParams p = cfl_default_params(256, 8001u);
    p.n_threads = 2;
    CflGenome g_swim = cfl_founder_proto_swimmer();
    CflGenome g_ko   = apply_knockout(g_swim, KO_PROP);

    double s_self = run_competition_mean(&p, &g_swim, 1, 8, &g_swim, 1, 8, 1200, 2, 8101u);
    double s_prop = run_competition_mean(&p, &g_swim, 1, 8, &g_ko,   1, 8, 1500, 2, 8201u);
    int pass = (fabs(s_self) < 0.15 && s_prop > 0.30);
    printf("  SELF control s_self=%+.3f (|s|<0.15) | Synthetic Propulsor KO s_prop=%+.3f (>+0.30) | %s\n",
           s_self, s_prop, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 9: Anti-Tile-Fog Exploit Audit (Allee Gate + Outer 4-px Margin Absorption)
// =========================================================================
static int gate9_anti_tile_fog(void) {
    printf("\n[GATE 9] Anti-Tile-Fog Exploit Audit (64x64 diffuse fog starves, compact soliton grows)\n");
    CflParams p = cfl_default_params(256, 9001u);
    p.enable_wisps = false; p.enable_biomes = false; p.enable_reef = false;
    p.enable_predation = false; p.enable_budding = false; p.enable_senescence = false;
    p.r_F_uniform = 0.008f;
    CflWorld *w = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) w->F0[i] = 0.65f;

    // Seed 1 compact soliton at (64, 128) and 1 diffuse 0.10-density 64x64 fog square at (192, 128)
    CflGenome g_comp = cfl_founder_proto_cell();
    int s_comp = cfl_seed_adult(w, &g_comp, 64.0f, 128.0f, 0.0f, 80.0f);

    CflGenome g_fog = cfl_founder_proto_cell();
    g_fog.organs[0].k_self.h = 0.0f; // Pure diffuse non-cohesive fog blanket
    int s_fog = cfl_spawn_empty(w, &g_fog, 160, 96, 0, 0);
    for (int i = 0; i < CFL_TILE_SIZE * CFL_TILE_SIZE; i++) w->orgs[s_fog].A[0][i] = 0.10f;
    w->orgs[s_fog].last_mass = (float)cfl_org_mass(&w->orgs[s_fog]);
    w->orgs[s_fog].peak_mass = w->orgs[s_fog].last_mass;
    cfl_reset_ledger(w);

    double m_comp0 = cfl_org_mass(&w->orgs[s_comp]);
    double m_fog0  = cfl_org_mass(&w->orgs[s_fog]);
    for (int t = 0; t < 300; t++) cfl_step(w);
    double m_comp1 = cfl_org_mass(&w->orgs[s_comp]);
    double m_fog1  = cfl_org_mass(&w->orgs[s_fog]);
    double rel_dE  = cfl_ledger_rel_err(w);
    cfl_destroy(w);

    int pass = (rel_dE < 1e-6 && m_comp1 > m_comp0 && m_fog1 < 0.50 * m_fog0);
    printf("  compact: %.1f->%.1f (grew) | fog_64x64: %.1f->%.1f (%.0f%% left) | rel|dE|=%.2e | %s\n",
           m_comp0, m_comp1, m_fog0, m_fog1, 100.0 * m_fog1 / m_fog0, rel_dE, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// GATE 10: Physical Flow-Lenia PDE Mitosis (Conservation, Heritability & Anti-Exploit Guards)
// =========================================================================
static int gate10_pde_mitosis(void) {
    printf("\n[GATE 10] Physical Flow-Lenia PDE Mitosis (Conservation, Heritability & Anti-Exploit)\n");
    CflParams p = cfl_default_params(256, 10001u);
    p.enable_wisps = false; p.enable_biomes = false; p.enable_reef = false;
    p.enable_predation = false; p.enable_senescence = false;
    p.enable_budding = false;       // Strictly ZERO explicit zygote budding — ONLY physical PDE mitosis!
    p.enable_pde_mitosis = true;
    p.pde_mitosis_mode = 0;         // Variant A: preserve mitosed organ fields
    p.r_F_uniform = 0.012f;
    p.T_mat = 40;
    p.bud_cooldown_steps = 120;
    CflWorld *w = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) w->F0[i] = 0.90f;

    // (a) Seed a heavy 4-organ adult (M=165 > single-soliton equilibrium) -> spontaneously pinches into two intact 4-organ twins!
    CflGenome g4 = cfl_founder_4organ_test();
    int s0 = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 165.0f);
    // Also plant a tiny severed dust speck (mass = 4.0 < bud_m_min) in the corner of tile -> MUST dissolve, NEVER promote!
    w->orgs[s0].A[0][8 * CFL_TILE_SIZE + 8] = 4.0f;
    cfl_reset_ledger(w);

    int max_alive = 1, mitosis_ok_ch = 0;
    for (int t = 1; t <= 800; t++) {
        cfl_step(w);
        int al = cfl_alive_count(w);
        if (al > max_alive) max_alive = al;
        if (w->total_mitosis >= 1) {
            for (int i = 0; i < w->max_orgs; i++) {
                if (i != s0 && w->orgs[i].alive && w->orgs[i].genome.n_ch == 4 && cfl_org_mass(&w->orgs[i]) >= 20.0) {
                    mitosis_ok_ch = 4;
                }
            }
            if (t >= 300) break;
        }
    }
    double rel_dE = cfl_ledger_rel_err(w);
    int n_mit = w->total_mitosis;
    cfl_destroy(w);

    // (b) Anti-micro-bud exploit check: split speck < 30% mass (15 vs 100) MUST NOT promote even if separated!
    p.enable_food = false;
    w = cfl_create(&p);
    int sa = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 100.0f);
    w->orgs[sa].age = 500; // Mature!
    // Paint a 15-mass Core blob 20 px away (below 30% ratio AND below bud_m_min=22)
    for (int dy = -2; dy <= 2; dy++)
        for (int dx = -2; dx <= 2; dx++)
            w->orgs[sa].A[0][(32 + dy) * CFL_TILE_SIZE + (52 + dx)] = 0.6f; // 15.0 mass
    cfl_reset_ledger(w);
    cfl_bookkeep(w);
    int exploit_blocked = (w->total_mitosis == 0 && cfl_alive_count(w) == 1);
    cfl_destroy(w);

    int pass = (rel_dE < 1e-6 && n_mit >= 1 && mitosis_ok_ch == 4 && max_alive >= 2 && exploit_blocked);
    printf("  mitosis=%d | max_alive=%d | daughter_ch=%d/4 | micro_bud_blocked=%d | rel|dE|=%.2e | %s\n",
           n_mit, max_alive, mitosis_ok_ch, exploit_blocked, rel_dE, pass ? "PASS" : "FAIL");
    return pass;
}

// =========================================================================
// v3.0 Phase 1 Verification Suite (`--mode test_v3` & `--mode test_c1_mitosis`)
// =========================================================================
static int test_c1_mitosis_impl(bool quiet) {
    if (!quiet) printf("\n=== EXP 19 v3.0 R3.3 C=1 PURE PDE m=2 MITOSIS (`--mode test_c1_mitosis`) ===\n");
    CflParams p = cfl_default_params(256, 33001u);
    p.enable_budding = false;
    p.enable_pde_mitosis = true;
    p.T_mat = 150;
    CflWorld *w = cfl_create(&p);
    CflGenome g1 = cfl_founder_proto_cell();
    for (int k = 0; k < 6; k++) {
        int wm = (k % 3) * (w->n_wisps / 3);
        float ang = w->wisp_psi[wm] + 0.35f * (float)((k / 3) ? 1 : -1);
        float wx = w->wisp_x0[wm] + 15.0f * cosf(ang);
        float wy = w->wisp_y0[wm] + 15.0f * sinf(ang);
        cfl_seed_adult(w, &g1, wx, wy, 0.0f, 75.0f);
    }
    cfl_reset_ledger(w);

    double max_org_mass = 0.0;
    int maxG = 0;
    for (int t = 1; t <= 4000; t++) {
        cfl_step(w);
        for (int i = 0; i < w->max_orgs; i++) {
            if (!w->orgs[i].alive) continue;
            double m = cfl_org_mass(&w->orgs[i]);
            if (m > max_org_mass) max_org_mass = m;
            if (w->orgs[i].generation > maxG) maxG = w->orgs[i].generation;
        }
    }
    double rel_dE = cfl_ledger_rel_err(w);
    int n_mit = w->total_mitosis;
    int n_alive = cfl_alive_count(w);
    cfl_destroy(w);

    // Regression: calm food-free C=1 cells (M0=130, 170) stay quiescent without premature dissolution,
    // and M0=240 (age >= T_mat=250) cleaves conservatively with zero Fdet dissolution.
    double calm_dS_max = 0.0;
    float calm_drift_130 = 0.0f, calm_drift_170 = 0.0f;
    {
        float m0s[3] = {130.0f, 170.0f, 240.0f};
        for (int ci = 0; ci < 3; ci++) {
            CflParams pc = cfl_default_params(256, 33100u + (uint32_t)ci);
            pc.enable_food = false; pc.enable_wisps = false; pc.enable_biomes = false;
            pc.enable_reef = false; pc.enable_predation = false; pc.enable_budding = false;
            pc.enable_senescence = false; pc.enable_pde_mitosis = true;
            CflWorld *wc = cfl_create(&pc);
            CflGenome gc = cfl_founder_proto_cell();
            int sc = cfl_seed_adult(wc, &gc, 128.0f, 128.0f, 0.0f, m0s[ci]);
            float x0 = wc->orgs[sc].com_wx, y0 = wc->orgs[sc].com_wy;
            for (int t = 0; t < 600; t++) cfl_step(wc);
            float dx = wc->orgs[sc].com_wx - x0, dy = wc->orgs[sc].com_wy - y0;
            float dr = sqrtf(dx * dx + dy * dy);
            double fd = 0.0;
            for (int idx = 0; idx < 256 * 256; idx++) fd += wc->Fdet[idx];
            if (fd > calm_dS_max) calm_dS_max = fd;
            if (ci == 0) calm_drift_130 = dr;
            if (ci == 1) calm_drift_170 = dr;
            cfl_destroy(wc);
        }
    }

    int pass = (max_org_mass < 300.0 && n_mit >= 3 && maxG >= 2 && rel_dE < 1e-6 &&
                calm_dS_max < 1e-3 && calm_drift_130 < 0.05f && calm_drift_170 < 0.80f);
    printf("  [R3.3 C=1 Mitosis] alive=%d | total_mitosis=%d (>=3) | maxG=%d (>=2) | max_M=%.1f (<300) | calm(d130=%.4f d170=%.3f dS=%.3f) | rel|dE|=%.2e | %s\n",
           n_alive, n_mit, maxG, max_org_mass, calm_drift_130, calm_drift_170, calm_dS_max, rel_dE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_r31_reef_and_eyespot(void) {
    printf("\n[V3 R3.1] Saturating Reef Cover Cap (<=8x, <Shell) & Dense-Wall EyeSpot Gating\n");
    CflParams p = cfl_default_params(256, 31001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_budding = false; p.enable_senescence = false; p.enable_pde_mitosis = false;
    p.enable_predation = true; p.enable_reef = true;
    p.mu_move = 0.0f;

    CflGenome g_pred = make_predator_gland_genome(0.9f, 0.9f);
    g_pred.organs[1].k_to_core.h = 0.0f; g_pred.organs[1].k_from_core.h = 0.0f;

    double dmg[5] = {0, 0, 0, 0, 0};
    // 0: open unarmored, 1: reef(0.72) unarmored, 2: reef(0.72) reef-builder, 3: open Shell(0.55), 4: reef(0.72) Reef+Shell(0.55)
    for (int mode = 0; mode < 5; mode++) {
        CflWorld *w = cfl_create(&p);
        if (mode == 1 || mode == 2 || mode == 4) {
            for (int i = 0; i < 256 * 256; i++) w->B[i] = 0.72f;
        }
        CflGenome gp = cfl_founder_proto_cell();
        gp.kin_tag[0] = 0.1f; gp.kin_tag[1] = 0.1f;
        if (mode == 2 || mode == 4) {
            cfl_add_organ(&gp, ORG_GLAND, NULL);
            for (int c = 1; c < gp.n_ch; c++) {
                if (gp.organs[c].type == ORG_GLAND) {
                    gp.organs[c].gland_rx = RX_REEF;
                    gp.organs[c].target_frac = 0.12f;
                }
            }
        }
        if (mode == 3 || mode == 4) {
            cfl_add_organ(&gp, ORG_SHELL, NULL);
            for (int c = 1; c < gp.n_ch; c++) {
                if (gp.organs[c].type == ORG_SHELL) {
                    gp.organs[c].init_radius = 0.0f;
                    gp.organs[c].target_frac = 0.65f;
                }
            }
        }
        cfl_sort_organs(&gp);
        int sp = cfl_seed_adult(w, &gp, 128.0f, 128.0f, 0.0f, 100.0f);
        cfl_seed_adult(w, &g_pred, 128.0f, 128.0f, 0.0f, 100.0f);
        double m0 = cfl_org_mass(&w->orgs[sp]);
        for (int t = 0; t < 5; t++) cfl_step(w);
        dmg[mode] = m0 - cfl_org_mass(&w->orgs[sp]);
        cfl_destroy(w);
    }
    double atten_rf = dmg[0] / (dmg[2] + 1e-9);
    double atten_sh = dmg[0] / (dmg[3] + 1e-9);

    // EyeSpot dense-wall gating
    CflParams pe = cfl_default_params(256, 31002u);
    pe.enable_food = false; pe.enable_wisps = false; pe.enable_biomes = false;
    pe.enable_predation = false; pe.enable_budding = false; pe.enable_senescence = false;
    pe.enable_reef = true;
    CflGenome g4 = cfl_founder_4organ_test();
    CflGenome gt = cfl_founder_proto_cell();
    float bio_clear = 0, bio_light = 0, bio_wall = 0;
    for (int bmode = 0; bmode < 3; bmode++) {
        CflWorld *w = cfl_create(&pe);
        if (bmode == 1) {
            for (int i = 0; i < 256 * 256; i++) w->B[i] = 0.07f; // <= B_wall_thresh (0.09)
        } else if (bmode == 2) {
            for (int y = 112; y <= 144; y++)
                for (int x = 134; x <= 148; x++) w->B[y * 256 + x] = 0.80f; // dense wall
        }
        int se = cfl_seed_adult(w, &g4, 128.0f, 128.0f, 0.0f, 95.0f);
        cfl_seed_adult(w, &gt, 154.0f, 128.0f, 0.0f, 22.0f);
        cfl_world_pre_tile_pass(w);
        cfl_org_step_ctrnn_only(w, &w->orgs[se]);
        if (bmode == 0) bio_clear = w->orgs[se].nn_in[10];
        else if (bmode == 1) bio_light = w->orgs[se].nn_in[10];
        else bio_wall = w->orgs[se].nn_in[10];
        cfl_destroy(w);
    }

    // Bleaching conservation check
    CflParams pb = cfl_default_params(256, 31003u);
    pb.enable_food = false; pb.enable_wisps = false; pb.enable_biomes = false;
    pb.enable_predation = false; pb.enable_budding = false; pb.enable_senescence = false;
    pb.enable_reef = true; pb.enable_bleaching = true;
    pb.bleach_period = 100; pb.bleach_dur = 50; pb.bleach_mult = 5.0f;
    CflWorld *wb = cfl_create(&pb);
    for (int i = 0; i < 256 * 256; i++) wb->B[i] = 0.50f;
    cfl_reset_ledger(wb);
    for (int t = 0; t < 40; t++) cfl_step(wb);
    double b_q0 = wb->B[32 * 256 + 32];
    double b_q3 = wb->B[192 * 256 + 192];
    double rel_bleach = cfl_ledger_rel_err(wb);
    cfl_destroy(wb);

    int pass = (p.reef_cover_cap == 7.0f && atten_rf <= 8.05 && atten_rf < atten_sh &&
                dmg[4] < dmg[2] && bio_clear > 0.10f &&
                fabsf(bio_light - bio_clear) < 1e-6f && bio_wall < 0.75f * bio_clear &&
                b_q0 < b_q3 && rel_bleach < 1e-6);
    printf("  atten(rf_builder=%.2fx <= 8.0, shell=%.2fx) | dmg(rf=%.2f > rf+sh=%.2f) | eye(clear=%.3f light=%.3f wall=%.3f) | bleach(q0=%.3f<q3=%.3f dE=%.1e) | %s\n",
           atten_rf, atten_sh, dmg[2], dmg[4], bio_clear, bio_light, bio_wall, b_q0, b_q3, rel_bleach, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_r32_vcol_and_gape(void) {
    printf("\n[V3 R3.2] Coherent v_col Anti-Squeegee, 2.5px Halo Nibble, Shell Stiffness & gape_floor\n");
    CflParams p = cfl_default_params(256, 32001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_reef = false; p.enable_predation = false; p.enable_budding = false;
    p.enable_senescence = false; p.enable_pde_mitosis = false;

    // 1. Non-predator head-on collision: detach_steps == 0 & passive organs stay attached
    CflWorld *w = cfl_create(&p);
    CflGenome ga = cfl_founder_4organ_test(); ga.kin_tag[0] = 0.1f; ga.kin_tag[1] = 0.1f;
    CflGenome gb = cfl_founder_4organ_test(); gb.kin_tag[0] = 0.9f; gb.kin_tag[1] = 0.9f;
    int sa = cfl_seed_adult(w, &ga, 120.0f, 128.0f, 0.0f, 95.0f);
    int sb = cfl_seed_adult(w, &gb, 136.0f, 128.0f, (float)M_PI, 95.0f);
    int max_detach = 0;
    float min_sep = 1e9f, max_pas_sep = 0.0f;
    for (int t = 0; t < 200; t++) {
        cfl_step(w);
        if (w->orgs[sa].detach_steps > max_detach) max_detach = w->orgs[sa].detach_steps;
        if (w->orgs[sb].detach_steps > max_detach) max_detach = w->orgs[sb].detach_steps;
        float d = torus_dist(w->orgs[sa].com_wx, w->orgs[sa].com_wy, w->orgs[sb].com_wx, w->orgs[sb].com_wy, 256.0f);
        if (d < min_sep) min_sep = d;
        for (int idx = 0; idx < 2; idx++) {
            const CflOrg *o = &w->orgs[idx == 0 ? sa : sb];
            float cx, cy, px, py;
            get_channel_world_com(w, o, 0, &cx, &cy);
            for (int c = 1; c < o->genome.n_ch; c++) {
                get_channel_world_com(w, o, c, &px, &py);
                float ps = torus_dist(px, py, cx, cy, 256.0f);
                if (ps > max_pas_sep) max_pas_sep = ps;
            }
        }
    }
    cfl_destroy(w);

    // 2. Outer 2.5px RX_PRED halo nibble (where A_other < col_a_thresh = 0.13)
    CflParams pp = p;
    pp.enable_predation = true;
    pp.force_ctrnn_override = true; pp.forced_nn_out[2] = 1.0f;
    w = cfl_create(&pp);
    CflGenome g_pred = make_predator_gland_genome(0.9f, 0.9f);
    g_pred.organs[1].k_to_core.h = 0.0f; g_pred.organs[1].k_from_core.h = 0.0f;
    g_pred.organs[1].init_radius = 0.70f;
    CflGenome g_prey = cfl_founder_proto_cell(); g_prey.kin_tag[0] = 0.1f; g_prey.kin_tag[1] = 0.1f;
    int sp = cfl_seed_adult(w, &g_prey, 138.0f, 128.0f, 0.0f, 80.0f);
    cfl_seed_adult(w, &g_pred, 124.0f, 128.0f, 0.0f, 100.0f);
    double mp0 = cfl_org_mass(&w->orgs[sp]);
    for (int t = 0; t < 10; t++) cfl_step(w);
    double halo_dmg = mp0 - cfl_org_mass(&w->orgs[sp]);
    cfl_destroy(w);

    // 3. ORG_SHELL extra stiffness in col_pre
    double col_core = 0.0, col_sh = 0.0;
    for (int mode = 0; mode < 2; mode++) {
        w = cfl_create(&p);
        CflGenome g_probe = cfl_founder_proto_cell(); g_probe.kin_tag[0] = 0.1f; g_probe.kin_tag[1] = 0.1f;
        CflGenome g_nbr   = cfl_founder_proto_cell(); g_nbr.kin_tag[0] = 0.9f; g_nbr.kin_tag[1] = 0.9f;
        if (mode == 1) {
            cfl_add_organ(&g_nbr, ORG_SHELL, NULL);
            g_nbr.organs[1].init_radius = 0.0f;
            g_nbr.organs[1].target_frac = 0.60f;
        }
        int spr = cfl_seed_adult(w, &g_probe, 128.0f, 128.0f, 0.0f, 100.0f);
        cfl_seed_adult(w, &g_nbr, 131.0f, 128.0f, 0.0f, 100.0f);
        cfl_step(w);
        if (w->orgs[spr].has_col_pre && w->orgs[spr].col_pre) {
            double s = 0.0;
            for (int i = 0; i < CFL_TILE_SIZE * CFL_TILE_SIZE; i++) s += (double)w->orgs[spr].col_pre[i];
            if (mode == 0) col_core = s; else col_sh = s;
        }
        cfl_destroy(w);
    }

    // 4. gape_floor = 0.72 check (small predator vs large prey)
    w = cfl_create(&pp);
    sp = cfl_seed_adult(w, &g_prey, 128.0f, 128.0f, 0.0f, 260.0f);
    cfl_seed_adult(w, &g_pred, 128.0f, 128.0f, 0.0f, 45.0f);
    double mp_big0 = cfl_org_mass(&w->orgs[sp]);
    for (int t = 0; t < 5; t++) cfl_step(w);
    double big_dmg = mp_big0 - cfl_org_mass(&w->orgs[sp]);
    cfl_destroy(w);

    // Active non-shelled head-on collision checks: Core+Prop+EyeSpot+Gland and C=2 Core+Prop at nn_out[0]=0.4..1.0
    int ns_ghost = 0, ns_det = 0;
    float ns_min_sep = 1e9f;
    for (int scase = 0; scase < 3; scase++) {
        CflParams pn = cfl_default_params(256, 32090u + (uint32_t)scase);
        pn.enable_food = false; pn.enable_wisps = false; pn.enable_biomes = false;
        pn.enable_reef = false; pn.enable_predation = false; pn.enable_budding = false;
        pn.enable_senescence = false; pn.enable_pde_mitosis = false;
        pn.force_ctrnn_override = true;
        pn.forced_nn_out[0] = (scase == 0) ? 0.4f : 1.0f;
        CflWorld *wn = cfl_create(&pn);
        CflGenome gna = (scase < 2) ? cfl_founder_proto_swimmer() : cfl_founder_4organ_test();
        CflGenome gnb = (scase < 2) ? cfl_founder_proto_swimmer() : cfl_founder_4organ_test();
        if (scase == 2) {
            uint32_t rna = 12345u, rnb = 12345u;
            cfl_drop_organ(&gna, 2); cfl_add_organ(&gna, ORG_EYESPOT, &rna);
            cfl_drop_organ(&gnb, 2); cfl_add_organ(&gnb, ORG_EYESPOT, &rnb);
        }
        gna.kin_tag[0] = 0.1f; gna.kin_tag[1] = 0.1f;
        gnb.kin_tag[0] = 0.9f; gnb.kin_tag[1] = 0.9f;
        int ia = cfl_seed_adult(wn, &gna, 114.0f, 128.0f, 0.0f, 95.0f);
        int ib = cfl_seed_adult(wn, &gnb, 142.0f, 128.0f, (float)M_PI, 95.0f);
        for (int t = 1; t <= 250; t++) {
            cfl_step(wn);
            float dx = wn->orgs[ib].com_wx - wn->orgs[ia].com_wx;
            float dy = wn->orgs[ib].com_wy - wn->orgs[ia].com_wy;
            float sep = sqrtf(dx * dx + dy * dy);
            if (sep < ns_min_sep) ns_min_sep = sep;
            if (sep < 2.0f || (dx <= 0.0f && fabsf(dy) < 4.0f)) ns_ghost++;
            if (wn->orgs[ia].detach_steps > ns_det) ns_det = wn->orgs[ia].detach_steps;
            if (wn->orgs[ib].detach_steps > ns_det) ns_det = wn->orgs[ib].detach_steps;
        }
        cfl_destroy(wn);
    }

    int pass = (p.gape_floor == 0.72f && max_detach == 0 && max_pas_sep < 8.5f && min_sep > 3.5f &&
                halo_dmg > 0.05 && col_sh > 1.5 * col_core && big_dmg > 0.5 &&
                ns_ghost == 0 && ns_det == 0 && ns_min_sep > 2.0f);
    printf("  detach=%d | min_sep=%.2f pas_sep=%.2f | noshell_ho(ghost=%d det=%d sep=%.2f) | halo_dmg=%.2f | col(sh=%.1f > 1.5*core=%.1f) | gape0.72_dmg=%.2f | %s\n",
           max_detach, min_sep, max_pas_sep, ns_ghost, ns_det, ns_min_sep, halo_dmg, col_sh, col_core, big_dmg, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_r34_ganglion(void) {
    printf("\n[V3 R3.4] ORG_GANGLION: Zero-Mean Sprouts, O(H^2) Upkeep, 0.15x Steric, Live Gain, Sensors & KO_GANGLION\n");
    CflParams p = cfl_default_params(256, 34001u);
    p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
    p.enable_reef = false; p.enable_predation = false; p.enable_budding = false;
    p.enable_senescence = false; p.enable_pde_mitosis = false;
    p.mu_move = 0.002f;

    // 1. Zero-mean axonal sprouts preserve parent H=2 CPG
    CflGenome g_base = cfl_founder_proto_swimmer();
    g_base.brain.W_in[0][7] = 1.5f;
    g_base.brain.W_rec[0][1] = 1.2f;
    g_base.brain.W_rec[1][0] = -1.2f;
    g_base.brain.W_out[0][0] = 0.8f;
    g_base.brain.W_out[1][1] = 0.4f;

    CflGenome g_gang = g_base;
    uint32_t rng = 34002u;
    cfl_add_organ(&g_gang, ORG_GANGLION, &rng);
    bool zero_sprout = (g_gang.brain.n_hidden == 3);
    for (int m = 0; m < CFL_N_OUT; m++) if (fabsf(g_gang.brain.W_out[m][2]) > 1e-6f) zero_sprout = false;
    for (int k = 0; k < CFL_MAX_H; k++) {
        if (fabsf(g_gang.brain.W_rec[2][k]) > 1e-6f || fabsf(g_gang.brain.W_rec[k][2]) > 1e-6f) zero_sprout = false;
    }

    float out0_diff = 0.0f;
    {
        CflWorld *w1 = cfl_create(&p);
        CflWorld *w2 = cfl_create(&p);
        int s1 = cfl_seed_adult(w1, &g_base, 128.0f, 128.0f, 0.0f, 95.0f);
        int s2 = cfl_seed_adult(w2, &g_gang, 128.0f, 128.0f, 0.0f, 95.0f);
        for (int t = 0; t < 120; t++) { cfl_step(w1); cfl_step(w2); }
        out0_diff = fabsf(w1->orgs[s1].nn_out[0] - w2->orgs[s2].nn_out[0]) +
                    fabsf(w1->orgs[s1].nn_out[1] - w2->orgs[s2].nn_out[1]);
        cfl_destroy(w1); cfl_destroy(w2);
    }

    // 2. O(H^2) stacked upkeep on 3+ ganglia
    double dh_h[3] = {0, 0, 0}; // H=3 (1 gang), H=4 (2 gang), H=6 (4 gang)
    int n_add[3] = {1, 2, 4};
    for (int k = 0; k < 3; k++) {
        CflWorld *w = cfl_create(&p);
        CflGenome gg = cfl_founder_proto_swimmer();
        for (int g = 0; g < n_add[k]; g++) cfl_add_organ(&gg, ORG_GANGLION, NULL);
        int sg = cfl_seed_adult(w, &gg, 128.0f, 128.0f, 0.0f, 100.0f);
        w->orgs[sg].dH_org = 0.0;
        cfl_org_step_ctrnn_only(w, &w->orgs[sg]);
        dh_h[k] = w->orgs[sg].dH_org;
        cfl_destroy(w);
    }

    // 3. 0.15x steric push of ORG_GANGLION vs ORG_CORE in col_pre
    double col_core_only = 0.0, col_gang_dom = 0.0;
    for (int mode = 0; mode < 2; mode++) {
        CflWorld *w = cfl_create(&p);
        CflGenome g_probe = cfl_founder_proto_cell(); g_probe.kin_tag[0] = 0.1f; g_probe.kin_tag[1] = 0.1f;
        CflGenome g_nbr   = cfl_founder_proto_cell(); g_nbr.kin_tag[0] = 0.9f; g_nbr.kin_tag[1] = 0.9f;
        if (mode == 1) cfl_add_organ(&g_nbr, ORG_GANGLION, NULL);
        int spr = cfl_seed_adult(w, &g_probe, 128.0f, 128.0f, 0.0f, 100.0f);
        int snb = cfl_seed_adult(w, &g_nbr,   131.0f, 128.0f, 0.0f, 100.0f);
        if (mode == 1) {
            // Put neighbor's mass strictly in ORG_GANGLION at identical spatial distribution as mode 0 Core!
            int gch = -1;
            for (int c = 1; c < w->orgs[snb].genome.n_ch; c++) {
                if (w->orgs[snb].genome.organs[c].type == ORG_GANGLION) { gch = c; break; }
            }
            if (gch >= 0) {
                for (int i = 0; i < CFL_TILE_SIZE * CFL_TILE_SIZE; i++) {
                    float tot = w->orgs[snb].A[0][i] + w->orgs[snb].A[gch][i];
                    w->orgs[snb].A[0][i] = 0.0f;
                    w->orgs[snb].A[gch][i] = tot;
                }
            }
        }
        cfl_step(w);
        if (w->orgs[spr].has_col_pre && w->orgs[spr].col_pre) {
            double s = 0.0;
            for (int i = 0; i < CFL_TILE_SIZE * CFL_TILE_SIZE; i++) s += (double)w->orgs[spr].col_pre[i];
            if (mode == 0) col_core_only = s; else col_gang_dom = s;
        }
        cfl_destroy(w);
    }

    // 4. Live gang_gain degradation on damage + non-visual sensors I[14..15]
    CflParams pf = p;
    pf.enable_food = true;
    CflWorld *wf = cfl_create(&pf);
    for (int i = 0; i < 256 * 256; i++) {
        wf->F0[i] = 0.85f; wf->F1[i] = 0.60f; wf->Fdet[i] = 0.40f;
    }
    CflGenome gl = cfl_founder_proto_swimmer();
    cfl_add_organ(&gl, ORG_GANGLION, NULL);
    gl.brain.tau[2] = 1.5f;
    gl.brain.W_in[2][6] = 2.0f;
    gl.brain.W_in[2][14] = 1.0f;
    gl.brain.W_in[2][15] = 1.0f;
    gl.brain.W_in[2][10] = 1.0f; // Should be gated to 0 since no EyeSpot!
    gl.brain.W_out[1][2] = 2.0f;
    int sl = cfl_seed_adult(wf, &gl, 128.0f, 128.0f, 0.0f, 120.0f);
    // Test gate_unexpressed_synapses preserved I[14..15] and zeroed I[9..13]
    bool nonvis_ok = (fabsf(wf->orgs[sl].genome.brain.W_in[2][14] - 1.0f) < 1e-6f &&
                      fabsf(wf->orgs[sl].genome.brain.W_in[2][15] - 1.0f) < 1e-6f &&
                      fabsf(wf->orgs[sl].genome.brain.W_in[2][10]) < 1e-6f);

    // Ensure full ganglion mass >= M_target
    int gang_ch = -1;
    for (int c = 1; c < wf->orgs[sl].genome.n_ch; c++) {
        if (wf->orgs[sl].genome.organs[c].type == ORG_GANGLION) { gang_ch = c; break; }
    }
    for (int t = 0; t < 15; t++) cfl_org_step_ctrnn_only(wf, &wf->orgs[sl]);
    bool sens14_ok = (fabsf(wf->orgs[sl].nn_in[14] - 0.60f) < 0.02f &&
                      fabsf(wf->orgs[sl].nn_in[15] - 0.40f) < 0.02f);
    float out_full = wf->orgs[sl].nn_out[1];
    // Damage ganglion to ~25% of M_target (scale A[gang_ch] so total = 2.5 < M_target=10.2)
    double mg_cur = cfl_org_ch_mass(&wf->orgs[sl], gang_ch);
    float sc_half = (mg_cur > 1e-6) ? (float)(2.5 / mg_cur) : 0.0f;
    for (int i = 0; i < CFL_TILE_SIZE * CFL_TILE_SIZE; i++) wf->orgs[sl].A[gang_ch][i] *= sc_half;
    cfl_org_step_ctrnn_only(wf, &wf->orgs[sl]);
    float out_damaged = wf->orgs[sl].nn_out[1];
    // Zero ganglion mass completely
    memset(wf->orgs[sl].A[gang_ch], 0, (size_t)CFL_TILE_SIZE * CFL_TILE_SIZE * sizeof(float));
    cfl_org_step_ctrnn_only(wf, &wf->orgs[sl]);
    float out_zero = wf->orgs[sl].nn_out[1];
    cfl_destroy(wf);

    // 5. KO_GANGLION vs KO_H2_FUNC
    CflGenome g_ko_gang = apply_knockout(gl, KO_GANGLION);
    CflGenome g_ko_h2fn = apply_knockout(gl, KO_H2_FUNC);
    bool ko_ok = (g_ko_gang.n_ch == 2 && g_ko_gang.brain.n_hidden == CFL_BASE_H &&
                  g_ko_h2fn.n_ch == 3 && g_ko_h2fn.brain.n_hidden == 3 &&
                  fabsf(g_ko_h2fn.brain.W_out[1][2]) < 1e-6f);

    double steric_ratio = col_gang_dom / (col_core_only + 1e-9);
    int pass = (zero_sprout && out0_diff < 0.12f &&
                dh_h[1] > 2.0 * dh_h[0] && dh_h[2] > 5.0 * dh_h[1] &&
                steric_ratio < 0.25 && nonvis_ok && sens14_ok &&
                out_full > 0.30f && out_damaged > 0.05f && out_damaged < 0.65f * out_full &&
                fabsf(out_zero) < 1e-6f && ko_ok);
    printf("  zero_sprout=%d (d_out=%.3f) | upkeep(H3/4/6)=%.4f/%.4f/%.4f | steric=%.3fx | gain(full=%.3f dmg=%.3f zero=%.3f) | nonvis=%d sens14=%d ko=%d | %s\n",
           zero_sprout, out0_diff, dh_h[0], dh_h[1], dh_h[2], steric_ratio,
           out_full, out_damaged, out_zero, nonvis_ok, sens14_ok, ko_ok, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_mode(void) {
    printf("\n=== COMBINATORIAL FLOW-LENIA v3.0 PHASE 1 VERIFICATION (`--mode test_v3`) ===\n");
    int t1 = test_v3_r31_reef_and_eyespot();
    int t2 = test_v3_r32_vcol_and_gape();
    int t3 = test_c1_mitosis_impl(false);
    int t4 = test_v3_r34_ganglion();
    int tot = t1 + t2 + t3 + t4;
    printf("\n=========================================================\n");
    printf("  v3.0 PHASE 1 SUMMARY: %d/4 PASSED\n", tot);
    printf("=========================================================\n");
    return (tot == 4) ? 0 : 1;
}

// =========================================================================
// v3.0 Phase 2 Verification Suite (`--mode test_v3_p2`)
// =========================================================================
static int test_v3_p2_exploit_and_ganglion(void) {
    printf("\n[P2.1] Mini-Jaw Omnivore Floor & Lighter 1st-Ganglion Upkeep\n");
    CflParams p = cfl_default_params(128, 32001u);

    CflGenome g_clean = cfl_founder_proto_swimmer();
    cfl_add_organ(&g_clean, ORG_GLAND, NULL);
    for (int c = 1; c < g_clean.n_ch; c++) {
        if (g_clean.organs[c].type == ORG_GLAND) {
            g_clean.organs[c].gland_rx = RX_F0_TO_F1;
            g_clean.organs[c].target_frac = 0.20f;
        }
    }

    // 5% mini-jaw exploit genome: 20% RX_F0_TO_F1 + 5% RX_PRED
    CflGenome g_mini = g_clean;
    cfl_add_organ(&g_mini, ORG_GLAND, NULL);
    for (int c = g_mini.n_ch - 1; c >= 1; c--) {
        if (g_mini.organs[c].type == ORG_GLAND) {
            g_mini.organs[c].gland_rx = RX_PRED;
            g_mini.organs[c].target_frac = 0.05f;
            break;
        }
    }

    // 25% honest predator+gland genome
    CflGenome g_full = g_mini;
    for (int c = 1; c < g_full.n_ch; c++) {
        if (g_full.organs[c].type == ORG_GLAND && g_full.organs[c].gland_rx == RX_PRED) {
            g_full.organs[c].target_frac = 0.25f;
        }
    }

    // Build temporary CflOrg structs with all organs expressed to evaluate cfl_org_basal_efficiency
    CflOrg o_clean, o_mini, o_full;
    memset(&o_clean, 0, sizeof(o_clean)); o_clean.genome = g_clean;
    memset(&o_mini,  0, sizeof(o_mini));  o_mini.genome  = g_mini;
    memset(&o_full,  0, sizeof(o_full));  o_full.genome  = g_full;
    for (int c = 0; c < CFL_MAX_CH; c++) {
        o_clean.organ_expressed[c] = (c < g_clean.n_ch);
        o_mini.organ_expressed[c]  = (c < g_mini.n_ch);
        o_full.organ_expressed[c]  = (c < g_full.n_ch);
    }

    float eff_clean = cfl_org_basal_efficiency(&o_clean, p.alpha_alloc);
    float eff_mini  = cfl_org_basal_efficiency(&o_mini,  p.alpha_alloc);
    float eff_full  = cfl_org_basal_efficiency(&o_full,  p.alpha_alloc);
    bool floor_ok = (eff_clean > 0.75f &&
                     fabsf(eff_mini - eff_full) < 1e-5f &&
                     eff_mini <= 0.66f);

    bool gang_ok = (fabsf(p.mu_ganglion - 0.0028f) < 1e-6f);
    int pass = (floor_ok && gang_ok);
    printf("  basal_eff(clean=%.3f, 5%%_pred=%.3f, 25%%_pred=%.3f) | mu_gang=%.4f | %s\n",
           eff_clean, eff_mini, eff_full, p.mu_ganglion, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_contact_venom(void) {
    printf("\n[P2.2] ORG_TOXIN Pre-Bite Contact Venom (Saturation Gate + Shell Attenuation + Conservation)\n");
    // Build stationary predator (unarmored vs armored) and prey (none, 5% mini-tox, 24% full-tox)
    CflGenome g_pred = make_predator_gland_genome(0.90f, 0.90f);
    g_pred.organs[1].k_to_core.h = 0.0f; g_pred.organs[1].k_from_core.h = 0.0f;

    CflGenome g_pred_sh = g_pred;
    cfl_add_organ(&g_pred_sh, ORG_SHELL, NULL);
    for (int c = 1; c < g_pred_sh.n_ch; c++) {
        if (g_pred_sh.organs[c].type == ORG_SHELL) {
            g_pred_sh.organs[c].init_radius = 0.0f;
            g_pred_sh.organs[c].target_frac = 0.45f;
        }
    }
    cfl_sort_organs(&g_pred_sh);

    CflGenome g_prey_none = cfl_founder_proto_cell();
    g_prey_none.kin_tag[0] = 0.10f; g_prey_none.kin_tag[1] = 0.10f;

    CflGenome g_prey_mini = g_prey_none;
    cfl_add_organ(&g_prey_mini, ORG_TOXIN, NULL);
    for (int c = 1; c < g_prey_mini.n_ch; c++) {
        if (g_prey_mini.organs[c].type == ORG_TOXIN) {
            g_prey_mini.organs[c].init_radius = 0.0f;
            g_prey_mini.organs[c].target_frac = 0.05f;
        }
    }
    cfl_sort_organs(&g_prey_mini);

    CflGenome g_prey_full = g_prey_none;
    cfl_add_organ(&g_prey_full, ORG_TOXIN, NULL);
    for (int c = 1; c < g_prey_full.n_ch; c++) {
        if (g_prey_full.organs[c].type == ORG_TOXIN) {
            g_prey_full.organs[c].init_radius = 0.0f;
            g_prey_full.organs[c].target_frac = 0.24f;
        }
    }
    cfl_sort_organs(&g_prey_full);

    double pred_mass_after[4] = {0};
    double pred_pain[4] = {0};
    double max_rel_dE = 0.0;
    const CflGenome *preds[4] = {&g_pred, &g_pred, &g_pred, &g_pred_sh};
    const CflGenome *preys[4] = {&g_prey_none, &g_prey_mini, &g_prey_full, &g_prey_full};

    for (int k = 0; k < 4; k++) {
        CflParams p = cfl_default_params(128, 32100u + (unsigned)k);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_mutation = false;
        p.enable_recomb = false;
        p.enable_budding = false;
        p.enable_pde_mitosis = false;
        p.enable_shocks = false;
        p.mu_move = 0.0f;
        p.force_ctrnn_override = true;
        // Predator active bite (nn_out[2]=+1), zero ink secretion (nn_out[5]=-1) so we isolate contact venom!
        p.forced_nn_out[0] = 0.0f;
        p.forced_nn_out[1] = 0.0f;
        p.forced_nn_out[2] = 1.0f;
        p.forced_nn_out[3] = 0.0f;
        p.forced_nn_out[4] = 0.0f;
        p.forced_nn_out[5] = -1.0f;
        CflWorld *w = cfl_create(&p);
        int sp = cfl_seed_adult(w, preds[k], 64.0f, 64.0f, 0.0f, 80.0f);
        int sy = cfl_seed_adult(w, preys[k], 64.0f, 64.0f, 0.0f, 80.0f);
        (void)sy;
        cfl_reset_ledger(w);
        double pain_sum = 0.0;
        for (int s = 0; s < 15; s++) {
            cfl_step(w);
            pain_sum += (double)w->orgs[sp].pain_accum;
        }
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rel_dE) max_rel_dE = rdE;
        pred_mass_after[k] = w->orgs[sp].alive ? cfl_org_mass(&w->orgs[sp]) : 0.0;
        pred_pain[k] = pain_sum;
        cfl_destroy(w);
    }

    // Contact venom should hurt predator more on full-tox than mini-tox than non-tox; Shell attenuates pain/loss
    bool venom_hurts = (pred_mass_after[2] < pred_mass_after[0] - 0.5 && pred_pain[2] > pred_pain[0] + 0.5);
    bool sat_gate    = (pred_pain[2] > 2.0 * pred_pain[1] + 0.1);
    bool shell_helps = (pred_pain[3] < 0.70 * pred_pain[2]);
    bool cons_ok     = (max_rel_dE < 1e-6);
    int pass = (venom_hurts && sat_gate && shell_helps && cons_ok);
    printf("  pred_m(none=%.2f mini=%.2f full=%.2f sh=%.2f) | pain(%.2f/%.2f/%.2f/%.2f) | rel|dE|=%.2e | %s\n",
           pred_mass_after[0], pred_mass_after[1], pred_mass_after[2], pred_mass_after[3],
           pred_pain[0], pred_pain[1], pred_pain[2], pred_pain[3], max_rel_dE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_ink_plume_and_kin(void) {
    printf("\n[P2.3] CTRNN Ink Plume: Deadzone, 1:1 Biomass Cost, WTA Kin Immunity, EyeSpot Occlusion & Fast Decay\n");
    CflGenome g_tox = cfl_founder_proto_swimmer();
    cfl_add_organ(&g_tox, ORG_TOXIN, NULL);
    for (int c = 1; c < g_tox.n_ch; c++) {
        if (g_tox.organs[c].type == ORG_TOXIN) g_tox.organs[c].target_frac = 0.24f;
    }
    g_tox.kin_tag[0] = 0.15f; g_tox.kin_tag[1] = 0.15f;
    cfl_sort_organs(&g_tox);

    // 1. Deadzone check: nn_out[5] = -0.80 -> u_tox_raw = 0.10 <= 0.20 -> ZERO toxin emitted!
    double T_silent = 0.0;
    {
        CflParams p = cfl_default_params(128, 32201u);
        p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[5] = -0.80f;
        CflWorld *w = cfl_create(&p);
        cfl_seed_adult(w, &g_tox, 64.0f, 64.0f, 0.0f, 75.0f);
        for (int s = 0; s < 20; s++) cfl_step(w);
        for (int i = 0; i < 128 * 128; i++) T_silent += w->T[i];
        cfl_destroy(w);
    }

    // 2. Active ink secretion + fast decay + exact conservation
    double T_peak = 0.0, T_decayed = 0.0, rel_dE_plume = 0.0;
    {
        CflParams p = cfl_default_params(128, 32202u);
        p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[5] = 1.0f;
        CflWorld *w = cfl_create(&p);
        cfl_seed_adult(w, &g_tox, 64.0f, 64.0f, 0.0f, 75.0f);
        cfl_reset_ledger(w);
        for (int s = 0; s < 25; s++) cfl_step(w);
        for (int i = 0; i < 128 * 128; i++) T_peak += w->T[i];
        // Shut off ink valve and let it decay 100 steps (dt=0.25, lam_tox=0.18 -> exp(-4.5) ~ 1.1%)
        w->p.forced_nn_out[5] = -1.0f;
        for (int s = 0; s < 100; s++) cfl_step(w);
        for (int i = 0; i < 128 * 128; i++) T_decayed += w->T[i];
        rel_dE_plume = cfl_ledger_rel_err(w);
        cfl_destroy(w);
    }

    // 3. Winner-take-all kin immunity + zero Fdet farming + in[16] & EyeSpot ink occlusion (in[17])
    double kin_pain = 0.0, nonkin_pain = 0.0, kin_in16 = 0.0, nonkin_in16 = 0.0;
    double dFdet_burn = 0.0, rel_dE_burn = 0.0;
    float eye_clear = 0.0f, eye_inked = 0.0f, eye_in17 = 0.0f;
    {
        CflParams p = cfl_default_params(128, 32203u);
        p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false; p.enable_shocks = false;
        p.mu_core = 0.0f; p.mu_prop = 0.0f; p.mu_shell = 0.0f; p.mu_eye = 0.0f;
        p.mu_gland = 0.0f; p.mu_ganglion = 0.0f; p.mu_toxin = 0.0f;
        CflWorld *w = cfl_create(&p);
        // Zero food/detritus so any Fdet gain would immediately expose a leak
        memset(w->F0, 0, (size_t)128 * 128 * sizeof(float));
        memset(w->F1, 0, (size_t)128 * 128 * sizeof(float));
        memset(w->Fdet, 0, (size_t)128 * 128 * sizeof(float));

        CflGenome g_kin = cfl_founder_proto_cell();
        g_kin.kin_tag[0] = 0.15f; g_kin.kin_tag[1] = 0.15f;
        CflGenome g_non = cfl_founder_proto_cell();
        g_non.kin_tag[0] = 0.85f; g_non.kin_tag[1] = 0.85f;

        int sk = cfl_seed_adult(w, &g_kin, 32.0f, 64.0f, 0.0f, 55.0f);
        int sn = cfl_seed_adult(w, &g_non, 96.0f, 64.0f, 0.0f, 55.0f);

        // Paint identical toxin patches with kin_tag=(0.15, 0.15) on BOTH organisms
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                float d1 = hypotf((float)x - 32.0f, (float)y - 64.0f);
                float d2 = hypotf((float)x - 96.0f, (float)y - 64.0f);
                if (d1 < 10.0f || d2 < 10.0f) {
                    int idx = y * 128 + x;
                    w->T[idx] = 0.80f;
                    w->T_k0[idx] = 0.15f;
                    w->T_k1[idx] = 0.15f;
                }
            }
        }
        cfl_reset_ledger(w);
        double fdet0 = 0.0;
        for (int i = 0; i < 128 * 128; i++) fdet0 += w->Fdet[i];

        for (int s = 0; s < 8; s++) cfl_step(w);

        double fdet1 = 0.0;
        for (int i = 0; i < 128 * 128; i++) fdet1 += w->Fdet[i];
        dFdet_burn = fdet1 - fdet0;
        rel_dE_burn = cfl_ledger_rel_err(w);
        kin_pain = w->orgs[sk].pain_accum;
        nonkin_pain = w->orgs[sn].pain_accum;
        kin_in16 = w->orgs[sk].nn_in[16];
        nonkin_in16 = w->orgs[sn].nn_in[16];
        cfl_destroy(w);
    }

    // 4. EyeSpot ink occlusion + in[17] forward ink plume sensor
    {
        CflParams p = cfl_default_params(128, 32204u);
        p.enable_shocks = false;
        CflWorld *w = cfl_create(&p);
        CflGenome g_eye = cfl_founder_proto_swimmer();
        cfl_add_organ(&g_eye, ORG_EYESPOT, NULL);
        g_eye.kin_tag[0] = 0.10f; g_eye.kin_tag[1] = 0.10f;
        cfl_sort_organs(&g_eye);
        CflGenome g_target = cfl_founder_proto_cell();
        g_target.kin_tag[0] = 0.90f; g_target.kin_tag[1] = 0.90f;

        int se = cfl_seed_adult(w, &g_eye, 40.0f, 64.0f, 0.0f, 65.0f);
        cfl_seed_adult(w, &g_target, 62.0f, 64.0f, 0.0f, 65.0f);
        w->orgs[se].heading_x = 1.0f; w->orgs[se].heading_y = 0.0f; w->orgs[se].has_heading = true;
        cfl_world_pre_tile_pass(w);
        cfl_org_step_ctrnn_only(w, &w->orgs[se]);
        eye_clear = w->orgs[se].nn_in[9] + w->orgs[se].nn_in[10] + w->orgs[se].nn_in[11];

        // Place ink cloud between eye (x=40) and target (x=62)
        for (int y = 56; y <= 72; y++) {
            for (int x = 46; x <= 64; x++) {
                int idx = y * 128 + x;
                w->T[idx] = 1.0f;
                w->T_k0[idx] = 0.90f;
                w->T_k1[idx] = 0.90f;
            }
        }
        cfl_world_pre_tile_pass(w);
        cfl_org_step_ctrnn_only(w, &w->orgs[se]);
        eye_inked = w->orgs[se].nn_in[9] + w->orgs[se].nn_in[10] + w->orgs[se].nn_in[11];
        eye_in17 = w->orgs[se].nn_in[17];
        cfl_destroy(w);
    }

    bool ok_silent  = (T_silent < 1e-6);
    bool ok_emit    = (T_peak > 1.0 && T_decayed < 0.15 * T_peak && rel_dE_plume < 1e-6);
    bool ok_kin     = (kin_pain < 1e-6 && nonkin_pain > 0.5 && kin_in16 < 1e-6 && nonkin_in16 > 0.1 &&
                       fabs(dFdet_burn) < 1e-5 && rel_dE_burn < 1e-6);
    bool ok_occlude = (eye_clear > 0.10f && eye_inked < 0.50f * eye_clear && eye_in17 > 0.25f);
    int pass = (ok_silent && ok_emit && ok_kin && ok_occlude);
    printf("  T_sil=%.3f T_pk=%.2f T_dec=%.2f | pain(kin=%.3f non=%.2f) in16(%.2f/%.2f) dFdet=%.1e | eye(clr=%.2f ink=%.2f in17=%.2f) | dE=%.1e/%.1e | %s\n",
           T_silent, T_peak, T_decayed, kin_pain, nonkin_pain, kin_in16, nonkin_in16,
           dFdet_burn, eye_clear, eye_inked, eye_in17, rel_dE_plume, rel_dE_burn, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_aperiodic_shocks(void) {
    printf("\n[P2.4] Aperiodic Selective Shocks (Bleach, Storm, Upwell + Iso-Energetic Conservation)\n");
    CflParams p = cfl_default_params(128, 32301u);
    p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
    p.enable_shocks = true;
    p.shock_period = 100;
    p.shock_dur = 50;

    // 1. Check epoch 0 is always shock-free and epochs 1..30 visit all 3 shock types
    int quad0 = -1;
    CflShockType s0 = (CflShockType)cfl_eval_shock(50, p.seed, p.enable_shocks, p.shock_period, p.shock_dur, &quad0);
    int seen[4] = {0, 0, 0, 0};
    int step_bleach = -1, step_storm = -1, step_upwell = -1;
    int q_bleach = 0;
    for (int ep = 1; ep <= 30; ep++) {
        int q = -1;
        int st = ep * p.shock_period + 5;
        CflShockType tp = (CflShockType)cfl_eval_shock(st, p.seed, p.enable_shocks, p.shock_period, p.shock_dur, &q);
        seen[(int)tp]++;
        if (tp == SHOCK_BLEACH && step_bleach < 0) { step_bleach = st; q_bleach = q; }
        if (tp == SHOCK_STORM  && step_storm  < 0) { step_storm  = st; }
        if (tp == SHOCK_UPWELL && step_upwell < 0) { step_upwell = st; }
    }

    // 2. Verify SHOCK_BLEACH depletes target quadrant reef ~5.5x faster than opposite quadrant, conserves E
    double b_hit = 0.0, b_opp = 0.0, b_loss_ratio = 0.0, rel_dE_bleach = 0.0;
    if (step_bleach > 0) {
        CflParams pb = p;
        pb.enable_biomes = false;
        CflWorld *w = cfl_create(&pb);
        for (int i = 0; i < 128 * 128; i++) w->B[i] = 0.50f;
        w->step_count = step_bleach;
        cfl_reset_ledger(w);
        for (int s = 0; s < 30; s++) cfl_step(w);
        rel_dE_bleach = cfl_ledger_rel_err(w);
        int q_opp = q_bleach ^ 3;
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                int q = (x >= 64 ? 1 : 0) + (y >= 64 ? 2 : 0);
                if (q == q_bleach) b_hit += w->B[y * 128 + x];
                else if (q == q_opp) b_opp += w->B[y * 128 + x];
            }
        }
        double b_init_q = 0.50 * 64.0 * 64.0;
        b_loss_ratio = (b_init_q - b_hit) / ((b_init_q - b_opp) + 1e-9);
        cfl_destroy(w);
    }

    // 3. Verify SHOCK_UPWELL converts F0 -> F1 + Fdet iso-energetically
    double f1_up = 0.0, fd_up = 0.0, rel_dE_upwell = 0.0;
    if (step_upwell > 0) {
        CflWorld *w = cfl_create(&p);
        memset(w->F1, 0, (size_t)128 * 128 * sizeof(float));
        memset(w->Fdet, 0, (size_t)128 * 128 * sizeof(float));
        w->step_count = step_upwell;
        cfl_reset_ledger(w);
        for (int s = 0; s < 30; s++) cfl_step(w);
        rel_dE_upwell = cfl_ledger_rel_err(w);
        for (int i = 0; i < 128 * 128; i++) {
            f1_up += w->F1[i];
            fd_up += w->Fdet[i];
        }
        cfl_destroy(w);
    }

    // 4. Verify SHOCK_STORM amplifies gyre drift on a passive cell
    double dx_calm = 0.0, dx_storm = 0.0, rel_dE_storm = 0.0;
    if (step_storm > 0) {
        CflGenome gc = cfl_founder_proto_cell();
        for (int k = 0; k < 2; k++) {
            CflParams ps = p;
            ps.enable_shocks = (k == 1);
            CflWorld *w = cfl_create(&ps);
            // Place in gyre lane (y = 32, where u_bg_x is strong)
            int s0_id = cfl_seed_adult(w, &gc, 64.0f, 32.0f, 0.0f, 55.0f);
            w->step_count = step_storm;
            cfl_reset_ledger(w);
            float x0 = w->orgs[s0_id].com_wx, y0 = w->orgs[s0_id].com_wy;
            for (int s = 0; s < 30; s++) cfl_step(w);
            if (k == 1) rel_dE_storm = cfl_ledger_rel_err(w);
            double d = hypot((double)(w->orgs[s0_id].com_wx - x0), (double)(w->orgs[s0_id].com_wy - y0));
            if (k == 0) dx_calm = d; else dx_storm = d;
            cfl_destroy(w);
        }
    }

    bool sched_ok  = (s0 == SHOCK_NONE && seen[SHOCK_BLEACH] > 0 && seen[SHOCK_STORM] > 0 && seen[SHOCK_UPWELL] > 0);
    bool bleach_ok = (b_loss_ratio > 4.5 && rel_dE_bleach < 1e-6);
    bool upwell_ok = (f1_up > 5.0 && fd_up > 3.0 && rel_dE_upwell < 1e-6);
    bool storm_ok  = (dx_storm > 1.5 * dx_calm && rel_dE_storm < 1e-6);
    int pass = (sched_ok && bleach_ok && upwell_ok && storm_ok);
    printf("  ep0=%d seen(B/S/U)=%d/%d/%d | bleach(ratio=%.2fx dE=%.1e) | upwell(F1=%.1f Fd=%.1f dE=%.1e) | storm(%.2f vs %.2f dE=%.1e) | %s\n",
           (int)s0, seen[1], seen[2], seen[3], b_loss_ratio, rel_dE_bleach,
           f1_up, fd_up, rel_dE_upwell, dx_storm, dx_calm, rel_dE_storm, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_snapshot_and_ko(void) {
    printf("\n[P2.5] CFLSNAP1 v9 Round-Trip, v6/v7/v8 Backward-Compat Load & KO_TOXIN / KO_FIN / KO_TENTACLE\n");
    CflParams p = cfl_default_params(128, 32401u);
    p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
    p.force_ctrnn_override = true; p.forced_nn_out[5] = 1.0f;
    CflWorld *w = cfl_create(&p);
    CflGenome gt = cfl_founder_proto_swimmer();
    cfl_add_organ(&gt, ORG_TOXIN, NULL);
    cfl_add_organ(&gt, ORG_FIN, NULL);
    cfl_add_organ(&gt, ORG_TENTACLE, NULL);
    cfl_sort_organs(&gt);
    cfl_seed_adult(w, &gt, 64.0f, 64.0f, 0.0f, 70.0f);
    for (int s = 0; s < 15; s++) cfl_step(w);

    const char *tmp_path = "/tmp/cfl_test_v8_rt.cfl";
    bool saved = cfl_save(w, tmp_path);
    CflWorld *w2 = saved ? cfl_load(tmp_path) : NULL;
    double max_t_diff = 1e9;
    double E_diff = 1e9;
    bool fin_param_ok = false;
    if (w2) {
        max_t_diff = 0.0;
        for (int i = 0; i < 128 * 128; i++) {
            double d = fabs((double)w->T[i] - (double)w2->T[i]);
            if (d > max_t_diff) max_t_diff = d;
            double dk0 = fabs((double)w->T_k0[i] - (double)w2->T_k0[i]);
            if (dk0 > max_t_diff) max_t_diff = dk0;
        }
        E_diff = fabs(cfl_total_energy(w) - cfl_total_energy(w2));
        fin_param_ok = (w2->p.enable_fin == w->p.enable_fin && fabsf(w2->p.mu_fin - w->p.mu_fin) < 1e-7f);
        cfl_destroy(w2);
    }
    remove(tmp_path);
    cfl_destroy(w);

    // KO_TOXIN & KO_FIN checks
    CflGenome g_ko = apply_knockout(gt, KO_TOXIN);
    bool ko_ok = (g_ko.n_ch == gt.n_ch - 1 && fabsf(g_ko.brain.bias_out[5]) < 1e-6f);
    for (int c = 1; c < g_ko.n_ch; c++) {
        if (g_ko.organs[c].type == ORG_TOXIN) ko_ok = false;
    }
    CflGenome g_kf = apply_knockout(gt, KO_FIN);
    bool ko_fin_ok = (g_kf.n_ch == gt.n_ch - 1);
    for (int c = 1; c < g_kf.n_ch; c++) {
        if (g_kf.organs[c].type == ORG_FIN) ko_fin_ok = false;
    }
    CflGenome g_kt = apply_knockout(gt, KO_TENTACLE);
    bool ko_tent_ok = (g_kt.n_ch == gt.n_ch - 1 && fabsf(g_kt.brain.bias_out[6]) < 1e-6f);
    for (int c = 1; c < g_kt.n_ch; c++) {
        if (g_kt.organs[c].type == ORG_TENTACLE) ko_tent_ok = false;
    }

    // Optional v6 & v7 backward-compatibility load tests on real S3DF checkpoints if present
    bool compat_ok = true;
    int v6_alive = -1, v7_alive = -1;
    double v6_rdE = 0.0, v7_rdE = 0.0;
    const char *v6_path = "results/cfl_v3_s3_swimmer_30003_400k.cfl";
    FILE *fp = fopen(v6_path, "rb");
    if (fp) {
        fclose(fp);
        CflWorld *wv6 = cfl_load(v6_path);
        if (!wv6) {
            compat_ok = false;
        } else {
            v6_alive = 0;
            for (int i = 0; i < wv6->max_orgs; i++) if (wv6->orgs[i].alive) v6_alive++;
            cfl_reset_ledger(wv6);
            for (int s = 0; s < 5; s++) cfl_step(wv6);
            v6_rdE = cfl_ledger_rel_err(wv6);
            if (!(v6_alive > 50 && v6_rdE < 1e-6)) compat_ok = false;
            cfl_destroy(wv6);
        }
    }
    const char *v7_path = "results/s3df_v3/cfl_v3p2_swimmer_512/seed_40002/ckpt/snap_t200000.cfl";
    FILE *fp7 = fopen(v7_path, "rb");
    if (fp7) {
        fclose(fp7);
        CflWorld *wv7 = cfl_load(v7_path);
        if (!wv7) {
            compat_ok = false;
        } else {
            v7_alive = 0;
            for (int i = 0; i < wv7->max_orgs; i++) if (wv7->orgs[i].alive) v7_alive++;
            cfl_reset_ledger(wv7);
            for (int s = 0; s < 5; s++) cfl_step(wv7);
            v7_rdE = cfl_ledger_rel_err(wv7);
            if (!(v7_alive > 50 && v7_rdE < 1e-6)) compat_ok = false;
            cfl_destroy(wv7);
        }
    }

    int pass = (saved && fin_param_ok && max_t_diff == 0.0 && E_diff < 1e-9 && ko_ok && ko_fin_ok && ko_tent_ok && compat_ok);
    printf("  v9_rt(saved=%d fin_p=%d max|dT|=%.1e dE=%.1e) | ko(tox=%d fin=%d tent=%d) | compat(v6=%d/%.1e v7=%d/%.1e ok=%d) | %s\n",
           saved, fin_param_ok, max_t_diff, E_diff, ko_ok, ko_fin_ok, ko_tent_ok, v6_alive, v6_rdE, v7_alive, v7_rdE, compat_ok, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_hydro_sculpting(void) {
    printf("\n[P2.6] 3-Moment Shape-Coupled Hydrodynamics (Yaw Torque, Fineness Form Drag & Galilean Invariance)\n");
    // 1. Bilateral symmetry vs left/right lopsided Shell swimmers (zero CTRNN turn!)
    double d_ang[3] = {0.0, 0.0, 0.0};
    double h_work[3] = {0.0, 0.0, 0.0};
    double max_rdE = 0.0;
    const float sh_angles[3] = { 0.0f, +1.35f, -1.35f };
    for (int k = 0; k < 3; k++) {
        CflParams p = cfl_default_params(128, 32500u + (unsigned)k);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[0] = 0.8f; // steady forward thrust
        p.forced_nn_out[1] = 0.0f; // ZERO muscular steering -> pure hydrodynamic yaw!
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_swimmer();
        cfl_add_organ(&g, ORG_SHELL, NULL);
        for (int c = 1; c < g.n_ch; c++) {
            if (g.organs[c].type == ORG_SHELL) {
                g.organs[c].target_frac = 0.28f;
                g.organs[c].init_angle = sh_angles[k];
                g.organs[c].init_radius = 0.80f;
                g.organs[c].h_bilat = 0.0f;
                g.organs[c].h_from_prop = 0.0f;
            }
        }
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 64.0f, 64.0f, 0.0f, 90.0f);
        cfl_reset_ledger(w);
        float a0 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        for (int s = 0; s < 80; s++) cfl_step(w);
        float a1 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        float da = a1 - a0;
        while (da >  3.14159265f) da -= 6.2831853f;
        while (da < -3.14159265f) da += 6.2831853f;
        d_ang[k] = (double)da;
        h_work[k] = w->ledger.H;
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        cfl_destroy(w);
    }

    // 2. Frontal fineness form drag: streamlined torpedo (a2=+0.65) vs wide hammerhead (a2=-0.65)
    double dist_torp = 0.0, dist_wide = 0.0;
    for (int k = 0; k < 2; k++) {
        CflParams p = cfl_default_params(128, 32510u + (unsigned)k);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[0] = 0.8f; p.forced_nn_out[1] = 0.0f;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_swimmer();
        // Shape-only comparison: same Core/Propulsor, add symmetric Shell stretched parallel vs perpendicular!
        cfl_add_organ(&g, ORG_SHELL, NULL);
        for (int c = 1; c < g.n_ch; c++) {
            if (g.organs[c].type == ORG_SHELL) {
                g.organs[c].target_frac = 0.28f;
                g.organs[c].init_angle = 0.0f;
                g.organs[c].init_radius = 0.55f;
                g.organs[c].h_bilat = (k == 0) ? -0.60f : +1.10f;
                g.organs[c].asym_a2 = (k == 0) ? +0.65f : -0.65f;
            }
        }
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 40.0f, 64.0f, 0.0f, 90.0f);
        float x0 = w->orgs[sl].com_wx;
        for (int s = 0; s < 100; s++) cfl_step(w);
        double dx = (double)(w->orgs[sl].com_wx - x0);
        if (dx < -64.0) dx += 128.0;
        if (k == 0) dist_torp = dx; else dist_wide = dx;
        cfl_destroy(w);
    }

    // 3. Galilean invariance: lopsided stationary cell drifting in gyre has zero yaw
    double gyre_asym_ok = 1.0;
    {
        CflParams p = cfl_default_params(128, 32520u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = true;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        CflWorld *w = cfl_create(&p);
        CflGenome gc = cfl_founder_proto_cell();
        int sl = cfl_seed_adult(w, &gc, 64.0f, 32.0f, 0.0f, 60.0f);
        for (int s = 0; s < 25; s++) cfl_step(w);
        if (fabsf(w->orgs[sl].last_swim_fwd) > 1e-4f) gyre_asym_ok = 0.0;
        cfl_destroy(w);
    }

    bool sym_ok    = (fabs(d_ang[0]) < 0.02);
    bool yaw_ok    = (d_ang[1] > 0.06 && d_ang[2] < -0.06 && fabs(d_ang[1] + d_ang[2]) < 0.03);
    bool form_ok   = (dist_torp > dist_wide + 0.3);
    bool cons_ok   = (max_rdE < 1e-6 && gyre_asym_ok > 0.5);
    int pass = (sym_ok && yaw_ok && form_ok && cons_ok);
    printf("  dAng(sym=%+.3f L=%+.3f R=%+.3f rad) | H(sym=%.2f L=%.2f) | dist(torp=%.2f > wide=%.2f) | rel|dE|=%.1e | %s\n",
           d_ang[0], d_ang[1], d_ang[2], h_work[0], h_work[1], dist_torp, dist_wide, max_rdE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p3_fin_hydro_and_toxin_reflex(void) {
    printf("\n[P2.7] v3.0p3: ORG_FIN Anisotropic Hydrofoil, EyeSpot Hydro Exclusion & Toxin Birth Reflex\n");
    double max_rdE = 0.0;

    // 1. Zero free thrust on Core + Fin (strictly motionless)
    double v_fin_only = 0.0;
    {
        CflParams p = cfl_default_params(128, 32601u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_cell();
        cfl_add_organ(&g, ORG_FIN, NULL);
        for (int c = 1; c < g.n_ch; c++) {
            if (g.organs[c].type == ORG_FIN) g.organs[c].target_frac = 0.25f;
        }
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 64.0f, 64.0f, 0.0f, 75.0f);
        cfl_reset_ledger(w);
        float x0 = w->orgs[sl].com_wx, y0 = w->orgs[sl].com_wy;
        for (int s = 0; s < 100; s++) cfl_step(w);
        v_fin_only = hypot((double)(w->orgs[sl].com_wx - x0), (double)(w->orgs[sl].com_wy - y0)) / 100.0;
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        cfl_destroy(w);
    }

    // 2. EyeSpot excluded from 3-moment hydro (lopsided EyeSpot produces ~0 yaw!)
    double d_ang_eye = 0.0;
    {
        CflParams p = cfl_default_params(128, 32602u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[0] = 0.8f; p.forced_nn_out[1] = 0.0f;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_swimmer();
        cfl_add_organ(&g, ORG_EYESPOT, NULL);
        for (int c = 1; c < g.n_ch; c++) {
            if (g.organs[c].type == ORG_EYESPOT) {
                g.organs[c].target_frac = 0.22f;
                g.organs[c].init_angle = +1.35f;
                g.organs[c].init_radius = 0.85f;
                g.organs[c].h_bilat = 0.0f;
            }
        }
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 64.0f, 64.0f, 0.0f, 85.0f);
        float a0 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        for (int s = 0; s < 80; s++) cfl_step(w);
        float a1 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        float da = a1 - a0;
        while (da >  3.14159265f) da -= 6.2831853f;
        while (da < -3.14159265f) da += 6.2831853f;
        d_ang_eye = fabs((double)da);
        cfl_destroy(w);
    }

    // 3. Asymmetric Fin causes strong yaw spinout; symmetric Fin boosts BOTH straight cruise speed & CTRNN turning
    double d_ang_fin_sym = 0.0, d_ang_fin_asym = 0.0;
    double d_turn_base = 0.0, d_turn_fin = 0.0;
    double dist_base_straight = 0.0, dist_fin_straight = 0.0;
    for (int k = 0; k < 5; k++) {
        CflParams p = cfl_default_params(128, 32610u + (unsigned)k);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[0] = 0.8f;
        p.forced_nn_out[1] = (k == 2 || k == 3) ? 0.55f : 0.0f;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_swimmer();
        if (k != 2 && k != 4) {
            cfl_add_organ(&g, ORG_FIN, NULL);
            for (int c = 1; c < g.n_ch; c++) {
                if (g.organs[c].type == ORG_FIN) {
                    g.organs[c].target_frac = (k == 0) ? 0.14f : 0.22f;
                    g.organs[c].init_angle = (k == 1) ? +1.35f : 0.0f;
                    g.organs[c].init_radius = (k == 0) ? 0.68f : 0.85f;
                    g.organs[c].h_bilat = (k == 1) ? 0.0f : +0.70f;
                    g.organs[c].h_from_prop = (k == 0) ? 0.40f : 0.0f;
                }
            }
            cfl_sort_organs(&g);
        }
        // k=0 adds a 14% Fin onto the same 90-mass Core+Prop engine (M=105) so we test pure hydrodynamic boost!
        float seed_m = (k == 0) ? 105.0f : 90.0f;
        int sl = cfl_seed_adult(w, &g, 40.0f, 64.0f, 0.0f, seed_m);
        cfl_reset_ledger(w);
        float x0 = w->orgs[sl].com_wx;
        float a0 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        for (int s = 0; s < 70; s++) cfl_step(w);
        float a1 = atan2f(w->orgs[sl].heading_y, w->orgs[sl].heading_x);
        float da = a1 - a0;
        while (da >  3.14159265f) da -= 6.2831853f;
        while (da < -3.14159265f) da += 6.2831853f;
        double dx = (double)(w->orgs[sl].com_wx - x0);
        if (dx < -64.0) dx += 128.0;
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        if (k == 0) { d_ang_fin_sym = fabs((double)da); dist_fin_straight = dx; }
        else if (k == 1) d_ang_fin_asym = (double)da;
        else if (k == 2) d_turn_base = fabs((double)da);
        else if (k == 3) d_turn_fin = fabs((double)da);
        else dist_base_straight = dx;
        cfl_destroy(w);
    }

    // 4. ORG_TOXIN birth synaptogenesis (silent at rest, fires ink on bite) + 2.5*A_tox pre-bite deterrence
    double T_rest = 0.0, T_bitten = 0.0;
    double prey_loss_notox = 0.0, prey_loss_tox = 0.0;
    {
        CflGenome g_mut = cfl_founder_proto_swimmer();
        cfl_add_organ(&g_mut, ORG_TOXIN, NULL);
        for (int c = 1; c < g_mut.n_ch; c++) {
            if (g_mut.organs[c].type == ORG_TOXIN) g_mut.organs[c].target_frac = 0.22f;
        }
        g_mut.kin_tag[0] = 0.15f; g_mut.kin_tag[1] = 0.15f;
        cfl_sort_organs(&g_mut);

        // Resting silence (live CTRNN, NO override)
        CflParams p = cfl_default_params(128, 32620u);
        p.enable_mutation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_shocks = false; p.enable_predation = true;
        CflWorld *w = cfl_create(&p);
        cfl_seed_adult(w, &g_mut, 64.0f, 64.0f, 0.0f, 75.0f);
        for (int s = 0; s < 25; s++) cfl_step(w);
        for (int i = 0; i < 128 * 128; i++) T_rest += w->T[i];
        cfl_destroy(w);

        // Under predator attack: compare non-toxic prey vs fresh ORG_TOXIN mutant
        CflGenome g_pred = cfl_founder_proto_swimmer();
        cfl_add_organ(&g_pred, ORG_GLAND, NULL);
        for (int c = 1; c < g_pred.n_ch; c++) {
            if (g_pred.organs[c].type == ORG_GLAND) {
                g_pred.organs[c].gland_rx = RX_PRED;
                g_pred.organs[c].target_frac = 0.35f;
            }
        }
        g_pred.kin_tag[0] = 0.85f; g_pred.kin_tag[1] = 0.85f;
        g_pred.brain.bias_out[2] = +3.0f; // active jaws!
        cfl_sort_organs(&g_pred);
        CflGenome g_plain = cfl_founder_proto_swimmer();
        g_plain.kin_tag[0] = 0.15f; g_plain.kin_tag[1] = 0.15f;

        for (int k = 0; k < 2; k++) {
            CflParams pa = p;
            pa.enable_food = true; pa.enable_wisps = false; pa.enable_biomes = false;
            pa.mu_core = 0.0f; pa.mu_prop = 0.0f; pa.mu_gland = 0.0f; pa.mu_toxin = 0.0f;
            CflWorld *wa = cfl_create(&pa);
            memset(wa->F0, 0, (size_t)128 * 128 * sizeof(float));
            memset(wa->F1, 0, (size_t)128 * 128 * sizeof(float));
            memset(wa->Fdet, 0, (size_t)128 * 128 * sizeof(float));
            int s_prey = cfl_seed_adult(wa, (k == 0) ? &g_plain : &g_mut, 64.0f, 64.0f, 0.0f, 80.0f);
            cfl_seed_adult(wa, &g_pred, 71.0f, 64.0f, (float)M_PI, 95.0f);
            double m0 = cfl_org_mass(&wa->orgs[s_prey]);
            cfl_reset_ledger(wa);
            for (int s = 0; s < 14; s++) cfl_step(wa);
            double m1 = wa->orgs[s_prey].alive ? cfl_org_mass(&wa->orgs[s_prey]) : 0.0;
            double rdE = cfl_ledger_rel_err(wa);
            if (rdE > max_rdE) max_rdE = rdE;
            if (k == 0) {
                prey_loss_notox = m0 - m1;
            } else {
                prey_loss_tox = m0 - m1;
                for (int i = 0; i < 128 * 128; i++) T_bitten += wa->T[i];
            }
            cfl_destroy(wa);
        }
    }

    CflParams p_def = cfl_default_params(128, 32699u);
    bool ok_upkeep = (p_def.mu_fin > p_def.mu_eye && p_def.mu_fin < p_def.mu_shell && p_def.mu_toxin < p_def.mu_shell);
    bool ok_still = (v_fin_only < 0.002);
    bool ok_eye   = (d_ang_eye < 0.025);
    bool ok_fin   = (d_ang_fin_sym < 0.025 && d_ang_fin_asym > 0.10 &&
                     d_turn_fin > 1.15 * d_turn_base && dist_fin_straight > dist_base_straight + 0.05);
    bool ok_tox   = (T_rest < 1e-6 && T_bitten > 0.20 && prey_loss_tox < 0.78 * prey_loss_notox);
    bool ok_cons  = (max_rdE < 1e-6);
    int pass = (ok_upkeep && ok_still && ok_eye && ok_fin && ok_tox && ok_cons);
    printf("  v_fin=%.4f | eye_yaw=%.3f | fin(sym=%.3f asym=%+.3f cruise=%.2f>%.2f turn=%.2f>%.2f) | tox(rest=%.3f bite=%.2f loss=%.1f<%.1f) | dE=%.1e | %s\n",
           v_fin_only, d_ang_eye, d_ang_fin_sym, d_ang_fin_asym, dist_fin_straight, dist_base_straight,
           d_turn_fin, d_turn_base, T_rest, T_bitten, prey_loss_tox, prey_loss_notox, max_rdE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_1a_scale_lifecycle(void) {
    printf("\n[P2.8] v3.1a: Scale-Respecting Large-Creature Lifecycle (R<=15 Cohesion, Overstuffed Swimmer Cleavage, R>=8 Floor)\n");
    double max_rdE = 0.0;

    // 1. Genuine large-R (R=13.5, M=230 < M_cap=384) adult stays cohesive single body with zero premature fission
    int big_alive = 0, big_mit = 0;
    double big_rgyr_ratio = 99.0;
    {
        CflParams p = cfl_default_params(256, 32701u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = true;
        p.enable_senescence = false; p.enable_shocks = false; p.enable_mutation = false;
        p.T_mat = 50;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_swimmer();
        g.R = 13.5f;
        int sl = cfl_seed_adult(w, &g, 128.0f, 128.0f, 0.0f, 230.0f);
        cfl_reset_ledger(w);
        for (int s = 0; s < 120; s++) cfl_step(w);
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        big_alive = cfl_alive_count(w);
        big_mit = w->total_mitosis;
        // Measure radius of gyration of Core around core_com
        const CflOrg *o = &w->orgs[sl];
        double sm = 0.0, sr2 = 0.0;
        if (o->alive) {
            for (int y = 0; y < CFL_TILE_SIZE; y++) {
                for (int x = 0; x < CFL_TILE_SIZE; x++) {
                    float v = o->A[0][y * CFL_TILE_SIZE + x];
                    if (v > 1e-6f) {
                        float dx = (float)x - o->core_com_tx;
                        float dy = (float)y - o->core_com_ty;
                        if (dx > 0.5f * CFL_TILE_SIZE) dx -= CFL_TILE_SIZE;
                        if (dx < -0.5f * CFL_TILE_SIZE) dx += CFL_TILE_SIZE;
                        if (dy > 0.5f * CFL_TILE_SIZE) dy -= CFL_TILE_SIZE;
                        if (dy < -0.5f * CFL_TILE_SIZE) dy += CFL_TILE_SIZE;
                        sm += v;
                        sr2 += v * (dx * dx + dy * dy);
                    }
                }
            }
        }
        big_rgyr_ratio = (sm > 1e-6) ? (sqrt(sr2 / sm) / (double)g.R) : 99.0;
        cfl_destroy(w);
    }

    // 2. Overstuffed small-R (R=7.7) swimmer in rich food cleaves cleanly without ballooning
    int ov_mit = 0, ov_alive = 0;
    double ov_max_m = 0.0;
    {
        CflParams p = cfl_default_params(256, 32702u);
        p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = true;
        p.enable_senescence = false; p.enable_shocks = false; p.enable_mutation = false;
        p.T_mat = 50;
        CflWorld *w = cfl_create(&p);
        for (int i = 0; i < 256 * 256; i++) w->F0[i] = 0.35f;
        CflGenome g = cfl_founder_proto_swimmer();
        cfl_seed_adult(w, &g, 128.0f, 128.0f, 0.0f, 165.0f);
        cfl_reset_ledger(w);
        for (int s = 0; s < 1200; s++) {
            cfl_step(w);
            for (int i = 0; i < w->max_orgs; i++) {
                if (!w->orgs[i].alive) continue;
                double m = cfl_org_mass(&w->orgs[i]);
                if (m > ov_max_m) ov_max_m = m;
            }
            if (w->total_mitosis >= 2) break;
        }
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        ov_mit = w->total_mitosis;
        ov_alive = cfl_alive_count(w);
        cfl_destroy(w);
    }

    // 3. Anti-shrinking R>=8 floor differential test at R=7.0:
    //    Without floor: m_cap_R = 135*(7/8)^2 = 103.4 -> M=150 (> 1.35*103.4=139.5) would fire swim_m2 + extensile!
    //    With R>=8 floor: m_cap_R = 135.0 -> M=150 (< 1.25*135=168.75) has ZERO m=2/extensile effect (diff==0 vs mitosis-off),
    //    while M=195 (> 1.35*135=182.25) DOES activate swim_m2 + extensile cleavage (diff > 0.05 vs mitosis-off).
    double d_below = 99.0, d_above = 0.0;
    for (int pass_i = 0; pass_i < 2; pass_i++) {
        float m_seed = (pass_i == 0) ? 150.0f : 195.0f;
        CflParams p_on = cfl_default_params(128, 32703u);
        p_on.enable_food = false; p_on.enable_wisps = false; p_on.enable_biomes = false;
        p_on.enable_predation = false; p_on.enable_budding = false; p_on.enable_pde_mitosis = true;
        p_on.enable_senescence = false; p_on.enable_shocks = false; p_on.enable_mutation = false;
        p_on.T_mat = 5;
        CflParams p_off = p_on;
        p_off.enable_pde_mitosis = false;
        CflWorld *w_on = cfl_create(&p_on), *w_off = cfl_create(&p_off);
        CflGenome g = cfl_founder_proto_swimmer();
        g.R = 7.0f;
        int sl_on = cfl_seed_adult(w_on, &g, 64.0f, 64.0f, 0.0f, m_seed);
        int sl_off = cfl_seed_adult(w_off, &g, 64.0f, 64.0f, 0.0f, m_seed);
        for (int s = 0; s < 25; s++) { cfl_step(w_on); cfl_step(w_off); }
        double md = 0.0;
        for (int k = 0; k < CFL_TILE_SIZE * CFL_TILE_SIZE; k++) {
            double d = fabs((double)w_on->orgs[sl_on].A[0][k] - (double)w_off->orgs[sl_off].A[0][k]);
            if (d > md) md = d;
        }
        if (pass_i == 0) d_below = md; else d_above = md;
        cfl_destroy(w_on); cfl_destroy(w_off);
    }
    bool floor_ok = (d_below < 1e-6 && d_above > 0.02);

    bool ok_big   = (big_alive == 1 && big_mit == 0 && big_rgyr_ratio < 0.72);
    bool ok_cleav = (ov_mit >= 1 && ov_alive >= 2 && ov_max_m < 310.0);
    bool ok_cons  = (max_rdE < 1e-6);
    int pass = (ok_big && ok_cleav && floor_ok && ok_cons);
    printf("  bigR13.5(alive=%d mit=%d rgyr/R=%.2f) | overstuffR7.7(mit=%d alive=%d maxM=%.1f) | R7_floor(d150=%.1e d195=%.3f) | dE=%.1e | %s\n",
           big_alive, big_mit, big_rgyr_ratio, ov_mit, ov_alive, ov_max_m, d_below, d_above, max_rdE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_1b_tentacle(void) {
    printf("\n[P2.9] v3.1b: ORG_TENTACLE (0 Free Thrust, Deploy/Retract, Newton-3rd-Law Grapple, Shell/Tox Counters & Reef Anchor)\n");
    double max_rdE = 0.0;

    // 1. Zero free thrust on stationary Core + Tentacle under full deploy (+1) & retract (-1)
    double v_tent_only = 0.0;
    {
        CflParams p = cfl_default_params(128, 32801u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[6] = +1.0f;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_cell();
        cfl_add_organ(&g, ORG_TENTACLE, NULL);
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 64.0f, 64.0f, 0.0f, 75.0f);
        cfl_reset_ledger(w);
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
        get_channel_world_com(w, &w->orgs[sl], 0, &x0, &y0);
        for (int s = 0; s < 50; s++) cfl_step(w);
        w->p.forced_nn_out[6] = -1.0f;
        for (int s = 0; s < 50; s++) cfl_step(w);
        get_channel_world_com(w, &w->orgs[sl], 0, &x1, &y1);
        v_tent_only = (double)torus_dist(x0, y0, x1, y1, 128.0f) / 100.0;
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        cfl_destroy(w);
    }

    // 2. Deploy extends tentacle radius farther from Core than Retract
    double r_deploy = 0.0, r_retract = 0.0;
    for (int mode = 0; mode < 2; mode++) {
        CflParams p = cfl_default_params(128, 32802u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[6] = (mode == 0) ? +1.0f : -1.0f;
        CflWorld *w = cfl_create(&p);
        CflGenome g = cfl_founder_proto_cell();
        cfl_add_organ(&g, ORG_TENTACLE, NULL);
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 64.0f, 64.0f, 0.0f, 80.0f);
        for (int s = 0; s < 40; s++) cfl_step(w);
        const CflOrg *o = &w->orgs[sl];
        int tc = -1;
        for (int c = 1; c < o->genome.n_ch; c++) if (o->genome.organs[c].type == ORG_TENTACLE) tc = c;
        double sm = 0.0, sr = 0.0;
        if (tc >= 0) {
            for (int y = 0; y < CFL_TILE_SIZE; y++) {
                for (int x = 0; x < CFL_TILE_SIZE; x++) {
                    float v = o->A[tc][y * CFL_TILE_SIZE + x];
                    if (v > 1e-6f) {
                        float dx = (float)x - o->core_com_tx;
                        float dy = (float)y - o->core_com_ty;
                        if (dx > 0.5f * CFL_TILE_SIZE) dx -= CFL_TILE_SIZE;
                        if (dx < -0.5f * CFL_TILE_SIZE) dx += CFL_TILE_SIZE;
                        if (dy > 0.5f * CFL_TILE_SIZE) dy -= CFL_TILE_SIZE;
                        if (dy < -0.5f * CFL_TILE_SIZE) dy += CFL_TILE_SIZE;
                        sm += v;
                        sr += v * sqrt((double)(dx * dx + dy * dy));
                    }
                }
            }
        }
        if (mode == 0) r_deploy = (sm > 1e-6) ? (sr / sm) : 0.0;
        else           r_retract = (sm > 1e-6) ? (sr / sm) : 0.0;
        cfl_destroy(w);
    }

    // 3. Exact Newton's 3rd Law Grapple + Shell slip + Toxin sting recoil + Tactile sensor in[18]
    double mom_err = 99.0, g_plain = 0.0, g_shell = 0.0, g_tox = 0.0;
    double touch_val = 0.0;
    for (int mode = 0; mode < 3; mode++) {
        CflParams p = cfl_default_params(128, 32810u + (unsigned)mode);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = false;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false;
        p.force_ctrnn_override = true;
        p.forced_nn_out[6] = -1.0f; // Active reel-in!
        CflWorld *w = cfl_create(&p);
        CflGenome ga = cfl_founder_proto_cell();
        ga.kin_tag[0] = 0.10f; ga.kin_tag[1] = 0.10f;
        cfl_add_organ(&ga, ORG_TENTACLE, NULL);
        for (int c = 1; c < ga.n_ch; c++) {
            if (ga.organs[c].type == ORG_TENTACLE) { ga.organs[c].init_angle = 0.0f; ga.organs[c].init_radius = 0.65f; ga.organs[c].target_frac = 0.22f; }
        }
        cfl_sort_organs(&ga);

        CflGenome gb = cfl_founder_proto_cell();
        gb.kin_tag[0] = 0.90f; gb.kin_tag[1] = 0.90f;
        if (mode == 1) {
            cfl_add_organ(&gb, ORG_SHELL, NULL);
            for (int c = 1; c < gb.n_ch; c++) if (gb.organs[c].type == ORG_SHELL) gb.organs[c].target_frac = 0.45f;
        } else if (mode == 2) {
            cfl_add_organ(&gb, ORG_TOXIN, NULL);
            for (int c = 1; c < gb.n_ch; c++) if (gb.organs[c].type == ORG_TOXIN) gb.organs[c].target_frac = 0.30f;
        }
        cfl_sort_organs(&gb);

        int sa = cfl_seed_adult(w, &ga, 58.0f, 64.0f, 0.0f, 120.0f); // Heavy grappler (2x mass)
        int sb = cfl_seed_adult(w, &gb, 70.0f, 64.0f, 0.0f, 60.0f);  // Lighter target
        cfl_reset_ledger(w);
        cfl_step(w);
        double ma = cfl_org_mass(&w->orgs[sa]);
        double mb = cfl_org_mass(&w->orgs[sb]);
        double gax = w->orgs[sa].grapple_dx, gbx = w->orgs[sb].grapple_dx;
        if (mode == 0) {
            g_plain = fabs(gbx);
            touch_val = w->orgs[sa].tent_touch;
            // Exact momentum balance: M_a * gax + M_b * gbx == 0 (within tiny core-work mass delta)
            mom_err = fabs(ma * gax + mb * gbx) / (fabs(mb * gbx) + 1e-9);
        } else if (mode == 1) {
            g_shell = fabs(gbx);
        } else {
            g_tox = fabs(gbx);
        }
        for (int s = 0; s < 10; s++) cfl_step(w);
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        cfl_destroy(w);
    }

    // 4. Coral Reef Holdfast Anchoring damps strong gyre current drift on Core COM!
    double drift_free = 0.0, drift_anch = 0.0;
    for (int mode = 0; mode < 2; mode++) {
        CflParams p = cfl_default_params(128, 32820u);
        p.enable_food = false; p.enable_wisps = false; p.enable_biomes = true;
        p.enable_predation = false; p.enable_budding = false; p.enable_pde_mitosis = false;
        p.enable_senescence = false; p.enable_shocks = false; p.enable_reef = true;
        p.force_ctrnn_override = true;
        p.forced_nn_out[6] = (mode == 1) ? +1.0f : -1.0f; // mode 1 anchors, mode 0 tucks!
        CflWorld *w = cfl_create(&p);
        for (int i = 0; i < 128 * 128; i++) w->B[i] = 0.55f;
        CflGenome g = cfl_founder_proto_cell();
        cfl_add_organ(&g, ORG_TENTACLE, NULL);
        cfl_sort_organs(&g);
        int sl = cfl_seed_adult(w, &g, 63.0f, 126.0f, 0.0f, 75.0f); // peak gyre jet!
        cfl_reset_ledger(w);
        float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
        get_channel_world_com(w, &w->orgs[sl], 0, &x0, &y0);
        for (int s = 0; s < 60; s++) cfl_step(w);
        get_channel_world_com(w, &w->orgs[sl], 0, &x1, &y1);
        double d = (double)torus_dist(x0, y0, x1, y1, 128.0f);
        if (mode == 0) drift_free = d; else drift_anch = d;
        double rdE = cfl_ledger_rel_err(w);
        if (rdE > max_rdE) max_rdE = rdE;
        cfl_destroy(w);
    }

    bool ok_still   = (v_tent_only < 0.002);
    bool ok_ext     = (r_deploy > r_retract + 0.85);
    bool ok_grapple = (touch_val > 0.20 && g_plain > 0.02 && mom_err < 0.02 &&
                       g_shell < 0.85 * g_plain && g_tox < 0.85 * g_plain);
    bool ok_anchor  = (drift_free > 0.30 && drift_anch < 0.45 * drift_free);
    bool ok_cons    = (max_rdE < 1e-6);
    int pass = (ok_still && ok_ext && ok_grapple && ok_anchor && ok_cons);
    printf("  v_still=%.4f | r(dep=%.2f>ret=%.2f) | grap(t=%.2f plain=%.3f sh=%.3f tox=%.3f momErr=%.3f) | anch(%.2f<%.2f) | dE=%.1e | %s\n",
           v_tent_only, r_deploy, r_retract, touch_val, g_plain, g_shell, g_tox, mom_err,
           drift_anch, drift_free, max_rdE, pass ? "PASS" : "FAIL");
    return pass;
}

static int test_v3_p2_mode(void) {
    printf("\n=== COMBINATORIAL FLOW-LENIA v3.0/v3.1 VERIFICATION (`--mode test_v3_p2`) ===\n");
    int t1 = test_v3_p2_exploit_and_ganglion();
    int t2 = test_v3_p2_contact_venom();
    int t3 = test_v3_p2_ink_plume_and_kin();
    int t4 = test_v3_p2_aperiodic_shocks();
    int t5 = test_v3_p2_snapshot_and_ko();
    int t6 = test_v3_p2_hydro_sculpting();
    int t7 = test_v3_p3_fin_hydro_and_toxin_reflex();
    int t8 = test_v3_1a_scale_lifecycle();
    int t9 = test_v3_1b_tentacle();
    int tot = t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8 + t9;
    printf("\n=========================================================\n");
    printf("  v3.0/v3.1 SUMMARY: %d/9 PASSED\n", tot);
    printf("=========================================================\n");
    return (tot == 9) ? 0 : 1;
}

// =========================================================================
// Evolution Runner (`--mode evolve --seed N --steps T [--swimmer] [--threads K]`)
// =========================================================================
static int sample_pop_genomes(const CflWorld *w, CflGenome *out, int max_n) {
    int alive_idx[CFL_MAX_ORGS], na = 0;
    int first_pred_slot = -1;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        alive_idx[na++] = i;
        if (first_pred_slot < 0) {
            for (int c = 1; c < w->orgs[i].genome.n_ch; c++) {
                if (w->orgs[i].genome.organs[c].type == ORG_GLAND &&
                    w->orgs[i].genome.organs[c].gland_rx == RX_PRED) {
                    first_pred_slot = i;
                    break;
                }
            }
        }
    }
    if (na == 0) return 0;
    int n = (na < max_n) ? na : max_n;
    bool has_pred = false;
    for (int k = 0; k < n; k++) {
        int pick = alive_idx[(k * na) / n];
        out[k] = w->orgs[pick].genome;
        for (int c = 1; c < out[k].n_ch; c++) {
            if (out[k].organs[c].type == ORG_GLAND && out[k].organs[c].gland_rx == RX_PRED) has_pred = true;
        }
    }
    // Guarantee predator representation in common-garden KO_SHELL/KO_EYE assays when predators exist!
    if (!has_pred && first_pred_slot >= 0 && n > 0) {
        out[n - 1] = w->orgs[first_pred_slot].genome;
    }
    return n;
}

static CflGenome make_gland_swimmer(int rx, float target_frac, float kin0, float kin1) {
    CflGenome g = cfl_founder_proto_swimmer();
    cfl_add_organ(&g, ORG_GLAND, NULL);
    for (int c = 1; c < g.n_ch; c++) {
        if (g.organs[c].type == ORG_GLAND) {
            g.organs[c].target_frac = target_frac;
            g.organs[c].gland_rx = rx;
            if (rx == RX_PRED) {
                g.organs[c].init_angle = 0.0f;
                g.organs[c].init_radius = 0.50f;
            }
        }
    }
    g.kin_tag[0] = kin0; g.kin_tag[1] = kin1;
    cfl_sort_organs(&g);
    return g;
}

static void silky_eval_case(const char *tag, float dt, float s_reint, float rep_m, float th_m, bool sm_st, const char *out_dir) {
    CflParams p = cfl_default_params(256, 31337u);
    p.n_threads = 2;
    p.dt = dt; p.s_reint = s_reint;
    p.rep_scale_mult = rep_m; p.theta_A_mult = th_m;
    p.smooth_steric_field = sm_st;
    p.enable_mutation = false; p.enable_recomb = false; p.enable_budding = false;

    // 1) Solo 4-organ swimmer: measure velocity jitter, high-freq Laplacian roughness, and record tracked closeup
    CflWorld *ws = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) ws->F0[i] = 0.65f;
    CflGenome g4 = cfl_founder_4organ_test();
    int s0 = cfl_seed_adult(ws, &g4, 128.0f, 128.0f, 0.2f, 100.0f);
    double vx_prev = 0, vy_prev = 0, v_sum = 0, v2_sum = 0, lap_sum = 0;
    int cnt = 0;
    float px = ws->orgs[s0].com_wx, py = ws->orgs[s0].com_wy;
    for (int t = 1; t <= 220; t++) {
        cfl_step(ws);
        float nx = ws->orgs[s0].com_wx, ny = ws->orgs[s0].com_wy;
        float v = torus_dist(nx, ny, px, py, 256.0f);
        px = nx; py = ny;
        if (t >= 100) {
            v_sum += v; v2_sum += v * v;
            const int T = CFL_TILE_SIZE, maskT = T - 1;
            double l1_lap = 0, m_sum = 0;
            for (int y = 0; y < T; y++) {
                int ym = (y - 1) & maskT, yp = (y + 1) & maskT;
                for (int x = 0; x < T; x++) {
                    int xm = (x - 1) & maskT, xp = (x + 1) & maskT;
                    double mc = 0, ml = 0, mr = 0, mu = 0, md = 0;
                    for (int c = 0; c < ws->orgs[s0].genome.n_ch; c++) {
                        if (!ws->orgs[s0].organ_expressed[c]) continue;
                        const float *a = ws->orgs[s0].A[c];
                        mc += a[y*T+x]; ml += a[y*T+xm]; mr += a[y*T+xp]; mu += a[ym*T+x]; md += a[yp*T+x];
                    }
                    m_sum += mc;
                    if (mc > 0.05) l1_lap += fabs(4.0 * mc - (ml + mr + mu + md));
                }
            }
            lap_sum += (m_sum > 1e-6) ? (l1_lap / m_sum) : 0.0;
            cnt++;
            (void)vx_prev; (void)vy_prev;
        }
    }
    double v_mean = v_sum / cnt;
    double v_std = sqrt(fmax(0.0, v2_sum / cnt - v_mean * v_mean));
    double v_cv = (v_mean > 1e-8) ? (v_std / v_mean) : 0.0;
    double hf_rough = lap_sum / cnt;

    // Record 40-frame closeup of the solo swimmer
    if (out_dir) {
        char af[512], jf[512];
        snprintf(af, sizeof(af), "%s/silky_%s_cu.alife", out_dir, tag);
        snprintf(jf, sizeof(jf), "%s/silky_%s_cu.json", out_dir, tag);
        int tid = ws->orgs[s0].id;
        CflRecorder *rc = cfl_rec_open_closeup(af, jf, tag, 256, 64, 2, dt);
        if (rc) {
            for (int f = 0; f < 40; f++) {
                if (f > 0) { cfl_step(ws); cfl_step(ws); }
                cfl_rec_capture_closeup(rc, ws, &tid);
            }
            cfl_rec_close(rc);
        }
    }
    cfl_destroy(ws);

    // 2) Gate 3 v_bare check + Gate 4 dt/2 convergence check
    float spd_bare = 0.0f;
    {
        CflParams pg3 = p;
        pg3.enable_food = false; pg3.enable_wisps = false; pg3.enable_biomes = false;
        pg3.enable_reef = false; pg3.enable_predation = false; pg3.enable_budding = false;
        pg3.enable_senescence = false; pg3.enable_pde_mitosis = false;
        CflWorld *wg = cfl_create(&pg3);
        CflGenome gb = cfl_founder_proto_swimmer();
        int sg = cfl_seed_adult(wg, &gb, 128.0f, 128.0f, 0.0f, 95.0f);
        for (int t = 0; t < 100; t++) cfl_step(wg);
        float sx = wg->orgs[sg].com_wx, sy = wg->orgs[sg].com_wy;
        for (int t = 0; t < 300; t++) cfl_step(wg);
        spd_bare = torus_dist(wg->orgs[sg].com_wx, wg->orgs[sg].com_wy, sx, sy, 256.0f) / 200.0f;
        cfl_destroy(wg);
    }

    // 3) Colliding 4-org prey + pred cinema clip + interaction roughness check
    CflWorld *wc = cfl_create(&p);
    for (int i = 0; i < 256 * 256; i++) wc->F0[i] = 0.65f;
    CflGenome gp = make_gland_swimmer(RX_PRED, 0.25f, 0.85f, 0.85f);
    cfl_seed_adult(wc, &g4, 118.0f, 128.0f, 0.0f, 100.0f);
    cfl_seed_adult(wc, &gp, 142.0f, 128.0f, (float)M_PI, 105.0f);
    cfl_reset_ledger(wc);
    if (out_dir) {
        char af[512], jf[512];
        snprintf(af, sizeof(af), "%s/silky_%s_col.alife", out_dir, tag);
        snprintf(jf, sizeof(jf), "%s/silky_%s_col.json", out_dir, tag);
        int tid = 1;
        CflRecorder *rc = cfl_rec_open_closeup(af, jf, tag, 256, 64, 2, dt);
        if (rc) {
            for (int f = 0; f < 50; f++) {
                if (f > 0) { cfl_step(wc); cfl_step(wc); }
                cfl_rec_capture_closeup(rc, wc, &tid);
            }
            cfl_rec_close(rc);
        }
    }
    double rel_dE = cfl_ledger_rel_err(wc);
    cfl_destroy(wc);

    printf("  %-10s (dt=%.3f s=%.2f rep=%.2f th=%.2f sm=%d): v_px=%.4f (%.2f/T) | v_CV=%.4f | hf_lap=%.4f | g3_vbare=%.3f | rel|dE|=%.2e\n",
           tag, dt, s_reint, rep_m, th_m, sm_st ? 1 : 0, v_mean, v_mean / dt, v_cv, hf_rough, spd_bare, rel_dE);
    fflush(stdout);
}

static int silky_ab_mode(const char *out_dir) {
    printf("\n=== PHASE 1B SILKY SMOOTH HD A/B COMPARISON ===\n");
    silky_eval_case("v26_base", 0.250f, 0.55f, 1.00f, 1.00f, false, out_dir);
    silky_eval_case("silky_A",  0.140f, 0.95f, 0.55f, 0.90f, false, out_dir);
    silky_eval_case("silky_B",  0.140f, 0.95f, 0.55f, 0.90f, true,  out_dir);
    silky_eval_case("silky_C",  0.150f, 1.05f, 0.60f, 0.90f, false, out_dir);
    silky_eval_case("silky_D",  0.150f, 1.05f, 0.60f, 0.90f, true,  out_dir);
    silky_eval_case("silky_E",  0.125f, 1.10f, 0.55f, 0.90f, true,  out_dir);
    silky_eval_case("silky_F",  0.150f, 0.90f, 0.65f, 0.90f, false, out_dir);
    silky_eval_case("silky_G",  0.150f, 0.90f, 0.65f, 0.90f, true,  out_dir);
    return 0;
}

static int probe_pred_mode(int n_threads) {
    printf("\n=== EXP 19 PREDATION & PROTEOME PROBE (`--mode probe_pred`) ===\n");
    CflParams p = cfl_default_params(256, 25001u);
    p.n_threads = n_threads;

    CflGenome g_c2 = cfl_founder_proto_swimmer();
    g_c2.kin_tag[0] = 0.2f; g_c2.kin_tag[1] = 0.2f;
    CflGenome g_01 = make_gland_swimmer(RX_F0_TO_F1, 0.20f, 0.2f, 0.2f);
    CflGenome g_0d = make_gland_swimmer(RX_F0_TO_FDET, 0.20f, 0.2f, 0.2f);
    CflGenome g_1d = make_gland_swimmer(RX_F1_TO_FDET, 0.20f, 0.2f, 0.2f);
    CflGenome g_pr = make_gland_swimmer(RX_PRED, 0.25f, 0.85f, 0.85f);

    CflGenome g_01_sh = g_01;
    cfl_add_organ(&g_01_sh, ORG_SHELL, NULL);
    for (int c = 1; c < g_01_sh.n_ch; c++) {
        if (g_01_sh.organs[c].type == ORG_SHELL) g_01_sh.organs[c].target_frac = 0.22f;
    }
    cfl_sort_organs(&g_01_sh);

    CflGenome g_omni = g_01;
    cfl_add_organ(&g_omni, ORG_GLAND, NULL);
    for (int c = g_omni.n_ch - 1; c >= 1; c--) {
        if (g_omni.organs[c].type == ORG_GLAND) {
            g_omni.organs[c].gland_rx = RX_PRED;
            g_omni.organs[c].target_frac = 0.22f;
            g_omni.organs[c].init_angle = 0.0f;
            g_omni.organs[c].init_radius = 0.50f;
            break;
        }
    }
    g_omni.kin_tag[0] = 0.52f; g_omni.kin_tag[1] = 0.52f;
    cfl_sort_organs(&g_omni);

    double k_01_0d = 0, k_01_c2 = 0, k_1d_01 = 0, k_pr_01 = 0, k_pr_sh = 0, k_om_pr = 0, k_om_01 = 0;
    double s_01_0d = run_competition_mean_ex(&p, &g_01, 1, 8, &g_0d,    1, 8, 2000, 2, 25101u, &k_01_0d);
    printf("  01 vs 0d       : s=%+7.3f  (req > +1.50) | kills=%.1f\n", s_01_0d, k_01_0d); fflush(stdout);
    double s_01_c2 = run_competition_mean_ex(&p, &g_01, 1, 8, &g_c2,    1, 8, 2000, 2, 25201u, &k_01_c2);
    printf("  01 vs C2       : s=%+7.3f  (req > +2.00) | kills=%.1f\n", s_01_c2, k_01_c2); fflush(stdout);
    double s_1d_01 = run_competition_mean_ex(&p, &g_1d, 1, 8, &g_01,    1, 8, 2000, 2, 25301u, &k_1d_01);
    printf("  1d vs 01       : s=%+7.3f  (cross-feeder) | kills=%.1f\n", s_1d_01, k_1d_01); fflush(stdout);
    double s_pr_01 = run_competition_mean_ex(&p, &g_pr, 1, 8, &g_01,    1, 8, 2000, 2, 25401u, &k_pr_01);
    printf("  Pr vs 01       : s=%+7.3f  (req > +0.50) | kills=%.1f\n", s_pr_01, k_pr_01); fflush(stdout);
    double s_pr_sh = run_competition_mean_ex(&p, &g_pr, 1, 8, &g_01_sh, 1, 8, 2000, 2, 25501u, &k_pr_sh);
    printf("  Pr vs 01+Shell : s=%+7.3f  (req < Prvs01)| kills=%.1f\n", s_pr_sh, k_pr_sh); fflush(stdout);
    double s_om_pr = run_competition_mean_ex(&p, &g_omni, 1, 8, &g_pr,  1, 8, 2000, 2, 25601u, &k_om_pr);
    printf("  01+Pr vs Pr    : s=%+7.3f  (omnivore tax)| kills=%.1f\n", s_om_pr, k_om_pr); fflush(stdout);
    double s_om_01 = run_competition_mean_ex(&p, &g_omni, 1, 8, &g_01,  1, 8, 2000, 2, 25701u, &k_om_01);
    printf("  01+Pr vs 01    : s=%+7.3f  (omnivore tax)| kills=%.1f\n", s_om_01, k_om_01); fflush(stdout);

    int pass = (s_01_0d > 1.5 && s_01_c2 > 2.0 && s_pr_01 > 0.5 && s_pr_sh < s_pr_01 && k_pr_sh < k_pr_01);
    printf("  PROBE_PRED SUMMARY: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

static void recover_alife_in_dir(const char *dir) {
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
                printf("  [RECOVER] Recovered unfinalized %s -> %d frames\n", full, nf);
                fflush(stdout);
            }
        }
    }
    closedir(dp);
}

static void run_evolve(int N, int steps, int target_steps, unsigned int seed, int n_threads, int max_orgs_arg,
                       bool use_metal, bool hd2x, bool swimmer_start, bool skip_ko,
                       bool enable_budding, bool enable_mitosis, int mitosis_mode,
                       bool enable_toxin, bool enable_shocks, bool enable_hydro, bool enable_fin,
                       const char *load_in, const char *save_out, const char *ckpt_prefix,
                       const char *ckpt_dir, const char *resume_dir, int ckpt_interval_sec,
                       const char *alife_out, const char *json_out, int rec_frames, int rec_stride,
                       const char *tl_prefix, int tl_stride, int tl_res, int tl_burst, int tl_every,
                       const char *cinema_prefix, int cinema_stride, int cinema_frames, int cinema_every,
                       const char *closeup_prefix, int closeup_stride, int closeup_frames, int closeup_every,
                       int closeup_res, int org_id) {
    const char *done_dir = (ckpt_dir && cfl_ckpt_is_done(ckpt_dir)) ? ckpt_dir :
                           (resume_dir && cfl_ckpt_is_done(resume_dir)) ? resume_dir : NULL;
    if (done_dir) {
        printf("  [CKPT] DONE marker already present in %s; exiting cleanly.\n", done_dir);
        fflush(stdout);
        return;
    }
    if (ckpt_dir || resume_dir) {
        cfl_ckpt_install_signals();
    }
    if (resume_dir) {
        recover_alife_in_dir(resume_dir);
    }
    if (tl_prefix && resume_dir) {
        char tl_dir[512];
        const char *slash = strrchr(tl_prefix, '/');
        if (slash && slash != tl_prefix) {
            size_t dlen = (size_t)(slash - tl_prefix);
            if (dlen >= sizeof(tl_dir)) dlen = sizeof(tl_dir) - 1;
            memcpy(tl_dir, tl_prefix, dlen);
            tl_dir[dlen] = '\0';
            if (strcmp(tl_dir, resume_dir) != 0) recover_alife_in_dir(tl_dir);
        }
    }

    CflParams p = cfl_default_params(N, seed);
    p.n_threads = n_threads;
    if (max_orgs_arg > 0) p.max_orgs = max_orgs_arg;
    else if (N >= 512 && !hd2x && CFL_MAX_ORGS >= 512) p.max_orgs = 512;
    if (p.max_orgs > CFL_MAX_ORGS) p.max_orgs = CFL_MAX_ORGS;
    p.enable_mutation = true;
    p.enable_recomb = true;
    p.enable_budding = enable_budding;
    p.enable_pde_mitosis = enable_mitosis;
    p.pde_mitosis_mode = mitosis_mode;
    p.enable_toxin = enable_toxin;
    p.enable_shocks = enable_shocks;
    p.enable_hydro_shape = enable_hydro;
    p.enable_fin = enable_fin;
    if (hd2x) {
        if (CFL_TILE_SIZE < 128) {
            fprintf(stderr, "ERROR: --hd2x requires binary built with -DCFL_TILE_SIZE=128 -DCFL_TILE_LOG2=7!\n");
            return;
        }
        cfl_apply_hd_scale(&p, 2.0f);
    }

    CflGenome g0 = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_proto_cell();
    CflWorld *w = NULL;
    if (resume_dir) {
        char used_ckpt[512];
        w = cfl_ckpt_load_best(resume_dir, used_ckpt, sizeof(used_ckpt));
        if (w) {
            w->p.n_threads = n_threads;
            w->p.enable_mutation = true;
            w->p.enable_recomb = true;
            p = w->p;
            N = w->p.N;
            printf("\n=== EXP 19 COMBINATORIAL FLOW-LENIA CKPT RESUME (%dx%d, from t=%d, ckpt=%s, threads=%d) ===\n",
                   N, N, w->step_count, used_ckpt, n_threads);
        }
    }
    if (!w && load_in) {
        w = cfl_load(load_in);
        if (!w) {
            fprintf(stderr, "ERROR: failed to load snapshot %s\n", load_in);
            return;
        }
        w->p.n_threads = n_threads;
        w->p.enable_mutation = true;
        w->p.enable_recomb = true;
        p = w->p;
        N = w->p.N;
        printf("\n=== EXP 19 COMBINATORIAL FLOW-LENIA RESUME (%dx%d, +%d steps from t=%d, load=%s, threads=%d) ===\n",
               N, N, steps, w->step_count, load_in, n_threads);
    } else if (!w) {
        printf("\n=== EXP 19 COMBINATORIAL FLOW-LENIA v2.6 EVOLUTION (%dx%d, %d steps, seed=%u, threads=%d, max_orgs=%d, T=%d, hd=%.0fx, founder=%s) ===\n",
               N, N, steps, seed, n_threads, p.max_orgs, CFL_TILE_SIZE, p.hd_scale,
               swimmer_start ? "PROTO_SWIMMER(C=2)" : "PROTO_CELL(C=1)");
        w = cfl_create(&p);

        // Seed founders directly on active wisp orbit rings (scale count for 512x512 1x oceans!)
        float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
        int n_init = (N >= 512 && hs < 1.5f) ? 32 : 12;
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
    }

    int effective_target = (target_steps > 0) ? target_steps : (w->step_count + steps);
    int run_steps = effective_target - w->step_count;
    if (run_steps <= 0) {
        if (ckpt_dir) {
            CflDualCkpt dc;
            cfl_ckpt_dual_init(&dc, ckpt_dir);
            char saved_ckpt[512];
            if (cfl_ckpt_dual_save(&dc, w, saved_ckpt, sizeof(saved_ckpt))) {
                cfl_ckpt_write_done(ckpt_dir, w->step_count);
            }
        }
        cfl_destroy(w);
        return;
    }

    CflDualCkpt dc;
    if (ckpt_dir) cfl_ckpt_dual_init(&dc, ckpt_dir);

    void *mctx = maybe_create_metal(w, use_metal);

    // Optional streaming evolutionary timelapse recorder!
    CflRecorder *tl_rec = NULL;
    char tl_alife[512], tl_json[512];
    if (tl_prefix) {
        snprintf(tl_alife, sizeof(tl_alife), "%s.alife", tl_prefix);
        snprintf(tl_json,  sizeof(tl_json),  "%s.json",  tl_prefix);
        int eff_stride = (tl_burst > 0) ? 3 : tl_stride;
        tl_rec = cfl_rec_open(tl_alife, tl_json, "CFL-v1.3-Timelapse", N, tl_res, eff_stride, w->p.dt);
        if (tl_rec) {
            cfl_rec_capture(tl_rec, w);
            printf("  [TIMELAPSE] Streaming %dx%d -> %s (mode=%s)\n",
                   tl_res, tl_res, tl_alife, tl_burst > 0 ? "epoch-burst" : "continuous");
            fflush(stdout);
        }
    }

    // Optional native-res cinema burst & 64x64 tracked closeup recorders!
    CflRecorder *cin_rec = NULL;
    char cin_alife[512], cin_json[512];
    int cin_rem = 0;
    int cin_end_start = (cinema_every <= 0) ? (steps - (cinema_frames / 3) * cinema_stride) : (steps - cinema_frames * cinema_stride + 1);
    if (cin_end_start < 1) cin_end_start = 1;
    bool cin_end_done = false;
    if (cinema_prefix && cinema_every <= 0) {
        snprintf(cin_alife, sizeof(cin_alife), "%s.alife", cinema_prefix);
        snprintf(cin_json,  sizeof(cin_json),  "%s.json",  cinema_prefix);
        cin_rec = cfl_rec_open(cin_alife, cin_json, "CFL-v2.5-Cinema", N, N, cinema_stride, w->p.dt);
    }

    CflRecorder *cu_rec = NULL;
    char cu_alife[512], cu_json[512];
    int cu_rem = 0, cu_target_id = org_id;
    int cu_end_start = (closeup_every <= 0) ? (steps - (closeup_frames / 3) * closeup_stride) : (steps - closeup_frames * closeup_stride + 1);
    if (cu_end_start < 1) cu_end_start = 1;
    bool cu_end_done = false;
    if (closeup_prefix && closeup_every <= 0) {
        snprintf(cu_alife, sizeof(cu_alife), "%s.alife", closeup_prefix);
        snprintf(cu_json,  sizeof(cu_json),  "%s.json",  closeup_prefix);
        cu_rec = cfl_rec_open_closeup(cu_alife, cu_json, "CFL-v2.6-Closeup", N, closeup_res, closeup_stride, w->p.dt);
    }

    CflGenome snap_q1[24], snap_mid[24], snap_q3[24], snap_end[24];
    int n_snap_q1 = 0, n_snap_mid = 0, n_snap_q3 = 0, n_snap_end = 0;

    double t0 = now_sec();
    double last_ckpt_t = t0;
    int log_every = (run_steps >= 50000) ? 5000 : ((run_steps >= 10000) ? 2000 : 500);
    int ckpt_every = (run_steps >= 200000) ? 50000 : 25000;
    int burst_rem = (tl_burst > 0) ? (tl_burst - 1) : 0;
    bool preempted = false;
    int steps_done = 0;
    for (int t = 1; t <= run_steps; t++) {
        if ((ckpt_dir || resume_dir) && (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending())) {
            preempted = true;
            break;
        }
        step_world_ex(w, mctx);
        steps_done = t;
        if (tl_rec) {
            if (tl_burst > 0) {
                if (tl_every > 0 && (t % tl_every == 0)) burst_rem = tl_burst;
                if (burst_rem > 0 && (t % 3 == 0)) {
                    cfl_rec_capture(tl_rec, w);
                    burst_rem--;
                }
            } else if (tl_stride > 0 && (t % tl_stride == 0 || t == run_steps)) {
                cfl_rec_capture(tl_rec, w);
            }
        }
        if (cinema_prefix) {
            if (cinema_every > 0) {
                bool start_burst = (t == 1) || ((t % cinema_every) == 0 && t < cin_end_start) || (!cin_end_done && t == cin_end_start);
                if (start_burst && !cin_rec) {
                    if (t >= cin_end_start) cin_end_done = true;
                    snprintf(cin_alife, sizeof(cin_alife), "%s_t%d.alife", cinema_prefix, w->step_count);
                    snprintf(cin_json,  sizeof(cin_json),  "%s_t%d.json",  cinema_prefix, w->step_count);
                    cin_rec = cfl_rec_open(cin_alife, cin_json, "CFL-v2.5-Cinema", N, N, cinema_stride, w->p.dt);
                    cin_rem = cinema_frames;
                }
                if (cin_rec && cin_rem > 0 && (t == 1 || (t % cinema_stride) == 0 || t == run_steps)) {
                    cfl_rec_capture(cin_rec, w);
                    cin_rem--;
                    if (cin_rem == 0 || t == run_steps) {
                        int nf = cfl_rec_close(cin_rec);
                        printf("  [CINEMA] Saved %d-frame native %dx%d burst -> %s\n", nf, N, N, cin_alife);
                        fflush(stdout);
                        cin_rec = NULL;
                    }
                }
            } else if (cin_rec) {
                int seg = cinema_frames / 3;
                if (t == 1 || t == run_steps / 2 || t == cin_end_start) cin_rem = seg > 0 ? seg : cinema_frames;
                if (cin_rem > 0 && (t == 1 || (t % cinema_stride) == 0 || t == run_steps)) {
                    cfl_rec_capture(cin_rec, w);
                    cin_rem--;
                }
            }
        }
        if (closeup_prefix) {
            if (closeup_every > 0) {
                bool start_burst = (t == 1) || ((t % closeup_every) == 0 && t < cu_end_start) || (!cu_end_done && t == cu_end_start);
                if (start_burst && !cu_rec) {
                    if (t >= cu_end_start) cu_end_done = true;
                    snprintf(cu_alife, sizeof(cu_alife), "%s_t%d.alife", closeup_prefix, w->step_count);
                    snprintf(cu_json,  sizeof(cu_json),  "%s_t%d.json",  closeup_prefix, w->step_count);
                    cu_rec = cfl_rec_open_closeup(cu_alife, cu_json, "CFL-v2.6-Closeup", N, closeup_res, closeup_stride, w->p.dt);
                    cu_rem = closeup_frames;
                }
                if (cu_rec && cu_rem > 0 && (t == 1 || (t % closeup_stride) == 0 || t == run_steps)) {
                    cfl_rec_capture_closeup(cu_rec, w, &cu_target_id);
                    cu_rem--;
                    if (cu_rem == 0 || t == run_steps) {
                        int nf = cfl_rec_close(cu_rec);
                        printf("  [CLOSEUP] Saved %d-frame %dx%d tracked burst -> %s\n", nf, closeup_res, closeup_res, cu_alife);
                        fflush(stdout);
                        cu_rec = NULL;
                    }
                }
            } else if (cu_rec) {
                int seg = closeup_frames / 3;
                if (t == 1 || t == run_steps / 2 || t == cu_end_start) cu_rem = seg > 0 ? seg : closeup_frames;
                if (cu_rem > 0 && (t == 1 || (t % closeup_stride) == 0 || t == run_steps)) {
                    cfl_rec_capture_closeup(cu_rec, w, &cu_target_id);
                    cu_rem--;
                }
            }
        }
        if (t == run_steps / 4) n_snap_q1  = sample_pop_genomes(w, snap_q1,  24);
        if (t == run_steps / 2) n_snap_mid = sample_pop_genomes(w, snap_mid, 24);
        if (t == (3 * run_steps) / 4) n_snap_q3 = sample_pop_genomes(w, snap_q3, 24);
        if (ckpt_prefix && (w->step_count % ckpt_every == 0)) {
            char cpath[512];
            snprintf(cpath, sizeof(cpath), "%s_t%d.cfl", ckpt_prefix, w->step_count);
            if (cfl_save(w, cpath)) {
                printf("  [CKPT] Saved snapshot -> %s\n", cpath);
                fflush(stdout);
            }
        }
        if (ckpt_dir && ckpt_interval_sec > 0 && (now_sec() - last_ckpt_t) >= (double)ckpt_interval_sec) {
            char saved_ckpt[512];
            if (cfl_ckpt_dual_save(&dc, w, saved_ckpt, sizeof(saved_ckpt))) {
                printf("  [CKPT] Periodic verified dual save -> %s (t=%d)\n", saved_ckpt, w->step_count);
                fflush(stdout);
            }
            last_ckpt_t = now_sec();
        }
        if (t % log_every == 0 || t == run_steps) {
            int na = 0, maxG = 0, maxC = 0, n_prop = 0, n_sh = 0, n_eye = 0, n_gl = 0, n_brn = 0;
            int rx_cnt[CFL_N_GLAND_RX] = {0, 0, 0, 0, 0, 0};
            double m_sum = 0, c_sum = 0, h_sum = 0, v_sum = 0;
            for (int i = 0; i < w->max_orgs; i++) {
                const CflOrg *o = &w->orgs[i];
                if (!o->alive) continue;
                na++;
                if (o->generation > maxG) maxG = o->generation;
                if (o->genome.n_ch > maxC) maxC = o->genome.n_ch;
                m_sum += cfl_org_mass(o);
                c_sum += (double)o->genome.n_ch;
                h_sum += (double)o->genome.brain.n_hidden;
                v_sum += (double)o->last_speed;
                bool hp = false, hs = false, he = false, hg = false;
                bool has_rx[CFL_N_GLAND_RX] = {false};
                for (int c = 1; c < o->genome.n_ch; c++) {
                    if (o->genome.organs[c].type == ORG_PROPULSOR) hp = true;
                    if (o->genome.organs[c].type == ORG_SHELL)     hs = true;
                    if (o->genome.organs[c].type == ORG_EYESPOT)   he = true;
                    if (o->genome.organs[c].type == ORG_GLAND) {
                        hg = true;
                        int rx = o->genome.organs[c].gland_rx;
                        if (rx >= 0 && rx < CFL_N_GLAND_RX) has_rx[rx] = true;
                    }
                }
                if (hp) n_prop++;
                if (hs) n_sh++;
                if (he) n_eye++;
                if (hg) n_gl++;
                for (int r = 0; r < CFL_N_GLAND_RX; r++) if (has_rx[r]) rx_cnt[r]++;
                if (o->genome.brain.n_hidden > CFL_BASE_H) n_brn++;
            }
            int wtot = N * N, rf_px = 0, mat_px = 0;
            double f0_s = 0, f1_s = 0, fd_s = 0;
            for (int i = 0; i < wtot; i++) {
                f0_s += w->F0[i]; f1_s += w->F1[i]; fd_s += w->Fdet[i];
                if (w->B[i] >= 0.05f) mat_px++;
                if (w->B[i] >= 0.35f) rf_px++;
            }
            double inv = na > 0 ? 1.0 / na : 0.0;
            printf("  t=%6d | N=%3d M=%6.0f B=%5d(rec=%4d K=%4d) G=%3d | C=%.2f(mx%d) H=%.2f v=%.3f | P=%2.0f%% S=%2.0f%% E=%2.0f%% Gl=%2.0f%%(01:%d 1d:%d 0d:%d dH:%d Pr:%d Rf:%d) Brn+=%2.0f%% | Mat=%.1f%% Rf=%.1f%% | F0/1/d=%.2f/%.2f/%.2f | rel|dE|=%.1e\n",
                   w->step_count, na, m_sum, w->total_births, w->total_recomb, w->total_kills, maxG,
                   c_sum * inv, maxC, h_sum * inv, v_sum * inv,
                   100.0 * n_prop * inv, 100.0 * n_sh * inv, 100.0 * n_eye * inv, 100.0 * n_gl * inv,
                   rx_cnt[0], rx_cnt[1], rx_cnt[2], rx_cnt[3], rx_cnt[4], rx_cnt[5],
                   100.0 * n_brn * inv,
                   100.0 * mat_px / wtot, 100.0 * rf_px / wtot,
                   f0_s / wtot, f1_s / wtot, fd_s / wtot, cfl_ledger_rel_err(w));
            fflush(stdout);
        }
        if ((ckpt_dir || resume_dir) && (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending())) {
            preempted = true;
            break;
        }
    }
    double elapsed = now_sec() - t0;
    printf("  Done in %.1fs (%.2f ms/step) | births=%d (mit=%d) recomb=%d kills=%d starve=%d tiny=%d senesce=%d ovf=%d\n",
           elapsed, steps_done > 0 ? (1000.0 * elapsed / (double)steps_done) : 0.0,
           w->total_births, w->total_mitosis, w->total_recomb, w->total_kills, w->total_deaths_starve,
           w->total_deaths_tiny, w->total_deaths_senesce, w->slot_overflows);
    fflush(stdout);

    if (tl_rec) {
        int nf = cfl_rec_close(tl_rec);
        printf("  Saved %d-frame evolutionary timelapse -> %s (+ %s)\n", nf, tl_alife, tl_json);
        fflush(stdout);
    }
    if (cin_rec) {
        int nf = cfl_rec_close(cin_rec);
        printf("  Saved %d-frame native %dx%d cinema burst -> %s (+ %s)\n", nf, N, N, cin_alife, cin_json);
        fflush(stdout);
    }
    if (cu_rec) {
        int nf = cfl_rec_close(cu_rec);
        printf("  Saved %d-frame %dx%d tracked closeup -> %s (+ %s)\n", nf, closeup_res, closeup_res, cu_alife, cu_json);
        fflush(stdout);
    }
    maybe_destroy_metal(mctx);
    mctx = NULL;

    if (preempted) {
        if (ckpt_dir) {
            char saved_ckpt[512];
            if (cfl_ckpt_dual_save(&dc, w, saved_ckpt, sizeof(saved_ckpt))) {
                printf("  [CKPT] Preempted on signal -> saved verified checkpoint %s (t=%d, no DONE)\n",
                       saved_ckpt, w->step_count);
                fflush(stdout);
            }
        } else if (save_out) {
            cfl_save(w, save_out);
        }
        cfl_ckpt_clear_signals();
        cfl_destroy(w);
        return;
    }

    if (ckpt_dir) {
        char saved_ckpt[512];
        if (cfl_ckpt_dual_save(&dc, w, saved_ckpt, sizeof(saved_ckpt))) {
            printf("  [CKPT] Final verified dual save -> %s (t=%d)\n", saved_ckpt, w->step_count);
            fflush(stdout);
            if (w->step_count >= effective_target) {
                cfl_ckpt_write_done(ckpt_dir, w->step_count);
                printf("  [CKPT] Reached target_steps=%d -> wrote DONE marker\n", effective_target);
                fflush(stdout);
            }
        }
    }

    // Sample final genomes, save exact snapshot, and record final replay BEFORE knockouts!
    n_snap_end = sample_pop_genomes(w, snap_end, 24);
    if (save_out) {
        if (cfl_save(w, save_out)) {
            printf("  Saved bit-exact snapshot -> %s\n", save_out);
            fflush(stdout);
        }
    }
    if (alife_out && json_out) {
        if (cfl_record_alife(w, alife_out, json_out, "CFL-v2.5-Evo", rec_frames, rec_stride)) {
            printf("  Saved %d-frame .alife replay -> %s (+ %s)\n", rec_frames, alife_out, json_out);
            fflush(stdout);
        }
    }

    // Automated Time-Shift + Causal Knockouts on final population!
    if (!skip_ko && n_snap_end >= 4 && !(ckpt_dir && w->step_count < 200)) {
        bool prev_m = g_comp_metal;
        g_comp_metal = use_metal;
        CflGenome ko_buf[24];
        // Common-garden 256^2 arena for standardized knockouts (even when evolved on 512^2!)
        CflParams kp = cfl_default_params(256, seed + 9000u);
        kp.n_threads = n_threads;
        int n_seed = (n_snap_end >= 16) ? n_snap_end : 16;
        printf("\n  --- Automated Time-Shift & Causal Knockouts (common-garden 256^2, %d vs %d, mut=0, 2 reps x 2000 st) ---\n", n_seed, n_seed);
        fflush(stdout);
        double s_self = run_competition_mean(&kp, snap_end, n_snap_end, n_seed, snap_end, n_snap_end, n_seed, 2000, 2, seed + 9001u);
        double s_end0 = run_competition_mean(&kp, snap_end, n_snap_end, n_seed, &g0, 1, n_seed, 2000, 2, seed + 9101u);
        double s_endm = (n_snap_mid >= 4) ? run_competition_mean(&kp, snap_end, n_snap_end, n_seed, snap_mid, n_snap_mid, n_seed, 2000, 2, seed + 9201u) : 0.0;
        double s_q1_0  = (n_snap_q1  >= 4) ? run_competition_mean(&kp, snap_q1,  n_snap_q1,  n_seed, &g0,      1,          n_seed, 2000, 2, seed + 9211u) : 0.0;
        double s_q2_q1 = (n_snap_mid >= 4 && n_snap_q1  >= 4) ? run_competition_mean(&kp, snap_mid, n_snap_mid, n_seed, snap_q1,  n_snap_q1,  n_seed, 2000, 2, seed + 9221u) : 0.0;
        double s_q3_q2 = (n_snap_q3  >= 4 && n_snap_mid >= 4) ? run_competition_mean(&kp, snap_q3,  n_snap_q3,  n_seed, snap_mid, n_snap_mid, n_seed, 2000, 2, seed + 9231u) : 0.0;
        double s_q4_q3 = (n_snap_q3  >= 4) ? run_competition_mean(&kp, snap_end, n_snap_end, n_seed, snap_q3,  n_snap_q3,  n_seed, 2000, 2, seed + 9241u) : 0.0;
        printf("    SELF=%+.3f | end_vs_0=%+.3f | end_vs_mid=%+.3f\n", s_self, s_end0, s_endm);
        printf("    STALL-TRACKER: Q1_vs_0=%+.3f | Q2_vs_Q1=%+.3f | Q3_vs_Q2=%+.3f | End_vs_Q3=%+.3f\n",
               s_q1_0, s_q2_q1, s_q3_q2, s_q4_q3);
        fflush(stdout);

        const char *ko_names[14] = {"CTRNN", "REC", "EYE", "SHELL", "PROP", "BIO", "PRED", "SM_CH", "H2_FN", "H2_NT", "GANG", "TOXIN", "FIN", "TENT"};
        const CflKnockout kos[14] = {KO_CTRNN, KO_REC, KO_EYE, KO_SHELL, KO_PROP, KO_BIO, KO_PRED, KO_SMALL_CH, KO_H2_FUNC, KO_H2_NET, KO_GANGLION, KO_TOXIN, KO_FIN, KO_TENTACLE};
        for (int k = 0; k < 14; k++) {
            for (int i = 0; i < n_snap_end; i++) ko_buf[i] = apply_knockout(snap_end[i], kos[k]);
            double s_ko = run_competition_mean(&kp, snap_end, n_snap_end, n_seed, ko_buf, n_snap_end, n_seed, 2000, 2, seed + 9301u + (unsigned)k * 37u);
            printf("    KO_%-5s: s=%+.3f\n", ko_names[k], s_ko);
            fflush(stdout);
        }
        g_comp_metal = prev_m;
    }
    cfl_destroy(w);
}

int main(int argc, char **argv) {
    const char *mode = "tests";
    unsigned int seed = 19001u;
    int steps = 10000;
    int target_steps = 0;
    int n_threads = 2;
    int max_orgs_arg = 0;
    int N = 256;
    bool use_metal = false;
    bool hd2x = false;
    bool swimmer_start = false;
    bool skip_ko = false;
    bool enable_budding = false;   // v2.2: Pure PDE Mitosis is default! Pass --budding to re-enable egg budding.
    bool enable_mitosis = true;
    int  mitosis_mode = 0;
    bool enable_toxin = true;
    bool enable_shocks = true;
    bool enable_hydro = true;
    bool enable_fin = true;
    const char *alife_out = NULL;
    const char *json_out = NULL;
    const char *save_out = NULL;
    const char *load_in = NULL;
    const char *ckpt_prefix = NULL;
    const char *ckpt_dir = NULL;
    const char *resume_dir = NULL;
    int ckpt_interval_sec = 180;
    const char *out_prefix = NULL;
    const char *tl_prefix = NULL;
    int tl_stride = 125;
    int tl_res = 128;
    int tl_burst = 0;
    int tl_every = 5000;
    const char *cinema_prefix = NULL;
    int cinema_stride = 3;
    int cinema_frames = 120;
    int cinema_every = 0;
    const char *closeup_prefix = NULL;
    int closeup_stride = 3;
    int closeup_frames = 150;
    int closeup_every = 0;
    int closeup_res = 64;
    bool replay_closeup = false;
    bool replay_quad = false;
    int org_id = 0;
    int rec_frames = 200;
    int rec_stride = 3;
    int rec_res = 256;
    const char *stitch_files[64];
    int n_stitch = 0;
    char alife_buf[512], json_buf[512], save_buf[512];

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--target-steps") && i + 1 < argc) target_steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-orgs") && i + 1 < argc) max_orgs_arg = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--metal")) use_metal = true;
        else if (!strcmp(argv[i], "--hd2x")) hd2x = true;
        else if (!strcmp(argv[i], "--swimmer")) swimmer_start = true;
        else if (!strcmp(argv[i], "--skip-ko")) skip_ko = true;
        else if (!strcmp(argv[i], "--budding")) enable_budding = true;
        else if (!strcmp(argv[i], "--no-mitosis")) { enable_mitosis = false; enable_budding = true; }
        else if (!strcmp(argv[i], "--pde-mitosis")) enable_mitosis = true;
        else if (!strcmp(argv[i], "--pure-mitosis")) { enable_mitosis = true; enable_budding = false; }
        else if (!strcmp(argv[i], "--mitosis-mode") && i + 1 < argc) mitosis_mode = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-toxin")) enable_toxin = false;
        else if (!strcmp(argv[i], "--no-shocks")) enable_shocks = false;
        else if (!strcmp(argv[i], "--no-hydro")) enable_hydro = false;
        else if (!strcmp(argv[i], "--no-fin")) enable_fin = false;
        else if (!strcmp(argv[i], "--alife") && i + 1 < argc) alife_out = argv[++i];
        else if (!strcmp(argv[i], "--json") && i + 1 < argc) json_out = argv[++i];
        else if (!strcmp(argv[i], "--save") && i + 1 < argc) save_out = argv[++i];
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) load_in = argv[++i];
        else if (!strcmp(argv[i], "--ckpt") && i + 1 < argc) ckpt_prefix = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-dir") && i + 1 < argc) ckpt_dir = argv[++i];
        else if (!strcmp(argv[i], "--resume-dir") && i + 1 < argc) resume_dir = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-interval-sec") && i + 1 < argc) ckpt_interval_sec = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_prefix = argv[++i];
        else if (!strcmp(argv[i], "--tl-out") && i + 1 < argc) tl_prefix = argv[++i];
        else if (!strcmp(argv[i], "--tl-stride") && i + 1 < argc) tl_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tl-res") && i + 1 < argc) tl_res = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tl-burst") && i + 1 < argc) tl_burst = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tl-every") && i + 1 < argc) tl_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cinema-out") && i + 1 < argc) cinema_prefix = argv[++i];
        else if (!strcmp(argv[i], "--cinema-stride") && i + 1 < argc) cinema_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cinema-frames") && i + 1 < argc) cinema_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cinema-every") && i + 1 < argc) cinema_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--closeup-out") && i + 1 < argc) closeup_prefix = argv[++i];
        else if (!strcmp(argv[i], "--closeup-stride") && i + 1 < argc) closeup_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--closeup-frames") && i + 1 < argc) closeup_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--closeup-every") && i + 1 < argc) closeup_every = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--closeup-res") && i + 1 < argc) closeup_res = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--closeup")) replay_closeup = true;
        else if (!strcmp(argv[i], "--quad")) replay_quad = true;
        else if (!strcmp(argv[i], "--org-id") && i + 1 < argc) org_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) rec_frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i + 1 < argc) rec_stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--res") && i + 1 < argc) rec_res = atoi(argv[++i]);
        else if (argv[i][0] != '-' && n_stitch < 64) stitch_files[n_stitch++] = argv[i];
    }
    if (cinema_stride < 1) cinema_stride = 1;
    if (cinema_stride > 8) cinema_stride = 8;
    if (closeup_stride < 1) closeup_stride = 1;
    if (closeup_stride > 8) closeup_stride = 8;
    if (out_prefix) {
        if (!alife_out) { snprintf(alife_buf, sizeof(alife_buf), "%s.alife", out_prefix); alife_out = alife_buf; }
        if (!json_out)  { snprintf(json_buf,  sizeof(json_buf),  "%s.json",  out_prefix); json_out  = json_buf; }
        if (!save_out)  { snprintf(save_buf,  sizeof(save_buf),  "%s.cfl",   out_prefix); save_out  = save_buf; }
    }

    if (!strcmp(mode, "tests")) {
        int g1  = gate1_closed_ledger();
        int g2  = gate2_zero_propulsor_stillness();
        int g3  = gate3_steering_and_drag();
        int g4  = gate4_dt_half_convergence();
        int g5a = gate5a_zygote_embryogenesis();
        int g5b = gate5b_cradle_and_ohno();
        int g6  = gate6_shell_reef_and_rock_audit();
        int g7  = gate7_determinism_and_saveload();
        int g8  = gate8_assay_calibration();
        int g9  = gate9_anti_tile_fog();
        int g10 = gate10_pde_mitosis();
        int tot = g1 + g2 + g3 + g4 + g5a + g5b + g6 + g7 + g8 + g9 + g10;
        printf("\n=========================================================\n");
        printf("  COMBINATORIAL FLOW-LENIA v2 GATE SUMMARY: %d/11 PASSED\n", tot);
        printf("=========================================================\n");
        return (tot == 11) ? 0 : 1;
    } else if (!strcmp(mode, "test_v3")) {
        return test_v3_mode();
    } else if (!strcmp(mode, "test_v3_p2")) {
        return test_v3_p2_mode();
    } else if (!strcmp(mode, "test_c1_mitosis")) {
        return test_c1_mitosis_impl(false) ? 0 : 1;
    } else if (!strcmp(mode, "silky_ab")) {
        return silky_ab_mode(out_prefix);
    } else if (!strcmp(mode, "probe_pred")) {
        g_comp_metal = use_metal;
        return probe_pred_mode(n_threads);
    } else if (!strcmp(mode, "ko_snap")) {
        if (!load_in) {
            fprintf(stderr, "Usage: %s --mode ko_snap --load snap.cfl [--N 256] [--steps 2000] [--swimmer] [--metal] [--threads 3]\n", argv[0]);
            return 1;
        }
        g_comp_metal = use_metal;
        CflWorld *w = cfl_load(load_in);
        if (!w) { fprintf(stderr, "ERROR: failed to load %s\n", load_in); return 1; }
        CflGenome snap_end[24], ko_buf[24];
        int n_snap = sample_pop_genomes(w, snap_end, 24);
        if (n_snap < 2) { fprintf(stderr, "ERROR: need >=2 alive orgs in %s (got %d)\n", load_in, n_snap); cfl_destroy(w); return 1; }
        CflParams kp = cfl_default_params(N, seed + 9000u);
        if (w->p.hd_scale > 1.5f) cfl_apply_hd_scale(&kp, w->p.hd_scale);
        kp.dt = w->p.dt;
        kp.s_reint = w->p.s_reint;
        kp.n_threads = n_threads;
        kp.enable_mutation = false;
        kp.enable_recomb = false;
        int sim_steps = (steps == 10000) ? 1500 : steps;
        int n_seed = (max_orgs_arg > 0) ? max_orgs_arg : 12;
        if (kp.hd_scale > 1.5f && N <= 256 && n_seed > 10) n_seed = 10;
        CflGenome g0 = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_proto_cell();
        printf("\n=== KO_SNAP DIAGNOSIS: %s (t=%d, world=%dx%d, T=%d, hd=%.1fx, arena=%dx%d, %d vs %d, %d st x 2) ===\n",
               load_in, w->step_count, w->p.N, w->p.N, CFL_TILE_SIZE, kp.hd_scale, kp.N, kp.N, n_seed, n_seed, sim_steps);
        fflush(stdout);
        double s_self = run_competition_mean(&kp, snap_end, n_snap, n_seed, snap_end, n_snap, n_seed, sim_steps, 2, seed + 9001u);
        double s_end0 = run_competition_mean(&kp, snap_end, n_snap, n_seed, &g0, 1, n_seed, sim_steps, 2, seed + 9101u);
        printf("    SELF=%+.3f | end_vs_0=%+.3f\n", s_self, s_end0);
        fflush(stdout);
        const char *ko_names[14] = {"CTRNN", "REC", "EYE", "SHELL", "PROP", "BIO", "PRED", "SM_CH", "H2_FN", "H2_NT", "GANG", "TOXIN", "FIN", "TENT"};
        const CflKnockout kos[14] = {KO_CTRNN, KO_REC, KO_EYE, KO_SHELL, KO_PROP, KO_BIO, KO_PRED, KO_SMALL_CH, KO_H2_FUNC, KO_H2_NET, KO_GANGLION, KO_TOXIN, KO_FIN, KO_TENTACLE};
        for (int k = 0; k < 14; k++) {
            bool any_diff = false;
            for (int i = 0; i < n_snap; i++) {
                ko_buf[i] = apply_knockout(snap_end[i], kos[k]);
                if (memcmp(&ko_buf[i], &snap_end[i], sizeof(CflGenome)) != 0) any_diff = true;
            }
            if (!any_diff) {
                printf("    KO_%-5s: s=+0.000 (absent)\n", ko_names[k]);
                fflush(stdout);
                continue;
            }
            double s_ko = run_competition_mean(&kp, snap_end, n_snap, n_seed, ko_buf, n_snap, n_seed, sim_steps, 2, seed + 9301u + (unsigned)k * 37u);
            printf("    KO_%-5s: s=%+.3f\n", ko_names[k], s_ko);
            fflush(stdout);
        }
        cfl_destroy(w);
        return 0;
    } else if (!strcmp(mode, "evolve")) {
        run_evolve(N, steps, target_steps, seed, n_threads, max_orgs_arg, use_metal, hd2x, swimmer_start, skip_ko,
                   enable_budding, enable_mitosis, mitosis_mode,
                   enable_toxin, enable_shocks, enable_hydro, enable_fin,
                   load_in, save_out, ckpt_prefix,
                   ckpt_dir, resume_dir, ckpt_interval_sec,
                   alife_out, json_out, rec_frames, rec_stride,
                   tl_prefix, tl_stride, tl_res, tl_burst, tl_every,
                   cinema_prefix, cinema_stride, cinema_frames, cinema_every,
                   closeup_prefix, closeup_stride, closeup_frames, closeup_every, closeup_res, org_id);
        return 0;
    } else if (!strcmp(mode, "replay")) {
        if (!load_in || !alife_out || !json_out) {
            fprintf(stderr, "Usage: %s --mode replay --load snap.cfl --out prefix [--frames 200] [--stride 3] [--res 256] [--closeup] [--closeup-res 64] [--org-id ID] [--threads 3] [--metal]\n", argv[0]);
            return 1;
        }
        CflWorld *w = cfl_load(load_in);
        if (!w) { fprintf(stderr, "ERROR: failed to load %s\n", load_in); return 1; }
        w->p.n_threads = n_threads;
        void *mctx = maybe_create_metal(w, use_metal);
        if (replay_quad) {
            int crop_N = closeup_res > 0 ? closeup_res : 64;
            int qids[4] = {org_id, 0, 0, 0};
            CflRecorder *r = cfl_rec_open_quad(alife_out, json_out, "CFL-v3-Quad-Microscope", w->p.N, crop_N, rec_stride, w->p.dt);
            if (r) {
                for (int fr = 0; fr < rec_frames; fr++) {
                    if (fr > 0) for (int s = 0; s < rec_stride; s++) step_world_ex(w, mctx);
                    cfl_rec_capture_quad(r, w, qids);
                }
                int nf = cfl_rec_close(r);
                printf("Saved %d-frame %dx%d 2x2 quad microscope (ids=%d,%d,%d,%d) -> %s (+ %s)\n",
                       nf, crop_N * 2, crop_N * 2, qids[0], qids[1], qids[2], qids[3], alife_out, json_out);
            }
        } else if (replay_closeup) {
            int crop_N = closeup_res > 0 ? closeup_res : 64;
            int target_id = org_id;
            CflRecorder *r = cfl_rec_open_closeup(alife_out, json_out, "CFL-v3-Closeup", w->p.N, crop_N, rec_stride, w->p.dt);
            if (r) {
                for (int fr = 0; fr < rec_frames; fr++) {
                    if (fr > 0) for (int s = 0; s < rec_stride; s++) step_world_ex(w, mctx);
                    cfl_rec_capture_closeup(r, w, &target_id);
                }
                int nf = cfl_rec_close(r);
                printf("Saved %d-frame %dx%d tracked closeup (org_id=%d) -> %s (+ %s)\n", nf, crop_N, crop_N, target_id, alife_out, json_out);
            }
        } else {
            CflRecorder *r = cfl_rec_open(alife_out, json_out, "CFL-v3-Replay", w->p.N, rec_res, rec_stride, w->p.dt);
            if (r) {
                cfl_rec_set_export_orgs(r, true);
                for (int fr = 0; fr < rec_frames; fr++) {
                    if (fr > 0) for (int s = 0; s < rec_stride; s++) step_world_ex(w, mctx);
                    cfl_rec_capture(r, w);
                }
                int nf = cfl_rec_close(r);
                printf("Saved %d-frame %dx%d .alife replay -> %s (+ %s)\n", nf, rec_res, rec_res, alife_out, json_out);
            }
        }
        maybe_destroy_metal(mctx);
        cfl_destroy(w);
        return 0;
    } else if (!strcmp(mode, "stitch")) {
        if (n_stitch == 0 || !alife_out || !json_out) {
            fprintf(stderr, "Usage: %s --mode stitch --out prefix [--frames 80] [--stride 3] [--res 128] [--threads 3] snap1.cfl snap2.cfl ...\n", argv[0]);
            return 1;
        }
        CflRecorder *r = NULL;
        for (int k = 0; k < n_stitch; k++) {
            CflWorld *w = cfl_load(stitch_files[k]);
            if (!w) { fprintf(stderr, "ERROR: failed to load %s\n", stitch_files[k]); continue; }
            w->p.n_threads = n_threads;
            if (!r) r = cfl_rec_open(alife_out, json_out, "CFL-Stitched-Eras", w->p.N, rec_res, rec_stride, w->p.dt);
            printf("  Stitching %s (t=%d, N=%d, %d frames)...\n", stitch_files[k], w->step_count, cfl_alive_count(w), rec_frames);
            fflush(stdout);
            for (int fr = 0; fr < rec_frames; fr++) {
                if (fr > 0) for (int s = 0; s < rec_stride; s++) cfl_step(w);
                cfl_rec_capture(r, w);
            }
            cfl_destroy(w);
        }
        if (r) {
            int nf = cfl_rec_close(r);
            printf("Saved %d-frame %dx%d stitched montage -> %s (+ %s)\n", nf, rec_res, rec_res, alife_out, json_out);
        }
        return 0;
    }
    fprintf(stderr, "Usage: %s --mode tests|evolve|replay|stitch ...\n", argv[0]);
    return 1;
}
