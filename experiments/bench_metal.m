#import <Foundation/Foundation.h>
#include "cfl_core.h"
#include "cfl_metal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static CflGenome make_4organ_pred_genome(void) {
    CflGenome g = cfl_founder_4organ_test();
    uint32_t rng = 98765u;
    cfl_add_organ(&g, ORG_GLAND, &rng);
    // Find added gland and set to RX_PRED
    for (int c = 1; c < g.n_ch; c++) {
        if (g.organs[c].type == ORG_GLAND) {
            g.organs[c].gland_rx = RX_PRED;
            g.organs[c].target_frac = 0.20f;
            g.organs[c].dev_mass_thresh = 35.0f;
        }
    }
    // Add physical brain tissue (ORG_GANGLION) so v3.0 Phase 1 parity covers all 6 organ types
    cfl_add_organ(&g, ORG_GANGLION, &rng);
    // Give modest non-zero CTRNN weights so u_turn and u_bite are active during parity check
    g.brain.bias_out[0] = 0.25f;
    g.brain.bias_out[1] = 0.35f;
    g.brain.bias_out[2] = 0.50f;
    cfl_sort_organs(&g);
    return g;
}

static void setup_parity_worlds(CflWorld **out_cpu, CflWorld **out_gpu, int warmup_steps) {
    CflParams p = cfl_default_params(256, 424242u);
    p.max_orgs = 16;
    p.n_threads = 1;
    p.enable_mutation = false;
    p.enable_recomb = false;

    CflWorld *wc = cfl_create(&p);
    CflWorld *wg = cfl_create(&p);

    CflGenome g4 = cfl_founder_4organ_test();
    uint32_t grng = 13579u;
    cfl_add_organ(&g4, ORG_GANGLION, &grng);
    cfl_add_organ(&g4, ORG_TOXIN, &grng);
    cfl_add_organ(&g4, ORG_FIN, &grng);
    cfl_add_organ(&g4, ORG_TENTACLE, &grng);
    g4.brain.bias_out[0] = 0.20f;
    g4.brain.bias_out[1] = -0.30f;

    CflGenome gp = make_4organ_pred_genome();
    CflGenome g1 = cfl_founder_proto_cell();

    // Seed two colliding / interacting organisms (5-organ ganglion prey + 6-organ ganglion predator)
    // plus a mature oversized C=1 proto-cell (M=230 > 185, age=T_mat) exercising m=2 asymmetry + ext_amp!
    cfl_seed_adult(wc, &g4, 96.0f,  96.0f,  0.4f, 105.0f);
    cfl_seed_adult(wc, &gp, 110.0f, 100.0f, 2.7f, 115.0f);
    int s2c = cfl_seed_adult(wc, &g1, 190.0f, 180.0f, 0.0f, 230.0f);
    if (s2c >= 0) wc->orgs[s2c].age = wc->p.T_mat;

    cfl_seed_adult(wg, &g4, 96.0f,  96.0f,  0.4f, 105.0f);
    cfl_seed_adult(wg, &gp, 110.0f, 100.0f, 2.7f, 115.0f);
    int s2g = cfl_seed_adult(wg, &g1, 190.0f, 180.0f, 0.0f, 230.0f);
    if (s2g >= 0) wg->orgs[s2g].age = wg->p.T_mat;

    for (int s = 0; s < warmup_steps; s++) {
        cfl_step(wc);
        cfl_step(wg);
    }
    cfl_reset_ledger(wc);
    cfl_reset_ledger(wg);
    *out_cpu = wc;
    *out_gpu = wg;
}

static int run_single_step_parity(int warmup_steps, const char *label) {
    CflWorld *wc = NULL, *wg = NULL;
    setup_parity_worlds(&wc, &wg, warmup_steps);

    int err = 0;
    CflMetalCtx *ctx = cfl_metal_create(wg, &err);
    if (!ctx) {
        printf("[PARITY %s T=%d] Metal unavailable (err=%d)\n", label, CFL_TILE_SIZE, err);
        cfl_destroy(wc);
        cfl_destroy(wg);
        return err;
    }

    cfl_step(wc);
    cfl_metal_hybrid_step(ctx, wg);

    double sq_err = 0.0, sq_ref = 0.0;
    double max_err = 0.0;

    for (int i = 0; i < wc->max_orgs; i++) {
        const CflOrg *oc = &wc->orgs[i];
        const CflOrg *og = &wg->orgs[i];
        if (!oc->alive && !og->alive) continue;
        if (oc->alive != og->alive) {
            printf("[PARITY %s T=%d] FAIL: alive mismatch at slot %d\n", label, CFL_TILE_SIZE, i);
            cfl_metal_destroy(ctx); cfl_destroy(wc); cfl_destroy(wg);
            return -10;
        }

        int maskT = CFL_TILE_SIZE - 1;
        int sx_off = og->ox - oc->ox;
        int sy_off = og->oy - oc->oy;
        double s_err = 0.0, s_ref = 0.0, s_max = 0.0;
        for (int c = 0; c < oc->genome.n_ch; c++) {
            if (!oc->organ_expressed[c]) continue;
            for (int y = 0; y < CFL_TILE_SIZE; y++) {
                int gy = (y - sy_off) & maskT;
                for (int x = 0; x < CFL_TILE_SIZE; x++) {
                    int gx = (x - sx_off) & maskT;
                    float vc = oc->A[c][y * CFL_TILE_SIZE + x];
                    float vg = og->A[c][gy * CFL_TILE_SIZE + gx];
                    double d = (double)vc - (double)vg;
                    sq_err += d * d;
                    sq_ref += (double)vc * (double)vc;
                    s_err += d * d;
                    s_ref += (double)vc * (double)vc;
                    if (fabs(d) > max_err) max_err = fabs(d);
                    if (fabs(d) > s_max) s_max = fabs(d);
                }
            }
        }
        printf("  slot %d: L2=%.3e max=%.3e ox=(%d,%d) oy=(%d,%d) head=(%.3f,%.3f)|(%.3f,%.3f)\n",
               i, sqrt(s_err / (s_ref + 1e-12)), s_max, oc->ox, og->ox, oc->oy, og->oy,
               oc->heading_x, oc->heading_y, og->heading_x, og->heading_y);
    }

    double l2_rel = (sq_ref > 1e-12) ? sqrt(sq_err / sq_ref) : 0.0;
    double dH_diff = fabs(wc->ledger.H - wg->ledger.H);
    double dS_diff = fabs(wc->ledger.S - wg->ledger.S);
    double rel_e_cpu = cfl_ledger_rel_err(wc);
    double rel_e_gpu = cfl_ledger_rel_err(wg);

    int pass = (l2_rel < 1e-4) && (rel_e_gpu < 1e-6);
    printf("[PARITY %-12s T=%3d] L2_rel=%.3e max_err=%.3e |dH|=%.3e |dS|=%.3e rel|dE|_cpu=%.3e rel|dE|_gpu=%.3e -> %s\n",
           label, CFL_TILE_SIZE, l2_rel, max_err, dH_diff, dS_diff, rel_e_cpu, rel_e_gpu,
           pass ? "PASS" : "FAIL");

    cfl_metal_destroy(ctx);
    cfl_destroy(wc);
    cfl_destroy(wg);
    return pass ? 0 : -11;
}

static int run_500step_conservation(void) {
    CflParams p = cfl_default_params(256, 25001u);
    p.max_orgs = 64;
    p.n_threads = 1;
    p.enable_budding = false;
    p.enable_pde_mitosis = true;
    p.enable_mutation = true;
    p.enable_recomb = true;

    CflWorld *w = cfl_create(&p);
    CflGenome g4 = cfl_founder_4organ_test();
    CflGenome gp = make_4organ_pred_genome();

    for (int i = 0; i < 8; i++) {
        float ang = (float)i * 0.785398f;
        float wx = 128.0f + 70.0f * cosf(ang);
        float wy = 128.0f + 70.0f * sinf(ang);
        cfl_seed_adult(w, (i % 3 == 0) ? &gp : &g4, wx, wy, ang, 105.0f);
    }
    cfl_reset_ledger(w);

    int err = 0;
    CflMetalCtx *ctx = cfl_metal_create(w, &err);
    if (!ctx) {
        printf("[500-STEP HYBRID T=%d] Metal unavailable (err=%d)\n", CFL_TILE_SIZE, err);
        cfl_destroy(w);
        return err;
    }

    double t0 = now_sec();
    for (int s = 0; s < 500; s++) {
        cfl_metal_hybrid_step(ctx, w);
    }
    double elapsed = now_sec() - t0;

    double rel_dE = cfl_ledger_rel_err(w);
    double bio = cfl_total_biomass(w);
    int alive = cfl_alive_count(w);

    // Check zero negative densities
    bool any_neg = false;
    const int ttot = CFL_TILE_SIZE * CFL_TILE_SIZE;
    for (int i = 0; i < w->max_orgs; i++) {
        if (!w->orgs[i].alive) continue;
        for (int c = 0; c < w->orgs[i].genome.n_ch; c++) {
            if (!w->orgs[i].organ_expressed[c] || !w->orgs[i].A[c]) continue;
            for (int k = 0; k < ttot; k++) {
                if (w->orgs[i].A[c][k] < 0.0f) any_neg = true;
            }
        }
    }

    int pass = (rel_dE < 1e-6) && !any_neg && (alive > 0);
    printf("[500-STEP HYBRID T=%3d] alive=%d bio=%.2f births=%d kills=%d rel|dE|=%.3e neg=%d time=%.2fs -> %s\n",
           CFL_TILE_SIZE, alive, bio, w->total_births, w->total_kills, rel_dE, (int)any_neg, elapsed,
           pass ? "PASS" : "FAIL");

    cfl_metal_destroy(ctx);
    cfl_destroy(w);
    return pass ? 0 : -12;
}

static CflWorld *make_bench_world(int n_orgs, int n_threads) {
    CflParams p = cfl_default_params(512, 77701u);
    p.max_orgs = CFL_MAX_ORGS;
    p.n_threads = n_threads;
    p.enable_budding = false;
    p.enable_pde_mitosis = false; // Keep N_orgs constant during scaling benchmark
    p.enable_predation = false;
    p.enable_senescence = false;
    p.bookkeep_interval = 10000;

    CflWorld *w = cfl_create(&p);
    CflGenome g2 = cfl_founder_proto_swimmer();
    CflGenome g4 = cfl_founder_4organ_test();

    int side = (int)ceil(sqrt((double)n_orgs));
    float spacing = 512.0f / (float)side;
    for (int i = 0; i < n_orgs; i++) {
        int gx = i % side;
        int gy = i / side;
        float wx = ((float)gx + 0.5f) * spacing;
        float wy = ((float)gy + 0.5f) * spacing;
        float ang = (float)(i % 16) * (6.2831853f / 16.0f);
        // 50% 2-organ swimmers + 50% 4-organ creatures (avg 3 channels/org)
        cfl_seed_adult(w, (i % 2 == 0) ? &g2 : &g4, wx, wy, ang, 95.0f);
    }
    cfl_reset_ledger(w);
    return w;
}

static void run_scaling_bench(int n_orgs, int n_steps) {
    // 1. CPU 1-thread
    CflWorld *wc1 = make_bench_world(n_orgs, 1);
    cfl_step(wc1); // warmup
    double t0 = now_sec();
    for (int s = 0; s < n_steps; s++) cfl_step(wc1);
    double dt_cpu1 = now_sec() - t0;
    double ms_cpu1 = (dt_cpu1 / (double)n_steps) * 1000.0;
    double os_cpu1 = ((double)n_orgs * (double)n_steps) / dt_cpu1;
    cfl_destroy(wc1);

    // 2. CPU 3-thread (Accelerate vDSP)
    CflWorld *wc3 = make_bench_world(n_orgs, 3);
    cfl_step(wc3); // warmup
    t0 = now_sec();
    for (int s = 0; s < n_steps; s++) cfl_step(wc3);
    double dt_cpu3 = now_sec() - t0;
    double ms_cpu3 = (dt_cpu3 / (double)n_steps) * 1000.0;
    double os_cpu3 = ((double)n_orgs * (double)n_steps) / dt_cpu3;
    cfl_destroy(wc3);

    // 3. Metal GPU (both pure GPU tile pipeline AND full hybrid step)
    CflWorld *wg = make_bench_world(n_orgs, 3);
    int err = 0;
    CflMetalCtx *ctx = cfl_metal_create(wg, &err);
    if (!ctx) {
        printf("[BENCH 512x512 N=%4d T=%3d] Metal unavailable (err=%d)\n", n_orgs, CFL_TILE_SIZE, err);
        cfl_destroy(wg);
        return;
    }

    // Warmup GPU
    cfl_metal_bench_tile_step(ctx, wg);
    t0 = now_sec();
    for (int s = 0; s < n_steps; s++) {
        cfl_metal_bench_tile_step(ctx, wg);
    }
    double dt_gpu_tile = now_sec() - t0;
    double ms_gpu_tile = (dt_gpu_tile / (double)n_steps) * 1000.0;
    double os_gpu_tile = ((double)n_orgs * (double)n_steps) / dt_gpu_tile;

    // Hybrid full step warmup + timing
    cfl_metal_upload_all(ctx, wg);
    cfl_metal_hybrid_step(ctx, wg);
    t0 = now_sec();
    for (int s = 0; s < n_steps; s++) {
        cfl_metal_hybrid_step(ctx, wg);
    }
    double dt_gpu_hyb = now_sec() - t0;
    double ms_gpu_hyb = (dt_gpu_hyb / (double)n_steps) * 1000.0;
    double os_gpu_hyb = ((double)n_orgs * (double)n_steps) / dt_gpu_hyb;
    double rel_dE = cfl_ledger_rel_err(wg);

    printf("\n=== 512x512 Scaling Benchmark (T=%dx%d, N_orgs=%d, %d steps) ===\n",
           CFL_TILE_SIZE, CFL_TILE_SIZE, n_orgs, n_steps);
    printf("  CPU 1-thread (vDSP) : %7.2f ms/step | %10.0f org-steps/s\n", ms_cpu1, os_cpu1);
    printf("  CPU 3-thread (vDSP) : %7.2f ms/step | %10.0f org-steps/s\n", ms_cpu3, os_cpu3);
    printf("  Metal GPU (tile)    : %7.2f ms/step | %10.0f org-steps/s | vs 1T: %.2fx | vs 3T: %.2fx\n",
           ms_gpu_tile, os_gpu_tile, ms_cpu1 / ms_gpu_tile, ms_cpu3 / ms_gpu_tile);
    printf("  Metal GPU (hybrid)  : %7.2f ms/step | %10.0f org-steps/s | vs 1T: %.2fx | vs 3T: %.2fx (rel|dE|=%.2e)\n",
           ms_gpu_hyb, os_gpu_hyb, ms_cpu1 / ms_gpu_hyb, ms_cpu3 / ms_gpu_hyb, rel_dE);

    cfl_metal_destroy(ctx);
    cfl_destroy(wg);
}

static int run_nker_overflow_regression(void) {
    // Regression check for n_ker > 6 * max_slots (64 x 5-organ orgs = 640 kernel items > 6 * 64 = 384)
    const int n_orgs = 64;
    CflParams p = cfl_default_params(512, 91919u);
    p.max_orgs = n_orgs;
    p.n_threads = 1;
    p.enable_mutation = false;
    p.enable_recomb = false;

    CflWorld *wc = cfl_create(&p);
    CflWorld *wg = cfl_create(&p);
    CflGenome gp = make_4organ_pred_genome(); // 5 organs => 10 kernels/org on rebuild

    for (int i = 0; i < n_orgs; i++) {
        int gx = i % 8, gy = i / 8;
        float wx = ((float)gx + 0.5f) * 64.0f;
        float wy = ((float)gy + 0.5f) * 64.0f;
        float ang = (float)i * 0.23f;
        cfl_seed_adult(wc, &gp, wx, wy, ang, 110.0f);
        cfl_seed_adult(wg, &gp, wx, wy, ang, 110.0f);
    }
    cfl_reset_ledger(wc);
    cfl_reset_ledger(wg);

    int err = 0;
    CflMetalCtx *ctx = cfl_metal_create(wg, &err);
    if (!ctx) {
        printf("[NKER-640 REGR T=%d] Metal unavailable (err=%d)\n", CFL_TILE_SIZE, err);
        cfl_destroy(wc);
        cfl_destroy(wg);
        return err;
    }

    cfl_step(wc);
    cfl_metal_hybrid_step(ctx, wg);

    double sq_err = 0.0, sq_ref = 0.0, max_err = 0.0;
    const int maskT = CFL_TILE_SIZE - 1;
    for (int i = 0; i < n_orgs; i++) {
        const CflOrg *oc = &wc->orgs[i];
        const CflOrg *og = &wg->orgs[i];
        int sx_off = og->ox - oc->ox;
        int sy_off = og->oy - oc->oy;
        for (int c = 0; c < oc->genome.n_ch; c++) {
            if (!oc->organ_expressed[c]) continue;
            for (int y = 0; y < CFL_TILE_SIZE; y++) {
                int gy = (y - sy_off) & maskT;
                for (int x = 0; x < CFL_TILE_SIZE; x++) {
                    int gx = (x - sx_off) & maskT;
                    float vc = oc->A[c][y * CFL_TILE_SIZE + x];
                    float vg = og->A[c][gy * CFL_TILE_SIZE + gx];
                    double d = (double)vc - (double)vg;
                    sq_err += d * d;
                    sq_ref += (double)vc * (double)vc;
                    if (fabs(d) > max_err) max_err = fabs(d);
                }
            }
        }
    }
    double l2_rel = (sq_ref > 1e-12) ? sqrt(sq_err / sq_ref) : 0.0;
    double rel_e_gpu = cfl_ledger_rel_err(wg);
    int pass = (l2_rel < 1e-4) && (rel_e_gpu < 1e-6);
    printf("[NKER-640 REGR  T=%3d] n_orgs=%d n_ker=640 (>384) L2_rel=%.3e max_err=%.3e rel|dE|_gpu=%.3e -> %s\n",
           CFL_TILE_SIZE, n_orgs, l2_rel, max_err, rel_e_gpu, pass ? "PASS" : "FAIL");

    cfl_metal_destroy(ctx);
    cfl_destroy(wc);
    cfl_destroy(wg);
    return pass ? 0 : -13;
}

int main(void) {
    printf("=========================================================================\n");
    printf("C-F-L v3.0 Metal GPU Backend Benchmark & Parity Suite (T=%dx%d, MAX_ORGS=%d)\n",
           CFL_TILE_SIZE, CFL_TILE_SIZE, CFL_MAX_ORGS);
    printf("=========================================================================\n");

    // Probe device first so sandboxed environments return explicit -1 without crashing
    CflParams probe_p = cfl_default_params(256, 1u);
    probe_p.max_orgs = 4;
    CflWorld *pw = cfl_create(&probe_p);
    int err = 0;
    CflMetalCtx *pctx = cfl_metal_create(pw, &err);
    if (!pctx) {
        printf("Metal device probe failed cleanly with error code %d\n", err);
        cfl_destroy(pw);
        return 1;
    }
    printf("Metal Device: %s\n\n", cfl_metal_device_name(pctx));
    cfl_metal_destroy(pctx);
    cfl_destroy(pw);

    int rc = 0;
    if (run_single_step_parity(0, "step-1") != 0) rc = 1;
    if (run_single_step_parity(10, "step-11") != 0) rc = 1;
    if (run_nker_overflow_regression() != 0) rc = 1;
    if (run_500step_conservation() != 0) rc = 1;

    int n_steps = (CFL_TILE_SIZE >= 128) ? 5 : 15;
    run_scaling_bench(512, n_steps);
    run_scaling_bench(1024, n_steps);

    printf("\nOverall status: %s\n", rc == 0 ? "ALL PARITY & CONSERVATION CHECKS PASSED" : "FAILED");
    return rc;
}
