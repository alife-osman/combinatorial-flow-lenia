// =========================================================================
// Combinatorial Flow-Lenia — Live Interactive Metal/CPU/CUDA Viewer Server
// Zero external dependencies (POSIX sockets + pthread + zlib + cfl_core/cfl_metal)
// Decoupled background sim thread: attach/detach-safe for local Metal & remote S3DF!
// =========================================================================
#define _POSIX_C_SOURCE 200809L
#include "cfl_core.h"
#ifdef CFL_USE_METAL
#include "cfl_metal.h"
#endif

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// =========================================================================
// Shared Server State (Protected by g_sim_mtx; Sim thread yields cleanly!)
// =========================================================================
typedef enum {
    RUN_PAUSE = 0,
    RUN_SLOW  = 1,  // ~20 steps/sec (or 1-2 st/frame)
    RUN_MED   = 2,  // ~100 steps/sec
    RUN_TURBO = 3,  // ~400 steps/sec
    RUN_MAX   = 4   // Pegged 100% GPU/CPU warp speed (attach/detach-safe!)
} RunMode;

static pthread_mutex_t g_sim_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_http_waiting = 0;
static volatile sig_atomic_t g_shutdown = 0;

static void sim_lock_http(void) {
    __sync_fetch_and_add(&g_http_waiting, 1);
    pthread_mutex_lock(&g_sim_mtx);
    __sync_fetch_and_sub(&g_http_waiting, 1);
}

static CflWorld *g_world = NULL;
#ifdef CFL_USE_METAL
static CflMetalCtx *g_mctx = NULL;
#endif
static bool g_use_metal_pref = true;
static int  g_backend_id = 0; // 0 = CPU, 1 = Metal, 2 = CUDA
static char g_backend_name[128] = "CPU";
static int  g_n_threads = 3;

static RunMode g_run_mode = RUN_SLOW;
static int     g_target_sps = 24;   // target steps/sec in SLOW/MED/TURBO
static int     g_single_steps_queued = 0;
static bool    g_swimmer_founder = true;

// Measured rolling step rate
static double  g_steps_per_sec = 0.0;
static double  g_last_step_ms = 0.0;

// Reusable compositor scratch buffers (protected by g_comp_mtx on HTTP thread)
static pthread_mutex_t g_comp_mtx = PTHREAD_MUTEX_INITIALIZER;
static float   *g_cCore = NULL, *g_cProp = NULL, *g_cShell = NULL, *g_cEye = NULL;
static float   *g_cGland = NULL, *g_cPred = NULL, *g_cGang = NULL, *g_cTox = NULL, *g_cFin = NULL, *g_cTent = NULL, *g_cM = NULL, *g_cLin = NULL;
static int      g_comp_N = 0;
static uint8_t *g_rgba_buf = NULL;
static size_t   g_rgba_cap = 0;
static uint8_t *g_z_buf = NULL;
static size_t   g_z_cap = 0;
static uint8_t *g_pkt_buf = NULL;
static size_t   g_pkt_cap = 0;

static char    *g_html_cache = NULL;
static size_t   g_html_len = 0;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void handle_signal(int sig) {
    (void)sig;
    g_shutdown = 1;
}

static inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static inline float smoothstepf(float e0, float e1, float x) {
    float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static void hsv2rgb_f(float h, float s, float v, float *r, float *g, float *b) {
    float hh = fmodf(h, 1.0f);
    if (hh < 0.0f) hh += 1.0f;
    float p = hh * 6.0f;
    int i = (int)floorf(p);
    float f = p - (float)i;
    float q = v * (1.0f - s);
    float t1 = v * (1.0f - s * f);
    float t2 = v * (1.0f - s * (1.0f - f));
    switch (i % 6) {
        case 0: *r = v;  *g = t2; *b = q;  break;
        case 1: *r = t1; *g = v;  *b = q;  break;
        case 2: *r = q;  *g = v;  *b = t2; break;
        case 3: *r = q;  *g = t1; *b = v;  break;
        case 4: *r = t2; *g = q;  *b = v;  break;
        default:*r = v;  *g = q;  *b = t1; break;
    }
}

// =========================================================================
// Backend Init / Teardown (Caller MUST hold g_sim_mtx)
// =========================================================================
static void destroy_backend_locked(void) {
#ifdef CFL_USE_METAL
    if (g_mctx) {
        cfl_metal_destroy(g_mctx);
        g_mctx = NULL;
    }
#endif
    g_backend_id = 0;
    snprintf(g_backend_name, sizeof(g_backend_name), "CPU (%dT)", g_n_threads);
}

static void init_backend_locked(void) {
    destroy_backend_locked();
    if (!g_world) return;
#ifdef CFL_USE_METAL
    // Auto-select Metal for 512x512 (or when explicitly preferred on 256x256)
    if (g_use_metal_pref) {
        int err = 0;
        g_mctx = cfl_metal_create(g_world, &err);
        if (g_mctx) {
            g_backend_id = 1;
            snprintf(g_backend_name, sizeof(g_backend_name), "Metal (%s)", cfl_metal_device_name(g_mctx));
            return;
        }
        fprintf(stderr, "[cfl_server] Metal unavailable (err=%d), using CPU (%dT)\n", err, g_n_threads);
    }
#endif
    g_backend_id = 0;
    snprintf(g_backend_name, sizeof(g_backend_name), "CPU (%dT)", g_n_threads);
}

static void step_world_locked(void) {
    if (!g_world) return;
#ifdef CFL_USE_METAL
    if (g_mctx) {
        cfl_metal_hybrid_step(g_mctx, g_world);
        return;
    }
#endif
    cfl_step(g_world);
}

static void reset_world_locked(int N, int max_orgs, unsigned int seed, bool swimmer_start) {
    destroy_backend_locked();
    if (g_world) { cfl_destroy(g_world); g_world = NULL; }

    if (N != 256 && N != 512) N = 512;
    if (max_orgs <= 0) max_orgs = (N >= 512) ? 512 : 256;
    if (max_orgs > CFL_MAX_ORGS) max_orgs = CFL_MAX_ORGS;

    CflParams p = cfl_default_params(N, seed ? seed : (unsigned int)(time(NULL) ^ 0x27CF19u));
    p.n_threads = g_n_threads;
    p.max_orgs = max_orgs;
    p.enable_mutation = true;
    p.enable_recomb = true;
    p.enable_budding = false;
    p.enable_pde_mitosis = true;

    g_world = cfl_create(&p);
    g_swimmer_founder = swimmer_start;
    CflGenome g0 = swimmer_start ? cfl_founder_proto_swimmer() : cfl_founder_proto_cell();
    int n_init = (N >= 512) ? 32 : 12;
    uint32_t srng = p.seed ^ 0x517CC1B7u;
    for (int k = 0; k < n_init; k++) {
        int wm = (k * g_world->n_wisps) / n_init;
        float r_seed = g_world->wisp_cradle[wm] ? 16.0f : g_world->p.wisp_orbit_r;
        float ring_ang = g_world->wisp_psi[wm] + 0.15f * ((k & 1) ? 1.0f : -1.0f);
        float wx = g_world->wisp_x0[wm] + r_seed * cosf(ring_ang);
        float wy = g_world->wisp_y0[wm] + r_seed * sinf(ring_ang);
        srng = srng * 1664525u + 1013904223u;
        float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
        cfl_seed_adult(g_world, &g0, wx, wy, ang, 75.0f);
    }
    cfl_reset_ledger(g_world);
    init_backend_locked();
}

static bool load_world_locked(const char *path) {
    CflWorld *nw = cfl_load(path);
    if (!nw) return false;
    nw->p.n_threads = g_n_threads;
    nw->p.enable_mutation = true;
    nw->p.enable_recomb = true;
    destroy_backend_locked();
    if (g_world) cfl_destroy(g_world);
    g_world = nw;
    init_backend_locked();
    return true;
}

// =========================================================================
// Background Decoupled Simulation Thread (Runs uninterrupted!)
// =========================================================================
static void *sim_thread_main(void *arg) {
    (void)arg;
    double rate_t0 = now_sec();
    int rate_steps = 0;

    while (!g_shutdown) {
        pthread_mutex_lock(&g_sim_mtx);
        RunMode mode = g_run_mode;
        int target_sps = g_target_sps;
        bool do_step = (mode != RUN_PAUSE) || (g_single_steps_queued > 0);
        if (mode == RUN_PAUSE && g_single_steps_queued > 0) g_single_steps_queued--;

        double step_dt = 0.0;
        if (do_step && g_world) {
            double t0 = now_sec();
            step_world_locked();
            step_dt = now_sec() - t0;
            g_last_step_ms = step_dt * 1000.0;
            rate_steps++;
            double dt_win = now_sec() - rate_t0;
            if (dt_win >= 0.5) {
                g_steps_per_sec = (double)rate_steps / dt_win;
                rate_steps = 0;
                rate_t0 = now_sec();
            }
        }
        pthread_mutex_unlock(&g_sim_mtx);

        if (__sync_fetch_and_add(&g_http_waiting, 0) > 0) {
            struct timespec yts = {0, 500000L}; // 0.5 ms yield: prevents macOS mutex starvation in Warp/Max
            nanosleep(&yts, NULL);
        }

        if (!do_step) {
            struct timespec ts = {0, 10000000L}; // 10 ms idle sleep when paused
            nanosleep(&ts, NULL);
            rate_steps = 0;
            rate_t0 = now_sec();
            g_steps_per_sec = 0.0;
        } else if (mode != RUN_MAX && target_sps > 0) {
            double budget = 1.0 / (double)target_sps;
            double rem = budget - step_dt;
            if (rem > 0.0005) {
                struct timespec ts;
                ts.tv_sec = (time_t)floor(rem);
                ts.tv_nsec = (long)((rem - floor(rem)) * 1e9);
                nanosleep(&ts, NULL);
            }
        }
    }
    return NULL;
}

// =========================================================================
// Fast RGBA8 Compositor (Matches web/cfl.html smooth organ palette 1:1!)
// =========================================================================
static void ensure_comp_buffers(int N) {
    if (g_comp_N == N) return;
    free(g_cCore); free(g_cProp); free(g_cShell); free(g_cEye);
    free(g_cGland); free(g_cPred); free(g_cGang); free(g_cTox); free(g_cFin); free(g_cTent); free(g_cM); free(g_cLin);
    size_t tot = (size_t)N * (size_t)N;
    g_cCore  = calloc(tot, sizeof(float));
    g_cProp  = calloc(tot, sizeof(float));
    g_cShell = calloc(tot, sizeof(float));
    g_cEye   = calloc(tot, sizeof(float));
    g_cGland = calloc(tot, sizeof(float));
    g_cPred  = calloc(tot, sizeof(float));
    g_cGang  = calloc(tot, sizeof(float));
    g_cTox   = calloc(tot, sizeof(float));
    g_cFin   = calloc(tot, sizeof(float));
    g_cTent  = calloc(tot, sizeof(float));
    g_cM     = calloc(tot, sizeof(float));
    g_cLin   = calloc(tot, sizeof(float));
    g_comp_N = N;
}

typedef struct {
    int   lens;       // 0=Organ Anatomy, 1=Chemical Cascade, 2=Reef & Biomes, 3=Lineage Clones
    int   crisp;      // 0=Smooth Classic default (OFF), 1=Crisp
    float op_food;    // [0..1]
    float op_reef;    // [0..1]
    float op_biome;   // [0..1]
    int   half_res;   // 0=native N, 1=N/2 (for ultra-low-bandwidth remote SSH)
    int   compress;   // 0=raw RGBA8, 1=zlib deflate
} RenderOpts;

// Binary packet header (164 bytes fixed, little-endian scalars)
typedef struct {
    char     magic[8];          // "CFLV1\0\0\0"
    uint32_t step;
    uint32_t sim_N;
    uint32_t img_N;
    uint32_t fmt;               // 0=raw RGBA8, 1=zlib deflate RGBA8
    uint32_t img_bytes;
    uint32_t n_orgs;
    uint32_t sel_json_bytes;
    uint32_t run_mode;
    uint32_t backend_id;
    uint32_t total_births;
    uint32_t total_mitosis;
    uint32_t total_kills;
    uint32_t max_gen;
    uint32_t seed;
    float    total_mass;
    float    mean_C;
    float    mean_H;
    float    mean_v;
    float    mat_pct;
    float    rf_pct;
    float    mean_F0;
    float    mean_F1;
    float    mean_Fdet;
    float    steps_per_sec;
    float    comp_ms;
    float    rel_dE;
    uint32_t organ_pct_x10[5];  // P, S, E, Gl, Brn+
    uint32_t guild_cnt[6];      // 01, 1d, 0d, dH, Pr, Rf
    uint32_t max_C;
    uint32_t max_orgs;
} CflLiveHeader;
_Static_assert(sizeof(CflLiveHeader) == 164, "CflLiveHeader ABI must be 164 bytes");

// Compact per-organism entry (44 bytes) for click-to-inspect & smooth Follow camera
typedef struct {
    int32_t  id;
    int32_t  founder_id;
    int32_t  generation;
    uint16_t n_ch;
    uint16_t n_hidden;
    int16_t  primary_rx;        // -1 if no gland, else 0..5
    uint16_t flags;             // bit0=prop, bit1=shell, bit2=eye, bit3=pred, bit4=reef, bit5=ganglion
    float    com_wx;
    float    com_wy;
    float    heading_x;
    float    heading_y;
    float    mass;
    float    speed;
} CflLiveOrgSummary;
_Static_assert(sizeof(CflLiveOrgSummary) == 44, "CflLiveOrgSummary ABI must be 44 bytes");

static const char *organ_type_str(CflOrganType t) {
    switch (t) {
        case ORG_CORE:      return "Core";
        case ORG_PROPULSOR: return "Propulsor";
        case ORG_SHELL:     return "Shell";
        case ORG_EYESPOT:   return "EyeSpot";
        case ORG_GLAND:     return "Gland";
        case ORG_GANGLION:  return "Ganglion";
        case ORG_TOXIN:     return "Toxin";
        case ORG_FIN:       return "Fin";
        case ORG_TENTACLE:  return "Tentacle";
        default:            return "Unknown";
    }
}

static const char *gland_rx_str(int rx) {
    static const char *names[6] = {"01 (F0->F1)", "1d (F1->Fdet)", "0d (F0->H)", "dH (Fdet->H)", "Pr (Predator)", "Rf (Reef)"};
    return (rx >= 0 && rx < 6) ? names[rx] : "none";
}

static size_t format_selected_org_json(const CflWorld *w, int sel_id, char *out, size_t cap) {
    if (sel_id <= 0 || !w) return 0;
    const CflOrg *o = NULL;
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive && w->orgs[i].id == sel_id) { o = &w->orgs[i]; break; }
    }
    if (!o) return 0;

    size_t pos = 0;
    double tot_m = cfl_org_mass(o);
    // Compute EyeSpot optics & live synaptic drive into hidden layer H
    double m_eye = 0.0;
    for (int c = 1; c < o->genome.n_ch; c++) {
        if (o->organ_expressed[c] && o->genome.organs[c].type == ORG_EYESPOT) m_eye += cfl_org_ch_mass(o, c);
    }
    float hs = (w->p.hd_scale > 0.5f) ? w->p.hd_scale : 1.0f;
    float hs2 = hs * hs;
    float R_eye = 0.0f;
    int has_eye = (m_eye > 0.5 * (double)hs2 && o->has_heading) ? 1 : 0;
    if (has_eye) {
        int N = w->p.N, maskN = N - 1;
        int eix = ((int)roundf(o->eye_com_wx)) & maskN;
        int eiy = ((int)roundf(o->eye_com_wy)) & maskN;
        int ewi = eiy * N + eix;
        float biome_opt = w->p.enable_biomes ? (1.0f - 0.65f * w->w_trench[ewi]) : 1.0f;
        float b_ex      = w->p.enable_reef   ? fmaxf(0.0f, w->B[ewi] - w->p.B_wall_thresh) : 0.0f;
        float reef_occ  = 1.0f / (1.0f + 3.0f * b_ex);
        R_eye = w->p.eye_R_max * ((float)m_eye / ((float)m_eye + 2.5f * hs2)) * biome_opt * reef_occ;
    }
    float eye_w = 0.0f, eye_drv = 0.0f, all_drv = 0.0f;
    int H_cnt = o->genome.brain.n_hidden;
    for (int h = 0; h < H_cnt; h++) {
        float ed = 0.0f, ad = 0.0f;
        for (int j = 0; j < CFL_N_IN; j++) {
            float wv = o->genome.brain.W_in[h][j];
            ad += fabsf(wv * o->nn_in[j]);
            if (j >= 9 && j <= 13) {
                eye_w += fabsf(wv);
                ed += wv * o->nn_in[j];
            }
        }
        eye_drv += fabsf(ed);
        all_drv += ad;
    }
    float eye_share = (all_drv > 1e-4f) ? clamp01(eye_drv / all_drv) : 0.0f;

    pos += (size_t)snprintf(out + pos, cap - pos,
        "{\"id\":%d,\"parent_id\":%d,\"founder_id\":%d,\"gen\":%d,\"age\":%d,"
        "\"mass\":%.2f,\"peak_mass\":%.2f,\"speed\":%.4f,\"wx\":%.2f,\"wy\":%.2f,"
        "\"hx\":%.3f,\"hy\":%.3f,\"pain\":%.3f,"
        "\"R\":%.2f,\"flow_scale\":%.2f,\"rep_scale\":%.2f,\"theta_A\":%.3f,\"kin\":[%.3f,%.3f],"
        "\"eye\":{\"has\":%d,\"wx\":%.2f,\"wy\":%.2f,\"R\":%.1f,\"w\":%.2f,\"drv\":%.2f,\"share\":%.2f,"
        "\"in\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]},"
        "\"n_ch\":%d,\"n_hidden\":%d,\"nn_out\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"nn_state\":[",
        o->id, o->parent_id, o->founder_id, o->generation, o->age,
        tot_m, o->peak_mass, o->last_speed, o->com_wx, o->com_wy,
        o->heading_x, o->heading_y, o->pain_accum,
        o->genome.R, o->genome.flow_scale, o->genome.rep_scale, o->genome.theta_A,
        o->genome.kin_tag[0], o->genome.kin_tag[1],
        has_eye, o->eye_com_wx, o->eye_com_wy, R_eye, eye_w, eye_drv, eye_share,
        o->nn_in[9], o->nn_in[10], o->nn_in[11], o->nn_in[12], o->nn_in[13], o->nn_in[17],
        o->genome.n_ch, o->genome.brain.n_hidden,
        o->nn_out[0], o->nn_out[1], o->nn_out[2], o->nn_out[3], o->nn_out[4], o->nn_out[5]);

    int H = o->genome.brain.n_hidden;
    for (int h = 0; h < H && pos + 32 < cap; h++) {
        pos += (size_t)snprintf(out + pos, cap - pos, "%s%.3f", h ? "," : "", o->nn_state[h]);
    }
    pos += (size_t)snprintf(out + pos, cap - pos, "],\"tau\":[");
    for (int h = 0; h < H && pos + 32 < cap; h++) {
        pos += (size_t)snprintf(out + pos, cap - pos, "%s%.2f", h ? "," : "", o->genome.brain.tau[h]);
    }
    pos += (size_t)snprintf(out + pos, cap - pos, "],\"organs\":[");
    for (int c = 0; c < o->genome.n_ch && pos + 220 < cap; c++) {
        const CflOrganSpec *os = &o->genome.organs[c];
        double cm = cfl_org_ch_mass(o, c);
        pos += (size_t)snprintf(out + pos, cap - pos,
            "%s{\"c\":%d,\"type\":\"%s\",\"rx\":\"%s\",\"rx_id\":%d,\"expr\":%d,"
            "\"tf\":%.2f,\"m\":%.1f,\"rings\":%d,\"Rr\":%.2f,\"mu\":%.3f,\"sig\":%.3f,\"h\":%.2f,"
            "\"a1\":%.2f,\"a2\":%.2f,\"hb\":%.2f,\"hp\":%.2f}",
            c ? "," : "", c, organ_type_str(os->type),
            (os->type == ORG_GLAND) ? gland_rx_str(os->gland_rx) : "",
            (os->type == ORG_GLAND) ? os->gland_rx : -1,
            o->organ_expressed[c] ? 1 : 0,
            os->target_frac, cm, os->k_self.n_rings, os->k_self.R_rel,
            os->k_self.mu, os->k_self.sigma, os->k_self.h,
            os->asym_a1, os->asym_a2, os->h_bilat, os->h_from_prop);
    }
    pos += (size_t)snprintf(out + pos, cap - pos, "]}");
    return pos;
}

static size_t build_live_frame(int sel_id, const RenderOpts *ro) {
    double t0 = now_sec();
    pthread_mutex_lock(&g_comp_mtx);

    CflLiveHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "CFLV1\0\0\0", 8);

    CflLiveOrgSummary org_list[CFL_MAX_ORGS];
    uint32_t n_orgs = 0;
    char sel_json[8192];
    size_t sel_json_len = 0;

    // 1. Short lock on g_sim_mtx: scatter organ fields, summary table, and selected org JSON
    sim_lock_http();
    const CflWorld *w = g_world;
    if (!w) {
        pthread_mutex_unlock(&g_sim_mtx);
        pthread_mutex_unlock(&g_comp_mtx);
        return 0;
    }

    int N = w->p.N, tot = N * N, T = CFL_TILE_SIZE, maskN = N - 1;
    ensure_comp_buffers(N);
    memset(g_cCore,  0, (size_t)tot * sizeof(float));
    memset(g_cProp,  0, (size_t)tot * sizeof(float));
    memset(g_cShell, 0, (size_t)tot * sizeof(float));
    memset(g_cEye,   0, (size_t)tot * sizeof(float));
    memset(g_cGland, 0, (size_t)tot * sizeof(float));
    memset(g_cPred,  0, (size_t)tot * sizeof(float));
    memset(g_cGang,  0, (size_t)tot * sizeof(float));
    memset(g_cTox,   0, (size_t)tot * sizeof(float));
    memset(g_cFin,   0, (size_t)tot * sizeof(float));
    memset(g_cTent,  0, (size_t)tot * sizeof(float));
    memset(g_cM,     0, (size_t)tot * sizeof(float));
    memset(g_cLin,   0, (size_t)tot * sizeof(float));

    double m_sum = 0.0, c_sum = 0.0, h_sum = 0.0, v_sum = 0.0;
    uint32_t max_gen = 0, max_C = 0;
    uint32_t n_prop = 0, n_sh = 0, n_eye = 0, n_gl = 0, n_brn = 0;
    uint32_t guild_cnt[6] = {0, 0, 0, 0, 0, 0};

    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;

        double om = 0.0;
        bool hp = false, hs = false, he = false, hg = false, hpr = false, hrf = false, hgn = false, htx = false, hfn = false, htn = false;
        bool has_rx[6] = {false, false, false, false, false, false};
        int primary_rx = -1;
        float best_rx_tf = -1.0f;

        for (int c = 0; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c] || !o->A[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            int rx = o->genome.organs[c].gland_rx;
            if (tp == ORG_PROPULSOR) hp = true;
            else if (tp == ORG_SHELL) hs = true;
            else if (tp == ORG_EYESPOT) he = true;
            else if (tp == ORG_GANGLION) hgn = true;
            else if (tp == ORG_TOXIN) htx = true;
            else if (tp == ORG_FIN) hfn = true;
            else if (tp == ORG_TENTACLE) htn = true;
            else if (tp == ORG_GLAND) {
                hg = true;
                if (rx >= 0 && rx < 6) {
                    has_rx[rx] = true;
                    if (rx == RX_PRED) hpr = true;
                    if (rx == RX_REEF) hrf = true;
                    if (o->genome.organs[c].target_frac > best_rx_tf) {
                        best_rx_tf = o->genome.organs[c].target_frac;
                        primary_rx = rx;
                    }
                }
            }

            float *dst = (tp == ORG_CORE) ? g_cCore :
                         (tp == ORG_PROPULSOR) ? g_cProp :
                         (tp == ORG_SHELL) ? g_cShell :
                         (tp == ORG_EYESPOT) ? g_cEye :
                         (tp == ORG_GANGLION) ? g_cGang :
                         (tp == ORG_TOXIN) ? g_cTox :
                         (tp == ORG_FIN) ? g_cFin :
                         (tp == ORG_TENTACLE) ? g_cTent : g_cGland;
            bool is_pred_gl = (tp == ORG_GLAND && rx == RX_PRED);
            float lin_v = (float)((o->founder_id * 37) % 97 + 1) / 98.0f;

            const float *ac = o->A[c];
            int ox = o->ox, oy = o->oy;
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                int wrow = wy * N;
                const float *arow = ac + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = arow[tx];
                    if (a <= 1e-6f) continue;
                    om += (double)a;
                    int wi = wrow + ((ox + tx) & maskN);
                    dst[wi] += a;
                    if (is_pred_gl) g_cPred[wi] += a;
                    if (a > g_cM[wi]) g_cLin[wi] = lin_v;
                    g_cM[wi] += a;
                }
            }
        }

        if ((uint32_t)o->generation > max_gen) max_gen = (uint32_t)o->generation;
        if ((uint32_t)o->genome.n_ch > max_C)  max_C   = (uint32_t)o->genome.n_ch;
        m_sum += om;
        c_sum += (double)o->genome.n_ch;
        h_sum += (double)o->genome.brain.n_hidden;
        v_sum += (double)o->last_speed;
        if (hp) n_prop++;
        if (hs) n_sh++;
        if (he) n_eye++;
        if (hg) n_gl++;
        if (o->genome.brain.n_hidden > CFL_BASE_H) n_brn++;
        for (int r = 0; r < 6; r++) if (has_rx[r]) guild_cnt[r]++;

        if (n_orgs < CFL_MAX_ORGS) {
            uint16_t flg = (hp ? 1u : 0u) | (hs ? 2u : 0u) | (he ? 4u : 0u) | (hpr ? 8u : 0u) | (hrf ? 16u : 0u) | (hgn ? 32u : 0u) | (htx ? 64u : 0u) | (hfn ? 128u : 0u) | (htn ? 256u : 0u);
            org_list[n_orgs++] = (CflLiveOrgSummary){
                o->id, o->founder_id, o->generation,
                (uint16_t)o->genome.n_ch, (uint16_t)o->genome.brain.n_hidden,
                (int16_t)primary_rx, flg,
                o->com_wx, o->com_wy, o->heading_x, o->heading_y,
                (float)om, o->last_speed
            };
        }
    }

    sel_json_len = format_selected_org_json(w, sel_id, sel_json, sizeof(sel_json));

    // Composite RGBA8 right here while reading world chemical/reef/biome arrays (fast ~1.5ms pass!)
    int ds = (ro->half_res && N >= 512) ? 2 : 1;
    int img_N = N / ds;
    size_t rgba_bytes = (size_t)img_N * (size_t)img_N * 4u;
    if (rgba_bytes > g_rgba_cap) {
        free(g_rgba_buf);
        g_rgba_buf = malloc(rgba_bytes);
        g_rgba_cap = rgba_bytes;
    }

    double f0_s = 0.0, f1_s = 0.0, fd_s = 0.0;
    int mat_px = 0, rf_px = 0;
    for (int i = 0; i < tot; i++) {
        f0_s += (double)w->F0[i];
        f1_s += (double)w->F1[i];
        fd_s += (double)w->Fdet[i];
        float b = w->B[i];
        if (b >= 0.05f) mat_px++;
        if (b >= 0.35f) rf_px++;
    }

    const int lens = ro->lens;
    const int crisp = ro->crisp;
    const float op_food  = clamp01(ro->op_food);
    const float op_reef  = clamp01(ro->op_reef);
    const float op_biome = clamp01(ro->op_biome);
    const float inv_ds2  = 1.0f / (float)(ds * ds);

    for (int y = 0; y < img_N; y++) {
        uint8_t *out_row = g_rgba_buf + (size_t)y * (size_t)img_N * 4u;
        for (int x = 0; x < img_N; x++) {
            float core = 0, prop = 0, shell = 0, eye = 0, gland = 0, pred = 0, gang = 0, tox = 0, fin = 0, tent = 0, lin = 0;
            float f0 = 0, f1 = 0, fdet = 0, reef = 0, plume = 0, bioZ = 0;
            if (ds == 1) {
                int wi = y * N + x;
                core  = clamp01(g_cCore[wi]  / 2.5f);
                prop  = clamp01(g_cProp[wi]  / 2.5f);
                shell = clamp01(g_cShell[wi] / 2.0f);
                eye   = clamp01(g_cEye[wi]   / 1.5f);
                gland = clamp01(g_cGland[wi] / 2.0f);
                pred  = clamp01(g_cPred[wi]  / 2.0f);
                gang  = clamp01(g_cGang[wi]  / 1.5f);
                tox   = clamp01(g_cTox[wi]   / 1.5f);
                fin   = clamp01(g_cFin[wi]   / 1.5f);
                tent  = clamp01(g_cTent[wi]  / 1.5f);
                lin   = g_cLin[wi];
                f0    = clamp01(w->F0[wi]);
                f1    = clamp01(w->F1[wi]);
                fdet  = clamp01(w->Fdet[wi]);
                reef  = clamp01(w->B[wi]);
                plume = clamp01(w->T[wi] * 2.0f);
                bioZ  = clamp01(0.5f * w->w_gyre[wi] + w->w_shallows[wi]);
            } else {
                float max_m = -1.0f;
                for (int dy = 0; dy < ds; dy++) {
                    int wrow = (y * ds + dy) * N + x * ds;
                    for (int dx = 0; dx < ds; dx++) {
                        int wi = wrow + dx;
                        core  += g_cCore[wi];
                        prop  += g_cProp[wi];
                        shell += g_cShell[wi];
                        eye   += g_cEye[wi];
                        gland += g_cGland[wi];
                        pred  += g_cPred[wi];
                        gang  += g_cGang[wi];
                        tox   += g_cTox[wi];
                        fin   += g_cFin[wi];
                        tent  += g_cTent[wi];
                        f0    += w->F0[wi];
                        f1    += w->F1[wi];
                        fdet  += w->Fdet[wi];
                        reef  += w->B[wi];
                        plume += w->T[wi];
                        bioZ  += 0.5f * w->w_gyre[wi] + w->w_shallows[wi];
                        if (g_cM[wi] > max_m) { max_m = g_cM[wi]; lin = g_cLin[wi]; }
                    }
                }
                core  = clamp01(core  * inv_ds2 / 2.5f);
                prop  = clamp01(prop  * inv_ds2 / 2.5f);
                shell = clamp01(shell * inv_ds2 / 2.0f);
                eye   = clamp01(eye   * inv_ds2 / 1.5f);
                gland = clamp01(gland * inv_ds2 / 2.0f);
                pred  = clamp01(pred  * inv_ds2 / 2.0f);
                gang  = clamp01(gang  * inv_ds2 / 1.5f);
                tox   = clamp01(tox   * inv_ds2 / 1.5f);
                fin   = clamp01(fin   * inv_ds2 / 1.5f);
                tent  = clamp01(tent  * inv_ds2 / 1.5f);
                f0    = clamp01(f0    * inv_ds2);
                f1    = clamp01(f1    * inv_ds2);
                fdet  = clamp01(fdet  * inv_ds2);
                reef  = clamp01(reef  * inv_ds2);
                plume = clamp01(plume * inv_ds2 * 2.0f);
                bioZ  = clamp01(bioZ  * inv_ds2);
            }

            float bodyM = core + prop + shell + eye + gland + gang + tox + fin + tent;
            float r = 0.015f, g = 0.025f, b = 0.042f;

            if (lens == 0) {
                // Organ Anatomy (1:1 match with web/cfl.html smooth bioluminescent palette!)
                if (op_biome > 0.01f) {
                    float t1 = smoothstepf(0.15f, 0.50f, bioZ);
                    float t2 = smoothstepf(0.50f, 0.85f, bioZ);
                    float br = (0.015f + (0.018f - 0.015f) * t1); br += (0.020f - br) * t2;
                    float bg = (0.018f + (0.032f - 0.018f) * t1); bg += (0.045f - bg) * t2;
                    float bb = (0.045f + (0.055f - 0.045f) * t1); bb += (0.052f - bb) * t2;
                    r += (br - r) * op_biome;
                    g += (bg - g) * op_biome;
                    b += (bb - b) * op_biome;
                }
                if (op_food > 0.01f) {
                    float fp = (f0 > 0.001f) ? (0.28f * sqrtf(f0) + 0.72f * f0) : 0.0f;
                    r += op_food * (0.04f * fp + 0.04f * f1 * 0.45f + 0.14f * fdet * 0.35f);
                    g += op_food * (0.30f * fp + 0.12f * f1 * 0.45f + 0.08f * fdet * 0.35f);
                    b += op_food * (0.20f * fp + 0.22f * f1 * 0.45f + 0.02f * fdet * 0.35f);
                }
                if (op_reef > 0.01f && reef > 0.02f) {
                    float rVis = smoothstepf(0.03f, 0.70f, reef) * 0.85f * op_reef;
                    float rHi  = smoothstepf(0.35f, 0.85f, reef);
                    float rr = 0.42f + 0.30f * rHi;
                    float rg = 0.28f + 0.20f * rHi;
                    float rb = 0.14f + 0.08f * rHi;
                    r += (rr - r) * rVis;
                    g += (rg - g) * rVis;
                    b += (rb - b) * rVis;
                }
                if (plume > 0.015f) {
                    // Translucent diffusing chartreuse-indigo ink/toxin mist
                    float pVis = smoothstepf(0.015f, 0.70f, plume) * 0.55f;
                    r += (0.48f - r) * pVis;
                    g += (0.78f - g) * pVis;
                    b += (0.14f - b) * pVis;
                }
                if (bodyM > 0.012f) {
                    float nonPredGl = (gland > pred) ? (gland - pred) : 0.0f;
                    // Fast transcendental-free organ sharpening (~x^1.38 smooth, x^1.50 crisp)
                    float c_s = core * 1.15f,      p_s = prop * 1.35f,      s_s = shell * 1.55f;
                    float g_s = nonPredGl * 1.50f, pr_s = pred * 1.95f,     e_s = eye * 2.30f;
                    float gn_s = gang * 1.90f,     tx_s = tox * 1.90f,      fn_s = fin * 1.85f, tn_s = tent * 1.90f;
                    float wC  = (c_s  > 1e-4f) ? (crisp ? c_s  * sqrtf(c_s)  : c_s  * (0.25f + 0.75f * sqrtf(c_s)))  : 0.0f;
                    float wP  = (p_s  > 1e-4f) ? (crisp ? p_s  * sqrtf(p_s)  : p_s  * (0.25f + 0.75f * sqrtf(p_s)))  : 0.0f;
                    float wS  = (s_s  > 1e-4f) ? (crisp ? s_s  * sqrtf(s_s)  : s_s  * (0.25f + 0.75f * sqrtf(s_s)))  : 0.0f;
                    float wG  = (g_s  > 1e-4f) ? (crisp ? g_s  * sqrtf(g_s)  : g_s  * (0.25f + 0.75f * sqrtf(g_s)))  : 0.0f;
                    float wPr = (pr_s > 1e-4f) ? (crisp ? pr_s * sqrtf(pr_s) : pr_s * (0.25f + 0.75f * sqrtf(pr_s))) : 0.0f;
                    float wE  = (e_s  > 1e-4f) ? (crisp ? e_s  * sqrtf(e_s)  : e_s  * (0.25f + 0.75f * sqrtf(e_s)))  : 0.0f;
                    float wGn = (gn_s > 1e-4f) ? (crisp ? gn_s * sqrtf(gn_s) : gn_s * (0.25f + 0.75f * sqrtf(gn_s))) : 0.0f;
                    float wTx = (tx_s > 1e-4f) ? (crisp ? tx_s * sqrtf(tx_s) : tx_s * (0.25f + 0.75f * sqrtf(tx_s))) : 0.0f;
                    float wFn = (fn_s > 1e-4f) ? (crisp ? fn_s * sqrtf(fn_s) : fn_s * (0.25f + 0.75f * sqrtf(fn_s))) : 0.0f;
                    float wTn = (tn_s > 1e-4f) ? (crisp ? tn_s * sqrtf(tn_s) : tn_s * (0.25f + 0.75f * sqrtf(tn_s))) : 0.0f;
                    float invS = 1.0f / (wC + wP + wS + wG + wPr + wE + wGn + wTx + wFn + wTn + 1e-5f);
                    float hr = (0.08f*wC + 0.17f*wP + 1.00f*wS + 0.55f*wG + 1.00f*wPr + 1.00f*wE + 0.96f*wGn + 0.64f*wTx + 0.13f*wFn + 0.98f*wTn) * invS;
                    float hg = (0.85f*wC + 0.51f*wP + 0.72f*wS + 0.30f*wG + 0.14f*wPr + 1.00f*wE + 0.45f*wGn + 0.90f*wTx + 0.83f*wFn + 0.57f*wTn) * invS;
                    float hb = (0.64f*wC + 1.00f*wP + 0.11f*wS + 1.00f*wG + 0.21f*wPr + 1.00f*wE + 0.71f*wGn + 0.21f*wTx + 0.93f*wFn + 0.24f*wTn) * invS;

                    if (crisp) {
                        float fill = smoothstepf(0.045f, 0.115f, bodyM);
                        float hi   = smoothstepf(0.12f, 0.65f, bodyM);
                        float rim  = smoothstepf(0.045f, 0.095f, bodyM) * (1.0f - smoothstepf(0.105f, 0.19f, bodyM));
                        float or_ = hr * (0.55f + 0.55f * hi) + (hr * 0.55f + 0.43f) * rim * 0.55f;
                        float og_ = hg * (0.55f + 0.55f * hi) + (hg * 0.55f + 0.44f) * rim * 0.55f;
                        float ob_ = hb * (0.55f + 0.55f * hi) + (hb * 0.55f + 0.45f) * rim * 0.55f;
                        float eg  = smoothstepf(0.22f, 0.65f, eye) * 0.65f;
                        r += (clamp01(or_ + eg) - r) * fill;
                        g += (clamp01(og_ + eg) - g) * fill;
                        b += (clamp01(ob_ + eg) - b) * fill;
                    } else {
                        float wSum = wC + wP + wS + wG + wPr + wE + wGn + wTx + wFn + wTn;
                        float maxW = fmaxf(fmaxf(fmaxf(wC, wP), fmaxf(wS, wG)), fmaxf(fmaxf(wPr, wE), fmaxf(fmaxf(wGn, wTx), fmaxf(wFn, wTn))));
                        float seam = clamp01((wSum - maxW) / (maxW + 0.04f)) * smoothstepf(0.06f, 0.22f, bodyM);
                        float bm_c = clamp01(bodyM * 1.10f);
                        float lum  = 0.55f * sqrtf(bm_c) + 0.45f * bm_c;
                        float sc   = (0.28f + 0.88f * lum) * (1.0f - 0.18f * seam);
                        float eg   = smoothstepf(0.28f, 0.75f, eye) * 0.65f;
                        float al   = smoothstepf(0.015f, 0.14f, bodyM);
                        r += (clamp01(hr * sc + 0.98f * eg) - r) * al;
                        g += (clamp01(hg * sc + 0.96f * eg) - g) * al;
                        b += (clamp01(hb * sc + 1.00f * eg) - b) * al;
                    }
                }
            } else if (lens == 1) {
                // Chemical Cascade: dominance-weighted hues + soft shoulder (never washes out to white!)
                // F0 = Emerald Green, F1 = Electric Royal Blue, Fdet = Warm Amber-Orange
                float w0 = f0;
                float w1 = (f1   > 1e-4f) ? (0.30f * sqrtf(f1)   + 0.70f * f1)   : 0.0f;
                float wd = (fdet > 1e-4f) ? (0.25f * sqrtf(fdet) + 0.75f * fdet) : 0.0f;
                float csum = w0 + w1 + wd;
                r = 0.012f; g = 0.018f; b = 0.028f;
                if (csum > 1e-4f) {
                    // Sharpen dominant chemical slightly so F1 wakes stay vivid blue inside F0 wisps
                    float p0 = w0 * w0, p1 = (w1 * 1.25f) * (w1 * 1.25f), pd = (wd * 1.20f) * (wd * 1.20f);
                    float invP = 1.0f / (p0 + p1 + pd + 1e-6f);
                    float hr = (0.04f * p0 + 0.16f * p1 + 0.96f * pd) * invP;
                    float hg = (0.76f * p0 + 0.24f * p1 + 0.42f * pd) * invP;
                    float hb = (0.24f * p0 + 1.00f * p1 + 0.04f * pd) * invP;
                    float lum = 0.88f * (csum / (0.55f + csum));
                    r += hr * lum;
                    g += hg * lum;
                    b += hb * lum;
                }
                if (plume > 0.015f) {
                    float pv = smoothstepf(0.015f, 0.65f, plume) * 0.72f;
                    r += (0.64f - r) * pv; g += (0.92f - g) * pv; b += (0.18f - b) * pv;
                }
                float rv = smoothstepf(0.25f, 0.85f, reef) * 0.28f;
                r += (0.75f - r) * rv; g += (0.64f - g) * rv; b += (0.42f - b) * rv;
                float edge = smoothstepf(0.04f, 0.25f, bodyM) * 0.24f;
                r += (0.95f - r) * edge; g += (0.97f - g) * edge; b += (1.00f - b) * edge;
            } else if (lens == 2) {
                // Reef & Biomes
                float t1 = smoothstepf(0.15f, 0.50f, bioZ);
                float t2 = smoothstepf(0.50f, 0.85f, bioZ);
                r = 0.06f + (0.05f - 0.06f)*t1; r += (0.08f - r)*t2;
                g = 0.07f + (0.22f - 0.07f)*t1; g += (0.32f - g)*t2;
                b = 0.24f + (0.36f - 0.24f)*t1; b += (0.28f - b)*t2;
                float m1 = smoothstepf(0.02f, 0.35f, reef);
                r += (0.85f - r)*m1; g += (0.58f - g)*m1; b += (0.16f - b)*m1;
                float m2 = smoothstepf(0.35f, 0.80f, reef);
                r += (1.00f - r)*m2; g += (0.88f - g)*m2; b += (0.65f - b)*m2;
                float bv = smoothstepf(0.03f, 0.20f, bodyM) * 0.65f;
                r += (0.25f - r)*bv; g += (0.95f - g)*bv; b += (0.90f - b)*bv;
            } else {
                // Lineage Clones
                r = 0.015f + 0.03f * f0; g = 0.02f + 0.08f * f0; b = 0.03f + 0.05f * f0;
                if (bodyM > 0.015f) {
                    float hr, hg, hb;
                    hsv2rgb_f(lin, 0.82f, 0.95f, &hr, &hg, &hb);
                    float al = smoothstepf(0.02f, 0.16f, bodyM);
                    float lum = 0.45f + 0.65f * smoothstepf(0.10f, 0.60f, bodyM);
                    r += (clamp01(hr * lum) - r) * al;
                    g += (clamp01(hg * lum) - g) * al;
                    b += (clamp01(hb * lum) - b) * al;
                }
            }

            uint8_t qmask = ro->compress ? (ro->half_res ? 0xF8u : 0xFCu) : 0xFFu;
            out_row[x * 4 + 0] = (uint8_t)(clamp01(r) * 255.0f + 0.5f) & qmask;
            out_row[x * 4 + 1] = (uint8_t)(clamp01(g) * 255.0f + 0.5f) & qmask;
            out_row[x * 4 + 2] = (uint8_t)(clamp01(b) * 255.0f + 0.5f) & qmask;
            out_row[x * 4 + 3] = 255;
        }
    }

    double inv_n = (n_orgs > 0) ? (1.0 / (double)n_orgs) : 0.0;
    hdr.step          = (uint32_t)w->step_count;
    hdr.sim_N         = (uint32_t)N;
    hdr.img_N         = (uint32_t)img_N;
    hdr.n_orgs        = n_orgs;
    hdr.sel_json_bytes = (uint32_t)sel_json_len;
    hdr.run_mode      = (uint32_t)g_run_mode;
    hdr.backend_id    = (uint32_t)g_backend_id;
    hdr.total_births  = (uint32_t)w->total_births;
    hdr.total_mitosis = (uint32_t)w->total_mitosis;
    hdr.total_kills   = (uint32_t)w->total_kills;
    hdr.max_gen       = max_gen;
    hdr.seed          = w->p.seed;
    hdr.total_mass    = (float)m_sum;
    hdr.mean_C        = (float)(c_sum * inv_n);
    hdr.mean_H        = (float)(h_sum * inv_n);
    hdr.mean_v        = (float)(v_sum * inv_n);
    hdr.mat_pct       = 100.0f * (float)mat_px / (float)tot;
    hdr.rf_pct        = 100.0f * (float)rf_px  / (float)tot;
    hdr.mean_F0       = (float)(f0_s / (double)tot);
    hdr.mean_F1       = (float)(f1_s / (double)tot);
    hdr.mean_Fdet     = (float)(fd_s / (double)tot);
    hdr.steps_per_sec = (float)g_steps_per_sec;
    hdr.rel_dE        = (float)cfl_ledger_rel_err(w);
    hdr.organ_pct_x10[0] = (uint32_t)lround(1000.0 * (double)n_prop * inv_n);
    hdr.organ_pct_x10[1] = (uint32_t)lround(1000.0 * (double)n_sh   * inv_n);
    hdr.organ_pct_x10[2] = (uint32_t)lround(1000.0 * (double)n_eye  * inv_n);
    hdr.organ_pct_x10[3] = (uint32_t)lround(1000.0 * (double)n_gl   * inv_n);
    hdr.organ_pct_x10[4] = (uint32_t)lround(1000.0 * (double)n_brn  * inv_n);
    for (int k = 0; k < 6; k++) hdr.guild_cnt[k] = guild_cnt[k];
    hdr.max_C    = max_C;
    hdr.max_orgs = (uint32_t)w->max_orgs;

    // Release sim lock BEFORE optional zlib compression so GPU keeps stepping!
    pthread_mutex_unlock(&g_sim_mtx);

    const uint8_t *img_src = g_rgba_buf;
    size_t img_len = rgba_bytes;
    hdr.fmt = 0;

    if (ro->compress) {
        uLongf zbound = compressBound((uLong)rgba_bytes);
        if (zbound > g_z_cap) {
            free(g_z_buf);
            g_z_buf = malloc((size_t)zbound);
            g_z_cap = (size_t)zbound;
        }
        uLongf zlen = zbound;
        if (compress2(g_z_buf, &zlen, g_rgba_buf, (uLong)rgba_bytes, Z_BEST_SPEED) == Z_OK) {
            img_src = g_z_buf;
            img_len = (size_t)zlen;
            hdr.fmt = 1;
        }
    }
    hdr.img_bytes = (uint32_t)img_len;
    hdr.comp_ms   = (float)((now_sec() - t0) * 1000.0);

    size_t org_bytes = (size_t)n_orgs * sizeof(CflLiveOrgSummary);
    size_t total_pkt = sizeof(CflLiveHeader) + org_bytes + sel_json_len + img_len;
    if (total_pkt > g_pkt_cap) {
        free(g_pkt_buf);
        g_pkt_buf = malloc(total_pkt);
        g_pkt_cap = total_pkt;
    }

    uint8_t *dst = g_pkt_buf;
    memcpy(dst, &hdr, sizeof(hdr));               dst += sizeof(hdr);
    if (org_bytes > 0) { memcpy(dst, org_list, org_bytes); dst += org_bytes; }
    if (sel_json_len > 0) { memcpy(dst, sel_json, sel_json_len); dst += sel_json_len; }
    memcpy(dst, img_src, img_len);

    pthread_mutex_unlock(&g_comp_mtx);
    return total_pkt;
}

// =========================================================================
// HTTP Helpers (Zero Dependencies)
// =========================================================================
static void load_html_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz > 0) {
        free(g_html_cache);
        g_html_cache = malloc((size_t)sz + 1);
        g_html_len = fread(g_html_cache, 1, (size_t)sz, f);
        g_html_cache[g_html_len] = '\0';
    }
    fclose(f);
}

static bool get_query_param(const char *qs, const char *key, char *out, size_t out_sz) {
    if (!qs) return false;
    size_t klen = strlen(key);
    const char *p = qs;
    while (*p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1;
            size_t i = 0;
            while (v[i] && v[i] != '&' && v[i] != ' ' && i + 1 < out_sz) {
                out[i] = v[i];
                i++;
            }
            out[i] = '\0';
            return true;
        }
        const char *amp = strchr(p, '&');
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

static void send_all(int fd, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        sent += (size_t)n;
    }
}

static void send_response(int fd, const char *status, const char *ctype, const void *body, size_t len) {
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Cache-Control: no-store\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, ctype, len);
    send_all(fd, hdr, (size_t)hlen);
    if (len > 0 && body) send_all(fd, body, len);
}

static void handle_client(int fd) {
    char req[4096];
    ssize_t n = recv(fd, req, sizeof(req) - 1, 0);
    if (n <= 0) return;
    req[n] = '\0';

    char method[16] = {0}, target[1024] = {0};
    if (sscanf(req, "%15s %1023s", method, target) != 2) return;
    char *qmark = strchr(target, '?');
    char *qs = NULL;
    if (qmark) { *qmark = '\0'; qs = qmark + 1; }

    if (strcmp(target, "/") == 0 || strcmp(target, "/index.html") == 0 || strcmp(target, "/cfl_live.html") == 0) {
        load_html_file("web/cfl_live.html");
        if (g_html_cache) {
            send_response(fd, "200 OK", "text/html; charset=utf-8", g_html_cache, g_html_len);
        } else {
            const char *msg = "Missing web/cfl_live.html";
            send_response(fd, "404 Not Found", "text/plain", msg, strlen(msg));
        }
        return;
    }

    if (strcmp(target, "/api/info") == 0) {
        char resp[512];
        sim_lock_http();
        snprintf(resp, sizeof(resp),
            "{\"ok\":true,\"backend\":\"%s\",\"backend_id\":%d,\"N\":%d,\"max_orgs\":%d,"
            "\"step\":%d,\"seed\":%u,\"mode\":%d,\"sps\":%.2f,\"step_ms\":%.2f}",
            g_backend_name, g_backend_id,
            g_world ? g_world->p.N : 0, g_world ? g_world->max_orgs : 0,
            g_world ? g_world->step_count : 0, g_world ? g_world->p.seed : 0u,
            (int)g_run_mode, g_steps_per_sec, g_last_step_ms);
        pthread_mutex_unlock(&g_sim_mtx);
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    if (strcmp(target, "/api/frame") == 0) {
        char val[64];
        int sel_id = 0;
        RenderOpts ro = { .lens = 0, .crisp = 0, .op_food = 1.0f, .op_reef = 1.0f, .op_biome = 1.0f, .half_res = 0, .compress = 0 };
        if (get_query_param(qs, "sel",   val, sizeof(val))) sel_id = atoi(val);
        if (get_query_param(qs, "lens",  val, sizeof(val))) ro.lens = atoi(val);
        if (get_query_param(qs, "crisp", val, sizeof(val))) ro.crisp = atoi(val) ? 1 : 0;
        if (get_query_param(qs, "food",  val, sizeof(val))) ro.op_food = (float)atof(val);
        if (get_query_param(qs, "reef",  val, sizeof(val))) ro.op_reef = (float)atof(val);
        if (get_query_param(qs, "biome", val, sizeof(val))) ro.op_biome = (float)atof(val);
        if (get_query_param(qs, "half",  val, sizeof(val))) ro.half_res = atoi(val) ? 1 : 0;
        if (get_query_param(qs, "fmt",   val, sizeof(val))) ro.compress = (strcmp(val, "zlib") == 0) ? 1 : 0;

        size_t flen = build_live_frame(sel_id, &ro);
        if (flen > 0) {
            pthread_mutex_lock(&g_comp_mtx);
            send_response(fd, "200 OK", "application/octet-stream", g_pkt_buf, flen);
            pthread_mutex_unlock(&g_comp_mtx);
        } else {
            const char *err = "No active world";
            send_response(fd, "503 Service Unavailable", "text/plain", err, strlen(err));
        }
        return;
    }

    if (strcmp(target, "/api/control") == 0) {
        char val[64];
        sim_lock_http();
        if (get_query_param(qs, "mode", val, sizeof(val))) {
            if (strcmp(val, "pause") == 0)      { g_run_mode = RUN_PAUSE; }
            else if (strcmp(val, "slow") == 0)  { g_run_mode = RUN_SLOW;  g_target_sps = 20; }
            else if (strcmp(val, "med") == 0)   { g_run_mode = RUN_MED;   g_target_sps = 120; }
            else if (strcmp(val, "turbo") == 0) { g_run_mode = RUN_TURBO; g_target_sps = 400; }
            else if (strcmp(val, "max") == 0)   { g_run_mode = RUN_MAX;   g_target_sps = 0; }
        }
        if (get_query_param(qs, "sps", val, sizeof(val))) {
            int sps = atoi(val);
            if (sps > 0) g_target_sps = sps;
        }
        if (get_query_param(qs, "step", val, sizeof(val))) {
            int nst = atoi(val);
            if (nst > 0 && nst <= 100) {
                g_run_mode = RUN_PAUSE;
                g_single_steps_queued += nst;
            }
        }
        if (get_query_param(qs, "metal", val, sizeof(val))) {
            bool want = (atoi(val) != 0);
            if (want != g_use_metal_pref) {
                g_use_metal_pref = want;
                init_backend_locked();
            }
        }
        char resp[256];
        snprintf(resp, sizeof(resp), "{\"ok\":true,\"mode\":%d,\"sps\":%d,\"backend\":\"%s\"}",
                 (int)g_run_mode, g_target_sps, g_backend_name);
        pthread_mutex_unlock(&g_sim_mtx);
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    if (strcmp(target, "/api/reset") == 0) {
        char val[64];
        int N = g_world ? g_world->p.N : 256;
        int max_orgs = 0;
        unsigned int seed = 0;
        bool swimmer = g_swimmer_founder;
        if (get_query_param(qs, "N", val, sizeof(val))) N = atoi(val);
        if (get_query_param(qs, "max_orgs", val, sizeof(val))) max_orgs = atoi(val);
        if (get_query_param(qs, "seed", val, sizeof(val)) && val[0]) seed = (unsigned int)strtoul(val, NULL, 10);
        if (get_query_param(qs, "founder", val, sizeof(val))) swimmer = (strcmp(val, "cell") != 0);

        sim_lock_http();
        reset_world_locked(N, max_orgs, seed, swimmer);
        char resp[256];
        snprintf(resp, sizeof(resp), "{\"ok\":true,\"N\":%d,\"seed\":%u,\"backend\":\"%s\"}",
                 g_world->p.N, g_world->p.seed, g_backend_name);
        pthread_mutex_unlock(&g_sim_mtx);
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    if (strcmp(target, "/api/snapshots") == 0) {
        mkdir("results", 0755);
        DIR *d = opendir("results");
        typedef struct { char name[160]; time_t mtime; long size; } SnapItem;
        SnapItem items[256];
        int n_items = 0;
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL && n_items < 256) {
                size_t len = strlen(ent->d_name);
                if (len > 4 && len < sizeof(items[0].name) && strcmp(ent->d_name + len - 4, ".cfl") == 0) {
                    char fp[320];
                    snprintf(fp, sizeof(fp), "results/%s", ent->d_name);
                    struct stat st;
                    if (stat(fp, &st) == 0 && S_ISREG(st.st_mode)) {
                        memcpy(items[n_items].name, ent->d_name, len + 1);
                        items[n_items].mtime = st.st_mtime;
                        items[n_items].size  = (long)st.st_size;
                        n_items++;
                    }
                }
            }
            closedir(d);
        }
        for (int a = 0; a < n_items; a++) {
            for (int b = a + 1; b < n_items; b++) {
                if (items[b].mtime > items[a].mtime) {
                    SnapItem tmp = items[a]; items[a] = items[b]; items[b] = tmp;
                }
            }
        }
        char resp[16384];
        size_t pos = (size_t)snprintf(resp, sizeof(resp), "{\"files\":[");
        for (int i = 0; i < n_items && pos + 200 < sizeof(resp); i++) {
            pos += (size_t)snprintf(resp + pos, sizeof(resp) - pos, "%s{\"name\":\"%s\",\"bytes\":%ld}",
                                    i ? "," : "", items[i].name, items[i].size);
        }
        snprintf(resp + pos, sizeof(resp) - pos, "]}");
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    if (strcmp(target, "/api/save") == 0) {
        mkdir("results", 0755);
        char raw[128] = {0}, clean[128] = {0};
        get_query_param(qs, "name", raw, sizeof(raw));
        size_t ci = 0;
        for (size_t i = 0; raw[i] && ci + 6 < sizeof(clean); i++) {
            char ch = raw[i];
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_' || ch == '-' || ch == '.') clean[ci++] = ch;
        }
        clean[ci] = '\0';
        sim_lock_http();
        if (ci == 0) snprintf(clean, sizeof(clean), "live_snap_t%d.cfl", g_world ? g_world->step_count : 0);
        else if (ci < 4 || strcmp(clean + ci - 4, ".cfl") != 0) strncat(clean, ".cfl", sizeof(clean) - strlen(clean) - 1);
        char path[256];
        snprintf(path, sizeof(path), "results/%s", clean);
        int ok = g_world ? cfl_save(g_world, path) : 0;
        int stp = g_world ? g_world->step_count : 0;
        pthread_mutex_unlock(&g_sim_mtx);
        char resp[320];
        snprintf(resp, sizeof(resp), "{\"ok\":%s,\"name\":\"%s\",\"step\":%d}", ok ? "true" : "false", clean, stp);
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    if (strcmp(target, "/api/load") == 0) {
        char raw[160] = {0};
        get_query_param(qs, "name", raw, sizeof(raw));
        bool safe = (raw[0] != '\0' && strchr(raw, '/') == NULL && strstr(raw, "..") == NULL);
        bool ok = false;
        char resp[320];
        sim_lock_http();
        if (safe) {
            char path[320];
            snprintf(path, sizeof(path), "results/%s", raw);
            ok = load_world_locked(path);
        }
        if (ok && g_world) {
            snprintf(resp, sizeof(resp), "{\"ok\":true,\"N\":%d,\"step\":%d,\"seed\":%u,\"backend\":\"%s\"}",
                     g_world->p.N, g_world->step_count, g_world->p.seed, g_backend_name);
        } else {
            snprintf(resp, sizeof(resp), "{\"ok\":false}");
        }
        pthread_mutex_unlock(&g_sim_mtx);
        send_response(fd, "200 OK", "application/json", resp, strlen(resp));
        return;
    }

    const char *nf = "Not found";
    send_response(fd, "404 Not Found", "text/plain", nf, strlen(nf));
}

// =========================================================================
// Built-in Micro-Benchmark (--bench-frame) for Step + Compositor + Zlib Latency
// =========================================================================
static int run_micro_bench(const char *load_path, int N, bool use_metal) {
    g_use_metal_pref = use_metal;
    pthread_mutex_lock(&g_sim_mtx);
    if (load_path) {
        if (!load_world_locked(load_path)) {
            fprintf(stderr, "Failed to load %s\n", load_path);
            pthread_mutex_unlock(&g_sim_mtx);
            return 1;
        }
    } else {
        reset_world_locked(N, (N >= 512) ? 512 : 256, 27601u, true);
    }
    int curN = g_world->p.N;
    int alive = cfl_alive_count(g_world);
    printf("[BENCH] N=%d alive=%d backend=%s\n", curN, alive, g_backend_name);

    // 1. Stepping benchmark (20 steps)
    step_world_locked(); // warmup
    double t0 = now_sec();
    for (int s = 0; s < 20; s++) step_world_locked();
    double dt_step = (now_sec() - t0) / 20.0;
    printf("  Step time      : %.2f ms/step  (%.1f steps/sec)\n", dt_step * 1000.0, 1.0 / dt_step);
    pthread_mutex_unlock(&g_sim_mtx);

    // 2. Frame compositing + zlib latency (10 frames each mode)
    RenderOpts modes[3] = {
        { 0, 0, 1.0f, 1.0f, 1.0f, 0, 0 }, // Full-res raw RGBA8 (localhost)
        { 0, 0, 1.0f, 1.0f, 1.0f, 0, 1 }, // Full-res zlib (SSH remote)
        { 0, 0, 1.0f, 1.0f, 1.0f, 1, 1 }  // Half-res zlib (Wi-Fi SSH)
    };
    const char *mnames[3] = { "Full-res Raw RGBA8 ", "Full-res Zlib (SSH)", "Half-res Zlib (WiFi)" };
    for (int m = 0; m < 3; m++) {
        size_t flen = build_live_frame(0, &modes[m]); // warmup
        double f0 = now_sec();
        for (int k = 0; k < 10; k++) flen = build_live_frame(0, &modes[m]);
        double fms = (now_sec() - f0) * 100.0;
        printf("  %-20s: %.2f ms/frame | %.1f KB/frame\n", mnames[m], fms, (double)flen / 1024.0);
    }
    return 0;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    int port = 8766;
    int N = 256;
    int max_orgs = 0;
    unsigned int seed = 0;
    bool swimmer = true;
    bool start_max = false;
    bool bench_mode = false;
    const char *load_path = NULL;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--port") || !strcmp(argv[i], "-p")) && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--N") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-orgs") && i + 1 < argc) max_orgs = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned int)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) g_n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) load_path = argv[++i];
        else if (!strcmp(argv[i], "--cpu")) g_use_metal_pref = false;
        else if (!strcmp(argv[i], "--metal")) g_use_metal_pref = true;
        else if (!strcmp(argv[i], "--cell")) swimmer = false;
        else if (!strcmp(argv[i], "--warp") || !strcmp(argv[i], "--max")) start_max = true;
        else if (!strcmp(argv[i], "--bench-frame")) bench_mode = true;
    }

    if (bench_mode) {
        return run_micro_bench(load_path, N, g_use_metal_pref);
    }

    pthread_mutex_lock(&g_sim_mtx);
    if (load_path) {
        if (!load_world_locked(load_path)) {
            fprintf(stderr, "[cfl_server] Failed to load %s, starting fresh %dx%d\n", load_path, N, N);
            reset_world_locked(N, max_orgs, seed, swimmer);
        }
    } else {
        reset_world_locked(N, max_orgs, seed, swimmer);
    }
    if (start_max) { g_run_mode = RUN_MAX; g_target_sps = 0; }
    pthread_mutex_unlock(&g_sim_mtx);

    load_html_file("web/cfl_live.html");

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(0x7f000001u); // loopback (use ssh -L 8766:127.0.0.1:8766 for remote S3DF!)
    addr.sin_port = htons((uint16_t)port);
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        perror("bind"); close(sfd); return 1;
    }
    if (listen(sfd, 16) < 0) {
        perror("listen"); close(sfd); return 1;
    }

    pthread_t sim_tid;
    pthread_create(&sim_tid, NULL, sim_thread_main, NULL);

    printf("\n====================================================================\n");
    printf("  Combinatorial Flow-Lenia — Live Interactive Studio Server\n");
    printf("  Open in browser : http://127.0.0.1:%d/\n", port);
    printf("  Backend         : %s\n", g_backend_name);
    printf("  World           : %dx%d (seed=%u, step=%d, alive=%d)\n",
           g_world->p.N, g_world->p.N, g_world->p.seed, g_world->step_count, cfl_alive_count(g_world));
    printf("  SSH Remote Tip  : ssh -L %d:127.0.0.1:%d <user>@<node>\n", port, port);
    printf("  Attach/Detach   : Closing browser tab does NOT pause simulation!\n");
    printf("====================================================================\n");
    fflush(stdout);

    while (!g_shutdown) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        struct timeval tv = {0, 150000}; // 150 ms poll for clean SIGTERM/SIGINT exit
        int rdy = select(sfd + 1, &rfds, NULL, NULL, &tv);
        if (rdy <= 0) continue;
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int nodelay = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        handle_client(cfd);
        close(cfd);
    }

    g_shutdown = 1;
    close(sfd);
    pthread_join(sim_tid, NULL);

    pthread_mutex_lock(&g_sim_mtx);
    destroy_backend_locked();
    if (g_world) { cfl_destroy(g_world); g_world = NULL; }
    pthread_mutex_unlock(&g_sim_mtx);
    free(g_cCore); free(g_cProp); free(g_cShell); free(g_cEye);
    free(g_cGland); free(g_cPred); free(g_cGang); free(g_cTox); free(g_cFin); free(g_cTent); free(g_cM); free(g_cLin);
    free(g_rgba_buf); free(g_z_buf); free(g_pkt_buf); free(g_html_cache);
    return 0;
}
