#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cfl_core.h"
#ifdef CFL_USE_METAL
#include "cfl_metal.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline float clamp01(float x) { return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x); }
static inline float smoothstepf(float e0, float e1, float x) {
    float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
static inline uint8_t f2u8(float x) {
    int v = (int)lroundf(clamp01(x) * 255.0f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

// =========================================================================
// Minimal 5x7 ASCII Bitmap Font (Zero External Dependencies)
// =========================================================================
static void get_glyph_5x7(char ch, uint8_t rows[7]) {
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
    memset(rows, 0, 7);
    switch (ch) {
        case '0': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x13;rows[3]=0x15;rows[4]=0x19;rows[5]=0x11;rows[6]=0x0E; break;
        case '1': rows[0]=0x04;rows[1]=0x0C;rows[2]=0x04;rows[3]=0x04;rows[4]=0x04;rows[5]=0x04;rows[6]=0x0E; break;
        case '2': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x01;rows[3]=0x02;rows[4]=0x04;rows[5]=0x08;rows[6]=0x1F; break;
        case '3': rows[0]=0x1F;rows[1]=0x02;rows[2]=0x04;rows[3]=0x02;rows[4]=0x01;rows[5]=0x11;rows[6]=0x0E; break;
        case '4': rows[0]=0x02;rows[1]=0x06;rows[2]=0x0A;rows[3]=0x12;rows[4]=0x1F;rows[5]=0x02;rows[6]=0x02; break;
        case '5': rows[0]=0x1F;rows[1]=0x10;rows[2]=0x1E;rows[3]=0x01;rows[4]=0x01;rows[5]=0x11;rows[6]=0x0E; break;
        case '6': rows[0]=0x06;rows[1]=0x08;rows[2]=0x10;rows[3]=0x1E;rows[4]=0x11;rows[5]=0x11;rows[6]=0x0E; break;
        case '7': rows[0]=0x1F;rows[1]=0x01;rows[2]=0x02;rows[3]=0x04;rows[4]=0x08;rows[5]=0x08;rows[6]=0x08; break;
        case '8': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x0E;rows[4]=0x11;rows[5]=0x11;rows[6]=0x0E; break;
        case '9': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x0F;rows[4]=0x01;rows[5]=0x02;rows[6]=0x0C; break;
        case 'A': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x1F;rows[4]=0x11;rows[5]=0x11;rows[6]=0x11; break;
        case 'B': rows[0]=0x1E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x1E;rows[4]=0x11;rows[5]=0x11;rows[6]=0x1E; break;
        case 'C': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x10;rows[3]=0x10;rows[4]=0x10;rows[5]=0x11;rows[6]=0x0E; break;
        case 'D': rows[0]=0x1C;rows[1]=0x12;rows[2]=0x11;rows[3]=0x11;rows[4]=0x11;rows[5]=0x12;rows[6]=0x1C; break;
        case 'E': rows[0]=0x1F;rows[1]=0x10;rows[2]=0x10;rows[3]=0x1E;rows[4]=0x10;rows[5]=0x10;rows[6]=0x1F; break;
        case 'F': rows[0]=0x1F;rows[1]=0x10;rows[2]=0x10;rows[3]=0x1E;rows[4]=0x10;rows[5]=0x10;rows[6]=0x10; break;
        case 'G': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x10;rows[3]=0x17;rows[4]=0x11;rows[5]=0x11;rows[6]=0x0F; break;
        case 'H': rows[0]=0x11;rows[1]=0x11;rows[2]=0x11;rows[3]=0x1F;rows[4]=0x11;rows[5]=0x11;rows[6]=0x11; break;
        case 'I': rows[0]=0x0E;rows[1]=0x04;rows[2]=0x04;rows[3]=0x04;rows[4]=0x04;rows[5]=0x04;rows[6]=0x0E; break;
        case 'J': rows[0]=0x07;rows[1]=0x02;rows[2]=0x02;rows[3]=0x02;rows[4]=0x02;rows[5]=0x12;rows[6]=0x0C; break;
        case 'K': rows[0]=0x11;rows[1]=0x12;rows[2]=0x14;rows[3]=0x18;rows[4]=0x14;rows[5]=0x12;rows[6]=0x11; break;
        case 'L': rows[0]=0x10;rows[1]=0x10;rows[2]=0x10;rows[3]=0x10;rows[4]=0x10;rows[5]=0x10;rows[6]=0x1F; break;
        case 'M': rows[0]=0x11;rows[1]=0x1B;rows[2]=0x15;rows[3]=0x15;rows[4]=0x11;rows[5]=0x11;rows[6]=0x11; break;
        case 'N': rows[0]=0x11;rows[1]=0x19;rows[2]=0x15;rows[3]=0x13;rows[4]=0x11;rows[5]=0x11;rows[6]=0x11; break;
        case 'O': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x11;rows[4]=0x11;rows[5]=0x11;rows[6]=0x0E; break;
        case 'P': rows[0]=0x1E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x1E;rows[4]=0x10;rows[5]=0x10;rows[6]=0x10; break;
        case 'Q': rows[0]=0x0E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x11;rows[4]=0x15;rows[5]=0x12;rows[6]=0x0D; break;
        case 'R': rows[0]=0x1E;rows[1]=0x11;rows[2]=0x11;rows[3]=0x1E;rows[4]=0x14;rows[5]=0x12;rows[6]=0x11; break;
        case 'S': rows[0]=0x0F;rows[1]=0x10;rows[2]=0x10;rows[3]=0x0E;rows[4]=0x01;rows[5]=0x01;rows[6]=0x1E; break;
        case 'T': rows[0]=0x1F;rows[1]=0x04;rows[2]=0x04;rows[3]=0x04;rows[4]=0x04;rows[5]=0x04;rows[6]=0x04; break;
        case 'U': rows[0]=0x11;rows[1]=0x11;rows[2]=0x11;rows[3]=0x11;rows[4]=0x11;rows[5]=0x11;rows[6]=0x0E; break;
        case 'V': rows[0]=0x11;rows[1]=0x11;rows[2]=0x11;rows[3]=0x11;rows[4]=0x11;rows[5]=0x0A;rows[6]=0x04; break;
        case 'W': rows[0]=0x11;rows[1]=0x11;rows[2]=0x11;rows[3]=0x15;rows[4]=0x15;rows[5]=0x1B;rows[6]=0x11; break;
        case 'X': rows[0]=0x11;rows[1]=0x11;rows[2]=0x0A;rows[3]=0x04;rows[4]=0x0A;rows[5]=0x11;rows[6]=0x11; break;
        case 'Y': rows[0]=0x11;rows[1]=0x11;rows[2]=0x0A;rows[3]=0x04;rows[4]=0x04;rows[5]=0x04;rows[6]=0x04; break;
        case 'Z': rows[0]=0x1F;rows[1]=0x01;rows[2]=0x02;rows[3]=0x04;rows[4]=0x08;rows[5]=0x10;rows[6]=0x1F; break;
        case '#': rows[0]=0x0A;rows[1]=0x0A;rows[2]=0x1F;rows[3]=0x0A;rows[4]=0x1F;rows[5]=0x0A;rows[6]=0x0A; break;
        case '=': rows[0]=0x00;rows[1]=0x00;rows[2]=0x1F;rows[3]=0x00;rows[4]=0x1F;rows[5]=0x00;rows[6]=0x00; break;
        case '+': rows[0]=0x00;rows[1]=0x04;rows[2]=0x04;rows[3]=0x1F;rows[4]=0x04;rows[5]=0x04;rows[6]=0x00; break;
        case '-': rows[0]=0x00;rows[1]=0x00;rows[2]=0x00;rows[3]=0x1F;rows[4]=0x00;rows[5]=0x00;rows[6]=0x00; break;
        case '.': rows[0]=0x00;rows[1]=0x00;rows[2]=0x00;rows[3]=0x00;rows[4]=0x00;rows[5]=0x0C;rows[6]=0x0C; break;
        case ',': rows[0]=0x00;rows[1]=0x00;rows[2]=0x00;rows[3]=0x00;rows[4]=0x04;rows[5]=0x04;rows[6]=0x08; break;
        case ':': rows[0]=0x00;rows[1]=0x0C;rows[2]=0x0C;rows[3]=0x00;rows[4]=0x0C;rows[5]=0x0C;rows[6]=0x00; break;
        case '/': rows[0]=0x01;rows[1]=0x02;rows[2]=0x02;rows[3]=0x04;rows[4]=0x08;rows[5]=0x08;rows[6]=0x10; break;
        case '|': rows[0]=0x04;rows[1]=0x04;rows[2]=0x04;rows[3]=0x04;rows[4]=0x04;rows[5]=0x04;rows[6]=0x04; break;
        case '%': rows[0]=0x19;rows[1]=0x1A;rows[2]=0x02;rows[3]=0x04;rows[4]=0x08;rows[5]=0x0B;rows[6]=0x13; break;
        case '(': rows[0]=0x02;rows[1]=0x04;rows[2]=0x08;rows[3]=0x08;rows[4]=0x08;rows[5]=0x04;rows[6]=0x02; break;
        case ')': rows[0]=0x08;rows[1]=0x04;rows[2]=0x02;rows[3]=0x02;rows[4]=0x02;rows[5]=0x04;rows[6]=0x08; break;
        default: break;
    }
}

static void fill_rect_alpha(uint8_t *rgb, int W, int H, int x0, int y0, int rw, int rh,
                            uint8_t r, uint8_t g, uint8_t b, float alpha) {
    int x1 = x0 + rw, y1 = y0 + rh;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > W) x1 = W;
    if (y1 > H) y1 = H;
    float ia = 1.0f - alpha;
    for (int y = y0; y < y1; y++) {
        uint8_t *row = rgb + ((size_t)y * (size_t)W + (size_t)x0) * 3u;
        for (int x = x0; x < x1; x++) {
            row[0] = (uint8_t)(row[0] * ia + r * alpha);
            row[1] = (uint8_t)(row[1] * ia + g * alpha);
            row[2] = (uint8_t)(row[2] * ia + b * alpha);
            row += 3;
        }
    }
}

static void draw_text(uint8_t *rgb, int W, int H, int x0, int y0, int scale,
                      uint8_t r, uint8_t g, uint8_t b, const char *txt) {
    int cx = x0;
    for (const char *p = txt; *p; p++) {
        uint8_t rows[7];
        get_glyph_5x7(*p, rows);
        for (int gy = 0; gy < 7; gy++) {
            uint8_t bits = rows[gy];
            for (int gx = 0; gx < 5; gx++) {
                if ((bits >> (4 - gx)) & 1) {
                    for (int sy = 0; sy < scale; sy++) {
                        int py = y0 + gy * scale + sy;
                        if (py < 0 || py >= H) continue;
                        for (int sx = 0; sx < scale; sx++) {
                            int px = cx + gx * scale + sx;
                            if (px < 0 || px >= W) continue;
                            uint8_t *dst = rgb + ((size_t)py * (size_t)W + (size_t)px) * 3u;
                            dst[0] = r; dst[1] = g; dst[2] = b;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

static void draw_text_fit(uint8_t *rgb, int W, int H, int x0, int y0, int max_w, int pref_scale,
                          uint8_t r, uint8_t g, uint8_t b, const char *txt) {
    int len = (int)strlen(txt);
    int sc = pref_scale;
    while (sc > 1 && len * 6 * sc > max_w) sc--;
    int max_chars = max_w / (6 * sc);
    if (max_chars <= 0) return;
    char tmp[256];
    int n = len < max_chars ? len : max_chars;
    if (n >= (int)sizeof(tmp)) n = (int)sizeof(tmp) - 1;
    memcpy(tmp, txt, (size_t)n);
    tmp[n] = '\0';
    int ty = y0 + (pref_scale - sc) * 3;
    draw_text(rgb, W, H, x0, ty, sc, r, g, b, tmp);
}

// =========================================================================
// Continuous Field-Space Scatter + Catmull-Rom Bicubic Rendering
// =========================================================================
typedef struct {
    int N;
    float *cCore, *cProp, *cShell, *cEye, *cGland, *cPred, *cGang, *cTox, *cFin, *cTent;
    float *cM, *cLin;
} FieldBuffers;

static void fb_init(FieldBuffers *fb, int N) {
    memset(fb, 0, sizeof(*fb));
    fb->N = N;
    size_t tot = (size_t)N * (size_t)N;
    fb->cCore  = calloc(tot, sizeof(float));
    fb->cProp  = calloc(tot, sizeof(float));
    fb->cShell = calloc(tot, sizeof(float));
    fb->cEye   = calloc(tot, sizeof(float));
    fb->cGland = calloc(tot, sizeof(float));
    fb->cPred  = calloc(tot, sizeof(float));
    fb->cGang  = calloc(tot, sizeof(float));
    fb->cTox   = calloc(tot, sizeof(float));
    fb->cFin   = calloc(tot, sizeof(float));
    fb->cTent  = calloc(tot, sizeof(float));
    fb->cM     = calloc(tot, sizeof(float));
    fb->cLin   = calloc(tot, sizeof(float));
}

static void fb_free(FieldBuffers *fb) {
    free(fb->cCore); free(fb->cProp); free(fb->cShell); free(fb->cEye);
    free(fb->cGland); free(fb->cPred); free(fb->cGang); free(fb->cTox); free(fb->cFin); free(fb->cTent);
    free(fb->cM); free(fb->cLin);
}

static void fb_scatter(FieldBuffers *fb, const CflWorld *w) {
    int N = w->p.N, T = CFL_TILE_SIZE, maskN = N - 1;
    size_t tot = (size_t)N * (size_t)N;
    memset(fb->cCore,  0, tot * sizeof(float));
    memset(fb->cProp,  0, tot * sizeof(float));
    memset(fb->cShell, 0, tot * sizeof(float));
    memset(fb->cEye,   0, tot * sizeof(float));
    memset(fb->cGland, 0, tot * sizeof(float));
    memset(fb->cPred,  0, tot * sizeof(float));
    memset(fb->cGang,  0, tot * sizeof(float));
    memset(fb->cTox,   0, tot * sizeof(float));
    memset(fb->cFin,   0, tot * sizeof(float));
    memset(fb->cTent,  0, tot * sizeof(float));
    memset(fb->cM,     0, tot * sizeof(float));
    memset(fb->cLin,   0, tot * sizeof(float));

    for (int i = 0; i < w->max_orgs; i++) {
        const CflOrg *o = &w->orgs[i];
        if (!o->alive) continue;
        float lin_v = (float)((o->founder_id * 37) % 97 + 1) / 98.0f;
        for (int c = 0; c < o->genome.n_ch; c++) {
            if (!o->organ_expressed[c] || !o->A[c]) continue;
            CflOrganType tp = o->genome.organs[c].type;
            float *dst = (tp == ORG_CORE) ? fb->cCore :
                         (tp == ORG_PROPULSOR) ? fb->cProp :
                         (tp == ORG_SHELL) ? fb->cShell :
                         (tp == ORG_EYESPOT) ? fb->cEye :
                         (tp == ORG_GANGLION) ? fb->cGang :
                         (tp == ORG_TOXIN) ? fb->cTox :
                         (tp == ORG_FIN) ? fb->cFin :
                         (tp == ORG_TENTACLE) ? fb->cTent : fb->cGland;
            bool is_pred = (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_PRED);
            const float *ac = o->A[c];
            int ox = o->ox, oy = o->oy;
            for (int ty = 0; ty < T; ty++) {
                int wy = (oy + ty) & maskN;
                int wrow = wy * N;
                const float *arow = ac + ty * T;
                for (int tx = 0; tx < T; tx++) {
                    float a = arow[tx];
                    if (a <= 1e-6f) continue;
                    int wi = wrow + ((ox + tx) & maskN);
                    dst[wi] += a;
                    if (is_pred) fb->cPred[wi] += a;
                    if (a > fb->cM[wi]) fb->cLin[wi] = lin_v;
                    fb->cM[wi] += a;
                }
            }
        }
    }
}

static inline void catmull_weights(float t, float w[4]) {
    float t2 = t * t, t3 = t2 * t;
    w[0] = -0.5f * t + t2 - 0.5f * t3;
    w[1] =  1.0f - 2.5f * t2 + 1.5f * t3;
    w[2] =  0.5f * t + 2.0f * t2 - 1.5f * t3;
    w[3] = -0.5f * t2 + 0.5f * t3;
}

static inline float sample_bicubic(const float *arr, int N, int maskN,
                                   const int ix[4], const int iy[4],
                                   const float wx[4], const float wy[4]) {
    float acc = 0.0f;
    for (int j = 0; j < 4; j++) {
        const float *row = arr + iy[j] * N;
        float rx = row[ix[0]] * wx[0] + row[ix[1]] * wx[1] + row[ix[2]] * wx[2] + row[ix[3]] * wx[3];
        acc += rx * wy[j];
    }
    (void)maskN;
    return acc > 0.0f ? acc : 0.0f;
}

static inline void shade_organ_pixel(float core, float prop, float shell, float eye,
                                     float gland, float pred, float gang, float tox, float fin, float tent,
                                     float f0, float f1, float fdet, float reef,
                                     float plume, float bioZ, int show_env,
                                     uint8_t out_rgb[3]) {
    float r = 0.015f, g = 0.025f, b = 0.042f;
    if (show_env) {
        float t1 = smoothstepf(0.15f, 0.50f, bioZ);
        float t2 = smoothstepf(0.50f, 0.85f, bioZ);
        float br = 0.015f + (0.018f - 0.015f) * t1; br += (0.020f - br) * t2;
        float bg = 0.018f + (0.032f - 0.018f) * t1; bg += (0.045f - bg) * t2;
        float bb = 0.045f + (0.055f - 0.045f) * t1; bb += (0.052f - bb) * t2;
        r = br; g = bg; b = bb;

        float f0p = powf(f0, 0.85f);
        r += 0.04f * f0p + 0.04f * f1 * 0.45f + 0.14f * fdet * 0.35f;
        g += 0.30f * f0p + 0.12f * f1 * 0.45f + 0.08f * fdet * 0.35f;
        b += 0.20f * f0p + 0.22f * f1 * 0.45f + 0.02f * fdet * 0.35f;

        float rVis = smoothstepf(0.03f, 0.70f, reef) * 0.85f;
        float rHi  = smoothstepf(0.35f, 0.85f, reef);
        float rr = 0.42f + 0.30f * rHi;
        float rg = 0.28f + 0.20f * rHi;
        float rb = 0.14f + 0.08f * rHi;
        r += (rr - r) * rVis;
        g += (rg - g) * rVis;
        b += (rb - b) * rVis;
    }
    if (plume > 0.015f) {
        float pVis = smoothstepf(0.015f, 0.70f, plume) * 0.55f;
        r += (0.48f - r) * pVis;
        g += (0.78f - g) * pVis;
        b += (0.14f - b) * pVis;
    }

    float bodyM = core + prop + shell + eye + gland + gang + tox + fin + tent;
    if (bodyM > 0.004f) {
        float nonPredGl = gland - pred; if (nonPredGl < 0.0f) nonPredGl = 0.0f;
        float wC  = powf(fmaxf(0.0f, core      * 1.15f), 1.35f);
        float wP  = powf(fmaxf(0.0f, prop      * 1.35f), 1.35f);
        float wS  = powf(fmaxf(0.0f, shell     * 1.55f), 1.35f);
        float wG  = powf(fmaxf(0.0f, nonPredGl * 1.50f), 1.35f);
        float wPr = powf(fmaxf(0.0f, pred      * 1.95f), 1.35f);
        float wE  = powf(fmaxf(0.0f, eye       * 2.30f), 1.35f);
        float wGn = powf(fmaxf(0.0f, gang      * 1.90f), 1.35f);
        float wTx = powf(fmaxf(0.0f, tox       * 1.90f), 1.35f);
        float wFn = powf(fmaxf(0.0f, fin       * 1.85f), 1.35f);
        float wTn = powf(fmaxf(0.0f, tent      * 1.90f), 1.35f);
        float wSum = wC + wP + wS + wG + wPr + wE + wGn + wTx + wFn + wTn + 1e-5f;

        float hr = (0.08f*wC + 0.17f*wP + 1.00f*wS + 0.55f*wG + 1.00f*wPr + 1.00f*wE + 0.96f*wGn + 0.64f*wTx + 0.13f*wFn + 0.98f*wTn) / wSum;
        float hg = (0.85f*wC + 0.51f*wP + 0.72f*wS + 0.30f*wG + 0.14f*wPr + 1.00f*wE + 0.45f*wGn + 0.90f*wTx + 0.83f*wFn + 0.57f*wTn) / wSum;
        float hb = (0.64f*wC + 1.00f*wP + 0.11f*wS + 1.00f*wG + 0.21f*wPr + 1.00f*wE + 0.71f*wGn + 0.21f*wTx + 0.93f*wFn + 0.24f*wTn) / wSum;

        float maxW = fmaxf(fmaxf(fmaxf(wC, wP), fmaxf(wS, wG)), fmaxf(fmaxf(wPr, wE), fmaxf(fmaxf(wGn, wTx), fmaxf(wFn, wTn))));
        float seam = clamp01((wSum - maxW) / (maxW + 0.04f)) * smoothstepf(0.06f, 0.22f, bodyM);
        float lum  = powf(clamp01(bodyM * 1.10f), 0.72f);
        float mul  = (0.28f + 0.88f * lum) * (1.0f - 0.18f * seam);
        float eyeHi = smoothstepf(0.28f, 0.75f, eye) * 0.65f;
        float or_ = fminf(1.18f, hr * mul + 0.98f * eyeHi);
        float og_ = fminf(1.18f, hg * mul + 0.96f * eyeHi);
        float ob_ = fminf(1.18f, hb * mul + 1.00f * eyeHi);
        float alpha = smoothstepf(0.015f, 0.14f, bodyM);
        r += (or_ - r) * alpha;
        g += (og_ - g) * alpha;
        b += (ob_ - b) * alpha;
    }

    out_rgb[0] = f2u8(r);
    out_rgb[1] = f2u8(g);
    out_rgb[2] = f2u8(b);
}

typedef struct {
    const CflWorld *w;
    const FieldBuffers *fb;
    uint8_t *dst_rgb;
    const int *ix_all;
    const float *wx_all;
    float y_start, step_y;
    int out_W, dst_x0, dst_y0, pane_W, pane_H;
    int y_beg, y_end, show_env;
} RenSliceTask;

static void *render_slice_worker(void *arg) {
    RenSliceTask *t = (RenSliceTask *)arg;
    const CflWorld *w = t->w;
    const FieldBuffers *fb = t->fb;
    int N = w->p.N, maskN = N - 1;
    float Nf = (float)N;
    for (int py = t->y_beg; py < t->y_end; py++) {
        float sy = t->y_start + ((float)(t->pane_H - 1 - py) + 0.5f) * t->step_y - 0.5f;
        sy = fmodf(sy, Nf); if (sy < 0.0f) sy += Nf;
        int y0 = (int)floorf(sy);
        float ty = sy - (float)y0;
        int iy[4] = {(y0 - 1) & maskN, y0 & maskN, (y0 + 1) & maskN, (y0 + 2) & maskN};
        float wy[4];
        catmull_weights(ty, wy);

        uint8_t *row_out = t->dst_rgb + ((size_t)(t->dst_y0 + py) * (size_t)t->out_W + (size_t)t->dst_x0) * 3u;
        for (int px = 0; px < t->pane_W; px++) {
            const int *ix = &t->ix_all[px*4];
            const float *wx = &t->wx_all[px*4];
            float core  = clamp01(sample_bicubic(fb->cCore,  N, maskN, ix, iy, wx, wy) / 2.5f);
            float prop  = clamp01(sample_bicubic(fb->cProp,  N, maskN, ix, iy, wx, wy) / 2.5f);
            float shell = clamp01(sample_bicubic(fb->cShell, N, maskN, ix, iy, wx, wy) / 2.0f);
            float eye   = clamp01(sample_bicubic(fb->cEye,   N, maskN, ix, iy, wx, wy) / 1.5f);
            float gland = clamp01(sample_bicubic(fb->cGland, N, maskN, ix, iy, wx, wy) / 2.0f);
            float pred  = clamp01(sample_bicubic(fb->cPred,  N, maskN, ix, iy, wx, wy) / 2.0f);
            float gang  = clamp01(sample_bicubic(fb->cGang,  N, maskN, ix, iy, wx, wy) / 1.5f);
            float tox   = clamp01(sample_bicubic(fb->cTox,   N, maskN, ix, iy, wx, wy) / 1.5f);
            float fin   = clamp01(sample_bicubic(fb->cFin,   N, maskN, ix, iy, wx, wy) / 1.5f);
            float tent  = clamp01(sample_bicubic(fb->cTent,  N, maskN, ix, iy, wx, wy) / 1.5f);
            float f0    = clamp01(sample_bicubic(w->F0,      N, maskN, ix, iy, wx, wy));
            float f1    = clamp01(sample_bicubic(w->F1,      N, maskN, ix, iy, wx, wy));
            float fdet  = clamp01(sample_bicubic(w->Fdet,    N, maskN, ix, iy, wx, wy));
            float reef  = clamp01(sample_bicubic(w->B,       N, maskN, ix, iy, wx, wy));
            float plume = clamp01(sample_bicubic(w->T,       N, maskN, ix, iy, wx, wy) * 2.0f);
            float sh_w  = sample_bicubic(w->w_shallows, N, maskN, ix, iy, wx, wy);
            float tr_w  = sample_bicubic(w->w_trench,   N, maskN, ix, iy, wx, wy);
            float bioZ  = clamp01(0.5f + 0.5f * (sh_w - tr_w));

            shade_organ_pixel(core, prop, shell, eye, gland, pred, gang, tox, fin, tent,
                              f0, f1, fdet, reef, plume, bioZ, t->show_env, row_out + px * 3);
        }
    }
    return NULL;
}

// Render a continuous toroidal sub-window [cx - view_N/2, cx + view_N/2) into a WxH sub-rect of an out_W x out_H RGB24 frame.
static void render_window_bicubic(const CflWorld *w, const FieldBuffers *fb,
                                  float cx, float cy, float view_N,
                                  uint8_t *dst_rgb, int out_W,
                                  int dst_x0, int dst_y0, int pane_W, int pane_H,
                                  int show_env) {
    int N = w->p.N, maskN = N - 1;
    float Nf = (float)N;
    float x_start = cx - 0.5f * view_N;
    float y_start = cy - 0.5f * view_N;
    float step_x = view_N / (float)pane_W;
    float step_y = view_N / (float)pane_H;

    int *ix_all = malloc((size_t)pane_W * 4u * sizeof(int));
    float *wx_all = malloc((size_t)pane_W * 4u * sizeof(float));
    for (int px = 0; px < pane_W; px++) {
        float sx = x_start + ((float)px + 0.5f) * step_x - 0.5f;
        sx = fmodf(sx, Nf); if (sx < 0.0f) sx += Nf;
        int x0 = (int)floorf(sx);
        float tx = sx - (float)x0;
        ix_all[px*4+0] = (x0 - 1) & maskN;
        ix_all[px*4+1] = (x0 + 0) & maskN;
        ix_all[px*4+2] = (x0 + 1) & maskN;
        ix_all[px*4+3] = (x0 + 2) & maskN;
        catmull_weights(tx, &wx_all[px*4]);
    }

    int nt = (pane_H >= 256) ? 4 : 1;
    pthread_t th[4];
    RenSliceTask tasks[4];
    for (int k = 0; k < nt; k++) {
        tasks[k] = (RenSliceTask){
            w, fb, dst_rgb, ix_all, wx_all, y_start, step_y,
            out_W, dst_x0, dst_y0, pane_W, pane_H,
            (k * pane_H) / nt, ((k + 1) * pane_H) / nt, show_env
        };
        if (k > 0) pthread_create(&th[k], NULL, render_slice_worker, &tasks[k]);
    }
    render_slice_worker(&tasks[0]);
    for (int k = 1; k < nt; k++) pthread_join(th[k], NULL);

    free(ix_all);
    free(wx_all);
}

// =========================================================================
// Smooth Toroidal Camera Tracker & Lineage Auto-Selection
// =========================================================================
typedef struct {
    int   org_id;
    int   founder_id;
    float cam_x, cam_y;
    bool  cam_init;
    char  role[32];
} TrackedCam;

static float torus_delta(float a, float b, float N) {
    float d = a - b;
    if (d >  0.5f * N) d -= N;
    if (d < -0.5f * N) d += N;
    return d;
}

static const CflOrg *find_org_by_id(const CflWorld *w, int id) {
    if (id <= 0) return NULL;
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive && w->orgs[i].id == id) return &w->orgs[i];
    }
    return NULL;
}

static const CflOrg *update_tracked_cam(const CflWorld *w, TrackedCam *tc, float smooth_alpha) {
    const CflOrg *o = find_org_by_id(w, tc->org_id);
    float Nf = (float)w->p.N;
    if (!o) {
        // Fallback: nearest living kin (same founder_id), else nearest highest-C alive organism
        double best_sc = -1e18;
        for (int pass = 0; pass < 2 && !o; pass++) {
            for (int i = 0; i < w->max_orgs; i++) {
                const CflOrg *c = &w->orgs[i];
                if (!c->alive) continue;
                if (pass == 0 && tc->founder_id > 0 && c->founder_id != tc->founder_id) continue;
                float dx = tc->cam_init ? torus_delta(c->com_wx, tc->cam_x, Nf) : 0.0f;
                float dy = tc->cam_init ? torus_delta(c->com_wy, tc->cam_y, Nf) : 0.0f;
                double dist = sqrt((double)(dx * dx + dy * dy));
                double sc = (double)c->genome.n_ch * 40.0 + (double)c->last_mass * 0.25 - dist * 1.5;
                if (sc > best_sc) { best_sc = sc; o = c; }
            }
            if (pass == 0 && tc->founder_id <= 0) break;
        }
        if (o) {
            tc->org_id = o->id;
            tc->founder_id = o->founder_id;
        }
    }
    if (o) {
        if (!tc->cam_init) {
            tc->cam_x = o->com_wx;
            tc->cam_y = o->com_wy;
            tc->cam_init = true;
        } else {
            float dx = torus_delta(o->com_wx, tc->cam_x, Nf);
            float dy = torus_delta(o->com_wy, tc->cam_y, Nf);
            tc->cam_x = fmodf(tc->cam_x + smooth_alpha * dx, Nf);
            if (tc->cam_x < 0.0f) tc->cam_x += Nf;
            tc->cam_y = fmodf(tc->cam_y + smooth_alpha * dy, Nf);
            if (tc->cam_y < 0.0f) tc->cam_y += Nf;
        }
    }
    return o;
}

static void describe_org_badge(const CflOrg *o, const char *role, char *buf, size_t cap) {
    if (!o) { snprintf(buf, cap, "%s | (NONE)", role); return; }
    bool hp=false, hs=false, he=false, hgn=false, htx=false, hfn=false, htn=false, hpr=false, hrf=false, hgl=false;
    for (int c = 1; c < o->genome.n_ch; c++) {
        if (!o->organ_expressed[c]) continue;
        CflOrganType tp = o->genome.organs[c].type;
        if (tp == ORG_PROPULSOR) hp = true;
        else if (tp == ORG_SHELL) hs = true;
        else if (tp == ORG_EYESPOT) he = true;
        else if (tp == ORG_GANGLION) hgn = true;
        else if (tp == ORG_TOXIN) htx = true;
        else if (tp == ORG_FIN) hfn = true;
        else if (tp == ORG_TENTACLE) htn = true;
        else if (tp == ORG_GLAND) {
            hgl = true;
            if (o->genome.organs[c].gland_rx == RX_PRED) hpr = true;
            if (o->genome.organs[c].gland_rx == RX_REEF) hrf = true;
        }
    }
    char tags[64] = "";
    if (hp)  strncat(tags, "P", sizeof(tags) - strlen(tags) - 1);
    if (hs)  strncat(tags, "+SH", sizeof(tags) - strlen(tags) - 1);
    if (he)  strncat(tags, "+EY", sizeof(tags) - strlen(tags) - 1);
    if (hgn) strncat(tags, "+GN", sizeof(tags) - strlen(tags) - 1);
    if (htx) strncat(tags, "+TX", sizeof(tags) - strlen(tags) - 1);
    if (hfn) strncat(tags, "+FN", sizeof(tags) - strlen(tags) - 1);
    if (htn) strncat(tags, "+TN", sizeof(tags) - strlen(tags) - 1);
    if (hpr) strncat(tags, "+PR", sizeof(tags) - strlen(tags) - 1);
    else if (hrf) strncat(tags, "+RF", sizeof(tags) - strlen(tags) - 1);
    else if (hgl) strncat(tags, "+GL", sizeof(tags) - strlen(tags) - 1);
    snprintf(buf, cap, "%s #%d | C=%d H=%d M=%.0f | %s",
             role, o->id, o->genome.n_ch, o->genome.brain.n_hidden, cfl_org_mass(o),
             tags[0] ? tags : "CORE");
}

static void auto_pick_quad(const CflWorld *w, TrackedCam cams[4], const int explicit_ids[4]) {
    static const char *roles[4] = {"MAX-C", "HUNTER", "GIANT", "BRAIN/SH"};
    int used_ids[4] = {0, 0, 0, 0};
    int used_fids[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) {
        memset(&cams[k], 0, sizeof(cams[k]));
        snprintf(cams[k].role, sizeof(cams[k].role), "%s", roles[k]);
        if (explicit_ids[k] > 0) {
            const CflOrg *o = find_org_by_id(w, explicit_ids[k]);
            if (o) {
                cams[k].org_id = o->id;
                cams[k].founder_id = o->founder_id;
                used_ids[k] = o->id;
                used_fids[k] = o->founder_id;
                continue;
            }
        }
        const CflOrg *best = NULL;
        double best_sc = -1e18;
        // Pass 0 prefers distinct founder_id; Pass 1 allows any distinct organism id
        for (int pass = 0; pass < 2 && !best; pass++) {
            for (int i = 0; i < w->max_orgs; i++) {
                const CflOrg *o = &w->orgs[i];
                if (!o->alive) continue;
                bool dup_id = false, dup_fid = false;
                for (int j = 0; j < k; j++) {
                    if (o->id == used_ids[j]) dup_id = true;
                    if (o->founder_id == used_fids[j]) dup_fid = true;
                }
                if (dup_id) continue;
                if (pass == 0 && dup_fid) continue;
                bool has_pred = false, has_reef = false, has_sh = false, has_eye = false, has_gn = false;
                for (int c = 1; c < o->genome.n_ch; c++) {
                    if (!o->organ_expressed[c]) continue;
                    CflOrganType tp = o->genome.organs[c].type;
                    if (tp == ORG_SHELL) has_sh = true;
                    if (tp == ORG_EYESPOT) has_eye = true;
                    if (tp == ORG_GANGLION) has_gn = true;
                    if (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_PRED) has_pred = true;
                    if (tp == ORG_GLAND && o->genome.organs[c].gland_rx == RX_REEF) has_reef = true;
                }
                double m = cfl_org_mass(o);
                double sc = 0.0;
                if (k == 0) {
                    sc = o->genome.n_ch * 120.0 + o->genome.brain.n_hidden * 30.0 + (has_eye ? 40.0 : 0.0) + m * 0.2;
                } else if (k == 1) {
                    sc = (has_pred ? 500.0 : 0.0) + o->last_speed * 400.0 + (has_eye ? 80.0 : 0.0) + o->genome.n_ch * 25.0 + m * 0.2;
                } else if (k == 2) {
                    sc = m * 1.5 + (has_reef ? 140.0 : 0.0) + o->genome.n_ch * 35.0;
                } else {
                    sc = o->genome.brain.n_hidden * 150.0 + (has_gn ? 180.0 : 0.0) + (has_sh ? 120.0 : 0.0) + (has_eye ? 100.0 : 0.0) + o->genome.n_ch * 40.0 + m * 0.15;
                }
                if (sc > best_sc) { best_sc = sc; best = o; }
            }
        }
        if (best) {
            cams[k].org_id = best->id;
            cams[k].founder_id = best->founder_id;
            used_ids[k] = best->id;
            used_fids[k] = best->founder_id;
        }
    }
}

// =========================================================================
// Portable Genome Pack (for 1x vs 2x HD Physics Comparison!)
// =========================================================================
typedef struct {
    char     magic[8]; // "CFLGP02\0"
    int32_t  n_orgs;
    int32_t  ids[32];
    float    masses[32];
    float    angles[32];
    CflGenome genomes[32];
} GenomePack;

static int export_genome_pack(const CflWorld *w, const char *path, const int explicit_ids[4], int count) {
    if (count < 4) count = 4;
    if (count > 32) count = 32;
    GenomePack gp;
    memset(&gp, 0, sizeof(gp));
    memcpy(gp.magic, "CFLGP02", 8);
    TrackedCam cams[4];
    auto_pick_quad(w, cams, explicit_ids);
    int n = 0;
    for (int k = 0; k < 4 && n < count; k++) {
        const CflOrg *o = find_org_by_id(w, cams[k].org_id);
        if (!o) continue;
        gp.ids[n] = o->id;
        gp.masses[n] = (float)cfl_org_mass(o);
        gp.angles[n] = atan2f(o->heading_y, o->heading_x);
        gp.genomes[n] = o->genome;
        n++;
    }
    if (count > n) {
        int alive_idx[CFL_MAX_ORGS], na = 0;
        for (int i = 0; i < w->max_orgs; i++) if (w->orgs[i].alive) alive_idx[na++] = i;
        int need = count - n;
        for (int k = 0; k < need && na > 0 && n < count; k++) {
            const CflOrg *o = &w->orgs[alive_idx[(k * na) / need]];
            bool dup = false;
            for (int j = 0; j < n; j++) if (gp.ids[j] == o->id) dup = true;
            if (dup) continue;
            gp.ids[n] = o->id;
            gp.masses[n] = (float)cfl_org_mass(o);
            gp.angles[n] = atan2f(o->heading_y, o->heading_x);
            gp.genomes[n] = o->genome;
            n++;
        }
    }
    gp.n_orgs = n;
    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    fwrite(&gp, sizeof(gp), 1, fp);
    fclose(fp);
    printf("[cfl_video] Exported %d genomes -> %s\n", n, path);
    return n;
}

static bool import_genome_pack(const char *path, GenomePack *gp) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    bool ok = (fread(gp, sizeof(*gp), 1, fp) == 1 && memcmp(gp->magic, "CFLGP02", 7) == 0);
    fclose(fp);
    return ok;
}

// =========================================================================
// Metal Stepping Helper + FFmpeg Pipe
// =========================================================================
static inline void step_world(CflWorld *w, void *mctx) {
#ifdef CFL_USE_METAL
    if (mctx) { cfl_metal_hybrid_step((CflMetalCtx *)mctx, w); return; }
#else
    (void)mctx;
#endif
    cfl_step(w);
}

static FILE *open_ffmpeg_pipe(const char *mp4_path, int W, int H, int fps) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s %dx%d -r %d -i - "
             "-c:v libx264 -preset medium -crf 17 -pix_fmt yuv420p -movflags +faststart \"%s\"",
             W, H, fps, mp4_path);
    return popen(cmd, "w");
}

static void find_eco_hotspot(const CflWorld *w, float view_N, float *out_x, float *out_y) {
    int N = w->p.N;
    float Nf = (float)N;
    float half_v = 0.5f * view_N;
    double best_sc = -1e18;
    float bx = 0.5f * Nf, by = 0.5f * Nf;
    // Evaluate 16x16 candidate centers across the torus to locate the richest reef + multi-organ cluster
    for (int gy = 0; gy < 16; gy++) {
        float cy = ((float)gy + 0.5f) * (Nf / 16.0f);
        for (int gx = 0; gx < 16; gx++) {
            float cx = ((float)gx + 0.5f) * (Nf / 16.0f);
            double sc = 0.0;
            for (int i = 0; i < w->max_orgs; i++) {
                const CflOrg *o = &w->orgs[i];
                if (!o->alive) continue;
                float dx = fabsf(torus_delta(o->com_wx, cx, Nf));
                float dy = fabsf(torus_delta(o->com_wy, cy, Nf));
                if (dx < half_v * 0.85f && dy < half_v * 0.85f) {
                    sc += (double)o->genome.n_ch * 10.0 + (double)o->genome.brain.n_hidden * 5.0 + 0.05 * cfl_org_mass(o);
                }
            }
            if (sc > best_sc) { best_sc = sc; bx = cx; by = cy; }
        }
    }
    *out_x = bx;
    *out_y = by;
}

int main(int argc, char **argv) {
    const char *mode = "quad";
    const char *load_in = NULL;
    const char *mp4_out = NULL;
    const char *alife_out = NULL;
    const char *export_gp = NULL;
    const char *import_gp = NULL;
    const char *title = NULL;
    int frames = 300;
    int stride = 2;
    int fps = 30;
    int out_size = 1024;
    float crop_N = 64.0f;
    int n_threads = 4;
    bool use_metal = true;
    bool hd2x = false;
    bool show_env = true;
    int export_count = 4;
    int explicit_ids[4] = {0, 0, 0, 0};

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--load") && i + 1 < argc) load_in = argv[++i];
        else if (!strcmp(argv[i], "--mp4") && i + 1 < argc) mp4_out = argv[++i];
        else if (!strcmp(argv[i], "--alife-out") && i + 1 < argc) alife_out = argv[++i];
        else if (!strcmp(argv[i], "--export-genomes") && i + 1 < argc) export_gp = argv[++i];
        else if (!strcmp(argv[i], "--import-genomes") && i + 1 < argc) import_gp = argv[++i];
        else if (!strcmp(argv[i], "--title") && i + 1 < argc) title = argv[++i];
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) frames = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stride") && i + 1 < argc) stride = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) fps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out-size") && i + 1 < argc) out_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--crop") && i + 1 < argc) crop_N = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cpu")) use_metal = false;
        else if (!strcmp(argv[i], "--metal")) use_metal = true;
        else if (!strcmp(argv[i], "--hd2x")) hd2x = true;
        else if (!strcmp(argv[i], "--export-count") && i + 1 < argc) export_count = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--no-env")) show_env = false;
        else if (!strcmp(argv[i], "--ids") && i + 1 < argc) {
            sscanf(argv[++i], "%d,%d,%d,%d", &explicit_ids[0], &explicit_ids[1], &explicit_ids[2], &explicit_ids[3]);
        }
    }

    if (export_gp && load_in) {
        CflWorld *w = cfl_load(load_in);
        if (!w) { fprintf(stderr, "Failed to load %s\n", load_in); return 1; }
        int n = export_genome_pack(w, export_gp, explicit_ids, export_count);
        cfl_destroy(w);
        return n > 0 ? 0 : 1;
    }

    CflWorld *w = NULL;
    int tracked_gp_ids[4] = {0, 0, 0, 0};
    if (import_gp) {
        GenomePack gp;
        if (!import_genome_pack(import_gp, &gp) || gp.n_orgs <= 0) {
            fprintf(stderr, "Failed to import genome pack %s\n", import_gp);
            return 1;
        }
        int N = hd2x ? 512 : 256;
        CflParams p = cfl_default_params(N, 77701u);
        if (hd2x) cfl_apply_hd_scale(&p, 2.0f);
        p.n_threads = n_threads;
        p.enable_mutation = false;
        p.enable_recomb = false;
        p.enable_budding = false;
        p.enable_pde_mitosis = true;
        w = cfl_create(&p);
        float hs = hd2x ? 2.0f : 1.0f;
        if (gp.n_orgs <= 4) {
            float pos[4][2] = {{64.0f, 64.0f}, {192.0f, 64.0f}, {64.0f, 192.0f}, {192.0f, 192.0f}};
            for (int k = 0; k < gp.n_orgs && k < 4; k++) {
                float m = fmaxf(gp.masses[k], 55.0f) * hs * hs;
                int sl = cfl_seed_adult(w, &gp.genomes[k], pos[k][0] * hs, pos[k][1] * hs, gp.angles[k], m);
                if (sl >= 0) tracked_gp_ids[k] = w->orgs[sl].id;
                cfl_seed_adult(w, &gp.genomes[k], (pos[k][0] + 28.0f) * hs, (pos[k][1] + 18.0f) * hs, gp.angles[k] + 1.1f, m * 0.9f);
            }
        } else {
            uint32_t srng = 77701u ^ 0x517CC1B7u;
            for (int k = 0; k < gp.n_orgs; k++) {
                int wm = (k * w->n_wisps) / gp.n_orgs;
                float r_seed = w->wisp_cradle[wm] ? (14.0f * hs) : w->p.wisp_orbit_r;
                float ring_ang = w->wisp_psi[wm] + 0.25f * ((k & 1) ? 1.0f : -1.0f);
                float wx = w->wisp_x0[wm] + r_seed * cosf(ring_ang);
                float wy = w->wisp_y0[wm] + r_seed * sinf(ring_ang);
                srng = srng * 1664525u + 1013904223u;
                float ang = ((float)(srng >> 16) / 65536.0f) * 6.2831853f;
                float m = fmaxf(gp.masses[k], 55.0f) * hs * hs;
                int sl = cfl_seed_adult(w, &gp.genomes[k], wx, wy, ang, m);
                if (k < 4 && sl >= 0) tracked_gp_ids[k] = w->orgs[sl].id;
            }
        }
        cfl_reset_ledger(w);
        // Warm-up 60 biological steps so PDE rings settle into exact steady morphology!
        int warm = hd2x ? 120 : 60;
        for (int s = 0; s < warm; s++) cfl_step(w);
        printf("[cfl_video] Seeded %d evolved lineages in %dx%d (T=%d, hd=%.1fx, warm=%d st, rel|dE|=%.2e)\n",
               gp.n_orgs, w->p.N, w->p.N, CFL_TILE_SIZE, w->p.hd_scale, warm, cfl_ledger_rel_err(w));
    } else {
        if (!load_in) {
            fprintf(stderr, "Usage: %s --mode world|quad|single --load snap.cfl --mp4 out.mp4 [--frames 300 --stride 2 --fps 30 --out-size 1024 --crop 64 --ids a,b,c,d --alife-out prefix]\n", argv[0]);
            return 1;
        }
        w = cfl_load(load_in);
        if (!w) { fprintf(stderr, "Failed to load %s\n", load_in); return 1; }
        w->p.n_threads = n_threads;
    }

    void *mctx = NULL;
#ifdef CFL_USE_METAL
    if (use_metal) {
        int err = 0;
        mctx = cfl_metal_create(w, &err);
        if (mctx) {
            printf("[cfl_video] Metal active on %s (N=%d, T=%d, hd=%.1fx)\n",
                   cfl_metal_device_name((CflMetalCtx *)mctx), w->p.N, CFL_TILE_SIZE, w->p.hd_scale);
        }
    }
#endif

    FieldBuffers fb;
    fb_init(&fb, w->p.N);

    TrackedCam cams[4];
    int use_ids[4];
    for (int k = 0; k < 4; k++) use_ids[k] = import_gp ? tracked_gp_ids[k] : explicit_ids[k];
    auto_pick_quad(w, cams, use_ids);
    if (!strcmp(mode, "quad") || !strcmp(mode, "single")) {
        int nc = !strcmp(mode, "quad") ? 4 : 1;
        for (int k = 0; k < nc; k++) {
            const CflOrg *o = find_org_by_id(w, cams[k].org_id);
            if (o) printf("  Pane %d [%s]: #%d (fid=%d, C=%d, H=%d, M=%.1f, R=%.2f)\n",
                          k, cams[k].role, o->id, o->founder_id, o->genome.n_ch,
                          o->genome.brain.n_hidden, cfl_org_mass(o), o->genome.R * w->p.hd_scale);
        }
    }

    int W = out_size, H = out_size;
    if (W & 1) W++;
    if (H & 1) H++;
    uint8_t *rgb = malloc((size_t)W * (size_t)H * 3u);

    FILE *ff = mp4_out ? open_ffmpeg_pipe(mp4_out, W, H, fps) : NULL;
    if (mp4_out && !ff) {
        fprintf(stderr, "Failed to launch ffmpeg pipe for %s\n", mp4_out);
        free(rgb); fb_free(&fb); cfl_destroy(w); return 1;
    }

    CflRecorder *alife_rec = NULL;
    if (alife_out) {
        char ap[512], jp[512];
        snprintf(ap, sizeof(ap), "%s.alife", alife_out);
        snprintf(jp, sizeof(jp), "%s.json",  alife_out);
        if (!strcmp(mode, "quad")) {
            alife_rec = cfl_rec_open_quad(ap, jp, title ? title : "CFL-Quad-Microscope", w->p.N, (int)crop_N, stride, w->p.dt);
        } else if (!strcmp(mode, "single") || !strcmp(mode, "macro")) {
            int cn = (int)crop_N;
            if (!strcmp(mode, "macro") && cn < 96) cn = 160;
            alife_rec = cfl_rec_open_closeup(ap, jp, title ? title : "CFL-Microscope", w->p.N, cn, stride, w->p.dt);
        } else {
            alife_rec = cfl_rec_open(ap, jp, title ? title : "CFL-World-HD", w->p.N, w->p.N, stride, w->p.dt);
            cfl_rec_set_export_orgs(alife_rec, true);
        }
    }

    double t_start = now_sec();
    double sim_sec = 0.0, ren_sec = 0.0;
    int total_steps = 0;
    float macro_cx = 0.5f * (float)w->p.N, macro_cy = 0.5f * (float)w->p.N;
    if (!strcmp(mode, "macro")) {
        if (crop_N < 96.0f) crop_N = 160.0f;
        if (use_ids[0] > 0) {
            const CflOrg *o = find_org_by_id(w, use_ids[0]);
            if (o) { macro_cx = o->com_wx; macro_cy = o->com_wy; }
            else find_eco_hotspot(w, crop_N, &macro_cx, &macro_cy);
        } else {
            find_eco_hotspot(w, crop_N, &macro_cx, &macro_cy);
        }
        printf("  [macro] Wide-angle habitat window: %.0fx%.0f native px centered at (%.1f, %.1f) -> %dx%d\n",
               crop_N, crop_N, macro_cx, macro_cy, W, H);
    }

    for (int fr = 0; fr < frames; fr++) {
        if (fr > 0) {
            double ts0 = now_sec();
            for (int s = 0; s < stride; s++) {
                step_world(w, mctx);
                total_steps++;
            }
            sim_sec += now_sec() - ts0;
        }

        double tr0 = now_sec();
        fb_scatter(&fb, w);

        if (!strcmp(mode, "world")) {
            render_window_bicubic(w, &fb, 0.5f * (float)w->p.N, 0.5f * (float)w->p.N, (float)w->p.N,
                                  rgb, W, 0, 0, W, H, show_env ? 1 : 0);
            fill_rect_alpha(rgb, W, H, 0, 0, W, 30, 6, 10, 18, 0.78f);
            char hdr[160];
            snprintf(hdr, sizeof(hdr), "%s | STEP %d | N=%d | HD=%.0fX",
                     title ? title : "CFL FULL-WORLD NATIVE HD", w->step_count, cfl_alive_count(w), w->p.hd_scale);
            draw_text_fit(rgb, W, H, 12, 8, W - 24, 2, 228, 237, 247, hdr);
            if (alife_rec) cfl_rec_capture(alife_rec, w);
        } else if (!strcmp(mode, "macro")) {
            if (use_ids[0] > 0) {
                update_tracked_cam(w, &cams[0], 0.12f);
                macro_cx = cams[0].cam_x;
                macro_cy = cams[0].cam_y;
            }
            render_window_bicubic(w, &fb, macro_cx, macro_cy, crop_N,
                                  rgb, W, 0, 0, W, H, show_env ? 1 : 0);
            fill_rect_alpha(rgb, W, H, 0, 0, W, 30, 6, 10, 18, 0.78f);
            char hdr[160];
            snprintf(hdr, sizeof(hdr), "%s | T=%d | %.0fPX VIEW | N=%d",
                     title ? title : "CFL WIDE-ANGLE HABITAT", w->step_count, crop_N, cfl_alive_count(w));
            draw_text_fit(rgb, W, H, 12, 8, W - 24, 2, 228, 237, 247, hdr);
            int sb_px = (int)lroundf((20.0f / crop_N) * (float)W);
            fill_rect_alpha(rgb, W, H, W - sb_px - 18, H - 18, sb_px, 4, 220, 235, 250, 0.80f);
            char sbl[32];
            snprintf(sbl, sizeof(sbl), "20PX (T=%d)", CFL_TILE_SIZE);
            int sbl_w = (int)strlen(sbl) * 6;
            draw_text(rgb, W, H, W - sbl_w - 18, H - 32, 1, 200, 220, 240, sbl);
            if (alife_rec) {
                int tid = cams[0].org_id;
                cfl_rec_capture_closeup(alife_rec, w, &tid);
            }
        } else if (!strcmp(mode, "quad")) {
            int pw = W / 2, ph = H / 2;
            int quad_ids[4];
            for (int k = 0; k < 4; k++) {
                const CflOrg *o = update_tracked_cam(w, &cams[k], 0.22f);
                quad_ids[k] = cams[k].org_id;
                int px0 = (k & 1) * pw;
                int py0 = (k >> 1) * ph;
                render_window_bicubic(w, &fb, cams[k].cam_x, cams[k].cam_y, crop_N,
                                      rgb, W, px0, py0, pw, ph, show_env ? 1 : 0);
                // Top label bar
                int bar_h = (pw >= 480) ? 26 : 18;
                fill_rect_alpha(rgb, W, H, px0, py0, pw, bar_h, 6, 10, 18, 0.82f);
                char badge[128];
                describe_org_badge(o, cams[k].role, badge, sizeof(badge));
                draw_text_fit(rgb, W, H, px0 + 8, py0 + 5, pw - 16, (pw >= 520) ? 2 : 1, 224, 242, 254, badge);
                // Bottom-right scale bar (10 native px)
                int sb_px = (int)lroundf((10.0f / crop_N) * (float)pw);
                if (sb_px >= 12 && sb_px < pw / 2) {
                    int sb_y = (k >= 2) ? (py0 + ph - 34) : (py0 + ph - 14);
                    fill_rect_alpha(rgb, W, H, px0 + pw - sb_px - 12, sb_y, sb_px, 3, 220, 235, 250, 0.78f);
                    char sbl[24];
                    snprintf(sbl, sizeof(sbl), "10PX (T=%d)", CFL_TILE_SIZE);
                    int sbl_w = (int)strlen(sbl) * 6;
                    draw_text(rgb, W, H, px0 + pw - sbl_w - 12, sb_y - 11, 1, 190, 210, 230, sbl);
                }
            }
            // Crisp 2px pane dividers
            fill_rect_alpha(rgb, W, H, pw - 1, 0, 2, H, 45, 70, 100, 0.90f);
            fill_rect_alpha(rgb, W, H, 0, ph - 1, W, 2, 45, 70, 100, 0.90f);
            // Bottom-center timestamp pill
            char tstr[96];
            snprintf(tstr, sizeof(tstr), "%s | T=%d | %dX",
                     title ? title : "CFL 2X2 MICROSCOPE", w->step_count, (int)lroundf((float)pw / crop_N));
            int psc = ((int)strlen(tstr) * 12 + 24 <= W - 16) ? 2 : 1;
            int tw = (int)strlen(tstr) * 6 * psc + 20;
            if (tw > W - 8) tw = W - 8;
            int pill_h = (psc == 2) ? 24 : 18;
            fill_rect_alpha(rgb, W, H, (W - tw) / 2, H - pill_h - 4, tw, pill_h, 6, 10, 18, 0.86f);
            draw_text_fit(rgb, W, H, (W - tw) / 2 + 10, H - pill_h + 1, tw - 20, psc, 45, 212, 191, tstr);
            if (alife_rec) cfl_rec_capture_quad(alife_rec, w, quad_ids);
        } else {
            const CflOrg *o = update_tracked_cam(w, &cams[0], 0.22f);
            render_window_bicubic(w, &fb, cams[0].cam_x, cams[0].cam_y, crop_N,
                                  rgb, W, 0, 0, W, H, show_env ? 1 : 0);
            fill_rect_alpha(rgb, W, H, 0, 0, W, 30, 6, 10, 18, 0.80f);
            char badge[160];
            describe_org_badge(o, title ? title : cams[0].role, badge, sizeof(badge));
            draw_text_fit(rgb, W, H, 12, 8, W - 24, 2, 224, 242, 254, badge);
            int sb_px = (int)lroundf((10.0f / crop_N) * (float)W);
            fill_rect_alpha(rgb, W, H, W - sb_px - 18, H - 18, sb_px, 4, 220, 235, 250, 0.80f);
            char sbl[32];
            snprintf(sbl, sizeof(sbl), "10PX (T=%d HD=%.0fX)", CFL_TILE_SIZE, w->p.hd_scale);
            int sbl_w = (int)strlen(sbl) * 6;
            draw_text(rgb, W, H, W - sbl_w - 18, H - 32, 1, 200, 220, 240, sbl);
            if (alife_rec) {
                int tid = cams[0].org_id;
                cfl_rec_capture_closeup(alife_rec, w, &tid);
            }
        }
        ren_sec += now_sec() - tr0;

        if (ff) {
            if (fwrite(rgb, 1, (size_t)W * (size_t)H * 3u, ff) != (size_t)W * (size_t)H * 3u) {
                fprintf(stderr, "ffmpeg write error at frame %d\n", fr);
                break;
            }
        }
        if ((fr + 1) % 60 == 0 || fr == frames - 1) {
            printf("  [cfl_video] frame %d/%d (t=%d, sim=%.1f ms/st, ren=%.1f ms/fr)\n",
                   fr + 1, frames, w->step_count,
                   total_steps > 0 ? (1000.0 * sim_sec / total_steps) : 0.0,
                   1000.0 * ren_sec / (fr + 1));
            fflush(stdout);
        }
    }

    if (ff) {
        int rc = pclose(ff);
        printf("[cfl_video] Saved %s (%dx%d, %d fr @ %dfps, rc=%d, total=%.1fs, rel|dE|=%.2e)\n",
               mp4_out, W, H, frames, fps, rc, now_sec() - t_start, cfl_ledger_rel_err(w));
    }
    if (alife_rec) {
        int nf = cfl_rec_close(alife_rec);
        printf("[cfl_video] Saved %d-frame native .alife -> %s.alife (+ .json)\n", nf, alife_out);
    }

    free(rgb);
    fb_free(&fb);
#ifdef CFL_USE_METAL
    if (mctx) cfl_metal_destroy((CflMetalCtx *)mctx);
#endif
    cfl_destroy(w);
    return 0;
}
