#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

OS_NAME="$(uname -s)"
if [ "${OS_NAME}" = "Darwin" ]; then
    if [ -x "/Library/Developer/CommandLineTools/usr/bin/clang" ]; then
        CC="/Library/Developer/CommandLineTools/usr/bin/clang"
    else
        CC="${CC:-clang}"
    fi
    SYSROOT_FLAGS=(-isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk)
    PLAT_LDFLAGS=(-framework Accelerate -lm -lpthread)
    PLAT_CFLAGS=(-DCFL_HOST_TEST=1)
else
    CC="${CC:-gcc}"
    SYSROOT_FLAGS=()
    PLAT_LDFLAGS=(-lm -lpthread)
    PLAT_CFLAGS=(-D_POSIX_C_SOURCE=200809L -DCFL_NO_ACCELERATE)
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/cfl_ckpt_test.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

cat > "${TMP_DIR}/test_ckpt_driver.c" << 'EOF'
#define _POSIX_C_SOURCE 200809L

#include "cfl_core.h"
#include "cfl_ckpt.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

static double max_world_diff(const CflWorld *a, const CflWorld *b) {
    if (!a || !b || a->p.N != b->p.N || a->max_orgs != b->max_orgs) return 1e9;
    size_t wtot = (size_t)a->p.N * (size_t)a->p.N;
    double mx = 0.0;
    for (size_t i = 0; i < wtot; i++) {
        double d0 = fabs((double)a->F0[i] - (double)b->F0[i]);
        double d1 = fabs((double)a->F1[i] - (double)b->F1[i]);
        double dd = fabs((double)a->Fdet[i] - (double)b->Fdet[i]);
        double db = fabs((double)a->B[i] - (double)b->B[i]);
        if (d0 > mx) mx = d0;
        if (d1 > mx) mx = d1;
        if (dd > mx) mx = dd;
        if (db > mx) mx = db;
    }
    size_t ttot = (size_t)CFL_TILE_SIZE * (size_t)CFL_TILE_SIZE;
    for (int i = 0; i < a->max_orgs; i++) {
        if (a->orgs[i].alive != b->orgs[i].alive) return 1e8;
        if (!a->orgs[i].alive) continue;
        if (a->orgs[i].id != b->orgs[i].id ||
            a->orgs[i].genome.n_ch != b->orgs[i].genome.n_ch) return 1e8;
        for (int c = 0; c < a->orgs[i].genome.n_ch; c++) {
            for (size_t p = 0; p < ttot; p++) {
                double da = fabs((double)a->orgs[i].A[c][p] - (double)b->orgs[i].A[c][p]);
                if (da > mx) mx = da;
            }
        }
    }
    return mx;
}

static int corrupt_flip_byte(const char *path, off_t offset) {
    FILE *fp = fopen(path, "r+b");
    if (!fp) return 0;
    if (fseeko(fp, offset, SEEK_SET) != 0) { fclose(fp); return 0; }
    int ch = fgetc(fp);
    if (ch == EOF) { fclose(fp); return 0; }
    if (fseeko(fp, offset, SEEK_SET) != 0) { fclose(fp); return 0; }
    if (fputc((ch ^ 0x5A) & 0xFF, fp) == EOF) { fclose(fp); return 0; }
    fclose(fp);
    return 1;
}

static int write_synthetic_alife(const char *path, uint32_t rec_N, uint32_t n_ch,
                                 uint32_t n_complete_frames, size_t trailing_garbage) {
    typedef struct {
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
    } Hdr;
    Hdr h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "ALIFE01", 8);
    h.version = 1;
    h.sim_N = 256;
    h.rec_N = rec_N;
    h.n_channels = n_ch;
    h.n_frames = 0; /* Unfinalized header! */
    h.frame_stride = 10;
    h.dt = 0.15f;
    h.max_A = 3.0f;
    h.max_W = 1.5f;
    h.flags = (n_ch > 12) ? (15u | 0x20u) : 15u;

    FILE *fp = fopen(path, "wb");
    if (!fp) return 0;
    if (fwrite(&h, sizeof(h), 1, fp) != 1) { fclose(fp); return 0; }

    uint32_t n_planes = (n_ch + 3u) / 4u;
    if (n_planes < 3u) n_planes = 3u;
    size_t pbytes = (size_t)rec_N * (size_t)rec_N * 4u * (size_t)n_planes;
    uint8_t *frame = calloc(1, pbytes);
    if (!frame) { fclose(fp); return 0; }

    for (uint32_t f = 0; f < n_complete_frames; f++) {
        uint32_t step = f * 10u;
        memset(frame, (int)(f + 1), pbytes);
        if (fwrite(&step, 4, 1, fp) != 1 || fwrite(frame, 1, pbytes, fp) != pbytes) {
            free(frame); fclose(fp); return 0;
        }
    }
    if (trailing_garbage > 0) {
        uint8_t *g = malloc(trailing_garbage);
        memset(g, 0xAA, trailing_garbage);
        if (fwrite(g, 1, trailing_garbage, fp) != trailing_garbage) {
            free(g); free(frame); fclose(fp); return 0;
        }
        free(g);
    }
    free(frame);
    fclose(fp);
    return 1;
}

static int run_unit_tests(const char *base_dir) {
    /* 1. IEEE-802.3 CRC32 standard test vector */
    uint32_t crc = cfl_ckpt_crc32(0, "123456789", 9);
    CHECK(crc == 0xCBF43926u, "IEEE-802.3 CRC32 test vector failed");
    printf("[PASS] CRC32 test vector (0x%08X)\n", crc);

    /* 2. Dual alternating checkpoints + bit-exact resume + corruption/truncation fallback */
    char ckpt_dir[512];
    snprintf(ckpt_dir, sizeof(ckpt_dir), "%s/dual_test", base_dir);
    CHECK(mkdir(ckpt_dir, 0755) == 0 || errno == EEXIST, "mkdir dual_test failed");

    CflParams p = cfl_default_params(256, 7777u);
    p.n_threads = 1;
    CflWorld *w = cfl_create(&p);
    CHECK(w != NULL, "cfl_create failed");
    CflGenome g = cfl_founder_proto_swimmer();
    cfl_seed_adult(w, &g, 128.0f, 128.0f, 0.25f, 75.0f);
    cfl_reset_ledger(w);

    CflDualCkpt dc;
    cfl_ckpt_dual_init(&dc, ckpt_dir);

    for (int s = 0; s < 5; s++) cfl_step(w);
    char out1[512], out2[512];
    CHECK(cfl_ckpt_dual_save(&dc, w, out1, sizeof(out1)) == 1, "dual_save #1 failed");
    CHECK(strstr(out1, "ckpt_a.cfl") != NULL, "first dual save must target ckpt_a.cfl");

    for (int s = 0; s < 5; s++) cfl_step(w);
    CHECK(cfl_ckpt_dual_save(&dc, w, out2, sizeof(out2)) == 1, "dual_save #2 failed");
    CHECK(strstr(out2, "ckpt_b.cfl") != NULL, "second dual save must target ckpt_b.cfl");

    /* Step reference world from step 10 -> step 20 */
    for (int s = 0; s < 10; s++) cfl_step(w);

    char used[512];
    CflWorld *w_res = cfl_ckpt_load_best(ckpt_dir, used, sizeof(used));
    CHECK(w_res != NULL, "load_best failed on clean dual ckpts");
    CHECK(strstr(used, "ckpt_b.cfl") != NULL, "load_best should pick newer ckpt_b.cfl");
    CHECK(w_res->step_count == 10, "resumed step_count != 10");
    for (int s = 0; s < 10; s++) cfl_step(w_res);

    double diff = max_world_diff(w, w_res);
    CHECK(diff == 0.0 && w->rng == w_res->rng &&
          fabs(w->ledger.H - w_res->ledger.H) == 0.0,
          "0->20 vs 0->10->20 resume not bit-exact");
    printf("[PASS] Dual checkpoint bit-exact resume (0->20 vs 0->10->20 max|diff|=%.1e)\n", diff);
    cfl_destroy(w_res);

    /* Bit-flip corruption on ckpt_b.cfl -> fallback to ckpt_a.cfl (step 5) */
    CHECK(corrupt_flip_byte(out2, 512), "corrupt_flip_byte failed");
    CHECK(cfl_ckpt_load_verified(out2) == NULL, "corrupted ckpt_b should fail verification");
    CflWorld *w_fb1 = cfl_ckpt_load_best(ckpt_dir, used, sizeof(used));
    CHECK(w_fb1 != NULL, "load_best failed to fall back on bit-flip");
    CHECK(strstr(used, "ckpt_a.cfl") != NULL, "fallback should select intact ckpt_a.cfl");
    CHECK(w_fb1->step_count == 5, "fallback step_count != 5");
    cfl_destroy(w_fb1);
    printf("[PASS] Bit-flip corruption fallback to ckpt_a.cfl (step=%d)\n", 5);

    /* Re-save valid ckpt_b (at step 20), then truncate last 8 bytes -> fallback to ckpt_a */
    cfl_ckpt_dual_init(&dc, ckpt_dir); /* ckpt_a valid (step 5), ckpt_b corrupt -> next_idx should be 1 */
    CHECK(dc.next_idx == 1, "dual_init should target corrupted ckpt_b slot next");
    CHECK(cfl_ckpt_dual_save(&dc, w, out2, sizeof(out2)) == 1, "re-save ckpt_b failed");
    struct stat st_b;
    CHECK(stat(out2, &st_b) == 0 && st_b.st_size > 64, "stat ckpt_b failed");
    CHECK(truncate(out2, st_b.st_size - 8) == 0, "truncate ckpt_b failed");
    CHECK(cfl_ckpt_load_verified(out2) == NULL, "truncated ckpt_b should fail verification");
    CflWorld *w_fb2 = cfl_ckpt_load_best(ckpt_dir, used, sizeof(used));
    CHECK(w_fb2 != NULL && strstr(used, "ckpt_a.cfl") != NULL && w_fb2->step_count == 5,
          "truncation fallback to ckpt_a failed");
    cfl_destroy(w_fb2);
    printf("[PASS] Trailer truncation fallback to ckpt_a.cfl\n");

    /* Truncate ckpt_a mid-payload -> load_best returns NULL cleanly */
    CHECK(truncate(out1, 1024) == 0, "truncate ckpt_a failed");
    CHECK(cfl_ckpt_load_best(ckpt_dir, used, sizeof(used)) == NULL,
          "both corrupted should return NULL");

    /* Atomic DONE markers */
    CHECK(!cfl_ckpt_is_done(ckpt_dir), "DONE should not exist yet");
    CHECK(cfl_ckpt_write_done(ckpt_dir, w->step_count) == 1, "write_done failed");
    CHECK(cfl_ckpt_is_done(ckpt_dir), "is_done should be true after write_done");
    printf("[PASS] Atomic DONE marker write/read\n");

    cfl_destroy(w);

    /* 3. Unfinalized ALIFE01 header recovery (12-ch & 16-ch) */
    char alife12[512], alife16[512], alife_bad[512];
    snprintf(alife12, sizeof(alife12), "%s/rec12.alife", base_dir);
    snprintf(alife16, sizeof(alife16), "%s/rec16.alife", base_dir);
    snprintf(alife_bad, sizeof(alife_bad), "%s/bad.alife", base_dir);

    CHECK(write_synthetic_alife(alife12, 16, 12, 3, 53), "write 12-ch alife failed");
    int nf12 = cfl_alife_recover_header(alife12);
    CHECK(nf12 == 3, "12-ch recover_header should infer 3 frames");
    struct stat st12;
    CHECK(stat(alife12, &st12) == 0, "stat alife12 failed");
    off_t exp12 = (off_t)(72 + 3 * (4 + 16 * 16 * 4 * 3));
    CHECK(st12.st_size == exp12, "12-ch truncated size mismatch");

    CHECK(write_synthetic_alife(alife16, 16, 16, 2, 101), "write 16-ch alife failed");
    int nf16 = cfl_alife_recover_header(alife16);
    CHECK(nf16 == 2, "16-ch recover_header should infer 2 frames");
    struct stat st16;
    CHECK(stat(alife16, &st16) == 0, "stat alife16 failed");
    off_t exp16 = (off_t)(72 + 2 * (4 + 16 * 16 * 4 * 4));
    CHECK(st16.st_size == exp16, "16-ch truncated size mismatch");

    /* Guardrails on short/corrupt ALIFE01 files */
    FILE *bfp = fopen(alife_bad, "wb");
    CHECK(bfp != NULL, "fopen bad alife failed");
    fwrite("SHORT", 1, 5, bfp);
    fclose(bfp);
    CHECK(cfl_alife_recover_header(alife_bad) < 0, "short file must return < 0");

    CHECK(write_synthetic_alife(alife_bad, 0, 12, 0, 0), "write rec_N=0 failed");
    CHECK(cfl_alife_recover_header(alife_bad) < 0, "rec_N=0 must return < 0");

    CHECK(write_synthetic_alife(alife_bad, 16, 33, 0, 0), "write n_ch=33 failed");
    CHECK(cfl_alife_recover_header(alife_bad) < 0, "n_ch=33 must return < 0");

    printf("[PASS] ALIFE01 unfinalized recovery (12-ch: %d frames, 16-ch: %d frames, guards OK)\n",
           nf12, nf16);
    return 0;
}

static int run_worker(const char *ckpt_dir, int target_steps, int delay_ms, unsigned int seed) {
    cfl_ckpt_install_signals();

    char used[512];
    CflWorld *w = cfl_ckpt_load_best(ckpt_dir, used, sizeof(used));
    if (!w) {
        CflParams p = cfl_default_params(256, seed);
        p.n_threads = 1;
        w = cfl_create(&p);
        if (!w) return 2;
        CflGenome g = cfl_founder_proto_swimmer();
        cfl_seed_adult(w, &g, 128.0f, 128.0f, 0.0f, 75.0f);
        cfl_reset_ledger(w);
    }

    CflDualCkpt dc;
    cfl_ckpt_dual_init(&dc, ckpt_dir);

    /* Signal readiness strictly AFTER sigaction + world initialization */
    {
        char ready_tmp[512], ready_dst[512];
        snprintf(ready_tmp, sizeof(ready_tmp), "%s/READY.tmp", ckpt_dir);
        snprintf(ready_dst, sizeof(ready_dst), "%s/READY", ckpt_dir);
        FILE *rfp = fopen(ready_tmp, "w");
        if (!rfp) { cfl_destroy(w); return 5; }
        fputs("1\n", rfp);
        fclose(rfp);
        if (rename(ready_tmp, ready_dst) != 0) { cfl_destroy(w); return 5; }
    }

    struct timespec ts;
    ts.tv_sec = delay_ms / 1000;
    ts.tv_nsec = (long)(delay_ms % 1000) * 1000000L;

    while (w->step_count < target_steps) {
        if (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending()) {
            char saved[512];
            int ok = cfl_ckpt_dual_save(&dc, w, saved, sizeof(saved));
            cfl_ckpt_clear_signals();
            cfl_destroy(w);
            return ok ? 0 : 3;
        }
        cfl_step(w);
        if (delay_ms > 0) nanosleep(&ts, NULL);
        if (cfl_ckpt_sigusr1_pending() || cfl_ckpt_sigterm_pending()) {
            char saved[512];
            int ok = cfl_ckpt_dual_save(&dc, w, saved, sizeof(saved));
            cfl_ckpt_clear_signals();
            cfl_destroy(w);
            return ok ? 0 : 3;
        }
    }

    char saved[512];
    int ok = cfl_ckpt_dual_save(&dc, w, saved, sizeof(saved));
    if (ok && w->step_count >= target_steps) {
        ok = cfl_ckpt_write_done(ckpt_dir, w->step_count);
    }
    cfl_destroy(w);
    return ok ? 0 : 4;
}

static int run_verify_step(const char *ckpt_dir, int min_step, int max_step) {
    char used[512];
    CflWorld *w = cfl_ckpt_load_best(ckpt_dir, used, sizeof(used));
    if (!w) {
        fprintf(stderr, "verify-step: failed to load valid checkpoint from %s\n", ckpt_dir);
        return 1;
    }
    int sc = w->step_count;
    cfl_destroy(w);
    if (sc < min_step || sc > max_step) {
        fprintf(stderr, "verify-step: step_count=%d not in [%d, %d]\n", sc, min_step, max_step);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--unit-tests") == 0) {
        return run_unit_tests(argv[2]);
    }
    if (argc >= 6 && strcmp(argv[1], "--worker") == 0) {
        return run_worker(argv[2], atoi(argv[3]), atoi(argv[4]), (unsigned int)atoi(argv[5]));
    }
    if (argc >= 5 && strcmp(argv[1], "--verify-step") == 0) {
        return run_verify_step(argv[2], atoi(argv[3]), atoi(argv[4]));
    }
    fprintf(stderr, "Invalid args\n");
    return 2;
}
EOF

echo "=== Compiling cfl_ckpt + unit test driver (0 warnings enforced) ==="
"${CC}" ${SYSROOT_FLAGS[@]+"${SYSROOT_FLAGS[@]}"} -O3 -std=c11 -Wall -Wextra -Werror -Isrc ${PLAT_CFLAGS[@]+"${PLAT_CFLAGS[@]}"} \
    src/cfl_core.c src/cfl_ckpt.c "${TMP_DIR}/test_ckpt_driver.c" \
    "${PLAT_LDFLAGS[@]}" -o "${TMP_DIR}/test_ckpt_driver"
echo "[PASS] Compiled cleanly with 0 warnings (-Wall -Wextra -Werror)"

echo "=== Running C unit tests (CRC32, Dual Ckpt, Fallback, DONE, ALIFE01) ==="
"${TMP_DIR}/test_ckpt_driver" --unit-tests "${TMP_DIR}"

echo "=== Running Bash Signal-Forwarding & Wait-Loop Tests (SIGUSR1 & SIGTERM) ==="
cat > "${TMP_DIR}/sim_sbatch.sh" << 'SBATCH_SIM'
#!/usr/bin/env bash
set -uo pipefail
bin="$1"; d1="$2"; d2="$3"; target="$4"; delay_ms="$5"; ready_file="$6"
PIDS=()
PENDING_SIG=""
fwd() {
    local sig="$1"
    local p
    PENDING_SIG="$sig"
    if [ "${#PIDS[@]}" -gt 0 ]; then
        for p in "${PIDS[@]}"; do
            kill -0 "$p" 2>/dev/null && kill "-${sig}" "$p" 2>/dev/null || true
        done
    fi
}
trap "fwd USR1" USR1
trap "fwd TERM" TERM
for pair in "$d1:19001" "$d2:19002"; do
    dir="${pair%%:*}"
    seed="${pair##*:}"
    [ -f "$dir/DONE" ] && continue
    "$bin" --worker "$dir" "$target" "$delay_ms" "$seed" &
    PIDS+=("$!")
done
if [ -n "$ready_file" ]; then
    touch "$ready_file"
fi
[ "${#PIDS[@]}" -eq 0 ] && exit 0
[ -n "$PENDING_SIG" ] && fwd "$PENDING_SIG"
WORST=0
for p in "${PIDS[@]}"; do
    rc=0
    while kill -0 "$p" 2>/dev/null; do
        wait "$p" 2>/dev/null
        rc=$?
    done
    if [ "$rc" -ne 0 ]; then WORST="$rc"; fi
done
exit "$WORST"
SBATCH_SIM
chmod +x "${TMP_DIR}/sim_sbatch.sh"

# Test 3A: SIGUSR1 forwarded to 2 background workers
SIG1_A="${TMP_DIR}/sig_usr1_s1"
SIG1_B="${TMP_DIR}/sig_usr1_s2"
mkdir -p "${SIG1_A}" "${SIG1_B}"
READY1="${TMP_DIR}/ready1"

bash "${TMP_DIR}/sim_sbatch.sh" "${TMP_DIR}/test_ckpt_driver" "${SIG1_A}" "${SIG1_B}" 80 35 "${READY1}" &
WRAP_PID=$!
while [ ! -f "${READY1}" ] || [ ! -f "${SIG1_A}/READY" ] || [ ! -f "${SIG1_B}/READY" ]; do sleep 0.02; done
sleep 0.15
kill -USR1 "${WRAP_PID}"
wait "${WRAP_PID}"
RC=$?
if [ "${RC}" -ne 0 ]; then
    echo "FAIL: SIGUSR1 wrapper exited with ${RC}" >&2
    exit 1
fi
if [ -f "${SIG1_A}/DONE" ] || [ -f "${SIG1_B}/DONE" ]; then
    echo "FAIL: DONE marker must NOT be written on SIGUSR1 preemption" >&2
    exit 1
fi
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG1_A}" 1 79
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG1_B}" 1 79
echo "[PASS] SIGUSR1 forwarded to 2 background workers -> clean checkpoint without DONE"

# Test 3B: SIGTERM forwarded -> clean checkpoint without DONE -> resume to completion -> DONE written
SIG2_A="${TMP_DIR}/sig_term_s1"
SIG2_B="${TMP_DIR}/sig_term_s2"
mkdir -p "${SIG2_A}" "${SIG2_B}"
READY2="${TMP_DIR}/ready2"

bash "${TMP_DIR}/sim_sbatch.sh" "${TMP_DIR}/test_ckpt_driver" "${SIG2_A}" "${SIG2_B}" 30 40 "${READY2}" &
WRAP_PID=$!
while [ ! -f "${READY2}" ] || [ ! -f "${SIG2_A}/READY" ] || [ ! -f "${SIG2_B}/READY" ]; do sleep 0.02; done
sleep 0.15
kill -TERM "${WRAP_PID}"
wait "${WRAP_PID}"
RC=$?
if [ "${RC}" -ne 0 ]; then
    echo "FAIL: SIGTERM wrapper exited with ${RC}" >&2
    exit 1
fi
if [ -f "${SIG2_A}/DONE" ] || [ -f "${SIG2_B}/DONE" ]; then
    echo "FAIL: DONE marker must NOT be written on SIGTERM preemption" >&2
    exit 1
fi
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG2_A}" 1 29
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG2_B}" 1 29
echo "[PASS] SIGTERM forwarded to background workers -> clean checkpoint without DONE"

# Resume to completion (target=30)
bash "${TMP_DIR}/sim_sbatch.sh" "${TMP_DIR}/test_ckpt_driver" "${SIG2_A}" "${SIG2_B}" 30 5 ""
if [ ! -f "${SIG2_A}/DONE" ] || [ ! -f "${SIG2_B}/DONE" ]; then
    echo "FAIL: DONE marker missing after completing target steps" >&2
    exit 1
fi
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG2_A}" 30 30
"${TMP_DIR}/test_ckpt_driver" --verify-step "${SIG2_B}" 30 30
echo "[PASS] Auto-resume reached target_steps=30 and wrote DONE markers"

# Short-circuit check when DONE is present
bash "${TMP_DIR}/sim_sbatch.sh" "${TMP_DIR}/test_ckpt_driver" "${SIG2_A}" "${SIG2_B}" 30 5 ""
echo "[PASS] DONE short-circuit exited 0 immediately"

# Optional exp19_cfl CLI smoke test once M3b wires --ckpt-dir
if [ -x "./exp19_cfl" ] && grep -q -- "--ckpt-dir" experiments/exp19_cfl.c 2>/dev/null; then
    echo "=== Running optional exp19_cfl --ckpt-dir smoke test ==="
    EXP_CKPT_DIR="${TMP_DIR}/exp19_ckpt"
    mkdir -p "${EXP_CKPT_DIR}"
    ./exp19_cfl --mode evolve --N 256 --steps 10 --target-steps 10 --ckpt-dir "${EXP_CKPT_DIR}" --ckpt-interval-sec 1 >/dev/null
    if [ -f "${EXP_CKPT_DIR}/DONE" ]; then
        echo "[PASS] exp19_cfl --ckpt-dir smoke test passed"
    fi
fi

echo "=== Checking jobs/cfl_s3df.sbatch syntax ==="
bash -n jobs/cfl_s3df.sbatch
echo "[PASS] ALL CHECKPOINT & SIGNAL TESTS PASSED"
