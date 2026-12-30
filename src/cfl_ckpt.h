#ifndef CFL_CKPT_H
#define CFL_CKPT_H

#include "cfl_core.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CFL_CKPT_TRAILER_MAGIC 0x43464C434B505431ULL

typedef struct {
    char dir[512];
    int  next_idx; /* 0 -> ckpt_a.cfl, 1 -> ckpt_b.cfl */
} CflDualCkpt;

/* Signal traps (SIGUSR1 / SIGTERM): handlers only set volatile sig_atomic_t flags. */
void cfl_ckpt_install_signals(void);
bool cfl_ckpt_sigusr1_pending(void);
bool cfl_ckpt_sigterm_pending(void);
void cfl_ckpt_clear_signals(void);

/* Self-contained IEEE-802.3 CRC32 (no -lz dependency). Pass init_crc = 0 for a full buffer. */
uint32_t cfl_ckpt_crc32(uint32_t init_crc, const void *data, size_t len);

/* Verify CFLSNAP1 magic + version + trailer magic + payload length + CRC32.
 * Returns 1 if valid (setting *out_step_count if non-NULL), 0 otherwise. */
int cfl_ckpt_verify_file(const char *path, int32_t *out_step_count);

/* Atomic verified save: writes <path>.tmp, appends 16-byte CRC32 trailer,
 * fflush + fsync(file) + fclose + rename + fsync(dir). Returns 1 on success, 0 on failure. */
int cfl_ckpt_save_verified(const CflWorld *w, const char *path);

/* Verified load: validates CRC32 trailer before calling cfl_load(path).
 * Returns newly allocated CflWorld * on success, NULL on failure. */
CflWorld *cfl_ckpt_load_verified(const char *path);

/* Dual alternating checkpoint manager (ckpt_a.cfl / ckpt_b.cfl). */
void      cfl_ckpt_dual_init(CflDualCkpt *dc, const char *dir);
int       cfl_ckpt_dual_save(CflDualCkpt *dc, const CflWorld *w, char *out_path, size_t out_cap);
CflWorld *cfl_ckpt_load_best(const char *dir, char *used_path, size_t cap);

/* Recover unfinalized ALIFE01 replay file (truncates trailing partial frame, patches n_frames, fsyncs).
 * Returns inferred n_frames (>= 0) on success, -1 on invalid/corrupt header. */
int cfl_alife_recover_header(const char *alife_path);

/* Atomic DONE marker (<dir>/DONE.tmp -> fsync -> rename -> fsync(dir)). Returns 1 on success, 0 on error. */
int  cfl_ckpt_write_done(const char *dir, int step_count);
bool cfl_ckpt_is_done(const char *dir);

#ifdef __cplusplus
}
#endif

#endif /* CFL_CKPT_H */
