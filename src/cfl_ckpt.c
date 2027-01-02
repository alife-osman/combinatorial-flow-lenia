#define _POSIX_C_SOURCE 200809L

#include "cfl_ckpt.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint64_t magic;
    uint32_t crc32;
    uint32_t len_lo;
} CflCkptTrailer;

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
} CflAlifeHdrWire;

_Static_assert(sizeof(CflCkptTrailer) == 16, "CflCkptTrailer must be 16 bytes");
_Static_assert(sizeof(CflAlifeHdrWire) == 72, "CflAlifeHdrWire must be 72 bytes");

/* =========================================================================
 * Signal Handling (SIGUSR1 & SIGTERM)
 * ========================================================================= */
static volatile sig_atomic_t g_sigusr1_pending = 0;
static volatile sig_atomic_t g_sigterm_pending = 0;

static void cfl_sigusr1_handler(int sig) {
    (void)sig;
    g_sigusr1_pending = 1;
}

static void cfl_sigterm_handler(int sig) {
    (void)sig;
    g_sigterm_pending = 1;
}

void cfl_ckpt_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* No SA_RESTART; handlers only set sig_atomic_t flags */

    sa.sa_handler = cfl_sigusr1_handler;
    sigaction(SIGUSR1, &sa, NULL);

    sa.sa_handler = cfl_sigterm_handler;
    sigaction(SIGTERM, &sa, NULL);
}

bool cfl_ckpt_sigusr1_pending(void) {
    return g_sigusr1_pending != 0;
}

bool cfl_ckpt_sigterm_pending(void) {
    return g_sigterm_pending != 0;
}

void cfl_ckpt_clear_signals(void) {
    g_sigusr1_pending = 0;
    g_sigterm_pending = 0;
}

/* =========================================================================
 * Self-Contained IEEE-802.3 CRC32
 * ========================================================================= */
uint32_t cfl_ckpt_crc32(uint32_t init_crc, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = init_crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

/* =========================================================================
 * POSIX Durability Helpers
 * ========================================================================= */
static int fsync_fd_retry(int fd) {
    for (;;) {
        if (fsync(fd) == 0) return 0;
        if (errno == EINTR) continue;
        return -1;
    }
}

static int fsync_parent_dir(const char *path) {
    char dir_buf[1024];
    const char *slash = strrchr(path, '/');
    if (!slash) {
        snprintf(dir_buf, sizeof(dir_buf), ".");
    } else if (slash == path) {
        snprintf(dir_buf, sizeof(dir_buf), "/");
    } else {
        size_t dlen = (size_t)(slash - path);
        if (dlen >= sizeof(dir_buf)) return -1;
        memcpy(dir_buf, path, dlen);
        dir_buf[dlen] = '\0';
    }
    int dfd;
    do {
        dfd = open(dir_buf, O_RDONLY);
    } while (dfd < 0 && errno == EINTR);
    if (dfd < 0) return -1;

    int rc = fsync_fd_retry(dfd);
    int saved_err = errno;
    close(dfd);
    if (rc != 0 && (saved_err == EINVAL || saved_err == ENOTSUP)) {
        return 0; /* Filesystem does not support directory fsync */
    }
    return rc;
}

static int read_exact_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_exact_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t put = 0;
    while (put < n) {
        ssize_t w = write(fd, p + put, n - put);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        put += (size_t)w;
    }
    return 0;
}

/* =========================================================================
 * Verified Checksums & Atomic CFLSNAP1 Save / Load
 * ========================================================================= */
int cfl_ckpt_verify_file(const char *path, int32_t *out_step_count) {
    if (!path || path[0] == '\0') return 0;

    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;

    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode)) {
        fclose(fp);
        return 0;
    }
    /* Minimum valid file: 24-byte CFLSNAP1 header prefix + 16-byte trailer */
    if (st.st_size < (off_t)(24 + sizeof(CflCkptTrailer))) {
        fclose(fp);
        return 0;
    }

    uint64_t file_size = (uint64_t)st.st_size;
    uint64_t payload_len = file_size - (uint64_t)sizeof(CflCkptTrailer);

    uint8_t buf[65536];
    uint8_t hdr24[24];
    size_t hdr_collected = 0;
    uint32_t crc = 0;
    uint64_t rem = payload_len;

    while (rem > 0) {
        size_t chunk = (rem > sizeof(buf)) ? sizeof(buf) : (size_t)rem;
        size_t nread = fread(buf, 1, chunk, fp);
        if (nread != chunk) {
            fclose(fp);
            return 0;
        }
        if (hdr_collected < sizeof(hdr24)) {
            size_t take = sizeof(hdr24) - hdr_collected;
            if (take > nread) take = nread;
            memcpy(hdr24 + hdr_collected, buf, take);
            hdr_collected += take;
        }
        crc = cfl_ckpt_crc32(crc, buf, nread);
        rem -= nread;
    }

    if (hdr_collected < sizeof(hdr24)) {
        fclose(fp);
        return 0;
    }
    if (memcmp(hdr24, "CFLSNAP1", 8) != 0) {
        fclose(fp);
        return 0;
    }

    uint32_t ver = 0;
    int32_t max_orgs = 0;
    int32_t step_count = 0;
    memcpy(&ver, hdr24 + 8, sizeof(ver));
    memcpy(&max_orgs, hdr24 + 12, sizeof(max_orgs));
    memcpy(&step_count, hdr24 + 20, sizeof(step_count));
    if (ver < 2u || ver > 9u || max_orgs <= 0 || step_count < 0) {
        fclose(fp);
        return 0;
    }

    CflCkptTrailer tr;
    if (fread(&tr, sizeof(tr), 1, fp) != 1) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    if (tr.magic != CFL_CKPT_TRAILER_MAGIC) return 0;
    if (tr.len_lo != (uint32_t)(payload_len & 0xFFFFFFFFULL)) return 0;
    if (tr.crc32 != crc) return 0;

    if (out_step_count) *out_step_count = step_count;
    return 1;
}

int cfl_ckpt_save_verified(const CflWorld *w, const char *path) {
    if (!w || !path || path[0] == '\0') return 0;

    char tmp_path[1024];
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", path);
    if (n < 0 || (size_t)n >= sizeof(tmp_path)) return 0;

    if (!cfl_save(w, tmp_path)) {
        unlink(tmp_path);
        return 0;
    }

    FILE *fp = fopen(tmp_path, "r+b");
    if (!fp) {
        unlink(tmp_path);
        return 0;
    }

    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    uint64_t payload_len = (uint64_t)st.st_size;

    /* Verify minimum expected payload size so silent fwrite truncation in cfl_save cannot pass */
    uint64_t wtot = (uint64_t)(size_t)w->p.N * (uint64_t)(size_t)w->p.N;
    uint64_t ttot = (uint64_t)(size_t)CFL_TILE_SIZE * (uint64_t)(size_t)CFL_TILE_SIZE;
    uint64_t total_ch = 0;
    for (int i = 0; i < w->max_orgs; i++) {
        if (w->orgs[i].alive) total_ch += (uint64_t)(size_t)w->orgs[i].genome.n_ch;
    }
    uint64_t min_bytes = 24ULL + 4ULL * wtot * (uint64_t)sizeof(float) + 4ULL +
                         total_ch * ttot * (uint64_t)sizeof(float);
    if (payload_len < min_bytes) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    uint8_t buf[65536];
    uint8_t hdr24[24];
    size_t hdr_collected = 0;
    uint32_t crc = 0;
    uint64_t rem = payload_len;

    while (rem > 0) {
        size_t chunk = (rem > sizeof(buf)) ? sizeof(buf) : (size_t)rem;
        size_t nread = fread(buf, 1, chunk, fp);
        if (nread != chunk) {
            fclose(fp);
            unlink(tmp_path);
            return 0;
        }
        if (hdr_collected < sizeof(hdr24)) {
            size_t take = sizeof(hdr24) - hdr_collected;
            if (take > nread) take = nread;
            memcpy(hdr24 + hdr_collected, buf, take);
            hdr_collected += take;
        }
        crc = cfl_ckpt_crc32(crc, buf, nread);
        rem -= nread;
    }

    if (hdr_collected < sizeof(hdr24) || memcmp(hdr24, "CFLSNAP1", 8) != 0) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    if (fseeko(fp, (off_t)payload_len, SEEK_SET) != 0) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    CflCkptTrailer tr;
    tr.magic = CFL_CKPT_TRAILER_MAGIC;
    tr.crc32 = crc;
    tr.len_lo = (uint32_t)(payload_len & 0xFFFFFFFFULL);

    if (fwrite(&tr, sizeof(tr), 1, fp) != 1 || fflush(fp) != 0) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    if (fsync_fd_retry(fileno(fp)) != 0) {
        fclose(fp);
        unlink(tmp_path);
        return 0;
    }

    if (fclose(fp) != 0) {
        unlink(tmp_path);
        return 0;
    }

    if (rename(tmp_path, path) != 0) {
        unlink(tmp_path);
        return 0;
    }

    if (fsync_parent_dir(path) != 0) {
        return 0;
    }

    return 1;
}

CflWorld *cfl_ckpt_load_verified(const char *path) {
    if (!cfl_ckpt_verify_file(path, NULL)) {
        return NULL;
    }
    return cfl_load(path);
}

/* =========================================================================
 * Dual Alternating Checkpoint Manager (ckpt_a.cfl / ckpt_b.cfl)
 * ========================================================================= */
static int build_dir_file_path(char *out, size_t cap, const char *dir, const char *name) {
    size_t dlen = strlen(dir);
    while (dlen > 1 && dir[dlen - 1] == '/') dlen--;
    int n;
    if (dlen == 1 && dir[0] == '/') {
        n = snprintf(out, cap, "/%s", name);
    } else {
        n = snprintf(out, cap, "%.*s/%s", (int)dlen, dir, name);
    }
    return (n >= 0 && (size_t)n < cap) ? 1 : 0;
}

void cfl_ckpt_dual_init(CflDualCkpt *dc, const char *dir) {
    if (!dc) return;
    memset(dc, 0, sizeof(*dc));
    if (!dir || dir[0] == '\0') dir = ".";

    size_t dlen = strlen(dir);
    while (dlen > 1 && dir[dlen - 1] == '/') dlen--;
    if (dlen >= sizeof(dc->dir)) dlen = sizeof(dc->dir) - 1;
    memcpy(dc->dir, dir, dlen);
    dc->dir[dlen] = '\0';

    char pa[1024], pb[1024];
    int32_t sa = -1, sb = -1;
    int va = build_dir_file_path(pa, sizeof(pa), dc->dir, "ckpt_a.cfl")
             ? cfl_ckpt_verify_file(pa, &sa) : 0;
    int vb = build_dir_file_path(pb, sizeof(pb), dc->dir, "ckpt_b.cfl")
             ? cfl_ckpt_verify_file(pb, &sb) : 0;

    if (va && vb) {
        dc->next_idx = (sa >= sb) ? 1 : 0;
    } else if (va) {
        dc->next_idx = 1;
    } else {
        dc->next_idx = 0;
    }
}

int cfl_ckpt_dual_save(CflDualCkpt *dc, const CflWorld *w, char *out_path, size_t out_cap) {
    if (!dc || !w) return 0;
    const char *fname = (dc->next_idx == 0) ? "ckpt_a.cfl" : "ckpt_b.cfl";
    char target[1024];
    if (!build_dir_file_path(target, sizeof(target), dc->dir, fname)) return 0;

    if (!cfl_ckpt_save_verified(w, target)) return 0;

    dc->next_idx ^= 1;
    if (out_path && out_cap > 0) {
        snprintf(out_path, out_cap, "%s", target);
    }
    return 1;
}

CflWorld *cfl_ckpt_load_best(const char *dir, char *used_path, size_t cap) {
    if (used_path && cap > 0) used_path[0] = '\0';
    if (!dir || dir[0] == '\0') return NULL;

    char pa[1024], pb[1024];
    if (!build_dir_file_path(pa, sizeof(pa), dir, "ckpt_a.cfl")) return NULL;
    if (!build_dir_file_path(pb, sizeof(pb), dir, "ckpt_b.cfl")) return NULL;

    int32_t sa = -1, sb = -1;
    int va = cfl_ckpt_verify_file(pa, &sa);
    int vb = cfl_ckpt_verify_file(pb, &sb);

    const char *order[2] = { NULL, NULL };
    if (va && vb) {
        if (sb >= sa) { order[0] = pb; order[1] = pa; }
        else          { order[0] = pa; order[1] = pb; }
    } else if (va) {
        order[0] = pa;
    } else if (vb) {
        order[0] = pb;
    } else {
        return NULL;
    }

    for (int k = 0; k < 2; k++) {
        if (!order[k]) continue;
        CflWorld *w = cfl_load(order[k]);
        if (w) {
            if (used_path && cap > 0) {
                snprintf(used_path, cap, "%s", order[k]);
            }
            return w;
        }
    }
    return NULL;
}

/* =========================================================================
 * ALIFE01 Replay Segment Recovery
 * ========================================================================= */
int cfl_alife_recover_header(const char *alife_path) {
    if (!alife_path || alife_path[0] == '\0') return -1;

    int fd;
    do {
        fd = open(alife_path, O_RDWR);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)sizeof(CflAlifeHdrWire)) {
        close(fd);
        return -1;
    }

    CflAlifeHdrWire hdr;
    if (read_exact_fd(fd, &hdr, sizeof(hdr)) != 0) {
        close(fd);
        return -1;
    }

    if (memcmp(hdr.magic, "ALIFE01", 7) != 0 || (hdr.magic[7] != '\0' && hdr.magic[7] != ' ')) {
        close(fd);
        return -1;
    }
    if (hdr.rec_N == 0u || hdr.rec_N > 8192u) {
        close(fd);
        return -1;
    }
    if (hdr.n_channels < 1u || hdr.n_channels > 32u) {
        close(fd);
        return -1;
    }

    uint32_t n_planes = (hdr.n_channels + 3u) / 4u;
    if (n_planes < 3u) n_planes = 3u;

    uint64_t fsize = 4ULL + (uint64_t)hdr.rec_N * (uint64_t)hdr.rec_N * 4ULL * (uint64_t)n_planes;
    if (fsize <= 4ULL) {
        close(fd);
        return -1;
    }

    uint64_t data_bytes = (uint64_t)st.st_size - (uint64_t)sizeof(CflAlifeHdrWire);
    uint64_t n_frames64 = data_bytes / fsize;
    if (n_frames64 > 2147483647ULL) {
        close(fd);
        return -1;
    }

    uint64_t valid_size = (uint64_t)sizeof(CflAlifeHdrWire) + n_frames64 * fsize;
    if ((uint64_t)st.st_size != valid_size) {
        int trc;
        do {
            trc = ftruncate(fd, (off_t)valid_size);
        } while (trc != 0 && errno == EINTR);
        if (trc != 0) {
            close(fd);
            return -1;
        }
    }

    if (hdr.n_frames != (uint32_t)n_frames64) {
        hdr.n_frames = (uint32_t)n_frames64;
        if (lseek(fd, 0, SEEK_SET) != 0 || write_exact_fd(fd, &hdr, sizeof(hdr)) != 0) {
            close(fd);
            return -1;
        }
    }

    if (fsync_fd_retry(fd) != 0) {
        close(fd);
        return -1;
    }

    if (close(fd) != 0) return -1;
    return (int)n_frames64;
}

/* =========================================================================
 * Atomic DONE Markers
 * ========================================================================= */
int cfl_ckpt_write_done(const char *dir, int step_count) {
    if (!dir || dir[0] == '\0') return 0;

    char tmp[1024], dst[1024];
    if (!build_dir_file_path(tmp, sizeof(tmp), dir, "DONE.tmp")) return 0;
    if (!build_dir_file_path(dst, sizeof(dst), dir, "DONE")) return 0;

    FILE *fp = fopen(tmp, "w");
    if (!fp) return 0;

    if (fprintf(fp, "step=%d\n", step_count) < 0 || fflush(fp) != 0) {
        fclose(fp);
        unlink(tmp);
        return 0;
    }
    if (fsync_fd_retry(fileno(fp)) != 0) {
        fclose(fp);
        unlink(tmp);
        return 0;
    }
    if (fclose(fp) != 0) {
        unlink(tmp);
        return 0;
    }
    if (rename(tmp, dst) != 0) {
        unlink(tmp);
        return 0;
    }
    if (fsync_parent_dir(dst) != 0) {
        return 0;
    }
    return 1;
}

bool cfl_ckpt_is_done(const char *dir) {
    if (!dir || dir[0] == '\0') return false;
    char dst[1024];
    if (!build_dir_file_path(dst, sizeof(dst), dir, "DONE")) return false;
    struct stat st;
    return (stat(dst, &st) == 0 && S_ISREG(st.st_mode));
}
