#!/bin/bash
#SBATCH --job-name=cfl_v3
#SBATCH --partition=ampere
#SBATCH --account=ad:beamphysics
## Alternative preemptable Ada GPU (uncomment lines below and comment ampere/ad:beamphysics above):
##SBATCH --partition=ada
##SBATCH --account=ad:default
##SBATCH --qos=preemptable
##SBATCH --exclude=sdfada004,sdfada011,sdfada013,sdfada017
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@120
#SBATCH --open-mode=append
#SBATCH --output=/sdf/scratch/users/a/aosman/cfl_runs/%x_%j.log
#SBATCH --error=/sdf/scratch/users/a/aosman/cfl_runs/%x_%j.log

# =============================================================================
# SLAC S3DF CUDA + WekaFS Auto-Resume SLURM Orchestration for Combinatorial Flow-Lenia
#
# Usage / Chained Auto-Resume Helper (`submit_chain.sh` workflow):
#   1. On S3DF login/iana node inside repo root:
#        make cfl_cuda
#        sha256sum src/cfl_core.h src/cfl_core.c src/cfl_ckpt.h src/cfl_ckpt.c \
#                  src/cfl_cuda.h src/cfl_cuda.cu src/sim_core.h \
#                  jobs/cfl_s3df.sbatch Makefile > manifest.sha256
#   2. Prepare scratch run directory (needed before first --output log opens):
#        RUN_NAME="cfl_v3_flagship_512"
#        mkdir -p "/sdf/scratch/users/a/aosman/cfl_runs"
#   3. Submit a K-link --dependency=afterany chain (handles CANCEL-mode preemption):
#        CHAIN_LINKS=6
#        PREV=""
#        for k in $(seq 1 "$CHAIN_LINKS"); do
#            DEP=()
#            [ -n "$PREV" ] && DEP=(--dependency="afterany:${PREV}")
#            PREV=$(sbatch --parsable "${DEP[@]}" \
#                --export=ALL,RUN_NAME="$RUN_NAME",SEEDS="19001",WORLD_N=512,TARGET_STEPS=400000 \
#                jobs/cfl_s3df.sbatch)
#            echo "Submitted chain link $k/$CHAIN_LINKS -> job $PREV"
#        done
#   Once all seeds write ckpt/DONE, remaining chained jobs exit 0 immediately.
# =============================================================================

set -uo pipefail

# --- Configurable Run Parameters ---
WORK_ROOT="${WORK_ROOT:-/sdf/scratch/users/a/aosman/cfl_runs}"
USER_SCRATCH_ROOT="${USER_SCRATCH_ROOT:-/sdf/scratch/users/a/aosman}"
RUN_NAME="${RUN_NAME:-cfl_v3_run}"
CODE_DIR="${CODE_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
BIN_PATH="${BIN_PATH:-${CODE_DIR}/cfl_cuda}"

SEEDS="${SEEDS:-19001}"
WORLD_N="${WORLD_N:-512}"
TARGET_STEPS="${TARGET_STEPS:-400000}"
CKPT_INTERVAL_SEC="${CKPT_INTERVAL_SEC:-180}"
SNAP_EVERY="${SNAP_EVERY:-100000}"
TL_RES="${TL_RES:-256}"
TL_STRIDE="${TL_STRIDE:-400}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

QUOTA_GB="${QUOTA_GB:-100}"
QUOTA_WARN_GB="${QUOTA_WARN_GB:-85}"
QUOTA_HARD_GB="${QUOTA_HARD_GB:-95}"
ALLOW_NO_MANIFEST="${ALLOW_NO_MANIFEST:-0}"
IGNORE_QUOTA="${IGNORE_QUOTA:-0}"

RUN_DIR="${WORK_ROOT}/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

echo "============================================================"
echo "CFL S3DF Job ${SLURM_JOB_ID:-local} | host=$(hostname) | $(date)"
echo "CODE_DIR=${CODE_DIR}"
echo "RUN_DIR=${RUN_DIR}"
echo "SEEDS=${SEEDS} | WORLD_N=${WORLD_N} | TARGET_STEPS=${TARGET_STEPS}"
echo "============================================================"

# --- 1. Code Snapshot Integrity Check ---
if [ -f "${CODE_DIR}/manifest.sha256" ]; then
    echo "[CHECK] Verifying code snapshot integrity (manifest.sha256)..."
    if ! (cd "${CODE_DIR}" && sha256sum -c manifest.sha256); then
        echo "[FATAL] sha256sum -c manifest.sha256 failed! Aborting." >&2
        exit 2
    fi
else
    if [ "${ALLOW_NO_MANIFEST}" = "1" ]; then
        echo "[WARN] manifest.sha256 not found; continuing because ALLOW_NO_MANIFEST=1" >&2
    else
        echo "[FATAL] ${CODE_DIR}/manifest.sha256 missing (set ALLOW_NO_MANIFEST=1 to override)." >&2
        exit 2
    fi
fi

if [ ! -x "${BIN_PATH}" ]; then
    echo "[FATAL] Executable not found or not executable: ${BIN_PATH}" >&2
    exit 2
fi

# --- 2. 100 GB WekaFS Quota Check & Replay Budget Calculation ---
USED_GB=0
if command -v lfs >/dev/null 2>&1 && [ -d "${USER_SCRATCH_ROOT}" ]; then
    # lfs quota -u <user> /sdf/scratch outputs kbytes in column 2 on quota line
    LFS_KB=$(lfs quota -u "${USER:-aosman}" /sdf/scratch 2>/dev/null | awk '/\/sdf\/scratch/{getline; print $1}' || true)
    if [[ "${LFS_KB:-}" =~ ^[0-9]+$ ]]; then
        USED_GB=$(( (LFS_KB + 1048575) / 1048576 ))
    fi
fi
if [ "${USED_GB}" -eq 0 ] && [ -d "${USER_SCRATCH_ROOT}" ]; then
    DU_MB=$(du -sm "${USER_SCRATCH_ROOT}" 2>/dev/null | awk '{print $1}' || echo "0")
    if [[ "${DU_MB:-}" =~ ^[0-9]+$ ]]; then
        USED_GB=$(( (DU_MB + 1023) / 1024 ))
    fi
fi

read -r -a SEED_ARR <<< "${SEEDS}"
N_SEEDS=${#SEED_ARR[@]}
N_PLANES=5 # 20-channel ALIFE01 v3.1 (Core/Prop/F0/B, Lin/F1/Shell/Eye, Fdet/Gl/Pred/Bz, Gang/Tox/Plume/Fin, Tent)
FRAME_BYTES=$(( 4 + TL_RES * TL_RES * 4 * N_PLANES ))
FRAMES_EST=$(( (TARGET_STEPS / TL_STRIDE) + 1 ))
REPLAY_BYTES_EST=$(( N_SEEDS * FRAMES_EST * FRAME_BYTES ))
REPLAY_MB_EST=$(( (REPLAY_BYTES_EST + 1048575) / 1048576 ))
N_SNAPS_EST=0
if [ "${SNAP_EVERY}" -gt 0 ] 2>/dev/null; then
    N_SNAPS_EST=$(( TARGET_STEPS / SNAP_EVERY ))
fi
CKPT_MB_EST=$(( N_SEEDS * (2 + N_SNAPS_EST) * 32 )) # 2 alternating ckpts + milestone snaps (~32 MB each at 512x512)
PROJ_TOTAL_GB=$(( USED_GB + (REPLAY_MB_EST + CKPT_MB_EST + 1023) / 1024 ))

echo "[QUOTA] WekaFS user scratch used=${USED_GB} GB / ${QUOTA_GB} GB limit"
echo "[BUDGET] ${N_SEEDS} seed(s) x ${FRAMES_EST} frames (${TL_RES}x${TL_RES}, 20-ch) = ~${REPLAY_MB_EST} MB replay + ~${CKPT_MB_EST} MB ckpt (projected total ~${PROJ_TOTAL_GB} GB)"

if [ "${USED_GB}" -ge "${QUOTA_HARD_GB}" ] && [ "${IGNORE_QUOTA}" != "1" ]; then
    echo "[FATAL] Scratch usage ${USED_GB} GB >= hard stop ${QUOTA_HARD_GB} GB (100 GB WekaFS quota). Archive to /sdf/data/ad/... first." >&2
    exit 3
fi
if [ "${PROJ_TOTAL_GB}" -gt "${QUOTA_GB}" ] && [ "${IGNORE_QUOTA}" != "1" ]; then
    echo "[FATAL] Projected total ${PROJ_TOTAL_GB} GB exceeds ${QUOTA_GB} GB quota. Increase TL_STRIDE (currently ${TL_STRIDE}) or lower TL_RES (${TL_RES})." >&2
    exit 3
fi
if [ "${USED_GB}" -ge "${QUOTA_WARN_GB}" ]; then
    echo "[WARN] Scratch usage ${USED_GB} GB >= warn threshold ${QUOTA_WARN_GB} GB." >&2
fi

# --- Helper: infer latest valid checkpoint step for per-invocation replay segment naming ---
infer_resume_step() {
    local ckpt_dir="$1"
    if command -v python3 >/dev/null 2>&1; then
        python3 - "$ckpt_dir" <<'PYEOF'
import os, struct, sys
d = sys.argv[1]
best = 0
for fn in ("ckpt_a.cfl", "ckpt_b.cfl"):
    p = os.path.join(d, fn)
    if not os.path.isfile(p):
        continue
    try:
        with open(p, "rb") as f:
            hdr = f.read(24)
            if len(hdr) == 24 and hdr[:8] == b"CFLSNAP1":
                step = struct.unpack("<i", hdr[20:24])[0]
                if step > best:
                    best = step
    except OSError:
        pass
print(best)
PYEOF
    else
        echo "0"
    fi
}

# --- 3. Install Signal Traps Early & Launch Per-Seed Background Workers ---
PIDS=()
ACTIVE_SEEDS=()
PENDING_SIG=""

forward_signal() {
    local sig="$1"
    local p
    PENDING_SIG="$sig"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Batch shell caught SIG${sig}; forwarding to ${#PIDS[@]} worker(s): ${PIDS[*]-}" >&2
    if [ "${#PIDS[@]}" -gt 0 ]; then
        for p in "${PIDS[@]}"; do
            if kill -0 "$p" 2>/dev/null; then
                kill "-${sig}" "$p" 2>/dev/null || true
            fi
        done
    fi
}

trap 'forward_signal USR1' USR1
trap 'forward_signal TERM' TERM

for S in "${SEED_ARR[@]}"; do
    SEED_DIR="${RUN_DIR}/seed_${S}"
    CKPT_DIR="${SEED_DIR}/ckpt"
    mkdir -p "${CKPT_DIR}"

    if [ -f "${CKPT_DIR}/DONE" ]; then
        echo "[SKIP] Seed ${S} already marked DONE (${CKPT_DIR}/DONE)."
        continue
    fi

    RESUME_STEP=$(infer_resume_step "${CKPT_DIR}")
    TL_PREFIX="${SEED_DIR}/tl_t${RESUME_STEP}"
    if [ -e "${TL_PREFIX}.alife" ]; then
        TL_PREFIX="${SEED_DIR}/tl_t${RESUME_STEP}_j${SLURM_JOB_ID:-$$}"
    fi

    echo "[LAUNCH] Seed ${S}: resume_step=${RESUME_STEP}, ckpt_dir=${CKPT_DIR}, tl=${TL_PREFIX}.alife"
    # Note: --resume-dir loads best valid ckpt_a/ckpt_b if present, else starts fresh at t=0.
    # Extra args can be passed via EXTRA_ARGS (e.g. "--swimmer" or "--threads 4").
    # shellcheck disable=SC2086
    "${BIN_PATH}" \
        --mode evolve \
        --N "${WORLD_N}" \
        --seed "${S}" \
        --target-steps "${TARGET_STEPS}" \
        --ckpt-dir "${CKPT_DIR}" \
        --resume-dir "${CKPT_DIR}" \
        --ckpt-interval-sec "${CKPT_INTERVAL_SEC}" \
        --snap-every "${SNAP_EVERY}" \
        --tl-out "${TL_PREFIX}" \
        --tl-res "${TL_RES}" \
        --tl-stride "${TL_STRIDE}" \
        ${EXTRA_ARGS} \
        > "${SEED_DIR}/worker_${SLURM_JOB_ID:-local}.stdout" \
        2> "${SEED_DIR}/worker_${SLURM_JOB_ID:-local}.stderr" &
    PIDS+=("$!")
    ACTIVE_SEEDS+=("${S}")
done

# Short-circuit cleanly when all seeds are DONE so afterany chains stop without wasting GPU time.
if [ "${#PIDS[@]}" -eq 0 ]; then
    echo "[COMPLETE] All seeds in ${RUN_DIR} have DONE markers. Exiting 0 cleanly."
    exit 0
fi

# If a signal arrived while spawning workers, forward it now.
if [ -n "${PENDING_SIG}" ]; then
    forward_signal "${PENDING_SIG}"
fi

# --- 4. Robust Signal-Safe Wait Loop ---
# Bash interrupts `wait` immediately on trapped signals while children are still flushing
# checkpoints; looping on `kill -0` ensures we wait until every worker finishes saving & exits.
WORST_RC=0
for idx in "${!PIDS[@]}"; do
    p="${PIDS[$idx]}"
    s="${ACTIVE_SEEDS[$idx]}"
    rc=0
    while kill -0 "$p" 2>/dev/null; do
        wait "$p" 2>/dev/null
        rc=$?
    done
    # Capture non-zero exit codes (including unexpected signal terminations)
    if [ "$rc" -ne 0 ]; then
        echo "[WARN] Seed ${s} (pid ${p}) exited with status ${rc}" >&2
        WORST_RC="$rc"
    else
        echo "[EXIT] Seed ${s} (pid ${p}) finished (wait rc=${rc}, done=$( [ -f "${RUN_DIR}/seed_${s}/ckpt/DONE" ] && echo yes || echo no ))"
    fi
done

exit "${WORST_RC}"
