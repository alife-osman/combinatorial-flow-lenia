#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

REQUIRE_CUDA=0
STEPS="${STEPS:-400}"
WORLD_N="${WORLD_N:-256}"
for arg in "$@"; do
    case "${arg}" in
        --require-cuda) REQUIRE_CUDA=1 ;;
        *) echo "Usage: $0 [--require-cuda]" >&2; exit 2 ;;
    esac
done

echo "=== 1. Verifying SLURM batch script syntax ==="
bash -n jobs/cfl_s3df.sbatch
echo "[PASS] bash -n jobs/cfl_s3df.sbatch"

echo "=== 2. Running host checkpoint & signal-trap verification ==="
bash scripts/test_ckpt_signals.sh

echo "=== 3. Checking CUDA toolchain (nvcc) ==="
if ! command -v nvcc >/dev/null 2>&1; then
    echo "[INFO] nvcc not found on $(uname -s) ($(hostname))."
    echo "[INFO] Skipping live CUDA kernel build & GPU resume_test on this host."
    echo "[INFO] On SLAC S3DF (ada/iana), run:"
    echo "         make cfl_cuda"
    echo "         ./cfl_cuda --mode parity --N ${WORLD_N}"
    echo "         ./cfl_cuda --mode resume_test --N ${WORLD_N} --steps ${STEPS}"
    if [ "${REQUIRE_CUDA}" = "1" ]; then
        echo "[FAIL] --require-cuda specified but nvcc is unavailable." >&2
        exit 1
    fi
    exit 0
fi

echo "=== 4. Building cfl_cuda ==="
if [ -f Makefile ] && grep -q "^cfl_cuda:" Makefile; then
    make cfl_cuda
else
    CC_LINUX="${CC:-gcc}"
    "${CC_LINUX}" -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DCFL_NO_ACCELERATE -DCFL_MAX_ORGS=1024 -Isrc -c src/cfl_core.c -o /tmp/cfl_core_cuda.o
    "${CC_LINUX}" -O3 -std=c11 -Wall -Wextra -Werror -D_POSIX_C_SOURCE=200809L -DCFL_NO_ACCELERATE -DCFL_MAX_ORGS=1024 -Isrc -c src/cfl_ckpt.c -o /tmp/cfl_ckpt_cuda.o
    nvcc -O3 -std=c++14 -Isrc -DCFL_NO_ACCELERATE -DCFL_MAX_ORGS=1024 src/cfl_cuda.cu /tmp/cfl_core_cuda.o /tmp/cfl_ckpt_cuda.o -lm -lpthread -o cfl_cuda
    rm -f /tmp/cfl_core_cuda.o /tmp/cfl_ckpt_cuda.o
fi

echo "=== 5. Running cfl_cuda CPU/CUDA parity & bit-exact 0->N vs 0->N/2->N resume_test ==="
./cfl_cuda --mode parity --N "${WORLD_N}"
./cfl_cuda --mode resume_test --N "${WORLD_N}" --steps "${STEPS}"
echo "[PASS] CUDA parity + bit-exact resume_test PASSED"
