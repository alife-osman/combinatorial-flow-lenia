# Combinatorial Flow-Lenia (C-F-L)

Continuous-field artificial life simulator combining Flow-Lenia soft-matter morphogenesis with modular evolvable organs (`Core`, `Propulsor`, `Shell`, `EyeSpot`, `Gland`, `Ganglion`), real-time expandable CTRNN cognition, strict closed mass–energy conservation (`rel|dE| < 1e-6`), and dual GPU backends (**Apple Silicon Metal** and **NVIDIA CUDA** for SLAC S3DF).

---

## `v3.0` Phase 1 Highlights

- **Reef Shelter Cap, Weathering & Dense-Wall `EyeSpot` Gating:**
  - Saturating reef shelter (`reef_cover_cap = 7.0`, peaking at `<= 8.0×` vs `Shell` `13–25×`), faster reef weathering (`lam_B_reef = 0.00022`, `lam_B_crumb = 0.0014`) and predation chipping (`kappa_chip = 0.055`) routing 100% of eroded `B` to Heat `H`.
  - `EyeSpot` occlusion activates strictly above `B > B_wall_thresh`, keeping light coral transparent while dense reef walls block line of sight.
  - Optional periodic quadrant reef bleaching hook (`enable_bleaching`).
- **Coherent `v_col` Anti-Squeegee Soft-Body Collisions:**
  - Decouples external non-kin steric repulsion into a coherent per-pixel collision velocity `v_col(x, y)` (`|v_col * dt| <= 0.35 * max_disp`) applied identically across all channels of organism `i`, preventing lobe stripping (`detach_steps`) while keeping `RX_PRED` jaw nibbling active across the outer `2.5 px` reach halo (`A_other > 0.02`) and inner overlap steric push at `A_other > 0.13` (`gape_floor = 0.72`).
- **De-Novo `C = 1` Pure PDE Mitosis (`m = 2` Cleavage):**
  - Breaks `SO(2)` symmetry on stationary `C = 1` proto-cells via a deterministic, mass-conserving zero-mean `m = 2` quadrupolar perturbation (`mitosis_asym_eps = 1.2e-3`) paired with a 2-ring cohesive/inhibitory Lenia `Core` kernel and local depletable `F0(x, y)` so oversized proto-cells undergo pure PDE dumbbell cleavage under `enable_budding = false`.
- **Physical Brain-Tissue Organ (`ORG_GANGLION`):**
  - Embodied passive PDE brain channel (`ORG_GANGLION = 5`) trading off real body space and mass: zero-mean axonal sprouts preserving `h[0..1]` reflexes, Drake `1/H` (`W_in`/`W_out`) and `1/H^2` (`W_rec`) mutation scaling, `O(H^2)` super-linear stacked upkeep on `3+` ganglia, zero `Shell` armor, `0.15×` steric push, non-visual sensory routing (`F0/F1/Fdet`, `B`, pain, energy), and live extra-neuron gain `clamp(M_ganglion / M_target, 0, 1)`.

---

## Quick Start (macOS — Apple Silicon Metal + Accelerate)

### 1. Build All Targets
```sh
make
```
On macOS (`Darwin`), `make` automatically builds with `-O3 -std=c11 -Wall -Wextra` (`0` warnings):
- `exp19_cfl` — Main engine (`T=64`, Metal + CPU)
- `exp19_cfl_hd128` — HD `2×` tile engine (`T=128`)
- `bench_metal_64`, `bench_metal_128` — Metal parity & throughput benchmarks
- `cfl_server` — Live interactive simulation & binary WebSocket/HTTP server

*(Note: inside sandboxed CLT environments without `xcode-select`, use `/Library/Developer/CommandLineTools/usr/bin/make`.)*

### 2. Run Verification Gates & Checkpoints
```sh
make test
```
This runs:
- `./exp19_cfl --mode tests` (all 11 physics, conservation, anti-exploit, and determinism gates)
- `./exp19_cfl --mode test_v3` (`v3.0` Phase 1 reef, `v_col`, `ORG_GANGLION`, and `KO_GANGLION` checks)
- `./exp19_cfl --mode test_c1_mitosis` (`C=1` pure PDE `m=2` cleavage benchmark)
- `bash scripts/test_ckpt_signals.sh` (WekaFS dual alternating CRC32 checkpoints, corruption fallback, `SIGUSR1`/`SIGTERM` handling, `.alife` frame recovery, and bit-exact resume)

Run the predation/ecological invasion probe:
```sh
./exp19_cfl --mode probe_pred --threads 3
```

### 3. Replay Studio & Live Server
- **Saved `.alife` Replay Studio:**
  ```sh
  python3 serve.py
  ```
  Open [`http://127.0.0.1:8080/cfl.html`](http://127.0.0.1:8080/cfl.html) (or `replay.html`).
- **Real-Time Live Simulation (`cfl_server` + `cfl_live.html`):**
  ```sh
  ./cfl_server
  ```
  Open [`http://127.0.0.1:8080/cfl_live.html`](http://127.0.0.1:8080/cfl_live.html) (or the port printed by `cfl_server`).

---

## SLAC S3DF CUDA + SLURM Workflow (`ada` / `iana`)

### 1. Syncing to S3DF
Because S3DF (`s3dflogin` -> `iana`) uses 2FA SSH, sync either via `git pull` (once pushed) or `rsync`:
```sh
rsync -avz --exclude='.git' --exclude='results/*.alife' --exclude='results/*.cfl' \
  ./ aosman@s3dflogin.slac.stanford.edu:~/combinatorial-flow-lenia/
```

### 2. Building `cfl_cuda` & Manifest Checksum
On an S3DF CUDA/build node (`iana` / `ada`):
```sh
make cfl_cuda
sha256sum src/cfl_core.h src/cfl_core.c src/cfl_ckpt.h src/cfl_ckpt.c \
          src/cfl_cuda.h src/cfl_cuda.cu src/sim_core.h \
          jobs/cfl_s3df.sbatch Makefile > manifest.sha256
```
Verify host checkpoints, SLURM syntax, and (when `nvcc` + GPU are present) CPU/CUDA parity plus bit-exact `0->N` vs `0->N/2->N` resume:
```sh
bash scripts/verify_cuda_resume.sh --require-cuda
```

### 3. Submitting Chained Auto-Resume SLURM Jobs (`100 GB` WekaFS Quota)
`jobs/cfl_s3df.sbatch` targets `--partition=ada --gpus=1 --cpus-per-task=4 --mem=16G --time=24:00:00` (`--account=ad:beamphysics`, or uncomment `ad:default` + `--qos=preemptable`), excludes known problematic nodes (`sdfada004,sdfada011,sdfada013,sdfada017`), checks the **`100 GB` WekaFS quota** (`lfs quota` / `du` against `/sdf/scratch/users/a/aosman`), verifies `manifest.sha256`, traps `B:USR1@120` + `SIGTERM` and forwards them to background seed workers inside a `while kill -0` wait loop, and rotates dual CRC32-verified checkpoints (`ckpt_a.cfl` / `ckpt_b.cfl`).

Prepare the run directory and submit a `K`-link `--dependency=afterany` chain (automatically skipping seeds with a `DONE` marker and exiting `0` once all seeds finish):
```sh
RUN_NAME="cfl_v3_flagship_512"
mkdir -p /sdf/scratch/users/a/aosman/cfl_runs

PREV=""
for k in $(seq 1 6); do
    DEP=()
    [ -n "$PREV" ] && DEP=(--dependency="afterany:${PREV}")
    PREV=$(sbatch --parsable "${DEP[@]}" \
        --export=ALL,RUN_NAME="$RUN_NAME",SEEDS="19001",WORLD_N=512,TARGET_STEPS=400000 \
        jobs/cfl_s3df.sbatch)
    echo "Submitted link $k -> job $PREV"
done
```

---

## Repository Layout
- `src/` — Core engine (`cfl_core.{h,c}`, `sim_core.h`), WekaFS checkpoint/signal library (`cfl_ckpt.{h,c}`), Apple Metal backend (`cfl_metal.{h,m}`, `cfl_kernels.metal`), NVIDIA CUDA backend (`cfl_cuda.{h,cu}`), and live server (`cfl_server.c`).
- `experiments/` — Headless runner + verification gates (`exp19_cfl.c`) and Metal scaling benchmark (`bench_metal.m`).
- `web/` — WebGL2 replay studio (`cfl.html`, `replay.html`) and live server client (`cfl_live.html`).
- `jobs/` — SLAC S3DF SLURM orchestration (`cfl_s3df.sbatch`).
- `scripts/` — Host checkpoint/signal tests (`test_ckpt_signals.sh`) and CUDA resume verification (`verify_cuda_resume.sh`).
- `CFL_SPEC.md`, `CFL_V25_REPORT.md`, `CFL_HANDOFF.md`, `CFL_OVERNIGHT_REPORT.md`, `CFL_TODO.md` — Architecture specifications, campaign reports, and roadmap.
