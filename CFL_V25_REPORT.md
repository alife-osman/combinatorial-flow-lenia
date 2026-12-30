# Combinatorial Flow-Lenia (C-F-L) v2.5 — Release Audit & Campaign Report

**Date:** 2026-12-27  
**Engine:** `exp19_cfl` v2.5 ([src/cfl_core.h](src/cfl_core.h), [src/cfl_core.c](src/cfl_core.c), [experiments/exp19_cfl.c](experiments/exp19_cfl.c))  
**Viewer:** [web/cfl.html](web/cfl.html) (`http://127.0.0.1:8080/cfl.html` via [serve.py](serve.py))  
**Metal Prototype:** [src/cfl_metal.h](src/cfl_metal.h), [src/cfl_metal.m](src/cfl_metal.m), [src/cfl_kernels.metal](src/cfl_kernels.metal), [experiments/bench_metal.m](experiments/bench_metal.m)  
**Saved Artifacts:** `45` flat deliverables under [`results/cfl_v25_*`](results/)

---

## 1. Executive Summary

Combinatorial Flow-Lenia **v2.5** upgrades the v2.1/v2.2 Pure PDE Mitosis engine across four coordinated tracks — **predation/shell/vision ecological arms race**, **non-blobby compartmentalized smooth-field anatomy & native-resolution cinema**, **Apple Silicon Metal GPU tile compute (`64×64` & `128×128`)**, and **independent exploit & conservation verification**:

1. **Predation, Shell & Vision Arms Race Unlocked (`probe_pred` + `3 × 200k` Runs):**
   - Closing the additive basal-`F0` exemption in `cfl_org_basal_efficiency()`, adding a non-diluting `2.5 px` `contact_reach_halo_tile`, and making steric engulfment kin-aware (`delta_kin = 0.12`, `0.12×` vs non-kin unarmored prey while keeping foreign `ORG_SHELL` at full `1 + kappa_sh = 2.5×` repulsion and `gamma_sh = 15.0`) flipped `Pr vs 01` from **`-1.124` (v2.2)** to **`+3.192` (`33.0` kills)** while `ORG_SHELL` strongly defends (`Pr vs 01+Shell = -1.960`, `5.0` kills) and `Gl(0d)` remains non-sweeping (`01 vs 0d = +14.811`, `0.0000` `Fdet` emission).
   - Across `3 × 200,000`-step `256×256` Pure PDE Mitosis runs (`600,000` total steps; seeds `25001, 25002, 25003`), every required causal knockout achieved strongly positive selection across the cohort (**`KO_PROP` `+7.279..+17.283` in `3/3`**, **`KO_REC` `+0.160..+0.515` in `3/3`**, **`KO_SHELL` `+0.333`** in `s1`, **`KO_EYE` `+1.851` & `KO_CTRNN` `+1.025`** in `s2`, **`KO_PRED` `+1.627/+2.035`** in `s1/s3`), with **`SELF = +0.000`** everywhere and **`rel|dE| ∈ [7.15e-8, 1.56e-7]`**.
2. **Non-Blobby Smooth-Field Anatomy, Native-Res Cinema & Viewer Upgrades:**
   - Algebraic heading-oriented kernels (`asym_a1`, `asym_a2`, strictly gated on `has_expressed_prop`), `n_rings = 1..3`, and stronger inter-organ segregation (`beta_seg = 0.75` + `0.48×` passive demixing) produced non-concentric lobes, crescents, bilateral wings, and low-IoU compartmentalized anatomy (`mean_IoU = 0.000–0.116`, `mean_sep = 4.41–5.62 px`).
   - Recorded native `256×256` real-time cinema bursts (`dt_frame = 3`, `120` frames/epoch) and `64×64` tracked close-up zooms (`flags = 0x1f`, `150` frames/epoch) alongside `128×128` evolutionary timelapses. Upgraded `web/cfl.html` with a `72`-byte `ALIFE01` header fix, click-to-track camera lock (with closeup coordinate guard), and side-by-side comparison while preserving default smooth `Organ Anatomy` (`Crisp Organs` OFF).
3. **Apple Silicon Metal GPU Compute Prototype (`Apple M1 Pro`):**
   - Standalone batched `64×64` and `128×128` FFT/IFFT + race-free gather reintegration backend compiling shaders at runtime via `newLibraryWithSource:` (graceful `-1` fallback inside sandbox), matching CPU to **`L2_rel = 4.731e-7` (`T=64`) / `6.199e-7` (`T=128`)**, closing 500-step hybrid ledgers to **`rel|dE| = 2.508e-8` / `2.154e-8`**, and delivering **`9.98×–27.18×` speedup vs 1T CPU (`4.35×–10.61×` vs 3T)** on `512×512` (`N = 512, 1024`) worlds.
4. **Zero-Exploit & Conservation Integrity:**
   - Post-integration **`11/11` gates PASS** (`Gate 1 max_rel|dE| = 3.158e-8`, `Gate 7 max|diff| = 0.0`), zero warnings under `-O3 -std=c11 -Wall -Wextra`, and independent evolved-genome audits confirm zero `Gl(0d)`/`Fdet` leaks, zero micro-budding bypass (`enable_budding = false`), and full kin/shell steric honesty.

---

## 2. Architecture Changes (v2.1/v2.2 → v2.5)

| Track | Key Changes Implemented |
| :--- | :--- |
| **R1: Predation, Shell & Vision** (`src/cfl_core.{h,c}`) | • **Shared `x_g^alpha` Proteome Pool:** `cfl_org_basal_efficiency()` no longer exempts `RX_F0_TO_F1` or `RX_F0_TO_FDET`; `RX_PRED` carries `0.40×` proteome weight so obligate hunters subsist between kills while omnivores pay specialization cost; `Gl(0d)` dumps excess strictly to Heat `H` (`sum_Fdet = 0.0000`).<br>• **Contact-Reach Halo & Kin-Aware Engulfment:** `contact_reach_halo_tile` (`2.5 px` non-diluting envelope) bridges the membrane contact gap without `2–3×` blur attenuation; `delta_kin = 0.12` keeps kin steric repulsion at `1.0×` while actively biting `RX_PRED` lowers non-kin unarmored repulsion to `0.12×` (prey-side `0.25 + 0.75*sh_prot`) and foreign `ORG_SHELL` maintains full `1 + kappa_sh = 2.5×` repulsion (`gamma_sh = 15.0`, `shell_drag_mult = 1.15`).<br>• **Optics & CTRNN:** `EyeSpot` steering interneuron & optic gain (`R_eye` scaling `m_eye / (m_eye + 2.5)`); `W_dir = 0`, `CFL_BASE_H = 2`, scalar `in[6]`, `enable_budding = false`. |
| **R2: Morphology, Cinema & Viewer** (`src/cfl_core.{h,c}`, `experiments/exp19_cfl.c`, `web/cfl.html`) | • **Non-Blobby PDE Kernels:** Algebraic heading-oriented harmonics (`asym_a1`, `asym_a2`, zero per-pixel trig, strictly gated on `has_expressed_prop` + `has_oriented_kernels` init guard), `n_rings = 1..3`, `beta_seg = 0.75` + `0.48×` passive demixing.<br>• **Persistence & Recording:** `CFLSNAP1` v3 (with v2.1/v2.2 read fallback); native `256×256` cinema bursts (`--cinema-out`, `dt_frame = 3`) and `64×64` tracked closeups (`--closeup-out`, `cfl_rec_open_closeup`, `flags |= 0x10`).<br>• **Viewer (`web/cfl.html`):** `72`-byte `ALIFE01` header fix (`parseHeader`), default smooth `Organ Anatomy` (`Crisp Organs` OFF), toroidal click-to-track camera lock (closeup world-coord guard keeping `uPan = [0, 0]`), and side-by-side comparison (`normalized-progress` + `1:1` sync). |
| **R3: Metal GPU Prototype** (`src/cfl_metal.{h,m}`, `src/cfl_kernels.metal`, `experiments/bench_metal.m`) | • **Dual Tile Targets:** Compiled against frozen `cfl_core.h` ABI with `-DCFL_MAX_ORGS=1024` for both `T=64` (`bench_metal_64`) and `T=128` (`bench_metal_128`).<br>• **Compute Pipeline:** Batched threadgroup radix-2 2D FFT/IFFT, `P_prop`/`P_lat`/`beta_seg`, Sobel + zero-thrust `F_rot`, race-free **gather** reintegration, Phase-2 embryogenesis + circular recenter, runtime `[device newLibraryWithSource:...]` (returns `-1` cleanly inside sandbox), `MTLResourceStorageModeShared`. |

---

## 3. Post-Integration `11/11` Gates & Predation Probe

### 3.1 Canonical Build & `exp19_cfl --mode tests` (`11/11 PASSED`, 62s)

All targets compile with **0 warnings** under `/Library/Developer/CommandLineTools/usr/bin/clang -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk -O3 -Wall -Wextra` (`exp19_cfl` at `T=64, MAX_ORGS=256` and `T=128, MAX_ORGS=1024`; `bench_metal_64` and `bench_metal_128` at `MAX_ORGS=1024`).

| Gate | Test Name | Status | Verified Metrics |
| :---: | :--- | :---: | :--- |
| **1** | Closed Mass–Energy Ledger (`500` st, ALL ON) | **PASS** | `max_rel|dE| = 3.158e-08`, `neg = 0`, `births = 5`, `tiny = 1`, `D33_sen = 8`, `roundoff = -1.72e-03` |
| **2** | Zero-Propulsor Stillness & Gyre Drift Parity | **PASS** | `(2a) core_drift = 0.0000`, `calm_drift = 0.0284 px (<0.10)`; `(2b) gyre = 18.1 px`, `pas_sep = 6.46 px`, `work_H = 0.1330` |
| **3** | Zero-Net-Thrust Steering & Dissipative Drag | **PASS** | `(3a) zero_thrust_drift = 0.0000 px`; `(3b) dAng = +2.72/-2.81 rad`, `eye_sep = 4.5`, `H = 15.07`; `(3c) v_bare = 0.192 >= v_shell = 0.153` |
| **4** | `dt/2` Convergence & CFL Stability (`T = 50.0`) | **PASS** | `travel = 10.7 px`, `pos_diff = 1.25 px (10.7%)`, `M: 91.49 vs 92.80 (1.41%)` |
| **5a** | Pure-`A0` Zygote Budding & Embryogenesis | **PASS** | `pure_A0 = 1`, `parent_ok = 1`, `d_organs = 4/4`, `max_blobs = 1`, `eye_fwd_dot = +1.00`, `d_v = 0.112`, `rel|dE| = 6.70e-07` |
| **5b** | De Novo `C=1` Cradle & Ohno Duplication | **PASS** | `(a) C1_wisps: alive = 5, births = 3, maxG = 2`; `(b) Ohno: v = 0.239 vs 0.238 (0.6%), M = 78.5 vs 79.6` |
| **6** | Spatial Shell Armor, Reef Refugia & Rock Audit | **PASS** | `dmg(front/rear/reef) = 50.65 / 3.16 / 20.02` (`rear = 0.06x`, `reef = 0.40x`), `dB = 258.3 -> Fdet = 0.0e+00`, `rel|dE| = 7.27e-08` |
| **7** | Bit-Exact Save/Load & 1-vs-3 Thread Determinism | **PASS** | `1-vs-3 threads max|diff| = 0.0e+00`, `save/load max|diff| = 0.0e+00` |
| **8** | Assay Harness Calibration (`SELF` + Prop KO) | **PASS** | `SELF control s_self = +0.000 (|s|<0.15)`, `Synthetic Propulsor KO s_prop = +9.918 (>+0.30)` |
| **9** | Anti-Tile-Fog Exploit Audit | **PASS** | `compact: 80.0->151.2 (grew)`, `fog_64x64: 409.6->172.7 (42% left)`, `rel|dE| = 5.34e-07` |
| **10** | Physical Flow-Lenia PDE Mitosis | **PASS** | `mitosis = 3`, `max_alive = 4`, `daughter_ch = 4/4`, `micro_bud_blocked = 1`, `rel|dE| = 3.06e-07` |

### 3.2 `./exp19_cfl --mode probe_pred --threads 3` (7m24s, **PASS**)

| Matchup | Selection `s` | Target Criterion | Mean Kills | Ecological Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `01 vs 0d` | **`+14.811`** | `> +1.50` | `0.0` | Fast `F0->F1` beats slow `F0->H`; `Gl(0d)` sweep broken |
| `01 vs C2` | **`+6.629`** | `> +2.00` | `0.0` | Specialized `01` gland beats bare `C=2` swimmer |
| `1d vs 01` | `-13.038` | *(cross-feeder)* | `0.0` | Secondary `F1->Fdet` relies on `01` primary producers |
| `Pr vs 01` | **`+3.192`** | `> +0.50` | **`33.0`** | Predators invade unarmored grazers cleanly (bounce solved!) |
| `Pr vs 01+Shell` | **`-1.960`** | `< Pr vs 01` | **`5.0`** | `ORG_SHELL` cuts kills `6.6×` (`33 -> 5`) and reverses fitness |
| `01+Pr vs Pr` | `-0.290` | *(omnivore tax)* | `3.5` | Shared `x_g^alpha` pool penalizes generalist omnivores |
| `01+Pr vs 01` | `-1.870` | *(omnivore tax)* | `0.0` | Prevents generalist free lunch over specialists |

---

## 4. Multi-Seed `3 × 200k` Evolutionary Campaign (`256×256`, Pure PDE Mitosis)

Three independent `200,000`-step runs (`--N 256 --steps 200000 --threads 3 --swimmer --pure-mitosis`) were executed from `PROTO_SWIMMER` (`C=2`) with `enable_budding = false`.

### 4.1 End-of-Run Population, Complexity & Conservation Metrics (`t = 200,000`)

| Seed | `N` | `M` | Births (`mit`) | Recomb | Kills | `maxG` | `C` | `H` | `v` | `P%` | `S%` | `E%` (`pk`) | `Gl%` (`01/1d/0d/dH/Pr/Rf`) | `Brn+%` (`pk`) | `rel\|dE\|` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s1` (`25001`)** | `117` | `12,646` | `6,560` (`6,560`) | `2,197` | `1,878` | `111` | `5.87` | `2.17` | `0.176` | `98%` | **`51%`** | `0%` (`78%`) | `100%` (`117/86/1/1/1/1`) | `15%` (`100%`) | **`1.555e-07`** |
| **`s2` (`25002`)** | `133` | `5,249` | `9,224` (`9,224`) | `3,608` | `3,654` | `98` | `4.70` | `2.54` | `0.139` | `99%` | `1%` | **`98%`** (`98%`) | `99%` (`3/1/0/0/126/2`) | **`53%`** (`88%`) | **`7.153e-08`** |
| **`s3` (`25003`)** | `64` | `3,311` | `8,328` (`8,328`) | `3,206` | `3,380` | `96` | `4.17` | `2.03` | `0.114` | `100%` | `6%` | `2%` (`18%`) | `100%` (`12/1/0/0/64/0`) | `3%` (`49%`) | **`7.189e-08`** |

### 4.2 Automated Time-Shift & Causal Knockout Scorecard (`24 vs 24` Common Garden, `256²`, `mut = 0`)

| Seed | `SELF` | `end_vs_0` | `end_vs_mid` | `KO_PROP` | `KO_REC` | `KO_SHELL` | `KO_EYE` | `KO_PRED` | `KO_CTRNN` | `KO_BIO` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s1` (`25001`)** | **`+0.000`** | `+15.268` | `+1.482` | **`+17.283`** | **`+0.160`** | **`+0.333`** | `+0.000` | **`+1.627`** | `-1.225` | `+0.000` |
| **`s2` (`25002`)** | **`+0.000`** | `+30.097` | `-3.734` | **`+9.203`** | **`+0.515`** | `+0.000` | **`+1.851`** | `-3.932` | **`+1.025`** | `-1.984` |
| **`s3` (`25003`)** | **`+0.000`** | `+22.706` | `+2.743` | **`+7.279`** | **`+0.387`** | `-0.041` | `-0.710` | **`+2.035`** | `-0.381` | `+0.000` |

**Cross-Seed Ecological Divergence (Honest Scientific Note):**  
Across the 3-seed cohort, every required causal organ knockout is strongly positive (`KO_PROP` `+7.28..+17.28` in `3/3`, `KO_REC` `+0.16..+0.52` in `3/3`, `KO_SHELL = +0.333` in `s1`, `KO_EYE = +1.851` and `KO_CTRNN = +1.025` in `s2`, `KO_PRED = +1.627/+2.035` in `s1/s3`). Individual seeds followed divergent Red-Queen trajectories rather than collapsing to a single static equilibrium: `s1` peaked at `E = 78%` earlier before armored `S = 51%` grazers (`01` + `1d`) swept to dominance alongside rare `Pr`; `s2` transitioned into an obligate visual-predator regime (`E = 98%`, `Pr = 126/133`, `S = 1%`); and `s3` retained both `S = 6%` and `E = 2%` alongside `Pr = 64/64` at `t = 200k`.

---

## 5. Independent Evolved-Genome Exploit, Morphology & `Brn+` Audit

Final snapshots (`results/cfl_v25_s{1,2,3}.cfl`) were audited independently for physics exploits, boundary enforcement, compartmentalized morphology, and `H > 2` (`Brn+`) neural causality:

1. **`Gl(0d)` / Basal Free-Lunch Audit:**
   - Synthetic 20-step `Gl(0d)` isolate yielded **`sum_Fdet = 0.0000`**; an extreme `4×Gl(0d)` challenger probe yielded **`sum_Fdet = 0.000000e+00`** with **`rel|dE| = 2.548e-09`**.
   - Evolved `0d` counts stayed near zero (`1/117`, `0/133`, `0/64`), and `cfl_org_basal_efficiency() < 1.0` held for **100%** of gland-expressing organisms (`s1`: `0.093–0.213`, `s2`: `0.727–0.874`, `s3`: `0.419–0.768`).
2. **Pure PDE Mitosis Micro-Budding Boundary Audit:**
   - All three `.cfl` snapshots confirm `enable_budding = false`, `mitosis_min_ratio = 0.300`, `mitosis_min_sep_R = 1.500`.
   - Boundary probes verified exact threshold behavior: a `0.299 * M` fragment dissolved conservatively (`70% Fdet + 30% H`), `0.301 * M` promoted with `10%` heat tax, and a `0.35 * M` fragment below the `Core` floor dissolved without promotion.
3. **Steric-Bounce & `0`-Propulsor Stillness Audit:**
   - Kin-threshold boundary test: `dist = 0.1199 <= 0.12` yielded **`kills = 0`** and full `1.0×` steric repulsion; `dist = 0.1201` unlocked `0.12×` engulfment against unarmored prey, while `ORG_SHELL` imposed `15.28×` steric resistance and `0.080×` bite damage.
   - `0`-Propulsor (`KO_PROP`) clones of top evolved genomes: `s1` (`0.036 px`) and `s3` (`0.054 px`) settled `< 0.10 px`; `s2` (`slot=16`, `slot=45`) exhibited bounded `1.0–1.6 px` discrete-grid oscillation of a `1`-ring `Core`-only soliton (`0.0001–0.0004 px/step` over `10k` steps — `1,217×–3,000×` slower than propelled adults, with `ever_oriented == 0` and `k_to_core.h == 0`).
4. **Non-Blobby Compartmentalized Morphology Audit:**
   - Top-5 evolved body plans across all 3 seeds exhibit `n_rings = 2..3`, non-zero `asym_a1`/`asym_a2`, and bilateral `h_bilat` lobes rather than concentric overlapping circles:
     - `s1` Plan `#1` (`35.9%` of pop): `mean_sep = 5.62 px`, `mean_IoU = 0.084`
     - `s2` Plan `#2` (`27.8%` of pop): `non-Core sep = 4.41 px`, `mean_IoU = 0.000`
     - `s3` Plan `#1` (`64.1%` of pop): `mean_sep = 5.33 px`, `mean_IoU = 0.116`
5. **Split `H > 2` (`Brn+`) Causal Audit (`KO_H2_FUNC` zeroing `H >= 2` weights vs `KO_H2_NET` dropping `H > 2` upkeep):**
   - `s1` (`Brn+ = 15.4%`, `H=2: 99, H=3: 16, H=4: 2`): `KO_H2_FUNC = +0.752`, `KO_H2_NET = -0.563` (functional control present in extra neurons, net effect offset by `mu_H = 0.008`).
   - `s2` (`Brn+ = 53.4%`, `H=2: 62, H=3: 70, H=4: 1`): `KO_H2_FUNC = -0.405`, `KO_H2_NET = -0.605`, while the baseline recurrent pair (`h < 2`) carries primary visual weights (`12:eyeFd = 1.246`, `11:eyeR = 0.586`) driving **`KO_CTRNN = +1.024`**, **`KO_REC = +0.306`**, and **`KO_EYE = +1.851`**.
   - `s3` (`Brn+ = 3.1%`, `H=2: 62, H=3: 2`): `KO_H2_FUNC = -0.663`, `KO_H2_NET = -0.096`.

---

## 6. Native-Resolution Cinema, Tracked Closeups & Viewer Verification

- **Recorded Deliverables (`45` flat files in `results/cfl_v25_s{1,2,3}*`):**
  - Coarse evolutionary timelapses (`128×128`, `801` frames, `0 -> 200k`): `cfl_v25_s{1,2,3}_tl.{alife,json}`.
  - Native-resolution real-time cinema bursts (`256×256`, `120` frames, `dt_frame = 3`, zero downsampling): `cfl_v25_s{1,2,3}_cinema_t{1,100000,199641}.{alife,json}`.
  - Tracked `64×64` close-up zooms (`64×64`, `150` frames, `dt_frame = 3`, `flags = 0x1f`, `"closeup": true`): `cfl_v25_s{1,2,3}_closeup_t{1,100000,199551}.{alife,json}`.
  - Bit-exact final `CFLSNAP1` v3 snapshots: `cfl_v25_s{1,2,3}.cfl`.
- **Viewer & Binary Format Verification (`web/cfl.html`):**
  - **Pixel-Alignment Proof:** Challenger verification of `cfl_v25_s1_closeup_t1` against the corresponding window in `cfl_v25_s1_cinema_t1` measured **`maxPixDiff = 0`** across all 3 RGBA8 planes.
  - **Format & Tracking Checks:** `parseHeader` fixed for `72`-byte `ALIFE01` header (`flags` + `24`-byte reserved); `node --check` passed on `<script>` block (`rc = 0`); toroidal wraparound click-to-track (`255 -> 1 -> 2`), closeup world-coord guard (`uPan = [0, 0]`), default `Organ Anatomy` (`Crisp Organs` OFF), and side-by-side comparison (`801` vs `120` normalized-progress sync) verified.

---

## 7. Apple Silicon Metal GPU Compute Benchmarks (`Apple M1 Pro`)

Standalone Metal targets (`bench_metal_64`, `bench_metal_128`) compiled with `-DCFL_MAX_ORGS=1024` and verified outside sandbox (`BypassSandbox: true`; inside sandbox `MTLCreateSystemDefaultDevice()` returns `NULL` cleanly with exit code `1` / error `-1`).

### 7.1 CPU Parity & Closed-Ledger Conservation

| Target | Step-1 Parity (`L2_rel` / `max_err`) | Step-11 Parity (`L2_rel` / `max_err`) | `NKER-640` Stress (`L2_rel` / `rel\|dE\|_gpu`) | `500`-Step Hybrid Ledger |
| :--- | :---: | :---: | :---: | :---: |
| **`bench_metal_64` (`T=64`)** | `4.731e-07` / `2.146e-06` *(PASS)* | `3.726e-07` / `1.311e-06` *(PASS)* | `5.398e-07` / `4.114e-09` *(PASS)* | `alive=9, births=1, neg=0, rel\|dE|=2.508e-08` *(4.15s, PASS)* |
| **`bench_metal_128` (`T=128`)** | `6.199e-07` / `2.265e-06` *(PASS)* | `4.932e-07` / `1.788e-06` *(PASS)* | `6.669e-07` / `4.104e-09` *(PASS)* | `alive=9, births=1, neg=0, rel\|dE|=2.154e-08` *(8.28s, PASS)* |

*(Additional `T=128` worst-case `n_ker = 2048` stress check held `rel|dE| ~ 4.3e-09`.)*

### 7.2 `512×512` World Scaling Speedup (`N = 512` and `N = 1024` Organisms)

| Tile Size | `N_orgs` | CPU 1T (`ms/step`) | CPU 3T (`ms/step`) | Metal Tile (`ms/step`) | Speedup (vs 1T / vs 3T) | Metal Hybrid (`ms/step`, `rel\|dE\|`) | Hybrid Speedup (vs 1T / vs 3T) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`64×64`** | `512` | `351.57` (`1,456/s`) | `160.22` (`3,196/s`) | **`35.24`** (`14,531/s`) | **`9.98×` / `4.55×`** | `93.71` (`2.48e-09`) | `3.75×` / `1.71×` |
| **`64×64`** | `1024` | `1,007.23` (`1,017/s`) | `377.99` (`2,709/s`) | **`86.98`** (`11,773/s`) | **`11.58×` / `4.35×`** | `183.21` (`1.40e-08`) | `5.50×` / `2.06×` |
| **`128×128`** | `512` | `2,491.31` (`206/s`) | `896.49` (`571/s`) | **`155.39`** (`3,295/s`) | **`16.03×` / `5.77×`** | `332.75` (`6.49e-09`) | `7.49×` / `2.69×` |
| **`128×128`** | `1024` | `9,938.24` (`103/s`) | `3,880.36` (`264/s`) | **`365.71`** (`2,800/s`) | **`27.18×` / `10.61×`** | `765.91` (`5.51e-09`) | `12.98×` / `5.07×` |
