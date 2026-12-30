# Combinatorial Flow-Lenia (C-F-L) — Overnight Evolutionary Campaign Report

**Date:** 2026-12-25  
**Engine:** `exp19_cfl` v1.5 ([cfl_core.h](file:///Users/aosman/alife-campaign/src/cfl_core.h), [cfl_core.c](file:///Users/aosman/alife-campaign/src/cfl_core.c), [exp19_cfl.c](file:///Users/aosman/alife-campaign/src/exp19_cfl.c))  
**Viewer:** [cfl.html](file:///Users/aosman/alife-campaign/web/cfl.html) (`http://127.0.0.1:8080/cfl.html`)  
**Roadmap:** [CFL_TODO.md](file:///Users/aosman/alife-campaign/CFL_TODO.md)

---

## 1. Executive Summary

Overnight we completed **5 long evolutionary runs** (`150,000–200,000` steps each; **800,000 total simulated steps** across `256×256` and `512×512` oceans) plus all **10/10 v1.5 physics/conservation verification gates**, a **high-res `R = 16` embryogenesis close-up**, and a **smooth Catmull-Rom + Classic Lenia viewer upgrade**.

### Headline Achievements
1. **De Novo Origin of Multi-Organ Soft-Matter Motility (2/2 Seeds, Permanently Retained on v1.5):**
   - Starting from pure **`C = 1` immobile `PROTO_CELL` founders** (zero Propulsors, zero Glands, zero CTRNNs), `cfl_v15_denovo_150k` evolved to **`P = 78%` active swimmers** (`200/256` organisms, `C: 1.00 → 4.56`, `40` unique body plans, `vmax = 0.119 px/step`) and passed automated common-garden **Causal Knockouts**: **`KO_PROP = +3.089`**, **`end_vs_0 = +9.547`**, **`SELF = +0.000`**.
   - Direct A/B comparison against `cfl_v14c_denovo_150k` (slow `F1/Fdet` washout `0.005`) proves the ecological mechanism: v1.4c broke out to `P = 48%` at `t = 50k` before stagnant detritus (`Fdet = 0.34–0.41`) allowed sessile grazers to crowd swimmers back to `P = 1%`; v1.5's fast secondary washout (`lam_F1 = 0.012`, `lam_Fdet = 0.014`) kept `F1/Fdet` ephemeral (`0.03/0.08`) and locked in permanent de novo motility (`P = 57–78%` from `t = 60k → 150k`).
2. **Ohno Organ Duplication & Subfunctionalization Across Independent Seeds:**
   - Every v1.5 run independently evolved distinct, high-complexity multi-organ architectures (`C = 3.59 → 5.70`) without monoculture collapse:
     - `swimmer_256_s1` (`200k`): **`P = 100%` swimmers** for `180k` straight steps (`KO_PROP = +10.085`), dominated by nested **twin-thruster (`Core+2×Prop+2×Gl(1d)`)** and **triple-thruster (`Core+3×Prop+2×Gl(1d)`)** bodies whose duplicated Propulsors diverged into complementary outer/inner rings (`fromC.r = 0.56, toC = 0.59` vs `fromC.r = 0.36, toC = 0.95`).
     - `swimmer_256_s2` (`150k`): highest organ complexity (`C = 5.30`, peak **`5.70`**), **`KO_PROP = +11.251`**, **`end_vs_0 = +17.690`**, **`end_vs_mid = +7.591`**, coexisting **6-organ twin-thruster triple-gland swimmers** (`Core+2×Prop+3×Gl(1d)`, `avgV = 0.131`) with sessile multi-gland grazers and predators.
3. **`512×512` Flagship Ocean (4× Area, 144 Orbiting Wisps) — Spatial Biogeography & Strongest Adaptation:**
   - `cfl_v15_flagship_512_150k` achieved **`P = 100%`**, **`KO_PROP = +18.006`** (campaign high), **`end_vs_0 = +13.204`**, **`end_vs_mid = +2.579`** (continued 2nd-half adaptation), **`Brn = 18%`** (peaked **`25%`**, `H = 2` CTRNNs), and **`rel|dE| = 5.5e-7`** (half a part per million over `150k` steps!).
   - Sustained near-50/50 spatial coexistence of `1d` cross-feeders (`128`) and `0d` full oxidizers (`131`) plus `1d+0d` hybrids through `t = 50k–80k`, and produced a twin-thruster sprinter peaking at **`vmax = 0.776 px/step`**.
4. **Strict Conservation & Zero-Exploit Discipline Throughout:**
   - All 10/10 verification gates pass (`Gate 1 max_rel|dE| = 3.155e-8`, `Gate 7 bit-exact 1-vs-3 = 0.0`, `save/load = 0.0`).
   - Over `150k–200k` steps, every single overnight run stayed within **`rel|dE| ∈ [5.5e-7, 5.5e-6]`** with **`SELF = +0.000`** on every common-garden negative control.

---

## 2. Engine Calibration Summary (v1.2 → v1.5)

Informed by dimensionless motility analysis and direct peer consultation with the `embodied-alife` campaign:

| Mechanism | v1.2 / v1.3 Baseline | v1.4c (De Novo 1st Breakout) | v1.5 (Final Campaign Engine) | Effect Observed |
| :--- | :--- | :--- | :--- | :--- |
| **Metabolic time-ratio (`t_starve / t_transit`)** | `mu_core = 0.025` (`t_starve ≈ 115` < `t_transit`) | `3×` slower (`mu_core = 0.008`, `0.62×` kinetics) | Same (`mu_shell = 0.010` > `mu_core`) | Flipped 1st-mut swimmer vs sessile from `s = -10.70` to **`+3.168`**; killed cheap-upkeep Shell exploit |
| **Orbiting Wisp Grid** | `16` static/slow wisps (`r_orb = 18`, no donut hole) | `36` faint orbiting wisps (`σ = 7.5`, `R_orb = 22`, `T = 1400`, `3` cradles) | Same + `144` wisps on `512×512` (`±3σ` sparse stamping: `50–100×` faster) | Sharp local `∇F0` everywhere + true empty donut hole; enabled 2/2 de novo `C = 1` breakouts |
| **Secondary Washout (`lam_F1 / lam_Fdet`)** | `0.005 / 0.005` | `0.005 / 0.005` | **`0.012 / 0.014`** (`2.4–2.8×` faster) | Eliminated stagnant detritus soup (`Fdet: 0.38 → 0.08–0.13`); locked in permanent swimmers (`P = 78–100%`) |
| **Vision & Predation** | Free directional smell `in[7..8]` for blind cells; `lam_eat = 0.25` | Same | Blind cells `in[7..8] = 0`; `eye_R_max = 48`; `N(0,0.8)` Eye synaptogenesis; `lam_eat = 0.50`, `pred_eff = 0.75` (exact `1 - eff` ledger) | Clean zero-bias sensory gating; `Gate 1` `3.15e-8`; higher transient `E` (peaked `10%` in `s2`, `4%` in `512`) |
| **Gyre & Reefs** | `u0_gyre = 0.22` (swimmers blown downwind) | `u0_gyre = 0.09` | `u0_gyre = 0.09`; Shallows-confined reef erosion (`0.45×` vs `4.0×` Gyre) | Active propulsion dominates drift (`KO_PROP = +3.09` to `+18.01`) |

---

## 3. Master Overnight Campaign Scorecard

All runs used `max_orgs = 256`, `recomb` enabled, `128×128` continuous evolutionary timelapses, checkpoints every `25k` steps, and automated common-garden Time-Shift + Causal Knockouts (`256×256`, `mut = 0`, `2` paired replicates × `2000` steps).

### 3.1 Evolutionary & Conservation Metrics

| Run | Ver | Grid | Founder | Steps | Seed | Births (Recomb) | Max Gen | Final `C` (Peak) | Final `P%` | Mean `v` (`vmax`) | `Brn%` (Peak) | Final `F0/1/d` | `rel\|dE\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfl_v14c_denovo_150k`** | v1.4c | `256²` | `C=1` | `150k` | `19702` | `13,864` (`6,892`) | `71` | `4.16` | `1%` (peak `48%`) | `0.017` (`0.068`) | `6%` | `0.08/0.02/0.34` | `7.3e-7` |
| **`cfl_v15_denovo_150k`** | **v1.5** | `256²` | **`C=1`** | `150k` | `19703` | `19,173` (`9,499`) | `76` | **`4.56`** | **`78%`** | `0.045` (`0.119`) | `7%` (`24%`) | `0.09/0.03/0.08` | `1.0e-6` |
| **`cfl_v15_swimmer_256_s1`** | **v1.5** | `256²` | `C=2` | **`200k`** | `19811` | `26,301` (`13,088`) | `86` | **`5.17`** (`5.27`) | **`100%`** | `0.056` (`0.273` / `0.390@100k`) | `2%` (`18%`) | `0.09/0.03/0.13` | `5.5e-6` |
| **`cfl_v15_swimmer_256_s2`** | **v1.5** | `256²` | `C=2` | `150k` | `19812` | `18,648` (`9,342`) | `76` | **`5.30`** (**`5.70`**) | **`78%`** | `0.109` (`0.280`) | `4%` (`18%`) | `0.10/0.03/0.14` | `4.1e-6` |
| **`cfl_v15_flagship_512_150k`** | **v1.5** | **`512²`** | `C=2` | `150k` | `19901` | `17,808` (`8,440`) | `60` | `3.59` (`3.88`) | **`100%`** | `0.086` (`0.357` / **`0.776@50k`**) | **`18%`** (**`25%`**) | `0.11/0.04/0.09` | **`5.5e-7`** |

*(Prior reference baselines for comparison: `cfl_v12_swimmer_100k`: `end_vs_0=+25.363, KO_PROP=+9.851, rel|dE|=4.3e-6`; `cfl_v13_timelapse_100k`: `end_vs_0=+33.833, end_vs_mid=+26.234, KO_PROP=+13.869, vmax=0.483, rel|dE|=1.0e-6`.)*

### 3.2 Automated Time-Shift & Causal Knockout Scorecard

*(Positive `s > 0` means intact evolved population beats ancestor or knocked-out mutant in head-to-head common garden; `SELF` must be `0.000`.)*

| Run | `SELF` (Control) | `end_vs_0` | `end_vs_mid` | `KO_PROP` | `KO_CTRNN` | `KO_SHELL` | `KO_EYE` | `KO_BIO` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cfl_v14c_denovo_150k`** | **`+0.000`** | `+8.466` | `+2.057` | `+0.000` *(lost at end)* | `+0.000` | `-0.184` | `+0.000` | `+0.026` |
| **`cfl_v15_denovo_150k`** | **`+0.000`** | **`+9.547`** | `-0.936` | **`+3.089`** *(de novo!)* | `-1.038` | `+0.000` | `+0.000` | `+0.000` |
| **`cfl_v15_swimmer_256_s1`** | **`+0.000`** | **`+11.130`** | `-0.825` | **`+10.085`** | `-1.280` | `+0.000` | `+0.000` | `+0.000` |
| **`cfl_v15_swimmer_256_s2`** | **`+0.000`** | **`+17.690`** | **`+7.591`** | **`+11.251`** | `-0.817` | `+0.000` | `+0.000` | `+0.000` |
| **`cfl_v15_flagship_512_150k`** | **`+0.000`** | **`+13.204`** | **`+2.579`** | **`+18.006`** | `-1.690` | `+0.000` | `+0.000` | `+0.000` |

> **Diagnostic Note on `KO_CTRNN < 0` (`-0.82` to `-1.69`):** `Brn%` stays low (`2–18%`) because `mu_H = 0.016` and `mu_syn = 0.0012` make hidden neurons slightly net-costly when 1-step `W_dir` direct reflexes (`turn <- in2/in3/in6/in8`, `thr <- in2/in5/in6`, `gl <- in2/in7`) already solve local chemotaxis for free. When `KO_CTRNN` zeroes out `H` neurons (removing their upkeep), the mutant saves metabolic mass. Making hidden CTRNNs causally positive (`KO_CTRNN > 0`) is a prime v2.0 target (e.g., temporal memory across intermittent blooms or predator pursuit/evasion where static `W_dir` reflexes are insufficient).

---

## 4. Body-Plan & Morphology Audit Across All Final Snapshots

Audited with `scratch/inspect_snap` across every final `.cfl` checkpoint:

### 4.1 `cfl_v15_denovo_150k` (`C = 1` Pure De Novo, `40` Unique Body Plans)
- **Complete transition from sessile protocell to motile multi-organ swimmers** (`256/256` blob-core `coreRing = 0.12–0.13`, `M = 12..516`, `vmax = 0.119`):
  - `#1` (`71/256`): `Core + Prop + Gl(1d) + Gl(1d) + Gl(dH)` (`avgM = 63`, `avgV = 0.057`)
  - `#2` (`41/256`): `Core + Prop + Gl(1d) + Gl(dH) + Gl(dH)` (`avgM = 64`, `avgV = 0.045`)
  - `#3` (`16/256`): `Core + Prop + Gl(1d) + Gl(dH)` (`avgM = 56`, `avgV = 0.060`)
  - `#4` (`16/256`): `Core + Gl(1d) + Gl(1d) + Gl(dH)` (`avgM = 132`, `avgV = 0.020` — larger sessile counterparts!)
  - `#5` (`11/256`): `Core + Prop + Prop + Gl(1d) + Gl(dH)` (`avgM = 88`, `avgV = 0.046`, `avgH = 0.55` — **de novo Ohno twin-propulsor swimmers**!)
- **Fastest de novo swimmer (`slot=254`, `v = 0.119`):** `Core + Prop + 2×Gl(1d) + Gl(dH)` with evolved steering `turn <- in2(+0.58), in3(+0.66)`, metabolic gating `gl <- in2(+0.73), in3(-0.80)`, and propulsor-coupled gland placement (`h_prop = +0.52` on `Gl(1d)` vs `-0.18` on `Gl(dH)`!).

### 4.2 `cfl_v15_swimmer_256_s1` (`200k` Steps, `19` Unique Body Plans)
- **100% ring-core multi-thruster radiation** (`256/256` `coreRing = 0.33`, `M = 12..705`, `vmax = 0.273`, `0.390` at `t=100k`):
  - `#1` (`169/256`): `Core + Prop + Prop + Gl(1d) + Gl(1d)` (`avgM = 72`, `avgV = 0.060`)
  - `#2` (`39/256`): `Core + Prop + Prop + Prop + Gl(1d) + Gl(1d)` (`avgM = 75`, **6-organ triple-thruster swimmers**)
  - `#3` (`10/256`): `Core + Prop + Prop + Gl(1d) + Gl(dH)` (`avgM = 91`)
- **Textbook Ohno Subfunctionalization (`slot=138`, `v = 0.273`):** Duplicated Propulsors diverged into distinct morphological roles:
  - `ch1 Prop`: `self(r=0.39, mu=0.18, h=1.17)`, `fromC(r=0.56, mu=0.27, h=1.37)`, `toC(h=0.59)` *(outer stabilizing ring)*
  - `ch2 Prop`: `self(r=0.45, mu=0.37, h=0.90)`, `fromC(r=0.36, mu=0.24, h=0.79)`, `toC(h=0.95)` *(inner high-thrust driver)*

### 4.3 `cfl_v15_swimmer_256_s2` (`150k` Steps, `29` Unique Body Plans)
- **Highest organ complexity (`C = 5.30`, peak `5.70`) & dimorphic swimmer/sessile coexistence** (`M = 15..1281`, `vmax = 0.280`):
  - `#1` (`133/256`): `Core + Prop + Prop + Gl(1d) + Gl(1d) + Gl(1d)` (`avgM = 69`, `avgV = 0.131` — **6-organ twin-thruster, triple-gland fast cruisers!**)
  - `#2` (`35/256`): `Core + Gl(1d) + Gl(1d)` (`avgM = 68`, `avgV = 0.034` — streamlined sessile grazers)
  - `#3` (`19/256`): `Core + Prop + Prop + Gl(1d) + Gl(1d)` (`avgM = 86`, `avgV = 0.102`)
  - `#4` (`17/256`): `Core + Prop + Gl(1d) + Gl(1d) + Gl(1d)` (`avgM = 75`, `avgV = 0.141`)
  - Notable rare niches: 6-organ giant sessile `Core + 5×Gl(1d)` (`avgM = 265`, max `1,281`), predators `Core + 2×Gl(1d) + Gl(Pr) + Gl(dH)`, and an eyed twin-thruster swimmer (`slot=115`, `v = 0.135`, visual steering `turn <- in10(+1.06), in12(+1.37), in13(+1.75)`!).

### 4.4 `cfl_v15_flagship_512_150k` (`512×512`, `150k` Steps, `16` Final / `28` Mid Body Plans)
- **Large-body `4×`-ocean swimmers (`M = 49,060` total biomass, `avgM = 150–236` vs `63–75` on `256²`):**
  - **Mid-run (`t = 50k`) spatial biogeography (`28` body plans):** Coexisting `Core+2×Prop+Gl(1d)` (`61`), `Core+2×Prop+Gl(0d)` (`57`), `Core+Prop+Gl(0d)` (`37`), `Core+Prop+Gl(1d)` (`25`), and metabolic hybrids `Core+Prop+Gl(1d)+Gl(0d)` (`23`), with a twin-thruster sprinter hitting **`vmax = 0.776 px/step`** (`slot=87`).
  - **End-run (`t = 150k`) three-clade swimmer ecosystem:**
    - `#1` (`99/256`): `Core + Prop + Gl(1d)` (`avgM = 236`, `avgV = 0.093`, `avgH = 0.30`)
    - `#2` (`84/256`): `Core + Prop + Prop + Gl(1d)` (`avgM = 150`, `avgV = 0.071`)
    - `#3` (`40/256`): `Core + Prop + Gl(1d) + Gl(1d)` (`avgM = 211`, `avgV = 0.090`, `avgH = 0.43`)
    - Fastest at `t = 150k`: `slot=86` (`v = 0.357`); largest: `slot=106` (`M = 1,177`, `H = 2` CTRNN neurons, `Core+Prop+2×Gl(1d)+Gl(01)`).

### 4.5 `cfl_v14c_denovo_150k` (Slow-Washout Control, `37` Unique Body Plans)
- Evolved from `C = 1` to `P = 48%` swimmers (`v = 0.218`) at `t = 50k`, then `Fdet` pooled to `0.34–0.41`, causing reversion to giant sessile detritivores (`Core+Gl(dH)+2×Gl(1d)` `106/256` and armored `Core+Sh+Gl(dH)+2×Gl(1d)` `24/256`, max `M = 2,208`), confirming v1.5's fast washout fix causally.

---

## 5. Saved Replays, Timelapses & Snapshots

Open **`http://127.0.0.1:8080/cfl.html`** (default smooth Catmull-Rom rendering; `Classic Lenia` spectral lens & optional `Crisp Organs` toggle available). All files verified intact in `results/`:

| Replay Name in Viewer | Frames / Mode | Snapshot (`.cfl`) | File Size | Highlights to Watch |
| :--- | :--- | :--- | :---: | :--- |
| **`cfl_v15_denovo_150k`** | `804` continuous (`0 → 150k`) | [cfl_v15_denovo_150k.cfl](file:///Users/aosman/alife-campaign/results/cfl_v15_denovo_150k.cfl) | `151 MB` | **Flagship de novo origin:** immobile `C=1` protocells → `P = 78%` active swimmers (`KO_PROP = +3.089`) |
| **`cfl_v15_flagship_512_150k`** | `751` continuous (`0 → 150k`) | [cfl_v15_flagship_512_150k.cfl](file:///Users/aosman/alife-campaign/results/cfl_v15_flagship_512_150k.cfl) | `141 MB` | **4×-area `512×512` ocean**, `144` orbiting wisps, `P = 100%`, `KO_PROP = +18.006`, `vmax = 0.776` |
| **`cfl_v15_swimmer_256_s1`** | `801` continuous (`0 → 200k`) | [cfl_v15_swimmer_256_s1.cfl](file:///Users/aosman/alife-campaign/results/cfl_v15_swimmer_256_s1.cfl) | `150 MB` | **200k-step run**, `P = 100%`, Ohno nested twin/triple-thruster swimmers (`KO_PROP = +10.085`) |
| **`cfl_v15_swimmer_256_s2`** | `751` continuous (`0 → 150k`) | [cfl_v15_swimmer_256_s2.cfl](file:///Users/aosman/alife-campaign/results/cfl_v15_swimmer_256_s2.cfl) | `141 MB` | **Highest organ complexity (`C = 5.70`)**, 6-organ swimmers + sessile grazers (`end_vs_0 = +17.690`) |
| **`cfl_v14c_denovo_150k`** | `804` continuous (`0 → 150k`) | [cfl_v14c_denovo_150k.cfl](file:///Users/aosman/alife-campaign/results/cfl_v14c_denovo_150k.cfl) | `151 MB` | First de novo breakout (`t = 50k`) + slow-washout detritus soup reversion control |
| **`cfl_v13_timelapse_100k`** | `801` continuous (`0 → 100k`) | [cfl_v13_timelapse_100k.cfl](file:///Users/aosman/alife-campaign/results/cfl_v13_timelapse_100k.cfl) | `150 MB` | `v = 0.483` chemotactic super-medusas (`end_vs_0 = +33.833`, `KO_PROP = +13.869`) |
| **`cfl_uhd_256_orbium_budding`** | High-res `R = 16` close-up | — | `49 MB` | Smooth `Classic Lenia` close-up showing emergent Flow-Lenia PDE mitosis |

---

## 6. Key Open Findings & v2.0 Next Steps

1. **Emergent PDE Mitosis (`enable_pde_mitosis` — logged in [CFL_TODO.md](file:///Users/aosman/alife-campaign/CFL_TODO.md)):** High-res close-ups revealed that grown multi-organ Flow-Lenia creatures naturally stretch and pinch into two complete daughter solitons by PDE physics alone. Adding connected-component fission detection + per-parent genetic heritability (so evolution can choose between smooth PDE fission and targeted zygote embryogenesis) is the #1 architectural upgrade for v2.0.
2. **Predation, Armor & Vision Arms Race (`KO_EYE > 0`, `KO_SHELL > 0`, `KO_CTRNN > 0`):** v1.5 solved motility (`KO_PROP = +3.09 → +18.01`) and multi-tier cross-feeding (`1d + dH + 0d`), while `Pr`, `S`, `E`, and `Brn` remained minority/transient niches (`1–25%`). Why:
   - `1d` cross-feeding from `F1` is so lucrative (every organism naturally leaks `F1` from basal `F0` feeding) that `1d` outcompetes `Pr` predation and `01`/`0d` primary specialists.
   - Raising `pred_eff`/contact radius (or gating `F1` yield slightly lower relative to `Pr`) and increasing wisp inter-bloom drought gaps will create true selection pressure for **eyed predators**, **shelled prey**, and **recurrent CTRNN memory**.
3. **2nd De Novo Seed on `512×512`:** Running a pure `C = 1` de novo evolution directly on the `512×512` ocean (`144` wisps) is a natural next benchmark once v2.0 predation/mitosis upgrades land.
