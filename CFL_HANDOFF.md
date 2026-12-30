# Combinatorial Flow-Lenia (C-F-L) — Handoff & Embodied-ALife Lessons (v1–v5.2)

**Full technical transfer guide (Sections 1–6):** `/Users/aosman/embodied-alife/FLOW_LENIA_TRANSFER.md`  
**32M-step v5 factorial report:** `/Users/aosman/embodied-alife/REPORT_V5_FACTORIAL.md`  
**2M-step benchmark history:** `/Users/aosman/embodied-alife/BENCHMARK_2M.md`

---

## 1. Core Architectural Target: Combinatorial Flow-Lenia (C-F-L)
Combine Flow-Lenia's continuous soft-matter morphogenesis and individuality with `embodied-alife`'s combinatorial organ-graph + neural control:

1. **Modular Soft-Matter Organ Channels:**
   - Variable-length set of localized soft-matter "organ channels" (propulsive dipole kernel, outer shell/armor membrane kernel, enzyme/toxin gland, anterior sensory eye-spot) living inside one conserved continuous PDE field (preserving organic deformation, crevice squeezing, and hydrodynamic interaction).
2. **Decoupled Lightweight Expandable CTRNN:**
   - Reads per-channel scalar/gradient summaries (food gradient, anterior eye-spot contrast/rays, contact pain, reef density) and modulates kernel weights $h_{ij}(t)$, propulsion bias, and taxis gains in real time.
   - New organs/behaviors wire in cleanly with 1-mutation synaptogenesis (`w_out` initialized at `0.0`, developmentally gated while unexpressed) without shattering the core locomotion soliton.
3. **Reproduction via Zygote Budding + Soft-Matter Embryogenesis:**
   - Instead of binary Voronoi fission (which mangles asymmetric organs like an anterior eye-spot or unilateral mouth), mature adults **bud off a small conserved single-channel zygote droplet (`A_0`)** carrying the mutated/recombined organ-graph genome.
   - As the zygote feeds and accumulates mass, organ channels differentiate sequentially across mass/morphogen thresholds (**core droplet → symmetry-breaking propulsion dipole → anterior eye-spot / outer shell mantle / enzyme or toxin glands**), guaranteeing exact mass/energy conservation at every developmental stage.

---

## 2. Hard-Won Ecological & Evolutionary Laws (v1–v5.2)
1. **Ecology & persistent niche construction set the open-endedness ceiling** (not static genome size):
   - **Many Faint Wisps** (orbiting donut-hole puffs, $r_{\text{orb}} > 1.5\,\sigma_w$) kill sessile reef-polyp camping and spatial dogpiles while preserving gradients for sensory steering.
   - **Persistent Biofilm/Coral Substrate $B(\mathbf{x}, t)$** with differential weathering (`Rf = 3–6%, Mat = 12–18%`) doubled population crash floors (`minN: 159 → 254–335`), rescued specialist guilds from predator crashes, and produced sustained late-stage adaptation.
   - **3 Physical Biomes** (divergence-free Gyre current + calm Shallows + murky Abyssal trench) doubled deep metabolism and boosted sustained adaptation.
2. **Recombination MUST be size-neutral:**
   - Kin-matched modular recombination gave the largest single complexity jump (`EYE +13.1%`, `BRN +17.2%`, `ARM +8.3%`), **but** additive grafting caused fatal size bloat (`c = 12` → extinction).
   - **Rule:** Default to **80% slot-for-slot homologous swap** ($\Delta n = 0$) + 10% bounded grow (`child < mate`) + 10% bounded prune (`child > mate`).
3. **Intermediate specialization convexity ($\alpha \approx 1.40$):**
   - Prevents generalist "grey goo" internalization without creating the $\alpha = 2.0$ developmental growth cliff.
4. **Don't tax an existing locomotion scaffold hoping a neural CPG will replace it:**
   - Taxing `2H` reflex swimming (`V5_STRETCH`) produced `0%` CPGs across 8×2M runs and crushed `2H` (`-33%`), whereas neural control evolved strongly (`s_brn_ko = +0.50/1k`) whenever it added immediate steering/avoidance/navigation value.

---

## 3. Mandatory Physics Anti-Exploit Checklist (Verify Before Long Runs!)
Evolution in continuous physics acts as an adversarial fuzzer. Enforce these 5 tests from day 1:
1. **Strictly Dissipative Passive Physics:** Never inject artificial non-dissipative propulsion shortcuts (`lift`). Purely dissipative local-chord RFT drag ($\|\mathbf{v}_{\text{rel}}'\| \le \|\mathbf{v}_{\text{rel}}\|$) killed 5 exploits simultaneously (zero-drive current surfing, fin spam, head barn-doors, 1M beating 2M, free kinetic injection).
2. **`dt/2` Convergence & CFL Stability:** Enforce CFL bounds on advection, diffusion, and coupling stiffness, and run both a **`dt/2` convergence test** and a **zero-drive stillness test** on every new mechanic (catches explicit-Euler numerical resonance exploits like our `1G2B(0H)` spring rocket and undamped stiff fin hinge ringing).
3. **Non-Propulsive Organ Leverage Audit:** Verify sensory/neural/glandular organs cannot act as cheap mechanical keels/scaffolds (e.g., mirrored `2G1M2B` tail-splint exploit; verify with causal knockouts!).
4. **Fermentation Rate–Yield Balance:** Multi-step shortcut reactions ($\Delta \ge 2$) must have strictly lower per-step energy yield than stepwise chains so fast fermenters don't collapse the trophic base.
5. **Exact Conservation + Deterministic `--seed` Replay + Bit-Exact Snapshots:** Log all cap-clipping and age senescence strictly to Sink `S` (never detritus!), keep `rel|dE|` tight, and support `--seed` + bit-exact save/load + automated Time-Shift (`s50/s_ij/s_ji`, `SELF` negative control) and Causal Knockouts from v1.
