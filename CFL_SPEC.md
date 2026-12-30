# Combinatorial Flow-Lenia (C-F-L) v1 — Architecture & Physics Specification

**Date:** 2026-12-24 *(Rev 2 — all 11 pre-code physics, conservation, developmental & determinism fixes applied)*  
**Target Implementation:** [`src/cfl_core.h`](src/cfl_core.h), [`src/cfl_core.c`](src/cfl_core.c), [`experiments/exp19_cfl.c`](experiments/exp19_cfl.c)  
**Design Synthesis:** Combines `alife-campaign` Per-Organism Flow-Lenia (`porg`, `src/porg_core.{h,c}`) with `embodied-alife` v1–v5.2 evolutionary, ecological, and anti-exploit laws ([`FLOW_LENIA_TRANSFER.md`](file:///Users/aosman/embodied-alife/FLOW_LENIA_TRANSFER.md), [`CFL_HANDOFF.md`](CFL_HANDOFF.md)).

---

## 1. Design Goals, Performance Envelope & Bit-Exact Threading

Combinatorial Flow-Lenia (C-F-L) unifies continuous soft-matter morphogenesis with combinatorial organ modularity, real-time neural control, and clean developmental heredity:

1. **Modular Soft-Matter Organs (`C = 1..6`):** Organisms carry a variable-length, type-sorted list of typed spatial PDE organ channels (`Core` + evolvable/duplicable `Propulsor`, `Shell`, `EyeSpot`, `Gland`) inside one conserved continuous fluid tile.
2. **Decoupled Expandable CTRNN (`H = 0..8`):** Lightweight recurrent neural circuit reading organ-gated sensory summaries (body-frame gradients, directional `EyeSpot` cones, contact pain, reef density) and modulating bounded organ drives in real time without destabilizing core Lenia solitons.
3. **Zygote Budding + Soft-Matter Embryogenesis:** Adults pinch conserved mass from `Core` (`A_0`) into a posterior `A_0`-only zygote droplet; organs differentiate sequentially via pixel-local mass-conserving transdifferentiation (`A_0 → A_c`) across heritable mass thresholds, avoiding binary-fission mangling of asymmetric organs.
4. **Strict Conservation & Zero-Exploit Physics:** Single-currency closed mass–energy ledger (`rel|dE| < 1e-6`), mathematically zero fake-organ propulsion, strictly dissipative passive physics, CFL-bounded `dt/2` convergence, deterministic `--seed` replay, and bit-exact binary snapshots.

### Compute, Tile Geometry & Deterministic Threading (`Accelerate` vDSP)
- **World grid:** $N \times N$ periodic torus (`N = 256` default, `512` supported; power of 2).
- **Per-organism tile:** $T \times T$ with **$T = 64$** (`log2T = 6`, $T^2 = 4,096$ floats = `16 KB`/channel — L1/L2 cache-resident, **4.6× faster FFTs** than `porg`'s `128×128`).
- **Wrap-around safety bounds:** Base kernel radius clamped to $R \in [7.0, 12.0]\text{ px}$ (default $R_0 = 10.0$), kernel `R_rel` $\in [0.40, 1.25]$ (max kernel radius $15\text{ px} < T/4$), and adult `bud_mass_thresh` $\in [50.0, 220.0]$, keeping adult diameters $\lesssim 28\text{ px}$ with $\ge 18\text{ px}$ margin to tile borders. Tiles recenter every step on **full $M_{\text{own}}$ circular COM**.
- **Bit-exact pthread determinism (`n_threads <= 3`):** Worker threads execute *strictly independent* per-organism tile passes (`flow`, `CTRNN`, `differentiation`) writing only to per-organism tile buffers and per-organism `double dH_org, dS_org` accumulators (zero shared writes, zero atomics, zero RNG calls inside workers). The main thread performs all world reductions (`Mw`, `O_sh`, two-pass food & predation scaling, `B` updates, budding/recombination/mutation via `pw->rng`, and `ledger` summation) in **strict ascending slot order `i = 0 .. max_orgs - 1`**, guaranteeing bit-identical results across `n_threads ∈ {1, 2, 3}` and `save/load`.
- **Visualization:** Native `.alife` + `.json` replay export compatible with [`web/replay.html`](web/replay.html).

---

## 2. Modular Soft-Matter Organ Channels (`C_max = 6`)

Each organism $i$ owns $C_i \in [1, 6]$ active continuous fields $A_{i,0}(\mathbf{x}), \dots, A_{i,C_i-1}(\mathbf{x}) \ge 0$ on its $64\times 64$ tile. Slots `1 .. C_i - 1` are kept **canonically sorted by `CflOrganType`** (secondary key `dev_mass_thresh`) for homologous recombination alignment.

| Slot / Type | Physical Role | Allowed Kernels | Energy & Drag Cost |
| :--- | :--- | :--- | :--- |
| **`ORG_CORE`** *(always ch `0`)* | Structural soma, primary growth hub (receives all metabolic & predation $\Delta A$), baseline $F_0 \to F_1$ uptake (`0.35×`), zygote fuel reservoir. | Self-cohesion $K_{0\leftarrow 0}$ + bidirectional couplings with `Propulsor`s only ($K_{0\leftarrow p}$). | Low basal upkeep $\mu_{\text{core}}$. |
| **`ORG_PROPULSOR`** | Active swimming dipole / fin organ. Only organ permitted to generate self-propulsion & rotational steering torque. | Self $K_{p\leftarrow p}$ + **bidirectional** asymmetric coupling with `Core` ($K_{p\leftarrow 0}, K_{0\leftarrow p}$). | Higher basal upkeep $\mu_{\text{prop}}$ + **quadratic kinetic work** $\mu_{\text{move}}\|\Delta\mathbf{x}_{\text{rel}}\|^2$. |
| **`ORG_SHELL`** | Spatial armor mantle. Attenuates contact predation *strictly where $A_{\text{shell}}(\mathbf{x})$ sits*; increases inter-organism collision stiffness; reduces dense-reef crevice repulsion. | **One-way** adhesion to `Core` rim ($K_{s\leftarrow 0}$), linear polarity field from total `Propulsor` mass ($h_{\text{from\_prop}}$), mild self-cohesion ($K_{s\leftarrow s}$). **$h_{0\leftarrow s} \equiv 0$.** | Low upkeep $\mu_{\text{shell}}$ + **strictly dissipative mass drag** in open water. |
| **`ORG_EYESPOT`** | Anterior directional optical sensor. Casts 3 directional cones (`L/C/R`) from its physical centroid $\mathbf{x}_{\text{eye}}$ along body heading $\hat{\mathbf{h}}_i$. | **One-way** adhesion to `Core` rim ($K_{e\leftarrow 0}$) + linear polarity repulsion from total `Propulsor` mass ($h_{\text{from\_prop}} < 0$, naturally locking `EyeSpot` to the anterior nose!) + self-cohesion. **$h_{0\leftarrow e} \equiv 0$.** | High sensory upkeep $\mu_{\text{eye}}$ + dissipative mass drag. |
| **`ORG_GLAND`** | Specialized biochemical organ carrying a 6-pathway convex simplex ($\alpha = 1.40$): Pfeiffer–Schuster cascade ($F_0\to F_1$, $F_0\to F_{\text{det}}$, $F_1\to F_{\text{det}}$, $F_{\text{det}}\to H$), contact predation, or biofilm $B$ secretion. Deposits all synthesized $\Delta A$ into `Core` (`A_0`). | **One-way** adhesion to `Core` ($K_{g\leftarrow 0}$), linear polarity field from total `Propulsor` mass ($h_{\text{from\_prop}}$), self-cohesion. **$h_{0\leftarrow g} \equiv 0$.** | Moderate upkeep $\mu_{\text{gland}}$ + dissipative mass drag + reaction/secretion costs. |

### 2.1 Mathematical Anti-Fake-Propulsor Proof (Closing Exp 17 & v5.1 `2G1M2B` Confounds)
In Flow-Lenia, because $G(K*A; \mu, \sigma) = 2\exp(-(K*A - \mu)^2 / 2\sigma^2) - 1$ is nonlinear, even symmetric affinity coupling ($h_{0c} = h_{c0}$) or internal steric overlap between `Core` and an asymmetric passive organ creates a net self-propelling tractor beam. C-F-L v1 closes both channels completely:

1. **Locomotor vs. Passive Partition:**
   $$M_{\text{loc}}(\mathbf{x}) = A_0(\mathbf{x}) + \sum_{c \in \text{Prop}} A_c(\mathbf{x}), \qquad M_{\text{pas}}(\mathbf{x}) = \sum_{c \in \{\text{Shell, Eye, Gland}\}} A_c(\mathbf{x}), \qquad M_{\text{own}} = M_{\text{loc}} + M_{\text{pas}}$$
2. **Zero Affinity Back-Reaction:** For `Core` and `Propulsor` channels, affinity $U_c$ sums *only* kernels whose source is in `{Core, Propulsor}` ($h_{0\leftarrow \text{pas}} \equiv 0$, $h_{p\leftarrow \text{pas}} \equiv 0$).
3. **Decoupled Internal vs. External Steric Pressure:**
   - **External world overlap** $O_i(\mathbf{x}) = \max(0, M_w(\mathbf{x}) - M_{\text{own}}(\mathbf{x}))$ includes **ALL** channels of *other* organisms, plus external shell stiffness $O_i^{\text{sh}}(\mathbf{x}) = \max(0, M_w^{\text{sh}}(\mathbf{x}) - A_{i,\text{shell}}(\mathbf{x}))$.
   - `Core` and `Propulsor` compute steric pressure on $\tilde{M}_{\text{loc}} = M_{\text{loc}} + O_i + \kappa_{\text{sh}} O_i^{\text{sh}}$ (never pushed internally by own passive organs!).
   - Passive organs (`Shell`, `EyeSpot`, `Gland`) compute steric pressure on full $\tilde{M}_{\text{full}} = M_{\text{own}} + O_i + \kappa_{\text{sh}} O_i^{\text{sh}}$, so they rest organically on `Core`'s surface/interior and deform around obstacles and other organisms.
4. **Strictly Dissipative Passive Mass Drag & Fluid-Relative Co-Advection:**
   - Passive organ mass reduces locomotor mobility strictly dissipatively ($\|\mathbf{v}_{\text{rel}}'\| \le \|\mathbf{v}_{\text{rel}}\|$):
     $$\mu_{\text{pas}} = \frac{1}{1 + c_{\text{pas}} \frac{M_{\text{pas}}^{\text{tot}}}{M_{\text{loc}}^{\text{tot}} + \epsilon}} \in (0, 1]$$
   - After computing `Core`'s displacement $\Delta\mathbf{x}_0(\mathbf{x})$, compute `Core`'s **fluid-relative** mean COM displacement (excluding $\Delta t\,\mathbf{u}_{\text{bg}}$ so background currents are never double-counted!):
     $$\bar{\mathbf{d}}_{\text{core,rel}} = \frac{\sum_{\mathbf{x}} A_0(\mathbf{x})\,\bigl(\Delta\mathbf{x}_0(\mathbf{x}) - \Delta t\,\mathbf{u}_{\text{bg}}(\mathbf{x})\bigr)}{\sum_{\mathbf{x}} A_0(\mathbf{x}) + \epsilon}$$
   - Passive organs receive $\bar{\mathbf{d}}_{\text{core,rel}}$ as their swimming co-advection frame alongside local $\Delta t\,\mathbf{u}_{\text{bg}}(\mathbf{x})$ (paying full $\mu_{\text{move}}\|\Delta\mathbf{x}_{\text{rel}}\|^2$ on their own fluid-relative displacement!).
   - **Result:** In both calm water and the Gyre, any organism with `0` Propulsors (`Core + EyeSpot + Shell + Gland`) has $\bar{\mathbf{d}}_{\text{core,rel}} \equiv \mathbf{0}$, advects passively at exact $1\times\mathbf{u}_{\text{bg}}$, pays zero spurious kinetic work while drifting, and has **mathematically guaranteed zero solo self-propulsion (`0.000 px/step`)**!
5. **Linear Whole-Body Polarity Field (`h_from_prop`):**
   - Let $A_{\text{prop}}^{\text{tot}}(\mathbf{x}) = \sum_{c \in \text{Prop}} A_c(\mathbf{x})$. Convolve once per organism with a precomputed broad Gaussian $K_{\text{pol}}$ ($\sigma_{\text{pol}} = R_0 = 10\text{ px}$, support $r \le 24\text{ px}$; 1 shared FFT when any passive organ is active):
     $$P_{\text{prop}}(\mathbf{x}) = (K_{\text{pol}} * A_{\text{prop}}^{\text{tot}})(\mathbf{x})$$
   - Each passive organ $c$ adds the linear polarity potential $U_c(\mathbf{x}) \mathrel{+}= h_{\text{from\_prop}, c}\,P_{\text{prop}}(\mathbf{x})$ (with $h_{\text{from\_prop}, c} \in [-1.5, +1.5]$, zero back-reaction on `Core`/`Propulsor`).
   - Because $K_{\text{pol}}$ is broad and monotonic across the whole body and sums over *all* propulsors, it is invariant to Ohno duplication and slot order: `EyeSpot` ($h_{\text{from\_prop}} < 0$) smoothly glides to the **anterior nose**, while `Shell` ($h_{\text{from\_prop}} > 0$) forms a **posterior shield** leaving an open anterior mouth!

---

## 3. Flow-Lenia Dynamics, CFL Bounds & Conservation Ledger

### 3.1 Per-Organism Advection & Reintegration
For each active channel $c$, the per-pixel force and displacement on the $64\times 64$ tile are:
$$\alpha_{\text{st}}(\mathbf{x}) = \min\!\left(1,\; \left(\frac{\tilde{M}_c(\mathbf{x})}{\theta_A}\right)^{n_{\text{st}}}\right)$$
$$\mathbf{F}_c(\mathbf{x}) = \mu_{\text{drag}}(\mathbf{x}, B)\,\mu_{\text{pas}}\Bigl[(1 - \alpha_{\text{st}})\,f_{\text{scale}}\,\nabla U_c(\mathbf{x}) - \alpha_{\text{st}}\,r_{\text{scale}}\,\nabla \tilde{M}_c(\mathbf{x}) + \mathbf{F}_{\text{wall}, c}(\mathbf{x})\Bigr] + \mathbf{F}_{\text{rot}}(\mathbf{x})$$
$$\Delta \mathbf{x}_c(\mathbf{x}) = \text{clip}_{\text{max\_disp}}\!\Bigl(\Delta t\,\mathbf{F}_c(\mathbf{x}) + \Delta t\,\mathbf{u}_{\text{bg}}(\mathbf{x}) + \mathbb{I}[c \in \text{Pas}]\,\bar{\mathbf{d}}_{\text{core,rel}}\Bigr)$$

- Note: $\mathbf{F}_{\text{rot}}(\mathbf{x})$ applies identically to **both locomotor AND passive channels** around locomotor COM $\mathbf{x}_{\text{loc}}$ so `EyeSpot`/`Shell`/`Gland` rotate smoothly with the body during turns without shearing off!
- **CFL & Stability Bounds:** $\Delta t = 0.25$, `max_disp = 1.5 px` ($\le 1.5 \Delta x$), `s_reint = 0.55`, pre-clamped $|\Delta t\,\mathbf{F}_{\text{rot}}| \le 0.45\text{ px}$, finite-difference chemical diffusion $D_F \Delta t \le 0.004 \ll 0.18$, kernel weight cap $|h_k| \le 2.5$, `flow_scale <= 45.0`.
- **Exact Conservative Reintegration:** Displacement-relative `box_weights_1d_rel(x, dx, s_reint)` with `w[k] /= sum(w)`. We also log cumulative float32 reintegration roundoff `reint_roundoff = sum(m_before - m_after)` separately in diagnostics so long-run (`100k+`) float32 accumulation never masks genuine conservation bugs.

### 3.2 Closed Single-Currency Mass–Energy Ledger
Biomass $A_{i,c}(\mathbf{x})$ is the organism's sole conserved store. Exact stoichiometric energy potentials:

| Pool | Symbol | Energy Potential $g$ | Notes |
| :--- | :---: | :---: | :--- |
| Organism Biomass (all channels) | $A_{i,c}$ | $g_A = 1.0$ | Single-currency soma + organs |
| Primary Resource (Wisps) | $F_0$ | $g_0 = 6.0$ | Only pool with abiotic inflow $I$ |
| Intermediate Metabolite | $F_1$ | $g_1 = 4.0$ | Produced strictly by $F_0 \to F_1$ fermentation |
| Detritus / Carrion | $F_{\text{det}}$ | $g_2 = 1.5$ | Produced by $F_1\to F_{\text{det}}$, $F_0\to F_{\text{det}}$, starvation, predation waste |
| Persistent Biofilm / Coral Matrix | $B$ | $g_B = 2.0$ | Secreted from biomass / calcified shell; weathering $\to H$ only! |
| Cumulative Heat / Respiration | $H$ | $1.0$ | Monotonically non-decreasing thermodynamic exhaust |
| Cumulative Rule Sink | $S$ | $1.0$ | Cap-clipping (weighted by $g_k, g_B, g_A$), `1e-8` dust cuts, `D33` age senescence, washout |
| Cumulative Abiotic Inflow | $I$ | $1.0$ | Exact integral of $g_0 \Delta F_0^{\text{wisp+bg}}$ added |

**Master Invariant (accumulated in `double` precision in deterministic slot order):**
$$\mathcal{L}(t) = g_A \sum_{i,c,\mathbf{x}} A_{i,c}(\mathbf{x}) + \sum_{k \in \{0,1,\text{det}\}} g_k \sum_{\mathbf{x}} F_k(\mathbf{x}) + g_B \sum_{\mathbf{x}} B(\mathbf{x}) + H(t) + S(t) - I(t) \equiv \mathcal{L}(0)$$
$$\text{Target:}\qquad \text{rel}|\Delta E| = \frac{|\mathcal{L}(t) - \mathcal{L}(0)|}{\mathcal{L}(0) + I(t)} < 10^{-6}$$

**Stoichiometric Cap-Overflow Rule (Enforced Everywhere):**
- Clipping $F_k > F_{\max}$ credits $g_k (F_k - F_{\max})$ to Sink $S$.
- Clipping $B > B_{\max}$ credits $g_B (B - B_{\max})$ to Sink $S$.
- Clipping $A_c > M_{\max}$ or cutting $A_c < 10^{-8}$ credits $g_A \Delta A_c$ to Sink $S$.

### 3.3 Exact Accounting of Every Metabolic & Physical Flux
1. **True Pfeiffer–Schuster Rate–Yield Cascade ($\alpha = 1.40$):**
   Each `ORG_GLAND` allocates a normalized simplex $\mathbf{x} = (x_{01}, x_{12}, x_{02}, x_{2H}, x_{\text{pred}}, x_{\text{reef}})$ ($\sum_r x_r = 1$) via softmax of 6 evolvable logits. Reaction flux per pixel for pathway $(a \to b)$:
   $$J_{a\to b} = \kappa_{\max}(a,b)\,x_{a\to b}^{1.40}\,A_{\text{gland}}(\mathbf{x})\,\frac{F_a^{\text{eff}}}{K_m + F_a^{\text{eff}}}\,\Delta t$$
   - **Fast low-yield incomplete fermentation ($F_0 \to F_1$, excreting usable $F_1$):**
     $\kappa_{01} = 0.24$, $\eta_{01} = 0.55$, $\Delta g = 6.0 - 4.0 = 2.0$ → **$\Delta A = 1.10\,J$/mol $F_0$**, max biomass rate $= 0.24 \times 1.10 = \mathbf{0.264}$, $\Delta F_1 = +J$, $\Delta H = 0.90\,J$. *(Wins in rich ephemeral Wisps where uptake speed dominates!)*
   - **Slow high-yield complete oxidation ($F_0 \to F_{\text{det}}$, full single-step burn):**
     $\kappa_{02} = 0.09$, $\eta_{02} = 0.50$, $\Delta g = 6.0 - 1.5 = 4.5$ → **$\Delta A = 2.25\,J$/mol $F_0$** ($2.05\times$ higher yield per mole!), max biomass rate $= 0.09 \times 2.25 = \mathbf{0.2025} < 0.264$, $\Delta F_{\text{det}} = +J$, $\Delta H = 2.25\,J$. *(Wins in sparse/oligotrophic regions where $F_0$ yield dominates!)*
   - **Secondary cross-feeder ($F_1 \to F_{\text{det}}$):**
     $\kappa_{12} = 0.18$, $\eta_{12} = 0.55$, $\Delta g = 4.0 - 1.5 = 2.5$ → **$\Delta A = 1.375\,J$/mol $F_1$**, max rate $= 0.2475$, $\Delta F_{\text{det}} = +J$, $\Delta H = 1.125\,J$. *(Note: two-step consortium `F0→F1` + `F1→F_det` yields $1.10 + 1.375 = 2.475 > 2.25$ total biomass per mole $F_0$!)*
   - **Detritivore / Scavenger ($F_{\text{det}} \to H$):**
     $\kappa_{2H} = 0.16$, $\eta_{2H} = 0.50$, $\Delta g = 1.5$ → **$\Delta A = 0.75\,J$/mol $F_{\text{det}}$**, max rate $= 0.120$, $\Delta H = 0.75\,J$.
   - **Core baseline grazing:** `ORG_CORE` (`A_0`) runs $F_0 \to F_1$ at $0.35\times$ baseline rate ($\kappa = 0.084$) so a `C = 1` de novo proto-cell survives and buds before evolving its first `ORG_GLAND`.
   - **Growth Target Channel (Critical Invariant):** **ALL synthesized biomass $\Delta A$ (from `Core` grazing, `ORG_GLAND` reactions, AND contact predation) is deposited strictly into `Core` (`A_0`) at the consuming pixel**; Phase-2 homeostatic `A_0 → A_c` then feeds all organs cleanly without gland bloat or Core starvation!
   - **Two-Pass Conservation Guard:** At every world pixel, if summed demand $\sum_i J_{i,a} > F_a(\mathbf{x})$, scale all consumers at that pixel down proportionally by $F_a / \sum J_{i,a}$ so $F_a \ge 0$ identically and every Joule removed is conserved.
2. **Paid Kinetic Work Dissipation (Kills `flow_scale` / $h_k$ Inflation):**
   For every active pixel moving by fluid-relative displacement $\Delta\mathbf{x}_{\text{rel}} = \Delta\mathbf{x}_c - \Delta t\,\mathbf{u}_{\text{bg}}(\mathbf{x})$:
   $$\Delta A_{\text{work}} = -\min\!\left(0.25\,A_c,\; \mu_{\text{move}}\,\|\Delta\mathbf{x}_{\text{rel}}\|^2\,A_c\right), \qquad \Delta H = g_A |\Delta A_{\text{work}}|$$
3. **Basal Organ & CTRNN Maintenance Upkeep:**
   - Per-channel decay $\mu_c A_c \Delta t$ (`Core: 0.016`, `Shell: 0.014`, `Propulsor: 0.022`, `Gland: 0.022`, `EyeSpot: 0.032`).
   - CTRNN upkeep $\Delta M_{\text{brain}} = (\mu_H H_{\text{act}} + \mu_{\text{syn}} N_{\text{syn,active}})\,\Delta t$ drawn proportionally from `Core` (`A_0`).
   - Decay split: $50\%$ of $g_A \Delta A$ returns as detritus $\Delta F_{\text{det}} = 0.50\,g_A \Delta A / g_2$ (cap overflow $\times g_2 \to S$), $50\%$ goes to Heat $H$.
4. **Death & `D33` Senescence-to-Sink (Exact 100% Partition Per Channel!):**
   - **Tiny / Starvation death** (`relative_starve`: $M_i < 0.40\,M_{\text{peak}}$ for `200` steps, or $M_i < 12.0$):
     - **`ORG_SHELL` pixels** (when `enable_reef = true`): **`50%` → Reef $B$** ($\Delta B = 0.50\,g_A A_{\text{shell}} / g_B$, cap overflow $\times g_B \to S$), **`20%` → $F_{\text{det}}$** ($\Delta F_{\text{det}} = 0.20\,g_A A_{\text{shell}} / g_2$, cap overflow $\times g_2 \to S$), **`30%` → Heat $H$**. *(When `enable_reef = false`: `70%` → $F_{\text{det}}$, `30%` → $H$.)*
     - **Non-shell channels (`Core`, `Propulsor`, `EyeSpot`, `Gland`):** **`70%` → $F_{\text{det}}$** (cap overflow $\times g_2 \to S$), **`30%` → Heat $H$**.
     - *(Exact 100.000% per channel — zero >100% calcification leak!)*
   - **Age senescence (`D33`, `age > T_max_age = 12,000` steps):** Mass routed **100% strictly to Sink $S$** (zero detritus subsidy!).

---

## 4. Zygote Budding & Soft-Matter Embryogenesis

Binary Voronoi fission is replaced completely by **conserved Zygote Budding + Two-Phase Soft-Matter Embryogenesis**:

### 4.1 Budding Trigger, Conserved Mass Pinch & `M_peak` Relaxation
An organism $i$ buds when:
1. Age $\ge T_{\text{mat}}$ (`250` steps) and `bud_cooldown == 0` (`cooldown = 200` steps),
2. Total mass $M_i \ge M_{\text{bud}}^{\text{eff}} = M_{\text{bud}, i} \cdot (1 - 0.25\,y_{\text{bud}})$ (where $M_{\text{bud}, i} \in [50.0, 220.0]$ is heritable and $y_{\text{bud}} \in [-1, 1]$ is the CTRNN budding gate output),
3. A free organism slot exists (otherwise bud waits; no silent deletion).

**Exact Mass-Conserving Pinch:**
- Target pinch mass: $m_{\text{pinch}} = \text{clip}(f_{\text{bud}}\,M_i,\; m_{\min},\; 0.45\,M_i)$ with heritable $f_{\text{bud}} \in [0.18, 0.40]$ and anti-spore-spam floor $m_{\min} = 22.0$.
- Subtract $m_{\text{pinch}}$ proportionally from parent `Core` (`A_0`); if $M_{\text{core}} < 1.15\,m_{\text{pinch}}$, draw the shortfall proportionally across all channels so parent `Core` never collapses.
- **Budding metabolic heat tax:** $\epsilon_{\text{bud}} = 0.10$. Heat $H \mathrel{+}= \epsilon_{\text{bud}}\,g_A\,m_{\text{pinch}}$.
- **Preventing the budding–starvation cliff:** Immediately upon budding, relax parent's peak-mass memory:
  $$M_{\text{peak}, i} \leftarrow \max\!\left(M_{\text{post\_bud}, i},\; 0.75\,M_{\text{peak}, i}\right)$$
  Additionally, every step apply a gentle peak-mass decay $M_{\text{peak}, i} \leftarrow \max(M_i, M_{\text{peak}, i}\,\exp(-\Delta t / 4000))$, paired with `f_starve = 0.40`, so healthy post-bud adults or transiently large adults are never trapped in false starvation.
- **Zygote placement:** Spawn a new organism $d$ containing **100% pure `A_0` (`ORG_CORE`)** with exact total mass $(1 - \epsilon_{\text{bud}}) m_{\text{pinch}}$ shaped as a compact Gaussian droplet ($\sigma = 3.2\text{ px}$), placed at parent COM offset by $r_{\text{eject}} = 14\text{ px}$ along posterior $-\hat{\mathbf{h}}_i$ (or random angle if parent has no heading).
- **Initial embryo polarity axis $\hat{\mathbf{p}}_d$:** Initialized to the bud ejection direction (or local $\nabla F_0$ once feeding begins).

### 4.2 Two-Phase Soft-Matter Embryogenesis (`A_0 → A_c`)
Each organ $c \ge 1$ in the genome stores developmental parameters:
- `dev_mass_thresh` $\theta_{\text{dev}, c} \in [20, 140]$ (mass at which organ $c$ begins differentiating),
- `target_frac` $\phi_c \in [0.05, 0.45]$ (target organ mass fraction, normalized so $\sum_{c\ge 1} \phi_c \le 0.72$, preserving $\ge 28\%$ `Core`),
- `init_angle` $\alpha_{\text{dev}, c} \in [-\pi, \pi]$ and `init_radius` $\rho_{\text{dev}, c} \in [0.0, 1.0]$ (polar sector relative to embryo axis $\hat{\mathbf{p}}_d$).

**Two-Phase Pixel-Local Transfer (Prevents Ectopic Second-Organ Spawning!):**
1. **Unexpressed Zygote Phase ($M_i < \theta_{\text{dev}, c}$):** `organ_expressed[c] = false`, $A_c \equiv 0$, skipped in FFTs.
2. **Phase 1 — Initial Polar-Sector Seeding (`organ_age[c] < T_diff = 40` OR $M_c < 0.05\,\phi_c\,M_i$):** Once $M_i \ge \theta_{\text{dev}, c}$, mark `organ_expressed[c] = true` and transfer `A_0 → A_c` weighted by the genomic polar-sector mask $W_{\text{seed}}(r, \theta)$ around `init_angle` / `init_radius`.
3. **Phase 2 — Contact-Localized Homeostatic Replenishment (all steps after seeding, whenever $M_c / M_i < \phi_c$):** Replace $W_{\text{seed}}$ completely with a **local contact mask around the existing organ $A_c$** using a fast 3×3 box blur $\tilde{A}_c = \text{smooth}_{3\times 3}(A_c)$ (zero extra FFTs!):
   $$W_{\text{maint}}(\mathbf{x}) = \frac{\tilde{A}_c(\mathbf{x})}{\tilde{A}_c(\mathbf{x}) + 0.05}$$
   so homeostatic growth *strictly* feeds the organ wherever it has migrated via `h_from_prop` and can never bud an ectopic duplicate on the opposite side of the body!
4. **Conserved Pixel-Local Transfer Equation (Both Phases):**
   $$\Delta m(\mathbf{x}) = \min\!\left(0.15\,A_0(\mathbf{x}),\; \gamma_{\text{diff}}\,W_c(\mathbf{x})\,A_0(\mathbf{x})\,\Delta t\right)$$
   $$A_0(\mathbf{x}) \mathrel{-}= \Delta m(\mathbf{x}), \qquad A_c(\mathbf{x}) \mathrel{+}= (1 - \epsilon_{\text{diff}})\,\Delta m(\mathbf{x}), \qquad H \mathrel{+}= \epsilon_{\text{diff}}\,g_A\,\Delta m(\mathbf{x}), \qquad \epsilon_{\text{diff}} = 0.02$$
5. **Severed Fragments / Debris:** Every `L = 20` steps, 8-connected components of $M_{\text{own}} > 0.08$ are checked. Any detached component not belonging to the main `Core`-bearing body that touches the `6-px` tile border (or persists detached for `>= 100` steps) dissolves conservatively into $F_{\text{det}} + H$ (cap overflow $\times g_2 \to S$). Zero accidental tax-free fission cloning!

---

## 5. Lightweight Expandable CTRNN & Organ-Gated Actuation

### 5.1 Network Structure (`H = 0..8` Hidden Neurons)
- Fixed sensory bus `N_IN = 14`, fixed motor bus `N_OUT = 5`, expandable recurrent hidden layer `H ∈ [0, 8]` (starts at `H = 0` in the de novo founder).
- Direct sensor-to-motor weights `W_dir[5][14]` (initialized `0.0`) enable **1-mutation reflexes** at `H = 0`; adding hidden neurons `H = 1..8` (with `W_out[:, h] = 0.0` initially!) unlocks temporal memory, search spirals, and state switching with zero initial disruption.
- Leaky integrator update ($\Delta t_{\text{nn}} = \Delta t$, $\tau_h \in [1.5, 40.0]$):
  $$s_h(t + \Delta t) = s_h(t) + \frac{\Delta t}{\tau_h}\!\left(-s_h(t) + \sum_{j=0}^{13} W^{\text{in}}_{hj} I_j + \sum_{k=0}^{H-1} W^{\text{rec}}_{hk}\tanh(s_k(t)) + b_h\right)$$
  $$y_m = \tanh\!\left(\sum_{h=0}^{H-1} W^{\text{out}}_{mh}\tanh(s_h) + \sum_{j=0}^{13} W^{\text{dir}}_{mj} I_j + b^{\text{out}}_m\right) \in [-1, 1]$$

### 5.2 Developmentally Gated Sensory Inputs (`N_IN = 14`)
**Body heading $\hat{\mathbf{h}}_i$ definition:** Compute unit vector from mean `Propulsor` centroid to `Core` centroid if $\|\mathbf{x}_{\text{core}} - \mathbf{x}_{\text{prop}}\| \ge 0.5\text{ px}$ (falling back to `Core → EyeSpot` if `Propulsor == 0` and $\|\mathbf{x}_{\text{eye}} - \mathbf{x}_{\text{core}}\| \ge 0.5\text{ px}$); otherwise heading is **undefined** ($\hat{\mathbf{h}}_i = \mathbf{0}$) and all directional body-frame inputs (`7, 8, 9..13`) evaluate strictly to `0.0`.

| Index | Signal | Gating Condition | Physics / Anti-Exploit Rule |
| :---: | :--- | :--- | :--- |
| `0` | Mass ratio $\tanh((M_i - M_{\text{bud}})/M_{\text{bud}})$ | Always (`Core`) | Proprioceptive readiness |
| `1` | Net growth rate $\tanh(20\,\dot{M}_i / M_i)$ | Always (`Core`) | Starvation / feeding feedback |
| `2` | Contact overlap fraction $\tanh(3\,O_i^{\text{mean}})$ | Always (`Core`) | Tactile bump sensor |
| `3` | **Contact pain** $\tanh(15\,\text{dmg}_i / M_i)$ | Always (`Core`) | Instantaneous predation damage (drove `s_brn_ko = +0.50` in v5!) |
| `4` | Local reef density $B(\mathbf{x}_{\text{core}})$ | Always (`Core`) | Habitat / refuge awareness |
| `5` | Local current speed $\|\mathbf{u}_{\text{bg}}\| / u_0$ | Always (`Core`) | Hydrodynamic biome awareness |
| `6..8` | Short-range local $F_{\text{pref}}$ level & body-frame $(\text{fwd}, \text{lat})$ grad | Always (`Core`/`Gland`) | Strictly local $r = 6\text{ px}$ stencil — **NO free long-range global smell!** |
| `9..11` | `EyeSpot` `L / C / R` non-kin biomass cones | **Gated on expressed `ORG_EYESPOT`!** | Cast from physical $\mathbf{x}_{\text{eye}}$ along $\hat{\mathbf{h}}_i$; range $R_{\text{eye}} = R_{\max}\frac{M_{\text{eye}}}{M_{\text{eye}} + 8}\,w_{\text{opt}}(\text{biome}, B)$; weights frozen at `0.0` while no `EyeSpot`. |
| `12` | `EyeSpot` `L − R` nutrient wisp brightness contrast | **Gated on expressed `ORG_EYESPOT`!** | Same optical range & biome/reef occlusion. |
| `13` | `EyeSpot` center reef wall $B$ proximity | **Gated on expressed `ORG_EYESPOT`!** | Enables visual reef-seeking / obstacle avoidance. |

### 5.3 Organ-Gated Bounded Motor Outputs (`N_OUT = 5`)
| Index | Target | Gating | Exact Bounded Effect |
| :---: | :--- | :--- | :--- |
| `0` | **Propulsor throttle** | Expressed `ORG_PROPULSOR` | Scales $h_{0\leftarrow p}(t) = h_{0\leftarrow p,0}(1 + 0.45\,y_0)$ and $h_{p\leftarrow 0}(t) = h_{p\leftarrow 0,0}(1 + 0.45\,y_0)$ — bounded in `[0.55×, 1.45×]`, pays $\mu_{\text{move}}\|\Delta\mathbf{x}_{\text{rel}}\|^2$. |
| `1` | **Zero-net-thrust rotational steering torque** | Expressed `ORG_PROPULSOR` | Computes tangential field around locomotor COM $\mathbf{x}_{\text{loc}}$: $\tilde{\mathbf{f}}(\mathbf{x}) = \text{clip}_{0.45/\Delta t}\!\left(\kappa_{\text{turn}}\,y_1\,\frac{M_{\text{prop}}}{M_{\text{loc}}}\,\frac{\mathbf{r}_\perp}{\|\mathbf{r}\| + 3.0}\right)$, then subtracts the **exact mass-weighted mean over $M_{\text{loc}}$** ($\mathbf{F}_{\text{rot}}(\mathbf{x}) = \tilde{\mathbf{f}}(\mathbf{x}) - \frac{\sum M_{\text{loc}}\tilde{\mathbf{f}}}{\sum M_{\text{loc}}}$) so **net COM thrust $\equiv \mathbf{0}$ identically even at saturation!** Applied to *both* locomotor and passive channels so organs co-rotate smoothly without shearing off; pays full $\mu_{\text{move}}\|\Delta\mathbf{x}_{\text{rel}}\|^2$. |
| `2` | **Gland predation / enzyme throttle** | Expressed `ORG_GLAND` | Scales contact predation & enzyme drive in `[0.25, 1.0]` (via $0.625 + 0.375\,y_2$). |
| `3` | **Gland reef secretion drive** | Expressed `ORG_GLAND` ($x_{\text{reef}} > 0$) | Modulates active biofilm $B$ secretion in `[0.0, 1.0]` (via $0.5 + 0.5\,y_3$). |
| `4` | **Budding threshold gate** | Always (`Core`) | Shifts $M_{\text{bud}}^{\text{eff}} = M_{\text{bud}}(1 - 0.25\,y_4)$. |

---

## 6. Modular Ecological Arena (All Behind Toggle Flags)

All 5 open-endedness levers live in `CflParams` as independent boolean toggles (`enable_wisps`, `enable_biomes`, `enable_reef`, `enable_cascade`, `enable_predation`):

1. **Many Faint Wisps (`enable_wisps`):** $M = 16$ (`256²`) or $64$ (`512²`) orbiting Gaussian $F_0$ puffs ($\sigma_w = 11\text{ px}$, donut-hole orbit $r_{\text{orb}} = 24\text{ px} > 2.1\sigma_w$, duty $\sim 40\%$, bloom period $\tau_{\text{bloom}} = 1,600$ steps, plus 2 permanent orbiting cradle wisps at $0.5\times$ intensity and a tiny background oligotrophic floor $r_{\text{bg}} = 0.0005$ so de novo `C = 1` proto-cells survive to bud while motile swimmers still dominate wisps). Total flux matched to baseline $r_F = 0.005$.
2. **3 Smooth Physical Biomes (`enable_biomes`):**
   - Torus height $z(u,v) = 0.60\sin u + 0.45\cos v + 0.25\sin(u-v)$ → normalized weights $(w_{\text{gyre}}, w_{\text{shallows}}, w_{\text{trench}})$.
   - Strictly divergence-free Gyre current derived numerically from masked streamfunction $\Psi(x,y) = w_{\text{gyre}}(x,y)\cos u \cos v$: $\mathbf{u}_{\text{bg}} = u_0(-\partial_y\Psi, +\partial_x\Psi)$ with $u_0 = 0.18\text{ px/step}$.
   - **Shallows:** calm, slow reef erosion ($0.55\times \lambda_B$), `1.0×` eye optics. **Gyre:** active current, $1.20\times \lambda_B$. **Trench:** calm, murky optics ($0.35\times R_{\text{eye}}$), slow detritus washout ($0.45\times \lambda_{\text{det}}$).
3. **Persistent Biofilm / Coral Matrix $B(\mathbf{x}, t) \in [0, 1]$ (`enable_reef`):**
   - Immobile scalar field (zero FFTs): active secretion from `ORG_GLAND` ($x_{\text{reef}}^{1.40}$, draining real biomass to $g_B \Delta B + H$) + passive calcification of dead `ORG_SHELL` & predation losses (strict 100% channel partition per §3.3).
   - Differential weathering: $\lambda_{\text{crumb}} = 5\lambda_{\text{reef}}$ for $B < 0.25$ vs. $\lambda_{\text{reef}}(1 + 0.5 B)$ for $B \ge 0.25$ (targeting `Mat = 12–18%, Rf = 3–6%`). Weathering & predator reef-chipping route **100% of $g_B \Delta B \to H$** (zero detritus subsidy — kills rock-eating loops!).
   - Couplings: face-averaged harmonic nutrient trapping $D_F(B) = D_{F,0}/(1 + 4 B)$ and $\lambda_F(B) = \lambda_{F,0}/(1 + 4 B)$; predation refugia $\lambda_{\text{eat}} / (1 + 3.5 B)$; bi-biome crevice drag & wall repulsion $-\kappa_{\text{wall}}\,\phi_{\text{bulk}}(\sigma_{\text{shell}})\,\nabla\max(0, B - 0.35)$.
4. **3-Tier Conserved Rate–Yield Cascade (`enable_cascade`):** $F_0 \to F_1 \to F_{\text{det}}$ with exact face-averaged divergence-form diffusion ($\nabla \cdot (D_F \nabla F_k)$) and washout ($g_k \lambda_k F_k \to S$).
5. **Two-Pass Spatial Shell-Attenuated Contact Predation (`enable_predation`):**
   - **Pass 1 (Raw demand accumulation):** For every overlapping non-kin pair $(i, j)$ ($\|\mathbf{k}_i - \mathbf{k}_j\|_2 > \delta_{\text{kin}} = 0.28$) where predator $i$ has expressed `ORG_GLAND` ($x_{\text{pred}} > 0$):
     $$\Delta m^{\text{raw}}_{i\leftarrow j}(\mathbf{x}) = \frac{\lambda_{\text{eat}}\,u_{\text{gland}, i}\,x_{\text{pred}, i}^{1.40}\,A_{\text{gland}, i}(\mathbf{x})\,M_j(\mathbf{x})\,\Delta t}{(1 + \gamma_{\text{sh}}\,\sigma_{\text{shell}, j}(\mathbf{x}))\,(1 + \beta_B\,B(\mathbf{x}))}$$
     Sum total raw demand $D_{\text{pred}, j}(\mathbf{x}) = \sum_{i \ne j} \Delta m^{\text{raw}}_{i\leftarrow j}(\mathbf{x})$ on prey $j$ at pixel $\mathbf{x}$.
   - **Pass 2 (Proportional cap & exact transfer):** Set scale $s_j(\mathbf{x}) = \min(1.0,\; 0.85\,M_j(\mathbf{x}) / (D_{\text{pred}, j}(\mathbf{x}) + \epsilon))$, so total eaten from prey $j$ at any pixel never exceeds `0.85 M_j` regardless of how many predators overlap (zero negative mass, zero slot-order bias!). Apply $\Delta m_{i\leftarrow j} = s_j \Delta m^{\text{raw}}_{i\leftarrow j}$:
     - Prey $j$ loses $\Delta m$ proportionally across its channels at pixel $\mathbf{x}$ and adds $\Delta m$ to `pain_accum` (CTRNN input `I[3]`).
     - Predator $i$'s `Core` (`A_0`) gains $\varepsilon \Delta m$ ($\varepsilon = 0.70$).
     - Remainder $0.30\,\Delta m$: when `enable_reef = true`, `15%` → $F_{\text{det}}$, `5%` → Reef $B$, `10%` → Heat $H$ (`70+15+5+10 = 100%`; cap overflows weighted by $g_2, g_B$ to Sink $S$). When `enable_reef = false`: `20%` → $F_{\text{det}}$, `10%` → Heat $H$.

---

## 7. Heredity, Structural Mutation & Size-Neutral Recombination

### 7.1 Founder Presets
1. **Default De Novo Founder (`CFL_FOUNDER_PROTO_CELL`):** Symmetric `C = 1` (`ORG_CORE` only, `H = 0` hidden neurons, all `W_dir = 0`). Tests true de novo origin of motility, organs, and neural control.
2. **Swimmer Control / Unit-Test Founder (`CFL_FOUNDER_PROTO_SWIMMER`):** `C = 2` (`ORG_CORE` + calibrated motile posterior `ORG_PROPULSOR`, `H = 0`). Explicitly a control/unit-test preset for rapid steering, embryogenesis, and knockout verification.

### 7.2 Type-Aligned Size-Neutral Kin-Matched Recombination (`V5_RECOMB` v5.1 Fix)
At budding, scan mature alive neighbors $j \ne i$ (`age >= T_mat`, $M_j \ge 0.7 M_{\text{peak}, j}$) within $r_{\text{mate}} = 48\text{ px}$ satisfying $\|\mathbf{k}_i - \mathbf{k}_j\|_2 \le \delta_{\text{kin}}$. With probability `0.50`, reservoir-sample one mate $j$ and recombine into the zygote's genome before mutation:
- **Organ list (canonically type-sorted, `80% / 10% / 10%` size-neutral rule):**
  - `80%`: **Type-aligned homologous swap** ($\Delta C = 0$) — pair organs of matching `CflOrganType` between parent $i$ and mate $j$ (1st `Propulsor` with 1st `Propulsor`, 1st `EyeSpot` with 1st `EyeSpot`, etc.) and swap each matched `CflOrganSpec` atomically with prob `0.50` (unpaired organs stay untouched; zero broken `[Prop, Prop]`/`[Eye, Eye]` chimeras!).
  - `10%`: **Bounded grow** — only if `child.n_ch < mate.n_ch` and `child.n_ch < CFL_MAX_CH`, copy one organ from `mate` and re-sort by type.
  - `10%`: **Bounded prune** — only if `child.n_ch > mate.n_ch` and `child.n_ch > 1`, drop one organ `c >= 1` from `child`.
- **CTRNN (`80% / 10% / 10%` size-neutral rule):**
  - Each hidden neuron $h$ moves as an atomic functional unit **`(tau[h], bias_h[h], W_in[h][:], W_out[:][h], W_rec[h][h])`**; cross-neuron `W_rec[h][k]` ($k \ne h$) inherits from the shared donor if both $h, k$ came from the same parent, else retains parent $i$'s entry.
  - `80%` homologous neuron-unit swap ($\Delta H = 0$), `10%` bounded grow (`child.H < mate.H`), `10%` bounded prune (`child.H > mate.H`), plus independent `50%` swap of `W_dir` rows and `50%` swap of neutral controls `neut[0..2]`.

### 7.3 Drake's Rule Scaling, Exact-Invariance Ohno Duplication & Honest De Novo Seeding
- **Continuous parameter mutations (Drake's Rule):**
  - Kernel & body params: $p_{\text{param}} \propto 1 / K_{\text{act}}$ (~2.5 expected mutations/birth regardless of organ count), matched on `neut[0..2]`.
  - CTRNN weights: $p_{\text{in/dir}} \propto 1 / \max(1, H_{\text{act}})$, $p_{\text{rec}} \propto 1 / \max(1, H_{\text{act}}^2)$.
  - **Developmentally gated synaptogenesis:** Optic input columns (`I[9..13]`) and unused organ motor rows stay frozen at `0.0` while unexpressed; on first acquisition of the organ, receive small `N(0, 0.05)` seeding.
- **Macro-structural mutations (constant per-birth rates):**
  - **`p_add_organ = 0.04`** (if `n_ch < 6`): add a new typed organ (`Propulsor`, `Shell`, `EyeSpot`, or `Gland`, `target_frac = 0.14`) and re-sort by type.
    - *Honest De Novo `ORG_PROPULSOR` Seeding:* Initializes `k_from_core` and `k_to_core` around symmetric adhesion ($h_{0p} = 0.85 + \mathcal{N}(0, 0.15)$, $h_{p0} = 0.85 + \mathcal{N}(0, 0.15)$) — **NO hand-tuned Medusa is pasted in!** Only weak random symmetry breaking occurs initially; natural selection amplifies and tunes the dipole into fast directional swimming.
  - **`p_dup_organ = 0.04` (Exact-Invariance Ohno Duplication, if `1 < n_ch < 6`):** Clone an existing organ $c \ge 1$ into $(c, c')$:
    1. Halve `target_frac ← target_frac / 2` on both copies (splitting organ mass $A_c \to A_c/2 + A_c/2$).
    2. For every kernel whose **source is $A_c$** (`k_self`, and `k_to_core` if `ORG_PROPULSOR`): scale **`(mu, sigma) ← (mu / 2, sigma / 2)`** so $G(K * (A_c/2); \mu/2, \sigma/2) \equiv G(K * A_c; \mu, \sigma)$ identically (preventing nonlinear Lenia explosion!).
    3. If `ORG_PROPULSOR`, halve `k_to_core.h ← k_to_core.h / 2` so summed affinity onto `Core` is identically preserved.
    4. Leave `k_from_core` and `h_from_prop` unchanged (since `Core` mass $A_0$ and total $A_{\text{prop}}^{\text{tot}}$ are unchanged!).
  - **`p_drop_organ = 0.03`** (if `n_ch > 1`): remove a random organ `c >= 1`.
  - **`p_add_neuron = 0.04`** (if `H < 8`): append hidden neuron with small random `W_in` and **`W_out[:, h] = 0.0`** (zero initial disruption, 1-mutation gradient).
  - **`p_drop_neuron = 0.03`** (if `H > 0`): remove a random hidden neuron.

---

## 8. Core C Struct Layouts (`src/cfl_core.h`) & Binary Snapshot Format

```c
#define CFL_TILE_SIZE   64
#define CFL_TILE_LOG2   6
#define CFL_MAX_ORGS    256
#define CFL_MAX_CH      6     // ch 0 = Core, ch 1..5 = type-sorted modular organs
#define CFL_MAX_H       8     // expandable CTRNN hidden neurons
#define CFL_N_IN        14
#define CFL_N_OUT       5
#define CFL_N_GLAND_RX  6     // F0->F1, F1->Fdet, F0->Fdet, Fdet->H, Pred, Reef

typedef enum {
    ORG_CORE      = 0,
    ORG_PROPULSOR = 1,
    ORG_SHELL     = 2,
    ORG_EYESPOT   = 3,
    ORG_GLAND     = 4
} CflOrganType;

typedef struct {
    CflOrganType type;
    KernelSpec k_self;          // c <- c
    KernelSpec k_from_core;     // c <- 0 (unused for Core)
    KernelSpec k_to_core;       // 0 <- c (ONLY active for ORG_PROPULSOR; h == 0 for passive organs!)
    float h_from_prop;          // Linear weight on broad Gaussian K_pol * sum(A_prop) (0 back-reaction)
    // Two-phase embryogenesis parameters
    float dev_mass_thresh;      // Mass threshold to begin A_0 -> A_c differentiation
    float target_frac;          // Target mass fraction (simplex-normalized at runtime)
    float init_angle;           // Phase-1 polar sector angle (rad) relative to embryo axis
    float init_radius;          // Phase-1 polar sector radial offset [0..1]
    // Gland 6-pathway logits (softmax -> alpha=1.40 convex allocation)
    float gland_logits[CFL_N_GLAND_RX];
} CflOrganSpec;

typedef struct {
    int n_hidden;                           // 0..CFL_MAX_H
    float tau[CFL_MAX_H];                   // Time constants [1.5..40.0]
    float bias_h[CFL_MAX_H];
    float bias_out[CFL_N_OUT];
    float W_in[CFL_MAX_H][CFL_N_IN];
    float W_rec[CFL_MAX_H][CFL_MAX_H];
    float W_out[CFL_N_OUT][CFL_MAX_H];
    float W_dir[CFL_N_OUT][CFL_N_IN];       // Direct 1-mutation reflexes at H=0
} CflCtrnnGenome;

typedef struct {
    int n_ch;                               // 1..CFL_MAX_CH (ch 0 = ORG_CORE; 1..n_ch-1 sorted by type)
    float R;                                // Base kernel radius clamped [7.0..12.0] px
    float flow_scale, rep_scale, theta_A, n_steric;
    float bud_mass_thresh;                  // Clamped [50.0..220.0]
    float bud_frac;                         // Clamped [0.18..0.40]
    float kin_tag[2];                       // Continuous MHC/kin recognition vector
    float neut[3];                          // Matched neutral drift controls
    CflOrganSpec organs[CFL_MAX_CH];
    CflCtrnnGenome brain;
} CflGenome;
```

### Bit-Exact Binary Snapshot (`CFLSNAP1`)
`cfl_save(world, path)` and `cfl_load(path)` serialize:
1. Magic `"CFLSNAP1"`, version, `CflParams`, `step_count`, `next_id`, PRNG `rng` state, and exact `double` `CflLedger` accumulators (`E0, H, S, I, reint_roundoff`).
2. Full world fields `F0, F1, F_det, B` (`N × N` raw IEEE-754 floats).
3. All alive `CflOrg` structs (exact genome, CTRNN hidden states `s[H]`, developmental flags/ages, `peak_mass`, origins `(ox, oy)`, and active `A[0..n_ch-1]` `64×64` raw floats).

---

## 9. Mandatory 9-Gate Verification & Anti-Exploit Test Suite (`exp19_cfl.c`)

Before running any long evolution experiment, `exp19_cfl --mode tests` must pass **9/9 automated gates**:

| Gate | Test Name | Pass Criterion |
| :---: | :--- | :--- |
| **1** | **Closed Mass–Energy Ledger** | 500 steps with Wisps + Biomes + Reef + Cascade + Multi-Predator Overlap + Budding + Shell Death + Senescence ON → `rel|dE| < 1e-6`, zero negative fields. |
| **2** | **Zero-Propulsor Stillness & Gyre Drift Parity** | Solo `Core + EyeSpot + Shell + Gland` (`0` Propulsors): (a) calm tank 500 steps → COM displacement `< 0.10 px`; (b) active Gyre 200 steps → passive organs stay co-localized with `Core` (`|COM_pas - COM_core| < 2 px`, zero double-advection rip-off, zero spurious kinetic work). |
| **3** | **Zero-Net-Thrust Steering & Dissipative Drag** | (a) `u_turn = +1.0` with `h_prop = 0` gives COM drift `< 0.10 px` (even at clamped max torque); (b) on `Core + Propulsor + EyeSpot`, `u_turn = ±1.0` smoothly rotates both locomotor & passive organs without shearing while paying positive kinetic work; (c) adding `Shell`/`EyeSpot` satisfies `speed(Core+Prop+Shell) <= speed(Core+Prop)`. |
| **4** | **`dt/2` Convergence & CFL Stability** | 200-step trajectory at `dt = 0.25` vs `2×` substeps at `dt = 0.125` on swimming+turning+reef-interacting org → COM divergence `< 5%`, zero numerical ringing. |
| **5a** | **Pure-`A_0` Zygote Budding & Embryogenesis** | Mature 4-organ adult (`Core+Prop+Eye+Shell`) buds a pure `A_0` droplet (`rel|dE| < 1e-6`), parent survives post-budding without false starvation; daughter feeds, crosses thresholds sequentially, differentiates all 4 organs (zero ectopic second blobs), `EyeSpot` self-localizes anteriorly opposite `Propulsor`, and swims! |
| **5b** | **De Novo `C = 1` Proto-Cell Cradle Viability & Ohno Invariance** | (a) Immobile `C = 1` `PROTO_CELL` survives & buds `>= 2` generations in Wisps (`enable_wisps = true`), while `C = 2` swimmers outcompete it; (b) Ohno-duplicating an organ (`mu/2, sigma/2, h/2`) maintains stable mass & speed (`|Δv/v| < 10%`, zero explosion). |
| **6** | **Spatial Shell Armor, Reef Cover & Zero-Rock-Eating** | Rear attack on posterior-armored prey deals `< 0.35×` damage of frontal attack; reef $B \ge 0.4$ attenuates predation `>= 2×`; multi-predator overlap never yields negative prey mass; reef weathering & predator chipping produce `ΔF_det == 0.0` (100% to Heat $H$). |
| **7** | **Bit-Exact `save/load`, `--seed` & 3-Thread Determinism** | Save at `t = 250`, reload, run to `t = 500` → `max|diff| == 0.0`; `n_threads = 1` vs `n_threads = 3` → bit-identical (`max|diff| == 0.0`) across all fields, tiles, and ledger. |
| **8** | **Assay Harness Calibration (`SELF` + Knockouts)** | `SELF` control (`t` vs `t`, `mut = 0`, 3 reps) stays within `|s_self| < 0.15`; automated knockouts (`s_ctrnn_ko`, `s_eye_ko`, `s_shell_ko`, `s_prop_ko`, `s_bio_ko`) and Time-Shift matrix (`s50, s_ij, s_ji`) execute cleanly. |

---

## 10. Complete Default v1 Parameter Table

| Parameter | Symbol | Default Value | Rationale / Source |
| :--- | :---: | :---: | :--- |
| World size / Tile size | $N / T$ | `256 / 64` | 4.6× faster tile FFTs; 50–100 orgs at ~5–10 ms/step |
| Time step / Max disp / Reint | $\Delta t / \text{max\_disp} / s_{\text{reint}}$ | `0.25 / 1.5 px / 0.55` | CFL-stable advection & displacement-relative weights |
| Base radius / Bounds | $R_0$ (`[min, max]`) | `10.0` (`[7.0, 12.0]`) | Guarantees `>= 18 px` tile margin on `64×64` |
| Steric threshold / exp | $\theta_A / n_{\text{st}}$ | `1.80 / 2.0` | Scaled proportionally from `porg` |
| Kinetic work coeff | $\mu_{\text{move}}$ | `0.012` | Taxes fluid-relative $\|\Delta\mathbf{x}_{\text{rel}}\|^2$; kills `flow_scale` inflation |
| Passive mass drag | $c_{\text{pas}}$ | `0.45` | Strictly dissipative load from `Shell`/`EyeSpot`/`Gland` mass |
| Allocation convexity / Half-sat | $\alpha / K_m$ | `1.40 / 0.25` | Specializes without $\alpha=2$ cliff; standard Michaelis–Menten |
| Chemical caps | $F_{\max} / B_{\max}$ | `1.0 / 1.0` | Cap overflows credit $g_k \Delta F, g_B \Delta B \to S$ |
| Chemical diffusivities | $D_{F_0} / D_{F_1} / D_{F_{\text{det}}}$ | `0.015 / 0.012 / 0.008` | Face-averaged harmonic diffusion ($D\Delta t \le 0.004 \ll 0.18$) |
| Chemical washout rates | $\lambda_{F_0} / \lambda_{F_1} / \lambda_{F_{\text{det}}}$ | `0.0020 / 0.0025 / 0.0030` | Attenuated by $1/(1+4B)$; Trench $0.45\times$ on $F_{\text{det}}$ |
| Wisp count / radius / orbit | $M / \sigma_w / r_{\text{orb}}$ | `16 / 11 px / 24 px` | Donut-hole $r_{\text{orb}} > 2.1\sigma_w$ + 2 cradle wisps + $r_{\text{bg}}=0.0005$ |
| Gyre peak current | $u_0$ | `0.18 px/step` | Divergence-free numerical curl of $\Psi = w_{\text{gyre}}\cos u\cos v$ |
| Reef weathering | $\lambda_{\text{crumb}} / \lambda_{\text{reef}}$ | `0.0025 / 0.0005` | `5×` differential ratio targeting `Mat 12–18%, Rf 3–6%` |
| Reef wall & shell stiffness | $\kappa_{\text{wall}} / \kappa_{\text{sh}}$ | `8.0 / 1.5` | Dense reef ($B>0.35$) wall repulsion & inter-org shell stiffness |
| Predation rate / eff / cover | $\lambda_{\text{eat}} / \varepsilon / \gamma_{\text{sh}} / \beta_B$ | `0.30 / 0.70 / 4.0 / 3.5` | Two-pass capped (`<=0.85 M_j`) spatial contact predation |
| Budding heat tax / Floor / Bounds | $\epsilon_{\text{bud}} / m_{\min} / M_{\text{bud}}$ | `0.10 / 22.0 / [50, 220]` | Anti-spore-spam floor + exact parent `A_0` pinch |
| Differentiation rate / tax / dur | $\gamma_{\text{diff}} / \epsilon_{\text{diff}} / T_{\text{diff}}$ | `0.25 / 0.02 / 40 st` | Phase-1 polar mask → Phase-2 `smooth_3x3(A_c)` homeostatic mask |
| Starvation & `D33` Senescence | $f_{\text{starve}} / \tau_{\text{peak}} / T_{\text{max\_age}}$ | `0.40 / 4000 / 12,000` | Relaxed `M_peak` on bud + slow decay; `D33` routes 100% to $S$ |
| CTRNN steering & Eye optics | $\kappa_{\text{turn}} / R_{\max} / d_{\text{head,min}}$ | `3.2 / 28.0 px / 0.5 px` | Pre-clamped zero-thrust torque (`<=0.45 px`), heading min dipole `0.5 px` |
| CTRNN upkeep | $\mu_H / \mu_{\text{syn}}$ | `0.0025 / 0.0004` | Drawn from `Core` (`A_0`) → Heat $H$ |
