#ifndef CFL_CORE_H
#define CFL_CORE_H

#include "sim_core.h"
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// =========================================================================
// Combinatorial Flow-Lenia (C-F-L) v1 Constants
// =========================================================================
#ifndef CFL_TILE_SIZE
#define CFL_TILE_SIZE    64
#endif
#ifndef CFL_TILE_LOG2
#  if CFL_TILE_SIZE == 128
#    define CFL_TILE_LOG2 7
#  elif CFL_TILE_SIZE == 64
#    define CFL_TILE_LOG2 6
#  elif CFL_TILE_SIZE == 32
#    define CFL_TILE_LOG2 5
#  else
#    define CFL_TILE_LOG2 6
#  endif
#endif
#ifndef CFL_MAX_ORGS
#define CFL_MAX_ORGS     256
#endif
#define CFL_MAX_CH       12    // ch 0 = Core, ch 1..11 = ecologically regulated modular organs
#define CFL_MAX_H        8     // expandable CTRNN hidden neurons
#define CFL_BASE_H       2     // baseline recurrent core (zero W_dir bypass; extra H > 2 taxed)
#define CFL_N_IN         19    // 0..8 Core/proprioceptive, 9..13 EyeSpot, 14=F1, 15=Fdet, 16=local T_nk, 17=Eye T_fwd, 18=tent_touch
#define CFL_N_OUT        7     // 0=Thrust, 1=Turn, 2=Bite, 3=Reef, 4=Bud, 5=Toxin/Ink u_tox, 6=Tentacle u_tent
#define CFL_N_GLAND_RX   6     // 0:F0->F1, 1:F1->Fdet, 2:F0->Fdet, 3:Fdet->H, 4:Pred, 5:Reef
#define CFL_MAX_WISPS    144

// Stoichiometric energy potentials (exact closed single-currency ledger)
#define CFL_G_A          1.0   // Biomass (all channels)
#define CFL_G_F0         6.0   // Primary resource (wisps)
#define CFL_G_F1         4.0   // Intermediate metabolite
#define CFL_G_FDET       1.5   // Detritus / carrion
#define CFL_G_B          0.045 // Persistent biofilm / calcified coral reef matrix (low mineral enthalpy -> affordable structural reef)
#define CFL_G_TOX        1.0   // Secreted toxin / squid-ink plume (paid 1:1 from biomass, decays 100% -> Heat H!)

typedef enum {
    ORG_CORE      = 0,
    ORG_PROPULSOR = 1,
    ORG_SHELL     = 2,
    ORG_EYESPOT   = 3,
    ORG_GLAND     = 4,
    ORG_GANGLION  = 5,
    ORG_TOXIN     = 6,
    ORG_FIN       = 7,
    ORG_TENTACLE  = 8
} CflOrganType;
#define CFL_N_ORG_TYPES 9

typedef enum {
    SHOCK_NONE   = 0,
    SHOCK_BLEACH = 1,  // Localized quadrant reef bleaching (6x lam_B_reef)
    SHOCK_STORM  = 2,  // Super-Storm high-shear gyre current burst (2.5x u_bg)
    SHOCK_UPWELL = 3   // Iso-energetic F1/Fdet marine-snow upwelling in Trench/Gyre
} CflShockType;

static inline int cfl_eval_shock(int step, unsigned int seed, bool enable_shocks,
                                 int shock_period, int shock_dur, int *out_quad) {
    if (out_quad) *out_quad = -1;
    if (!enable_shocks || shock_period <= 0 || shock_dur <= 0 || step < shock_period) return SHOCK_NONE;
    int ep = step / shock_period;
    uint32_t h = ((uint32_t)ep * 2654435761u) ^ ((uint32_t)seed * 2246822519u) ^ 0x9E3779B9u;
    h ^= (h >> 16);
    h *= 0x85EBCA6Bu;
    h ^= (h >> 13);
    int span = shock_period - shock_dur;
    int off = (span > 200) ? (int)(h % (uint32_t)(span - 100)) + 50 : 0;
    int local = step - ep * shock_period;
    if (local >= off && local < off + shock_dur) {
        int stype = 1 + (int)((h >> 8) % 3u);
        if (out_quad) *out_quad = (int)((h >> 12) & 3u);
        return stype;
    }
    return SHOCK_NONE;
}

typedef enum {
    RX_F0_TO_F1   = 0,  // Fast low-yield fermentation (rate 0.264, yield 1.10/mol)
    RX_F1_TO_FDET = 1,  // Secondary cross-feeder (rate 0.2475, yield 1.375/mol)
    RX_F0_TO_FDET = 2,  // Slow high-yield complete oxidation (rate 0.2025, yield 2.25/mol)
    RX_FDET_TO_H  = 3,  // Detritivore / scavenger (rate 0.120, yield 0.75/mol)
    RX_PRED       = 4,  // Spatial shell-attenuated contact predation
    RX_REEF       = 5   // Active biofilm / coral matrix secretion
} CflGlandRx;

typedef struct {
    CflOrganType type;
    // Soft-matter Lenia kernels for this organ
    KernelSpec k_self;          // c <- c
    KernelSpec k_from_core;     // c <- 0 (unused for Core)
    KernelSpec k_to_core;       // 0 <- c (ONLY active for ORG_PROPULSOR; h == 0 for passive organs!)
    float h_from_prop;          // Anterior-posterior weight on broad Gaussian K_pol * sum(A_prop) (0 back-reaction)
    float h_bilat;              // Bilateral lateral-lobe weight along perp(heading) (0 back-reaction; >0 wings/paired lobes, <0 midline!)
    float asym_a1;              // Anterior-posterior dipole crescent bias in [-0.75, +0.75] (cos(theta - theta_h))
    float asym_a2;              // Bilateral wing / dorsal-ventral rib bias in [-0.75, +0.75] (cos(2*(theta - theta_h)))

    // Two-phase embryogenesis parameters
    float dev_mass_thresh;      // Mass threshold to begin A_0 -> A_c differentiation
    float target_frac;          // Target mass fraction (normalized at runtime so Core >= 28%)
    float init_angle;           // Phase-1 polar sector angle (rad) relative to embryo axis
    float init_radius;          // Phase-1 polar sector radial offset [0..1]

    // Discrete 1-enzyme Gland role (0..5, matching embodied-alife 1-enzyme gut; zero softmax leakage!)
    int   gland_rx;             // CflGlandRx (RX_F0_TO_F1 .. RX_REEF)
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
    float flow_scale;
    float rep_scale;
    float theta_A;
    float n_steric;
    float bud_mass_thresh;                  // Clamped [50.0..220.0]
    float bud_frac;                         // Clamped [0.18..0.40]
    float kin_tag[2];                       // Continuous MHC/kin recognition vector
    float neut[3];                          // Matched neutral drift controls
    CflOrganSpec organs[CFL_MAX_CH];
    CflCtrnnGenome brain;
} CflGenome;

typedef struct {
    bool alive;
    int id;
    int parent_id;
    int founder_id;
    int lineage_tag;                        // Passive tag for Time-Shift & Knockout assays (0 = unset, 1 or 2)
    int generation;
    int birth_step;
    int age;
    int ox, oy;                             // World origin of tile pixel (0,0) in [0, N)

    CflGenome genome;
    float *A[CFL_MAX_CH];                   // T x T tile fields (allocated for 0..CFL_MAX_CH-1)

    // Precomputed FFT kernels on T x T (rebuilt when kernels_dirty == true)
    float *K_self_re[CFL_MAX_CH];
    float *K_self_im[CFL_MAX_CH];
    float *K_from_core_re[CFL_MAX_CH];
    float *K_from_core_im[CFL_MAX_CH];
    float *K_to_core_re[CFL_MAX_CH];        // Only populated for ORG_PROPULSOR
    float *K_to_core_im[CFL_MAX_CH];
    bool kernels_dirty;
    float last_kernel_heading_ang;
    bool  has_oriented_kernels;
    float *o_eff_pre;                       // Precomputed kin/predator-aware external steric overlap (T x T, lazy)
    bool   has_o_eff_pre;
    float *col_pre;                         // Precomputed inner-core inter-organism collision field (T x T, lazy)
    bool   has_col_pre;

    // Embryogenesis & developmental state
    bool organ_expressed[CFL_MAX_CH];       // ch 0 always true; ch>=1 flips true when M >= dev_mass_thresh
    int  organ_age[CFL_MAX_CH];             // steps since organ expression began (Phase 1 < T_diff)
    float embryo_axis_x, embryo_axis_y;     // Initial polarity unit vector from bud ejection

    // CTRNN runtime state
    float nn_state[CFL_MAX_H];              // Hidden neuron states s_h
    float nn_in[CFL_N_IN];                  // Last sensory vector (for telemetry/diagnostics)
    float nn_out[CFL_N_OUT];                // Last motor outputs y_m in [-1, 1]
    float pain_accum;                       // Predation mass lost this step (fed to I[3])
    float prev_total_mass;                  // For dM/dt input I[1]

    // Body kinematics & bookkeeping
    float heading_x, heading_y;             // Physical dipole heading (0,0 if undefined)
    float dipole_dist;                      // Proprioceptive Core-Propulsor (or Eye) dipole stretch (px)
    bool  has_heading;
    float com_wx, com_wy;                   // Current world COM of M_own
    float core_com_tx, core_com_ty;         // Tile-space COM of Core
    float eye_com_wx, eye_com_wy;           // World-space COM of EyeSpot (if expressed)
    bool  has_prev_com;
    float prev_com_wx, prev_com_wy;
    float last_speed;                       // Clean-window speed (px/step)
    float last_swim_fwd;                    // Fluid-relative forward swimming velocity (px/unit-time, Galilean invariant!)
    float last_aspect;                      // Hydrodynamic fineness aspect L_par / W_perp (>1 streamlined torpedo)
    float last_asym;                        // Signed lateral drag asymmetry ell_yaw in [-1, 1] (0 = bilateral symmetry)
    int   clean_steps;
    float last_mass;
    float peak_mass;
    int   starve_steps;
    int   bud_cooldown;
    int   detach_steps;                     // Steps with persistent non-core detached fragment

    // v3.1b ORG_TENTACLE tactile contact, exact Newton-3rd-law grapple & coral reef anchor
    float tent_touch;                       // [0, 1] tactile contact (fed to I[18])
    float grapple_dx, grapple_dy;           // Coherent whole-body grapple displacement (px/step)
    float anchor_damp;                      // (0, 1] coral reef holdfast current damping (1.0 = unanchored)

    // Per-organism deterministic ledger accumulators (summed on main thread in slot order!)
    double dH_org;
    double dS_org;
    double dRoundoff_org;
} CflOrg;

typedef struct {
    int N;                       // World size (power of 2: 256 or 512)
    int log2N;
    int max_orgs;                // <= CFL_MAX_ORGS
    int n_threads;               // 1..3 (bit-exact across all thread counts!)
    unsigned int seed;

    // Physics & CFL bounds
    float dt;                    // 0.25
    float s_reint;               // 0.55
    float max_disp;              // 1.5
    float max_local_mass;        // 6.0
    float mu_move;               // 0.012 kinetic work coeff
    float c_pas;                 // 0.45 passive mass drag coeff
    float kappa_sh;              // 1.5 extra inter-organism steric stiffness from non-kin Shell
    float beta_seg;              // 0.60 one-way passive inter-organ phase segregation (distinct compartments!)
    float kappa_turn;            // 3.2 rotational steering torque gain
    float max_rot_disp;          // 0.45 px pre-clamp on |dt * F_rot|
    float heading_min_dipole;    // 0.5 px minimum dipole separation for defined heading
    bool  disable_steric;        // Diagnostic toggle

    // Ecology feature toggles (independent for unit tests & factorials!)
    bool enable_food;            // Master metabolism / food update toggle
    bool enable_wisps;           // Many Faint Wisps (if false: uniform r_F_uniform)
    bool enable_biomes;          // 3 smooth physical biomes (Gyre / Shallows / Trench)
    bool enable_reef;            // Persistent biofilm / coral matrix B(x,t)
    bool enable_cascade;         // 3-tier F0->F1->Fdet cascade (if false: F0 + Fdet only)
    bool enable_predation;       // Spatial shell-attenuated two-pass contact predation
    bool enable_budding;         // Zygote budding & embryogenesis
    bool enable_pde_mitosis;     // Physical Flow-Lenia PDE fission promotion (v2.0!)
    int  pde_mitosis_mode;       // 0 = Variant A (preserve mitosed organ fields), 1 = Variant B (reset to A_0)
    bool enable_senescence;      // D33 max-age senescence to Sink S
    bool enable_mutation;        // Whole-zygote Drake/Ohno/structural mutation
    bool enable_recomb;          // Size-neutral 80/10/10 kin-matched recombination at budding

    // Food, cascade & wisp parameters
    float alpha_alloc;           // 1.40 convex gland allocation exponent
    float Km;                    // 0.25 Michaelis-Menten half-saturation
    float F_max;                 // 1.0
    float B_max;                 // 1.0
    float r_F_uniform;           // 0.005 (used when enable_wisps == false)
    float r_bg;                  // 0.0005 oligotrophic floor under wisps
    int   n_wisps;               // 16 (256^2) or 64 (512^2)
    float wisp_sigma;            // 11.0 px
    float wisp_orbit_r;          // 24.0 px (> 2.1 * sigma)
    float wisp_bloom_period;     // 1600.0 steps
    float wisp_orbit_period;     // 900.0 steps
    float wisp_amp;              // Calibrated flux-matched peak rate
    float D_F0, D_F1, D_Fdet;    // 0.015, 0.012, 0.008
    float lam_F0, lam_F1, lam_Fdet; // 0.0020, 0.0025, 0.0030
    float food_circ_radius;      // 6.0 px local uptake smoothing

    // Biomes & Reef parameters
    float u0_gyre;               // 0.18 px/step peak gyre velocity
    float lam_B_crumb;           // 0.0025 (< B_crit = 0.25)
    float lam_B_reef;            // 0.0005 (>= B_crit)
    float B_crit;                // 0.25
    float B_wall_thresh;         // 0.35
    float gamma_B_trap;          // 4.0 nutrient trapping factor
    float beta_B_cover;          // 3.5 predation cover factor
    float kappa_wall;            // 8.0 dense reef wall repulsion gain
    float c_visc_reef;           // 2.5 dense reef viscosity drag
    float kappa_sec;             // 0.045 active reef secretion rate
    float kappa_chip;            // 0.030 predator reef-tunneling rate (0 E -> H)

    // Predation & Shell parameters
    float lam_eat;               // 1.30 contact predation rate (scaled by active u_bite in [0,1])
    float pred_eff;              // 0.75 trophic efficiency (direct kill + bite capture)
    float c_bite;                // 0.012 quadratic active bite-clamping metabolic cost
    float gamma_sh;              // 5.0 spatial shell armor attenuation
    float shell_drag_mult;       // 3.0 bluff-body form drag multiplier for Shell (Turtle vs Gazelle!)
    float delta_kin;             // 0.28 kin-tag distance threshold

    // Upkeep, CTRNN & Optics
    float mu_core;               // 0.016
    float mu_prop;               // 0.022
    float mu_shell;              // 0.014
    float mu_eye;                // 0.032
    float mu_gland;              // 0.020
    float mu_ch;                 // 0.003 per extra organ channel (c >= 1) coordination upkeep
    float mu_ch_quad;            // 0.0012 gentle O(C^2) cross-channel coupling upkeep above C > 4
    float mu_H;                  // 0.008 per extra hidden neuron (H > CFL_BASE_H)
    float mu_syn;                // 0.004 per active synapse (|W| > 0.02)
    float eye_R_max;             // 28.0 px

    // Budding, Embryogenesis, Starvation & Senescence
    int   bookkeep_interval;     // 20 steps
    int   T_mat;                 // 250 steps minimum maturity age
    int   bud_cooldown_steps;    // 200 steps
    float bud_heat_tax;          // 0.10
    float bud_m_min;             // 22.0 anti-spore-spam floor
    float mitosis_min_ratio;     // 0.30 both parent & daughter >= 30% of pre-split mass (blocks micro-bud spam!)
    float mitosis_min_sep_R;     // 1.50 COM separation >= 1.5*R (blocks neck-flicker ping-pong!)
    float gamma_diff;            // 0.25 embryogenesis transfer rate
    float diff_heat_tax;         // 0.02
    int   T_diff;                // 40 steps Phase-1 polar seeding window
    float starve_frac;           // 0.40 relative to M_peak
    float peak_decay_tau;        // 4000.0 steps slow M_peak relaxation
    int   starve_hold_steps;     // 200 steps
    float tiny_death_mass;       // 12.0
    int   T_max_age;             // 12000 steps (D33 senescence -> Sink S)

    // Heredity & Mutation rates
    float r_mate;                // 48.0 px recombination search radius
    float p_recomb;              // 0.50 chance to recombine when kin mate found
    float mut_sigma;             // 0.07 log-normal/Gaussian parameter step
    float p_add_organ;           // 0.04
    float p_dup_organ;           // 0.04 (Ohno exact-invariance duplication)
    float p_drop_organ;          // 0.03
    float p_add_neuron;          // 0.04 (W_out = 0.0)
    float p_drop_neuron;         // 0.03

    // Optional HD spatial resolution scale (1.0 = standard T=64; 2.0 = true 2x HD on T=128)
    float hd_scale;

    // Optional test overrides (0 = normal)
    bool  force_ctrnn_override;
    float forced_nn_out[CFL_N_OUT];

    // v2.7 Silky Smooth HD modifiers (CFLSNAP1 v5)
    float rep_scale_mult;        // Multiplier on genome.rep_scale (1.0 = baseline; ~0.55 = Silky Smooth)
    float theta_A_mult;          // Multiplier on genome.theta_A (1.0 = baseline; ~0.90 = Silky Smooth)
    bool  smooth_steric_field;   // Optional 1-pass 3x3 Gaussian smooth on M_tilde before Sobel(M_tilde)

    // v3.0 Phase 1 physics, brain-tissue & reef upgrades (CFLSNAP1 v6)
    float k_col;               // 2.20f  coherent soft-body inter-ID collision gain
    float col_a_thresh;        // 0.13f  inner overlap core trigger (in [0.12, 0.15])
    float col_max_frac;        // 0.35f  |v_col * dt| <= 0.35 * max_disp
    float gape_floor;          // 0.72f  predator gape multiplier lower floor (in [0.70, 0.75])
    float reef_cover_cap;      // 7.0f   cap on bcov so peak reef attenuation (1 + bcov) <= 8.0x
    float mu_ganglion;         // 0.004f basal tissue upkeep for ORG_GANGLION
    float ganglion_m_target;   // 8.0f   minimum M_target floor (scaled by hs^2) for live brain gain
    float mitosis_asym_eps;    // 1.2e-3f mass-conserving zero-mean m=2 fluctuation for C=1 cleavage
    bool  enable_bleaching;    // false  optional lightweight quadrant reef bleaching shock
    int   bleach_period;       // 35000  steps between bleaching episodes
    int   bleach_dur;          // 4000   duration of each bleaching episode
    float bleach_mult;         // 5.0f   weathering multiplier inside bleached quadrant

    // v3.0 Phase 2: ORG_TOXIN chemical warfare & Aperiodic Selective Shocks (CFLSNAP1 v7)
    bool  enable_toxin;        // true   contact venom + CTRNN-gated kin-immune ink/toxin plumes
    float mu_toxin;            // 0.016f basal tissue upkeep for ORG_TOXIN
    float kappa_tox;           // 0.060f CTRNN-gated u_tox plume secretion rate (1:1 from Core -> T)
    float D_tox;               // 0.045f fast ink/toxin plume diffusion
    float lam_tox;             // 0.045f fast ink/toxin decay (100% -> Heat H)
    float lam_venom;           // 0.65f  pre-bite contact venom burn against unarmored hunters
    float lam_plume_dmg;       // 0.18f  non-kin chemical burn inside toxin plume
    float tox_max;             // 1.0f   max local toxin concentration
    bool  enable_shocks;       // true   aperiodic selective shocks (Bleach / Storm / Upwelling)
    int   shock_period;        // 32000  base epoch length (first shock in epoch >= 1)
    int   shock_dur;           // 4000   duration of each shock episode
    float storm_mult;          // 2.5f   gyre current multiplier during SHOCK_STORM
    float upwell_frac;         // 0.45f  iso-energetic F0->F1/Fdet upwelling fraction during SHOCK_UPWELL
    bool  enable_hydro_shape;  // true   3-moment shape-coupled hydrodynamics (form drag + yaw torque + weathercock)
    float kappa_yaw;           // 4.50f  hydrodynamic yaw torque from lateral drag asymmetry
    float k_form;              // 0.35f  frontal cross-section form-drag coefficient on max(0, W_perp/L_par - 0.60)

    // v3.0 Phase 3 / v3.1a: ORG_FIN anisotropic hydrofoil/keel & Toxin/Eye polish (CFLSNAP1 v8)
    bool  enable_fin;          // true   lightweight anisotropic hydrofoil/keel/steering fin organ
    float mu_fin;              // 0.0033f basal tissue upkeep for ORG_FIN

    // v3.1b: ORG_TENTACLE 1-DOF octopus deploy/retract + Newton-3rd-law grapple & reef anchor (CFLSNAP1 v9)
    bool  enable_tentacle;     // true   1-DOF deploy/retract grappling tentacle & coral holdfast
    float mu_tentacle;         // 0.0040f basal tissue upkeep for ORG_TENTACLE
    float k_grapple;           // 1.60f  Newton-3rd-law contact grapple impulse gain
    float kappa_tent_ext;      // 1.80f  1-DOF radial deploy/retract flow gain on ORG_TENTACLE tissue
} CflParams;

typedef struct {
    double E0;               // Initial total energy at t = 0
    double H;                // Cumulative heat / respiration
    double S;                // Cumulative rule sink (caps, dust, washout, D33 senescence)
    double I;                // Cumulative abiotic inflow (g_0 * dF_0)
    double reint_roundoff;   // Cumulative float32 reintegration rounding delta (diagnostic)
} CflLedger;

typedef struct {
    float *A_next[CFL_MAX_CH];
    float *A_re[CFL_MAX_CH];
    float *A_im[CFL_MAX_CH];
    float *U[CFL_MAX_CH];
    float *M_loc;
    float *M_own;
    float *M_tilde_loc;
    float *M_tilde_full;
    float *P_prop;           // K_pol * sum(A_prop)
    float *gx, *gy;
    float *gmx_loc, *gmy_loc;
    float *gmx_full, *gmy_full;
    float *frot_x, *frot_y;
    float *wall_x, *wall_y;
    float *tmp_re, *tmp_im;
    float *smooth_ac;        // 3x3 box blur for Phase-2 homeostatic organ maintenance
    float *smooth_col;       // 2-pass 3x3 Gaussian smooth of col_pre
    float *gcol_x, *gcol_y;  // Sobel gradient of smooth_col for coherent v_col
} CflScratch;

typedef struct {
    CflParams p;
    FFTSetup fft_world;
    FFTSetup fft_tile;

    // Shared world chemical & substrate fields (N x N)
    float *F0, *F1, *Fdet;
    float *F0_next, *F1_next, *Fdet_next;
    float *F0_eff, *F1_eff, *Fdet_eff;
    float *B;                // Persistent biofilm / coral matrix [0, B_max]
    float *B_wall_gx, *B_wall_gy; // Precomputed grad(max(0, B - B_wall_thresh))
    float *T, *T_next;       // Diffusing kin-immune toxin / squid-ink plume field [0, tox_max]
    float *T_k0, *T_k0_next; // Mass-weighted kin_tag[0] * T for exact kin immunity
    float *T_k1, *T_k1_next; // Mass-weighted kin_tag[1] * T for exact kin immunity

    // Static physical biome fields (N x N)
    float *w_gyre, *w_shallows, *w_trench;
    float *u_bg_x, *u_bg_y;  // Strictly divergence-free central-diff curl of Psi

    // Dynamic world scatter fields (N x N)
    float *Mw;               // Total alive biomass across all organisms
    float *Mw_sh;            // Total alive ORG_SHELL biomass
    float *Mw_nonkin_tmp;    // Scratch for optics/predation
    float *F_demand[3];      // Per-pixel summed consumption demand for F0, F1, Fdet
    float *F_scale[3];       // Per-pixel conservation scale factor in [0, 1]

    // Shared FFT kernels
    float *Kc_world_re, *Kc_world_im; // Local food uptake blur (sigma = 6 px)
    float *wtmp_re, *wtmp_im;
    float *Kpol_tile_re, *Kpol_tile_im; // Whole-body polarity Gaussian (sigma = 10 px on 64x64)

    // Wisp orbits
    int   n_wisps;
    float wisp_x0[CFL_MAX_WISPS], wisp_y0[CFL_MAX_WISPS];
    float wisp_phi[CFL_MAX_WISPS], wisp_psi[CFL_MAX_WISPS];
    bool  wisp_cradle[CFL_MAX_WISPS];

    // Organism pool
    CflOrg *orgs;
    int max_orgs;
    int next_id;
    int step_count;
    uint32_t rng;

    // Exact mass-energy ledger & telemetry counters
    CflLedger ledger;
    int total_births;
    int total_mitosis;
    int total_recomb;
    int total_deaths_starve;
    int total_deaths_tiny;
    int total_deaths_senesce;
    int total_kills;
    int slot_overflows;

    // Per-thread scratch buffers (1..3)
    int n_scratch;
    CflScratch scratch[3];
    int *debris_labels;
    int *debris_queue;
} CflWorld;

// =========================================================================
// Presets & Genome Helpers
// =========================================================================
CflParams cfl_default_params(int N, unsigned int seed);
void      cfl_apply_hd_scale(CflParams *p, float scale);
CflGenome cfl_founder_proto_cell(void);     // Default C=1, H=0 de novo founder
CflGenome cfl_founder_proto_swimmer(void);  // C=2 (Core + Propulsor), H=0 control/test founder
CflGenome cfl_founder_4organ_test(void);    // C=4 (Core + Propulsor + Shell + EyeSpot), H=0 test preset

void cfl_sort_organs(CflGenome *g);
void cfl_org_gland_efficiency(const CflOrg *org, float alpha, float out_eff[CFL_N_GLAND_RX]);
float cfl_org_basal_efficiency(const CflOrg *org, float alpha);
void cfl_ohno_duplicate_organ(CflGenome *g, int src_ch);
void cfl_add_organ(CflGenome *g, CflOrganType type, uint32_t *rng);
void cfl_drop_organ(CflGenome *g, int ch);
void cfl_add_neuron(CflGenome *g, uint32_t *rng);
void cfl_drop_neuron(CflGenome *g, int h_idx);
void cfl_recombine_genomes(const CflGenome *p1, const CflGenome *p2, CflGenome *child, uint32_t *rng);
void cfl_mutate_genome(CflGenome *g, const CflParams *p, uint32_t *rng);

// =========================================================================
// World Lifecycle & Organism Spawning
// =========================================================================
CflWorld *cfl_create(const CflParams *params);
void      cfl_destroy(CflWorld *w);
void      cfl_reset_ledger(CflWorld *w);

int  cfl_spawn_empty(CflWorld *w, const CflGenome *g, int ox, int oy, int parent_id, int generation);
int  cfl_seed_zygote(CflWorld *w, const CflGenome *g, float wx, float wy, float mass, float axis_angle);
int  cfl_seed_adult(CflWorld *w, const CflGenome *g, float wx, float wy, float angle, float total_mass);
void cfl_rebuild_org_kernels(CflWorld *w, CflOrg *org);
void cfl_recenter_org(CflWorld *w, CflOrg *org);

// =========================================================================
// Core Stepping & Conservation Audit
// =========================================================================
void   cfl_step(CflWorld *w);
void   cfl_bookkeep(CflWorld *w);
void   cfl_world_pre_tile_pass(CflWorld *w);
void   cfl_org_step_ctrnn_only(const CflWorld *w, CflOrg *org);
void   cfl_world_ecology_step(CflWorld *w);
void   cfl_world_end_step(CflWorld *w);

double cfl_org_mass(const CflOrg *org);
double cfl_org_ch_mass(const CflOrg *org, int c);
double cfl_total_biomass(const CflWorld *w);
double cfl_total_energy(const CflWorld *w);       // Current stored energy (A + F + B)
double cfl_ledger_current(const CflWorld *w);     // Stored + H + S - I
double cfl_ledger_rel_err(const CflWorld *w);     // |L(t) - E0| / (E0 + I)
int    cfl_alive_count(const CflWorld *w);

// =========================================================================
// Bit-Exact Binary Save / Load (`CFLSNAP1`) & Streaming `.alife` Recorder
// =========================================================================
typedef struct CflRecorder CflRecorder;

int          cfl_save(const CflWorld *w, const char *path);
CflWorld    *cfl_load(const char *path);
CflRecorder *cfl_rec_open(const char *alife_path, const char *json_path,
                          const char *label, int sim_N, int rec_N, int frame_stride, float dt);
int          cfl_rec_capture(CflRecorder *rec, const CflWorld *w);
CflRecorder *cfl_rec_open_closeup(const char *alife_path, const char *json_path,
                                  const char *label, int sim_N, int crop_N,
                                  int frame_stride, float dt);
int          cfl_rec_capture_closeup(CflRecorder *rec, const CflWorld *w, int *target_org_id);
CflRecorder *cfl_rec_open_quad(const char *alife_path, const char *json_path,
                               const char *label, int sim_N, int pane_crop_N,
                               int frame_stride, float dt);
int          cfl_rec_capture_quad(CflRecorder *rec, const CflWorld *w, int target_org_ids[4]);
void         cfl_rec_set_export_orgs(CflRecorder *rec, bool enable);
int          cfl_rec_close(CflRecorder *rec);
int          cfl_record_alife(CflWorld *w, const char *alife_path, const char *json_path,
                              const char *label, int n_frames, int stride);

#ifdef __cplusplus
}
#endif

#endif // CFL_CORE_H
