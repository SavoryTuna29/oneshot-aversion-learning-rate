"""v2 world: conserved energy + modular bodies + world modification, for the A/B/C/D comparison.

Conditions (same brain I/O shapes and world size in all of them -> matched compute):
  A  world_mod=False evo_body=False   fixed body plan (standard kit of parts), scalar traits evolve
  B  world_mod=True  evo_body=False   + persistent markers, food caches, walls (ecological inheritance)
  C  world_mod=False evo_body=True    body = up to M parts whose types/directions evolve (dup / de novo / delete)
  D  world_mod=True  evo_body=True

Energy pools per island: soil, plants, corpses, agents, caches, walls. All transfers exact; tripwire as in v1.
Markers are information only (no energy), but writing one costs energy (-> soil).
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
import torch.nn.functional as Fnn

from sim import default_islands, ConservationError

# ---------------------------------------------------------------- body parts
(P_EMPTY, P_EYE_PLANT, P_EYE_MEAT, P_EYE_AGENT, P_EYE_SIGNAL, P_EYE_STRUCT,
 P_MOUTH, P_JAW, P_SPIKE, P_ARMOR, P_FIN, P_FAT, P_EYE_QUAL) = range(13)
NPT = 13
NPT_DENOVO = 12  # de novo parts are drawn from types 1..11 (eye_qual only appears via newsense)
PART_NAMES = ["empty", "eye_plant", "eye_meat", "eye_agent", "eye_signal", "eye_struct",
              "mouth", "jaw", "spike", "armor", "fin", "fat", "eye_qual"]
M = 20  # part slots
KIT = ([(P_EYE_PLANT, d) for d in range(4)] + [(P_EYE_AGENT, d) for d in range(4)] +
       [(P_EYE_MEAT, d) for d in range(4)] + [(P_EYE_SIGNAL, 0), (P_EYE_SIGNAL, 2), (P_MOUTH, 0), (P_JAW, 0)])
DIRS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]  # stay, +x, -x, +y, -y ; sensor dir k uses DIRS[k+1]
N_OWN = 12
NI = N_OWN + 2 * M  # 52
NH = 16
NX = NI + NH
NO = 13  # 0-4 move, 5 eat, 6 attack, 7 repro, 8 modulator, 9 mark0, 10 mark1, 11 deposit, 12 build
T_LOGSIZE, T_SPEED, T_DIET, T_FRAC, T_LOGETA, T_NH = range(6)
NT = 6
T_LO = [math.log(0.3), 0.1, 0.0, 0.1, math.log(1e-4), 2.0]
T_HI = [math.log(3.0), 1.0, 1.0, 0.7, math.log(0.3), 16.0]
TRACE = 128
METRIC_VERSION = 2  # v2: metrics use their own RNG (g3); trace_info replaces zlib trace_struct
# body-ladder part groups -> fixed slots (slot, type, dir)
LADDER_GROUPS = {
    1: [(0, P_MOUTH, 0)],
    2: [(1 + k, P_EYE_PLANT, k) for k in range(4)],
    3: [(5, P_JAW, 0), (6, P_SPIKE, 0)],
    4: [(7 + k, P_EYE_AGENT, k) for k in range(4)] + [(11 + k, P_EYE_MEAT, k) for k in range(4)] + [(15, P_ARMOR, 0)],
    5: [(16, P_FIN, 0), (17, P_FAT, 0), (18, P_EYE_SIGNAL, 0), (19, P_EYE_SIGNAL, 2)],
}
RARE_N = 300  # subsample size for rarefied MODES


def _neuron_coords(nx=None):
    """Fixed 2-D layout used for the wiring-length cost: inputs x=0, hidden x=1, outputs x=2, spread on y in [0,1]."""
    nx = NX if nx is None else nx
    yi = torch.linspace(0, 1, nx)
    yh = torch.linspace(0, 1, NH)
    yo = torch.linspace(0, 1, NO)
    d1 = torch.sqrt(1 + (yi[:, None] - yh[None, :]) ** 2)
    d2 = torch.sqrt(1 + (yh[:, None] - yo[None, :]) ** 2)
    return d1, d2


@dataclass
class Config2:
    W: int = 64
    H: int = 64
    islands: list = field(default_factory=default_islands)
    energy_per_cell: float = 1.5
    plant_cap: float = 1.0
    growth_mult: float = 0.25
    soil_halfsat: float = 0.5
    soil_max_draw: float = 0.5
    corpse_decay: float = 0.02
    init_agents: int = 300
    max_agents: int = 60000
    # conditions
    world_mod: bool = False
    evo_body: bool = False
    innov_mode: str = "both"  # dup | denovo | both
    p_innov: float = 0.03     # per birth: prob of adding a part (dup or de novo)
    p_delete: float = 0.02    # per birth: prob of deleting a part
    p_rotate: float = 0.02    # per part per birth: prob a sensor's direction rotates
    # costs
    metab_base: float = 0.008
    part_cost: float = 0.0003   # * size per non-empty part
    sense_cost: float = 0.0003  # * range per sensor part
    move_cost: float = 0.008
    attack_cost: float = 0.01
    brain_cost: float = 0.0     # per active hidden neuron per step (idea 2)
    flop_cost: float = 0.0      # compute costs energy (user 11-27): energy per brain FLOP-unit per step (_brain_flops)
    log_flops: bool = False     # log FLOPs / brain energy per island even when flop_cost = 0 (competence per compute)
    wire_cost: float = 0.0      # * sum |w|*length of inherited weights per step (idea 4)
    mark_cost: float = 0.002
    bite: float = 0.25
    stomach: float = 4.0
    eff_lo: float = 0.1
    eff_hi: float = 0.85
    kill_feed: float = 0.5
    attack_steep: float = 4.0
    attack_bias: float = -1.0
    part_attack: float = 0.4  # per spike / armor, in log-size units
    repro_fixed_cost: float = 0.05
    child_min_body_mult: float = 1.5
    # world modification (B/D)
    marker_decay: float = 0.01
    deposit_amt: float = 0.2
    build_amt: float = 0.1
    cache_eff: float = 0.8
    cache_decay: float = 0.002
    wall_decay: float = 0.002
    wall_block: float = 0.5
    # brains
    plastic: bool = True
    neuromod: bool = False
    w_clip: float = 3.0
    mut_w: float = 0.05
    mut_hebb: float = 0.01
    mut_traits: list = field(default_factory=lambda: [0.05, 0.03, 0.04, 0.03, 0.1, 0.3])
    mut_range: float = 0.2
    # migration / bookkeeping
    mig_interval: int = 150
    mig_per_island: int = 1
    check_every: int = 50
    cons_tol: float = 1e-8
    adult_age: int = 20
    persist_logs: int = 5  # MODES persistence filter, in log windows
    seed: int = 0
    # ---- v2.1 (all default off -> identical to v2.0)
    mod_protect: bool = False  # caches/walls usable only by the builder's kin tag (Genesis "protected" niche construction)
    p_tag_mut: float = 0.005   # per birth: kin tag switches to a fresh one
    juv_grace: int = 0         # steps of grace for newborns with a *changed* body plan: no part/sensor upkeep, cannot be killed
    dup_neutral: bool = False  # duplication halves the wiring of original and copy (dosage balance)
    plast_cost: float = 0.0    # energy per unit of |plastic weight change| (write cost, separate from inference)
    neutral_shadow: bool = False  # Bedau-Packard: child genome comes from a random island-mate, not the parent
    mig_mode: str = "random"      # random | novel (migrant drawn from behaviour bins the receiving island lacks)
    stephens: bool = False        # 2 plant types (patchy map); sign of plant sensor readings shows the type
    st_T: int = 200               # epoch length; at each epoch start, which type is nutritious is re-drawn (coin)
    st_r: float = 1.0             # reliability: P(cell quality follows its type this epoch); else per-cell coin
    st_tox: float = 0.1           # eating a bad plant: agent loses st_tox * intake (-> soil); plant matter -> soil
    st_mode: str = "temporal"     # temporal (v1: global good type per epoch) | spatial (good type per block)
    st_block: int = 12            # spatial mode: block size in cells
    st_disperse: bool = False     # newborns placed uniformly at random on their island (dispersal >> block)
    st_mask: bool = False         # density-masked cue: salt-and-pepper types; near plant reading = type sign only,
                                  # far reading = unsigned (type-mixed) food density
    mut_loci_frac: float = 1.0    # fraction of weight/Hebbian loci mutated per birth (1.0 = all, v2 default)
    mut_loci_scale: float = 5.0   # step multiplier for the mutated loci when mut_loci_frac < 1
    fog: bool = False             # W1 (ethologist/game designer): far food/corpse/cache readings off
    st_delay: bool = False        # R2: bad plants taste like good ones; toxin (st_tox*take) hits after U[st_delay_lo, st_delay_hi] steps (Exp J: 5-10)
    eat_here: bool = False        # E-25: eat at the CURRENT (sensed) cell, then move (cue and bite refer to one cell)
    io_lastbite: bool = False     # +1 input: visible type sign (+1/-1) of the plant bitten last step, 0 if none
    juv_period: int = 0           # Exp J: age < J is juvenile (0 = off)
    juv_prov: float = 0.0         # Exp J: extra energy (x child size) the parent transfers at birth (conserved)
    juv_eps: float = 0.3          # Exp J: juvenile exploration: P(move replaced by a random direction)
    juv_start: int = 0            # Exp J amendment 2: juvenile period (and provisioning) active only from step t >= this
    # ---- Exp R (designs/expR.md draft 2; all OFF by default, flags-off bit-identical)
    eta_hi: float = math.log(0.3)  # upper clamp of log eta (T_HI default); R uses log 3 (M C4)
    marker: bool = False          # neutral marker gene mk (n, 1): an unexpressed copy of log eta (same sd and clamps)
    mut_mask: list = field(default_factory=list)  # [[key, [index...], sd], ...]: ONLY these loci mutate (others exact)
    st_global_good: int = -1      # >= 0: that plant type is good in every block, every epoch (asymmetric static map)
    eta_cost: float = 0.0         # plasticity cost: extra metabolism per step = eta_cost * eta
    st_disperse_block: bool = False  # gene-vs-culture (11-28): newborns placed uniformly within the PARENT'S st_block x
                                     # st_block block (block-scale philopatry; avoids the no-dispersal crowding collapse)
    exp_cue: bool = False         # Swanson encounter-rate test (lead 11-28): an explicit exposure-frequency cue. rwe (n, 2)
                                  # = decaying counts of plant encounters by type (cue +, cue -) at the agent's cell;
                                  # eat output += wf * cue_now * (e+ - e-) / (e+ + e- + 1), wf = hebb2[2,3,5] (evolvable,
                                  # no plasticity cost: the "cheap" channel)
    exp_decay: float = 0.02       # per-think decay of the encounter counts (~50-think memory)
    exp_shuffle: bool = False     # control: the counted encounter's type is a fair coin (own generator; world RNG unchanged)
    rw_f0_typed: bool = False     # culture 10-world (lead): TYPE-SPECIFIC genetic familiarity prior, newborn rwf =
                                  # [max(0, hebb2[2,0,5]), max(0, hebb2[2,2,5])] for (cue +, cue -); needs rw_f0_gene
    rw_f_cult: str = ""           # gene-vs-culture (lead 11-28): newborn safe-exposure counts rwf. "fixed": copied from
                                  # the parent (cultural); "gene": c * parent + (1 - c) * f0 with c = clamp(hebb2[2,1,5],
                                  # 0, 1) an evolvable culture locus (f0 = max(0, hebb2[2,0,5]) if rw_f0_gene else 0)
    exp_mode: str = "self"        # r11 Swanson 10-world (with exp_cue): what feeds the counts rwe. "self" = plant presence
                                  # at the agent's own cell (the pilot cue); "census" = standing biomass fraction (plant /
                                  # cap) by type averaged over the (2R+1)^2 window around the agent, regardless of visits;
                                  # "shadow" = plant presence at a uniformly random cell of that window (off-policy
                                  # exposure, own generator)
    exp_radius: int = 3           #   R for census / shadow (7x7 window; torus)
    st_abund_match: bool = False  # r11 abundance-matched world: per (island, st_block block) the regrowth of each plant type
                                  # is scaled by clamp(B_other / B_type, 0.25, 4), B = standing biomass / cap of that type in
                                  # the block, so standing abundance is held ~equal and carries no quality information
    rw_os_noH: bool = False       # r12: the os_li one-shot update is NOT scaled by the evolvable gain H (uses the founders'
                                  # value 1.0); the cue update keeps H
    rw_os_split: bool = False     # r12: the os_li one-shot update learns at eta * exp(hebb2[2,6,5]) (own evolvable log-ratio
                                  # locus, founders 0) instead of eta; cost unchanged (eta*|H|)
    rw_eta_split: bool = False    # r11: the rw baseline (rwa0) learns at eta * exp(hebb2[2,4,5]) (evolvable log-ratio
                                  # locus, founders 0); the cue weight keeps eta * H. Cost unchanged (eta*|H|)
    st_tox_growth: float = 1.0    # r11 scan test: regrowth multiplier on cells whose plant type is TOXIC in their block this
                                  # epoch (> 1: the toxic type is MORE abundant by design). 1 = off
    exp_hist: int = 20            # r11 scan test (exp_mode "split2"): an encounter is a REPEAT if the agent's cell is among
                                  # its last exp_hist cells (returning or staying), else NEW (entering an unvisited cell);
                                  # separate counts and separate evolvable weights: new wfN = hebb2[2,3,5], repeat
                                  # wfR = hebb2[2,5,5]
    rw_shuffle_p: float = 0.0     # r11 noise dose-response: each agent's illness signal is replaced by a random other
                                  # agent's with prob p (own generators; 0 = off, identical to the unshuffled run)
    st_disperse_p: float = 0.0    # r11 dispersal gradient: with st_disperse_block, each newborn instead disperses
                                  # island-wide with prob p (own generator; 0 = off)
    rw_f_donor: str = ""          # r11 culture controls (with rw_f_cult): whose counts the newborn inherits. "" = parent;
                                  # "local" = a random other agent in the parent's block (oblique); "other" = a random
                                  # agent in a DIFFERENT block of the same island (information-shuffled donor)
    rw_li_flat: bool = False      # S-30 follow-up: os_li one-shot with novelty fixed at 1 (no safe-exposure dependence)
    eta_cost_h: bool = False      # r9 step 4c (cost evasion fix): charge eta_cost * eta * |H| (H = hebb2[0,0,5], the
                                  # rw learning gain), i.e. on the EFFECTIVE rate; equal to the eta cost at H = 1
    eta_cost_k: str = ""          # paper-1 red team C1 (costed one-shot): with eta_cost_h, multiply the cost by
                                  #   "k1": (1 + K)  (K = the agent's one-shot gain, rw_k_gene) - the os step's ceiling
                                  #   "knov": (1 + K * nov), nov = mean over the 2 cue types of 1/(1 + safe exposures)
                                  #   (the os_li novelty factor now) - the realised one-shot multiplier
    st_cost_now: bool = False     # paper-1 red team C2: with st_delay, the toxin's ENERGY cost is paid at the bite (as
                                  #   the immediate-toxin branch, clamped at E), while only the illness SIGNAL (illnow,
                                  #   the learner's input) arrives after U[st_delay_lo, st_delay_hi]. Removes the
                                  #   deferred-debt confound (debt escape by death / birth) from the delay axis
    # Exp SL (designs/expSL_social_learning.md, 11-30): within-lifetime social learning channels on the global rw learner.
    # Gains are evolvable loci, clamped to [0, 2]: g_AC = hebb2[2,7,5], g_OBS- = hebb2[2,8,5], g_OBS+ = hebb2[2,9,5].
    # A gain of 0 is bit-identical to the channel being off (unit test). Neighbourhood: Chebyshev radius sl_radius on the
    # torus, same island, the agent itself excluded.
    sl_ac: bool = False           # AC action copying: eat output += g_AC * cue_now * s, where s is the agent's EMA
                                  #   (time constant sl_ac_tau steps) of the mean cue sign of neighbours' bites
    sl_ac_tau: float = 20.0
    sl_obs: str = ""              # OBS outcome observation: "m" = OBS- (neighbour onset: y=1, x = its window mean cue),
                                  #   "p" = OBS+ (a neighbour's bite leaves its window safe: y=0, x = that bite's cue),
                                  #   "mp" = both. Extra RW step on the pooled observation, as the own update, scaled
                                  #   by the gain: dw = -rw_gain H eta g e_o x_o with e_o = y_o - (a0 + a1 x_o)
    sl_gate: bool = False         # MIX-gate: AC and OBS gains x own novelty, the mean over cues of 1/(1 + rwf)
    sl_ctrl: str = ""             # "shuf": events / bites taken from a random OTHER st_block block, a fresh offset each
                                  #   step (same rate, no local information); "noinfo": each received cue sign is
                                  #   randomised (same rate and magnitude, cue-outcome link destroyed)
    sl_radius: int = 2
    st_balanced: bool = False     # E-22: exactly half the blocks good-for-each-type per island (needs even block count),
                                  # drawn from a well-mixed hash seed (E-19), not from g2
    pv_sparse_mut: bool = False   # C13: mutate only the nonzero entries of arm d's projection Pv
    st_delay_lo: int = 10         # toxin onset delay range (steps), inclusive; must be <= 20 (21-slot buffer)
    st_delay_hi: int = 20
    io_illness: bool = False      # +1 input: tanh(10 * toxin onset this step) (interoception)
    io_pred: bool = False         # +2 inputs: arm (b) outcome prediction for my last action (r, pain)
    valence_k: int = 32           # arm (d): Kenyon-like expansion units
    valence_wta: int = 3          # arm (d): k-winners-take-all
    io_illness_bin: bool = False  # Exp T: illness input = 1[onset > 0] instead of tanh(10 x onset)
    rpe_decay: float = 0.0        # F: rpe plastic weights relax toward the innate weights, w <- w_i + (w - w_i)(1 - phi)
    prepared: bool = False        # P: evolvable per-input eligibility gain gene pg (n, NX) in [0, 3], init 1
    prepared_mode: str = "gain"   # P: "gain" (X * pg before the trace) | "lambda" (per-input trace decay lam^(1/pg))
    sex: bool = False             # S: block crossover with a random island-mate (traits per trait; hidden units whole)
    val_decay: float = 0.0        # arm (d): V <- V (1 - phi) per step (aversion decay / extinction); 0 = off
    val_hunger_g: float = 0.0    # arm (d): learned valence bias x (1 - g * hunger); 0 = off (lead 11-26 idea 14:20)
    val_baseline: float = 0.0     # valence rescue: delta = -(ill - b), b <- b + a (ill - b) per step (a = this; 0 = off)
    val_elig: str = "all"         # valence rescue: "all" (EV = lam EV + kc x act) | "food": eat-column trace = KC code of
                                  # the food just bitten (replaced at each bite, x lam between bites); moves get no credit
    pv_mut_sd: float = 0.05       # sd of the Pv inheritance noise (valence projection); 0 = exact inheritance
    io_taste: bool = False        # +1 input: tanh(10 * food reward of the previous step) (schema v3)
    io_efference: bool = False    # +5 inputs: last move one-hot (4 dirs) + last eat flag (schema v3)
    rpe_signal: str = "food"      # food: delta = food reward - baseline (v2) | illness: delta = -toxin onset (no taste)
    rpe_pos_gain: float = 0.0     # rpe_signal "illness_bin_food": weight on food assimilated (S4a check b)
    rpe_trace: str = "step"       # step: trace += pre.post every step (v2) | eat: only on steps where the agent eats
    rpe_lambda: float = 0.9       # rpe_v2 eligibility-trace decay
    rw_gain: float = 8.0          # rpe_trace "rw" (r9 positive control): w2[0,5] = w2i[0,5] - rw_gain * H * a1, a1 = cue coef
    rw_lo: int = 5                # "rw": delay-matched window = buffer indices. Index 0 at think entry = the previous
    oracle_tag: int = -1          # r9 comparator: agents with this tag eat iff their cell's type is the block's good type
                                  #   this epoch (block-level oracle; cell reliability noise unknown to it). -1 = off
    refuse_tag: int = -1          # r9 comparator: agents with this tag refuse each eat decision with prob refuse_p
    refuse_p: float = 0.0         #   (own RNG stream, so the world stream is unchanged)
    rw_shuffle: bool = False      # "rw" control: the illness signal is permuted across agents each step (base rate kept,
                                  #   information about the agent's own bites destroyed)
    rw_novel_k: float = 0.0       # "rw" one-shot arm: on an illness, extra gain K * novelty of the window's cue type(s)
    rw_novel_f: float = 20.0      #   novelty of type c = exp(-bites of c so far / F) (per agent, per cue sign)
    rw_two: bool = False          # r9 rw2c: two-value RW with cue competition (neuro r9): features = share of window bites
                                  #   of cue + / cue -, plus a context term a0; one shared error; decision = w2[0,5] contrast
                                  #   (v+ - v-) plus a plastic eat bias -(v+ + v-)/2 (per-agent state, not the genome b2)
    rw_k_gene: bool = False       # J2 LIVE: os_li one-shot gain K per agent = max(0, hebb2[:, 1, 0, 5]) (replaces rw_novel_k)
    rw_f0_gene: bool = False      # J2 LIVE: newborn familiarity (both cue types) = max(0, hebb2[:, 2, 0, 5]) (inherited prior)
    rw_local: int = 0             # r9 step 3b: LOCAL rw: the cue value a1 is a per-agent table keyed by the tile (rw_local
                                  #   cells square) where each bite happened; the decision uses the current tile's entry
    rw_local_shuffle: bool = False  # 3b control: keys drawn at random each step (table capacity kept, location info destroyed)
    rw_assoc: str = ""            # r9 step 3: per-cue-type associability on the rw step (replaces the one-shot term):
                                  #   "ph" Pearce-Hall: alpha_c = a0 * p_c, p_c <- (1-g) p_c + g |e| when type c is in the
                                  #   window | "idbd": alpha_c = exp(beta_c), Sutton 1992 meta-step g | "fixa": alpha_c = a0
    rw_assoc_a0: float = 1.0     # "yd" (Yu & Dayan 2005): alpha = a0 * (1 - mixedness) * (1 + max(0, |e| - ebar) / (ebar + 0.05))
                                  #   mixedness = 1 - |share(+) - share(-)| of the window bites (EXPECTED uncertainty, down);
                                  #   ebar = running mean |e| (rate g): a surprise above it (UNEXPECTED, e.g. after a flip) up
    rw_assoc_g: float = 0.1
    rw_li_decay: float = 0.0     # r9 step 2 (BUGS F-2): os_li familiarity decays by this fraction per step
    rw_li_reset: bool = False     # r9 step 2: os_li familiarity is zeroed at every epoch flip (t % st_T == 0)
    rw_li_strict: bool = False    # r9 step 2: a bite is safe if no onset in ITS OWN delay span (5..10 after it), not any
                                  #   illness in the 11 steps (cuts the 58% under-count of safe bites)
    rw_novel_mode: str = "bites"  # "bites": the os arm above | "li": latent inhibition (os_li): the one-shot extra step
                                  #   is split per cue type in the window, each scaled by 1/(1 + its SAFE exposures)
    rw_hi: int = 10               #   step's bite; a bite at step s has its onset seen by think s+1+dly -> index dly (5..10)
    rpe_tau: float = 20.0         # rpe_v2 reward-baseline time constant (steps)
    rpe_surprise: float = 0.0     # rpe_v2 surprise gain kappa: eta * (1 + kappa * running |delta|)
    rezero_units: bool = False    # S-4 fix: a hidden unit that becomes active at birth gets zeroed in/out weights
    neuromod_reward: bool = False  # three-factor plasticity: Hebbian update scaled by signed energy change (reward)
    newsense_at: int = -1         # step at which every agent gains an eye_qual part (-1 = never)
    newsense_slot: int = 16       # slot that receives it (empty in the standard kit)
    newchan_init: str = "zero"    # zero | coopt (0.25 x plant-eye wiring, same dir) | learn (zero weights, plastic)
    ablate: str = "none"          # none | reset_h (no memory) | freeze (no plasticity) | senseless (inputs cut; reflex)
    n_worlds: int = 1             # independent replicate worlds batched in this process (islands replicated)
    worlds_expanded: bool = False  # internal: islands list already replicated (set at init, survives resume)
    ladder_groups: list = field(default_factory=list)  # [] = off (standard kit); else active part groups (1-5)
    apex: int = 0                 # 0 none | 1 FAIR | 2 CHEAT | 3 ROTATING | 4 DIRECTOR
    apex_start: int = 0           # step at which designed predators are introduced (resume a plateaued run with this)
    apex_n: int = 20              # designed predators injected per island (energy taken from soil, conserved)
    apex_evolve: bool = False     # False: offspring are exact clones (fixed script); True: seeded invader (mutates)
    apex_cost_mult: float = 0.5   # CHEAT: designed agents pay this fraction of all costs (efficiency, not energy)
    apex_rotate: int = 3000       # ROTATING: swap design every this many steps
    apex_band: list = field(default_factory=lambda: [0.002, 0.006])  # DIRECTOR: target per-step prey mortality from apex
    leak: str = "none"            # none | homo (one evolved time constant) | hetero (per-neuron time constants)
                                  # | ltc (liquid / CfC-style: per-neuron gate alpha = sigmoid(tau + ltc_gain*|drive|))
    ltc_gain: float = 2.0         # leak=ltc: how strongly the current drive speeds integration (stronger input -> faster)
    leak_cost: float = 0.0        # energy per step per unit of (1 - alpha) summed over active neurons (memory costs)
    plast_rule: str = "hebb"      # hebb (evolved ABCD on W1/W2) | delta (fast weights F, delta rule, predicts input drive)
    stoich: bool = False          # second conserved element N (structure); plants N-poor, bodies need fixed N:C
    n_per_cell: float = 0.06      # total N per cell
    q_plant: float = 0.02         # plant N:C
    q_body: float = 0.1           # body N per unit size, required to build a child; N cap = 4x
    n_turnover: float = 0.0005    # fraction of agent N lost to soil per step
    p_ctl_clade: float = 0.015  # control clades: tag this fraction of ordinary births (for clade metaproductivity)


class World2:
    def __init__(self, cfg: Config2, device="cpu"):
        self.cfg = cfg
        self.dev = torch.device(device)
        self._init_perf()
        self.g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        self.g2 = torch.Generator(device=self.dev).manual_seed(cfg.seed + 1000)  # bookkeeping RNG (keeps v2.0 stream)
        self.g3 = torch.Generator(device=self.dev).manual_seed(cfg.seed + 2000)  # metrics-only RNG (never touches dynamics)
        if cfg.n_worlds > 1 and not cfg.worlds_expanded:
            cfg.islands = [dict(isl) for _ in range(cfg.n_worlds) for isl in cfg.islands]
            cfg.worlds_expanded = True
        I, W, H = len(cfg.islands), cfg.W, cfg.H
        self.Iw = I // max(1, cfg.n_worlds)  # islands per world
        self.I, self.W, self.H, self.C = I, W, H, I * W * H
        self.t = 0
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.cap = torch.full((I, W, H), cfg.plant_cap, **f64)
        gcpu = torch.Generator().manual_seed(cfg.seed + 7)
        for i, isl in enumerate(cfg.islands):
            if isl.get("patchy", 0) > 0:
                z = torch.randn(W, H, generator=gcpu, dtype=torch.float64)
                for _ in range(6):
                    z = sum(torch.roll(z, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
                z = (z - z.mean()) / z.std()
                self.cap[i] = (cfg.plant_cap * 2 * torch.sigmoid(4 * isl["patchy"] * z)).to(self.dev)
        self.growth = torch.tensor([isl["growth"] for isl in cfg.islands], **f64)
        totals = torch.tensor([W * H * cfg.energy_per_cell * isl.get("energy_mult", 1.0) for isl in cfg.islands], **f64)
        self.plant = 0.3 * self.cap.clone()
        self.corpse = torch.zeros((I, W, H), **f64)
        self.cache = torch.zeros((I, W, H), **f64)
        self.wall = torch.zeros((I, W, H), **f64)
        self.cache_tag = torch.full((I, W, H), -1, dtype=torch.long, device=self.dev)
        self.wall_tag = torch.full((I, W, H), -1, dtype=torch.long, device=self.dev)
        self.clades = {}  # clade id -> [kind, t0, size_at_2000, max_size, last_seen]
        self.marker = torch.zeros((2, I, W, H), device=self.dev)
        self.n_extra = (int(cfg.io_taste) + 5 * int(cfg.io_efference) + int(cfg.io_illness)
                        + int(cfg.io_lastbite) + 2 * int(cfg.io_pred))  # zero-init grown input channels
        self.NI = NI + self.n_extra
        self.NX = self.NI + NH
        d1, d2 = _neuron_coords(self.NX)
        self.D1, self.D2 = d1.to(self.dev), d2.to(self.dev)
        self.A = self._random_agents(cfg.init_agents * I)
        self.next_id = int(self.A["E"].shape[0])
        for i_, isl_ in enumerate(cfg.islands):
            m_ = self.A["isl"] == i_
            if isl_.get("no_plant_eyes"):  # N3 reduced-eye control: directional plant eyes removed (inherited)
                self.A["ptype"][m_] = torch.where(self.A["ptype"][m_] == P_EYE_PLANT,
                                                  torch.zeros_like(self.A["ptype"][m_]), self.A["ptype"][m_])
            if isl_.get("hand"):
                self._hand_genome(m_, isl_["hand"])
        if any("abl" in i_ for i_ in cfg.islands):  # per-island initial ablation (e.g. frozen-plasticity arms)
            ab = torch.tensor([int(i_.get("abl", 0)) for i_ in cfg.islands], device=self.dev)
            self.A["abl"] = ab[self.A["isl"]]
        agentE = torch.zeros(I, **f64).index_add_(0, self.A["isl"], self.A["E"])
        self.soil = totals - self.plant.sum((1, 2)) - agentE
        assert (self.soil > 0).all()
        self.ledger = totals.clone()
        self.plantN = self.plant * cfg.q_plant
        self.corpseN = torch.zeros_like(self.corpse)
        if cfg.stoich:
            sz = self.A["traits"][:, T_LOGSIZE].exp().double()
            self.A["N"] = 1.5 * cfg.q_body * sz
        totN = torch.tensor([W * H * cfg.n_per_cell * isl.get("energy_mult", 1.0) for isl in cfg.islands], **f64)
        agentN = torch.zeros(I, **f64).index_add_(0, self.A["isl"], self.A["N"])
        self.soilN = totN - self.plantN.sum((1, 2)) - agentN
        assert (self.soilN > 0).all(), "n_per_cell too small"
        self.ledgerN = totN.clone()
        self.last_cons_err = 0.0
        self.modes = [dict(core=dict(streak={}, ever=set(), prev=set()), full=dict(streak={}, ever=set(), prev=set()))
                      for _ in range(I)]
        if cfg.stephens:
            gst = torch.Generator().manual_seed(cfg.seed + 77)
            z = torch.randn(I, W, H, generator=gst, dtype=torch.float64)
            for _ in range(0 if cfg.st_mask else 4):
                z = sum(torch.roll(z, (a, b), (1, 2)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
            self.ptype_map = (z > 0).long().to(self.dev)  # plant type per cell (0/1), fixed
            first = {}  # islands sharing a map_key share the type map (exact mirror/counterbalance pairs)
            for i_, isl_ in enumerate(cfg.islands):
                mk = isl_.get("map_key")
                if mk is None:
                    continue
                if mk in first:
                    self.ptype_map[i_] = self.ptype_map[first[mk]]
                else:
                    first[mk] = i_
            mir = torch.tensor([bool(i_.get("mirror", False)) for i_ in cfg.islands], device=self.dev).view(-1, 1, 1)
            if bool(mir.any()):  # counterbalancing: swap plant-type labels on mirrored islands
                self.ptype_map = torch.where(mir, 1 - self.ptype_map, self.ptype_map)
            self.stT = torch.tensor([int(i_.get("st_T", cfg.st_T)) for i_ in cfg.islands], device=self.dev)
            self.str_ = torch.tensor([float(i_.get("st_r", cfg.st_r)) for i_ in cfg.islands], device=self.dev)
            self.stTox = torch.tensor([float(i_.get("st_tox_i", cfg.st_tox)) for i_ in cfg.islands], dtype=torch.float64,
                                      device=self.dev)
            self.st_good = torch.zeros((I, W, H) if cfg.st_mode == "spatial" else (I, 1, 1), dtype=torch.long, device=self.dev)
            self.quality = torch.zeros(I, W, H, dtype=torch.bool, device=self.dev)
            self._st_new_epoch()
        self.nmr = torch.tensor([bool(i_.get("neuromod_reward", cfg.neuromod_reward)) for i_ in cfg.islands],
                                device=self.dev)
        self.cur_groups = ()
        if cfg.ladder_groups:
            self._apply_ladder(fresh=True)
        self.reset_window()

    # ---------------------------------------------------------------- perf plumbing (P2, branch perf)
    # Agent storage: self.A stays a dict of *compact* tensors (rows 0..n-1, survivors in order, then newborns),
    # exactly as before, but every A[k] is a view into a capacity-sized buffer that is reused across steps.
    # Compaction gathers into the same buffers (no per-step reallocation, so no allocator fragmentation), and
    # needs one host sync. NOTE: tensors in w.A are overwritten in place by the next step(): clone() any tensor
    # you want to keep across a step.
    _SCR_BYTES = 32 * 2 ** 20  # chunk scratch for order-preserving in-place compaction
    _MIN_CAP = 1024
    _GROW = 1.25
    _HEBB_CHUNK = 4096  # agent rows per Hebbian-update chunk (scratch = 2 x 4096 x NX x NH fp32 = 36 MB)

    def _init_perf(self):
        d = self.dev
        self._dirs = torch.tensor(DIRS, device=d)
        self._DX = torch.tensor([1, -1, 0, 0], device=d)
        self._DY = torch.tensor([0, 0, 1, -1], device=d)
        thi = list(T_HI)
        thi[T_LOGETA] = float(self.cfg.eta_hi)
        self._tlo, self._thi = torch.tensor(T_LO, device=d), torch.tensor(thi, device=d)
        self._mut_tr = (None, None)  # (tuple(cfg.mut_traits), device tensor)
        self._flops = None  # brain FLOP-units of the last _think (compute cost / logging)
        self._season = (None, None, None)  # (key, season_T tensor, amp tensor)
        self._cap = 0
        self._buf = {}   # key -> capacity buffer (cap, *tail)
        self._scr = {}   # name -> capacity scratch buffer
        self._cscr = None  # uint8 chunk scratch for in-place compaction
        self._abl_cache = None  # (abl tensor object, its _version, tuple of present codes 0..7)
        self._nmr_cache = None  # (nmr tensor object, _version, bool any)

    def _const_mut_traits(self):
        key = tuple(float(v) for v in self.cfg.mut_traits)
        if self._mut_tr[0] != key:
            self._mut_tr = (key, torch.tensor(self.cfg.mut_traits, device=self.dev))
        return self._mut_tr[1]

    def _abl_present(self):
        """Set of ablation codes present in A["abl"]. Cached from the last compaction (no host sync) while the
        abl tensor is unchanged (same object, same in-place version counter); otherwise one sync."""
        abl = self.A["abl"]
        c = self._abl_cache
        if c is not None and c[0] is abl and c[1] == abl._version:
            return c[2]
        if abl.numel() == 0:
            pres = ()
        else:
            cnt = torch.zeros(8, dtype=torch.long, device=abl.device).index_add_(0, abl.clamp(0, 7), torch.ones_like(abl))
            pres = tuple(i for i, v in enumerate(cnt.tolist()) if v > 0)
        self._abl_cache = (abl, abl._version, pres)
        return pres

    def _nmr_any(self):
        c = self._nmr_cache
        if c is None or c[0] is not self.nmr or c[1] != self.nmr._version:
            self._nmr_cache = c = (self.nmr, self.nmr._version, bool(self.nmr.any()))
        return c[2]

    def _scratch(self, name, tail, n, dtype=torch.float32, rows=None):
        """View [:n] of a reusable scratch buffer (capacity rows, or `rows`); contents are garbage."""
        rows = max(self._cap if rows is None else rows, n)
        b = self._scr.get(name)
        if b is None or b.shape[0] < rows or tuple(b.shape[1:]) != tuple(tail) or b.dtype != dtype:
            b = torch.empty((rows,) + tuple(tail), dtype=dtype, device=self.dev)
            self._scr[name] = b
        return b[:n]

    def _set_cap(self, need):
        """Capacity with hysteresis: grow to 1.25x the need when exceeded, shrink when the population is < 1/3 of
        it (a reallocation costs one full copy of the population, so it must stay rare)."""
        cap = self._cap
        if need > cap or (cap > 4 * self._MIN_CAP and need < cap // 3):
            cap = max(self._MIN_CAP, (int(need * self._GROW) + 255) // 256 * 256)
            self._cap = cap
            self._buf = {}
            self._scr = {}

    def _compact_inplace(self, buf, keep_idx, nk):
        """buf[:nk] = buf[keep_idx] for ascending keep_idx (keep_idx[j] >= j), chunked through a scratch so that
        no chunk overwrites rows a later chunk still reads."""
        row = buf[0].numel() if buf.shape[0] else 0
        if row == 0 or nk == 0:
            return
        rb = row * buf.element_size()
        if self._cscr is None:
            self._cscr = torch.empty(self._SCR_BYTES, dtype=torch.uint8, device=self.dev)
        per = max(1, self._SCR_BYTES // rb)
        if per == 1 and rb > self._SCR_BYTES:
            self._cscr = torch.empty(rb, dtype=torch.uint8, device=self.dev)
        tail = tuple(buf.shape[1:])
        for s in range(0, nk, per):
            e = min(nk, s + per)
            tmp = self._cscr[:(e - s) * rb].view(buf.dtype).view((e - s,) + tail)
            torch.index_select(buf, 0, keep_idx[s:e], out=tmp)
            buf[s:e].copy_(tmp)

    def _commit(self, keep, child=None, ok=None):
        """New population = A[keep] (in order) followed by child[ok] (all child rows if ok is None), written into
        the capacity buffers. Equivalent to self.A = _cat(_filter(A, keep), _filter(child, ok)); one host sync."""
        A = self.A
        n = keep.shape[0]
        d = self.dev
        abl_p = torch.zeros(8, dtype=torch.long, device=d).index_add_(0, A["abl"].clamp(0, 7), keep.long())
        parts = [keep.sum().view(1)]
        if child is not None and ok is not None:
            abl_p.index_add_(0, child["abl"].clamp(0, 7), ok.long())
            parts.append(ok.sum().view(1))
        elif child is not None:
            abl_p.index_add_(0, child["abl"].clamp(0, 7), torch.ones_like(child["abl"]))
        stats = torch.cat(parts + [abl_p]).tolist()  # the one host sync
        nk = int(stats[0])
        m = 0 if child is None else child["abl"].shape[0]
        nb = int(stats[1]) if ok is not None and child is not None else m
        pres = tuple(i for i, v in enumerate(stats[-8:]) if v > 0)
        keep_idx = torch.nonzero_static(keep, size=nk).squeeze(1) if nk < n else None
        ok_idx = torch.nonzero_static(ok, size=nb).squeeze(1) if (nb and nb < m) else None
        nn = nk + nb
        old_cap = self._cap
        self._set_cap(nn)
        cap = self._cap
        regrow = cap != old_cap
        new = {}
        for k in list(A.keys()):  # (keys only: a list of items would keep every old tensor alive)
            src = A[k]
            tail, dt = tuple(src.shape[1:]), src.dtype
            buf = self._buf.get(k)
            if buf is None or buf.shape[0] != cap or tuple(buf.shape[1:]) != tail or buf.dtype != dt:
                buf = torch.empty((cap,) + tail, dtype=dt, device=d)
                self._buf[k] = buf
            aliased = src.numel() > 0 and src.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
            if aliased and not (src.data_ptr() == buf.data_ptr() and src.is_contiguous()):
                src, aliased = src.clone(), False
            if keep_idx is None:
                if not aliased:
                    buf[:n].copy_(src)
            elif aliased:
                self._compact_inplace(buf, keep_idx, nk)
            else:
                torch.index_select(src, 0, keep_idx, out=buf[:nk])
            if nb:
                cs = child[k]
                if ok_idx is None:
                    buf[nk:nn].copy_(cs)
                else:
                    torch.index_select(cs, 0, ok_idx, out=buf[nk:nn])
            new[k] = buf[:nn]
            if regrow:  # capacity changed: release the old buffer now, so at most one key is held twice
                A[k] = None
                del src
        self.A = new
        self._abl_cache = (new["abl"], new["abl"]._version, pres)

    # ---------------------------------------------------------------- Stephens regime
    def _st_new_epoch(self, which=None):
        """Re-draw which plant type is good (coin flip) and the per-cell reliability noise, for islands `which`
        (bool mask; default all). Epoch length and reliability may differ per island (sweeps in one process)."""
        cfg, I, W, H, d = self.cfg, self.I, self.W, self.H, self.dev
        g = self.g2
        which = torch.ones(I, dtype=torch.bool, device=d) if which is None else which
        if cfg.st_mode == "spatial" and cfg.st_balanced:
            nb = (W + cfg.st_block - 1) // cfg.st_block
            assert W % cfg.st_block == 0 and H % cfg.st_block == 0, "st_balanced needs equal blocks"
            # odd block counts can't be exactly balanced: floor(nb^2/2) blocks good-for-type-1 (pair with mirror)
            gb = torch.empty(I, nb * nb, dtype=torch.long)
            for i in range(I):  # well-mixed per (seed, island, epoch) seed; exactly half the blocks per type
                mk = str(self.cfg.islands[i].get("map_key", i))  # pairs with the same map_key share the block map
                key = (self.cfg.seed * 2654435761 + zlib.crc32(mk.encode()) * 97 + self.t * 7919 + 12345) % (2 ** 62)
                gm = torch.Generator().manual_seed(key)
                perm = torch.randperm(nb * nb, generator=gm)
                gb[i] = (perm < (nb * nb) // 2).long()
            gb = gb.view(I, nb, nb).to(d)
            good = gb.repeat_interleave(cfg.st_block, 1).repeat_interleave(cfg.st_block, 2)[:, :W, :H]
        elif cfg.st_mode == "spatial":
            nb = (W + cfg.st_block - 1) // cfg.st_block
            gb = torch.randint(0, 2, (I, nb, nb), generator=g, device=d)
            good = gb.repeat_interleave(cfg.st_block, 1).repeat_interleave(cfg.st_block, 2)[:, :W, :H]
        else:
            good = torch.randint(0, 2, (I, 1, 1), generator=g, device=d)
        if cfg.st_global_good >= 0:  # asymmetric static map: one type good everywhere (after the draws: stream unchanged)
            good = torch.full_like(good, int(cfg.st_global_good))
        follows = torch.rand(I, W, H, generator=g, device=d) < self.str_.view(-1, 1, 1)
        coin = torch.randint(0, 2, (I, W, H), generator=g, device=d).bool()
        q = torch.where(follows, self.ptype_map == good, coin)
        wv = which.view(-1, 1, 1)
        self.st_good = torch.where(wv, good, self.st_good.expand_as(good) if self.st_good.shape != good.shape else self.st_good)
        self.quality = torch.where(wv, q, self.quality)  # True = nutritious

    def _introduce_sense(self):
        """Every agent gains an eye_qual part (dir +x) in newsense_slot. The new channel's wiring is initialised
        per island by newchan_init: zero | coopt (0.25 x the same-direction plant eye's W1 rows + its Hebbian
        coefficients) | learn (zero weights; Hebbian coefficient A=0.5 so the synapses are plastic from birth)."""
        A, cfg = self.A, self.cfg
        j = cfg.newsense_slot
        A["ptype"][:, j] = P_EYE_QUAL
        A["pdir"][:, j] = 0
        A["prange"][:, j] = 2.0
        modes = [i_.get("newchan_init", cfg.newchan_init) for i_ in cfg.islands]
        src = 0  # standard kit: slot 0 = eye_plant, dir 0
        for i, mode in enumerate(modes):
            m = A["isl"] == i
            for off in (0, 1):
                r, rs = N_OWN + 2 * j + off, N_OWN + 2 * src + off
                for key in ("w1i", "w1"):
                    A[key][m, r] = 0.25 * A[key][m, rs] if mode == "coopt" else 0.0
                if mode == "coopt":
                    A["hebb1"][m, :, r] = A["hebb1"][m, :, rs]
                elif mode == "learn":
                    A["hebb1"][m, :, r] = 0.0
                    A["hebb1"][m, 0, r] = 0.5
                else:
                    A["hebb1"][m, :, r] = 0.0

    # ---------------------------------------------------------------- body ladder
    def _apply_ladder(self, fresh=False):
        """Set every agent's body to the active ladder groups. Newly activated slots get zero input wiring
        (W1 rows + Hebbian rows), so the brain's function is preserved at the moment of the body change."""
        A, cfg = self.A, self.cfg
        want = tuple(sorted(cfg.ladder_groups))
        new_groups = [gp for gp in want if gp not in self.cur_groups]
        gone = [gp for gp in self.cur_groups if gp not in want]
        if fresh:
            A["ptype"].zero_()
        for gp in gone:
            for slot, tp, dr in LADDER_GROUPS[gp]:
                A["ptype"][:, slot] = 0
        for gp in new_groups:
            for slot, tp, dr in LADDER_GROUPS[gp]:
                A["ptype"][:, slot] = tp
                A["pdir"][:, slot] = dr
                if not fresh:
                    for off in (0, 1):
                        r = N_OWN + 2 * slot + off
                        for key in ("w1i", "w1"):
                            A[key][:, r] = 0.0
                        A["hebb1"][:, :, r] = 0.0
        self.cur_groups = want

    # ---------------------------------------------------------------- agents
    def _rn(self, *s):
        return torch.randn(*s, generator=self.g, device=self.dev)

    def _random_agents(self, n):
        d, g = self.dev, self.g
        lo, hi = torch.tensor(T_LO, device=d), torch.tensor(T_HI, device=d)
        traits = lo + (hi - lo) * torch.rand(n, NT, generator=g, device=d)
        traits[:, T_LOGSIZE] = 0.2 * self._rn(n)
        traits[:, T_DIET] = 0.15 * torch.rand(n, generator=g, device=d)
        traits[:, T_LOGETA] = math.log(0.01)
        traits[:, T_NH] = 8.0
        traits = torch.max(torch.min(traits, hi), lo)
        ptype = torch.zeros(n, M, dtype=torch.long, device=d)
        pdir = torch.zeros(n, M, dtype=torch.long, device=d)
        for j, (tp, dr) in enumerate(KIT):
            ptype[:, j], pdir[:, j] = tp, dr
        prange = 1 + 2 * torch.rand(n, M, generator=g, device=d)
        w1 = 0.3 * self._rn(n, self.NX, NH)
        w2 = 0.3 * self._rn(n, NH, NO)
        b1 = torch.zeros(n, NH, device=d)
        b2 = torch.zeros(n, NO, device=d)
        b2[:, 5], b2[:, 6], b2[:, 7] = 1.5, -1.0, 1.0
        b2[:, 9:] = -1.0  # world-mod actions start mostly off
        hebb1 = 0.01 * self._rn(n, 4, self.NX, NH)
        hebb2 = 0.01 * self._rn(n, 4, NH, NO)
        isl = torch.arange(n, device=d) % self.I
        size = traits[:, T_LOGSIZE].exp().double()
        return self._make(traits, ptype, pdir, prange, w1, w2, b1, b2, hebb1, hebb2, isl,
                          torch.randint(0, self.W, (n,), generator=g, device=d),
                          torch.randint(0, self.H, (n,), generator=g, device=d),
                          E=2.0 * size, gen=torch.zeros(n, dtype=torch.long, device=d),
                          ids=torch.arange(n, device=d))

    VAL_IN = 13  # valence module inputs: own type sign, 4 near plant readings, efference(5), taste, illness, bias

    def _valence_proj(self, n):
        """Arm (d): fixed (inherited, mutable) random sparse projection into the Kenyon-like expansion layer."""
        P = torch.randn(n, self.VAL_IN, self.cfg.valence_k, generator=self.g2, device=self.dev)
        keep = (torch.rand(n, self.VAL_IN, self.cfg.valence_k, generator=self.g2, device=self.dev) < 0.3).float()
        return P * keep

    def _pad_rows(self, w, dim):
        """Zero-init growth: insert zero input rows (at the end of the sensory block) to reach self.NX."""
        have = w.shape[dim]
        if have >= self.NX:
            return w
        shape = list(w.shape)
        shape[dim] = self.NX - have
        z = torch.zeros(shape, dtype=w.dtype, device=w.device)
        a, b = w.narrow(dim, 0, have - NH), w.narrow(dim, have - NH, NH)
        return torch.cat([a, z, b], dim)

    def _make(self, traits, ptype, pdir, prange, w1, w2, b1, b2, hebb1, hebb2, isl, x, y, E, gen, ids,
              tag=None, novel=None, cl_dup=None, cl_new=None, cl_ctl=None, tau=None, Pv=None):
        n, d = traits.shape[0], self.dev
        w1 = self._pad_rows(w1, 1)
        hebb1 = self._pad_rows(hebb1, 2)
        neg = lambda: torch.full((n,), -1, dtype=torch.long, device=d)
        z = lambda: torch.zeros(n, device=d)
        wiring = (w1.abs() * self.D1).sum((1, 2)) + (w2.abs() * self.D2).sum((1, 2))
        return dict(traits=traits, ptype=ptype, pdir=pdir, prange=prange, w1i=w1, w2i=w2, b1=b1, b2=b2,
                    hebb1=hebb1, hebb2=hebb2, w1=w1.clone(), w2=w2.clone(), h=torch.zeros(n, NH, device=d),
                    isl=isl, x=x, y=y, E=E, gen=gen, id=ids, age=torch.zeros(n, dtype=torch.long, device=d),
                    n_att=z(), n_move=z(), n_mod=z(), in_plant=z(), in_meat=z(), in_cache=z(), hurt=z(),
                    wiring=wiring, trace=torch.zeros(n, TRACE, dtype=torch.uint8, device=d),
                    tag=ids.clone() if tag is None else tag,
                    novel=torch.zeros(n, dtype=torch.bool, device=d) if novel is None else novel,
                    cl_dup=neg() if cl_dup is None else cl_dup, cl_new=neg() if cl_new is None else cl_new,
                    cl_ctl=neg() if cl_ctl is None else cl_ctl,
                    N=torch.zeros(n, dtype=torch.float64, device=d),
                    F=torch.zeros(n, NH, NH, device=d) if self.cfg.plast_rule == "delta" else torch.zeros(n, 0, 0, device=d),
                    tau=torch.zeros(n, NH, device=d) if tau is None else tau,
                    designed=torch.zeros(n, dtype=torch.long, device=d),
                    Eprev=torch.zeros(n, dtype=torch.float64, device=d),
                    abl=torch.zeros(n, dtype=torch.long, device=d),
                    lastbite=torch.zeros(n, device=d),
                    rlast=torch.zeros(n, dtype=torch.float64, device=d), rbase=torch.zeros(n, dtype=torch.float64, device=d),
                    nu=torch.zeros(n, device=d), lastmv=torch.zeros(n, dtype=torch.long, device=d),
                    lasteat=torch.zeros(n, device=d),
                    illbuf=torch.zeros(n, 21 if self.cfg.st_delay else 0, dtype=torch.float64, device=d),
                    illnow=torch.zeros(n, dtype=torch.float64, device=d),
                    bx=x.clone(), by=y.clone(),
                    Fo=torch.zeros(n, 2, NH + 5, device=d) if self.cfg.plast_rule == "outcome" else torch.zeros(n, 0, 0, device=d),
                    kprev=torch.zeros(n, NH + 5, device=d) if self.cfg.plast_rule == "outcome" else torch.zeros(n, 0, device=d),
                    opred=torch.zeros(n, 2, device=d),
                    phi=torch.full((n,), 0.02, device=d),
                    pg=torch.ones(n, self.NX, device=d) if self.cfg.prepared else torch.zeros(n, 0, device=d),
                    mk=traits[:, T_LOGETA:T_LOGETA + 1].clone() if self.cfg.marker else torch.zeros(n, 0, device=d),
                    vbase=torch.zeros(n, 1 if self.cfg.val_baseline > 0 else 0, device=d),
                    Pv=(Pv if Pv is not None else self._valence_proj(n)) if self.cfg.plast_rule == "valence"
                    else torch.zeros(n, 0, 0, device=d),
                    V=torch.zeros(n, self.cfg.valence_k, 5, device=d) if self.cfg.plast_rule == "valence" else torch.zeros(n, 0, 0, device=d),
                    EV=torch.zeros(n, self.cfg.valence_k, 5, device=d) if self.cfg.plast_rule == "valence" else torch.zeros(n, 0, 0, device=d),
                    E1=torch.zeros(n, self.NX, NH, device=d) if self.cfg.plast_rule == "rpe" else torch.zeros(n, 0, 0, device=d),
                    E2=torch.zeros(n, NH, NO, device=d) if self.cfg.plast_rule == "rpe" else torch.zeros(n, 0, 0, device=d),
                    par=torch.full((n,), -1, dtype=torch.long, device=d),
                    **self._rw_state(n, d))

    def _rw_update(self):
        """rpe_trace "rw" (panel r9 positive control): two-sided, delay-matched Rescorla-Wagner predictor of illness
        over the cue; learned safety is included (window bites with no onset are evidence too). Window bites = bites k
        think-steps back, k in [rw_lo, rw_hi]; feature x = mean cue (h0) over them. p_hat = a0 + a1 x;
        e = 1[onset now] - p_hat; a1 += eta e x, a0 += eta e. Decision weight w2[0,5] = w2i[0,5] - rw_gain * H * a1
        (presynaptic, no post factor, so it crosses the eat boundary; BUGS F-1). No update when the window holds no bite."""
        cfg, A = self.cfg, self.A
        if cfg.rw_local > 0:
            return self._rw_local_update()
        if cfg.rw_two:
            return self._rw_two_update()
        lo, hi = cfg.rw_lo, cfg.rw_hi
        m_ = A["rwm"][:, lo:hi + 1]
        nb = m_.sum(1)
        xw = (A["rwq"][:, lo:hi + 1] * m_).sum(1) / nb.clamp_min(1)
        H0 = A["hebb2"][:, 0, 0, 5]
        live = H0.abs() > 1e-6
        Hs = torch.where(live, H0, torch.ones_like(H0))
        a1 = -(A["w2"][:, 0, 5] - A["w2i"][:, 0, 5]) / (cfg.rw_gain * Hs) * live.float()
        y_ = (A["illnow"] > 0).float()
        if cfg.rw_shuffle:
            y_ = y_[torch.randperm(y_.shape[0], generator=self.g2, device=y_.device)]
        if cfg.rw_shuffle_p > 0:
            y_ = self._shuffle_frac(y_)
        e_ = (y_ - (A["rwa0"][:, 0] + a1 * xw)) * (nb > 0).float()
        eta = A["traits"][:, T_LOGETA].exp()
        eta = torch.where((A["abl"] == 1) | (A["abl"] == 4), torch.zeros_like(eta), eta)
        if cfg.rw_eta_split:  # r11 (G20 control for the KE H-up / eta-down reading): own evolvable baseline rate
            A["rwa0"][:, 0] += eta * A["hebb2"][:, 2, 4, 5].exp() * e_
        else:
            A["rwa0"][:, 0] += eta * e_
        dw = -cfg.rw_gain * H0 * eta * e_ * xw
        if cfg.rw_assoc:  # r9 step 3: per-type associability scales each type's share of the window cue
            q_ = A["rwq"][:, lo:hi + 1] * m_
            xc = torch.stack([(q_ * (q_ > 0)).sum(1), (q_ * (q_ < 0)).sum(1)], 1) / nb.clamp_min(1).unsqueeze(1)
            pres = torch.stack([((q_ > 0) & (m_ > 0)).any(1), ((q_ < 0) & (m_ > 0)).any(1)], 1).float()
            if cfg.rw_assoc == "ph":
                al = cfg.rw_assoc_a0 * A["rwal"]
            elif cfg.rw_assoc == "idbd":
                al = A["rwal"].exp()
            elif cfg.rw_assoc == "yd":
                npl = ((q_ > 0) & (m_ > 0)).float().sum(1)
                mix = 1.0 - (2 * npl - nb).abs() / nb.clamp_min(1)
                eb = A["rwal"][:, 0]
                unexp = (e_.abs() - eb).clamp_min(0) / (eb + 0.05)
                al = (cfg.rw_assoc_a0 * (1 - mix) * (1 + unexp)).unsqueeze(1).expand_as(xc)
            else:
                al = torch.full_like(xc, cfg.rw_assoc_a0)
            dw = -cfg.rw_gain * H0 * eta * e_ * (al * xc).sum(1)
            act = (nb > 0).float().unsqueeze(1) * pres
            if cfg.rw_assoc == "ph":
                A["rwal"] = A["rwal"] + act * cfg.rw_assoc_g * (e_.abs().unsqueeze(1) - A["rwal"])
            elif cfg.rw_assoc == "yd":  # rwal[:, 0] = running mean |e| (ebar); rwal[:, 1] = last alpha (readout)
                on = (nb > 0).float()
                A["rwal"] = torch.stack([A["rwal"][:, 0] + on * cfg.rw_assoc_g * (e_.abs() - A["rwal"][:, 0]),
                                         torch.where(nb > 0, al[:, 0], A["rwal"][:, 1])], 1)
            elif cfg.rw_assoc == "idbd":
                A["rwal"] = (A["rwal"] + act * cfg.rw_assoc_g * e_.unsqueeze(1) * xc * A["rwhb"]).clamp(-6.0, 3.0)
                al2 = A["rwal"].exp()
                A["rwhb"] = A["rwhb"] * (1 - al2 * xc * xc).clamp_min(0) * act + (1 - act) * A["rwhb"] + act * al2 * e_.unsqueeze(1) * xc
        if cfg.rw_novel_k > 0 and cfg.rw_novel_mode == "li":  # os_li: per-type one-shot blame, latent inhibition
            q_ = A["rwq"][:, lo:hi + 1] * m_
            pl = (q_ > 0).float()
            mi = ((q_ < 0) & (m_ > 0)).float()
            nov = 1.0 / (1.0 + A["rwf"])  # (n, 2): [cue +, cue -], rwf = SAFE exposures in this mode
            if cfg.rw_li_flat:
                nov = torch.ones_like(nov)
            xl = ((q_ * pl).sum(1) * nov[:, 0] + (q_ * mi).sum(1) * nov[:, 1]) / nb.clamp_min(1)
            kk = A["hebb2"][:, 1, 0, 5].clamp_min(0) if cfg.rw_k_gene else cfg.rw_novel_k
            eta_os = eta * A["hebb2"][:, 2, 6, 5].exp() if cfg.rw_os_split else eta  # r12 double split
            dw = dw - cfg.rw_gain * (1.0 if cfg.rw_os_noH else H0) * eta_os * kk * y_ * e_ * xl  # r12: noH = founders' gain
            # safe exposure: the bite leaving the window (index hi) with no illness seen since it (y now + rwy[:hi])
            old = A["rwm"][:, hi] > 0
            if cfg.rw_li_reset and cfg.st_T > 0 and self.t % int(cfg.st_T) == 0:
                A["rwf"].zero_()
            if cfg.rw_li_decay > 0:
                A["rwf"].mul_(1.0 - cfg.rw_li_decay)
            # the bite at index hi was made hi+1 thinks ago; its onset (delay lo..hi) is seen at thinks
            # (hi+1-lo-1) .. 0 back = rwy[:, :hi-lo] and now
            span = hi - lo if cfg.rw_li_strict else hi
            safe = old & (y_ == 0) & (A["rwy"][:, :span].sum(1) == 0)
            A["rwf"][:, 0] += (safe & (A["rwq"][:, hi] > 0)).float()
            A["rwf"][:, 1] += (safe & (A["rwq"][:, hi] <= 0)).float()
            A["rwy"] = torch.cat([y_.unsqueeze(1), A["rwy"][:, :-1]], 1)
        elif cfg.rw_novel_k > 0:  # one-shot arm: an illness blamed on novel type(s) gets a K-fold larger step
            pos = ((A["rwq"][:, lo:hi + 1] > 0).float() * m_).sum(1) / nb.clamp_min(1)  # share of window bites, cue +
            nov = torch.exp(-A["rwf"] / cfg.rw_novel_f)  # (n, 2): [cue +, cue -]
            nv = pos * nov[:, 0] + (1 - pos) * nov[:, 1]
            dw = dw * (1 + cfg.rw_novel_k * nv * y_)
        if cfg.sl_obs:  # Exp SL: outcome observation (own window state above is untouched)
            dw = dw + self._sl_obs_dw(y_, xw, nb, safe if cfg.rw_novel_mode == "li" and cfg.rw_novel_k > 0 else None,
                                      a1, eta, H0)
        A["w2"][:, 0, 5] += dw
        A["w2"].clamp_(-cfg.w_clip, cfg.w_clip)
        self._rpe_write = dw.abs()

    # ---- Exp SL helpers (designs/expSL_social_learning.md) ----
    def _sl_gen(self):
        if not hasattr(self, "_gsl"):
            self._gsl = torch.Generator(device=self.dev).manual_seed(self.cfg.seed + 9191)
        return self._gsl

    def _sl_box(self, vals):
        """vals: (n, c) per-agent values -> (n, c) sums over the (2r+1)^2 torus neighbourhood of each agent's cell on its
        island, the agent's own value excluded. With sl_ctrl "shuf" the grid is first rolled by a random non-zero offset
        of whole st_block blocks (one offset per call), so the sums come from a different block."""
        A, cfg = self.A, self.cfg
        c = vals.shape[1]
        G = torch.zeros(self.I, self.W, self.H, c, device=self.dev, dtype=vals.dtype)
        G.index_put_((A["isl"].long(), A["x"].long(), A["y"].long()), vals, accumulate=True)
        r = int(cfg.sl_radius)
        S = torch.zeros_like(G)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                S += torch.roll(G, (dx, dy), (1, 2))
        own = vals
        if cfg.sl_ctrl == "shuf":
            b = int(cfg.st_block)
            nbx, nby = self.W // b, self.H // b
            k = int(torch.randint(1, nbx * nby, (1,), generator=self._sl_gen(), device=self.dev))
            S = torch.roll(S, (b * (k // nby), b * (k % nby)), (1, 2))
            own = torch.zeros_like(vals)  # the agent's own event is not in another block's sum
        return S[A["isl"].long(), A["x"].long(), A["y"].long()] - own

    def _sl_gain(self, j):
        A = self.A
        g = A["hebb2"][:, 2, j, 5].clamp(0.0, 2.0)
        if self.cfg.sl_gate and "rwf" in A and A["rwf"].numel():
            g = g * (1.0 / (1.0 + A["rwf"])).mean(1)
        return g

    def _sl_obs_dw(self, y_, xw, nb, safe, a1, eta, H0):
        """Pool this step's observable neighbour events into (count, sum of x) for OBS- (onsets) and OBS+ (safe window
        exits); each observer makes one RW step per channel on the pooled mean x."""
        A, cfg = self.A, self.cfg
        ev_m = ((y_ > 0) & (nb > 0)).float() if "m" in cfg.sl_obs else torch.zeros_like(y_)
        if "p" in cfg.sl_obs:
            if safe is None:
                raise ValueError("sl_obs 'p' needs the os_li bookkeeping (rw_novel_mode li, rw_novel_k > 0)")
            ev_p = safe.float()
            xp_ = A["rwq"][:, cfg.rw_hi]
        else:
            ev_p, xp_ = torch.zeros_like(y_), torch.zeros_like(y_)
        S = self._sl_box(torch.stack([ev_m, ev_m * xw, ev_p, ev_p * xp_], 1))
        dw = torch.zeros_like(y_)
        st = getattr(self, "sl_acc", None)
        for cnt, sx, yv, j, col in ((S[:, 0], S[:, 1], 1.0, 8, 0), (S[:, 2], S[:, 3], 0.0, 9, 1)):
            has = cnt > 0.5
            xo = sx / cnt.clamp_min(1.0)
            if cfg.sl_ctrl == "noinfo":
                sgn = torch.randint(0, 2, xo.shape, generator=self._sl_gen(), device=self.dev).float() * 2 - 1
                xo = xo.abs() * sgn
            e_o = (yv - (A["rwa0"][:, 0] + a1 * xo)) * has.float()
            dw = dw - cfg.rw_gain * H0 * eta * self._sl_gain(j) * e_o * xo
            if st is not None:
                st[:, col].index_add_(0, A["isl"].long(), has.double())
        if st is not None:
            st[:, 2].index_add_(0, A["isl"].long(), torch.ones_like(y_, dtype=torch.float64))
        return dw

    def _sl_ac_step(self, out, h):
        """AC: apply the copy bias to this step's eat output, then update each agent's EMA of neighbours' bite cue sign."""
        A, cfg = self.A, self.cfg
        s = A["slac"][:, 0]
        out[:, 5] = out[:, 5] + self._sl_gain(7) * h[:, 0] * s
        if not cfg.plastic:  # inside a probe (f1_crossing.decide): no state change
            return out
        bite = (out[:, 5] > 0).float()
        sg = torch.sign(h[:, 0])
        S = self._sl_box(torch.stack([bite, bite * sg], 1))
        loc = S[:, 1] / S[:, 0].clamp_min(1.0)
        if cfg.sl_ctrl == "noinfo":
            loc = loc.abs() * (torch.randint(0, 2, loc.shape, generator=self._sl_gen(), device=self.dev).float() * 2 - 1)
        A["slac"][:, 0] = s + (loc - s) / cfg.sl_ac_tau
        st = getattr(self, "sl_acc", None)
        if st is not None:
            st[:, 3].index_add_(0, A["isl"].long(), (S[:, 0] > 0.5).double())
            if not cfg.sl_obs:  # agent-steps (counted in _sl_obs_dw when OBS is on)
                st[:, 2].index_add_(0, A["isl"].long(), torch.ones_like(s, dtype=torch.float64))
        return out

    def _rw_state(self, n, d):
        k = self.cfg.rw_hi + 1 if self.cfg.rpe_trace == "rw" else 0
        return dict(rwq=torch.zeros(n, k, device=d), rwm=torch.zeros(n, k, device=d),
                    rwa0=torch.zeros(n, 1 if k else 0, device=d), rwf=torch.zeros(n, 2 if k else 0, device=d),
                    rwy=torch.zeros(n, k if self.cfg.rw_novel_mode == "li" else 0, device=d),
                    rwal=(torch.ones(n, 2, device=d) * (math.log(self.cfg.rw_assoc_a0) if self.cfg.rw_assoc == "idbd" else 1.0))
                    if (k and self.cfg.rw_assoc) else torch.zeros(n, 0, device=d),
                    rwhb=torch.zeros(n, 2 if (k and self.cfg.rw_assoc == "idbd") else 0, device=d),
                    rwk=torch.zeros(n, k if (k and self.cfg.rw_local > 0) else 0, device=d),
                    rwv=torch.zeros(n, 2 if (k and self.cfg.rw_two) else 0, device=d),
                    rwbias=torch.zeros(n, device=d) if (k and self.cfg.rw_two) else torch.zeros(n, 0, device=d),
                    rwe=torch.zeros(n, (4 if self.cfg.exp_mode == "split2" else 2) if (k and self.cfg.exp_cue) else 0, device=d),
                    rwh=torch.full((n, self.cfg.exp_hist if (k and self.cfg.exp_cue and self.cfg.exp_mode == "split2") else 0),
                                   -1.0, device=d),
                    rwlt=torch.zeros(n, self._rw_nkeys() if (k and self.cfg.rw_local > 0) else 0, device=d),
                    slac=torch.zeros(n, 1 if (k and self.cfg.sl_ac) else 0, device=d))

    def _rw_nkeys(self):
        t = self.cfg.rw_local
        return -(-self.cfg.W // t) * -(-self.cfg.H // t)

    def _rw_key(self):
        """Tile index of each agent's current cell (local rw), or a random key (shuffle control)."""
        A, cfg = self.A, self.cfg
        if cfg.rw_local_shuffle:
            if not hasattr(self, "_gloc"):
                self._gloc = torch.Generator(device=self.dev).manual_seed(cfg.seed + 4242)
            return torch.randint(0, self._rw_nkeys(), (A["x"].shape[0],), generator=self._gloc, device=self.dev)
        t = cfg.rw_local
        return (A["x"].long() // t) * (-(-cfg.H // t)) + A["y"].long() // t

    def _rw_two_update(self):
        """r9 rw2c: p = a0 + v+ x+ + v- x- (x = share of window bites of each cue type); e = 1[onset] - p (one shared
        error: cue competition, blocking / overshadowing possible); v_c += eta e x_c, a0 += eta e. For cue c the eat
        output shifts by -rw_gain H v_c: w2[0,5] = w2i - rw_gain H (v+ - v-) / (2 tanh 2), bias = -rw_gain H (v+ + v-) / 2."""
        cfg, A = self.cfg, self.A
        lo, hi = cfg.rw_lo, cfg.rw_hi
        m_ = A["rwm"][:, lo:hi + 1]
        nb = m_.sum(1)
        q_ = A["rwq"][:, lo:hi + 1]
        xp = ((q_ > 0) & (m_ > 0)).float().sum(1) / nb.clamp_min(1)
        xm = ((q_ <= 0) & (m_ > 0)).float().sum(1) / nb.clamp_min(1)
        H0 = A["hebb2"][:, 0, 0, 5]
        y_ = (A["illnow"] > 0).float()
        if cfg.rw_shuffle:
            y_ = y_[torch.randperm(y_.shape[0], generator=self.g2, device=y_.device)]
        if cfg.rw_shuffle_p > 0:
            y_ = self._shuffle_frac(y_)
        e_ = (y_ - (A["rwa0"][:, 0] + A["rwv"][:, 0] * xp + A["rwv"][:, 1] * xm)) * (nb > 0).float()
        eta = A["traits"][:, T_LOGETA].exp()
        eta = torch.where((A["abl"] == 1) | (A["abl"] == 4), torch.zeros_like(eta), eta)
        A["rwv"] = A["rwv"] + (eta * e_).unsqueeze(1) * torch.stack([xp, xm], 1)
        A["rwa0"][:, 0] += eta * e_
        c = math.tanh(2.0)
        live = eta > 0
        neww = (A["w2i"][:, 0, 5] - cfg.rw_gain * H0 * (A["rwv"][:, 0] - A["rwv"][:, 1]) / (2 * c)).clamp(-cfg.w_clip, cfg.w_clip)
        self._rpe_write = (neww - A["w2"][:, 0, 5]).abs()
        A["w2"][:, 0, 5] = torch.where(live, neww, A["w2"][:, 0, 5])
        A["rwbias"] = torch.where(live, -cfg.rw_gain * H0 * (A["rwv"][:, 0] + A["rwv"][:, 1]) / 2, torch.zeros_like(eta))

    def _rw_local_update(self):
        """r9 step 3b: local rw. Each window bite carries the key of its tile; prediction p = a0 + mean_i a1[key_i] cue_i;
        e = 1[onset] - p; a1[key_i] += eta e f_i cue_i / nb (f_i = 1, or 1 + K y novelty(type_i) for os_li); the decision
        weight is w2i[0,5] - rw_gain * H * a1[current key]. os_li familiarity bookkeeping as in the global learner."""
        cfg, A = self.cfg, self.A
        lo, hi = cfg.rw_lo, cfg.rw_hi
        m_ = A["rwm"][:, lo:hi + 1]
        nb = m_.sum(1)
        q_ = A["rwq"][:, lo:hi + 1] * m_
        keys = A["rwk"][:, lo:hi + 1].long()
        H0 = A["hebb2"][:, 0, 0, 5]
        y_ = (A["illnow"] > 0).float()
        ab = torch.gather(A["rwlt"], 1, keys)
        e_ = (y_ - (A["rwa0"][:, 0] + (ab * q_).sum(1) / nb.clamp_min(1))) * (nb > 0).float()
        eta = A["traits"][:, T_LOGETA].exp()
        eta = torch.where((A["abl"] == 1) | (A["abl"] == 4), torch.zeros_like(eta), eta)
        f = torch.ones_like(q_)
        li = cfg.rw_novel_k > 0 and cfg.rw_novel_mode == "li"
        if li:
            nov = 1.0 / (1.0 + A["rwf"])
            nvi = torch.where(q_ > 0, nov[:, 0:1].expand_as(q_), nov[:, 1:2].expand_as(q_))
            kk = A["hebb2"][:, 1, 0, 5].clamp_min(0).unsqueeze(1) if cfg.rw_k_gene else cfg.rw_novel_k
            f = 1 + kk * y_.unsqueeze(1) * nvi
        upd = (eta * e_ / nb.clamp_min(1)).unsqueeze(1) * f * q_
        A["rwlt"].scatter_add_(1, keys, upd)
        A["rwa0"][:, 0] += eta * e_
        if li:
            old = A["rwm"][:, hi] > 0
            if cfg.rw_li_reset and cfg.st_T > 0 and self.t % int(cfg.st_T) == 0:
                A["rwf"].zero_()
            if cfg.rw_li_decay > 0:
                A["rwf"].mul_(1.0 - cfg.rw_li_decay)
            span = hi - lo if cfg.rw_li_strict else hi
            safe = old & (y_ == 0) & (A["rwy"][:, :span].sum(1) == 0)
            A["rwf"][:, 0] += (safe & (A["rwq"][:, hi] > 0)).float()
            A["rwf"][:, 1] += (safe & (A["rwq"][:, hi] <= 0)).float()
            A["rwy"] = torch.cat([y_.unsqueeze(1), A["rwy"][:, :-1]], 1)
        self._rw_key_now = self._rw_key()
        cur = torch.gather(A["rwlt"], 1, self._rw_key_now.unsqueeze(1)).squeeze(1)
        neww = (A["w2i"][:, 0, 5] - cfg.rw_gain * H0 * cur).clamp(-cfg.w_clip, cfg.w_clip)
        self._rpe_write = (neww - A["w2"][:, 0, 5]).abs()
        A["w2"][:, 0, 5] = torch.where(eta > 0, neww, A["w2"][:, 0, 5])

    @staticmethod
    def _filter(A, m):
        return {k: v[m] for k, v in A.items()}

    @staticmethod
    def _cat(A, B):
        return {k: torch.cat([A[k], B[k]]) for k in A}

    def cell(self, A=None):
        A = self.A if A is None else A
        return (A["isl"] * self.W + A["x"]) * self.H + A["y"]

    def reset_window(self):
        I, d = self.I, self.dev
        z = lambda *s: torch.zeros(*s, device=d)
        self.win = dict(births=z(I), starve=z(I), killed=z(I), kills=z(I, 3, 3), plant_in=z(I), meat_in=z(I),
                        cache_in=z(I), parent_age=z(I), mig_in=z(I), marks=z(I), deposits=z(I), builds=z(I),
                        dup=z(I), denovo=z(I), dele=z(I), n_blocked=z(I), apex_kills=z(I), tox_loss=z(I), good_frac=z(I), plant_take=z(I), disp=z(I),
                        death_age=z(I), deaths=z(I), steps=0)

    def totals(self):
        agentE = torch.zeros(self.I, dtype=torch.float64, device=self.dev).index_add_(0, self.A["isl"], self.A["E"])
        return dict(soil=self.soil.clone(), plant=self.plant.sum((1, 2)), corpse=self.corpse.sum((1, 2)),
                    agent=agentE, cache=self.cache.sum((1, 2)), wall=self.wall.sum((1, 2)))

    def totalsN(self):
        agentN = torch.zeros(self.I, dtype=torch.float64, device=self.dev).index_add_(0, self.A["isl"], self.A["N"])
        return dict(soilN=self.soilN.clone(), plantN=self.plantN.sum((1, 2)), corpseN=self.corpseN.sum((1, 2)),
                    agentN=agentN)

    def check_conservation(self):
        tot = sum(self.totals().values())
        err = ((tot - self.ledger).abs() / self.ledger).max().item()
        if self.cfg.stoich:
            totN = sum(self.totalsN().values())
            err = max(err, ((totN - self.ledgerN).abs() / self.ledgerN).max().item())
        self.last_cons_err = err
        if err > self.cfg.cons_tol or not math.isfinite(err):
            raise ConservationError(f"step {self.t}: relative conservation error {err:.3e}")
        return err

    def diet_class(self, A=None):
        A = self.A if A is None else A
        dd = A["traits"][:, T_DIET]
        return (dd > 1 / 3).long() + (dd > 2 / 3).long()

    def counts(self, A=None):
        A = self.A if A is None else A
        pt = A["ptype"]  # == one_hot(ptype, NPT).sum(1), without the (N, M, NPT) temporary
        return torch.zeros(pt.shape[0], NPT, dtype=torch.long, device=pt.device).scatter_add_(1, pt, torch.ones_like(pt))

    # ---------------------------------------------------------------- sensing
    def _sense(self, size):
        A = self.A
        n, W, H, C = A["E"].shape[0], self.W, self.H, self.C
        d = self.dev
        c = self.cell()
        dens = torch.zeros(C, device=d).index_add_(0, c, torch.ones(n, device=d))
        mass = torch.zeros(C, device=d).index_add_(0, c, size)
        pl = self.plant
        if self.cfg.stephens:
            pl = pl * (1 - 2 * self.ptype_map).double()  # type 0 -> +, type 1 -> -  (the cue)
        qual = (self.plant * (2 * self.quality.double() - 1)) if self.cfg.stephens else torch.zeros_like(self.plant)
        F = torch.stack([pl.reshape(-1).float(), self.corpse.reshape(-1).float(), dens, mass,
                         self.marker[0].reshape(-1), self.marker[1].reshape(-1),
                         self.cache.reshape(-1).float(), self.wall.reshape(-1).float(), qual.reshape(-1).float()])
        F4 = F.view(9, self.I, W, H)
        if self.cfg.stephens and self.cfg.st_mask:
            # near/own plant reading = cell type sign only (no amount); far reading = unsigned mixed food density
            F4 = F4.clone()
            F4[0] = (1 - 2 * self.ptype_map).float()
            F = F4.reshape(9, -1)
            Fd = F4.clone()
            Fd[0] = self.plant.float()
            B = (sum(torch.roll(Fd, (a, b), (2, 3)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9).reshape(9, -1)
        else:
            B = (sum(torch.roll(F4, (a, b), (2, 3)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9).reshape(9, -1)
        logs = size.log()
        body = size.double()
        inp = torch.zeros(n, self.NI, device=d)
        od, om = dens[c] - 1, mass[c] - size
        inp[:, 0] = F[0, c]
        inp[:, 1] = torch.tanh(F[1, c])
        inp[:, 2] = torch.tanh(od / 2)
        inp[:, 3] = torch.where(od > 0, (om.clamp_min(1e-6) / od.clamp_min(1)).log() - logs, torch.zeros_like(od)).clamp(-2, 2)
        inp[:, 4] = torch.tanh(((A["E"] - body) / body).float())
        inp[:, 5] = A["hurt"]
        inp[:, 6] = 1.0
        inp[:, 7] = self._rn(n)
        inp[:, 8] = torch.tanh(F[4, c])
        inp[:, 9] = torch.tanh(F[5, c])
        inp[:, 10] = torch.tanh(F[6, c])
        inp[:, 11] = F[7, c]
        # per-slot sensors, vectorised over (agent, slot)
        DX, DY = self._DX, self._DY
        dx, dy = DX[A["pdir"]], DY[A["pdir"]]
        R = A["prange"].round().long()
        base = (A["isl"] * W * H).unsqueeze(1)
        xn, yn = (A["x"].unsqueeze(1) + dx) % W, (A["y"].unsqueeze(1) + dy) % H
        xf, yf = (A["x"].unsqueeze(1) + dx * R) % W, (A["y"].unsqueeze(1) + dy * R) % H
        cn = (base + xn * H + yn).reshape(-1)
        cf = (base + xf * H + yf).reshape(-1)
        Nn = F[:, cn].view(9, n, M)
        Bf = B[:, cf].view(9, n, M)
        if self.cfg.fog:  # W1: no far readings for food/corpses/caches (no free gradient or beacons)
            Bf = Bf.clone()
            Bf[0] = 0.0
            Bf[1] = 0.0
            Bf[6] = 0.0
        ls = logs.unsqueeze(1)
        rel = torch.where(Bf[2] > 0.05, (Bf[3].clamp_min(1e-6) / Bf[2].clamp_min(0.05)).log() - ls,
                          torch.zeros_like(ls)).clamp(-2, 2)
        zero = torch.zeros(n, M, device=d)
        opts = torch.stack([
            torch.stack([zero, zero]),
            torch.stack([Nn[0], Bf[0]]),
            torch.stack([torch.tanh(Nn[1]), torch.tanh(Bf[1])]),
            torch.stack([torch.tanh(Bf[2] / 2), rel]),
            torch.stack([torch.tanh(Bf[4]), torch.tanh(Bf[5])]),
            torch.stack([torch.tanh(Bf[6]), Bf[7]]),
            torch.stack([Nn[8], Bf[8]]),
        ])  # (7, 2, n, M): option 6 = eye_qual
        sel = torch.where(A["ptype"] <= P_EYE_STRUCT, A["ptype"],
                          torch.where(A["ptype"] == P_EYE_QUAL, torch.full_like(A["ptype"], 6), torch.zeros_like(A["ptype"])))
        vals = torch.gather(opts, 0, sel.view(1, 1, n, M).expand(1, 2, n, M)).squeeze(0)  # (2, n, M)
        inp[:, N_OWN:NI] = vals.permute(1, 2, 0).reshape(n, 2 * M)
        k_ = NI
        if self.cfg.io_taste:
            inp[:, k_] = torch.tanh(10 * A["rlast"].float())
            k_ += 1
        if self.cfg.io_efference:
            mv = A["lastmv"]
            for j in range(4):
                inp[:, k_ + j] = (mv == j + 1).float()
            inp[:, k_ + 4] = A["lasteat"]
            k_ += 5
        if self.cfg.io_illness:
            inp[:, k_] = ((A["illnow"] > 0).float() if self.cfg.io_illness_bin
                          else torch.tanh(10 * A["illnow"].float()))  # Exp T: binary / saturated illness input
            k_ += 1
        if self.cfg.io_lastbite:
            inp[:, k_] = A["lastbite"]
            k_ += 1
        if self.cfg.io_pred:
            inp[:, k_:k_ + 2] = torch.tanh(A["opred"])
            k_ += 2
        return inp

    # ---------------------------------------------------------------- brain
    def _think(self, inp):
        A, cfg = self.A, self.cfg
        abl_p = self._abl_present()  # ablation codes present (cached; no host sync in the step loop)
        if cfg.ablate == "reset_h" or (cfg.ablate == "reset_rec" and cfg.plast_rule != "delta"):
            A["h"] = torch.zeros_like(A["h"])
        elif 2 in abl_p or 4 in abl_p:  # per-agent: no memory (2) / null N1 (4)
            A["h"] = torch.where(((A["abl"] == 2) | (A["abl"] == 4)).unsqueeze(1), torch.zeros_like(A["h"]), A["h"])
        if 5 in abl_p or 6 in abl_p:  # G4 distribution-preserving memory ablations
            m5, m6 = A["abl"] == 5, A["abl"] == 6
            hcur = A["h"]
            nA = hcur.shape[0]
            if 5 in abl_p:  # resample: h of a random other agent on the same island (same time)
                order = torch.argsort(A["isl"])
                cnt = torch.bincount(A["isl"], minlength=self.I)
                start = cnt.cumsum(0) - cnt
                pi = A["isl"]
                r = (torch.rand(nA, generator=self.g2, device=self.dev) * cnt[pi].float()).long().clamp(max=(cnt[pi] - 1).clamp_min(0))
                donor = order[start[pi] + r]
                hcur = torch.where(m5.unsqueeze(1), A["h"][donor], hcur)
            if 6 in abl_p:  # mean: island-mean hidden state
                cnt = torch.bincount(A["isl"], minlength=self.I).clamp_min(1).float()
                mean = torch.zeros(self.I, NH, device=self.dev).index_add_(0, A["isl"], A["h"]) / cnt.unsqueeze(1)
                hcur = torch.where(m6.unsqueeze(1), mean[A["isl"]], hcur)
            A["h"] = hcur
            X = torch.cat([inp, A["h"]], 1)
        if 3 in abl_p:  # per-agent: senseless (bias input only)
            keep = torch.zeros_like(inp)
            keep[:, 6] = 1.0
            inp = torch.where((A["abl"] == 3).unsqueeze(1), keep, inp)
        elif cfg.ablate == "senseless":
            keep = torch.zeros_like(inp)
            keep[:, 6] = 1.0  # bias input only
            inp = keep
        X = torch.cat([inp, A["h"]], 1)
        nh = A["traits"][:, T_NH].round()
        hmask = (torch.arange(NH, device=self.dev).unsqueeze(0) < nh.unsqueeze(1)).float()
        self._flops = self._brain_flops(hmask) if (cfg.flop_cost > 0 or cfg.log_flops) else None
        if cfg.plast_rule == "delta":
            # fast weights F (NH x NH): key k = normalised previous hidden state, value = current sensory drive u.
            # F k is a prediction of u from the past; it is added to the hidden pre-activation (associative memory),
            # then F is corrected by the delta rule toward the actual u (local, self-supervised error).
            k = Fnn.normalize(A["h"], dim=1)
            u = torch.bmm(inp.unsqueeze(1), A["w1"][:, :self.NI]).squeeze(1)
            pred = torch.bmm(A["F"], k.unsqueeze(2)).squeeze(2)
            hrec = torch.zeros_like(A["h"]) if cfg.ablate == "reset_rec" else A["h"]
            pre = u + torch.bmm(hrec.unsqueeze(1), A["w1"][:, self.NI:]).squeeze(1) + A["b1"] + pred
            h = self._leaky(torch.tanh(pre) * hmask, hmask)
            out = torch.bmm(h.unsqueeze(1), A["w2"]).squeeze(1) + A["b2"]
            A["h"] = h
            self._write = None
            if cfg.plastic and cfg.ablate not in ("freeze", "freeze_F"):
                beta = (3 * A["traits"][:, T_LOGETA].exp()).clamp(max=1.0)
                if cfg.neuromod:
                    beta = beta * (1 + torch.tanh(out[:, 8])) / 2
                dF = beta.view(-1, 1, 1) * (u - pred).unsqueeze(2) * k.unsqueeze(1)
                A["F"].add_(dF).clamp_(-cfg.w_clip, cfg.w_clip)
                self._write = dF.abs().sum((1, 2))
            return out
        if cfg.plast_rule in ("outcome", "valence"):
            return self._think_bd(inp, X, hmask)
        rpe = cfg.plast_rule == "rpe" and cfg.plastic and cfg.ablate not in ("freeze", "freeze_F")
        if rpe and cfg.rpe_trace == "rw":
            self._rw_update()
        elif rpe:
            # rpe_v2: reward of the PREVIOUS action (food assimilated last step) minus a per-agent baseline,
            # applied to the eligibility trace accumulated up to the previous step; Hebbian A-term only.
            if cfg.rpe_signal == "illness_bin":  # Exp T: unit-size teaching signal, independent of toxin dose
                delta = -(A["illnow"] > 0).float()
            elif cfg.rpe_signal == "illness_bin_food":  # S4a check (b): punishment + positive food outcome (no baseline)
                delta = cfg.rpe_pos_gain * A["rlast"].float() - (A["illnow"] > 0).float()
            elif cfg.rpe_signal == "illness":
                delta = -A["illnow"].float()  # punishment-only: the delayed toxin onset; taste (identical) excluded
            else:
                delta = (A["rlast"] - A["rbase"]).float()
            A["rbase"] = A["rbase"] + (A["rlast"] - A["rbase"]) / cfg.rpe_tau
            eta = A["traits"][:, T_LOGETA].exp()
            eta = torch.where((A["abl"] == 1) | (A["abl"] == 4), torch.zeros_like(eta), eta)
            if cfg.rpe_surprise > 0:
                A["nu"] = A["nu"] + (delta.abs() - A["nu"]) / cfg.rpe_tau
                eta = eta * (1 + cfg.rpe_surprise * A["nu"])
            g_ = (eta * delta).view(-1, 1, 1)
            wr = torch.zeros_like(eta)
            for w, H_, Et in ((A["w1"], A["hebb1"], A["E1"]), (A["w2"], A["hebb2"], A["E2"])):
                dw = g_ * H_[:, 0] * Et
                w.add_(dw).clamp_(-cfg.w_clip, cfg.w_clip)
                if cfg.plast_cost > 0:
                    wr += dw.abs().sum((1, 2))
            if cfg.rpe_decay > 0:  # F: forgetting toward the innate weights (frozen agents unchanged)
                keep = (1 - cfg.rpe_decay * (eta > 0).float()).view(-1, 1, 1)
                for w, wi in ((A["w1"], A["w1i"]), (A["w2"], A["w2i"])):
                    w.copy_(wi + (w - wi) * keep)
            self._rpe_write = wr
        h = torch.tanh(torch.bmm(X.unsqueeze(1), A["w1"]).squeeze(1) + A["b1"]) * hmask
        if cfg.leak != "none":
            h = self._leaky(h, hmask)
        out = torch.bmm(h.unsqueeze(1), A["w2"]).squeeze(1) + A["b2"]
        if cfg.exp_cue and cfg.exp_mode == "split2" and "rwe" in A and A["rwe"].shape[1] == 4:  # r11 scan test
            cell = (A["isl"], A["x"], A["y"])
            typ = self.ptype_map[cell].long()
            if cfg.plastic:
                onp = (self.plant[cell] > 1e-9).float()
                if cfg.exp_shuffle:
                    if not hasattr(self, "_gexp"):
                        self._gexp = torch.Generator(device=self.dev).manual_seed(cfg.seed + 777)
                    tc = torch.randint(0, 2, typ.shape, generator=self._gexp, device=self.dev)
                else:
                    tc = typ
                cid = (A["isl"].long() * self.W * self.H + A["x"].long() * self.H + A["y"].long()).float()
                rev = (A["rwh"] == cid.unsqueeze(1)).any(1).float().unsqueeze(1)
                inc = torch.stack([(tc == 0).float(), (tc == 1).float()], 1) * onp.unsqueeze(1)
                A["rwe"] = A["rwe"] * (1.0 - cfg.exp_decay) + torch.cat([inc * (1 - rev), inc * rev], 1).to(A["rwe"].dtype)
                A["rwh"] = torch.cat([cid.unsqueeze(1).to(A["rwh"].dtype), A["rwh"][:, :-1]], 1)
            e_ = A["rwe"]
            xn = (e_[:, 0] - e_[:, 1]) / (e_[:, 0] + e_[:, 1] + 1.0)
            xr = (e_[:, 2] - e_[:, 3]) / (e_[:, 2] + e_[:, 3] + 1.0)
            cue_now = (1 - 2 * typ).float()
            out[:, 5] = out[:, 5] + cue_now * (A["hebb2"][:, 2, 3, 5] * xn + A["hebb2"][:, 2, 5, 5] * xr)
        elif cfg.exp_cue and "rwe" in A and A["rwe"].shape[1] == 2:  # Swanson encounter-rate cue
            cell = (A["isl"], A["x"], A["y"])
            typ = self.ptype_map[cell].long()
            if cfg.plastic:  # no count update inside a probe (cf. BUGS P-2)
                onp = (self.plant[cell] > 1e-9).float()
                if cfg.exp_mode == "census":
                    inc = self._census(cell)
                elif cfg.exp_mode == "shadow":
                    if not hasattr(self, "_gshd"):
                        self._gshd = torch.Generator(device=self.dev).manual_seed(cfg.seed + 4242)
                    R_ = int(cfg.exp_radius)
                    off = torch.randint(-R_, R_ + 1, (2,) + typ.shape, generator=self._gshd, device=self.dev)
                    sc = (A["isl"], (A["x"] + off[0]) % self.W, (A["y"] + off[1]) % self.H)
                    st_ = self.ptype_map[sc].long()
                    sp = (self.plant[sc] > 1e-9).float()
                    inc = torch.stack([(st_ == 0).float(), (st_ == 1).float()], 1) * sp.unsqueeze(1)
                else:
                    if cfg.exp_shuffle:
                        if not hasattr(self, "_gexp"):
                            self._gexp = torch.Generator(device=self.dev).manual_seed(cfg.seed + 777)
                        tc = torch.randint(0, 2, typ.shape, generator=self._gexp, device=self.dev)
                    else:
                        tc = typ
                    inc = torch.stack([(tc == 0).float(), (tc == 1).float()], 1) * onp.unsqueeze(1)
                A["rwe"] = A["rwe"] * (1.0 - cfg.exp_decay) + inc.to(A["rwe"].dtype)
            xf = (A["rwe"][:, 0] - A["rwe"][:, 1]) / (A["rwe"].sum(1) + 1.0)
            cue_now = (1 - 2 * typ).float()
            out[:, 5] = out[:, 5] + A["hebb2"][:, 2, 3, 5] * cue_now * xf
        if cfg.rw_two and "rwbias" in A and A["rwbias"].numel() == out.shape[0]:  # rw2c plastic eat bias
            out = out.clone()
            out[:, 5] = out[:, 5] + A["rwbias"]
        if cfg.sl_ac and "slac" in A and A["slac"].numel():  # Exp SL action copying (EMA update only when plastic)
            out = self._sl_ac_step(out, h)
        A["h"] = h
        self._write = None
        if rpe:
            lam = cfg.rpe_lambda
            lam1 = lam  # E1 decay (per input under prepared_mode = lambda)
            if cfg.prepared:  # P: prepared learning: heritable per-input eligibility gain
                if cfg.prepared_mode == "lambda":  # per-input memory length: pg 1 = lam, > 1 longer, < 1 shorter
                    lam1 = (lam ** (1.0 / A["pg"].clamp_min(0.05))).unsqueeze(2)
                else:
                    X = X * A["pg"]
            if cfg.rpe_trace == "rw":  # push this think-step's bite (eat decision) and its cue into the window buffer
                A["rwq"] = torch.cat([h[:, :1], A["rwq"][:, :-1]], 1)
                A["rwm"] = torch.cat([(out[:, 5:6] > 0).float(), A["rwm"][:, :-1]], 1)
                if cfg.rw_local > 0:  # the tile key of this step's (potential) bite
                    A["rwk"] = torch.cat([self._rw_key_now.float().unsqueeze(1), A["rwk"][:, :-1]], 1)
                if cfg.rw_novel_k > 0 and cfg.rw_novel_mode == "bites":  # familiarity: bites per cue sign
                    b_ = (out[:, 5] > 0).float()
                    A["rwf"][:, 0] += b_ * (h[:, 0] > 0).float()
                    A["rwf"][:, 1] += b_ * (h[:, 0] <= 0).float()
            elif cfg.rpe_trace == "eat_pre":  # eligibility = presynaptic signal on eating steps (no post factor)
                ge = (out[:, 5] > 0).float().view(-1, 1, 1)
                A["E1"] = lam1 * A["E1"] + ge * X.unsqueeze(2).expand_as(A["E1"])
                A["E2"] = lam * A["E2"] + ge * h.unsqueeze(2).expand_as(A["E2"])
            elif cfg.rpe_trace == "eat_last_pre":  # Garcia test (BUGS F-1): bite-bound AND presynaptic-only (no tanh(out)
                # post factor, which vanishes at the decision boundary and stalls a bite-bound learner there)
                ge = (out[:, 5] > 0).float().view(-1, 1, 1)
                A["E1"] = (1 - ge) * (lam1 * A["E1"]) + ge * X.unsqueeze(2).expand_as(A["E1"])
                A["E2"] = (1 - ge) * (lam * A["E2"]) + ge * h.unsqueeze(2).expand_as(A["E2"])
            elif cfg.rpe_trace == "eat_last":  # DC-1: bite-bound eligibility (Garcia belongingness): each eating step
                # REPLACES the trace (only the latest bite is eligible); between bites it decays by lambda
                ge = (out[:, 5] > 0).float().view(-1, 1, 1)
                A["E1"] = (1 - ge) * (lam1 * A["E1"]) + ge * (X.unsqueeze(2) * h.unsqueeze(1))
                A["E2"] = (1 - ge) * (lam * A["E2"]) + ge * (h.unsqueeze(2) * torch.tanh(out).unsqueeze(1))
            elif cfg.rpe_trace == "eat":  # event-gated eligibility: only eating steps leave a trace
                ge = (out[:, 5] > 0).float().view(-1, 1, 1)
                A["E1"] = lam1 * A["E1"] + ge * (X.unsqueeze(2) * h.unsqueeze(1))
                A["E2"] = lam * A["E2"] + ge * (h.unsqueeze(2) * torch.tanh(out).unsqueeze(1))
            else:
                A["E1"] = lam1 * A["E1"] + X.unsqueeze(2) * h.unsqueeze(1)
                A["E2"] = lam * A["E2"] + h.unsqueeze(2) * torch.tanh(out).unsqueeze(1)
            self._write = self._rpe_write if cfg.plast_cost > 0 else None
            return out
        if cfg.plastic and cfg.ablate not in ("freeze", "freeze_F"):
            eta = A["traits"][:, T_LOGETA].exp()
            if cfg.neuromod:
                eta = eta * (1 + torch.tanh(out[:, 8]))
            if 1 in abl_p or 4 in abl_p:  # per-agent: plasticity frozen
                eta = torch.where((A["abl"] == 1) | (A["abl"] == 4), torch.zeros_like(eta), eta)
            if cfg.neuromod_reward or self._nmr_any():
                body = A["traits"][:, T_LOGSIZE].exp().double()
                dE = torch.where(A["age"] > 0, A["E"] - A["Eprev"], torch.zeros_like(A["E"]))
                m = torch.tanh(5 * dE / body).float()
                eta = torch.where(self.nmr[A["isl"]], eta * m, eta)
                A["Eprev"] = A["E"].clone()
            post2 = torch.tanh(out)
            wr = torch.zeros_like(eta)
            ev = eta.view(-1, 1, 1)
            for j_, (w, H_, pre, post) in enumerate(((A["w1"], A["hebb1"], X, h), (A["w2"], A["hebb2"], h, post2))):
                # dw = ((H0*pre*post + H1*pre) + H2*post) + H3, evaluated in the same order as the original
                # expression (bit-identical) in two fixed-size scratch buffers, in chunks of agent rows (the
                # update is per agent, so chunking changes nothing) instead of ~7 population-sized temporaries
                n_, tail = w.shape[0], tuple(w.shape[1:])
                CH = self._HEBB_CHUNK
                for s0 in range(0, n_, CH):
                    s1 = min(n_, s0 + CH)
                    r = s1 - s0
                    dw = self._scratch(f"hebb_dw{j_}", tail, r, rows=CH)
                    tmp = self._scratch(f"hebb_tmp{j_}", tail, r, rows=CH)
                    pre3, post3, Hc, wc = pre[s0:s1].unsqueeze(2), post[s0:s1].unsqueeze(1), H_[s0:s1], w[s0:s1]
                    torch.mul(Hc[:, 0], pre3, out=dw)
                    dw.mul_(post3)
                    torch.mul(Hc[:, 1], pre3, out=tmp)
                    dw.add_(tmp)
                    torch.mul(Hc[:, 2], post3, out=tmp)
                    dw.add_(tmp)
                    dw.add_(Hc[:, 3])
                    dw.mul_(ev[s0:s1])  # == eta * dw (IEEE multiplication commutes)
                    if cfg.plast_cost > 0:
                        tmp.copy_(wc)  # before
                        wc.add_(dw).clamp_(-cfg.w_clip, cfg.w_clip)
                        wr[s0:s1] += torch.sub(wc, tmp, out=tmp).abs_().sum((1, 2))
                    else:
                        wc.add_(dw).clamp_(-cfg.w_clip, cfg.w_clip)
            self._write = wr
        return out

    # ---------------------------------------------------------------- designed apex predators
    def _hand_genome(self, m, kind):
        """Hand-written reflexes for the G2 gate (run with mutation off). kinds:
        stay_eat_all (N4) | wander_eat_all | eat_plus (eat only when own-cell type sign > 0, wander otherwise)
        | eat_minus (mirror of eat_plus: eat only when own-cell type sign < 0).
        All reproduce when reserve is high (like the apex design)."""
        A = self.A
        for key in ("w1i", "w1", "w2i", "w2", "b1", "b2", "hebb1", "hebb2"):
            A[key][m] = 0.0
        W1, W2, B1, B2 = A["w1i"], A["w2i"], A["b1"], A["b2"]
        idx = m.nonzero().squeeze(1)
        B2[idx, 0] = 1.5 if kind == "stay_eat_all" else 0.0
        if kind != "stay_eat_all":
            for j in range(4):
                W1[idx, 7, j] = 1.0 if j % 2 == 0 else -1.0  # noise -> random move choice
                W2[idx, j, j + 1] = 2.0
        if kind in ("eat_plus", "eat_minus"):
            W1[idx, 0, 6] = 5.0 if kind == "eat_plus" else -5.0  # own-cell type sign -> eat unit
            W2[idx, 6, 5] = 5.0
        else:
            B2[idx, 5] = 10.0     # always eat
        W1[idx, 4, 5] = 3.0       # reserve -> reproduce
        B1[idx, 5] = -1.5
        W2[idx, 5, 7] = 4.0
        B2[idx, 6] = -10.0        # never attack
        B2[idx, 9:] = -10.0
        A["traits"][idx, T_FRAC] = 0.45
        A["traits"][idx, T_NH] = 8
        A["abl"][idx] = 4
        A["w1"][idx] = W1[idx]
        A["w2"][idx] = W2[idx]

    def _apex_genome(self, n, design):
        """Hand-designed predator. design 1 = pursuit hunter (fast, long agent-eyes), 2 = ambush hunter (slow, armored,
        attacks whatever enters its cell). Brain is hand-wired; Hebbian coefficients zero (fixed script)."""
        d = self.dev
        tr = torch.zeros(n, NT, device=d)
        tr[:, T_LOGSIZE] = math.log(2.2 if design == 1 else 2.8)
        tr[:, T_SPEED] = 1.0 if design == 1 else 0.3
        tr[:, T_DIET] = 1.0
        tr[:, T_FRAC] = 0.45  # was 0.35: 0.35*stomach(4) < child_min_body_mult(1.5) -> could never reproduce (E-8)
        tr[:, T_LOGETA] = math.log(1e-4)
        tr[:, T_NH] = 8
        ptype = torch.zeros(n, M, dtype=torch.long, device=d)
        pdir = torch.zeros(n, M, dtype=torch.long, device=d)
        prange = torch.full((n, M), 4.0 if design == 1 else 2.0, device=d)
        kit = [(P_EYE_AGENT, k) for k in range(4)] + [(P_EYE_MEAT, k) for k in range(4)] + [(P_JAW, 0), (P_JAW, 0)]
        kit += [(P_SPIKE, 0), (P_SPIKE, 0)] if design == 1 else [(P_SPIKE, 0), (P_ARMOR, 0), (P_ARMOR, 0)]
        for j, (tp, dr) in enumerate(kit):
            ptype[:, j], pdir[:, j] = tp, dr
        w1 = torch.zeros(n, self.NX, NH, device=d)
        w2 = torch.zeros(n, NH, NO, device=d)
        b1 = torch.zeros(n, NH, device=d)
        b2 = torch.zeros(n, NO, device=d)
        for k in range(4):  # hidden k = "smaller prey (or meat) in direction k"
            w1[:, N_OWN + 2 * k, k] = 4.0          # agent-eye density
            w1[:, N_OWN + 2 * k + 1, k] = -2.0     # agent-eye relative size (bigger -> avoid)
            w1[:, N_OWN + 2 * (4 + k) + 1, k] = 2.0  # meat-eye far reading (meat eyes are slots 4-7; was 8+k, E-8)
            w2[:, k, k + 1] = 3.0 if design == 1 else 1.0  # move toward it
        w1[:, 7, :4] = 0.5                          # noise -> wandering
        w1[:, 2, 4] = 4.0                           # others in my cell -> attack neuron
        w1[:, 3, 4] = -2.0                          # ...unless they are bigger
        w2[:, 4, 6] = 5.0
        b2[:, 6] = -2.0
        w1[:, 4, 5] = 3.0                           # reserve -> reproduce neuron
        b1[:, 5] = -1.5
        w2[:, 5, 7] = 4.0
        b2[:, 5] = 2.0                              # always eat (corpses in cell)
        b2[:, 0] = 0.3 if design == 1 else 1.5     # stay bias (ambusher stays)
        b2[:, 9:] = -5.0                            # no world modification
        # feasibility (E-8): a designed agent at full stomach must be able to afford a same-size child
        assert float(tr[0, T_FRAC]) * self.cfg.stomach >= self.cfg.child_min_body_mult, "apex can never reproduce"
        hz1 = torch.zeros(n, 4, self.NX, NH, device=d)
        hz2 = torch.zeros(n, 4, NH, NO, device=d)
        return tr, ptype, pdir, prange, w1, w2, b1, b2, hz1, hz2

    def _apex_inject(self, isl_idx, k, design):
        """Inject k designed predators into island isl_idx; their body energy is drawn from soil (conserved)."""
        if k <= 0:
            return 0
        d, g = self.dev, self.g2
        tr, pt, pd, pr, w1, w2, b1, b2, h1, h2 = self._apex_genome(k, design)
        E0 = 2.0 * tr[:, T_LOGSIZE].exp().double()
        afford = int(min(k, (self.soil[isl_idx] * 0.5 / E0[0]).floor().item()))
        if afford <= 0:
            return 0
        sl = slice(0, afford)
        ids = torch.arange(self.next_id, self.next_id + afford, device=d)
        self.next_id += afford
        new = self._make(tr[sl], pt[sl], pd[sl], pr[sl], w1[sl], w2[sl], b1[sl], b2[sl], h1[sl], h2[sl],
                         torch.full((afford,), isl_idx, dtype=torch.long, device=d),
                         torch.randint(0, self.W, (afford,), generator=g, device=d),
                         torch.randint(0, self.H, (afford,), generator=g, device=d),
                         E=E0[sl].clone(), gen=torch.zeros(afford, dtype=torch.long, device=d), ids=ids)
        new["designed"] = torch.full((afford,), design, dtype=torch.long, device=d)
        if self.cfg.stoich:
            new["N"] = 1.5 * self.cfg.q_body * tr[sl, T_LOGSIZE].exp().double()
            self.soilN[isl_idx] -= new["N"].sum()
        self.soil[isl_idx] -= new["E"].sum()
        self.A = self._cat(self.A, new)
        return afford

    def _apex_remove(self, mask):
        """Remove designed agents (mask): their bodies become corpses (conserved)."""
        A = self.A
        idx = mask.nonzero().squeeze(1)
        if idx.numel() == 0:
            return
        c = self.cell()[idx]
        self.corpse.view(-1).index_add_(0, c, A["E"][idx])
        self.corpseN.view(-1).index_add_(0, c, A["N"][idx])
        self.A = self._filter(A, ~mask)

    def _apex_manage(self):
        cfg, t = self.cfg, self.t
        if t < cfg.apex_start:
            return
        if t == cfg.apex_start or (cfg.apex == 3 and (t - cfg.apex_start) % cfg.apex_rotate == 0):
            design = 1 if cfg.apex != 3 else 1 + ((t - cfg.apex_start) // cfg.apex_rotate) % 2
            if cfg.apex == 3 and t > cfg.apex_start:
                self._apex_remove(self.A["designed"] > 0)
            self.apex_injected = getattr(self, "apex_injected", 0)
            for i in range(self.I):
                self.apex_injected += self._apex_inject(i, cfg.apex_n, design)
        if cfg.apex == 4 and t > cfg.apex_start and (t - cfg.apex_start) % 500 == 0:
            # DIRECTOR: hold per-step prey mortality from designed predators inside apex_band
            A = self.A
            for i in range(self.I):
                prey = int(((A["isl"] == i) & (A["designed"] == 0)).sum())
                k_i = self._dir_kills[i] if hasattr(self, "_dir_kills") else 0.0
                rate = k_i / max(prey, 1) / 500
                napex = int(((A["isl"] == i) & (A["designed"] > 0)).sum())
                if rate < cfg.apex_band[0]:
                    self._apex_inject(i, max(2, napex // 4), 1)
                elif rate > cfg.apex_band[1] and napex > 0:
                    m = (A["isl"] == i) & (A["designed"] > 0)
                    drop = m.nonzero().squeeze(1)[: max(1, napex // 4)]
                    mask = torch.zeros_like(m)
                    mask[drop] = True
                    self._apex_remove(mask)
                    A = self.A
            self._dir_kills = [0.0] * self.I
        if cfg.apex == 4:
            if not hasattr(self, "_dir_kills"):
                self._dir_kills = [0.0] * self.I
            self._dir_kills_src = self.win["apex_kills"]

    def _think_bd(self, inp, X, hmask):
        """Arms (b) and (d): the main net is a FIXED (non-plastic) reflex path; learning lives only in
        (b) Fo, an outcome-predicting fast memory with a forget gate, or (d) V, a sparse valence module whose
        dopamine-gated output weights bias the eat/move channels."""
        A, cfg = self.A, self.cfg
        n = A["E"].shape[0]
        frozen = (A["abl"] == 1) | (A["abl"] == 4) | torch.full((n,), cfg.ablate in ("freeze", "freeze_F") or
                                                                 not cfg.plastic, device=self.dev)
        h = torch.tanh(torch.bmm(X.unsqueeze(1), A["w1"]).squeeze(1) + A["b1"]) * hmask
        out = torch.bmm(h.unsqueeze(1), A["w2"]).squeeze(1) + A["b2"]
        A["h"] = h
        self._write = None
        if cfg.plast_rule == "outcome":
            # update with the outcome of the previous action: y = (r_{t-1}, pain_{t-1}), stored key k_{t-1}
            y = torch.stack([A["rlast"].float(), A["hurt"]], 1)
            k = A["kprev"]
            err = y - torch.bmm(A["Fo"], k.unsqueeze(2)).squeeze(2)
            beta = (3 * A["traits"][:, T_LOGETA].exp()).clamp(max=1.0) * (~frozen).float()
            dF = beta.view(-1, 1, 1) * err.unsqueeze(2) * k.unsqueeze(1)
            A["Fo"] = (1 - A["phi"] * (~frozen).float()).view(-1, 1, 1) * A["Fo"] + dF
            A["Fo"].clamp_(-cfg.w_clip, cfg.w_clip)
            # key for the action chosen now: [h_t, one-hot(move dir 4) + eat]
            mv = out[:, :5].argmax(1)
            act = torch.stack([(mv == j + 1).float() for j in range(4)] + [(out[:, 5] > 0).float()], 1)
            knew = torch.cat([h, act], 1)
            A["kprev"] = knew
            A["opred"] = torch.bmm(A["Fo"], knew.unsqueeze(2)).squeeze(2)  # read next step as inputs
            self._write = dF.abs().sum((1, 2))
            return out
        # ---- (d) valence module
        delta = (-(A["illnow"] > 0).float() if cfg.rpe_signal == "illness_bin" else
                 -A["illnow"].float() if cfg.rpe_signal == "illness" else (A["rlast"] - A["rbase"]).float())
        if cfg.val_baseline > 0:  # baselined punishment (Rescorla-Wagner): only illness above the running mean teaches
            ill = -delta
            delta = -(ill - A["vbase"][:, 0])
            A["vbase"] = A["vbase"] + cfg.val_baseline * (ill - A["vbase"][:, 0]).unsqueeze(1)
        A["rbase"] = A["rbase"] + (A["rlast"] - A["rbase"]) / cfg.rpe_tau
        eta = A["traits"][:, T_LOGETA].exp() * (~frozen).float()
        dV = (eta * delta).view(-1, 1, 1) * A["EV"]
        A["V"] = (A["V"] + dV).clamp(-cfg.w_clip, cfg.w_clip)
        if cfg.val_decay > 0:  # aversion decay toward baseline 0 (extinction); frozen with plasticity (freeze = no change)
            A["V"] = A["V"] * (1 - cfg.val_decay * (~frozen).float()).view(-1, 1, 1)
        vin =torch.cat([inp[:, 0:1], inp[:, N_OWN:N_OWN + 8:2], inp[:, NI:NI + self.n_extra][:, :7],
                         torch.ones(n, 1, device=self.dev)], 1)
        vin = torch.cat([vin, torch.zeros(n, self.VAL_IN - vin.shape[1], device=self.dev)], 1)[:, :self.VAL_IN]
        kc = torch.relu(torch.bmm(vin.unsqueeze(1), A["Pv"]).squeeze(1))
        thr = kc.topk(cfg.valence_wta, dim=1).values[:, -1:]
        kc = kc * (kc >= thr).float()  # k-winners-take-all (sparse code)
        bias = torch.bmm(kc.unsqueeze(1), A["V"]).squeeze(1)  # (n, 5): eat + 4 moves
        if cfg.val_hunger_g > 0:  # hunger-gated valence (homeostatic RL; Keramati & Gutkin 2014): hunger overrides
            body = A["traits"][:, T_LOGSIZE].exp().double()  # a learned aversion and forces resampling
            stomach = cfg.stomach * (1 + 0.5 * self.counts()[:, P_FAT].double()) * body
            hunger = (1 - (A["E"] - body) / (stomach - body)).clamp(0, 1).float()  # 1 - reserve / reserve capacity
            bias = bias * (1 - cfg.val_hunger_g * hunger).unsqueeze(1)
        out = out.clone()
        out[:, 5] = out[:, 5] + bias[:, 0]
        out[:, 1:5] = out[:, 1:5] + bias[:, 1:5]
        mv = out[:, :5].argmax(1)
        act = torch.stack([(out[:, 5] > 0).float()] + [(mv == j + 1).float() for j in range(4)], 1)
        if cfg.val_elig == "food":  # food-bound eligibility: the bitten food's KC code, nothing for moves
            bite = act[:, 0:1] > 0
            ev_eat = torch.where(bite, kc, cfg.rpe_lambda * A["EV"][:, :, 0])
            A["EV"] = torch.cat([ev_eat.unsqueeze(2), torch.zeros_like(A["EV"][:, :, 1:])], 2)
        else:
            A["EV"] = cfg.rpe_lambda * A["EV"] + kc.unsqueeze(2) * act.unsqueeze(1)
        self._write = dV.abs().sum((1, 2))
        return out

    def _brain_flops(self, hmask):
        """Compute-proportional brain work per agent this step (FLOP-units): connections used by active neurons
        (nonzero w1 into and w2 out of active hidden units), + plasticity writes (synapses with a nonzero plasticity
        coefficient on active units, if plastic and not frozen; for the valence module its V entries instead), +
        module evaluations (valence KC projection), + leaky integration (one op per active unit)."""
        A, cfg = self.A, self.cfg
        n = hmask.shape[0]
        act = hmask
        fl = ((A["w1"] != 0).float() * act.unsqueeze(1)).sum((1, 2)) + ((A["w2"] != 0).float() * act.unsqueeze(2)).sum((1, 2))
        frozen = (A["abl"] == 1) | (A["abl"] == 4) | torch.full((n,), cfg.ablate in ("freeze", "freeze_F") or
                                                                 not cfg.plastic, device=self.dev)
        if cfg.plast_rule == "valence":
            K = cfg.valence_k
            fl = fl + self.VAL_IN * K + K * 5 + (~frozen).float() * (K * 5)
        elif cfg.plast_rule not in ("none",):
            p1 = ((A["hebb1"].abs().sum(1) > 0).float() * act.unsqueeze(1)).sum((1, 2))
            p2 = ((A["hebb2"].abs().sum(1) > 0).float() * act.unsqueeze(2)).sum((1, 2))
            fl = fl + (~frozen).float() * (p1 + p2)
        if cfg.leak != "none":
            fl = fl + act.sum(1)
        return fl

    def _leaky(self, h_new, hmask):
        cfg, A = self.cfg, self.A
        if cfg.leak == "none":
            return h_new
        tau = A["tau"][:, :1].expand_as(A["tau"]) if cfg.leak == "homo" else A["tau"]
        if cfg.leak == "ltc":  # liquid time constant (Hasani et al. 2021, CfC-style): input-dependent integration speed
            alpha = torch.sigmoid(tau + cfg.ltc_gain * h_new.abs())
        else:
            alpha = torch.sigmoid(tau)
        self._leak_load = ((1 - alpha) * hmask).sum(1)
        return (1 - alpha) * A["h"] + alpha * h_new

    # ---------------------------------------------------------------- step
    def _to_soil(self, isl, amount):
        self.soil.index_add_(0, isl, amount)

    def _isl_sum(self, idx, v):
        return torch.zeros(self.I, dtype=torch.float64, device=self.dev).index_add_(0, idx, v.double()).float()

    def step(self):
        cfg, d, g = self.cfg, self.dev, self.g
        A = self.A
        W, H = self.W, self.H
        n = A["E"].shape[0]
        win = self.win
        if n == 0:
            self._environment()
            self.t += 1
            return
        win["steps"] += 1
        if cfg.stephens and self.t > 0:
            sth = getattr(self, "_stT_host", None)
            if sth is None or sth[0] is not self.stT or sth[1] != self.stT._version:
                sth = self._stT_host = (self.stT, self.stT._version, self.stT.tolist())
            if any(self.t % T_ == 0 for T_ in sth[2]):  # host-side check (was a device .any() sync per step)
                self._st_new_epoch((self.t % self.stT) == 0)
        if cfg.newsense_at >= 0 and self.t == cfg.newsense_at:
            self._introduce_sense()
            A = self.A
        if cfg.ladder_groups and tuple(sorted(cfg.ladder_groups)) != self.cur_groups:
            self._apply_ladder()
        if cfg.apex:
            self._apex_manage()
            A = self.A
            n = A["E"].shape[0]
        tr = A["traits"]
        size = tr[:, T_LOGSIZE].exp()
        body = size.double()
        cnt = self.counts().float()
        speed = (tr[:, T_SPEED] + 0.15 * cnt[:, P_FIN]).clamp(0, 1)
        diet = tr[:, T_DIET].double()
        dd = diet
        mouthf = (1 - 0.5 ** (1 + cnt[:, P_MOUTH])).double() / 0.75
        jawf = (1 - 0.5 ** (1 + cnt[:, P_JAW])).double() / 0.75
        plant_eff = (cfg.eff_lo + (cfg.eff_hi - cfg.eff_lo) * (1 - dd) * mouthf).clamp(0, 0.95)
        meat_eff = (cfg.eff_lo + (cfg.eff_hi - cfg.eff_lo) * dd * jawf).clamp(0, 0.95)
        stomach = cfg.stomach * (1 + 0.5 * cnt[:, P_FAT]).double() * body

        out = self._think(self._sense(size))
        move = out[:, :5].argmax(1)
        juv_on = cfg.juv_period > 0 and self.t >= cfg.juv_start  # establishment phase: off before juv_start
        if juv_on:  # Exp J juvenile period
            juvJ = A["age"] < cfg.juv_period
            explore = juvJ & (torch.rand(n, generator=self.g2, device=d) < cfg.juv_eps)
            move = torch.where(explore, torch.randint(1, 5, (n,), generator=self.g2, device=d), move)
        else:
            juvJ = None
        eat = out[:, 5] > 0
        if cfg.oracle_tag >= 0:  # r9 block-level oracle comparator
            cell = (A["isl"], A["x"], A["y"])
            orc = self.ptype_map[cell].long() == self.st_good[cell].long()
            eat = torch.where(A["tag"] == cfg.oracle_tag, orc, eat)
        if cfg.refuse_tag >= 0 and cfg.refuse_p > 0:  # r9 refusal-rate-matched no-information comparator
            if not hasattr(self, "_gref"):
                self._gref = torch.Generator(device=d).manual_seed(cfg.seed + 777)
            rr = torch.rand(n, generator=self._gref, device=d) < cfg.refuse_p
            eat = eat & ~((A["tag"] == cfg.refuse_tag) & rr)
        attack = out[:, 6] > 0
        repro = out[:, 7] > 0
        wm = cfg.world_mod
        mark0, mark1 = (out[:, 9] > 0) & wm, (out[:, 10] > 0) & wm
        A["lastmv"] = move
        A["lasteat"] = eat.float()
        rfood = torch.zeros(n, dtype=torch.float64, device=d)  # food energy assimilated this step (rpe reward)
        deposit, build = (out[:, 11] > 0) & wm, (out[:, 12] > 0) & wm
        code = move * 8 + eat.long() * 4 + attack.long() * 2 + repro.long()
        A["trace"] = torch.cat([A["trace"][:, 1:], code.to(torch.uint8).unsqueeze(1)], 1)

        # movement (walls block entry)
        moving = (move != 0) & (torch.rand(n, generator=g, device=d) < speed)
        mv = self._dirs[move] * moving.unsqueeze(1).long()
        nx, ny = (A["x"] + mv[:, 0]) % W, (A["y"] + mv[:, 1]) % H
        if wm:
            ncell = (A["isl"] * W + nx) * H + ny
            blocked = self.wall.view(-1)[ncell] >= cfg.wall_block
            if cfg.mod_protect:
                blocked = blocked & (self.wall_tag.view(-1)[ncell] != A["tag"])
            moving = moving & ~blocked
            nx = torch.where(blocked, A["x"], nx)
            ny = torch.where(blocked, A["y"], ny)
        if cfg.eat_here:
            self._pending_move = (nx, ny)  # applied after eating (E-25)
        else:
            A["x"], A["y"] = nx, ny
        A["n_move"] += moving.float()

        # metabolism: body, parts, senses, brain, wiring, actions -> soil
        nparts = (A["ptype"] > 0).sum(1).float()
        is_sensor = ((A["ptype"] >= P_EYE_PLANT) & (A["ptype"] <= P_EYE_STRUCT)) | (A["ptype"] == P_EYE_QUAL)
        sense_r = (A["prange"] * is_sensor.float()).sum(1)
        if cfg.juv_grace > 0:
            juv = A["novel"] & (A["age"] < cfg.juv_grace)
        else:
            juv = torch.zeros(n, dtype=torch.bool, device=d)
        upkeep_on = (~juv).float()
        wcost = cfg.plast_cost * self._write if (cfg.plast_cost > 0 and self._write is not None) else 0.0
        if cfg.leak != "none" and cfg.leak_cost > 0:
            wcost = wcost + cfg.leak_cost * self._leak_load
        base_metab = cfg.metab_base * size.pow(0.75)
        if self._flops is not None:
            brainE = (cfg.flop_cost * self._flops).double()
            win["flops"] = win.get("flops", torch.zeros(self.I, device=d)) + self._isl_sum(A["isl"], self._flops)
            win["flop_n"] = win.get("flop_n", torch.zeros(self.I, device=d)) + self._isl_sum(A["isl"], torch.ones_like(self._flops))
            win["brainE"] = win.get("brainE", torch.zeros(self.I, device=d)) + self._isl_sum(A["isl"], brainE)
            win["metabE"] = win.get("metabE", torch.zeros(self.I, device=d)) + self._isl_sum(A["isl"], base_metab)
        if cfg.eta_cost > 0:  # Exp R plasticity cost
            if cfg.eta_cost_h:
                ck = 1.0
                if cfg.eta_cost_k:  # C1 costed one-shot
                    kk_ = A["hebb2"][:, 1, 0, 5].clamp_min(0)
                    if cfg.eta_cost_k == "k1":
                        ck = 1.0 + kk_
                    elif cfg.eta_cost_k == "knov":
                        ck = 1.0 + kk_ * (1.0 / (1.0 + A["rwf"])).mean(1)
                    else:
                        raise ValueError(cfg.eta_cost_k)
                base_metab = base_metab + cfg.eta_cost * tr[:, T_LOGETA].exp() * A["hebb2"][:, 0, 0, 5].abs() * ck
            else:
                base_metab = base_metab + cfg.eta_cost * tr[:, T_LOGETA].exp()
        if juvJ is not None:
            base_metab = torch.where(juvJ, 0.5 * base_metab, base_metab)  # reduced cost, not energy creation
        cost = (base_metab + cfg.part_cost * size * nparts * upkeep_on
                + cfg.sense_cost * sense_r * upkeep_on
                + cfg.brain_cost * tr[:, T_NH].round() + cfg.wire_cost * A["wiring"]
                + cfg.move_cost * size * moving.float() + cfg.attack_cost * size * attack.float()
                + cfg.mark_cost * (mark0.float() + mark1.float()) + wcost).double()
        if cfg.flop_cost > 0:  # compute costs energy, paid into the soil like all upkeep (conserved)
            cost = cost + cfg.flop_cost * self._flops.double()
        if cfg.apex == 2:
            cost = torch.where(A["designed"] > 0, cost * cfg.apex_cost_mult, cost)
        cost = torch.minimum(cost, A["E"])
        A["E"] -= cost
        self._to_soil(A["isl"], cost)

        c = self.cell()
        dead = torch.zeros(n, dtype=torch.bool, device=d)
        A["hurt"].zero_()
        isl_a = A["isl"]

        # attack. Masked formulation: one host sync (number of attackers with a co-occupant, which sizes the RNG
        # draws exactly as before); everything else is computed over all agents with zero contributions from
        # non-participants (adding exact zeros leaves every float sum bit-identical on CPU).
        A["n_att"] += attack.float()
        counts = torch.zeros(self.C, dtype=torch.long, device=d).index_add_(0, c, torch.ones_like(c))  # == bincount
        att_idx = (attack & (counts[c] >= 2)).nonzero().squeeze(1)  # SYNC
        na = att_idx.numel()
        if na > 0:
            order = torch.argsort(c)
            start = counts.cumsum(0) - counts
            rank = torch.empty_like(order)
            rank[order] = torch.arange(n, device=d)
            ca = c[att_idx]
            cntc = counts[ca]
            r = (torch.rand(na, generator=g, device=d) * (cntc - 1).float()).long()
            r = torch.minimum(r, cntc - 2)
            r = r + (r >= rank[att_idx] - start[ca]).long()
            tgt = order[start[ca] + r]
            att_s = tr[att_idx, T_LOGSIZE] + cfg.part_attack * cnt[att_idx, P_SPIKE]
            def_s = tr[tgt, T_LOGSIZE] + cfg.part_attack * cnt[tgt, P_ARMOR]
            p = torch.sigmoid(cfg.attack_steep * (att_s - def_s) + cfg.attack_bias)
            won = torch.rand(na, generator=g, device=d) < p
            if cfg.juv_grace > 0:
                won = won & ~juv[tgt]
            if juvJ is not None:
                won = won & ~juvJ[tgt]  # juveniles are protected
            A["hurt"][tgt] = 1.0
            dead = torch.zeros(n, dtype=torch.long, device=d).index_add_(0, tgt, won.long()) > 0
            if cfg.apex:  # (rare path: keeps the original host-side bookkeeping)
                killers, victims = att_idx[won], tgt[won]
                if victims.numel() > 0:
                    ak = (A["designed"][killers] > 0) & (A["designed"][victims] == 0)
                    akk = self._isl_sum(A["isl"][victims], ak.double())
                    win["apex_kills"] += akk
                    if cfg.apex == 4 and hasattr(self, "_dir_kills"):
                        for ii in range(self.I):
                            self._dir_kills[ii] += float(akk[ii])
            dc = self.diet_class()
            kk = isl_a[att_idx] * 9 + dc[att_idx] * 3 + dc[tgt]
            win["kills"] += torch.zeros(self.I * 9, dtype=torch.long, device=d).index_add_(
                0, kk, won.long()).view(self.I, 3, 3).float()
            win["killed"] += torch.zeros(self.I, device=d).index_add_(0, isl_a, dead.float())
            zE = torch.zeros_like(A["E"])
            Ev = torch.where(dead, A["E"], zE)
            Nv = torch.where(dead, A["N"], zE)
            if cfg.kill_feed > 0:
                # owner = the last winning attacker (largest index) of each victim, as owner[victims] = killers did
                owner = torch.full((n,), -1, dtype=torch.long, device=d).scatter_reduce_(
                    0, tgt, torch.where(won, att_idx, torch.full_like(att_idx, -1)), "amax")
                kc = owner.clamp_min(0)
                valid = dead & (owner >= 0) & ~dead[kc]
                room_k = (stomach[kc] - A["E"][kc]).clamp_min(0)
                take = torch.where(valid, torch.minimum(cfg.kill_feed * Ev, room_k), zE)
                gain = take * meat_eff[kc]
                A["E"].index_add_(0, kc, gain)
                rfood.index_add_(0, kc, gain)
                self._to_soil(isl_a[kc], take - gain)
                Ev = Ev - take
                if cfg.stoich:
                    tN = take / A["E"].clamp_min(1e-12) * Nv
                    A["N"].index_add_(0, kc, tN)
                    Nv = Nv - tN
                A["in_meat"].index_add_(0, kc, gain.float())
                win["meat_in"] += self._isl_sum(isl_a[kc], gain)
            self.corpse.view(-1).index_add_(0, c, Ev)
            self.corpseN.view(-1).index_add_(0, c, Nv)
            A["E"].masked_fill_(dead, 0.0)
            A["N"].masked_fill_(dead, 0.0)

        # eating
        alive = ~dead
        room = (stomach - A["E"]).clamp_min(0)
        if cfg.stoich:
            demand = (cfg.bite * size).double() * (eat & alive).double()
        else:
            demand = torch.minimum((cfg.bite * size).double(), room) * (eat & alive).double()
        pools = [(self.plant.view(-1), plant_eff, "in_plant", "plant_in"), (self.corpse.view(-1), meat_eff, "in_meat", "meat_in")]
        npool = {"in_plant": self.plantN.view(-1), "in_meat": self.corpseN.view(-1)}
        if wm:
            pools.append((self.cache.view(-1), torch.full_like(dd, cfg.cache_eff), "in_cache", "cache_in"))
        for pool, eff, key, wk in pools:
            dem = demand
            if key == "in_cache" and cfg.mod_protect:
                dem = demand * (self.cache_tag.view(-1)[c] == A["tag"]).double()
            tot_dem = torch.zeros(self.C, dtype=torch.float64, device=d).index_add_(0, c, dem)
            avail = pool.clamp_min(0)
            factor = torch.where(tot_dem > 0, torch.minimum(torch.ones_like(avail), avail / tot_dem.clamp_min(1e-300)),
                                 torch.zeros_like(avail))
            take = dem * factor[c]
            if cfg.stoich and key in npool:
                ratio = (npool[key] / pool.clamp_min(1e-12))[c]
                ratio = torch.where(pool[c] > 1e-12, ratio, torch.zeros_like(ratio))
                tN = take * ratio
                npool[key].index_add_(0, c, -tN)
                A["N"] += tN
            pool.index_add_(0, c, -take)
            if cfg.io_lastbite and key == "in_plant" and cfg.stephens:
                tsign = (1 - 2 * self.ptype_map.view(-1)[c]).float()
                A["lastbite"] = torch.where(take > 0, tsign, torch.zeros_like(tsign))
            if cfg.stephens and key == "in_plant" and cfg.st_delay:
                # R2: mimicry: the bite tastes the same (nutrient part identical); the toxin is booked as a debt
                # that comes due U[st_delay_lo, st_delay_hi] steps later (Exp J: U[5,10]); energy stays in the body until then
                # (conservation trivial). Net of a bad bite = take*(eff - st_tox) ~ -0.2*take at eff 0.85, tox 1.05: mildly
                # net-negative, NOT lethal per bite (E-31)
                good = self.quality.view(-1)[c]
                gain = take * eff
                tox = (take * self.stTox[A["isl"]] * (~good).double())
                if cfg.st_cost_now:  # C2: energy cost now (clamped as in the immediate branch); signal still delayed
                    gain = torch.maximum(gain - tox, -A["E"])
                    self.win["tox_loss"] += self._isl_sum(A["isl"], (take * eff - gain))
                if bool((tox > 0).any()):
                    dly = torch.randint(cfg.st_delay_lo, cfg.st_delay_hi + 1, (n,), generator=self.g2, device=d)
                    slot = (self.t + dly) % 21
                    A["illbuf"].scatter_add_(1, slot.view(-1, 1), tox.view(-1, 1))
                self.win["good_frac"] += self._isl_sum(A["isl"], take * good.double())
                self.win["plant_take"] += self._isl_sum(A["isl"], take)
            elif cfg.stephens and key == "in_plant":
                good = self.quality.view(-1)[c]
                eff = torch.where(good, eff, -self.stTox[A["isl"]])
                gain = torch.maximum(take * eff, -A["E"])  # a loss can't exceed what the agent has
                self.win["tox_loss"] += self._isl_sum(A["isl"], (-gain).clamp_min(0))
                self.win["good_frac"] += self._isl_sum(A["isl"], take * good.double())
                self.win["plant_take"] += self._isl_sum(A["isl"], take)
            else:
                gain = take * eff
            A["E"] += gain
            rfood += gain
            self._to_soil(A["isl"], take - gain)
            A[key] += gain.float()
            win[wk] += self._isl_sum(A["isl"], gain)

        if cfg.st_delay:
            slot = self.t % 21
            due = A["illbuf"][:, slot].clone()
            A["illbuf"][:, slot] = 0.0
            if cfg.st_cost_now:  # C2: the debt was paid at the bite; only the signal arrives now
                A["illnow"] = due * alive.double()
            else:
                onset = torch.minimum(due, A["E"]) * alive.double()
                A["E"] -= onset
                self._to_soil(A["isl"], onset)
                A["illnow"] = onset
                rfood = rfood - onset  # rpe: the toxin enters the reward at onset
                self.win["tox_loss"] += self._isl_sum(A["isl"], onset)
        A["rlast"] = rfood
        if cfg.stoich:
            over = (A["E"] - stomach).clamp_min(0)  # carbon overflow (eaten for N) -> soil
            A["E"] -= over
            self._to_soil(A["isl"], over)
            capN = 4 * cfg.q_body * body
            exN = (A["N"] - capN).clamp_min(0) + A["N"] * cfg.n_turnover
            A["N"] -= exN
            self.soilN.index_add_(0, A["isl"], exN)
        # world modification
        if wm:
            for k, mk in enumerate((mark0, mark1)):  # masked (no sync): non-markers add exact zeros
                mkf = (mk & alive).float()
                self.marker[k].view(-1).index_add_(0, c, mkf)
                win["marks"] += torch.zeros(self.I, device=d).index_add_(0, A["isl"], mkf)
            self.marker.clamp_(max=5.0)
            spare = (A["E"] - 1.5 * body).clamp_min(0)
            dep = deposit & alive & (spare > 0)
            if cfg.mod_protect:
                ct = self.cache_tag.view(-1)[c]
                dep = dep & ((self.cache.view(-1)[c] < 1e-6) | (ct == A["tag"]))
                self.cache_tag.view(-1)[c[dep]] = A["tag"][dep]
            if True:  # (was `if dep.any()`: amt is exactly 0 where dep is False, so the update is identical)
                amt = torch.minimum((cfg.deposit_amt * size).double(), spare) * dep.double()
                A["E"] -= amt
                self.cache.view(-1).index_add_(0, c, amt)
                spare = spare - amt
                win["deposits"] += self._isl_sum(A["isl"], amt)
            bld = build & alive & (spare > 0)
            if cfg.mod_protect:
                wt = self.wall_tag.view(-1)[c]
                bld = bld & ((self.wall.view(-1)[c] < 1e-6) | (wt == A["tag"]))
                self.wall_tag.view(-1)[c[bld]] = A["tag"][bld]
            if True:  # (was `if bld.any()`; see deposits)
                room_w = (1.0 - self.wall.view(-1)[c]).clamp_min(0)
                amt = torch.minimum(torch.minimum((cfg.build_amt * size).double(), spare), room_w) * bld.double()
                A["E"] -= amt
                self.wall.view(-1).index_add_(0, c, amt)
                win["builds"] += self._isl_sum(A["isl"], amt)

        # reproduction. Children are built for every candidate (same RNG draws as before); the ones that fail
        # `ok` are dropped at the compaction below, and all parent-side updates are masked by ok (exact zeros).
        child, ok = None, None
        cand = ((repro & alive & ~juvJ) if juvJ is not None else (repro & alive)).nonzero().squeeze(1)  # SYNC
        if cand.numel() > 0 and n < cfg.max_agents:
            cand = cand[: max(0, cfg.max_agents - n)]
            box = {}

            def accept(ctraits):  # the viability test, evaluated inside _mutate on the final child traits
                csize = ctraits[:, T_LOGSIZE].exp().double()
                cE = A["E"][cand] * tr[cand, T_FRAC].double()
                fee = cfg.repro_fixed_cost * csize
                ok = (cE >= cfg.child_min_body_mult * csize) & (A["E"][cand] - cE - fee >= 1.1 * body[cand])
                if juv_on and cfg.juv_prov > 0:  # provisioning: parent transfers extra energy (conserved)
                    prov = cfg.juv_prov * csize
                    ok = ok & (A["E"][cand] - cE - prov - fee >= 1.1 * body[cand])
                    cE = cE + prov
                if cfg.stoich:
                    cN = cfg.q_body * csize
                    okN = A["N"][cand] - cN >= cfg.q_body * body[cand]
                    self.win["n_blocked"] += self._isl_sum(A["isl"][cand], (ok & ~okN).double())
                    ok = ok & okN
                    box["cN"] = cN
                box["cE"], box["fee"] = cE, fee
                return ok

            child, ok = self._mutate(cand, accept)  # child: accepted rows only (RNG draws as for all cand)
            cE, fee = box["cE"], box["fee"]
            oki = torch.nonzero_static(ok, size=child["E"].shape[0]).squeeze(1)
            zc = torch.zeros_like(cE)
            pisl = A["isl"][cand]
            A["E"].index_add_(0, cand, torch.where(ok, -(cE + fee), zc))
            self._to_soil(pisl, torch.where(ok, fee, zc))
            child["E"] = cE[oki]
            if cfg.stoich:
                cN = box["cN"]
                A["N"].index_add_(0, cand, torch.where(ok, -cN, zc))
                child["N"] = cN[oki]
            okf = ok.float()
            for key in ("dup", "denovo", "dele"):
                win[key] += self._isl_sum(pisl, self._last_ops[key] * okf)
            win["births"] += torch.zeros(self.I, device=d).index_add_(0, pisl, okf)
            win["parent_age"] += torch.zeros(self.I, device=d).index_add_(
                0, pisl, torch.where(ok, A["age"][cand].float(), torch.zeros_like(okf)))

        if cfg.eat_here:
            A["x"], A["y"] = self._pending_move
        # starvation (masked, no sync)
        starve = alive & (A["E"] < body)
        win["starve"] += torch.zeros(self.I, device=d).index_add_(0, isl_a, starve.float())
        zE = torch.zeros_like(A["E"])
        self.corpse.view(-1).index_add_(0, c, torch.where(starve, A["E"], zE))
        self.corpseN.view(-1).index_add_(0, c, torch.where(starve, A["N"], zE))
        A["E"].masked_fill_(starve, 0.0)
        A["N"].masked_fill_(starve, 0.0)
        dead = dead | starve

        ddx = (A["x"] - A["bx"]).abs()
        ddy = (A["y"] - A["by"]).abs()
        ddx, ddy = torch.minimum(ddx, W - ddx), torch.minimum(ddy, H - ddy)
        zl = torch.zeros_like(ddx)
        win["disp"] += self._isl_sum(isl_a, torch.where(dead, ddx + ddy, zl))
        win["death_age"] += self._isl_sum(isl_a, torch.where(dead, A["age"], zl))
        win["deaths"] += torch.zeros(self.I, device=d).index_add_(0, isl_a, dead.float())
        A["age"] += 1
        self._commit(~dead, child)  # == _cat(_filter(A, ~dead), child); one SYNC
        self._environment()
        self.t += 1
        if cfg.mig_interval > 0 and self.t % cfg.mig_interval == 0:
            self._migrate()
        if self.t % cfg.check_every == 0:
            self.check_conservation()

    def _mutate(self, idx, accept=None):
        """Children of parents idx. With accept=None: the full child dict (one row per parent), as before.
        With accept(traits) -> bool mask: returns (child, ok) where child holds only the accepted rows.
        Every RNG draw keeps its full size and order either way (the random stream is unchanged), but the large
        genome arrays (w1, w2, b1, b2, hebb1, hebb2: ~27 KB/child) are only gathered/built for accepted rows.
        Most candidates are rejected (energy), so this removes the dominant transient VRAM peak."""
        A, cfg, g, d = self.A, self.cfg, self.g, self.dev
        m = idx.numel()
        rn = self._rn
        gidx = idx
        if cfg.neutral_shadow and m > 0:  # genome donor uniformly random among the parent's island-mates
            isl_all = A["isl"]
            order = torch.argsort(isl_all)
            cnt = torch.bincount(isl_all, minlength=self.I)
            start = cnt.cumsum(0) - cnt
            pi = isl_all[idx]
            r = (torch.rand(m, generator=self.g2, device=d) * cnt[pi].float()).long().clamp(max=(cnt[pi] - 1).clamp_min(0))
            gidx = order[start[pi] + r]
        lo, hi = self._tlo, self._thi
        sexm = None
        if cfg.sex and m > 0:  # S: random island-mate; per-trait and per-hidden-unit coins (g2 stream)
            isl_all = A["isl"]
            order = torch.argsort(isl_all)
            cnt = torch.bincount(isl_all, minlength=self.I)
            start = cnt.cumsum(0) - cnt
            pi = isl_all[idx]
            r = (torch.rand(m, generator=self.g2, device=d) * cnt[pi].float()).long().clamp(max=(cnt[pi] - 1).clamp_min(0))
            gmate = order[start[pi] + r]
            tcoin = torch.rand(m, NT, generator=self.g2, device=d) < 0.5
            ucoin = torch.rand(m, NH, generator=self.g2, device=d) < 0.5
            pcoin = torch.rand(m, generator=self.g2, device=d) < 0.5
            sexm = (gmate, ucoin, pcoin)
            traits = torch.where(tcoin, A["traits"][gidx], A["traits"][gmate]) + rn(m, NT) * self._const_mut_traits()
        else:
            traits = A["traits"][gidx] + rn(m, NT) * self._const_mut_traits()
        traits = torch.max(torch.min(traits, hi), lo)
        traits_mut = traits  # (rezero uses the mutated traits, before the apex fixed-script pick below)
        fx = None
        if cfg.apex and not cfg.apex_evolve:  # designed agents' children are exact clones (pick parent genome)
            fx = A["designed"][idx] > 0
            if fx.any():
                traits = torch.where(fx.view(-1, 1), A["traits"][idx], traits)
            else:
                fx = None
        if accept is not None:
            okm = accept(traits)  # sees the final child traits, as `ok` did when computed after _mutate
            ms = int(okm.sum())  # SYNC (size of the accepted subset)
            sub = torch.nonzero_static(okm, size=ms).squeeze(1)
        else:
            okm, ms, sub = None, m, None
        gsub = gidx if sub is None else gidx[sub]  # genome rows of the materialised children
        if cfg.mut_loci_frac < 1.0:
            def mz(*shape):  # sparse, larger-step mutation: only a fraction of loci change per birth
                keep = (torch.rand(*shape, generator=g, device=d) < cfg.mut_loci_frac).float()
                return cfg.mut_loci_scale * keep * rn(*shape)
        else:
            mz = rn

        def big(key, scale, *shape):  # == A[key][gidx] + scale * mz(m, *shape), rows of the subset only
            noise = mz(m, *shape)  # full-size draw (RNG stream unchanged)
            if sub is not None:
                noise = noise[sub]
            if sexm is not None and key != "b2":  # S: whole hidden units from the parent or the mate
                gm_, u_ = (sexm[0], sexm[1]) if sub is None else (sexm[0][sub], sexm[1][sub])
                shp = {"w1i": (-1, 1, NH), "w2i": (-1, NH, 1), "b1": (-1, NH), "hebb1": (-1, 1, 1, NH),
                       "hebb2": (-1, 1, NH, 1)}[key]
                base = torch.where(u_.view(*shp), A[key][gsub], A[key][gm_])
                return base.add_(noise.mul_(scale))
            return A[key][gsub].add_(noise.mul_(scale))  # base + scale*noise (IEEE add/mul commute)

        w1 = big("w1i", cfg.mut_w, self.NX, NH)
        w2 = big("w2i", cfg.mut_w, NH, NO)
        b1 = big("b1", cfg.mut_w, NH)
        b2 = big("b2", cfg.mut_w, NO)
        h1 = big("hebb1", cfg.mut_hebb, 4, self.NX, NH)
        h2 = big("hebb2", cfg.mut_hebb, 4, NH, NO)
        if cfg.rezero_units:
            # S-4 fix: units switched on at this birth (inactive in the parent) start from zero in/out weights,
            # so genes that drifted while the unit was masked can't inject noise when it reactivates
            nh_p = A["traits"][gsub, T_NH].round()
            nh_c = (traits_mut if sub is None else traits_mut[sub])[:, T_NH].round()
            j = torch.arange(NH, device=d).view(1, NH)
            newu = (j >= nh_p.view(-1, 1)) & (j < nh_c.view(-1, 1))  # (ms, NH)
            # (was gated by `if newu.any()`: x * 1.0 == x exactly, so applying the mask always is identical)
            keep = (~newu).float()
            w1 = w1 * keep.unsqueeze(1)
            w2 = w2 * keep.unsqueeze(2)
            b1 = b1 * keep
            h1 = h1 * keep.view(ms, 1, 1, NH)
            h2 = h2 * keep.view(ms, 1, NH, 1)
            w1[:, self.NI:, :] = w1[:, self.NI:, :] * keep.unsqueeze(2)  # recurrent rows from the new unit too
            h1[:, :, self.NI:, :] = h1[:, :, self.NI:, :] * keep.view(ms, 1, NH, 1)
        ptype = A["ptype"][gidx].clone()
        tau = A["tau"][gidx].clone()
        if sexm is not None:
            tau = torch.where(sexm[1], tau, A["tau"][sexm[0]])
        if cfg.leak != "none":
            tau = tau + 0.3 * self._rn(m, NH)
        pdir = A["pdir"][gidx].clone()
        prange = (A["prange"][gidx] + cfg.mut_range * rn(m, M)).clamp(1.0, 6.0)
        ops = dict(dup=torch.zeros(m, device=d), denovo=torch.zeros(m, device=d), dele=torch.zeros(m, device=d))
        novel = torch.zeros(m, dtype=torch.bool, device=d)
        if cfg.evo_body and m > 0:
            ar = torch.arange(m, device=d)
            # sensor rotation (drift of direction)
            rot = torch.rand(m, M, generator=g, device=d) < cfg.p_rotate
            pdir = torch.where(rot, (pdir + torch.randint(1, 4, (m, M), generator=g, device=d)) % 4, pdir)
            # pick a random empty slot and a random filled slot per child (via random scores)
            sc = torch.rand(m, M, generator=g, device=d)
            empty = ptype == 0
            has_empty = empty.any(1)
            has_full = (~empty).any(1)
            j_empty = torch.where(empty, sc, torch.full_like(sc, -1)).argmax(1)
            j_full = torch.where(~empty, sc, torch.full_like(sc, -1)).argmax(1)
            u = torch.rand(m, generator=g, device=d)
            add = (u < cfg.p_innov) & has_empty
            if cfg.innov_mode == "dup":
                is_dup = add & has_full
                is_new = torch.zeros_like(add)
            elif cfg.innov_mode == "denovo":
                is_dup = torch.zeros_like(add)
                is_new = add
            else:
                coin = torch.rand(m, generator=g, device=d) < 0.5
                is_dup, is_new = add & coin & has_full, add & ~coin
            # duplication: copy part + its brain wiring (input rows of that slot) into the empty slot
            # (masked over all children: rows that don't duplicate rewrite their own values -> no host sync)
            je, jf = j_empty, j_full
            dm = is_dup
            ptype[ar, je] = torch.where(dm, ptype[ar, jf], ptype[ar, je])
            pdir[ar, je] = torch.where(dm, pdir[ar, jf], pdir[ar, je])
            prange[ar, je] = torch.where(dm, prange[ar, jf], prange[ar, je])
            if sub is None:
                ars, jes, jfs, dms = ar, je, jf, dm
            else:
                ars, jes, jfs, dms = torch.arange(ms, device=d), je[sub], jf[sub], dm[sub]
            dm2, dm3 = dms.view(-1, 1), dms.view(-1, 1, 1)
            for off in (0, 1):
                re_, rf_ = N_OWN + 2 * jes + off, N_OWN + 2 * jfs + off
                if cfg.dup_neutral:
                    w1[ars, rf_] = torch.where(dm2, 0.5 * w1[ars, rf_], w1[ars, rf_])
                w1[ars, re_] = torch.where(dm2, w1[ars, rf_], w1[ars, re_])
                h1[ars, :, re_] = torch.where(dm3, h1[ars, :, rf_], h1[ars, :, re_])
            # de novo: draws sized by all is_new rows; written into the materialised (accepted) rows only
            if sub is None:
                nk = int(is_new.sum())  # SYNC (sizes the de novo RNG draws)
                nks = nk
            else:
                nk, nks = (int(v) for v in torch.stack([is_new.sum(), (is_new & okm).sum()]).tolist())  # SYNC
            if nk > 0:
                k = torch.nonzero_static(is_new, size=nk).squeeze(1)
                je = j_empty[k]
                ptype[k, je] = torch.randint(1, NPT_DENOVO, (nk,), generator=g, device=d)
                pdir[k, je] = torch.randint(0, 4, (nk,), generator=g, device=d)
                prange[k, je] = 1 + 5 * torch.rand(nk, generator=g, device=d)
                if sub is None:
                    kr, sel = k, None
                else:  # accepted de novo rows: their position in the subset and in the draw
                    pos = torch.cumsum(okm.long(), 0) - 1
                    kk = torch.nonzero_static(is_new & okm, size=nks).squeeze(1)
                    kr = pos[kk]
                    sel = (torch.cumsum(is_new.long(), 0) - 1)[kk]
                jer = j_empty[k] if sel is None else j_empty[kk]
                for off in (0, 1):
                    re_ = N_OWN + 2 * jer + off
                    v1 = 0.3 * rn(nk, NH)
                    vh = 0.01 * rn(nk, 4, NH)
                    if nks:
                        w1[kr, re_] = v1 if sel is None else v1[sel]
                        h1[kr, :, re_] = vh if sel is None else vh[sel]
            dele = (torch.rand(m, generator=g, device=d) < cfg.p_delete) & has_full & ~add
            ptype[ar, j_full] = torch.where(dele, torch.zeros_like(j_full), ptype[ar, j_full])
            ops = dict(dup=is_dup.float(), denovo=is_new.float(), dele=dele.float())
            novel = is_dup | is_new | dele | rot.any(1)
        self._last_ops = ops
        ids = torch.arange(self.next_id, self.next_id + m, device=d)
        self.next_id += m
        g2 = self.g2
        tag = A["tag"][idx].clone()
        tm = torch.rand(m, generator=g2, device=d) < cfg.p_tag_mut
        tag = torch.where(tm, ids, tag)
        cl_dup = torch.where(ops["dup"] > 0, ids, A["cl_dup"][idx])
        cl_new = torch.where(ops["denovo"] > 0, ids, A["cl_new"][idx])
        ctl = (torch.rand(m, generator=g2, device=d) < cfg.p_ctl_clade) & ~novel
        cl_ctl = torch.where(ctl, ids, A["cl_ctl"][idx])
        if fx is not None:
            if True:
                pick = lambda new, key: torch.where(fx.view(-1, *([1] * (new.dim() - 1))), A[key][idx], new)
                tau = pick(tau, "tau")  # (traits already picked above)
                ptype, pdir, prange = pick(ptype, "ptype"), pick(pdir, "pdir"), pick(prange, "prange")
                fxs, idxs = (fx, idx) if sub is None else (fx[sub], idx[sub])
                pickb = lambda new, key: torch.where(fxs.view(-1, *([1] * (new.dim() - 1))), A[key][idxs], new)
                w1, w2, b1, b2 = pickb(w1, "w1i"), pickb(w2, "w2i"), pickb(b1, "b1"), pickb(b2, "b2")
                h1, h2 = pickb(h1, "hebb1"), pickb(h2, "hebb2")
        # _make's valence projection draw (g2) stays sized by all candidates and in its original place (before phi)
        Pv0 = self._valence_proj(m) if cfg.plast_rule == "valence" else None
        phi = (A["phi"][idx] + 0.005 * torch.randn(m, generator=self.g2, device=d)).clamp(0.0, 0.2)
        Pv = None
        if cfg.plast_rule == "valence":
            noise = cfg.pv_mut_sd * torch.randn(A["Pv"][idx].shape, generator=self.g2, device=d)
            if cfg.pv_sparse_mut:
                noise = noise * (A["Pv"][idx] != 0).float()
            Pv = A["Pv"][idx] + noise
        cx = cy = None
        if cfg.stephens and cfg.st_disperse:
            cx = torch.randint(0, self.W, (m,), generator=self.g2, device=d)
            cy = torch.randint(0, self.H, (m,), generator=self.g2, device=d)
        elif cfg.stephens and cfg.st_disperse_block:
            b_ = int(cfg.st_block)
            cx = (A["x"][idx] // b_) * b_ + torch.randint(0, b_, (m,), generator=self.g2, device=d)
            cy = (A["y"][idx] // b_) * b_ + torch.randint(0, b_, (m,), generator=self.g2, device=d)
            cx, cy = cx.clamp(0, self.W - 1), cy.clamp(0, self.H - 1)
            if cfg.st_disperse_p > 0:
                if not hasattr(self, "_gdisp"):
                    self._gdisp = torch.Generator(device=d).manual_seed(cfg.seed + 991)
                far = torch.rand(m, generator=self._gdisp, device=d) < cfg.st_disperse_p
                cx = torch.where(far, torch.randint(0, self.W, (m,), generator=self._gdisp, device=d), cx)
                cy = torch.where(far, torch.randint(0, self.H, (m,), generator=self._gdisp, device=d), cy)
        S_ = (lambda v: v) if sub is None else (lambda v: v[sub])  # small per-child arrays -> subset rows
        pidx = S_(idx)
        child = self._make(S_(traits), S_(ptype), S_(pdir), S_(prange), w1, w2, b1, b2, h1, h2, A["isl"][pidx],
                           A["x"][pidx], A["y"][pidx],
                           E=torch.zeros(ms, dtype=torch.float64, device=d), gen=A["gen"][pidx] + 1, ids=S_(ids),
                           tag=S_(tag), novel=S_(novel), cl_dup=S_(cl_dup), cl_new=S_(cl_new), cl_ctl=S_(cl_ctl),
                           tau=S_(tau), Pv=None if Pv0 is None else S_(Pv0))
        child["designed"] = A["designed"][pidx]
        child["abl"] = A["abl"][pidx]
        child["par"] = A["id"][pidx]
        child["phi"] = S_(phi)
        if cfg.prepared:
            pgp = A["pg"][idx]
            if sexm is not None:
                pgp = torch.where(sexm[2].view(-1, 1), pgp, A["pg"][sexm[0]])
            pgc = (pgp + 0.05 * torch.randn(pgp.shape, generator=self.g2, device=d)).clamp(0.0, 3.0)
            child["pg"] = S_(pgc)
        if Pv is not None:
            child["Pv"] = S_(Pv)
        if cfg.mut_mask or cfg.marker:
            self._mask_and_marker(child, S_(gidx))
        if cfg.rw_f0_gene and "rwf" in child and child["rwf"].shape[1] == 2:  # after mutation: the child's own f0
            child["rwf"] = child["hebb2"][:, 2, 0, 5].clamp_min(0).unsqueeze(1).expand(-1, 2).clone()
            if cfg.rw_f0_typed:
                child["rwf"] = torch.stack([child["hebb2"][:, 2, 0, 5], child["hebb2"][:, 2, 2, 5]], 1).clamp_min(0)
        if cfg.rw_f_cult and "rwf" in child and child["rwf"].shape[1] == 2:
            par_f = A["rwf"][pidx]  # the parent's current safe-exposure counts (cue +, cue -)
            if cfg.rw_f_donor:
                par_f = A["rwf"][self._donor(pidx, cfg.rw_f_donor)]
            if cfg.rw_f_cult == "fixed":
                child["rwf"] = par_f.clone()
            else:
                c_ = child["hebb2"][:, 2, 1, 5].clamp(0.0, 1.0).unsqueeze(1)
                f0 = (child["hebb2"][:, 2, 0, 5].clamp_min(0) if cfg.rw_f0_gene else
                      torch.zeros_like(child["hebb2"][:, 2, 0, 5])).unsqueeze(1)
                child["rwf"] = c_ * par_f + (1 - c_) * f0
        if cx is not None:
            child["x"], child["y"] = S_(cx), S_(cy)
            child["bx"], child["by"] = child["x"].clone(), child["y"].clone()  # E-15: birth position AFTER dispersal
        return child if accept is None else (child, okm)

    def _census(self, cell):
        """r11 census cue: per agent, the window mean of (plant / cap) on type-0 and on type-1 cells (torus)."""
        cfg = self.cfg
        k = 2 * int(cfg.exp_radius) + 1
        t = getattr(self, "_census_t", None)
        if t is None or t[0] != self.t:
            frac = (self.plant.clamp_min(0) / self.cap.clamp_min(1e-12)).float()
            m1 = self.ptype_map.float()
            mp = torch.stack([frac * (1 - m1), frac * m1], 1)  # (I, 2, W, H)
            R_ = int(cfg.exp_radius)
            mp = Fnn.pad(mp, (R_, R_, R_, R_), mode="circular")
            self._census_t = (self.t, Fnn.avg_pool2d(mp, k, stride=1))
        cm = self._census_t[1]
        return torch.stack([cm[cell[0], 0, cell[1], cell[2]], cm[cell[0], 1, cell[1], cell[2]]], 1)

    def _abund_factor(self, P):
        """r11 abundance matching: regrowth multiplier per cell, clamp(B_other / B_own, 0.25, 4) per (island, block, type)."""
        cfg = self.cfg
        b_ = int(cfg.st_block)
        I, W, H = P.shape
        nb = (W + b_ - 1) // b_
        if getattr(self, "_am_idx", None) is None:
            bx = torch.arange(W, device=P.device) // b_
            by = torch.arange(H, device=P.device) // b_
            blk = (bx.view(-1, 1) * nb + by.view(1, -1)).expand(I, W, H)
            isl = torch.arange(I, device=P.device).view(-1, 1, 1).expand(I, W, H)
            self._am_idx = ((isl * nb * nb + blk) * 2 + self.ptype_map.long()).reshape(-1)
            self._am_n = I * nb * nb * 2
            self._am_cap = torch.zeros(self._am_n, dtype=P.dtype, device=P.device).index_add_(0, self._am_idx, self.cap.reshape(-1))
        Bs = torch.zeros(self._am_n, dtype=P.dtype, device=P.device).index_add_(0, self._am_idx, P.reshape(-1))
        B = (Bs / self._am_cap.clamp_min(1e-12)).view(-1, 2)
        f = (B.flip(1) / B.clamp_min(1e-9)).clamp(0.25, 4.0).reshape(-1)
        return f[self._am_idx].view(I, W, H)

    def _shuffle_frac(self, y_):
        """r11: with prob rw_shuffle_p per agent, the illness signal is taken from a random other agent (own generator)."""
        if not hasattr(self, "_gshuf"):
            self._gshuf = torch.Generator(device=self.dev).manual_seed(self.cfg.seed + 555)
        n = y_.shape[0]
        if n < 2:
            return y_
        src = torch.randperm(n, generator=self._gshuf, device=y_.device)
        sw = torch.rand(n, generator=self._gshuf, device=y_.device) < self.cfg.rw_shuffle_p
        return torch.where(sw, y_[src], y_)

    def _donor(self, pidx, mode):
        """r11 culture controls: for each birth (parent index pidx), an index of the agent whose rwf counts are inherited.
        "local": uniform over the OTHER agents in the parent's st_block block (the parent itself if it is alone);
        "other": uniform over agents of the same island in a different block (rejection, 8 rounds; leftover rows keep
        the parent only if the island is a single block). Own generator, so the world stream is unchanged."""
        A, d = self.A, self.dev
        if not hasattr(self, "_gdon"):
            self._gdon = torch.Generator(device=d).manual_seed(self.cfg.seed + 313)
        b_ = int(self.cfg.st_block)
        nb = (self.W + b_ - 1) // b_
        blk = A["isl"].long() * nb * nb + (A["x"].long() // b_) * nb + (A["y"].long() // b_)
        grp = blk if mode == "local" else A["isl"].long()
        order = torch.argsort(grp, stable=True)
        gs = grp[order]
        key = grp[pidx]
        lo = torch.searchsorted(gs, key)
        hi = torch.searchsorted(gs, key, right=True)
        cnt = hi - lo
        m = pidx.shape[0]
        if mode == "local":
            r = (torch.rand(m, generator=self._gdon, device=d) * (cnt - 1).clamp_min(1)).long()
            # rank of the parent inside its block: skip it by shifting draws at or above that rank
            ranks = torch.empty_like(order)
            ranks[order] = torch.arange(order.shape[0], device=d)
            prank = ranks[pidx] - lo
            r = torch.where((cnt > 1) & (r >= prank), r + 1, r)
            r = torch.where(cnt > 1, r, torch.zeros_like(r))
            return order[lo + r]
        out = pidx.clone()
        todo = torch.ones(m, dtype=torch.bool, device=d)
        for _ in range(8):
            r = (torch.rand(m, generator=self._gdon, device=d) * cnt).long().clamp_max(cnt - 1)
            cand = order[lo + r]
            ok = todo & (blk[cand] != blk[pidx])
            out = torch.where(ok, cand, out)
            todo = todo & ~ok
            if not todo.any():
                break
        return out

    GENOME_KEYS = ("traits", "ptype", "pdir", "prange", "w1i", "w2i", "b1", "b2", "hebb1", "hebb2", "tau", "phi", "Pv",
                   "pg", "tag")

    def _mask_and_marker(self, child, par):
        """Exp R. mut_mask: every genome key is reset to the parent's exact value, then ONLY the listed loci get
        sd * N(0, 1) (traits clamped to their bounds). marker: mk = parent mk + the log-eta sd * N(0, 1), clamped
        like log eta. All draws on g2 and only when the flags are on (flags-off stream unchanged)."""
        cfg, A, d, g2 = self.cfg, self.A, self.dev, self.g2
        n = par.numel()
        sd_eta = float(cfg.mut_traits[T_LOGETA])
        if cfg.mut_mask:
            for k in self.GENOME_KEYS:
                if k in child and k in A and child[k].shape[1:] == A[k].shape[1:]:
                    child[k] = A[k][par].clone()
            sd_eta = 0.0
            for key, ix, sd in cfg.mut_mask:
                ix = tuple(int(i) for i in ix)
                v = child[key][(slice(None),) + ix]
                v = v + float(sd) * torch.randn(v.shape, generator=g2, device=d, dtype=v.dtype)
                if key == "traits" and len(ix) == 1:
                    v = v.clamp(float(self._tlo[ix[0]]), float(self._thi[ix[0]]))
                    if ix[0] == T_LOGETA:
                        sd_eta = float(sd)
                child[key][(slice(None),) + ix] = v
            child["w1"], child["w2"] = child["w1i"].clone(), child["w2i"].clone()
        if cfg.marker:
            mk = A["mk"][par] + sd_eta * torch.randn(n, 1, generator=g2, device=d)
            child["mk"] = mk.clamp(float(self._tlo[T_LOGETA]), float(self._thi[T_LOGETA]))

    def _environment(self):
        cfg = self.cfg
        dv = self.dev
        # season tensors are cached (a per-step torch.tensor(list, device=cuda) is a blocking host->device copy)
        key = tuple((isl.get("season_T", 1500), isl.get("season_amp", 0.0)) for isl in cfg.islands)
        if self._season[0] != key:
            self._season = (key, torch.tensor([float(k[0]) for k in key], dtype=torch.float64, device=dv),
                            torch.tensor([k[1] for k in key], dtype=torch.float64, device=dv))
        sT = self._season[1]  # (x / tensor would be computed as reciprocal(tensor) * x: different rounding)
        ph = torch.div(torch.full_like(sT, 2 * math.pi * self.t), sT)  # == the Python expression, bit for bit
        amp = self._season[2]
        r = (cfg.growth_mult * self.growth * (1 + amp * torch.sin(ph))).clamp_min(0).view(-1, 1, 1)
        P = self.plant.clamp_min(0)
        sfrac = (self.soil / (self.soil + cfg.soil_halfsat * self.W * self.H)).clamp_min(0).view(-1, 1, 1)
        grow = (r * sfrac * (self.cap - P)).clamp_min(0)
        if cfg.st_abund_match and cfg.stephens:
            grow = grow * self._abund_factor(P)
        if cfg.st_tox_growth != 1.0 and cfg.stephens:  # r11 scan test: the toxic type regrows faster
            grow = grow * torch.where(self.ptype_map != self.st_good, cfg.st_tox_growth, 1.0).to(grow.dtype)
        G = grow.sum((1, 2))
        scale = torch.where(G > 0, torch.minimum(torch.ones_like(G), cfg.soil_max_draw * self.soil.clamp_min(0) / G.clamp_min(1e-300)),
                            torch.zeros_like(G))
        if cfg.stoich:
            GN = G * cfg.q_plant
            scale = torch.minimum(scale, torch.where(GN > 0, cfg.soil_max_draw * self.soilN.clamp_min(0) / GN.clamp_min(1e-300),
                                                     torch.zeros_like(GN)))
        grow = grow * scale.view(-1, 1, 1)
        self.plant += grow
        self.soil -= grow.sum((1, 2))
        if cfg.stoich:
            self.plantN += grow * cfg.q_plant
            self.soilN -= grow.sum((1, 2)) * cfg.q_plant
            decN = self.corpseN.clamp_min(0) * cfg.corpse_decay
            self.corpseN -= decN
            self.soilN += decN.sum((1, 2))
        for pool, rate in ((self.corpse, cfg.corpse_decay), (self.cache, cfg.cache_decay), (self.wall, cfg.wall_decay)):
            dec = pool.clamp_min(0) * rate
            pool -= dec
            self.soil += dec.sum((1, 2))
        if cfg.world_mod:
            self.marker.mul_(1 - cfg.marker_decay)

    def _migrate(self):
        cfg, g, d = self.cfg, self.g, self.dev
        A = self.A
        if self.Iw < 2 or A["E"].shape[0] == 0:
            return
        if cfg.mig_mode == "novel":
            self._migrate_novel()
            return
        for src in range(self.I):
            members = (A["isl"] == src).nonzero().squeeze(1)
            if members.numel() == 0:
                continue
            k = min(cfg.mig_per_island, members.numel())
            pick = members[torch.randperm(members.numel(), generator=g, device=d)[:k]]
            Iw, base = self.Iw, (src // self.Iw) * self.Iw
            dst = base + (src - base + 1 + torch.randint(0, Iw - 1, (k,), generator=g, device=d)) % Iw
            E = A["E"][pick]
            self.ledger[src] -= E.sum()
            self.ledger.index_add_(0, dst, E)
            self.ledgerN[src] -= A["N"][pick].sum()
            self.ledgerN.index_add_(0, dst, A["N"][pick])
            A["isl"][pick] = dst
            A["x"][pick] = torch.randint(0, self.W, (k,), generator=g, device=d)
            A["y"][pick] = torch.randint(0, self.H, (k,), generator=g, device=d)
            self.win["mig_in"] += torch.bincount(dst, minlength=self.I).float()

    def _migrate_novel(self):
        """Each island receives mig_per_island adults from other islands whose core behaviour bin it lacks."""
        cfg, g, d = self.cfg, self.g, self.dev
        A = self.A
        core, _ = self.descriptors()
        adult = A["age"] >= cfg.adult_age
        for dst in range(self.I):
            here = torch.unique(core[(A["isl"] == dst) & adult])
            same_world = (A["isl"] // self.Iw) == (dst // self.Iw)
            cand = ((A["isl"] != dst) & same_world & adult & ~torch.isin(core, here)).nonzero().squeeze(1)
            if cand.numel() == 0:
                cand = ((A["isl"] != dst) & same_world & adult).nonzero().squeeze(1)
            if cand.numel() == 0:
                continue
            k = min(cfg.mig_per_island, cand.numel())
            pick = cand[torch.randperm(cand.numel(), generator=g, device=d)[:k]]
            src = A["isl"][pick]
            E = A["E"][pick]
            self.ledger.index_add_(0, src, -E)
            self.ledger[dst] += E.sum()
            self.ledgerN.index_add_(0, src, -A["N"][pick])
            self.ledgerN[dst] += A["N"][pick].sum()
            A["isl"][pick] = dst
            A["x"][pick] = torch.randint(0, self.W, (k,), generator=g, device=d)
            A["y"][pick] = torch.randint(0, self.H, (k,), generator=g, device=d)
            self.win["mig_in"][dst] += k

    # ---------------------------------------------------------------- metrics
    def descriptors(self):
        """core: behaviour bin (comparable across conditions, 432 bins). full: core + morphology signature."""
        A = self.A
        tr = A["traits"]
        age = A["age"].float().clamp_min(1)
        diet = (tr[:, T_DIET] * 4).long().clamp(0, 3)
        sz = ((tr[:, T_LOGSIZE] - T_LO[0]) / (T_HI[0] - T_LO[0]) * 4).long().clamp(0, 3)
        ar = A["n_att"] / age
        att = (ar > 0.05).long() + (ar > 0.3).long()
        mr = A["n_move"] / age
        mov = (mr > 0.2).long() + (mr > 0.6).long()
        tot = A["in_plant"] + A["in_meat"] + A["in_cache"]
        mf = A["in_meat"] / tot.clamp_min(1e-9)
        meat = (mf > 0.2).long() + (mf > 0.8).long()
        core = (((diet * 4 + sz) * 3 + att) * 3 + mov) * 3 + meat
        cnt = self.counts().clamp(max=3)[:, 1:]  # 11 part types, 0..3 each
        morph = (cnt * (4 ** torch.arange(NPT - 1, device=self.dev))).sum(1)
        full = core * (4 ** (NPT - 1)) + morph
        return core, full

    def body_complexity(self):
        """Distinct building blocks: distinct (sensor type, direction) pairs + distinct effector types."""
        A = self.A
        pt, pd = A["ptype"], A["pdir"]
        is_sensor = ((pt >= P_EYE_PLANT) & (pt <= P_EYE_STRUCT)) | (pt == P_EYE_QUAL)
        key = torch.where(is_sensor, pt * 4 + pd, torch.where(pt > 0, 100 + pt, torch.zeros_like(pt)))
        oh = torch.zeros(pt.shape[0], 128, device=self.dev)
        oh.scatter_(1, key, 1.0)
        oh[:, 0] = 0
        return oh.sum(1)

    def _trace_complexity(self, m):
        """zlib size of action traces vs shuffled traces, for up to 100 adult agents (structure in behaviour)."""
        A = self.A
        idx = (m & (A["age"] >= TRACE)).nonzero().squeeze(1)
        if idx.numel() == 0:
            return 0.0, 0.0
        idx = idx[torch.randperm(idx.numel(), generator=self.g3, device=self.dev)[:100]]
        return self._trace_stats(A["trace"][idx].cpu())

    def _trace_stats(self, tr_rows):
        """Host part of _trace_complexity: (action entropy, trace info) of a (k, TRACE) uint8 CPU tensor."""
        tr = tr_rows.numpy().astype(np.int64)
        rng = np.random.default_rng(self.t)

        def seq_info(rows):
            # pooled H(a_t) - H(a_t | a_{t-1}) in bits, over all agents' traces
            prev, cur = rows[:, :-1].ravel(), rows[:, 1:].ravel()
            K = 40
            joint = np.bincount(prev * K + cur, minlength=K * K).reshape(K, K).astype(float)
            pc = joint.sum(0) / joint.sum()
            hc = -(pc[pc > 0] * np.log2(pc[pc > 0])).sum()
            pj = joint / joint.sum()
            pp = joint.sum(1, keepdims=True) / joint.sum()
            nz = pj > 0
            hcond = -(pj[nz] * np.log2((pj / np.where(pp > 0, pp, 1))[nz])).sum()
            return hc - hcond, hc

        info, hc = seq_info(tr)
        null = []
        for _ in range(5):  # multi-shuffle null: within-agent shuffles keep action frequencies, kill order
            sh = tr.copy()
            for r in sh:
                rng.shuffle(r)
            null.append(seq_info(sh)[0])
        return float(hc), float(info - np.mean(null))

    def _modes(self, i, kind, types_counts):
        """MODES (Dolson et al. 2019) on phenotype types with a persistence filter of `persist_logs` windows."""
        S = self.modes[i].setdefault(kind, dict(streak={}, ever=set(), prev=set()))
        present = set(types_counts)
        streak = {t: S["streak"].get(t, 0) + 1 for t in present}
        S["streak"] = streak
        persistent = {t for t, s in streak.items() if s >= self.cfg.persist_logs}
        change = len(persistent - S["prev"])
        novelty = len(persistent - S["ever"])
        S["ever"] |= persistent
        S["prev"] = persistent
        ab = torch.tensor([types_counts[t] for t in persistent], dtype=torch.float64) if persistent else torch.zeros(0)
        if ab.numel():
            p = ab / ab.sum()
            eco = float(-(p * p.log()).sum())
        else:
            eco = 0.0
        return change, novelty, eco, len(persistent), len(S["ever"])

    def update_clades(self):
        """Clade metaproductivity bookkeeping: size of each innovation clade over time (founded by a duplication,
        a de novo part, or a random control birth). size2000 = descendants alive ~2000 steps after founding."""
        A = self.A
        cl = torch.stack([A["cl_dup"], A["cl_new"], A["cl_ctl"]]).cpu()  # one transfer; unique on the host
        for j_, (kind, key) in enumerate(((1, "cl_dup"), (2, "cl_new"), (3, "cl_ctl"))):
            v = cl[j_]
            v = v[v >= 0]
            if v.numel() == 0:
                continue
            ids, cts = torch.unique(v, return_counts=True)
            for cid, ct in zip(ids.tolist(), cts.tolist()):
                rec = self.clades.get(cid)
                if rec is None:
                    rec = self.clades[cid] = [kind, self.t, None, 0, self.t]  # t0 ~ first log where seen
                rec[3] = max(rec[3], ct)
                rec[4] = self.t
                if rec[2] is None and self.t - rec[1] >= 2000:
                    rec[2] = ct
        for rec in self.clades.values():  # clades extinct before the horizon: size 0
            if rec[2] is None and self.t - rec[1] >= 2000 and rec[4] < self.t:
                rec[2] = 0

    def clade_rows(self):
        return [dict(clade=k, kind=["", "dup", "denovo", "control"][r[0]], t0=r[1], size2000=r[2], max_size=r[3],
                     last_seen=r[4]) for k, r in self.clades.items()]

    def metrics(self):
        """Per-island log rows. Same values, columns, column order and RNG draws as before (verified bit-identical
        on CPU by perf_identity.py), but all device reductions are queued for every island first and fetched in
        one transfer; MODES / tags / traces run on host copies (was ~60 host syncs per island)."""
        A, cfg, win = self.A, self.cfg, self.win
        self.update_clades()
        T = self.totals()
        TN = self.totalsN() if cfg.stoich else None
        steps = max(win["steps"], 1)
        core, full = self.descriptors()
        bcx = self.body_complexity()
        cnt = self.counts().float()
        dc = self.diet_class()
        dev, I = self.dev, self.I
        isl_h, age_h = A["isl"].cpu(), A["age"].cpu()
        core_h, full_h, bcx_h, tag_h = core.cpu(), full.cpu(), bcx.cpu(), A["tag"].cpu()
        adult_h = age_h >= cfg.adult_age
        n_h = torch.bincount(isl_h, minlength=I).tolist()
        sc = []  # device scalars (as float64), fetched together

        class _V:  # placeholder for a fetched value
            __slots__ = ("f",)

            def __init__(self, f):
                self.f = f

        def put(x):
            sc.append(x.reshape(()).double())
            return len(sc) - 1

        def F(x, cast=None):
            j = put(x)
            return _V((lambda v: v[j]) if cast is None else (lambda v: cast(v[j])))

        def R(x, y, lo):  # x / max(y, lo)
            a, b = put(x), put(y)
            return _V(lambda v: v[a] / max(v[b], lo))

        def S(x):  # per-step average
            j = put(x)
            return _V(lambda v: v[j] / steps)

        pend = []
        j_ = cfg.newsense_slot
        for i in range(I):
            m = A["isl"] == i
            mh = isl_h == i
            n = n_h[i]
            row = dict(step=self.t, metric_version=METRIC_VERSION, island=i, world=i // self.Iw,
                       name=cfg.islands[i]["name"], pop=n,
                       soil=F(T["soil"][i]), plant=F(T["plant"][i]), corpse=F(T["corpse"][i]),
                       agentE=F(T["agent"][i]), cache=F(T["cache"][i]), wall=F(T["wall"][i]),
                       cons_err=self.last_cons_err,
                       births=F(win["births"][i]), starve=F(win["starve"][i]), killed=F(win["killed"][i]),
                       plant_in=S(win["plant_in"][i]), meat_in=S(win["meat_in"][i]),
                       cache_in=S(win["cache_in"][i]), marks=S(win["marks"][i]),
                       deposits=S(win["deposits"][i]), builds=S(win["builds"][i]),
                       dup=F(win["dup"][i]), denovo=F(win["denovo"][i]), dele=F(win["dele"][i]),
                       mig_in=F(win["mig_in"][i]), n_blocked=F(win["n_blocked"][i]),
                       apex_kills=F(win["apex_kills"][i]),
                       life=R(win["death_age"][i], win["deaths"][i], 1),
                       disp=R(win["disp"][i], win["deaths"][i], 1),
                       good_frac=R(win["good_frac"][i], win["plant_take"][i], 1e-9),
                       tox_loss=S(win["tox_loss"][i]),
                       n_apex=F((m & (A["designed"] > 0)).sum(), int))
            if cfg.stoich:
                row.update(soilN=F(TN["soilN"][i]), plantN=F(TN["plantN"][i]), corpseN=F(TN["corpseN"][i]),
                           agentN=F(TN["agentN"][i]))
            row["gen_time"] = R(win["parent_age"][i], win["births"][i], 1)
            if "flops" in win:  # compute accounting (only when flop_cost > 0 or log_flops)
                row["flops"] = R(win["flops"][i], win["flop_n"][i], 1e-9)
                row["brain_E"] = R(win["brainE"][i], win["flop_n"][i], 1e-9)
                row["brain_share"] = R(win["brainE"][i], win["metabE"][i], 1e-12)
            K = win["kills"][i]
            for a, an in enumerate("hoc"):
                for b, bn in enumerate("hoc"):
                    row[f"k_{an}{bn}"] = F(K[a, b])
            trace_dev = None
            if n > 0:
                idx = torch.nonzero_static(m, size=n).squeeze(1)  # == m.nonzero(), size known on host
                tr = A["traits"][idx]
                row.update(size=F(tr[:, T_LOGSIZE].exp().mean()), speed=F(tr[:, T_SPEED].mean()),
                           diet=F(tr[:, T_DIET].mean()), diet_sd=F(tr[:, T_DIET].std()) if n > 1 else 0.0,
                           eta=F(tr[:, T_LOGETA].exp().mean()), nh=F(tr[:, T_NH].round().mean()),
                           gen_mean=F(A["gen"][idx].float().mean()), gen_max=F(A["gen"][idx].max(), int),
                           att_rate=F((A["n_att"][idx] / A["age"][idx].float().clamp_min(1)).mean()),
                           nparts=F((A["ptype"][idx] > 0).sum(1).float().mean()),
                           bodycx=F(bcx[idx].mean()), bodycx_max=F(bcx[idx].max()),
                           wiring=F(A["wiring"][idx].mean()))
                for k in range(1, NPT):
                    row["n_" + PART_NAMES[k]] = F(cnt[idx, k].mean())
                for k, nm in enumerate(("f_herb", "f_omni", "f_carn")):
                    row[nm] = F((dc[idx] == k).float().mean())
                p = idx[torch.randint(0, n, (64,), generator=self.g3, device=dev)]
                q = idx[torch.randint(0, n, (64,), generator=self.g3, device=dev)]
                row["gdiv"] = F((A["w1i"][p] - A["w1i"][q]).flatten(1).norm(dim=1).mean())
                el = int((mh & (age_h >= TRACE)).sum())  # _trace_complexity, device part (same g3 draw)
                if el == 0:
                    row["action_entropy"], row["trace_info"] = 0.0, 0.0
                else:
                    tidx = torch.nonzero_static(m & (A["age"] >= TRACE), size=el).squeeze(1)
                    tidx = tidx[torch.randperm(el, generator=self.g3, device=dev)[:100]]
                    trace_dev = A["trace"][tidx]
                    row["action_entropy"], row["trace_info"] = None, None  # filled after the fetch
                row["n_tags"] = int(torch.unique(tag_h[mh]).numel())
                row["newchan_w"] = F(A["w1"][idx][:, N_OWN + 2 * j_:N_OWN + 2 * j_ + 2].abs().mean())
                tm_ = A["tau"][idx]
                al = torch.sigmoid(tm_[:, :1].expand_as(tm_) if cfg.leak == "homo" else tm_)
                row["alpha_mean"], row["alpha_sd_within"] = F(al.mean()), F(al.std(1).mean())
            else:
                for k in ("size", "speed", "diet", "diet_sd", "eta", "nh", "gen_mean", "gen_max", "att_rate", "nparts",
                          "bodycx", "bodycx_max", "wiring", "f_herb", "f_omni", "f_carn", "gdiv", "action_entropy",
                          "trace_info", "n_tags", "newchan_w", "alpha_mean", "alpha_sd_within") + tuple("n_" + PART_NAMES[k] for k in range(1, NPT)):
                    row[k] = 0.0
            ma_h = mh & adult_h
            # rarefied core: same MODES on a fixed-size random subsample (removes population-size bias)
            cm = core_h[ma_h]
            perm = None
            if cm.numel() > RARE_N:
                perm = torch.randperm(cm.numel(), generator=self.g2, device=dev)[:RARE_N]
            pend.append((row, n, ma_h, cm, perm, trace_dev))
        vals = torch.stack(sc).tolist() if sc else []  # the one big fetch
        rows = []
        for i, (row, n, ma_h, cm, perm, trace_dev) in enumerate(pend):
            for k, v in row.items():
                if isinstance(v, _V):
                    row[k] = v.f(vals)
            if trace_dev is not None:
                row["action_entropy"], row["trace_info"] = self._trace_stats(trace_dev.cpu())
            if perm is not None:
                cm = cm[perm.cpu()]
            for kind, desc in (("core", core_h), ("full", full_h), ("rcore", None)):
                sel = cm if desc is None else desc[ma_h]
                uv, cts = torch.unique(sel, return_counts=True)
                tc = {int(v): int(c_) for v, c_ in zip(uv.tolist(), cts.tolist()) if c_ >= 3}
                ch, nov, eco, npers, ever = self._modes(i, kind, tc)
                row[f"{kind}_change"], row[f"{kind}_novelty"], row[f"{kind}_ecology"] = ch, nov, eco
                row[f"{kind}_persist"], row[f"{kind}_cum"] = npers, ever
            # MODES complexity: max body complexity among persistent full types present now
            row["cx_persist_max"] = 0.0
            if n > 0:
                pers = {t for t, s in self.modes[i]["full"]["streak"].items() if s >= cfg.persist_logs}
                if pers:
                    fm = torch.tensor(sorted(pers))
                    inp = torch.isin(full_h, fm) & ma_h
                    if inp.any():
                        row["cx_persist_max"] = bcx_h[inp].max().item()
            rows.append(row)
        self.reset_window()
        return rows

    # ---------------------------------------------------------------- checkpoint
    def state_dict(self):
        return dict(t=self.t, cap=self.cap, growth=self.growth, plant=self.plant, corpse=self.corpse, soil=self.soil,
                    cache=self.cache, wall=self.wall, marker=self.marker, ledger=self.ledger,
                    # compact copies: A[k] are views of capacity buffers (torch.save would write the whole buffer, and
                    # the next step overwrites them). Device tensors go straight to host memory (only the n rows are
                    # copied), so checkpointing needs no extra VRAM; load_state_dict moves them back to the device.
                    A={k: (v.clone() if v.device.type == "cpu" else v.cpu()) for k, v in self.A.items()},
                    cur_groups=self.cur_groups, **({"ptype_map": self.ptype_map, "st_good": self.st_good,
                                                    "quality": self.quality} if self.cfg.stephens else {}),
                    cache_tag=self.cache_tag, wall_tag=self.wall_tag, plantN=self.plantN, corpseN=self.corpseN,
                    soilN=self.soilN, ledgerN=self.ledgerN, clades=self.clades, rng2=self.g2.get_state(),
                    next_id=self.next_id, modes=self.modes, rng=self.g.get_state(), cfg=asdict(self.cfg))

    def load_state_dict(self, s, keep_cfg=True):
        dv = self.dev
        self.t = s["t"]
        for k in ("cap", "plant", "corpse", "soil", "cache", "wall", "marker", "ledger"):
            setattr(self, k, s[k].to(dv).clone())
        self.A = {k: v.to(dv).clone() for k, v in s["A"].items()}
        self.next_id, self.modes = s["next_id"], s["modes"]
        self.cur_groups = tuple(s.get("cur_groups", ()))
        if "ptype_map" in s:
            self.ptype_map, self.st_good, self.quality = (s["ptype_map"].to(dv), s["st_good"].to(dv),
                                                          s["quality"].to(dv))
        if self.cfg.stephens:
            self.stT = torch.tensor([int(i_.get("st_T", self.cfg.st_T)) for i_ in self.cfg.islands], device=dv)
            self.str_ = torch.tensor([float(i_.get("st_r", self.cfg.st_r)) for i_ in self.cfg.islands], device=dv)
            self.stTox = torch.tensor([float(i_.get("st_tox_i", self.cfg.st_tox)) for i_ in self.cfg.islands],
                                      dtype=torch.float64, device=dv)
        self.nmr = torch.tensor([bool(i_.get("neuromod_reward", self.cfg.neuromod_reward)) for i_ in self.cfg.islands],
                                device=dv)
        for k in ("cache_tag", "wall_tag", "plantN", "corpseN", "soilN", "ledgerN"):
            if k in s:
                setattr(self, k, s[k].to(dv).clone())
        self.clades = s.get("clades", {})
        nA = self.A["E"].shape[0]
        if "tag" not in self.A:
            self.A["tag"] = self.A["id"].clone()
        for k_ in ("w1i", "w1"):
            self.A[k_] = self._pad_rows(self.A[k_], 1)
        self.A["hebb1"] = self._pad_rows(self.A["hebb1"], 2)
        for k_, mk in (("rlast", lambda: torch.zeros(nA, dtype=torch.float64, device=dv)),
                       ("rbase", lambda: torch.zeros(nA, dtype=torch.float64, device=dv)),
                       ("nu", lambda: torch.zeros(nA, device=dv)),
                       ("lastmv", lambda: torch.zeros(nA, dtype=torch.long, device=dv)),
                       ("lasteat", lambda: torch.zeros(nA, device=dv))):
            if k_ not in self.A:
                self.A[k_] = mk()
        for k_, shp in (("E1", (self.NX, NH)), ("E2", (NH, NO))):
            if k_ not in self.A or (self.cfg.plast_rule == "rpe" and self.A[k_].shape[1:] != shp):
                self.A[k_] = torch.zeros((nA,) + (shp if self.cfg.plast_rule == "rpe" else (0, 0)), device=dv)
        for k_, v_ in self._rw_state(nA, dv).items():
            if k_ not in self.A or self.A[k_].shape[1:] != v_.shape[1:]:
                self.A[k_] = v_
        if "par" not in self.A:
            self.A["par"] = torch.full((nA,), -1, dtype=torch.long, device=dv)
        if "abl" not in self.A:
            self.A["abl"] = torch.zeros(nA, dtype=torch.long, device=dv)
        if "lastbite" not in self.A:
            self.A["lastbite"] = torch.zeros(nA, device=dv)
        for k_, mk in (("illbuf", lambda: torch.zeros(nA, 21 if self.cfg.st_delay else 0, dtype=torch.float64, device=dv)),
                       ("illnow", lambda: torch.zeros(nA, dtype=torch.float64, device=dv)),
                       ("bx", lambda: self.A["x"].clone()), ("by", lambda: self.A["y"].clone()),
                       ("opred", lambda: torch.zeros(nA, 2, device=dv)),
                       ("phi", lambda: torch.full((nA,), 0.02, device=dv)),
                       ("pg", lambda: torch.ones(nA, self.NX, device=dv) if self.cfg.prepared
                        else torch.zeros(nA, 0, device=dv)),
                       ("mk", lambda: self.A["traits"][:, T_LOGETA:T_LOGETA + 1].clone() if self.cfg.marker
                        else torch.zeros(nA, 0, device=dv)),
                       ("vbase", lambda: torch.zeros(nA, 1 if self.cfg.val_baseline > 0 else 0, device=dv))):
            if k_ not in self.A:
                self.A[k_] = mk()
        for k_, shp in (("Fo", (0, 0)), ("kprev", (0,)), ("Pv", (0, 0)), ("V", (0, 0)), ("EV", (0, 0))):
            if k_ not in self.A:
                self.A[k_] = torch.zeros((nA,) + shp, device=dv)
        if "Eprev" not in self.A:
            self.A["Eprev"] = self.A["E"].clone()
        if "designed" not in self.A:
            self.A["designed"] = torch.zeros(nA, dtype=torch.long, device=dv)
        if "tau" not in self.A:
            self.A["tau"] = torch.zeros(nA, NH, device=dv)
        if "N" not in self.A:
            self.A["N"] = torch.zeros(nA, dtype=torch.float64, device=dv)
        if "novel" not in self.A:
            self.A["novel"] = torch.zeros(nA, dtype=torch.bool, device=dv)
        for k in ("cl_dup", "cl_new", "cl_ctl"):
            if k not in self.A:
                self.A[k] = torch.full((nA,), -1, dtype=torch.long, device=dv)
        if not keep_cfg:
            self.cfg = Config2(**s["cfg"])
        self.growth = torch.tensor([isl["growth"] for isl in self.cfg.islands], dtype=torch.float64, device=dv)
        try:
            self.g.set_state(s["rng"].to(self.g.get_state().device))
        except Exception:
            pass
        self.reset_window()
        self.check_conservation()
