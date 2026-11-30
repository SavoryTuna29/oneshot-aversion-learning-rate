"""J2 LIVE, staged pilot (designs/r9_step4_j2live.md). Evolution of a behaviourally live delayed-credit learner.
One process = one arm x 3 replicate worlds (islands, no migration), founders all learners (no clones), evolvable
loci via sim2 mut_mask:
  eta  traits[T_LOGETA]  (sd 0.1, log)        H   hebb2[0,0,5] = learning gain (sd 0.05)
  w    w2i[0,5] innate cue weight (sd 0.05)   K   hebb2[1,0,5] one-shot gain (osli arms; sd 0.2; sim2 rw_k_gene)
  f0   hebb2[2,0,5] newborn familiarity (osli arms; sd 0.5; sim2 rw_f0_gene)
Plasticity cost: eta_cost = 5% of the median founder's basal metabolism at eta 0.3.
Arms: live (osli_fixed strict + decay + reset, global), rw (rw global; eta, H, w), static (live in a static asymmetric
world: st_global_good 0, no re-draws), shuffle (live with the illness signal permuted across agents: no information),
local (live with rw_local 32; only if step 3b pays off).
Readouts: runs/j2live/<arm>/log.csv every 200 steps per world (n, mean gen, mean eta, H, w, K, f0, eta*H); flip-rate
(STANDARD_READOUTS) at t 0 / 2000 / 4000 / end on all plastic agents; population dumps (state_dict) at 2000 and end.
  python j2live.py --arm live --steps 5000 --device cuda
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from expR import STATIC, base_cfg, bg, genome, median_body, place, to_entrant  # noqa: E402
from f1_crossing import decide  # noqa: E402
from sim2 import T_LOGETA, Config2, World2  # noqa: E402
from r9_arena import peak_ram_gb  # noqa: E402

N_WORLDS, N_PER = 3, 900
LIVE = dict(rpe_trace="rw", rw_novel_k=4.0, rw_novel_mode="li", rw_li_strict=True, rw_li_decay=0.02, rw_li_reset=True,
            rw_k_gene=True, rw_f0_gene=True)
M_BASE = [["traits", [T_LOGETA], 0.1], ["hebb2", [0, 0, 5], 0.05], ["w2i", [0, 5], 0.05]]
M_OS = [["hebb2", [1, 0, 5], 0.2], ["hebb2", [2, 0, 5], 0.5]]
# neutral drift reference (lead 11-28): 16 marker loci hebb2[3, j, 0], founded at 1.0 like H, mutated with H's sd 0.05.
# Nothing reads them (rw mode skips the generic Hebbian path; flop_cost 0), so their change is pure drift + hitchhiking.
N_MARK = 16
M_MARK = [["hebb2", [3, j, 0], 0.05] for j in range(N_MARK)]
ARMS = {
    "live": dict(cfg=LIVE, mask=M_BASE + M_OS),
    "rw": dict(cfg=dict(rpe_trace="rw"), mask=M_BASE),
    "static": dict(cfg=dict(LIVE, st_global_good=0), mask=M_BASE + M_OS, st_T=STATIC),
    "shuffle": dict(cfg=dict(LIVE, rw_shuffle=True), mask=M_BASE + M_OS),
    "local": dict(cfg=dict(LIVE, rw_local=32), mask=M_BASE + M_OS),
    # control redesign (designs/r9_step4b_controls.md): static founders already ASSIMILATED (w +2.5 refuses the toxic type
    # in st_global_good 0: P(eat|good) 1.00, P(eat|toxic) 0.00), shuffle founders at low gain H 0.1
    "static2": dict(cfg=dict(LIVE, st_global_good=0), mask=M_BASE + M_OS, st_T=STATIC, w0=2.5),
    "shuffle2": dict(cfg=dict(LIVE, rw_shuffle=True), mask=M_BASE + M_OS, H0=0.1),
    # step 4c diagnostic (lead 11-28): shuffle on the PURE two-sided rw learner (no one-shot / LI): if H still goes
    # negative here, the one-sided one-shot term is not the cause
    # S-30 follow-up (mere exposure as a cue): which part of the os/li path carries the leak?
    "shuffle2k0": dict(cfg=dict(LIVE, rw_shuffle=True), mask=M_BASE + M_OS[1:], H0=0.1, K0=0.0),  # no one-shot (K 0, fixed)
    "shuffle2flat": dict(cfg=dict(LIVE, rw_shuffle=True, rw_li_flat=True), mask=M_BASE + M_OS, H0=0.1),  # one-shot, flat novelty
    # gene vs culture familiarity (lead 11-28; designs/r9_culture.md). PHILOPATRIC (st_disperse off: newborns at the
    # parent's cell collapsed (crowding, 11-28 run 1); now newborns land uniformly within the parent's 32x32 block, so a
    # parent's per-type safe-exposure counts describe the newborn's block) unless "_disp"
    "cnone": dict(cfg=dict(LIVE, rw_f0_gene=False, st_disperse=False, st_disperse_block=True), mask=M_BASE + M_OS[:1]),
    "cgene": dict(cfg=dict(LIVE, st_disperse=False, st_disperse_block=True), mask=M_BASE + M_OS),
    "cgene2": dict(cfg=dict(LIVE, rw_f0_typed=True, st_disperse=False, st_disperse_block=True),
                   mask=M_BASE + M_OS + [["hebb2", [2, 2, 5], 0.5]]),  # type-specific genetic prior (f0_A, f0_B)
    "ccult": dict(cfg=dict(LIVE, rw_f0_gene=False, rw_f_cult="fixed", st_disperse=False, st_disperse_block=True), mask=M_BASE + M_OS[:1]),
    "cevo": dict(cfg=dict(LIVE, rw_f_cult="gene", st_disperse=False, st_disperse_block=True), mask=M_BASE + M_OS + [["hebb2", [2, 1, 5], 0.1]], C0=0.5),
    "cevo_disp": dict(cfg=dict(LIVE, rw_f_cult="gene"), mask=M_BASE + M_OS + [["hebb2", [2, 1, 5], 0.1]], C0=0.5),
    # r11 queue (lead 11-28): matched shuffle control (rw founders' H 1.0) and live minus the one-shot term (K 0, fixed;
    # with K 0 the li path is inert, so this is the osli_fixed genome running the plain two-sided rw update)
    "shuffle1rw": dict(cfg=dict(rpe_trace="rw", rw_shuffle=True), mask=M_BASE),
    "livek0": dict(cfg=LIVE, mask=M_BASE + M_OS[1:], K0=0.0),
    # Swanson encounter-rate test (lead 11-28; designs/r9_swanson_exp.md): rw genome + an evolvable weight wf on an
    # explicit exposure-frequency cue (hebb2[2,3,5], founders 0, sd 0.2; no plasticity cost); _sh: the cue's counted type
    # is a coin (no information), world unchanged
    "exprw": dict(cfg=dict(rpe_trace="rw", exp_cue=True), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "exprw_sh": dict(cfg=dict(rpe_trace="rw", exp_cue=True, exp_shuffle=True), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "shuffle2rw": dict(cfg=dict(rpe_trace="rw", rw_shuffle=True), mask=M_BASE, H0=0.1),
    # r11 culture replication (designs/r11_culture_rep.md): cevo with a dispersal gradient (each newborn disperses
    # island-wide with prob p, else within the parent's block) and donor controls under philopatry: cshuf inherits the
    # counts of a random agent in ANOTHER block (information-shuffled), cobl those of a random other agent in the
    # parent's block (oblique)
    **{f"cevo_d{int(p_ * 100)}": dict(cfg=dict(LIVE, rw_f_cult="gene", st_disperse=False, st_disperse_block=True, st_disperse_p=p_),
                                     mask=M_BASE + M_OS + [["hebb2", [2, 1, 5], 0.1]], C0=0.5) for p_ in (0.25, 0.5, 0.75)},
    "cshuf": dict(cfg=dict(LIVE, rw_f_cult="gene", rw_f_donor="other", st_disperse=False, st_disperse_block=True),
                  mask=M_BASE + M_OS + [["hebb2", [2, 1, 5], 0.1]], C0=0.5),
    "cobl": dict(cfg=dict(LIVE, rw_f_cult="gene", rw_f_donor="local", st_disperse=False, st_disperse_block=True),
                 mask=M_BASE + M_OS + [["hebb2", [2, 1, 5], 0.1]], C0=0.5),
    # r11 noise dose-response (designs/r11_noise_dose.md): the rw genome with a fraction p of illness signals replaced
    # by a random other agent's (p 0 is the plain "rw" arm)
    **{f"rwp{int(p_ * 100)}": dict(cfg=dict(rpe_trace="rw", rw_shuffle_p=p_), mask=M_BASE) for p_ in (0.25, 0.5, 0.75, 1.0)},
    # r11 Swanson 10-world (designs/r11_swanson10.md): census cue (standing biomass by type in a 7x7 window, regardless of
    # visits), off-policy shadow cue (plant presence at a random cell of that window), and an abundance-matched world
    # (type-specific regrowth holds per-block standing biomass ~equal), with the self-encounter cue and the census cue
    # r11 K x delay grid (designs/r11_kdelay_grid.md, novelty scan): live genome with the one-shot gain K FIXED (not
    # evolvable) at 0/1/2/4 x toxin delay short U[1,3] / current U[5,10] / long U[12,20], rw credit window matched to it
    **{f"g{k_}d{dn}": dict(cfg=dict(LIVE, st_delay_lo=lo_, st_delay_hi=hi_, rw_lo=lo_, rw_hi=hi_), mask=M_BASE + M_OS[1:],
                         K0=float(k_)) for k_ in (0, 1, 2, 4) for dn, lo_, hi_ in (("S", 1, 3), ("M", 5, 10), ("L", 12, 20))},
    # paper-1 red team (designs/p1_redteam_controls.md): C1 costed one-shot (ck1: cost x (1+K); ckn: x (1+K*novelty)),
    # C2 cost-now / signal-later (cn). Paired with g{K}d{D}_wg<k> by tag (same seed, same CPU class)
    **{f"g{k_}d{dn}{sfx}": dict(cfg=dict(LIVE, st_delay_lo=lo_, st_delay_hi=hi_, rw_lo=lo_, rw_hi=hi_, **extra_),
                                mask=M_BASE + M_OS[1:], K0=float(k_))
       for k_ in (0, 1, 2, 4) for dn, lo_, hi_ in (("S", 1, 3), ("M", 5, 10), ("L", 12, 20))
       for sfx, extra_ in (("ck1", dict(eta_cost_k="k1")), ("ckn", dict(eta_cost_k="knov")), ("cn", dict(st_cost_now=True)))},
    # r11 crossover cells (lead, nice-to-have): delay U[10,12], between the M row (selection for plasticity) and the L row (none)
    **{f"g{k_}dX": dict(cfg=dict(LIVE, st_delay_lo=10, st_delay_hi=12, rw_lo=10, rw_hi=12), mask=M_BASE + M_OS[1:], K0=float(k_))
       for k_ in (0, 4)},
    # r11 split-rate control (G20 for the KE reading): the rw baseline gets its own evolvable rate (log-ratio locus sd 0.1)
    "rwsplit": dict(cfg=dict(rpe_trace="rw", rw_eta_split=True), mask=M_BASE + [["hebb2", [2, 4, 5], 0.1]]),
    "livesplit": dict(cfg=dict(LIVE, rw_eta_split=True), mask=M_BASE + M_OS + [["hebb2", [2, 4, 5], 0.1]]),
    # r12 double split (designs/r12_double_split.md): the one-shot update gets its own evolvable rate (osp = hebb2[2,6,5])
    "liveos": dict(cfg=dict(LIVE, rw_os_split=True), mask=M_BASE + M_OS + [["hebb2", [2, 6, 5], 0.1]]),
    # r12 H-unscaled one-shot (designs/r12_osnoH.md)
    # r13 parked item (the remainder of eta's fall): matched mutation scales, eta sd 0.05 (as H) instead of 0.1
    "live_mm": dict(cfg=LIVE, mask=[["traits", [T_LOGETA], 0.05], ["hebb2", [0, 0, 5], 0.05], ["w2i", [0, 5], 0.05]] + M_OS),
    "live_osnoH": dict(cfg=dict(LIVE, rw_os_noH=True), mask=M_BASE + M_OS),
    "liveboth_osnoH": dict(cfg=dict(LIVE, rw_eta_split=True, rw_os_split=True, rw_os_noH=True),
                           mask=M_BASE + M_OS + [["hebb2", [2, 4, 5], 0.1], ["hebb2", [2, 6, 5], 0.1]]),
    "liveboth": dict(cfg=dict(LIVE, rw_eta_split=True, rw_os_split=True),
                     mask=M_BASE + M_OS + [["hebb2", [2, 4, 5], 0.1], ["hebb2", [2, 6, 5], 0.1]]),
    # r11 scan test (designs/r11_scan_encounter.md; replaces the queued Swanson-10 set): toxic type regrows 2x faster (MORE
    # abundant by design); separate evolvable weights for NEW (passive entry) vs REPEAT (return / stay) encounters; census arm
    "trw": dict(cfg=dict(rpe_trace="rw", st_tox_growth=2.0), mask=M_BASE),
    "texp": dict(cfg=dict(rpe_trace="rw", st_tox_growth=2.0, exp_cue=True), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "tex2": dict(cfg=dict(rpe_trace="rw", st_tox_growth=2.0, exp_cue=True, exp_mode="split2"),
                 mask=M_BASE + [["hebb2", [2, 3, 5], 0.2], ["hebb2", [2, 5, 5], 0.2]]),
    "tex2_sh": dict(cfg=dict(rpe_trace="rw", st_tox_growth=2.0, exp_cue=True, exp_mode="split2", exp_shuffle=True),
                    mask=M_BASE + [["hebb2", [2, 3, 5], 0.2], ["hebb2", [2, 5, 5], 0.2]]),
    "tcen": dict(cfg=dict(rpe_trace="rw", st_tox_growth=2.0, exp_cue=True, exp_mode="census"), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "excen": dict(cfg=dict(rpe_trace="rw", exp_cue=True, exp_mode="census"), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "exshd": dict(cfg=dict(rpe_trace="rw", exp_cue=True, exp_mode="shadow"), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "exprw_am": dict(cfg=dict(rpe_trace="rw", exp_cue=True, st_abund_match=True), mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    "excen_am": dict(cfg=dict(rpe_trace="rw", exp_cue=True, exp_mode="census", st_abund_match=True),
                     mask=M_BASE + [["hebb2", [2, 3, 5], 0.2]]),
    # Exp SL pilot (designs/expSL_social_learning.md, 11-30): the g0dM learner (K 0 fixed, delay U[5,10], window matched)
    # plus within-lifetime social channels; gains are evolvable loci (sd 0.1, founders 0.5): g_AC hebb2[2,7,5],
    # g_OBS- [2,8,5], g_OBS+ [2,9,5]. Map re-draw period st_T in {150, 600} (suffix _T150 / _T600)
    **{f"sl{nm}_T{st_}": dict(cfg=dict(LIVE, st_delay_lo=5, st_delay_hi=10, rw_lo=5, rw_hi=10, **ex_),
                              mask=M_BASE + M_OS[1:] + [["hebb2", [2, j_, 5], 0.1] for j_ in js_], K0=0.0, st_T=st_,
                              SL0=js_)
       for st_ in (150, 600)
       for nm, ex_, js_ in (("IL", dict(), ()),
                            ("AC", dict(sl_ac=True), (7,)),
                            ("Om", dict(sl_obs="m"), (8,)),
                            ("Op", dict(sl_obs="p"), (9,)),
                            ("MG", dict(sl_ac=True, sl_obs="mp", sl_gate=True), (7, 8, 9)),
                            ("Oshuf", dict(sl_obs="mp", sl_ctrl="shuf"), (8, 9)),
                            ("NI", dict(sl_ac=True, sl_obs="mp", sl_gate=True, sl_ctrl="noinfo"), (7, 8, 9)))},
}
DKEYS = ["t0", "t1", "world", "grp", "n_agent_steps", "enc0_good", "enc0_tox", "bite0_good", "bite0_tox", "enc1_good",
         "enc1_tox", "bite1_good", "bite1_tox", "dw_mean", "ill_rate", "tox_frac0", "tox_frac1"]
KEYS = ["t", "world", "n", "gen", "eta", "H", "w", "K", "f0", "etaH", "flip", "c", "wf", "bsp", "wfR", "osp", "nov"] + [f"m{j}" for j in range(N_MARK)]
# Exp SL extra columns (SL arms only, so other arms' log.csv files are unchanged): mean gains g_AC / g_OBS- / g_OBS+
# (clamped as used), per agent-step rates of receiving an OBS- / OBS+ observation and of having neighbour bites (AC),
# own illness-onset rate and mean energy, all over the 200 steps since the previous row
KEYS_SL = KEYS + ["gac", "gom", "gop", "r_om", "r_op", "r_ac", "ill", "E"]


def flip_rate(w):
    A = w.A
    plastic = A["abl"] == 0
    if not plastic.any():
        return [float("nan")] * w.I
    inp = w._sense(A["traits"][:, 0].exp())
    fl = torch.zeros_like(plastic)
    for val in (1.0, -1.0):
        xx = inp.clone()
        xx[:, 0] = val
        fl |= decide(w, xx, True) != decide(w, xx, False)
    out = []
    for i in range(w.I):
        m = plastic & (A["isl"] == i)
        out.append(float(fl[m].float().mean()) if m.any() else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--tau", type=float, default=1.4)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vram-gb", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gens", type=float, default=0.0, help="stop when the mean generation over worlds reaches this "
                    "(--steps is then a cap); matches arms on generations")
    ap.add_argument("--markers", type=int, default=1, help="add the 16 neutral marker loci (drift reference)")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--worlds", type=int, default=N_WORLDS, help="replicate worlds (islands) in this process")
    ap.add_argument("--cost-h", type=int, default=0, help="step 4c: plasticity cost on eta*|H| (sim2 eta_cost_h)")
    ap.add_argument("--diag", type=int, default=0, help="step 4c: diag.csv every 200 steps per world and H-sign group "
                    "(H<0 / H>=0): encounters and bites by plant type x good/toxic (every 4th step), mean learned "
                    "offset w2-w2i, illness rate, toxic fraction of plant cells per type")
    a = ap.parse_args()
    if os.environ.get("ALIFE_NICE"):  # remote workers: BelowNormal priority
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    if a.vram_gb > 0 and a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot))
    arm = ARMS[a.arm]
    od = a.outdir or os.path.join(HERE, "runs", "j2live", a.arm + a.tag)
    os.makedirs(od, exist_ok=True)
    spec = bg()
    isl0 = {kk: v for kk, v in spec["cfg"]["islands"][0].items() if kk not in ("abl", "st_tox_i", "name")}
    islands = [dict(isl0, name=f"j2live_{a.arm}_w{i}", map_key=f"w{i}") for i in range(a.worlds)]
    seed = zlib.crc32(f"j2live|{a.tau}|{a.tag}".encode()) % (2 ** 31)  # same seed for every arm (paired worlds)
    body = median_body(spec)
    mask = arm["mask"] + (M_MARK if a.markers else [])
    extra = dict(arm["cfg"], marker=True, mut_mask=mask, max_agents=8000 * a.worlds, eta_cost=0.0,
                 eta_hi=math.log(3.0), eta_cost_h=bool(a.cost_h))
    c = base_cfg(spec, islands, a.tau, seed, arm.get("st_T", 150), extra)
    w = World2(Config2(**c), device=a.device)
    e = to_entrant(spec["pop"])
    g = torch.Generator().manual_seed(seed)
    n = N_PER * a.worlds
    G = genome(e, body, n, 0.3, arm.get("H0", 1.0), arm.get("w0", 0.0))
    if a.markers:
        G["hebb2"][:, 3, :N_MARK, 0] = 1.0
    G["hebb2"][:, 1, 0, 5] = arm.get("K0", 4.0)  # K founders
    G["hebb2"][:, 2, 0, 5] = 0.0  # f0 founders
    if "C0" in arm:
        G["hebb2"][:, 2, 1, 5] = arm["C0"]  # culture locus founders
    for j_ in arm.get("SL0", ()):
        G["hebb2"][:, 2, j_, 5] = 0.5  # Exp SL channel-gain founders
    place(w, G, torch.arange(a.worlds).repeat_interleave(N_PER), torch.zeros(n, dtype=torch.long),
          torch.zeros(n, dtype=torch.long), g)
    size = float(w.A["traits"][:, 0].exp().median())  # founders share one body: 5% of basal metabolism at eta 0.3
    eta_cost = 0.05 * w.cfg.metab_base * size ** 0.75 / 0.3
    w.cfg.eta_cost = eta_cost
    c["eta_cost"] = eta_cost
    json.dump(dict(arm=a.arm, tau=a.tau, steps=a.steps, seed=seed, eta_cost=eta_cost, cost_h=a.cost_h, cfg=c), open(os.path.join(od, "config.json"), "w"),
              default=str, indent=1)
    logp = os.path.join(od, "log.csv")
    sl = "SL0" in arm
    LK = KEYS_SL if sl else KEYS
    if sl:
        w.sl_acc = torch.zeros(w.I, 4, dtype=torch.float64)
        w.sl_ill = torch.zeros(w.I, 2, dtype=torch.float64)
    with open(logp, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=LK).writeheader()
    t0 = time.time()

    def log(flips=None):
        A = w.A
        rows = []
        for i in range(w.I):
            m = A["isl"] == i
            r = dict(t=int(w.t), world=i, n=int(m.sum()))
            if m.any():
                h2 = A["hebb2"][m]
                eta = A["traits"][m, T_LOGETA].exp()
                r.update(gen=float(A["gen"][m].double().mean()), eta=float(eta.mean()), H=float(h2[:, 0, 0, 5].mean()),
                         w=float(A["w2i"][m, 0, 5].mean()), K=float(h2[:, 1, 0, 5].mean()), f0=float(h2[:, 2, 0, 5].mean()),
                         etaH=float((eta * h2[:, 0, 0, 5]).mean()), c=float(h2[:, 2, 1, 5].clamp(0, 1).mean()), wf=float(h2[:, 2, 3, 5].mean()), bsp=float(h2[:, 2, 4, 5].mean()), wfR=float(h2[:, 2, 5, 5].mean()), osp=float(h2[:, 2, 6, 5].mean()))
                if "rwf" in A and A["rwf"].numel():  # p1 red team: mean os_li novelty factor 1/(1 + safe exposures)
                    r["nov"] = float((1.0 / (1.0 + A["rwf"][m])).mean())
                for j in range(N_MARK):
                    r[f"m{j}"] = float(h2[:, 3, j, 0].mean())
                if sl:
                    r.update(gac=float(h2[:, 2, 7, 5].clamp(0, 2).mean()), gom=float(h2[:, 2, 8, 5].clamp(0, 2).mean()),
                             gop=float(h2[:, 2, 9, 5].clamp(0, 2).mean()), E=float(A["E"][m].double().mean()))
                    nst = float(w.sl_acc[i, 2])
                    if nst > 0:
                        r.update(r_om=float(w.sl_acc[i, 0]) / nst, r_op=float(w.sl_acc[i, 1]) / nst,
                                 r_ac=float(w.sl_acc[i, 3]) / nst)
                    if float(w.sl_ill[i, 1]) > 0:
                        r["ill"] = float(w.sl_ill[i, 0] / w.sl_ill[i, 1])
            if flips is not None:
                r["flip"] = flips[i]
            rows.append(r)
        with open(logp, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=LK, restval="").writerows(rows)
        if sl:
            w.sl_acc.zero_()
            w.sl_ill.zero_()

    dpath = os.path.join(od, "diag.csv")
    if a.diag:
        with open(dpath, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=DKEYS).writeheader()
    acc = {}

    def diag_pre():
        A = w.A
        cell = (A["isl"], A["x"], A["y"])
        return dict(id=A["id"].clone(), isl=A["isl"].clone(), neg=(A["hebb2"][:, 0, 0, 5] < 0).clone(),
                    typ=w.ptype_map[cell].long(), good=w.quality[cell].bool(), onp=w.plant[cell] > 1e-9,
                    ip=A["in_plant"].clone())

    def diag_post(P):
        A = w.A
        keep = torch.isin(A["id"], P["id"])
        surv = torch.isin(P["id"], A["id"])
        took = torch.zeros_like(P["onp"])
        took[surv] = A["in_plant"][keep] > P["ip"][surv] + 1e-12  # ids are sorted by birth in both (append-only)
        for i in range(w.I):
            for g_, gm in (("neg", P["neg"]), ("pos", ~P["neg"])):
                m = (P["isl"] == i) & gm
                r = acc.setdefault((i, g_), dict.fromkeys(DKEYS[4:13], 0))
                r["n_agent_steps"] += int(m.sum())
                for ty in (0, 1):
                    for gl, gv in (("good", P["good"]), ("tox", ~P["good"])):
                        mm = m & P["onp"] & (P["typ"] == ty) & gv
                        r[f"enc{ty}_{gl}"] += int(mm.sum())
                        r[f"bite{ty}_{gl}"] += int((mm & took).sum())

    def diag_flush(t0):
        A = w.A
        rows = []
        for i in range(w.I):
            mi = A["isl"] == i
            pl = w.plant[i] > 1e-9
            tf = [float(((~w.quality[i].bool()) & pl & (w.ptype_map[i] == ty)).sum() / max(int((pl & (w.ptype_map[i] == ty)).sum()), 1))
                  for ty in (0, 1)]
            for g_ in ("neg", "pos"):
                gm = mi & ((A["hebb2"][:, 0, 0, 5] < 0) if g_ == "neg" else (A["hebb2"][:, 0, 0, 5] >= 0))
                r = dict(acc.get((i, g_), dict.fromkeys(DKEYS[4:13], 0)), t0=t0, t1=int(w.t), world=i, grp=g_,
                         dw_mean=float((A["w2"][gm, 0, 5] - A["w2i"][gm, 0, 5]).mean()) if gm.any() else "",
                         ill_rate=float((A["illnow"][mi] > 0).float().mean()) if mi.any() else "",
                         tox_frac0=tf[0], tox_frac1=tf[1])
                rows.append(r)
        with open(dpath, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=DKEYS).writerows(rows)
        acc.clear()

    def mean_gen():
        return float(w.A["gen"].double().mean()) if w.A["E"].numel() else 0.0

    while w.t < a.steps and not (a.gens > 0 and mean_gen() >= a.gens):
        if w.t % 200 == 0:
            log(flip_rate(w) if w.t % 2000 == 0 else None)
            if w.A["E"].numel() == 0:
                break
        if w.t == 2000 and not a.outdir:  # remote workers: logs only (dumps stay local runs)
            torch.save(w.state_dict(), os.path.join(od, "dump_t2000.pt"))
        if a.diag and w.t % 200 == 0 and w.t > 0:
            diag_flush(int(w.t) - 200)
        if a.diag and w.t % 4 == 0:
            P = diag_pre()
            w.step()
            diag_post(P)
        else:
            w.step()
        if sl and w.A["E"].numel():  # own illness-onset rate per agent-step (SL readout)
            w.sl_ill[:, 0].index_add_(0, w.A["isl"].long(), (w.A["illnow"] > 0).double())
            w.sl_ill[:, 1].index_add_(0, w.A["isl"].long(), torch.ones_like(w.A["illnow"], dtype=torch.float64))
    log(flip_rate(w))
    torch.save(w.state_dict(), os.path.join(od, "dump_end.pt"))
    cj = os.path.join(od, "config.json")
    cd = json.load(open(cj))
    cd.update(peak_ram_gb=peak_ram_gb(), minutes=round((time.time() - t0) / 60, 2), t_end=int(w.t), worlds=a.worlds)
    json.dump(cd, open(cj, "w"), default=str, indent=1)
    print(json.dumps(dict(arm=a.arm, t=int(w.t), minutes=round((time.time() - t0) / 60, 2))), flush=True)


if __name__ == "__main__":
    main()
