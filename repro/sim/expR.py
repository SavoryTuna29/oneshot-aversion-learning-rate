"""Experiment R harness (designs/expR.md draft 2, G1-approved 11-26 ~22:00). Two modes.

r0   landscape scan, no evolution (mutation off): one process = (tox, arena, eta); islands = H levels x trials x
     mirrors; per island k learners (tag 1: hand a2 with the given eta, H = hebb2[0,0,5], w_cue 0) vs k clones of
     the same genome (tag 0: frozen, abl 1; in the placebo arena abl 7, a code nothing reads). Uniform median body.
     Writes runs/expR/r0/T{tox}_{arena}_e{eta}.csv: per island every 25 steps counts n0, n1 and mean generation g0, g1
     (expT_report.fit_s gives s per island).
evo  R1/R2/R3 evolution: one process = 6 worlds (islands) of 900 founders each, 30k steps, marker on, eta_hi log 3,
     everything frozen except the rung's mut_mask (R3-full: J's mutation settings, no mask). Logs every 200 steps per
     world to runs/expR/<cell>_b<batch>/rlog.csv; checkpoints every 2,500 steps (resumable); R3 archive snapshots
     (tag rcheck) at 7.5k / 15k / 22.5k / 30k for the quick h2h (h2h_v3 --snapshot).
World (pinned, asserted; inherits nothing silently): the Exp T arena world (BG_RUN final), rpe_trace eat,
rpe_lambda 0.98, rpe_signal illness_bin, io_illness_bin, st_balanced; tox from the Exp T report (--tox).
  python expR.py r0 --tox 1.05 --arena main --eta 0.03 [--device cuda --vram-gb 2.5]
  python expR.py evo --cell R1_low --tox 1.05 --batch 0 --eta0 0.01 [--device cuda --vram-gb 3.5]
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive  # noqa: E402
from sim2 import Config2, World2, NT, T_LOGSIZE, T_SPEED, T_DIET, T_LOGETA  # noqa: E402
from tournament import to_entrant, apply_faculties  # noqa: E402
from h2h_posctl import a2_brain  # noqa: E402

BG_RUN = "gateJ/nullA_d"
H_LEVELS = [-0.1, 0.0, 0.03, 0.1, 0.3, 1.0]
ETA_LEVELS = [1e-4, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
ETA_HI = math.log(3.0)
STATIC = 10 ** 9  # st_T sentinel (int(inf) raises)
LOCI = {"eta": ["traits", [T_LOGETA]], "w": ["w2i", [0, 5]], "H": ["hebb2", [0, 0, 5]]}
PINNED = dict(rpe_trace="eat", rpe_lambda=0.98, rpe_signal="illness_bin", io_illness_bin=True, plast_rule="rpe",
              st_balanced=True, eta_hi=ETA_HI)
FROZEN = dict(mut_w=0.0, mut_hebb=0.0, mut_traits=[0.0] * NT, mut_range=0.0, p_innov=0.0, p_delete=0.0, p_rotate=0.0,
              p_tag_mut=0.0, apex=0, ladder_groups=[], ablate="none", mig_interval=0)
# R cells (designs/expR.md). sd per locus; R3 base sds x scale.
CUR_STAGES = [[0, 0], [1, 1], [2, 2], [3, 3], [5, 10]]
CELLS = {
    "R1_low": dict(mask={"eta": 0.1}, H=1.0, w=0.0, st_T=150),       # eta0 = eta_low (from R0) via --eta0
    "R1_01": dict(mask={"eta": 0.1}, H=1.0, w=0.0, st_T=150, eta0=0.1),
    "R2_redrawn": dict(mask={"eta": 0.1, "w": 0.05}, H=1.0, w=0.0, st_T=150),
    "R2_static_asym": dict(mask={"eta": 0.1, "w": 0.05}, H=1.0, w=0.0, st_T=STATIC, st_global_good=0),
    "R2_static_bal": dict(mask={"eta": 0.1, "w": 0.05}, H=1.0, w=0.0, st_T=STATIC),
    "R3_spec_x1": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=1, H=0.0, w=0.0, st_T=150, eta0=0.03),
    "R3_spec_x3": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=3, H=0.0, w=0.0, st_T=150, eta0=0.03),
    "R3_spec_x10": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=10, H=0.0, w=0.0, st_T=150, eta0=0.03),
    "R3_saddle_x3": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=3, H=0.0, w=0.0, st_T=150, eta0=1e-4),
    "R3_posctl_x1": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=1, H=0.3, w=0.0, st_T=150, eta0=0.03),
    "R3_full": dict(mask=None, H=0.0, w=0.0, st_T=150, eta0=0.03),  # J's whole-genome mutation settings
    # delay curriculum (user idea, LEAD_NOTES 11-27; compare with R3_spec_x3 = fixed U[5,10] from the start).
    # Scored at the FINAL delay: every rcheck snapshot is h2h-scored with st_delay 5-10 (h2h_v3 --set).
    "R3_cur_step": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=3, H=0.0, w=0.0, st_T=150, eta0=0.03,
                        cur=dict(mode="gens", stages=CUR_STAGES, every=25)),
    "R3_cur_adapt": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=3, H=0.0, w=0.0, st_T=150, eta0=0.03,
                         cur=dict(mode="adaptive", stages=CUR_STAGES, thresh=0.1, check_every=2500, max_gens=50)),
    "R3_fixed0": dict(mask={"eta": 0.1, "H": 0.01, "w": 0.05}, scale=3, H=0.0, w=0.0, st_T=150, eta0=0.03,
                      cur=dict(mode="gens", stages=[[0, 0]], every=10 ** 9)),
}
R3_CHECKS = (7500, 15000, 22500, 30000)
FINAL_DELAY = [5, 10]


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "?"


def bg():
    es = [x for x in archive.entries() if x["run"] == BG_RUN and "final" in x["tags"]]
    return archive.load(es[-1]["file"])


def median_body(spec):
    """Index of the island-0 genome closest to the median (log size, speed, diet): ONE body for everyone (M C5)."""
    pop = spec["pop"]
    pool = (pop["isl"] == 0).nonzero().squeeze(1)
    tr = pop["traits"][pool][:, [T_LOGSIZE, T_SPEED, T_DIET]].float()
    med = tr.median(0).values
    sd = tr.std(0).clamp_min(1e-6)
    return int(pool[((tr - med) / sd).pow(2).sum(1).argmin()])


def base_cfg(spec, islands, tox, seed, st_T, extra=None):
    c = dict(spec["cfg"])
    c.update(FROZEN)
    c.update(PINNED)
    c.update(islands=islands, n_worlds=len(islands), worlds_expanded=True, init_agents=1, seed=seed,
             st_tox=float(tox), st_T=int(st_T))
    if extra:
        c.update(extra)
    c = {kk: v for kk, v in c.items() if kk in Config2.__dataclass_fields__}
    return c


def assert_pinned(w, tox, st_T):
    cfg = w.cfg
    for k, v in PINNED.items():
        assert getattr(cfg, k) == v, f"pinned {k}: {getattr(cfg, k)} != {v}"
    assert cfg.eat_here and cfg.io_lastbite and cfg.stephens and cfg.st_mode == "spatial", "must be the arena world"
    assert int(cfg.st_T) == int(st_T)
    assert torch.allclose(w.stTox.double().cpu(), torch.full((w.I,), float(tox), dtype=torch.float64)), "tox"


def place(w, G, isl, tag, abl, g, E_mult=2.0):
    """Install agents (genome dict G, one row per agent) and rebalance soil so energy is conserved."""
    dv = w.dev
    n = isl.numel()
    xs, ys = torch.randint(0, w.W, (n,), generator=g), torch.randint(0, w.H, (n,), generator=g)
    G = {kk: v.to(dv) for kk, v in G.items()}
    ar = torch.arange(n, device=dv)
    isl, tag, xs, ys = isl.to(dv), tag.to(dv), xs.to(dv), ys.to(dv)
    size = G["traits"][:, T_LOGSIZE].exp().double()
    A = w._make(G["traits"], G["ptype"], G["pdir"], G["prange"], G["w1i"], G["w2i"], G["b1"], G["b2"],
                G["hebb1"], G["hebb2"], isl, xs, ys, E=E_mult * size, gen=torch.zeros(n, dtype=torch.long, device=dv),
                ids=ar, tau=G["tau"], tag=tag)
    apply_faculties(A, G, ar)
    if w.cfg.marker:
        A["mk"] = A["traits"][:, T_LOGETA:T_LOGETA + 1].clone()
    A["abl"] = abl.to(dv)
    w.A = {kk: v.to(dv) for kk, v in A.items()}
    w.next_id = n
    agentE = torch.zeros(w.I, dtype=torch.float64, device=dv).index_add_(0, w.A["isl"], w.A["E"])
    w.soil = w.ledger - w.plant.sum((1, 2)) - agentE


def genome(e, body, n, eta, H, w_cue):
    G = a2_brain(e, torch.full((n,), body, dtype=torch.long), torch.zeros(n))
    G["traits"][:, T_LOGETA] = math.log(eta)
    G["hebb2"][:, 0, 0, 5] = H
    G["w2i"][:, 0, 5] = w_cue
    return G


# ------------------------------------------------------------------------------------------------------ R0
def run_r0(tox, arena, eta, n_trials=4, k=100, steps=600, device="cpu", out_dir=None, log_every=25, part=None):
    """part p in {0, 1, 2}: only H_LEVELS[2p:2p+2] (16 islands; keeps a job inside the GPU cap), file ..._part{p}.csv"""
    hl = H_LEVELS if part is None else H_LEVELS[2 * part:2 * part + 2]
    spec = bg()
    isl0 = {kk: v for kk, v in spec["cfg"]["islands"][0].items() if kk not in ("abl", "st_tox_i", "name")}
    islands, meta = [], []
    for hv in hl:
        for t in range(n_trials):
            for m in (False, True):
                islands.append(dict(isl0, name=f"r0_H{hv}_t{t}_m{int(m)}", mirror=m, map_key=f"t{t}"))
                meta.append((hv, t, m))
    I = len(islands)
    seed = zlib.crc32(f"expR0|{tox}|{arena}|{eta}|{part}".encode()) % (2 ** 31)
    c = base_cfg(spec, islands, tox, seed, 150, dict(max_agents=4000 * I))
    w = World2(Config2(**c), device=device)
    assert_pinned(w, tox, 150)
    e = to_entrant(spec["pop"])
    body = median_body(spec)
    g = torch.Generator().manual_seed(seed)
    Hs = torch.tensor([hv for hv, _, _ in meta]).repeat_interleave(2 * k)
    G = genome(e, body, I * 2 * k, eta, 0.0, 0.0)
    G["hebb2"][:, 0, 0, 5] = Hs  # both teams carry the same genome; the clone team is frozen (abl)
    tag = torch.cat([torch.zeros(I, k, dtype=torch.long), torch.ones(I, k, dtype=torch.long)], 1).reshape(-1)
    clone_code = 7 if arena == "placebo" else 1
    abl = torch.cat([torch.full((I, k), clone_code), torch.zeros(I, k, dtype=torch.long)], 1).reshape(-1)
    isl = torch.arange(I).repeat_interleave(2 * k)
    place(w, G, isl, tag, abl, g)
    h = commit()
    rows = []
    for t in range(steps + 1):
        if t % log_every == 0:
            A = w.A
            for team in (0, 1):
                mt = A["tag"] == team
                cnt = torch.bincount(A["isl"][mt], minlength=I).double()
                gs = torch.zeros(I, dtype=torch.float64, device=w.dev).index_add_(0, A["isl"][mt], A["gen"][mt].double())
                if team == 0:
                    c0, g0 = cnt.cpu(), (gs / cnt.clamp_min(1)).cpu()
                else:
                    c1, g1 = cnt.cpu(), (gs / cnt.clamp_min(1)).cpu()
            for j, (hv, tr, m) in enumerate(meta):
                rows.append(dict(tox=tox, arena=arena, eta=eta, H=hv, trial=tr, mirror=int(m), t=t, n0=int(c0[j]),
                                 n1=int(c1[j]), g0=round(float(g0[j]), 4), g1=round(float(g1[j]), 4), harness=h))
        if t == steps:
            break
        w.step()
    w.check_conservation()
    out_dir = out_dir or os.path.join(HERE, "runs", "expR", "r0")
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"T{tox}_{arena}_e{eta}" + ("" if part is None else f"_part{part}") + ".csv")
    with open(p + ".tmp", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    os.replace(p + ".tmp", p)
    return rows


# ------------------------------------------------------------------------------------------------------ evo
def mask_for(cell, scale=1):
    spec = CELLS[cell]
    if spec["mask"] is None:
        return []
    sc = spec.get("scale", 1) * scale
    out = []
    for locus, sd in spec["mask"].items():
        mult = sc if (locus in ("H", "w", "eta") and cell.startswith("R3")) else 1
        out.append(LOCI[locus] + [sd * mult])
    return out


def rlog_rows(w, t, cell, batch, nb_prev):
    A, I = w.A, w.I
    rows = []
    eta_l = A["traits"][:, T_LOGETA].float()
    mk = A["mk"][:, 0].float() if A["mk"].numel() else torch.full_like(eta_l, float("nan"))
    Hh = A["hebb2"][:, 0, 0, 5].float()
    wc = A["w2i"][:, 0, 5].float()
    prod = (eta_l.exp() * Hh.clamp_min(0)).clamp_min(1e-12).log()
    sgn = (1 - 2 * w.st_good[A["isl"], A["bx"], A["by"]]).float()          # good-type sign at the BIRTH position
    sgn_now = (1 - 2 * w.st_good[A["isl"], A["x"], A["y"]]).float()
    lo, hi = float(w._tlo[T_LOGETA]), float(w._thi[T_LOGETA])
    for i in range(I):
        m = A["isl"] == i
        n = int(m.sum())
        r = dict(cell=cell, batch=batch, world=i, t=t, pop=n, births=int(w.next_id) - nb_prev,
                 delay_lo=int(w.cfg.st_delay_lo), delay_hi=int(w.cfg.st_delay_hi), cur_stage=getattr(w, "_cur_stage", ""))
        if n:
            def ms(v):
                return float(v[m].mean()), float(v[m].std()) if n > 1 else 0.0
            for nm, v in (("logeta", eta_l), ("mk", mk), ("H", Hh), ("w", wc), ("logetaH", prod)):
                r[nm + "_mean"], r[nm + "_sd"] = ms(v)
            r["delta"] = r["logeta_mean"] - r["mk_mean"]
            r["gen_mean"] = float(A["gen"][m].float().mean())
            r["clamp_lo"] = float((eta_l[m] <= lo + 1e-6).float().mean())
            r["clamp_hi"] = float((eta_l[m] >= hi - 1e-6).float().mean())
            r["frac_Hpos"] = float((Hh[m] > 0).float().mean())
            newb = m & (A["age"] < 5)  # at birth (before viability filtering acts)
            adult = m & (A["age"] >= 50)
            r["r_birth"] = corr(wc[newb], sgn[newb])
            r["r_census"] = corr(wc[adult], sgn_now[adult])
        rows.append(r)
    return rows


RLOG_KEYS = ["cell", "batch", "world", "t", "pop", "births", "delay_lo", "delay_hi", "cur_stage"] + [f"{nm}_{s}" for nm in ("logeta", "mk", "H", "w", "logetaH")
                                                               for s in ("mean", "sd")] +     ["delta", "gen_mean", "clamp_lo", "clamp_hi", "frac_Hpos", "r_birth", "r_census"]


def corr(a, b):
    if a.numel() < 10 or float(a.std()) < 1e-9 or float(b.std()) < 1e-9:
        return float("nan")
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def quick_voc(w, worlds=(0, 1, 2), n_trials=4, k=100, steps=600):
    """Adaptive curriculum: mean quick VoC_learn over a few worlds of the live population, at the CURRENT delay."""
    import h2h_v3
    spec = dict(run="expR/adaptive_check", t=w.t, cfg=dict(w.cfg.__dict__), pop=archive._pack(w.A, 64, w.I))
    vals = []
    for wi in worlds:
        if wi >= w.I or int((w.A["isl"] == wi).sum()) < 10:
            continue
        rows = h2h_v3.h2h_batch(spec, wi, arms=("freeze", "placebo"), n_trials=n_trials, k=k, steps=steps,
                                device=w.dev, run_key=f"adapt{w.t}", tail=200)
        f = [r["share"] for r in rows if r["arm"] == "freeze" and r["share"] == r["share"]]
        p = [r["share"] for r in rows if r["arm"] == "placebo" and r["share"] == r["share"]]
        if f and p:
            vals.append((0.5 - sum(f) / len(f)) - (0.5 - sum(p) / len(p)))
    return sum(vals) / len(vals) if vals else float("nan")


class Curriculum:
    """Delay schedule over st_delay_lo/hi (read by sim2 every step). State persists in cur.json (resume-safe)."""

    def __init__(self, spec, out_dir):
        self.s, self.path = spec, os.path.join(out_dir, "cur.json")
        st = json.load(open(self.path)) if os.path.exists(self.path) else dict(stage=0, gen0=0.0, log=[])
        self.stage, self.gen0, self.log = st["stage"], st["gen0"], st["log"]
        self.save()

    def save(self):
        with open(self.path, "w") as f:
            json.dump(dict(stage=self.stage, gen0=self.gen0, log=self.log), f)

    def apply(self, w):
        lo, hi = self.s["stages"][self.stage]
        w.cfg.st_delay_lo, w.cfg.st_delay_hi = int(lo), int(hi)
        w._cur_stage = self.stage

    def update(self, w):
        last = len(self.s["stages"]) - 1
        if self.stage >= last:
            return
        gm = float(w.A["gen"].float().mean()) if w.A["gen"].numel() else 0.0
        adv, why = False, ""
        if self.s["mode"] == "gens" and gm - self.gen0 >= self.s["every"]:
            adv, why = True, f"{self.s['every']} generations"
        elif self.s["mode"] == "adaptive" and w.t % self.s["check_every"] == 0 and w.t > 0:
            v = quick_voc(w)
            self.log.append(dict(t=w.t, stage=self.stage, voc=v))
            if v == v and v > self.s["thresh"]:
                adv, why = True, f"quick VoC {v:+.3f} > {self.s['thresh']}"
            elif gm - self.gen0 >= self.s["max_gens"]:
                adv, why = True, f"max {self.s['max_gens']} generations (VoC {v:+.3f})"
        if adv:
            self.stage += 1
            self.gen0 = gm
            self.log.append(dict(t=w.t, advanced_to=self.stage, gen_mean=round(gm, 1), why=why))
            self.apply(w)
            print(f"t={w.t} curriculum -> stage {self.stage} {self.s['stages'][self.stage]} ({why})", flush=True)
        self.save()


def run_evo(cell, tox, batch, eta0=None, steps=30000, n_per=900, n_worlds=6, device="cpu", out_dir=None,
            log_every=200, ckpt_every=2500, j_mut=None):
    spec_c = CELLS[cell]
    eta0 = spec_c.get("eta0", eta0)
    assert eta0 is not None, f"{cell}: eta0 comes from R0 (--eta0)"
    st_T = spec_c["st_T"]
    out_dir = out_dir or os.path.join(HERE, "runs", "expR", f"{cell}_T{tox}_b{batch}")
    os.makedirs(out_dir, exist_ok=True)
    ck = os.path.join(out_dir, "ckpt.pt")
    spec = bg()
    isl0 = {kk: v for kk, v in spec["cfg"]["islands"][0].items() if kk not in ("abl", "st_tox_i", "name")}
    islands = [dict(isl0, name=f"{cell}_T{tox}_b{batch}_w{i}") for i in range(n_worlds)]
    seed = zlib.crc32(f"expR|{cell}|{tox}|{batch}".encode()) % (2 ** 31)
    extra = dict(marker=True, mut_mask=mask_for(cell), max_agents=8000 * n_worlds,
                 st_global_good=spec_c.get("st_global_good", -1))
    if cell == "R3_full":  # J's whole-genome mutation settings (from the Exp J config), no mask
        extra.update(j_mut or {})
        extra["mut_mask"] = []
    c = base_cfg(spec, islands, tox, seed, st_T, extra)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(dict(cell=cell, tox=tox, batch=batch, eta0=eta0, cfg=c, harness=commit()), f, default=str)
    w = World2(Config2(**c), device=device)
    if os.path.exists(ck):
        w.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False), keep_cfg=True)
        print(f"resumed at t={w.t}", flush=True)
    else:
        e = to_entrant(spec["pop"])
        g = torch.Generator().manual_seed(seed)
        n = n_per * n_worlds
        G = genome(e, median_body(spec), n, eta0, spec_c["H"], spec_c["w"])
        place(w, G, torch.arange(n_worlds).repeat_interleave(n_per), torch.zeros(n, dtype=torch.long),
              torch.zeros(n, dtype=torch.long), g)
    assert_pinned(w, tox, st_T)
    cur = Curriculum(spec_c["cur"], out_dir) if spec_c.get("cur") else None
    if cur:
        assert w.cfg.st_delay, "the curriculum needs the delayed-toxin world"
        cur.apply(w)
    logp = os.path.join(out_dir, "rlog.csv")
    if os.path.exists(logp):  # fresh start: new log; resume: keep only rows logged before the checkpoint
        keep = [r for r in csv.DictReader(open(logp)) if int(r["t"]) < w.t] if w.t > 0 else []
        with open(logp, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=RLOG_KEYS)
            wr.writeheader()
            wr.writerows(keep)
    else:
        with open(logp, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=RLOG_KEYS).writeheader()

    def log(nb):
        with open(logp, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=RLOG_KEYS, restval="").writerows(rlog_rows(w, w.t, cell, batch, nb))
        return int(w.next_id)

    nb_prev = int(w.next_id)
    while w.t < steps:
        if cur and w.t % log_every == 0:
            cur.update(w)
        if w.t % log_every == 0:
            nb_prev = log(nb_prev)
            if w.A["E"].numel() == 0:
                break
        if cell.startswith("R3") and w.t in R3_CHECKS:
            archive.snapshot(w, out_dir, f"R3 check t={w.t}", tags=["rcheck"])
        if w.t % ckpt_every == 0 and w.t > 0:
            torch.save(w.state_dict(), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        w.step()
    if cell.startswith("R3") and w.t in R3_CHECKS:
        archive.snapshot(w, out_dir, f"R3 check t={w.t}", tags=["rcheck"])
    if w.t % log_every == 0:
        log(nb_prev)
    torch.save(w.state_dict(), ck)
    w.check_conservation()
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("r0", "evo"))
    ap.add_argument("--tox", type=float, required=True)
    ap.add_argument("--arena", choices=("main", "placebo"), default="main")
    ap.add_argument("--eta", type=float, default=0.03)
    ap.add_argument("--part", type=int, default=None, choices=(0, 1, 2))
    ap.add_argument("--cell", choices=sorted(CELLS))
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--eta0", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--n-per", type=int, default=900)
    ap.add_argument("--n-worlds", type=int, default=6)
    ap.add_argument("--j-mut", default="", help="R3_full: JSON of J's mutation settings")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vram-gb", type=float, default=0.0)
    a = ap.parse_args()
    if a.vram_gb > 0 and a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot))
    if a.mode == "r0":
        rows = run_r0(a.tox, a.arena, a.eta, steps=a.steps or 600, device=a.device, out_dir=a.out, part=a.part)
        last = [r for r in rows if r["t"] == rows[-1]["t"]]
        print(json.dumps({hv: [sum(r["n0"] for r in last if r["H"] == hv), sum(r["n1"] for r in last if r["H"] == hv)]
                          for hv in sorted({r["H"] for r in rows})}), flush=True)
    else:
        jm = json.loads(a.j_mut) if a.j_mut else None
        run_evo(a.cell, a.tox, a.batch, eta0=a.eta0, steps=a.steps or 30000, n_per=a.n_per, n_worlds=a.n_worlds,
                device=a.device, out_dir=a.out, j_mut=jm)
        print("done", flush=True)


if __name__ == "__main__":
    main()
