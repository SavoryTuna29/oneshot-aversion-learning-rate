"""Open-ended artificial-life world with strictly conserved energy.

Energy lives in four pools per island:  soil (free pool) -> plants -> agent bodies -> corpses -> soil.
Every transfer is an exact move between pools; all "losses" (metabolism, waste, decay) go to soil.
A tripwire checks per-island totals against a ledger (initial energy +/- migration flux).

Everything is vectorised in torch so the same code runs on CPU or CUDA.
Energy quantities are float64; brains are float32.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict

import torch

DIRS = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]  # stay, +x, -x, +y, -y
N_OWN = 8
N_DIR_CH = 4  # plant, corpse, density, relative size
NI = N_OWN + 4 * 2 * N_DIR_CH  # 40 sensory inputs
NH = 16
NX = NI + NH  # brain input incl. recurrent hidden
NO = 9  # 5 move logits, eat, attack, reproduce, modulator
# trait columns
T_LOGSIZE, T_SPEED, T_RANGE, T_DIET, T_FRAC, T_LOGETA = range(6)
NT = 6
RARE_N = 300  # subsample size for rarefied novelty
T_LO = [math.log(0.3), 0.1, 1.0, 0.0, 0.1, math.log(1e-4)]
T_HI = [math.log(3.0), 1.0, 6.0, 1.0, 0.7, math.log(0.3)]


def default_islands():
    return [
        dict(name="lush", growth=0.04, season_amp=0.0, season_T=1500, patchy=0.0, energy_mult=1.0),
        dict(name="patchy", growth=0.04, season_amp=0.0, season_T=1500, patchy=1.0, energy_mult=1.0),
        dict(name="seasonal", growth=0.04, season_amp=0.9, season_T=1500, patchy=0.0, energy_mult=1.0),
        dict(name="poor", growth=0.025, season_amp=0.0, season_T=1500, patchy=0.0, energy_mult=0.6),
    ]


@dataclass
class Config:
    W: int = 48
    H: int = 48
    islands: list = field(default_factory=default_islands)
    energy_per_cell: float = 1.5
    plant_cap: float = 1.0
    plant_seed: float = 0.002  # spontaneous regrowth, fraction of cap per step (still paid from soil)
    soil_max_draw: float = 0.5  # max fraction of soil that can become plants per step
    growth_mode: str = "logistic"  # "logistic" (r001) or "chemostat"
    soil_halfsat: float = 0.5  # chemostat: soil per cell at which regrowth runs at half speed
    growth_mult: float = 1.0  # global multiplier on island growth rates
    corpse_decay: float = 0.02
    init_agents: int = 150
    max_agents: int = 20000  # safety cap on births (energy normally limits population far earlier)
    # metabolism
    metab_base: float = 0.008  # * size^0.75
    sense_cost: float = 0.0015  # * range
    move_cost: float = 0.008  # * size * speed, when moving
    attack_cost: float = 0.01  # * size
    bite: float = 0.25  # * size
    stomach: float = 4.0  # max energy = stomach * body
    eff_lo: float = 0.1
    eff_hi: float = 0.85
    eff_shape: float = 1.0  # <1: concave trade-off (generalists penalised less), >1: convex
    kill_feed: float = 0.0  # fraction of a kill the killer eats immediately (rest -> corpse)
    attack_steep: float = 4.0
    attack_bias: float = -1.0
    repro_fixed_cost: float = 0.05
    child_min_body_mult: float = 1.5
    # brains
    plastic: bool = True
    neuromod: bool = False
    w_clip: float = 3.0
    # mutation
    mut_w: float = 0.05
    mut_hebb: float = 0.01
    mut_traits: list = field(default_factory=lambda: [0.05, 0.03, 0.2, 0.04, 0.03, 0.1])
    # migration
    mig_interval: int = 150
    mig_per_island: int = 1
    # bookkeeping
    check_every: int = 50
    cons_tol: float = 1e-8
    adult_age: int = 20
    seed: int = 0


class ConservationError(RuntimeError):
    pass


class World:
    def __init__(self, cfg: Config, device="cpu"):
        self.cfg = cfg
        self.dev = torch.device(device)
        self.g = torch.Generator(device=self.dev).manual_seed(cfg.seed)
        I, W, H = len(cfg.islands), cfg.W, cfg.H
        self.I, self.W, self.H, self.C = I, W, H, I * W * H
        self.t = 0
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.cap = torch.full((I, W, H), cfg.plant_cap, **f64)
        for i, isl in enumerate(cfg.islands):
            if isl.get("patchy", 0) > 0:
                z = torch.randn(W, H, generator=self.g, **f64)
                for _ in range(6):
                    z = sum(torch.roll(z, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
                z = (z - z.mean()) / z.std()
                self.cap[i] = cfg.plant_cap * 2 * torch.sigmoid(4 * isl["patchy"] * z)
        self.growth = torch.tensor([isl["growth"] for isl in cfg.islands], **f64)
        totals = torch.tensor([W * H * cfg.energy_per_cell * isl.get("energy_mult", 1.0) for isl in cfg.islands], **f64)
        self.plant = 0.3 * self.cap.clone()
        self.corpse = torch.zeros((I, W, H), **f64)
        self.A = self._random_agents(cfg.init_agents * I)
        agentE = torch.zeros(I, **f64).index_add_(0, self.A["isl"], self.A["E"])
        self.soil = totals - self.plant.sum((1, 2)) - agentE
        assert (self.soil > 0).all(), "initial energy budget too small"
        self.ledger = totals.clone()  # expected per-island energy (moves only with migration)
        self.next_id = int(self.A["E"].shape[0])
        self.archive = [dict() for _ in range(I)]  # behaviour-bin -> first step established
        self.archive_rare = [dict() for _ in range(I)]
        self.g2 = torch.Generator(device=self.dev).manual_seed(cfg.seed + 1000)
        self.reset_window()

    # ------------------------------------------------------------------ agents
    def _random_agents(self, n):
        cfg, d, g = self.cfg, self.dev, self.g
        I, W, H = self.I, self.W, self.H
        lo = torch.tensor(T_LO, device=d)
        hi = torch.tensor(T_HI, device=d)
        traits = lo + (hi - lo) * torch.rand(n, NT, generator=g, device=d)
        traits[:, T_LOGSIZE] = math.log(1.0) + 0.2 * torch.randn(n, generator=g, device=d)
        traits[:, T_DIET] = 0.15 * torch.rand(n, generator=g, device=d)  # start as herbivores
        traits[:, T_LOGETA] = math.log(0.01)
        traits = torch.max(torch.min(traits, hi), lo)
        w1 = 0.3 * torch.randn(n, NX, NH, generator=g, device=d)
        w2 = 0.3 * torch.randn(n, NH, NO, generator=g, device=d)
        b1 = torch.zeros(n, NH, device=d)
        b2 = torch.zeros(n, NO, device=d)
        b2[:, 5] = 1.5   # eat
        b2[:, 6] = -1.0  # attack
        b2[:, 7] = 1.0   # reproduce
        hebb1 = 0.01 * torch.randn(n, 4, NX, NH, generator=g, device=d)
        hebb2 = 0.01 * torch.randn(n, 4, NH, NO, generator=g, device=d)
        isl = torch.arange(n, device=d) % I
        size = traits[:, T_LOGSIZE].exp().double()
        return self._make(traits, w1, w2, b1, b2, hebb1, hebb2, isl,
                          torch.randint(0, W, (n,), generator=g, device=d),
                          torch.randint(0, H, (n,), generator=g, device=d),
                          E=2.0 * size, gen=torch.zeros(n, dtype=torch.long, device=d),
                          ids=torch.arange(n, device=d))

    def _make(self, traits, w1, w2, b1, b2, hebb1, hebb2, isl, x, y, E, gen, ids):
        n = traits.shape[0]
        d = self.dev
        z = lambda: torch.zeros(n, device=d)
        return dict(
            traits=traits, w1i=w1, w2i=w2, b1=b1, b2=b2, hebb1=hebb1, hebb2=hebb2,
            w1=w1.clone(), w2=w2.clone(), h=torch.zeros(n, NH, device=d),
            isl=isl, x=x, y=y, E=E, gen=gen, id=ids,
            age=torch.zeros(n, dtype=torch.long, device=d),
            n_att=z(), n_move=z(), in_plant=z(), in_meat=z(), hurt=z(),
        )

    @staticmethod
    def _filter(A, m):
        return {k: v[m] for k, v in A.items()}

    @staticmethod
    def _cat(A, B):
        return {k: torch.cat([A[k], B[k]]) for k in A}

    # ------------------------------------------------------------------ helpers
    def cell(self, A=None):
        A = self.A if A is None else A
        return (A["isl"] * self.W + A["x"]) * self.H + A["y"]

    def reset_window(self):
        I, d = self.I, self.dev
        self.win = dict(
            births=torch.zeros(I, device=d), starve=torch.zeros(I, device=d), killed=torch.zeros(I, device=d),
            kills=torch.zeros(I, 3, 3, device=d), plant_in=torch.zeros(I, device=d),
            meat_in=torch.zeros(I, device=d), parent_age=torch.zeros(I, device=d),
            mig_in=torch.zeros(I, device=d), steps=0,
        )

    def totals(self):
        A = self.A
        agentE = torch.zeros(self.I, dtype=torch.float64, device=self.dev).index_add_(0, A["isl"], A["E"])
        return dict(soil=self.soil.clone(), plant=self.plant.sum((1, 2)), corpse=self.corpse.sum((1, 2)), agent=agentE)

    def check_conservation(self):
        T = self.totals()
        tot = T["soil"] + T["plant"] + T["corpse"] + T["agent"]
        err = ((tot - self.ledger).abs() / self.ledger).max().item()
        self.last_cons_err = err
        if err > self.cfg.cons_tol or not math.isfinite(err):
            raise ConservationError(f"step {self.t}: relative conservation error {err:.3e}; "
                                    f"totals={tot.tolist()} ledger={self.ledger.tolist()}")
        return err

    def diet_class(self, A=None):
        A = self.A if A is None else A
        dd = A["traits"][:, T_DIET]
        return (dd > 1 / 3).long() + (dd > 2 / 3).long()

    # ------------------------------------------------------------------ sensing
    def _fields(self):
        A = self.A
        C, d = self.C, self.dev
        c = self.cell()
        size = A["traits"][:, T_LOGSIZE].exp()
        dens = torch.zeros(C, device=d).index_add_(0, c, torch.ones_like(size))
        mass = torch.zeros(C, device=d).index_add_(0, c, size)
        F = torch.stack([self.plant.reshape(-1).float(), self.corpse.reshape(-1).float(), dens, mass])
        F4 = F.view(4, self.I, self.W, self.H)
        B = sum(torch.roll(F4, (a, b), (2, 3)) for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
        return F, B.reshape(4, -1), dens, mass

    def _sense(self):
        A = self.A
        F, B, dens, mass = self._fields()
        W, H = self.W, self.H
        n = A["E"].shape[0]
        c = self.cell()
        size = A["traits"][:, T_LOGSIZE].exp()
        logs = size.log()
        body = size.double()
        inp = torch.empty(n, NI, device=self.dev)
        od = dens[c] - 1
        om = mass[c] - size
        inp[:, 0] = F[0, c]
        inp[:, 1] = torch.tanh(F[1, c])
        inp[:, 2] = torch.tanh(od / 2)
        inp[:, 3] = torch.where(od > 0, (om.clamp_min(1e-6) / od.clamp_min(1)).log() - logs, torch.zeros_like(od)).clamp(-2, 2)
        inp[:, 4] = torch.tanh(((A["E"] - body) / body).float())
        inp[:, 5] = A["hurt"]
        inp[:, 6] = 1.0
        inp[:, 7] = torch.randn(n, generator=self.g, device=self.dev)
        R = A["traits"][:, T_RANGE].round().long()
        k = N_OWN
        base = A["isl"] * W * H
        for (dx, dy) in DIRS[1:]:
            for dist, src in ((1, F), (None, B)):
                step = 1 if dist == 1 else R
                xx = (A["x"] + dx * step) % W
                yy = (A["y"] + dy * step) % H
                cc = base + xx * H + yy
                v = src[:, cc]
                inp[:, k] = v[0]
                inp[:, k + 1] = torch.tanh(v[1])
                inp[:, k + 2] = torch.tanh(v[2] / 2)
                inp[:, k + 3] = torch.where(v[2] > 0.05, (v[3].clamp_min(1e-6) / v[2].clamp_min(0.05)).log() - logs,
                                            torch.zeros_like(logs)).clamp(-2, 2)
                k += 4
        return inp

    # ------------------------------------------------------------------ brain
    def _think(self, inp):
        A, cfg = self.A, self.cfg
        X = torch.cat([inp, A["h"]], 1)
        h = torch.tanh(torch.bmm(X.unsqueeze(1), A["w1"]).squeeze(1) + A["b1"])
        out = torch.bmm(h.unsqueeze(1), A["w2"]).squeeze(1) + A["b2"]
        A["h"] = h
        if cfg.plastic:
            eta = A["traits"][:, T_LOGETA].exp()
            if cfg.neuromod:
                eta = eta * (1 + torch.tanh(out[:, 8]))
            post2 = torch.tanh(out)
            for w, H_, pre, post in ((A["w1"], A["hebb1"], X, h), (A["w2"], A["hebb2"], h, post2)):
                dw = (H_[:, 0] * pre.unsqueeze(2) * post.unsqueeze(1) + H_[:, 1] * pre.unsqueeze(2)
                      + H_[:, 2] * post.unsqueeze(1) + H_[:, 3])
                w.add_(eta.view(-1, 1, 1) * dw).clamp_(-cfg.w_clip, cfg.w_clip)
        return out

    # ------------------------------------------------------------------ step
    def _to_soil(self, isl, amount):
        self.soil.index_add_(0, isl, amount)

    def step(self):
        cfg, d, g = self.cfg, self.dev, self.g
        A = self.A
        W, H = self.W, self.H
        n = A["E"].shape[0]
        if n == 0:
            self._environment()
            self.t += 1
            return
        win = self.win
        win["steps"] += 1
        tr = A["traits"]
        size = tr[:, T_LOGSIZE].exp()
        body = size.double()
        speed, diet = tr[:, T_SPEED], tr[:, T_DIET]

        out = self._think(self._sense())
        move = out[:, :5].argmax(1)
        eat = out[:, 5] > 0
        attack = out[:, 6] > 0
        repro = out[:, 7] > 0

        # --- movement
        moving = (move != 0) & (torch.rand(n, generator=g, device=d) < speed)
        dirs = torch.tensor(DIRS, device=d)
        mv = dirs[move] * moving.unsqueeze(1).long()
        A["x"] = (A["x"] + mv[:, 0]) % W
        A["y"] = (A["y"] + mv[:, 1]) % H
        A["n_move"] += moving.float()

        # --- metabolism (all to soil)
        cost = (cfg.metab_base * size.pow(0.75) + cfg.sense_cost * tr[:, T_RANGE]
                + cfg.move_cost * size * speed * moving.float() + cfg.attack_cost * size * attack.float()).double()
        cost = torch.minimum(cost, A["E"])
        A["E"] -= cost
        self._to_soil(A["isl"], cost)

        c = self.cell()
        dead = torch.zeros(n, dtype=torch.bool, device=d)
        dd = diet.double()
        plant_eff = cfg.eff_lo + (cfg.eff_hi - cfg.eff_lo) * (1 - dd) ** cfg.eff_shape
        meat_eff = cfg.eff_lo + (cfg.eff_hi - cfg.eff_lo) * dd ** cfg.eff_shape
        killers = torch.zeros(0, dtype=torch.long, device=d)
        A["hurt"].zero_()

        # --- attack: each attacker picks a random other agent in its cell
        att_idx = attack.nonzero().squeeze(1)
        if att_idx.numel() > 0:
            A["n_att"] += attack.float()
            order = torch.argsort(c)
            counts = torch.bincount(c, minlength=self.C)
            start = counts.cumsum(0) - counts
            rank = torch.empty_like(order)
            rank[order] = torch.arange(n, device=d)
            ca = c[att_idx]
            cnt = counts[ca]
            ok = cnt >= 2
            att_idx, ca, cnt = att_idx[ok], ca[ok], cnt[ok]
            if att_idx.numel() > 0:
                r = (torch.rand(att_idx.numel(), generator=g, device=d) * (cnt - 1).float()).long()
                r = torch.minimum(r, cnt - 2)
                myrank = rank[att_idx] - start[ca]
                r = r + (r >= myrank).long()
                tgt = order[start[ca] + r]
                p = torch.sigmoid(cfg.attack_steep * (tr[att_idx, T_LOGSIZE] - tr[tgt, T_LOGSIZE]) + cfg.attack_bias)
                win_ = torch.rand(att_idx.numel(), generator=g, device=d) < p
                A["hurt"][tgt] = 1.0
                killers, victims = att_idx[win_], tgt[win_]
                # only attackers that are not killed themselves count; a victim may be claimed by several
                dead[victims] = True
                if victims.numel() > 0:
                    dc = self.diet_class()
                    kk = A["isl"][killers] * 9 + dc[killers] * 3 + dc[victims]
                    win["kills"] += torch.bincount(kk, minlength=self.I * 9).view(self.I, 3, 3).float()
            vic = dead.nonzero().squeeze(1)
            if vic.numel() > 0:
                win["killed"] += torch.bincount(A["isl"][vic], minlength=self.I).float()
                Ev = A["E"][vic].clone()
                if cfg.kill_feed > 0 and killers.numel() > 0:
                    # the (one) successful killer of each victim eats part of it immediately
                    owner = torch.full((n,), -1, dtype=torch.long, device=d)
                    owner[victims] = killers
                    kv = owner[vic]
                    okk = (kv >= 0) & ~dead[kv.clamp_min(0)]
                    vi_ = okk.nonzero().squeeze(1)
                    kv_ = kv[vi_]
                    room_k = (cfg.stomach * body[kv_] - A["E"][kv_]).clamp_min(0)
                    take = torch.minimum(cfg.kill_feed * Ev[vi_], room_k)
                    gain = take * meat_eff[kv_]
                    A["E"].index_add_(0, kv_, gain)
                    self._to_soil(A["isl"][kv_], take - gain)
                    Ev.index_add_(0, vi_, -take)
                    A["in_meat"].index_add_(0, kv_, gain.float())
                    win["meat_in"] += torch.zeros(self.I, dtype=torch.float64, device=d).index_add_(
                        0, A["isl"][kv_], gain).float()
                self.corpse.view(-1).index_add_(0, c[vic], Ev)
                A["E"][vic] = 0.0

        # --- eating (plants and corpses, proportional sharing under contention)
        alive = ~dead
        eaters = (eat & alive).double()
        room = (cfg.stomach * body - A["E"]).clamp_min(0)
        demand = torch.minimum((cfg.bite * size).double(), room) * eaters
        pf, cf = self.plant.view(-1), self.corpse.view(-1)
        for pool, eff, key in ((pf, plant_eff, "in_plant"), (cf, meat_eff, "in_meat")):
            tot_dem = torch.zeros(self.C, dtype=torch.float64, device=d).index_add_(0, c, demand)
            avail = pool.clamp_min(0)
            factor = torch.where(tot_dem > 0, torch.minimum(torch.ones_like(avail), avail / tot_dem.clamp_min(1e-300)),
                                 torch.zeros_like(avail))
            take = demand * factor[c]
            pool.index_add_(0, c, -take)
            gain = take * eff
            A["E"] += gain
            self._to_soil(A["isl"], take - gain)
            A[key] += gain.float()
            wk = "plant_in" if key == "in_plant" else "meat_in"
            win[wk] += torch.zeros(self.I, dtype=torch.float64, device=d).index_add_(0, A["isl"], gain).float()

        # --- reproduction
        newborn = None
        cand = (repro & alive).nonzero().squeeze(1)
        if cand.numel() > 0 and n < cfg.max_agents:
            cand = cand[: max(0, cfg.max_agents - n)]
            child = self._mutate(cand)
            csize = child["traits"][:, T_LOGSIZE].exp().double()
            cE = A["E"][cand] * tr[cand, T_FRAC].double()
            fee = cfg.repro_fixed_cost * csize
            ok = (cE >= cfg.child_min_body_mult * csize) & (A["E"][cand] - cE - fee >= 1.1 * body[cand])
            if ok.any():
                child = self._filter(child, ok)
                par = cand[ok]
                cE, fee = cE[ok], fee[ok]
                A["E"].index_add_(0, par, -(cE + fee))
                self._to_soil(A["isl"][par], fee)
                child["E"] = cE
                win["births"] += torch.bincount(A["isl"][par], minlength=self.I).float()
                win["parent_age"] += torch.zeros(self.I, device=d).index_add_(0, A["isl"][par], A["age"][par].float())
                newborn = child

        # --- starvation
        starve = alive & (A["E"] < body)
        sv = starve.nonzero().squeeze(1)
        if sv.numel() > 0:
            win["starve"] += torch.bincount(A["isl"][sv], minlength=self.I).float()
            self.corpse.view(-1).index_add_(0, c[sv], A["E"][sv])
            A["E"][sv] = 0.0
            dead |= starve

        A["age"] += 1
        self.A = self._filter(A, ~dead)
        if newborn is not None:
            self.A = self._cat(self.A, newborn)

        self._environment()
        self.t += 1
        if cfg.mig_interval > 0 and self.t % cfg.mig_interval == 0:
            self._migrate()
        if self.t % cfg.check_every == 0:
            self.check_conservation()

    def _mutate(self, idx):
        A, cfg, g, d = self.A, self.cfg, self.g, self.dev
        m = idx.numel()
        rn = lambda *s: torch.randn(*s, generator=g, device=d)
        lo = torch.tensor(T_LO, device=d)
        hi = torch.tensor(T_HI, device=d)
        traits = A["traits"][idx] + rn(m, NT) * torch.tensor(cfg.mut_traits, device=d)
        traits = torch.max(torch.min(traits, hi), lo)
        w1 = A["w1i"][idx] + cfg.mut_w * rn(m, NX, NH)
        w2 = A["w2i"][idx] + cfg.mut_w * rn(m, NH, NO)
        b1 = A["b1"][idx] + cfg.mut_w * rn(m, NH)
        b2 = A["b2"][idx] + cfg.mut_w * rn(m, NO)
        h1 = A["hebb1"][idx] + cfg.mut_hebb * rn(m, 4, NX, NH)
        h2 = A["hebb2"][idx] + cfg.mut_hebb * rn(m, 4, NH, NO)
        ids = torch.arange(self.next_id, self.next_id + m, device=d)
        self.next_id += m
        return self._make(traits, w1, w2, b1, b2, h1, h2, A["isl"][idx].clone(), A["x"][idx].clone(),
                          A["y"][idx].clone(), E=torch.zeros(m, dtype=torch.float64, device=d),
                          gen=A["gen"][idx] + 1, ids=ids)

    def _environment(self):
        cfg = self.cfg
        # plants grow from soil (logistic + seeding), capped by available soil
        ph = torch.tensor([2 * math.pi * self.t / isl.get("season_T", 1500) for isl in cfg.islands],
                          dtype=torch.float64, device=self.dev)
        amp = torch.tensor([isl.get("season_amp", 0.0) for isl in cfg.islands], dtype=torch.float64, device=self.dev)
        r = (cfg.growth_mult * self.growth * (1 + amp * torch.sin(ph))).clamp_min(0).view(-1, 1, 1)
        P = self.plant.clamp_min(0)
        if cfg.growth_mode == "chemostat":
            # regrowth toward capacity, rate saturating in soil energy: soil becomes the binding resource
            area = self.W * self.H
            sfrac = (self.soil / (self.soil + cfg.soil_halfsat * area)).view(-1, 1, 1)
            grow = (r * sfrac * (self.cap - P)).clamp_min(0)
        else:
            grow = (r * P * (1 - P / self.cap.clamp_min(1e-9)) + cfg.plant_seed * self.cap * (r > 0)).clamp_min(0)
        grow = torch.minimum(grow, (self.cap - P).clamp_min(0))
        G = grow.sum((1, 2))
        scale = torch.where(G > 0, torch.minimum(torch.ones_like(G), cfg.soil_max_draw * self.soil / G.clamp_min(1e-300)),
                            torch.zeros_like(G))
        grow = grow * scale.view(-1, 1, 1)
        self.plant += grow
        self.soil -= grow.sum((1, 2))
        # corpses decay to soil
        dec = self.corpse.clamp_min(0) * cfg.corpse_decay
        self.corpse -= dec
        self.soil += dec.sum((1, 2))

    def _migrate(self):
        cfg, g, d = self.cfg, self.g, self.dev
        A = self.A
        if self.I < 2 or A["E"].shape[0] == 0:
            return
        for src in range(self.I):
            members = (A["isl"] == src).nonzero().squeeze(1)
            if members.numel() == 0:
                continue
            k = min(cfg.mig_per_island, members.numel())
            pick = members[torch.randperm(members.numel(), generator=g, device=d)[:k]]
            dst = (src + 1 + torch.randint(0, self.I - 1, (k,), generator=g, device=d)) % self.I
            E = A["E"][pick]
            self.ledger[src] -= E.sum()
            self.ledger.index_add_(0, dst, E)
            A["isl"][pick] = dst
            A["x"][pick] = torch.randint(0, self.W, (k,), generator=g, device=d)
            A["y"][pick] = torch.randint(0, self.H, (k,), generator=g, device=d)
            self.win["mig_in"] += torch.bincount(dst, minlength=self.I).float()

    # ------------------------------------------------------------------ metrics
    def behaviour_bins(self):
        """Discretised phenotype+behaviour descriptor per adult agent -> int bin id (432 bins)."""
        A = self.A
        tr = A["traits"]
        age = A["age"].float().clamp_min(1)
        diet = (tr[:, T_DIET] * 4).long().clamp(0, 3)
        sz = ((tr[:, T_LOGSIZE] - T_LO[0]) / (T_HI[0] - T_LO[0]) * 4).long().clamp(0, 3)
        ar = A["n_att"] / age
        att = (ar > 0.05).long() + (ar > 0.3).long()
        mr = A["n_move"] / age
        mov = (mr > 0.2).long() + (mr > 0.6).long()
        tot = A["in_plant"] + A["in_meat"]
        mf = A["in_meat"] / tot.clamp_min(1e-9)
        meat = (mf > 0.2).long() + (mf > 0.8).long()
        return (((diet * 4 + sz) * 3 + att) * 3 + mov) * 3 + meat

    def metrics(self):
        """One dict per island for the current logging window."""
        A, cfg, win = self.A, self.cfg, self.win
        T = self.totals()
        steps = max(win["steps"], 1)
        rows = []
        adult = A["age"] >= cfg.adult_age
        bins = self.behaviour_bins()
        dc = self.diet_class()
        for i in range(self.I):
            m = A["isl"] == i
            n = int(m.sum())
            row = dict(step=self.t, island=i, name=cfg.islands[i]["name"], pop=n,
                       soil=T["soil"][i].item(), plant=T["plant"][i].item(), corpse=T["corpse"][i].item(),
                       agentE=T["agent"][i].item(), cons_err=getattr(self, "last_cons_err", 0.0),
                       births=win["births"][i].item(), starve=win["starve"][i].item(), killed=win["killed"][i].item(),
                       plant_in=win["plant_in"][i].item() / steps, meat_in=win["meat_in"][i].item() / steps,
                       mig_in=win["mig_in"][i].item())
            row["gen_time"] = win["parent_age"][i].item() / max(win["births"][i].item(), 1)
            K = win["kills"][i]
            for a, an in enumerate("hoc"):
                for b, bn in enumerate("hoc"):
                    row[f"k_{an}{bn}"] = K[a, b].item()
            if n > 0:
                tr = A["traits"][m]
                row.update(size=tr[:, T_LOGSIZE].exp().mean().item(), speed=tr[:, T_SPEED].mean().item(),
                           range=tr[:, T_RANGE].mean().item(), diet=tr[:, T_DIET].mean().item(),
                           diet_sd=tr[:, T_DIET].std().item() if n > 1 else 0.0,
                           eta=tr[:, T_LOGETA].exp().mean().item(),
                           gen_mean=A["gen"][m].float().mean().item(), gen_max=int(A["gen"][m].max()),
                           att_rate=(A["n_att"][m] / A["age"][m].float().clamp_min(1)).mean().item())
                for k, nm in enumerate(("f_herb", "f_omni", "f_carn")):
                    row[nm] = (dc[m] == k).float().mean().item()
                # genetic diversity: mean distance between random pairs of initial weights
                idx = m.nonzero().squeeze(1)
                if n > 2:
                    p = idx[torch.randint(0, n, (64,), generator=self.g, device=self.dev)]
                    q = idx[torch.randint(0, n, (64,), generator=self.g, device=self.dev)]
                    row["gdiv"] = (A["w1i"][p] - A["w1i"][q]).flatten(1).norm(dim=1).mean().item()
                else:
                    row["gdiv"] = 0.0
                ma = m & adult
                b = bins[ma]
                if b.numel() > 0:
                    cnt = torch.bincount(b, minlength=432).float()
                    pr = cnt[cnt > 0] / cnt.sum()
                    row["bins_occ"] = int((cnt >= 3).sum())
                    row["entropy"] = float(-(pr * pr.log()).sum())
                    new = 0
                    for bid in (cnt >= 3).nonzero().squeeze(1).tolist():
                        if bid not in self.archive[i]:
                            self.archive[i][bid] = self.t
                            new += 1
                    row["new_bins"] = new
                    # rarefied: same counts on a fixed-size random subsample (removes population-size bias)
                    k = min(RARE_N, b.numel())
                    sub = b[torch.randperm(b.numel(), generator=self.g2, device=self.dev)[:k]]
                    cr = torch.bincount(sub, minlength=432)
                    est = (cr >= 3).nonzero().squeeze(1).tolist()
                    row["bins_rare"] = len(est)
                    nr = 0
                    for bid in est:
                        if bid not in self.archive_rare[i]:
                            self.archive_rare[i][bid] = self.t
                            nr += 1
                    row["new_rare"] = nr
                else:
                    row.update(bins_occ=0, entropy=0.0, new_bins=0, bins_rare=0, new_rare=0)
            else:
                row.update(size=0, speed=0, range=0, diet=0, diet_sd=0, eta=0, gen_mean=0, gen_max=0, att_rate=0,
                           f_herb=0, f_omni=0, f_carn=0, gdiv=0, bins_occ=0, entropy=0.0, new_bins=0)
            row["cum_bins"] = len(self.archive[i])
            row["cum_rare"] = len(self.archive_rare[i])
            rows.append(row)
        self.reset_window()
        return rows

    # ------------------------------------------------------------------ checkpoint
    def state_dict(self):
        return dict(t=self.t, cap=self.cap, growth=self.growth, plant=self.plant, corpse=self.corpse, soil=self.soil,
                    ledger=self.ledger, A=self.A, next_id=self.next_id, archive=self.archive,
                    archive_rare=self.archive_rare,
                    rng=self.g.get_state(), cfg=asdict(self.cfg))

    def load_state_dict(self, s, keep_cfg=True):
        """Load a checkpoint. With keep_cfg=True the *current* config is kept (hot-swap mechanisms on resume)."""
        dv = self.dev
        self.t = s["t"]
        for k in ("cap", "plant", "corpse", "soil", "ledger"):
            setattr(self, k, s[k].to(dv).clone())
        self.A = {k: v.to(dv).clone() for k, v in s["A"].items()}
        self.next_id, self.archive = s["next_id"], s["archive"]
        self.archive_rare = s.get("archive_rare", [dict() for _ in range(self.I)])
        if not keep_cfg:
            self.cfg = Config(**s["cfg"])
        self.growth = torch.tensor([isl["growth"] for isl in self.cfg.islands], dtype=torch.float64, device=dv)
        try:
            self.g.set_state(s["rng"].to(self.g.get_state().device))
        except Exception:
            pass
        self.reset_window()
        self.check_conservation()
