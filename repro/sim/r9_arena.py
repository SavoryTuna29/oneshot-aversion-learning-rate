"""Panel r9 harness (designs/r9_step1.md): the J2 / R0 head-to-head arena with r9 comparators and readouts.
Learners (tag 1) vs naive frozen eat-all clones (tag 0, abl 1); placebo = tag 0 is the same learner (abl 7, read
nowhere); solo = separate learner-only and frozen-only islands (matched-population VoC).

--learner
  rw         two-sided delay-matched RW (sim2 rpe_trace "rw"), eta 0.3, H 1, w_cue 0
  osli       rw + latent-inhibition one-shot (K 4); add --li-decay / --li-reset for the r9 step-2 fixes
  misalign   rw with the window at 15-20 steps back (true data, wrong lag)
  cue        frozen, innate cue aversion w_cue (default -2.5: refuses cue +1); mirrors counterbalance the type
  oracle     frozen; eats iff the cell's type is the block's good type this epoch (sim2 oracle_tag)
  refuse     frozen eat-all that refuses each eat decision with prob --refuse-p (no information)
  ph / idbd / fixa   r9 step-3 associability arms (sim2 rw_assoc); see designs/r9_step3.md
Readouts (json):
  rows        n0 / n1 per island every 25 steps (VoC s fitted in r9_report.py, whole run and post-flip t >= 150)
  rates[q]    per tag: agent-steps, encounters / bites on good and on toxic plant cells
  lrs[q]      deaths-counted: agents born t in [150, 600]: mean offspring within 300 steps of birth (dead included),
              survival to age 300, n
  flip        counterfactual flip-rate of tag-1 plastic agents at the end (STANDARD_READOUTS)
  onelesson   tag-1 newborns' first illness: toxic type = latest toxic bite within 25 steps; window composition = types
              of real bites 5..10 steps before the onset (pure = all the toxic type); later same-epoch encounters ->
              P(eat) toxic type / other, right / wrong, split by pure / mixed
  python r9_arena.py --learner rw --arena h2h --seed s1 --out rw_h2h_s1 --device cuda
"""
import argparse
import json
import os
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from expR import base_cfg, bg, genome, median_body, place, to_entrant  # noqa: E402
from f1_crossing import decide  # noqa: E402
from sim2 import Config2, World2  # noqa: E402

ETA, H, K, TRIALS = 0.3, 1.0, 100, 4
FROZEN = ("cue", "oracle", "refuse")


def peak_ram_gb():
    """Peak working set of this process (Windows), for measured per-job RAM in the pool stages."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        h = k32.GetCurrentProcess()
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not k32.K32GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
            return None
        return round(c.PeakWorkingSetSize / 2 ** 30, 3)
    except Exception:
        return None


def learner_cfg(a):
    x = dict(rpe_trace="rw")
    if a.learner == "osli":
        x.update(rw_novel_k=4.0, rw_novel_mode="li")
        if a.li_decay > 0 or a.li_reset or a.li_strict:  # r9 step-2 fixes (BUGS F-2)
            x.update(rw_li_decay=a.li_decay, rw_li_reset=bool(a.li_reset), rw_li_strict=bool(a.li_strict))
    elif a.learner == "misalign":
        x.update(rw_lo=15, rw_hi=20)
    elif a.learner == "oracle":
        x.update(oracle_tag=1)
    elif a.learner == "refuse":
        x.update(refuse_tag=1, refuse_p=a.refuse_p)
    elif a.learner == "rw2c":
        x.update(rw_two=True)
    elif a.learner in ("ph", "idbd", "fixa", "yd"):
        x.update(rw_assoc=a.learner, rw_assoc_a0=a.assoc_a0, rw_assoc_g=a.assoc_g)
    if a.local > 0:  # r9 step 3b: local (tile-keyed) value table, for rw / osli
        x.update(rw_local=a.local, rw_local_shuffle=bool(a.local_shuffle))
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True,
                    choices=("rw", "osli", "misalign", "cue", "oracle", "refuse", "ph", "idbd", "fixa", "yd", "rw2c"))
    ap.add_argument("--arena", choices=("h2h", "placebo", "solo"), default="h2h")
    ap.add_argument("--seed", default="s1")
    ap.add_argument("--tau", type=float, default=1.4)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--w-cue", type=float, default=-2.5)
    ap.add_argument("--refuse-p", type=float, default=0.0)
    ap.add_argument("--li-decay", type=float, default=0.0)
    ap.add_argument("--li-reset", type=int, default=0)
    ap.add_argument("--li-strict", type=int, default=0)
    ap.add_argument("--assoc-a0", type=float, default=1.0)
    ap.add_argument("--assoc-g", type=float, default=0.1)
    ap.add_argument("--local", type=int, default=0, help="step 3b: tile size (cells) of the local value table")
    ap.add_argument("--local-shuffle", type=int, default=0)
    ap.add_argument("--swap", action="store_true", help="diagnostic: the two teams exchange placement slots")
    ap.add_argument("--out", required=True)
    ap.add_argument("--outdir", default="", help="output directory (default runs/r9); remote workers use C:/work/results/r9")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vram-gb", type=float, default=0.0)
    a = ap.parse_args()
    if os.environ.get("ALIFE_NICE"):  # remote workers: BelowNormal priority (set by remote_pool.py)
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    if a.vram_gb > 0 and a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot))
    spec = bg()
    isl0 = {kk: v for kk, v in spec["cfg"]["islands"][0].items() if kk not in ("abl", "st_tox_i", "name")}
    islands, meta = [], []
    teams = ("L", "F") if a.arena == "solo" else ("LF",)
    for t in range(TRIALS):
        for m in (False, True):
            for tm in teams:
                islands.append(dict(isl0, name=f"r9_t{t}_m{int(m)}_{tm}", mirror=m, map_key=f"t{t}"))
                meta.append((t, m, tm))
    I = len(islands)
    # seeds: the h2h / solo / placebo arenas of one seed share the seed (paired across learners and arenas)
    seed = zlib.crc32(f"r9|{a.tau}|{a.seed}".encode()) % (2 ** 31)
    c = base_cfg(spec, islands, a.tau, seed, 150, dict(max_agents=4000 * I, **learner_cfg(a)))
    w = World2(Config2(**c), device=a.device)
    assert w.cfg.st_delay and int(w.cfg.st_T) == 150
    e = to_entrant(spec["pop"])
    g = torch.Generator().manual_seed(seed)
    n_all = I * 2 * K
    frozen = a.learner in FROZEN
    G = genome(e, median_body(spec), n_all, ETA, H, 0.0)
    tag = torch.zeros(I, 2 * K, dtype=torch.long)
    abl = torch.ones(I, 2 * K, dtype=torch.long)
    for j, (_, _, tm) in enumerate(meta):
        if tm == "LF":
            tag[j, K:] = 1
            abl[j, K:] = 1 if frozen else 0
            if a.arena == "placebo":
                abl[j, :K] = 1 if frozen else 7  # the "clone" team is the same arm
        elif tm == "L":
            tag[j, :] = 1
            abl[j, :] = 1 if frozen else 0
    if a.swap:
        tag, abl = tag.flip(1), abl.flip(1)
    tag, abl = tag.reshape(-1), abl.reshape(-1)
    if a.learner == "cue":  # innate aversion only on the tag-1 team (placebo: both)
        cue_m = (tag == 1) | ((abl == 1) & torch.tensor(a.arena == "placebo"))
        G["w2i"][cue_m, 0, 5] = a.w_cue
    place(w, G, torch.arange(I).repeat_interleave(2 * K), tag, abl, g)
    id_start = int(w.next_id)
    rows = []
    alpha = []  # step 3: mean associability per cue type over tag-1 plastic agents, every 25 steps
    rates = {q: dict(steps=0, enc_good=0, bite_good=0, enc_tox=0, bite_tox=0) for q in (0, 1)}
    born = {}  # id -> (t, tag, par)
    pre = {}  # tag-1 newborn id -> [n type0, eaten type0, n type1, eaten type1] before its first illness onset
    NPH = 6  # epoch-phase bins of 25 steps (st_T 150)
    rph = {q: [[0, 0, 0, 0] for _ in range(NPH)] for q in (0, 1)}  # [enc_good, bite_good, enc_tox, bite_tox]
    bites, onsets, rec, prev_ill = {}, {}, {}, set()
    for t in range(a.steps + 1):
        A = w.A
        if t % 25 == 0:
            for j, (tr, m, tm) in enumerate(meta):
                r_ = dict(trial=tr, mirror=int(m), team=tm, t=t)
                for q in (0, 1):
                    mq = (A["tag"] == q) & (A["isl"] == j)
                    r_[f"n{q}"] = int(mq.sum())
                    r_[f"g{q}"] = float(A["gen"][mq].double().mean()) if mq.any() else 0.0  # for fit_s (per generation)
                rows.append(r_)
            if "rwal" in A and A["rwal"].shape[1] == 2:
                pm = (A["tag"] == 1) & (A["abl"] == 0)
                if pm.any():
                    al = A["rwal"][pm]
                    al = al.exp() if a.learner == "idbd" else (a.assoc_a0 * al if a.learner == "ph" else al)
                    alpha.append([t] + al.mean(0).tolist())
        if t == a.steps:
            break
        new = A["id"] >= id_start
        if new.any():
            for i, q, p in zip(A["id"][new].tolist(), A["tag"][new].tolist(), A["par"][new].tolist()):
                if i not in born:
                    born[i] = (t, q, p)
        ep = int(w.t) // 150
        x0, y0, ip0, id0 = A["x"].clone(), A["y"].clone(), A["in_plant"].clone(), A["id"].clone()
        tg0 = A["tag"].clone()
        q0 = w.quality.clone()
        typ = w.ptype_map[A["isl"], A["x"], A["y"]].long()
        onp = w.plant[A["isl"], A["x"], A["y"]] > 1e-9
        gd = q0[A["isl"], A["x"], A["y"]].bool()
        lrn = (A["tag"] == 1) & (A["id"] >= id_start)
        enc = {i: tt for i, tt, o in zip(A["id"][lrn].tolist(), typ[lrn].tolist(), onp[lrn].tolist()) if o}
        w.step()
        A = w.A
        surv = torch.isin(id0, A["id"])
        keep = torch.isin(A["id"], id0)
        ids = A["id"][keep]
        took = A["in_plant"][keep] > ip0[surv] + 1e-12
        ph_ = min((int(w.t) - 1) % 150 // 25, NPH - 1)
        for q in (0, 1):
            mq = tg0 == q
            mk_ = tg0[surv] == q
            rph[q][ph_][0] += int((mq & onp & gd).sum())
            rph[q][ph_][1] += int((mk_ & took & gd[surv]).sum())
            rph[q][ph_][2] += int((mq & onp & ~gd).sum())
            rph[q][ph_][3] += int((mk_ & took & ~gd[surv]).sum())
            rates[q]["steps"] += int(mq.sum())
            rates[q]["enc_good"] += int((mq & onp & gd).sum())
            rates[q]["enc_tox"] += int((mq & onp & ~gd).sum())
            mk = tg0[surv] == q
            rates[q]["bite_good"] += int((mk & took & gd[surv]).sum())
            rates[q]["bite_tox"] += int((mk & took & ~gd[surv]).sum())
        bit = took & (ids >= id_start)
        good = q0[A["isl"][keep], x0[surv], y0[surv]].bool()
        ty = w.ptype_map[A["isl"][keep], x0[surv], y0[surv]].long()
        bitten = set()
        for i, tt, gg in zip(ids[bit].tolist(), ty[bit].tolist(), good[bit].tolist()):
            bites.setdefault(i, []).append((t, tt, not gg))
            bitten.add(i)
        alive = set(ids.tolist())
        for i, tt in enc.items():
            if i not in onsets and i in alive:
                pp = pre.setdefault(i, [0, 0, 0, 0])
                pp[2 * tt] += 1
                pp[2 * tt + 1] += int(i in bitten)
            r_ = rec.get(i)
            if r_ is not None and i in alive and len(onsets.get(i, [])) == 1 and r_["ep"] == ep:
                k_ = "tox" if tt == r_["ttype"] else "oth"
                r_["n_" + k_] += 1
                r_["e_" + k_] += int(i in bitten)
        ill_now = set(A["id"][(A["illnow"] > 0) & (A["id"] >= id_start) & (A["tag"] == 1)].tolist())
        for i in ill_now - prev_ill:
            onsets.setdefault(i, []).append(t + 1)
            if len(onsets[i]) == 1:
                bl = bites.get(i, [])
                tox = [b for b in bl if b[2] and t + 1 - 25 <= b[0] <= t]
                if tox:
                    win = [b for b in bl if t + 1 - 10 <= b[0] <= t + 1 - 5]
                    pure = bool(win) and all(b[1] == tox[-1][1] for b in win)
                    rec[i] = dict(ttype=tox[-1][1], ep=int(w.t) // 150, pure=pure, n_tox=0, e_tox=0, n_oth=0, e_oth=0)
        prev_ill = ill_now
    # deaths-counted lifetime reproduction (offspring within 300 steps of birth), cohort born t in [150, 600]
    kids = {}
    for i, (tb, q, p) in born.items():
        if p in born:
            kids.setdefault(p, []).append(tb)
    lrs = {}
    for q in (0, 1):
        coh = [i for i, (tb, qq, _) in born.items() if qq == q and 150 <= tb <= 600]
        off = [sum(1 for tk in kids.get(i, []) if tk - born[i][0] <= 300) for i in coh]
        lrs[q] = dict(n=len(coh), mean_off=float(np.mean(off)) if off else float("nan"))
    # flip-rate
    A = w.A
    plastic = (A["tag"] == 1) & (A["abl"] == 0)
    inp = w._sense(A["traits"][:, 0].exp())
    fl = torch.zeros_like(plastic)
    for val in (1.0, -1.0):
        xx = inp.clone()
        xx[:, 0] = val
        fl |= decide(w, xx, True) != decide(w, xx, False)
    flip = float(fl[plastic].float().mean()) if plastic.any() else float("nan")

    def glob_(sel):  # post-lesson P(eat) minus the same agent's pre-illness P(eat), per type relative to the lesson
        dt, do = [], []
        for i, r_ in rec.items():
            pp = pre.get(i)
            if pp is None or not sel(r_) or r_["n_tox"] < 5 or r_["n_oth"] < 5:
                continue
            tt, ot = r_["ttype"], 1 - r_["ttype"]
            if pp[2 * tt] >= 3:
                dt.append(r_["e_tox"] / r_["n_tox"] - pp[2 * tt + 1] / pp[2 * tt])
            if pp[2 * ot] >= 3:
                do.append(r_["e_oth"] / r_["n_oth"] - pp[2 * ot + 1] / pp[2 * ot])
        return dict(n_tox=len(dt), d_tox=float(np.mean(dt)) if dt else float("nan"),
                    n_oth=len(do), d_oth=float(np.mean(do)) if do else float("nan"))

    def ol(sel):
        ok = [r_ for r_ in rec.values() if r_["n_tox"] >= 5 and r_["n_oth"] >= 5 and sel(r_)]
        if not ok:
            return dict(n=0)
        pt = np.array([r_["e_tox"] / r_["n_tox"] for r_ in ok])
        po = np.array([r_["e_oth"] / r_["n_oth"] for r_ in ok])
        return dict(n=len(ok), right=float(np.mean((pt < 0.5) & (po >= 0.5))),
                    wrong=float(np.mean((po < 0.5) & (pt >= 0.5))), p_tox=float(pt.mean()), p_oth=float(po.mean()))

    out = dict(learner=a.learner, arena=a.arena, seed=a.seed, tau=a.tau, steps=a.steps, refuse_p=a.refuse_p,
               w_cue=a.w_cue if a.learner == "cue" else None, li_decay=a.li_decay, li_reset=a.li_reset, li_strict=a.li_strict,
               assoc_a0=a.assoc_a0, assoc_g=a.assoc_g, rows=rows, rates=rates, lrs=lrs, flip=flip,
               n_plastic=int(plastic.sum()), n_born=len(born), swap=a.swap, alpha=alpha,
               local=a.local, local_shuffle=a.local_shuffle,
               onelesson=dict(all=ol(lambda r_: True), pure=ol(lambda r_: r_["pure"]),
                              mixed=ol(lambda r_: not r_["pure"])),
               caution=dict(all=glob_(lambda r_: True), pure=glob_(lambda r_: r_["pure"]),
                            mixed=glob_(lambda r_: not r_["pure"])),
               rates_phase=rph)
    out["peak_ram_gb"] = peak_ram_gb()
    import socket
    out["host"] = socket.gethostname()
    out["device"] = a.device
    od = a.outdir or os.path.join(HERE, "runs", "r9")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, f"{a.out}.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
