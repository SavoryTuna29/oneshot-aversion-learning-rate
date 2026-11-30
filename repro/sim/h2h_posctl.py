"""G2-redef-1 (3): in-world POSITIVE CONTROL for Experiment J (designs/expJ.md draft 3). Fixed before any run.

Question: in the final Exp J world (eat_here + last-bite, balanced 32-cell blocks re-drawn every st_T = 150, delayed
lethal mimicry), can a known learner beat its own frozen clones despite habitat sorting, and does the h2h harness
see it?
Arena per island: k_bg evolved N1 specimens (gate run gateJ/nullA_d, world 0; memoryless, non-plastic) as the
background population + k hand-built a2 learners + k clones of the same genomes, ablated with the arm's code
(freeze = 1 or placebo = 7). Islands = arm x trial x mirror (maps shared per trial, labels swapped in the mirror).
a2 learner (L0 v3 arm a2, best L0 settings): rpe, illness-only delta, eat-gated pre x post trace, eta = 0.3,
lambda = 0.98; the reflex moves randomly every step and eats with drive +2; h0 = tanh(2 x own-cell type sign); ONE
plastic synapse h0 -> eat (A-term). Inborn bias on that synapse randomised per genome: +-3 (the oracle magnitude, so
a frozen clone IS an eat_plus / eat_minus sorter, the strategy that failed the gate). Reproduction: the hand-reflex
rule (reserve -> reproduce). Body (size, speed, parts) = a sampled N1 specimen's, so the bodies are evolved.
Teams by inherited tag: 0 = background N1, 2 = intact a2, 1 = ablated a2 clones (p_tag_mut = 0).
Endpoint per island: share of the clone team among a2 (tag 1 / tags 1 + 2), mean over the last 300 of 1500 steps;
NaN if the a2 lineage goes extinct at any tail step. Per trial: mean over the mirror pair.
VoC_learn(trial) = [0.5 - share_freeze] - [0.5 - share_placebo].
PASS (pre-stated, lead G2-redef-1): mean VoC_learn >= 0.10 AND 95% t-CI lower bound > 0.05 over trials with both arms
finite; at least 8 of 10 trials must be finite, else INCOMPLETE.
AMENDMENT 1 (lead 11-26 ~16:30, E-30, decided before any run of the new arenas): the evolved-N1 background
confounded the control (the hand genome was outcompeted by evolved foragers; entry 25). --bg selects the arena:
  none    (i) GATING: no background; intact a2 vs its frozen clones only (the clones ARE the +-3 sorters)
  sorters (ii) robustness only, NOT gating: background = 300 frozen copies of the same hand genome (eta off) with a
          random +-3 bias (fitness-matched sorters)
  n1      the original (confounded) arena, kept for the record
The PASS rule above is unchanged and applies to --bg none only.
  python h2h_posctl.py --arm freeze|placebo --bg none|sorters [--device cuda --vram-gb 3.5]      (writes runs/h2h_posctl_<arm>.csv)
  python h2h_posctl.py --report
"""
import argparse
import csv
import os
import subprocess
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive  # noqa: E402
from sim2 import Config2, World2, NT, T_LOGSIZE, T_LOGETA, T_NH, T_FRAC  # noqa: E402
from tournament import to_entrant, apply_faculties  # noqa: E402

CODE = {"freeze": 1, "placebo": 7}
OUT = os.path.join(HERE, "runs", "h2h_posctl_{bg}_{arm}.csv")  # one file per arena x arm (separate processes)
BG_RUN = "gateJ/nullA_d"


def a2_brain(e, idx, sign):
    """Overwrite the brain of the sampled genomes idx with the L0 a2 learner (eat_here reflex)."""
    g = {k: v[idx].clone() for k, v in e.items()}
    for key in ("w1i", "w2i", "b1", "b2", "hebb1", "hebb2"):
        g[key].zero_()
    tr = g["traits"]
    tr[:, T_NH] = 8
    tr[:, T_LOGETA] = float(np.log(0.3))
    tr[:, T_FRAC] = 0.45
    W1, W2, B1, B2 = g["w1i"], g["w2i"], g["b1"], g["b2"]
    W1[:, 0, 0] = 2.0                      # h0: own-cell type sign (the cue)
    for j in range(1, 5):                  # random move direction (noise -> h1..h4)
        W1[:, 7, j] = 3.0 if j % 2 else -3.0
        W2[:, j, j] = 1.0
    B2[:, 0] = -10.0                       # always move
    B2[:, 5] = 2.0                         # eat drive
    W2[:, 0, 5] = 3.0 * sign               # inborn bias +-3 on the plastic synapse
    g["hebb2"][:, 0, 0, 5] = 1.0           # h0 -> eat plastic (A-term)
    W1[:, 4, 5] = 3.0                      # reserve -> h5 -> reproduce (hand-reflex rule)
    B1[:, 5] = -1.5
    W2[:, 5, 7] = 4.0
    B2[:, 6] = -10.0                       # never attack
    B2[:, 9:] = -10.0
    return g


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "?"


def run_arm(arm, n_trials=10, k=150, k_bg=300, steps=1500, tail=300, device="cpu", trace=None, bg_kind="n1"):
    es = [x for x in archive.entries() if x["run"] == BG_RUN and "final" in x["tags"]]
    spec = archive.load(es[-1]["file"])
    c = dict(spec["cfg"])
    iw = len(c["islands"]) // max(1, c.get("n_worlds", 1))
    isl0 = {kk: v for kk, v in c["islands"][0].items() if kk != "abl"}
    islands, meta = [], []
    for t in range(n_trials):
        for m in (False, True):
            islands.append(dict(isl0, name=f"{arm}_t{t}_m{int(m)}", mirror=m, map_key=f"t{t}"))
            meta.append((t, m))
    I = len(islands)
    seed = zlib.crc32(f"posctl|{arm}".encode()) % (2 ** 31)
    c.update(islands=islands, n_worlds=I, worlds_expanded=True, init_agents=1, mig_interval=0, mut_w=0.0,
             mut_hebb=0.0, mut_traits=[0.0] * NT, mut_range=0.0, p_innov=0.0, p_delete=0.0, p_rotate=0.0,
             p_tag_mut=0.0, apex=0, ladder_groups=[], ablate="none", seed=seed, max_agents=3000 * I,
             st_balanced=True, plast_rule="rpe", rpe_signal="illness", rpe_trace="eat", rpe_lambda=0.98)
    assert c.get("eat_here") and c.get("io_lastbite") and c.get("st_T") == 150, "must be the final world"
    c = {kk: v for kk, v in c.items() if kk in Config2.__dataclass_fields__}
    w = World2(Config2(**c), device=device)
    e = to_entrant(spec["pop"])
    pool = (spec["pop"]["isl"] == 0 * iw).nonzero().squeeze(1)
    g = torch.Generator().manual_seed(seed)
    bg = pool[torch.randint(0, pool.numel(), (I, k_bg), generator=g)].reshape(-1)
    body = pool[torch.randint(0, pool.numel(), (I, k), generator=g)]
    sign = (torch.randint(0, 2, (I, k), generator=g) * 2 - 1).float()
    a2 = a2_brain(e, torch.cat([body, body], 1).reshape(-1), torch.cat([sign, sign], 1).reshape(-1))
    if bg_kind == "none":
        k_bg = 0
        bg = bg[:0]
    if bg_kind == "sorters":  # fitness-matched background: the same hand genome, frozen, random +-3 bias
        bsign = (torch.randint(0, 2, (bg.numel(),), generator=g) * 2 - 1).float()
        eb = a2_brain(e, bg, bsign)
    else:
        eb = {kk: v[bg] for kk, v in e.items()}
    G = {kk: torch.cat([eb[kk], a2[kk]]) for kk in e}
    nb, na = bg.numel(), I * 2 * k
    n = nb + na
    isl = torch.cat([torch.arange(I).repeat_interleave(k_bg if nb else 0), torch.arange(I).repeat_interleave(2 * k)])
    tag = torch.cat([torch.zeros(nb, dtype=torch.long),
                     torch.cat([torch.full((I, k), 2), torch.ones(I, k, dtype=torch.long)], 1).reshape(-1)])
    abl = torch.cat([torch.full((nb,), 1 if bg_kind == "sorters" else 4, dtype=torch.long),  # bg: frozen sorters | N1
                     torch.cat([torch.zeros(I, k, dtype=torch.long), torch.full((I, k), CODE[arm])], 1).reshape(-1)])
    dv = w.dev
    xs, ys = torch.randint(0, w.W, (n,), generator=g), torch.randint(0, w.H, (n,), generator=g)
    G = {kk: v.to(dv) for kk, v in G.items()}
    ar = torch.arange(n, device=dv)
    isl, tag, abl, xs, ys = isl.to(dv), tag.to(dv), abl.to(dv), xs.to(dv), ys.to(dv)
    size = G["traits"][:, T_LOGSIZE].exp().double()
    A = w._make(G["traits"], G["ptype"], G["pdir"], G["prange"], G["w1i"], G["w2i"], G["b1"], G["b2"],
                G["hebb1"], G["hebb2"], isl, xs, ys, E=2.0 * size, gen=torch.zeros(n, dtype=torch.long, device=dv),
                ids=ar, tau=G["tau"], tag=tag)
    apply_faculties(A, G, ar)
    A["abl"] = abl
    w.A = {kk: v.to(dv) for kk, v in A.items()}
    agentE = torch.zeros(I, dtype=torch.float64, device=dv).index_add_(0, w.A["isl"], w.A["E"])
    w.soil = w.ledger - w.plant.sum((1, 2)) - agentE
    acc = torch.zeros(I, dtype=torch.float64)
    cnt = torch.zeros(I, dtype=torch.float64)
    a2share = torch.zeros(I, dtype=torch.float64)
    for t in range(steps):
        w.step()
        if trace is not None and t % 50 == 0:  # diagnostics: (t, background, intact a2, clones, mean E/body of a2)
            tg = w.A["tag"]
            body = w.A["traits"][:, T_LOGSIZE].exp().double()
            r = (w.A["E"] / body)[tg > 0]
            trace.append((t, int((tg == 0).sum()), int((tg == 2).sum()), int((tg == 1).sum()),
                          round(float(r.mean()), 2) if r.numel() else None))
        if t >= steps - tail:
            Ai, tg = w.A["isl"], w.A["tag"]
            tot = torch.bincount(Ai[tg > 0], minlength=I).double().cpu()
            cl = torch.bincount(Ai[tg == 1], minlength=I).double().cpu()
            allc = torch.bincount(Ai, minlength=I).double().cpu()
            ok = tot > 0
            acc[ok] += cl[ok] / tot[ok]
            cnt[ok] += 1
            a2share += tot / allc.clamp_min(1)
    w.check_conservation()
    h = commit()
    rows = []
    for j, (t, m) in enumerate(meta):
        rows.append(dict(arm=arm, trial=t, mirror=int(m), share=float(acc[j] / cnt[j]) if cnt[j] == tail else float("nan"),
                         a2_pop_share=float(a2share[j] / tail), harness=h))
    return rows


def report(bg_kind="none"):
    rows = [r for arm in CODE if os.path.exists(OUT.format(bg=bg_kind, arm=arm))
            for r in csv.DictReader(open(OUT.format(bg=bg_kind, arm=arm)))]
    print(f"arena: {bg_kind}{'  (GATING)' if bg_kind == 'none' else '  (robustness only, not gating)'}")
    sh = {}
    for r in rows:
        sh.setdefault((r["arm"], int(r["trial"])), []).append(float(r["share"]))
    trials = sorted({t for _, t in sh})
    voc = []
    for t in trials:
        f, p = np.mean(sh.get(("freeze", t), [np.nan])), np.mean(sh.get(("placebo", t), [np.nan]))
        if np.isfinite(f) and np.isfinite(p):
            voc.append((0.5 - f) - (0.5 - p))
    voc = np.array(voc)
    n = len(voc)
    T975 = {7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
            16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093}  # t_{0.975, df}
    for arm in ("freeze", "placebo"):
        v = [s for (a, _), ss in sh.items() if a == arm for s in ss]
        print(f"{arm:8s} share mean {np.nanmean(v):.3f}  finite {int(np.isfinite(v).sum())}/{len(v)}")
    if n < 8:
        print(f"POSITIVE CONTROL: INCOMPLETE ({n} finite trials < 8)")
        return
    hw = T975[n - 1] * voc.std(ddof=1) / np.sqrt(n)
    lo = voc.mean() - hw
    ok = voc.mean() >= 0.10 and lo > 0.05
    print(f"VoC_learn = {voc.mean():.3f} [{lo:.3f}, {voc.mean() + hw:.3f}] over {n} trials")
    print("POSITIVE CONTROL:", "PASS" if ok else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(CODE))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--vram-gb", type=float, default=0.0)
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--bg", choices=["none", "sorters", "n1"], default="none")
    a = ap.parse_args()
    if a.report:
        report(a.bg)
        return
    if a.vram_gb > 0 and a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot))
    rows = run_arm(a.arm, n_trials=a.trials, steps=a.steps, device=a.device, bg_kind=a.bg)
    out = OUT.format(bg=a.bg, arm=a.arm)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            wr.writeheader()
        wr.writerows(rows)
    print(a.arm, "mean share", np.nanmean([r["share"] for r in rows]), "a2 pop share",
          np.mean([r["a2_pop_share"] for r in rows]), flush=True)


if __name__ == "__main__":
    main()
