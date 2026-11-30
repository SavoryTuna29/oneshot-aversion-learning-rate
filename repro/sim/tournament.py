"""Tournament harness: pit archived specimens against each other in a shared arena.

  python tournament.py match <specA.pt.xz> <specB.pt.xz> [--steps 3000 --k 60 --seeds 3]
  python tournament.py ciao  --run abcd/A_s1 [--steps 2000 --k 50 --seeds 2]   -> CIAO matrix + png
  python tournament.py ciao  --run abcd/A_s1 --vs-file other.pt.xz              (one row vs a fixed opponent)

Arena: one 48x48 'lush' island, chemostat, kill_feed, world_mod ON (so B/D specimens can use their actions),
NO mutation, NO migration. Bodies are taken from the specimens as they are (evolved parts honoured). Every
entrant gets k agents with equal energy (2 x body) at random positions; offspring inherit a team tag. Score =
team's share of the arena population after `steps`, averaged over seeds. 0.5 = parity.
CIAO (Cliff & Miller 1995): M[i, j] = share of generation i vs ancestor/descendant j. In a sustained arms race,
later generations beat earlier ones (M[i, j] > 0.5 for i > j) consistently. In cycling (rock-paper-scissors)
there's no consistent triangle.

Model-agnostic entry point: `Entrant` = dict of genome tensors in the World2 layout. Other brain types join by
writing an adapter `to_entrant(...)` that emits this dict (or, later, by extending the arena step with a
per-team policy hook).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive  # noqa: E402
from sim import default_islands  # noqa: E402
from sim2 import Config2, World2, NT, T_LOGSIZE  # noqa: E402

GENOME = ["traits", "ptype", "pdir", "prange", "w1i", "w2i", "b1", "b2", "hebb1", "hebb2", "tau", "phi", "Pv", "pg", "mk"]


def apply_faculties(A, e, idx):
    """E-20: restore heritable faculty genes that _make doesn't take positionally (arm b phi, arm d Pv)."""
    if "phi" in e and e["phi"].numel():
        A["phi"] = e["phi"][idx].float().to(A["phi"].device)
    if "Pv" in e and e["Pv"].numel() and A["Pv"].shape[1:] == e["Pv"].shape[1:]:
        A["Pv"] = e["Pv"][idx].float().to(A["Pv"].device)
    if "pg" in e and e["pg"].numel() and "pg" in A and A["pg"].shape[1:] == e["pg"].shape[1:]:
        A["pg"] = e["pg"][idx].float().to(A["pg"].device)  # screen B factor P (prepared learning gene)
    if "mk" in e and e["mk"].numel() and "mk" in A and A["mk"].shape[1:] == e["mk"].shape[1:]:
        A["mk"] = e["mk"][idx].float().to(A["mk"].device)  # Exp R neutral marker (unexpressed)
    return A


def to_entrant(spec_pop, mask_world_mod=False):
    """Specimen population dict (float16 genomes) -> entrant dict (float32).
    mask_world_mod: silence outputs 9-12 (markers/deposit/build), for entrants whose home world ignored them
    (their unexpressed outputs drift neutrally and are maladaptive when suddenly expressed; SURPRISES S-10)."""
    e = {}
    for k in GENOME:
        if k in spec_pop:
            v = spec_pop[k]
            e[k] = v.float() if v.is_floating_point() else v.long()
    if "tau" not in e:
        e["tau"] = torch.zeros(e["traits"].shape[0], e["b1"].shape[1])
    if mask_world_mod:
        e["b2"] = e["b2"].clone()
        e["b2"][:, 9:] = -10.0
        e["w2i"] = e["w2i"].clone()
        e["w2i"][:, :, 9:] = 0.0
    return e


def arena_cfg(seed, wm=True):
    isl = [dict(default_islands()[0])]
    return Config2(W=48, H=48, islands=isl, init_agents=1, world_mod=wm, evo_body=False, mig_interval=0,
                   mut_w=0.0, mut_hebb=0.0, mut_traits=[0.0] * NT, mut_range=0.0, p_innov=0.0, p_delete=0.0,
                   p_rotate=0.0, p_tag_mut=0.0, seed=seed)


def play(entrants, k=60, steps=3000, seed=0, device="cpu", wm=True):
    """entrants: list of entrant dicts. Returns list of final population shares (and the share trajectory)."""
    w = World2(arena_cfg(seed, wm), device=device)
    g = torch.Generator().manual_seed(seed)
    parts = []
    for team, e in enumerate(entrants):
        n = e["traits"].shape[0]
        idx = torch.randint(0, n, (k,), generator=g)
        size = e["traits"][idx, T_LOGSIZE].exp().double()
        a = w._make(e["traits"][idx], e["ptype"][idx], e["pdir"][idx], e["prange"][idx], e["w1i"][idx],
                    e["w2i"][idx], e["b1"][idx], e["b2"][idx], e["hebb1"][idx], e["hebb2"][idx],
                    torch.zeros(k, dtype=torch.long), torch.randint(0, w.W, (k,), generator=g),
                    torch.randint(0, w.H, (k,), generator=g), E=2.0 * size, gen=torch.zeros(k, dtype=torch.long),
                    ids=torch.arange(team * 100000, team * 100000 + k), tau=e["tau"][idx])
        apply_faculties(a, e, idx)
        a["tag"] = torch.full((k,), team, dtype=torch.long)
        parts.append({kk: v.to(w.dev) for kk, v in a.items()})
    A = parts[0]
    for p in parts[1:]:
        A = w._cat(A, p)
    w.A = A
    # re-balance soil so the arena's total equals its ledger (entrants' bodies come out of soil)
    w.soil = w.ledger - w.plant.sum((1, 2)) - torch.zeros(1, dtype=torch.float64, device=w.dev).index_add_(0, A["isl"], A["E"])
    w.soilN = w.ledgerN - w.plantN.sum((1, 2)) - torch.zeros(1, dtype=torch.float64, device=w.dev).index_add_(0, A["isl"], A["N"])
    traj = []
    for t in range(steps):
        w.step()
        if (t + 1) % 250 == 0:
            cnt = torch.bincount(w.A["tag"].cpu(), minlength=len(entrants)).float()
            traj.append((cnt / cnt.sum().clamp_min(1)).tolist())
            if cnt.sum() == 0 or (cnt > 0).sum() == 1:
                break
    w.check_conservation()
    return traj[-1] if traj else [1.0 / len(entrants)] * len(entrants), traj


def match(fa, fb, k, steps, seeds, device="cpu", wm=True):
    ea, eb = to_entrant(archive.load(fa)["pop"]), to_entrant(archive.load(fb)["pop"])
    shares = []
    for s in range(seeds):
        # alternate team order to remove any ordering bias
        if s % 2 == 0:
            sh, _ = play([ea, eb], k, steps, seed=s, device=device, wm=wm)
            shares.append(sh[0])
        else:
            sh, _ = play([eb, ea], k, steps, seed=s, device=device, wm=wm)
            shares.append(sh[1])
    return float(np.mean(shares)), float(np.std(shares))


def ciao(run, k, steps, seeds, vs_file=None):
    es = sorted([e for e in archive.entries() if e["run"] == run and os.path.exists(os.path.join(archive.ADIR, e["file"]))],
                key=lambda e: e["t"])
    seen, snaps = set(), []
    for e in es:  # one snapshot per time point
        if e["t"] not in seen:
            seen.add(e["t"])
            snaps.append(e)
    if len(snaps) < 2 and not vs_file:
        raise SystemExit(f"need >=2 snapshots of {run}; have {len(snaps)}")
    ts = [e["t"] for e in snaps]
    if vs_file:
        row = [match(os.path.join(archive.ADIR, e["file"]), vs_file, k, steps, seeds)[0] for e in snaps]
        print(json.dumps(dict(run=run, ts=ts, vs=vs_file, share=row)))
        return
    n = len(snaps)
    M = np.full((n, n), 0.5)
    for i in range(n):
        for j in range(i + 1, n):
            m, _ = match(os.path.join(archive.ADIR, snaps[i]["file"]), os.path.join(archive.ADIR, snaps[j]["file"]),
                         k, steps, seeds)
            M[i, j], M[j, i] = m, 1 - m
            print(f"t{ts[i]} vs t{ts[j]}: {m:.2f}", flush=True)
    later_wins = np.mean([M[i, j] > 0.5 for i in range(n) for j in range(i)]) if n > 1 else float("nan")
    out = os.path.join(HERE, "runs", run.replace("/", os.sep), "ciao")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.save(out + ".npy", M)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="RdBu_r", origin="lower")
    ax.set_xticks(range(n), [str(t // 1000) + "k" for t in ts], fontsize=7)
    ax.set_yticks(range(n), [str(t // 1000) + "k" for t in ts], fontsize=7)
    ax.set_xlabel("opponent (snapshot time)")
    ax.set_ylabel("current (snapshot time)")
    ax.set_title(f"CIAO {run}: later beats earlier in {later_wins:.0%} of pairs", fontsize=9)
    fig.colorbar(im, ax=ax, label="share of row team")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=90)
    print(f"CIAO {run}: later-beats-earlier fraction {later_wins:.2f}  -> {out}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["match", "ciao"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--run")
    ap.add_argument("--vs-file")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--k", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arena-wm", default="true", help="world modification on in the arena (true/false)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.cmd == "match":
        m, s = match(os.path.join(archive.ADIR, a.files[0]) if not os.path.exists(a.files[0]) else a.files[0],
                     os.path.join(archive.ADIR, a.files[1]) if not os.path.exists(a.files[1]) else a.files[1],
                     a.k, a.steps, a.seeds, wm=a.arena_wm.lower() == "true")
        print(f"arena world_mod={a.arena_wm}: share of A: {m:.3f} ± {s:.3f}")
    else:
        ciao(a.run, a.k, a.steps, a.seeds, a.vs_file)


if __name__ == "__main__":
    main()
