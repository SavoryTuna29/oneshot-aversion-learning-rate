"""Head-to-head value-of-cognition harness v3 (fixes E-19/E-20/E-21; methodologist r2 C1, C2, C5, C6, C8, C9).

For one specimen world: ONE multi-island World2 whose islands are (ablation arm x arena trial x mirror):
  - arena geometry = the lineage's own (W, H, block size, rules); the lineage's own faculties (E-17), incl. the
    archived phi/Pv genes (E-20)
  - per-trial quality/type maps from a well-mixed seed (E-19), balanced to floor(half) of the blocks, and every trial
    is run twice: as drawn and MIRRORED (plant-type labels swapped, same maps) -> innate type priors cancel exactly
  - all arms of a trial share the trial's maps (paired comparisons across arms)
  - each island: k intact agents + k ablated clones of the SAME sampled genomes (abl code), random positions
  - arms: freeze (1), mean_h (6), resample_h (5) and PLACEBO (7: a code no path acts on) -> known-null calibration
  - endpoint per island: mean share of the ablated team over the last 300 steps; NaN if the island goes extinct
Writes per-trial rows (+ harness commit) to runs/h2h_v3.csv.
  python h2h_v3.py --run expL/a_rpe_b --device cuda [--trials 10 --k 150 --steps 1500]
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import zlib

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import archive  # noqa: E402
from sim2 import Config2, World2, NT, T_LOGSIZE  # noqa: E402
from tournament import to_entrant, apply_faculties  # noqa: E402

CODE = {"freeze": 1, "resample_h": 5, "mean_h": 6, "placebo": 7}


def harness_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True,
                              text=True).stdout.strip()
    except Exception:
        return "?"


def lineage_pool(pop, gi, lineage_abl):
    """Indices of island gi's archived genomes carrying the lineage's own abl code (M C6: a same-world shadow
    with another code would join the intact team and dilute VoC ~2x)."""
    sel = pop["isl"] == gi
    if "abl" in pop and pop["abl"].numel():
        sel = sel & (pop["abl"] == lineage_abl)
    idx = sel.nonzero().squeeze(1)
    assert idx.numel() > 0, f"island {gi}: no genomes with the lineage's own abl code {lineage_abl}"
    return idx


def h2h_batch(spec, world, arms=("freeze", "mean_h", "resample_h", "placebo"), n_trials=10, k=150, steps=1500,
              device="cpu", run_key="", tail=300, allow_born_ablated=False, overrides=None, probe=None):
    c = dict(spec["cfg"])
    iw = len(c["islands"]) // max(1, c.get("n_worlds", 1))
    gi = world * iw
    isl0 = dict(c["islands"][gi])
    lineage_abl = int(isl0.pop("abl", 0))
    born = lineage_abl in (2, 3, 4, 5, 6)
    if born and not allow_born_ablated:
        return []  # born ablated: no intact phenotype to compare against (E-16)
    # G2-redef-1 null sanity: a born-ablated lineage enters as an IDENTICAL-TEAM null: every clone keeps the
    # lineage's own code (no faculty is added or removed), so the expected share is exactly 0.5 in every arm.
    arms = [a for a in arms if not (lineage_abl == 1 and a == "freeze")]
    islands, meta = [], []
    for arm in arms:
        for t in range(n_trials):
            for m in (False, True):
                d = dict(isl0, name=f"{arm}_t{t}_m{int(m)}", mirror=m, map_key=f"t{t}")
                islands.append(d)
                meta.append((arm, t, m))
    if not islands:  # e.g. --arms freeze on a born-frozen lineage (freeze dropped above): nothing to score
        return []
    seed = zlib.crc32(f"{run_key}|{world}".encode()) % (2 ** 31)
    c.update(islands=islands, n_worlds=len(islands), worlds_expanded=True, init_agents=1, mig_interval=0, mut_w=0.0,
             mut_hebb=0.0, mut_traits=[0.0] * NT, mut_range=0.0, p_innov=0.0, p_delete=0.0, p_rotate=0.0,
             p_tag_mut=0.0, apex=0, ladder_groups=[], ablate="none", seed=seed, mut_mask=[],
             max_agents=max(60000, 4 * k * len(islands)))
    if c.get("stephens") and c.get("st_mode") == "spatial":
        c["st_balanced"] = True
    if lineage_abl == 1:
        c["plastic"] = False
    if overrides:  # S-16 diagnostics: arena-only config changes (e.g. val_decay = 0); None = unchanged
        c.update(overrides)
    c = {kk: v for kk, v in c.items() if kk in Config2.__dataclass_fields__}
    w = World2(Config2(**c), device=device)
    e = to_entrant(spec["pop"])
    pool_idx = lineage_pool(spec["pop"], gi, lineage_abl)
    g = torch.Generator().manual_seed(seed)
    I = len(islands)
    idx = pool_idx[torch.randint(0, pool_idx.numel(), (I, k), generator=g)]
    idx = torch.cat([idx, idx], 1).reshape(-1)  # paired clones per island
    isl = torch.arange(I).repeat_interleave(2 * k)
    if born:
        abl = torch.full((I, 2 * k), lineage_abl, dtype=torch.long).reshape(-1)
    else:
        abl = torch.cat([torch.zeros(I, k, dtype=torch.long),
                         torch.tensor([CODE[a] for a, _, _ in meta]).view(I, 1).expand(I, k)], 1).reshape(-1)
    team = torch.cat([torch.zeros(I, k, dtype=torch.long), torch.ones(I, k, dtype=torch.long)], 1).reshape(-1)
    n = idx.numel()
    dv = w.dev  # everything handed to _make must live on the world's device
    xs, ys = torch.randint(0, w.W, (n,), generator=g), torch.randint(0, w.H, (n,), generator=g)
    e = {kk: v.to(dv) for kk, v in e.items()}
    idx, isl, abl, xs, ys, team = idx.to(dv), isl.to(dv), abl.to(dv), xs.to(dv), ys.to(dv), team.to(dv)
    size = e["traits"][idx, T_LOGSIZE].exp().double()
    A = w._make(e["traits"][idx], e["ptype"][idx], e["pdir"][idx], e["prange"][idx], e["w1i"][idx], e["w2i"][idx],
                e["b1"][idx], e["b2"][idx], e["hebb1"][idx], e["hebb2"][idx], isl, xs, ys, E=2.0 * size,
                gen=torch.zeros(n, dtype=torch.long, device=dv), ids=torch.arange(n, device=dv), tau=e["tau"][idx],
                tag=team)  # team marker: 1 = ablated clone team (inherited; p_tag_mut = 0); == abl > 0 for intact lineages
    apply_faculties(A, e, idx)
    A["abl"] = abl
    A = {kk: v.to(w.dev) for kk, v in A.items()}
    w.A = A
    agentE = torch.zeros(I, dtype=torch.float64, device=w.dev).index_add_(0, A["isl"], A["E"])
    w.soil = w.ledger - w.plant.sum((1, 2)) - agentE
    acc = torch.zeros(I, dtype=torch.float64)
    cnt = torch.zeros(I, dtype=torch.float64)
    for t in range(steps):
        if probe is not None:
            probe("pre", w, t, meta)
        w.step()
        if probe is not None:
            probe("post", w, t, meta)
        if t >= steps - tail:
            Ai = w.A["isl"]
            tot = torch.bincount(Ai, minlength=I).double().cpu()
            ab = torch.bincount(Ai[w.A["tag"] == 1], minlength=I).double().cpu()
            ok = tot > 0
            acc[ok] += (ab[ok] / tot[ok])
            cnt[ok] += 1
    w.check_conservation()
    rows = []
    commit = harness_commit()
    for j, (arm, t, m) in enumerate(meta):
        share = float(acc[j] / cnt[j]) if cnt[j] == tail else float("nan")  # extinct at any point in the tail -> NaN
        rows.append(dict(run=spec["run"], world=world, arm=arm, trial=t, mirror=int(m), share=share, harness=commit))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--k", type=int, default=150)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--worlds", default="all")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "h2h_v3.csv"))
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--arms", default="freeze,mean_h,resample_h,placebo")  # one-arm batches cut peak VRAM ~4x
    ap.add_argument("--vram-gb", type=float, default=0.0)
    ap.add_argument("--allow-born-ablated", action="store_true")
    ap.add_argument("--snapshot", default="", help="archive file to score instead of the run's final specimen")
    ap.add_argument("--set", action="append", default=[], help="arena config override key=value (JSON value), e.g. "
                    "st_delay_lo=5 st_delay_hi=10 to score curriculum snapshots at the final delay")  # per-process cap (0 = none)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.vram_gb > 0 and a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_gb / tot))
    if a.snapshot:  # Exp R: score a specific archived snapshot (e.g. an R3 checkpoint), not the run's final
        spec = archive.load(a.snapshot)
    else:
        es = [x for x in archive.entries() if x["run"] == a.run and "final" in x["tags"]]
        if not es:
            raise SystemExit(f"no final specimen for {a.run}")
        spec = archive.load(es[-1]["file"])
    nw = max(1, spec["cfg"].get("n_worlds", 1))
    worlds = range(nw) if a.worlds == "all" else [int(x) for x in a.worlds.split(",")]
    done = set()  # resume: worlds already written for this run and these arms (rows are per-world deterministic)
    if os.path.exists(a.out):
        want = set(a.arms.split(","))
        done = {int(r["world"]) for r in csv.DictReader(open(a.out)) if r["run"] == spec["run"] and r["arm"] in want}
    for wi in worlds:
        if wi in done:
            print(a.run, wi, "already in", os.path.basename(a.out), "- skipped", flush=True)
            continue
        ov = {}
        for kv in a.set:
            k_, v_ = kv.split("=", 1)
            try:
                ov[k_] = json.loads(v_)
            except ValueError:
                ov[k_] = v_
        rows = h2h_batch(spec, wi, arms=tuple(a.arms.split(",")), n_trials=a.trials, k=a.k, steps=a.steps, device=a.device, run_key=a.run,
                         allow_born_ablated=a.allow_born_ablated, overrides=ov or None)
        if not rows:
            continue
        new = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                wr.writeheader()
            wr.writerows(rows)
        by = {}
        for r in rows:
            by.setdefault(r["arm"], []).append(r["share"])
        print(a.run, wi, {arm: (round(float(np.nanmean(v)), 3), int(np.isfinite(v).sum())) for arm, v in by.items()},
              flush=True)


if __name__ == "__main__":
    main()
