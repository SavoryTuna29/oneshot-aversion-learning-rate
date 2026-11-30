"""Frozen specimen archive (Lenski-style fossil record).

Snapshots = genomes (+ minimal state) of up to K agents per island, float16, compressed, under archive/.
Index: archive/INDEX.jsonl (one JSON object per specimen file).
  python archive.py snap  runs/abcd/D_s0/ckpt.pt --why "walls around kin caches" --surprise
  python archive.py list  [--tag surprise]
  python archive.py prune --budget-gb 3        (oldest routine first; never surprise/tripwire specimens)
Programmatic: archive.snapshot(world, run_dir, why, tags) from run.py.
"""
import argparse
import io
import json
import lzma
import os
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ADIR = os.path.join(HERE, "archive")
INDEX = os.path.join(ADIR, "INDEX.jsonl")
GENOME_KEYS = ["traits", "ptype", "pdir", "prange", "w1i", "w2i", "b1", "b2", "hebb1", "hebb2", "tau", "tag",
               "isl", "gen", "id", "E", "N", "age", "in_plant", "in_meat", "n_att",
               "phi", "Pv", "pg", "mk", "abl"]  # E-20: every heritable faculty gene (arm b forget gate, arm d projection) + lineage abl
PROTECTED_TAGS = {"surprise", "tripwire"}


def _pack(A, k_per_island, n_islands, gen=None):
    sel = []
    g = gen or torch.Generator(device=A["isl"].device).manual_seed(0)
    for i in range(n_islands):
        idx = (A["isl"] == i).nonzero().squeeze(1)
        if idx.numel() > k_per_island:
            idx = idx[torch.randperm(idx.numel(), generator=g, device=idx.device)[:k_per_island]]
        sel.append(idx)
    sel = torch.cat(sel) if sel else torch.zeros(0, dtype=torch.long)
    out = {}
    for k in GENOME_KEYS:
        if k in A:
            v = A[k][sel].cpu()
            out[k] = v.half() if v.is_floating_point() and k not in ("E", "N") else v
    return out


def snapshot(world, run_dir, why, tags=(), k_per_island=64, factors=None):
    os.makedirs(ADIR, exist_ok=True)
    run_id = os.path.relpath(os.path.abspath(run_dir), os.path.join(HERE, "runs")).replace("\\", "/")
    spec = dict(run=run_id, t=world.t, cfg=getattr(world.cfg, "__dict__", {}), why=why, tags=list(tags),
                pop=_pack(world.A, k_per_island, world.I))
    buf = io.BytesIO()
    torch.save(spec, buf)
    name = f"{run_id.replace('/', '__')}__t{world.t}{'__' + tags[0] if tags else ''}.pt.xz"
    path = os.path.join(ADIR, name)
    with lzma.open(path, "wb", preset=1) as f:
        f.write(buf.getvalue())
    n = int(spec["pop"]["isl"].numel()) if "isl" in spec["pop"] else 0
    gen_mean = float(world.A["gen"].float().mean()) if world.A["gen"].numel() else 0.0
    entry = dict(file=name, run=run_id, t=world.t, gen_mean=round(gen_mean, 1), n=n, why=why, tags=list(tags),
                 protected=bool(PROTECTED_TAGS & set(tags)), bytes=os.path.getsize(path),
                 created=time.strftime("%Y-%m-%d %H:%M"), factors=factors)
    with open(INDEX, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return path


def load(name):
    with lzma.open(os.path.join(ADIR, name), "rb") as f:
        return torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)


def entries():
    if not os.path.exists(INDEX):
        return []
    with open(INDEX) as f:
        return [json.loads(l) for l in f if l.strip()]


def prune(budget_gb):
    es = [e for e in entries() if os.path.exists(os.path.join(ADIR, e["file"]))]
    total = sum(e["bytes"] for e in es)
    removed = 0
    for e in sorted([e for e in es if not e["protected"]], key=lambda e: e["created"]):
        if total <= budget_gb * 2**30:
            break
        os.remove(os.path.join(ADIR, e["file"]))
        total -= e["bytes"]
        removed += 1
    keep = [e for e in entries() if os.path.exists(os.path.join(ADIR, e["file"]))]
    with open(INDEX, "w") as f:
        for e in keep:
            f.write(json.dumps(e) + "\n")
    print(f"pruned {removed}; archive now {total / 2**30:.2f} GB in {len(keep)} specimens")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["snap", "list", "prune"])
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--why", default="")
    ap.add_argument("--surprise", action="store_true")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--budget-gb", type=float, default=3.0)
    a = ap.parse_args()
    if a.cmd == "snap":
        import sys
        sys.path.insert(0, HERE)
        s = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        if "ptype" in s["A"]:
            from sim2 import Config2 as C, World2 as Wd
        else:
            from sim import Config as C, World as Wd
        w = Wd(C(**s["cfg"]), device="cpu")
        w.load_state_dict(s, keep_cfg=True)
        tags = (["surprise"] if a.surprise else []) + ([a.tag] if a.tag else []) or ["manual"]
        print(snapshot(w, os.path.dirname(a.ckpt), a.why, tags))
    elif a.cmd == "list":
        for e in entries():
            if a.tag is None or a.tag in e["tags"]:
                print(f"{e['file']:70s} t={e['t']:6d} gen={e['gen_mean']:7.1f} {','.join(e['tags']):18s} {e['why']}")
    else:
        prune(a.budget_gb)


if __name__ == "__main__":
    main()
