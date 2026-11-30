"""r12 selection-gradient assay (designs/r12_gradient.md). Frozen-gain competition inside an EVOLVED population.
Load a grid cell's end dump (fixed one-shot K), split every world's agents at random into 5 groups whose learning gain
H = hebb2[0,0,5] is multiplied by m in {0.5, 0.71, 1, 1.41, 2} (so alpha = eta*H is scaled by m; eta unchanged), switch
off mutation of eta and H (offspring inherit the parent's group and exact gain), optionally remove the plasticity cost
("--cost off": the benefit-only gradient), run --steps steps, and measure per world and group:
  fitness  w_g = log((n_g(T) + 1) / (n_g(0) + 1))         (lineage growth = relative fitness over ~10 generations)
  phenotype  ill_g = mean over steps of the share of group-g agents currently ill (toxin intake proxy)
Selection gradient beta = OLS slope of w_g on log m (per world); phenotype gradient = slope of ill_g on log m.
  python j2grad.py --src g4dM_r11g --cost on --outdir runs/j2live/grad_g4dM_r11g_on"""
import argparse, json, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim2 import T_LOGETA, Config2, World2  # noqa: E402

MULT = [0.5, 2 ** -0.5, 1.0, 2 ** 0.5, 2.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="grid run name; its dump_end.pt is read from <outdir>/../<src>/")
    ap.add_argument("--cost", choices=("on", "off"), default="on")
    ap.add_argument("--steps", type=int, default=1100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    if os.environ.get("ALIFE_NICE"):
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass
    t0 = time.time()
    os.makedirs(a.outdir, exist_ok=True)
    src = os.path.join(os.path.dirname(os.path.abspath(a.outdir)), a.src, "dump_end.pt")
    d = torch.load(src, map_location="cpu", weights_only=False)
    cfg = dict(d["cfg"])
    mask = [m for m in cfg.get("mut_mask", []) if not ((m[0] == "traits" and list(m[1]) == [T_LOGETA]) or
                                                     (m[0] == "hebb2" and list(m[1]) == [0, 0, 5]))]
    cfg["mut_mask"] = mask
    if a.cost == "off":
        cfg["eta_cost"] = 0.0
    fields = set(Config2.__dataclass_fields__)
    w = World2(Config2(**{k: v for k, v in cfg.items() if k in fields}), device=a.device)
    w.load_state_dict(d)
    if a.cost == "off":
        w.cfg.eta_cost = 0.0
    A = w.A
    n = A["E"].shape[0]
    g = torch.Generator().manual_seed(a.seed)
    grp = torch.randint(0, len(MULT), (n,), generator=g)
    A["tag"] = grp.to(A["tag"].dtype)
    A["hebb2"][:, 0, 0, 5] = A["hebb2"][:, 0, 0, 5] * torch.tensor(MULT, dtype=A["hebb2"].dtype)[grp]
    I, G = w.I, len(MULT)

    def counts():
        isl, tg = w.A["isl"].long(), w.A["tag"].long()
        c = torch.zeros(I * G, dtype=torch.long).index_add_(0, isl * G + tg, torch.ones_like(isl))
        ill = torch.zeros(I * G).index_add_(0, isl * G + tg, (w.A["illnow"] > 0).float())
        return c.view(I, G).numpy().astype(float), ill.view(I, G).numpy()

    n0, _ = counts()
    ill_sum = np.zeros((I, G))
    ill_n = np.zeros((I, G))
    for _ in range(a.steps):
        w.step()
        c, il = counts()
        ill_sum += il
        ill_n += c
        if w.A["E"].shape[0] == 0:
            break
    n1, _ = counts()
    lm = np.log(MULT)
    res = {}
    for i in range(I):
        fit = np.log((n1[i] + 1) / (n0[i] + 1))
        ill = ill_sum[i] / np.maximum(ill_n[i], 1)
        beta = float(np.polyfit(lm, fit, 1)[0])
        pbeta = float(np.polyfit(lm, ill, 1)[0])
        res[str(i)] = dict(n0=n0[i].tolist(), n1=n1[i].tolist(), fit=fit.tolist(), ill=ill.tolist(), beta=beta, pbeta=pbeta)
    out = dict(src=a.src, cost=a.cost, steps=a.steps, mult=MULT, worlds=res,
               beta_mean=float(np.mean([v["beta"] for v in res.values()])),
               pbeta_mean=float(np.mean([v["pbeta"] for v in res.values()])))
    json.dump(out, open(os.path.join(a.outdir, "grad.json"), "w"), indent=1)
    json.dump(dict(src=a.src, cost=a.cost, steps=a.steps, seed=a.seed, minutes=round((time.time() - t0) / 60, 2)),
              open(os.path.join(a.outdir, "config.json"), "w"), indent=1)
    print(json.dumps(dict(beta=out["beta_mean"], pbeta=out["pbeta_mean"], minutes=round((time.time() - t0) / 60, 2))))


if __name__ == "__main__":
    main()
