"""E-45 decisive check (CPU): does learned plasticity change any eat decision in Exp J's evolved a2 populations?
For each plastic agent (abl not frozen, eta > 0): the eat decision out[:, 5] > 0 computed twice on the SAME input and
hidden state, once with learned weights (w1, w2) and once with innate weights (w1i, w2i); traces zeroed so no update
happens during the comparison. Inputs: the agent's own current input, and the same with the own-cell cue (input 0)
forced to +1 (uncued type) and to -1 (cued type). Reading pre-stated in NOTEBOOK 16:30 (38aea13).
  python f1_crossing.py runs/expJ/a2_J0_b0_T150 ..."""
import json
import sys

import torch

sys.path.insert(0, ".")
import sim2 as S  # noqa: E402


def decide(w, inp, learned):
    """Eat decision with learned vs innate weights on the same input / hidden state. Plasticity is switched off for the
    call (BUGS P-2, 11-27: otherwise the rw learners apply an update inside the probe, and the LOCAL rw rewrites w2 from
    its table, which erased the innate branch). For local rw the learned weight is the current tile's table entry."""
    A = w.A
    keep = {k: A[k].clone() for k in ("w1", "w2", "h", "E1", "E2")}
    if learned and getattr(w.cfg, "rw_local", 0) > 0 and "rwlt" in A and A["rwlt"].shape[1] > 0:
        cur = torch.gather(A["rwlt"], 1, w._rw_key().unsqueeze(1)).squeeze(1)
        eta = A["traits"][:, S.T_LOGETA].exp() * ~((A["abl"] == 1) | (A["abl"] == 4))
        loc = (A["w2i"][:, 0, 5] - w.cfg.rw_gain * A["hebb2"][:, 0, 0, 5] * cur).clamp(-w.cfg.w_clip, w.cfg.w_clip)
        A["w2"] = A["w2"].clone()
        A["w2"][:, 0, 5] = torch.where(eta > 0, loc, A["w2"][:, 0, 5])
    bias = None
    if not learned:
        A["w1"], A["w2"] = A["w1i"].clone(), A["w2i"].clone()
        if getattr(w.cfg, "rw_two", False) and "rwbias" in A:  # rw2c: the innate decision has no learned bias
            bias = A["rwbias"]
            A["rwbias"] = torch.zeros_like(bias)
    A["E1"], A["E2"] = torch.zeros_like(A["E1"]), torch.zeros_like(A["E2"])
    plastic = w.cfg.plastic
    w.cfg.plastic = False
    try:
        out = w._think(inp)
    finally:
        w.cfg.plastic = plastic
    for k, v in keep.items():
        A[k] = v
    if bias is not None:
        A["rwbias"] = bias
    return out[:, 5] > 0


def main():
    torch.set_num_threads(4)
    res = []
    for d in sys.argv[1:]:
        s = torch.load(f"{d}/ckpt.pt", map_location="cpu", weights_only=False)
        w = S.World2(S.Config2(**s["cfg"]), device="cpu")
        w.load_state_dict(s)
        A = w.A
        plastic = (A["traits"][:, S.T_LOGETA].exp() > 0) & ~((A["abl"] == 1) | (A["abl"] == 4))
        inp = w._sense(A["traits"][:, S.T_LOGSIZE].exp())
        r = dict(run=d, n=int(A["E"].shape[0]), n_plastic=int(plastic.sum()),
                 eta_median=float(A["traits"][plastic, S.T_LOGETA].exp().median()))
        flips = {}
        for name, v in (("own", None), ("uncued", 1.0), ("cued", -1.0)):
            x = inp.clone()
            if v is not None:
                x[:, 0] = v
            a, b = decide(w, x, True), decide(w, x, False)
            flips[name] = (a != b)
            r[f"flip_{name}"] = float((a != b)[plastic].float().mean())
            r[f"eat_learned_{name}"] = float(a[plastic].float().mean())
            r[f"eat_innate_{name}"] = float(b[plastic].float().mean())
        anyf = (flips["uncued"] | flips["cued"])[plastic]
        r["flip_any_cue"] = float(anyf.float().mean())
        dw = (A["w2"] - A["w2i"]).abs().sum((1, 2)) + (A["w1"] - A["w1i"]).abs().sum((1, 2))
        r["mean_abs_dw"] = float(dw[plastic].mean())
        if "age" in A:
            r["age_median_flippers"] = float(A["age"][plastic][anyf].float().median()) if anyf.any() else None
            r["age_median_all"] = float(A["age"][plastic].float().median())
        res.append(r)
        print(json.dumps(r), flush=True)
    json.dump(res, open("runs/f1_crossing.json", "w"), indent=1)


if __name__ == "__main__":
    main()
