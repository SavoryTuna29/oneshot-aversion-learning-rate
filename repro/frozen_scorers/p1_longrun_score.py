"""Score designs/p1_longrun_prereg.md (written before any _lg output was opened).  python p1_longrun_score.py"""
import csv, json, math, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "j2live")


def done(r):
    p = os.path.join(D, r, "config.json")
    return os.path.exists(p) and "minutes" in open(p).read()


def rows(r):
    return [x for x in csv.DictReader(open(os.path.join(D, r, "log.csv"))) if x["H"] != "" and x["gen"] != ""]


def at(r, g):  # first logged row with mean generation >= g (else the last row)
    R = rows(r)
    for x in R:
        if float(x["gen"]) >= g:
            return x
    return R[-1]


f = lambda x, k: float(x[k])
s_of = lambda x: f(x, "etaH") * (1 + f(x, "K") * f(x, "nov"))


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3), len(d)]


S = {}
for d in ("S", "M"):
    ks = [k for k in range(10) if all(done(f"{a}_lg{k}") for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn"))]
    a0 = lambda k, g: math.log(f(at(f"g0d{d}_lg{k}", g), "etaH") / f(rows(f"g0d{d}_lg{k}")[0], "etaH"))
    a4 = lambda k, g, arm: math.log(f(at(f"{arm}_lg{k}", g), "etaH") / f(rows(f"{arm}_lg{k}")[0], "etaH"))
    S[f"LR-1 gap K0-K4 dlog_alpha gen150 [{d}]"] = boot([a0(k, 150) - a4(k, 150, f"g4d{d}") for k in ks])
    for arm, tag in ((f"g4d{d}", "uncosted"), (f"g4d{d}ckn", "costed")):
        D46 = [math.log(s_of(at(f"{arm}_lg{k}", 46))) - math.log(f(at(f"g0d{d}_lg{k}", 46), "etaH")) for k in ks]
        D150 = [math.log(s_of(at(f"{arm}_lg{k}", 150))) - math.log(f(at(f"g0d{d}_lg{k}", 150), "etaH")) for k in ks]
        S[f"D46 {tag} [{d}]"] = boot(D46)
        S[f"D150 {tag} [{d}]"] = boot(D150)
        S[f"|D46|-|D150| {tag} [{d}] (LR-2/LR-4)"] = boot([abs(a) - abs(b) for a, b in zip(D46, D150)])
    S[f"gen_reached_min [{d}]"] = min(float(rows(f"{a}_lg{k}")[-1]["gen"]) for k in ks for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn")) if ks else None
for k, v in S.items():
    print(f"{k:45s} {v}")
json.dump(S, open(os.path.join(os.path.dirname(D), "p1_longrun_score.json"), "w"), indent=1)
