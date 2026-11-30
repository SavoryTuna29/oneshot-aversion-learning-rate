"""Score the paper-1 red-team controls (designs/p1_redteam_controls.md).  python p1c_score.py -> runs/p1c_rep3_score.json (replication on a third CPU class)"""
import csv, json, math, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "j2live")
GENS = 46


def done(r):
    p = os.path.join(D, r, "config.json")
    return os.path.exists(p) and "minutes" in open(p).read()


def ends(r):
    rows = [x for x in csv.DictReader(open(os.path.join(D, r, "log.csv"))) if x["H"] != ""]
    allr = list(csv.DictReader(open(os.path.join(D, r, "log.csv"))))
    return rows[0], rows[-1], int(allr[-1]["n"])


def f(x, k):
    return float(x[k]) if x.get(k, "") not in ("", None) else float("nan")


def dla(r):
    s, e, n = ends(r)
    return math.log(f(e, "etaH") / f(s, "etaH")), n


def spg(r):
    return json.load(open(os.path.join(D, r, "config.json")))["t_end"] / GENS


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return [float("nan")] * 3
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


S = {}
# ---- C1: costed one-shot (realised multiplier), S and M; K0 partner = existing g0d*_wg ----
for d in ("S", "M"):
    ks = [k for k in range(20) if done(f"g0d{d}_wp{k}") and done(f"g4d{d}ckn_wp{k}") and done(f"g4d{d}_wp{k}")]
    a0 = np.array([dla(f"g0d{d}_wp{k}")[0] for k in ks])
    a4c = np.array([dla(f"g4d{d}ckn_wp{k}")[0] for k in ks])
    a4 = np.array([dla(f"g4d{d}_wp{k}")[0] for k in ks])
    # effective step at the end: s = alpha * (1 + K * nov); K0: s = alpha
    ls = []
    for k in ks:
        _, e4, _ = ends(f"g4d{d}ckn_wp{k}")
        _, e0, _ = ends(f"g0d{d}_wp{k}")
        ls.append(math.log(f(e4, "etaH") * (1 + f(e4, "K") * f(e4, "nov"))) - math.log(f(e0, "etaH")))
    nov = [f(ends(f"g4d{d}ckn_wp{k}")[1], "nov") for k in ks]
    S[f"C1[{d}]"] = dict(n=len(ks), dlog_alpha_K0=boot(a0), dlog_alpha_K4ckn=boot(a4c), dlog_alpha_K4_uncosted=boot(a4),
                         **{"C1-a_gap_K0-K4ckn": boot(a0 - a4c), "C1-b_logs_K4ckn-minus-logalpha_K0": boot(ls),
                            "C1-c_costed_minus_uncosted_gap": boot((a0 - a4c) - (a0 - a4)), "nov_end_K4ckn": boot(nov)})
# ---- C2: cost now, signal later; K0 / K4 paired by tag ----
for d in ("S", "M", "L"):
    ks = [k for k in range(20) if done(f"g0d{d}cn_wp{k}") and done(f"g4d{d}cn_wp{k}")]
    r0 = [dla(f"g0d{d}cn_wp{k}") for k in ks]
    r4 = [dla(f"g4d{d}cn_wp{k}") for k in ks]
    ok = [i for i in range(len(ks)) if r0[i][1] >= 50 and r4[i][1] >= 50]
    a0 = np.array([r0[i][0] for i in ok])
    a4 = np.array([r4[i][0] for i in ok])
    S[f"C2[{d}]"] = dict(n=len(ks), n_used=len(ok), excluded_small_n=len(ks) - len(ok),
                         dlog_alpha_K0=boot(a0), dlog_alpha_K4=boot(a4), **{"C2-b_gap_K0-K4": boot(a0 - a4)},
                         steps_per_gen_K0=boot([spg(f"g0d{d}cn_wp{k}") for k in ks]),
                         steps_per_gen_orig_K0=boot([spg(f"g0d{d}_wp{k}") for k in range(20) if done(f"g0d{d}_wp{k}")]),
                         n_end_K0=boot([r0[i][1] for i in range(len(ks))]),
                         n_end_orig_K0=boot([ends(f"g0d{d}_wp{k}")[2] for k in range(20) if done(f"g0d{d}_wp{k}")]))
if "C2[S]" in S and "C2[L]" in S:
    sS, sL = S["C2[S]"]["steps_per_gen_K0"][0], S["C2[L]"]["steps_per_gen_K0"][0]
    S["C2-a_spg_rel_diff_L_vs_S"] = round(abs(sL - sS) / sS, 3)
    S["C2-c_gapL_lt_gapS"] = S["C2[L]"]["C2-b_gap_K0-K4"][0] < S["C2[S]"]["C2-b_gap_K0-K4"][0]
    S["C2-e_popL/popS"] = round(S["C2[L]"]["n_end_K0"][0] / S["C2[S]"]["n_end_K0"][0], 3)
for k, v in S.items():
    print(k, v)
json.dump(S, open(os.path.join(os.path.dirname(D), "p1c_rep3_score.json"), "w"), indent=1)
