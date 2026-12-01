"""Re-derive every number quoted in paper.md from the run outputs in data/ (numpy only).

    python reproduce_numbers.py            # prints each number with its paper label, writes numbers.json

Conventions (identical to the pre-registered scorers):
- A run's start / end values are the first and last rows of its log.csv with a non-empty H column (per world).
- Net response of the learning rate: dlog(eta*H) = log(mean(eta*H) at end / mean(eta*H) at start), founders eta 0.3, H 1.
- CIs: percentile bootstrap over independent seeds (10,000 resamples, numpy default_rng(0)), 95%.
- Paired contrasts pair runs that share a seed tag (same seed, same world maps, same hardware class).
- Marker null: 2.24 x the 95th percentile of the 16 neutral marker loci's end-minus-start changes, pooled over all runs
  of a grid row set (pre-registered threshold).
"""
import csv, glob, json, math, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
OUT = {}


def ends(run):
    rows = [r for r in csv.DictReader(open(os.path.join(D, run, "log.csv"))) if r["H"] != ""]
    W = {}
    for r in rows:
        W.setdefault(int(r["world"]), []).append(r)
    return {w: (rr[0], rr[-1]) for w, rr in sorted(W.items())}


def f(r, k):
    return float(r[k]) if r.get(k, "") not in ("", None) else float("nan")


def dlog(run, key, w=None):
    E = ends(run)
    out = [math.log(f(e, key) / f(s, key)) if f(s, key) > 0 and f(e, key) > 0 else float("nan") for s, e in E.values()]
    return out if w is None else out[w]


def markers(run):
    return [f(e, f"m{j}") - f(s, f"m{j}") for s, e in ends(run).values() for j in range(16)]


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    m = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def say(label, value):
    OUT[label] = value
    print(f"{label:34s} {value}")


def done(run):
    p = os.path.join(D, run, "config.json")
    return os.path.exists(p) and "minutes" in open(p).read()


Ks, DS = (0, 1, 2, 4), ("S", "M", "L")

# ---------------- A. main grid: one seed per world (tags _wg0.._wg59) ----------------
print("== A. K x delay grid, one independent seed per world ==")
mk = []
grid = {}
for d in DS:
    ks = [k for k in range(60) if all(done(f"g{K}d{d}_wg{k}") for K in Ks)]
    v = {K: np.array([dlog(f"g{K}d{d}_wg{k}", "etaH", 0) for k in ks]) for K in Ks}
    vh = {K: np.array([dlog(f"g{K}d{d}_wg{k}", "H", 0) for k in ks]) for K in Ks}
    ve = {K: np.array([dlog(f"g{K}d{d}_wg{k}", "eta", 0) for k in ks]) for K in Ks}
    grid[d] = dict(ks=ks, v=v)
    mk += [x for K in Ks for k in ks for x in markers(f"g{K}d{d}_wg{k}")]
    say(f"A.n_seeds[{d}]", len(ks))
    for K in Ks:
        say(f"A.dlog_etaH[K{K},{d}]", boot(v[K]))
    for K in Ks:
        say(f"A.dlog_H[K{K},{d}]", boot(vh[K]))
        say(f"A.dlog_eta[K{K},{d}]", boot(ve[K]))
    rho = [spearman(np.array(Ks, float), np.array([v[K][i] for K in Ks])) for i in range(len(ks))]
    say(f"A.rho_neg[{d}]", f"{sum(r < 0 for r in rho)}/{len(rho)}")
    say(f"A.rho_mean[{d}]", round(float(np.mean(rho)), 3))
    say(f"A.gap_K0-K4[{d}]", boot(v[0] - v[4]))
    say(f"A.gap_K0-K4_pos[{d}]", f"{int((v[0] - v[4] > 0).sum())}/{len(ks)}")
    say(f"A.gap_K0-K1[{d}]", boot(v[0] - v[1]))
    say(f"A.gap_K1-K4[{d}]", boot(v[1] - v[4]))
    say(f"A.H_up_all_K[{d}]", f"{min(int((vh[K] > 0).sum()) for K in Ks)}/{len(ks)} (min over K of seeds with dlog H > 0)")
null = 2.24 * float(np.percentile(mk, 95))
say("A.marker_null", round(null, 3))
for d in DS:
    say(f"A.K0_above_null[{d}]", f"{int((grid[d]['v'][0] > null).sum())}/{len(grid[d]['ks'])}")
# hardware-class agreement (hardware_class.csv: which deterministic CPU class ran each run; pairs never cross classes)
HC = {r["run"]: r["class"] for r in csv.DictReader(open(os.path.join(os.path.dirname(D), "hardware_class.csv")))}
for d in DS:
    ks = grid[d]["ks"]
    for K in Ks:
        a = [grid[d]["v"][K][i] for i, k in enumerate(ks) if HC[f"g{K}d{d}_wg{k}"] == "intel"]
        b = [grid[d]["v"][K][i] for i, k in enumerate(ks) if HC[f"g{K}d{d}_wg{k}"] == "amd"]
        say(f"A.class_intel/amd[K{K},{d}]", [round(float(np.mean(a)), 3), round(float(np.mean(b)), 3), len(a), len(b)])

# ---------------- B. crossover row, delay U[10,12] (exploratory; tags _gx0.._gx9) ----------------
print("== B. delay U[10,12] crossover (exploratory, 10 independent seeds) ==")
x0 = np.array([dlog(f"g0dX_gx{k}", "etaH", 0) for k in range(10)])
x4 = np.array([dlog(f"g4dX_gx{k}", "etaH", 0) for k in range(10)])
say("B.dlog_etaH[K0,X]", boot(x0))
say("B.dlog_etaH[K4,X]", boot(x4))
say("B.gap_K0-K4[X]", boot(x0 - x4))
say("B.gap_pos[X]", f"{int((x0 - x4 > 0).sum())}/10")

# ---------------- C. earlier batched grid (10 worlds amd in one process per cell; 5 worlds intel) ----------------
print("== C. earlier batched grid (worlds share a process: CIs below are world-level and anti-conservative) ==")
for tag, cls in (("_r11g", "amd"), ("_r11gm", "intel")):
    for d in DS:
        v = {K: np.array(dlog(f"g{K}d{d}{tag}", "etaH")) for K in Ks}
        say(f"C.{cls}.means[{d}]", [round(float(v[K].mean()), 3) for K in Ks])
        say(f"C.{cls}.gap_K0-K4[{d}]", boot(v[0] - v[4]))

# ---------------- D. selection-gradient assay (frozen-gain competition; delay M) ----------------
print("== D. selection gradient on log gain (beta; batched worlds) ==")
for tag, cls in (("_r11g", "amd"), ("_r11gm", "intel")):
    for cost in ("on", "off"):
        bs = {}
        for K in Ks:
            g = json.load(open(os.path.join(D, f"grad_g{K}dM{tag}_{cost}", "grad.json")))
            mult = np.log(np.array(g["mult"]))
            bw = []
            for w, r in g["worlds"].items():
                fit = np.array(r["fit"], float)
                ok = ~np.isnan(fit)
                bw.append(float(np.polyfit(mult[ok], fit[ok], 1)[0]))
            bs[K] = np.array(bw)
            assert abs(np.mean(bw) - g["beta_mean"]) < 1e-6, (K, cost, np.mean(bw), g["beta_mean"])
        say(f"D.{cls}.cost_{cost}.beta", [round(float(bs[K].mean()), 2) for K in Ks])
        say(f"D.{cls}.cost_{cost}.K4/K0", round(float(bs[4].mean() / bs[0].mean()), 2))
        say(f"D.{cls}.cost_{cost}.K4_pos", f"{int((bs[4] > 0).sum())}/{len(bs[4])}")
        say(f"D.{cls}.cost_{cost}.K0-K4", boot(bs[0] - bs[4]))

# ---------------- E. why eta falls: decoupling and mutation-scale controls ----------------
print("== E. eta's fall in the evolvable-K genome (live) ==")
ks = [k for k in range(60) if all(done(f"{a}_wq{k}") for a in ("live", "livesplit", "live_mm"))]
de = {a: np.array([dlog(f"{a}_wq{k}", "eta", 0) for k in ks]) for a in ("live", "livesplit", "live_mm")}
say("E.n_seeds", len(ks))
for a in de:
    say(f"E.dlog_eta[{a}]", boot(de[a]))
say("E.split-live", boot(de["livesplit"] - de["live"]))
say("E.split_relief_frac", round(float((de["livesplit"] - de["live"]).mean() / abs(de["live"].mean())), 2))
say("E.mm-live", boot(de["live_mm"] - de["live"]))
say("E.mm_relief_frac", round(float((de["live_mm"] - de["live"]).mean() / abs(de["live"].mean())), 2))
say("E.mm_still_falls", f"{int((de['live_mm'] < 0).sum())}/{len(ks)} seeds with dlog eta < 0")
# earlier, smaller runs of the same contrasts
a = np.array([dlog(f"livesplit_ls{k}", "eta", 0) - dlog(f"live_ls{k}", "eta", 0) for k in range(10)])
say("E.early.split-live_ls(10 seeds)", boot(a))
_l = np.array([dlog(f"live_ls{k}", "eta", 0) for k in range(10)])
say("E.early.split_relief_frac_ls(10 seeds)", round(float(a.mean() / abs(_l.mean())), 2))
a = np.array([dlog(f"live_mm_mm{k}", "eta", 0) - dlog(f"live_mm{k}", "eta", 0) for k in range(10)])
say("E.early.mm-live_mm(10 seeds)", boot(a))
b = {r: np.array(dlog(f"{r}_r11g", "eta")) for r in ("live", "livesplit", "liveos", "liveboth")}
say("E.early.batched_dlog_eta[live,split,os,both]", [round(float(b[r].mean()), 3) for r in b])
say("E.early.batched_split-live", boot(b["livesplit"] - b["live"]))

# ---------------- F. red-team controls C1 / C2 (designs: prereg/p1_redteam_controls.md) ----------------
print("== F. red-team controls: C1 costed one-shot step, C2 toxin cost paid at the bite ==")
def last_n(run):
    return int(list(csv.DictReader(open(os.path.join(D, run, "log.csv"))))[-1]["n"])
for d in ("S", "M"):
    ks = [k for k in range(60) if all(done(f"{a}_wg{k}") for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn"))]
    a0 = np.array([dlog(f"g0d{d}_wg{k}", "etaH", 0) for k in ks])
    a4 = np.array([dlog(f"g4d{d}_wg{k}", "etaH", 0) for k in ks])
    a4c = np.array([dlog(f"g4d{d}ckn_wg{k}", "etaH", 0) for k in ks])
    ls = []
    for k in ks:
        e4 = ends(f"g4d{d}ckn_wg{k}")[0][1]; e0 = ends(f"g0d{d}_wg{k}")[0][1]
        ls.append(math.log(f(e4, "etaH") * (1 + f(e4, "K") * f(e4, "nov"))) - math.log(f(e0, "etaH")))
    say(f"F.C1.n[{d}]", len(ks))
    say(f"F.C1.dlog_etaH_K4ckn[{d}]", boot(a4c))
    say(f"F.C1a.gap_K0-K4ckn[{d}]", boot(a0 - a4c))
    say(f"F.C1b.log_s_K4ckn-log_alpha_K0[{d}]", boot(ls))
    say(f"F.C1c.costed-uncosted_gap[{d}]", boot((a0 - a4c) - (a0 - a4)))
    say(f"F.C1.nov_end_K4ckn[{d}]", boot([f(ends(f"g4d{d}ckn_wg{k}")[0][1], "nov") for k in ks]))
def last_gen(run):  # last logged mean generation (blank once a world is extinct)
    g = [float(r["gen"]) for r in csv.DictReader(open(os.path.join(D, run, "log.csv"))) if r["gen"] != ""]
    return g[-1] if g else 0.0
spg, spg2, rows = {}, {}, []
for i, d in enumerate(("S", "M", "L")):
    ks = [k for k in range(60) if done(f"g0d{d}cn_wg{k}") and done(f"g4d{d}cn_wg{k}")]
    n0 = [last_n(f"g0d{d}cn_wg{k}") for k in ks]; n4 = [last_n(f"g4d{d}cn_wg{k}") for k in ks]
    ok = [j for j in range(len(ks)) if n0[j] >= 50 and n4[j] >= 50]
    a0 = np.array([dlog(f"g0d{d}cn_wg{ks[j]}", "etaH", 0) for j in ok])
    a4 = np.array([dlog(f"g4d{d}cn_wg{ks[j]}", "etaH", 0) for j in ok])
    te = [json.load(open(os.path.join(D, f"g0d{d}cn_wg{k}", "config.json")))["t_end"] for k in ks]
    lg = [last_gen(f"g0d{d}cn_wg{k}") for k in ks]
    sp = [t / 46 for t in te]                                  # frozen pre-registered definition
    sp2 = [t / g for t, g in zip(te, lg) if g >= 46]           # corrected: only runs that reached generation 46
    spg[d], spg2[d] = float(np.mean(sp)), float(np.mean(sp2))
    say(f"F.C2.n_used/n[{d}]", f"{len(ok)}/{len(ks)}")
    say(f"F.C2.extinct_K0/K4[{d}]", f"{sum(x == 0 for x in n0)}/{sum(x == 0 for x in n4)} of {len(ks)}")
    say(f"F.C2.reached_gen46_K0[{d}]", f"{len(sp2)}/{len(ks)}")
    say(f"F.C2.dlog_etaH_K0[{d}]", boot(a0))
    say(f"F.C2.dlog_etaH_K4[{d}]", boot(a4))
    say(f"F.C2b.gap_K0-K4[{d}]", boot(a0 - a4))
    say(f"F.C2.steps_per_gen_K0_frozen_t_end/46[{d}]", boot(sp))
    say(f"F.C2.steps_per_gen_K0_reached46[{d}]", boot(sp2))
    say(f"F.C2.n_end_K0[{d}]", boot(n0))
    say(f"F.C2.used_seeds_reached_gen46[{d}]", f"{sum(lg[j] >= 46 for j in ok)}/{len(ok)}")
    rows += [(i, a0[j], a0[j] - a4[j], math.log(te[ok[jj]] / 46), a4[j]) for jj, j in enumerate(range(len(ok)))]
say("F.C2a.spg_rel_diff_L_vs_S_frozen", round(abs(spg["L"] - spg["S"]) / spg["S"], 3))
say("F.C2a.spg_rel_diff_L_vs_S_reached46", round(abs(spg2["L"] - spg2["S"]) / spg2["S"], 3))
for d in ("S", "M", "L"):  # original grid (toxin cost deferred to illness onset), K0, for comparison
    say(f"F.orig.steps_per_gen_K0[{d}]", boot([json.load(open(os.path.join(D, f"g0d{d}_wg{k}", "config.json")))["t_end"] / 46
                                              for k in range(60) if done(f"g0d{d}_wg{k}")]))
    say(f"F.orig.n_end_K0[{d}]", boot([last_n(f"g0d{d}_wg{k}") for k in range(60) if done(f"g0d{d}_wg{k}")]))
say("F.C2e.pop_L/pop_S_K0", round(OUT["F.C2.n_end_K0[L]"][0] / OUT["F.C2.n_end_K0[S]"][0], 3))
R = np.array(rows)
def _fit(R, col):
    X = np.column_stack([np.ones(len(R)), R[:, 0] == 1, R[:, 0] == 2, R[:, 3]]).astype(float)
    return np.linalg.lstsq(X, R[:, col], rcond=None)[0]
idx = [np.where(R[:, 0] == c)[0] for c in range(3)]
for col, yname in ((1, "dlog_etaH_K0 (pre-registered outcome)"), (4, "dlog_etaH_K4"), (2, "gap_K0-K4 (chosen after the miss)")):
    est, rng = _fit(R, col), np.random.default_rng(0)
    B = np.array([_fit(R[np.concatenate([rng.choice(i, len(i)) for i in idx])], col) for _ in range(10000)])
    for j, nm in enumerate(("delayM", "delayL", "log_spg")):
        say(f"F.C2a_fallback[{yname}].{nm}", [round(float(est[j + 1]), 3), round(float(np.percentile(B[:, j + 1], 2.5)), 3),
                                               round(float(np.percentile(B[:, j + 1], 97.5)), 3)])
for c, d in enumerate("SML"):
    say(f"F.C2a_fallback.log_spg_range[{d}]", [round(float(R[idx[c], 3].min()), 3), round(float(R[idx[c], 3].max()), 3)])

# wall time of one one-world run (config.json "minutes"; all _wg runs, grid and controls; 1 CPU thread or more)
_mins = [json.load(open(os.path.join(D, r, "config.json")))["minutes"] for r in sorted(os.listdir(D))
         if "_wg" in r and done(r)]
say("F.run_minutes_p5/p50/p95", [round(float(x), 1) for x in np.percentile(_mins, [5, 50, 95])])
for d in ("S", "M", "L"):
    v = np.array([[dlog(f"g{K}d{d}_wg{k}", "etaH", 0) for K in Ks] for k in range(60)])
    say(f"A.strictly_decreasing_over_K[{d}]", f"{int((np.diff(v, axis=1) < 0).all(1).sum())}/60")
# derived figures quoted in the text
say("F.orig.spg_ratio_S/L_K0", round(OUT["F.orig.steps_per_gen_K0[S]"][0] / OUT["F.orig.steps_per_gen_K0[L]"][0], 2))
for d in ("S", "M"):
    _nv = []
    for k in range(60):
        L = [f(r, "nov") for r in csv.DictReader(open(os.path.join(D, f"g4d{d}ckn_wg{k}", "log.csv"))) if r["nov"] not in ("", "nan")]
        L = L[len(L) // 10:]
        _nv.append((np.mean(L), np.std(L)))
    say(f"F.C1.nov_run_mean/within_run_sd[{d}]", [round(float(np.mean([a for a, _ in _nv])), 3), round(float(np.mean([b for _, b in _nv])), 3)])
    _sp = lambda r: json.load(open(os.path.join(D, r, "config.json")))["t_end"] / 46
    say(f"A.steps_per_gen_K4/K0[{d}]", round(float(np.mean([_sp(f"g4d{d}_wg{k}") for k in range(60)]) /
                                                   np.mean([_sp(f"g0d{d}_wg{k}") for k in range(60)])), 3))
say("F.C2.usable_seeds_total", sum(int(OUT[f"F.C2.n_used/n[{d}]"].split("/")[0]) for d in "SML"))
# ---------------- G. addendum (v2): 150-generation long runs (tags _lg0.._lg9; prereg/p1_longrun.md) ----------------
print("== G. long runs, 150 generations (10 seeds per delay; frozen scorer: frozen_scorers/p1_longrun_score.py) ==")


def lrows(run):  # rows with a logged H and generation (one world)
    return [r for r in csv.DictReader(open(os.path.join(D, run, "log.csv"))) if r["H"] != "" and r["gen"] != ""]


def lat(run, g):  # first logged row with mean generation >= g (else the last row), as in the frozen scorer
    R_ = lrows(run)
    return next((r for r in R_ if float(r["gen"]) >= g), R_[-1])


def leff(r):  # s = mean(eta*H) * (1 + K * mean nov)
    return f(r, "etaH") * (1 + f(r, "K") * f(r, "nov"))


def lboot(d):
    return boot(d) + [len(d)]


GS = (46, 75, 100, 125, 150)
for d in ("S", "M"):
    ks = [k for k in range(10) if all(done(f"{a}_lg{k}") for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn"))]
    la = lambda run, g: math.log(f(lat(run, g), "etaH") / f(lrows(run)[0], "etaH"))
    say(f"G.n_seeds[{d}]", len(ks))
    say(f"G.gen_reached_min[{d}]", round(min(float(lrows(f"{a}_lg{k}")[-1]["gen"]) for k in ks
                                             for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn")), 1))
    # pre-registered readouts (LR-1..LR-4), identical to the frozen scorer
    say(f"G.LR1.gap_K0-K4_gen150[{d}]", lboot([la(f"g0d{d}_lg{k}", 150) - la(f"g4d{d}_lg{k}", 150) for k in ks]))
    for arm, tag in ((f"g4d{d}", "uncosted"), (f"g4d{d}ckn", "costed")):
        Dg = {g: [math.log(leff(lat(f"{arm}_lg{k}", g))) - math.log(f(lat(f"g0d{d}_lg{k}", g), "etaH")) for k in ks] for g in GS}
        say(f"G.D46[{tag},{d}]", lboot(Dg[46]))
        say(f"G.D150[{tag},{d}]", lboot(Dg[150]))
        say(f"G.LR2/4.|D46|-|D150|[{tag},{d}]", lboot([abs(a) - abs(b) for a, b in zip(Dg[46], Dg[150])]))
        # descriptive, added after scoring: D along the run, n, and the K4 arm's own alpha
        say(f"G.post.D_at_gen46/75/100/125/150[{tag},{d}]", [round(float(np.mean(Dg[g])), 3) for g in GS])
        say(f"G.post.nov_at_gen46/150[{tag},{d}]", [round(float(np.mean([f(lat(f'{arm}_lg{k}', g), 'nov') for k in ks])), 3) for g in (46, 150)])
        say(f"G.post.dlog_alpha_gen46/150[{tag},{d}]", [round(float(np.mean([la(f'{arm}_lg{k}', g) for k in ks])), 3) for g in (46, 150)])
        say(f"G.post.D_shrinks_46to150[{tag},{d}]", f"{sum(abs(b) < abs(a) for a, b in zip(Dg[46], Dg[150]))}/{len(ks)}")
        # sensitivity: average log s and log alpha over regular rows (every 200 steps; the extra row written when the run
        # stops is excluded, see below) with generation in [41, 51] and [140, 150]
        def wD(k, lo, hi):
            A_ = [r for r in lrows(f"{arm}_lg{k}")[:-1] if lo <= float(r["gen"]) <= hi]
            Z_ = [r for r in lrows(f"g0d{d}_lg{k}")[:-1] if lo <= float(r["gen"]) <= hi]
            return np.mean([math.log(leff(r)) for r in A_]) - np.mean([math.log(f(r, "etaH")) for r in Z_])
        W46, W150 = [wD(k, 41, 51) for k in ks], [wD(k, 140, 150.5) for k in ks]
        say(f"G.post.window.D46/D150[{tag},{d}]", [round(float(np.mean(W46)), 3), round(float(np.mean(W150)), 3)])
        say(f"G.post.window.|D46|-|D150|[{tag},{d}]", lboot([abs(a) - abs(b) for a, b in zip(W46, W150)]))
        # the run writes one extra "shutdown" row when it stops (j2live.py), at an arbitrary step; regular rows are written
        # every 200 steps. Readouts that avoid the shutdown row:
        Wt46 = [wD(k, 46, 56) for k in ks]
        say(f"G.post.window_trailing46-56/140-150.|D46|-|D150|[{tag},{d}]", lboot([abs(a) - abs(b) for a, b in zip(Wt46, W150)]))

        def lastreg(run):
            return lrows(run)[-2]
        DR = [math.log(leff(lastreg(f"{arm}_lg{k}"))) - math.log(f(lastreg(f"g0d{d}_lg{k}"), "etaH")) for k in ks]
        say(f"G.post.lastregular.D[{tag},{d}]", lboot(DR))
        say(f"G.post.lastregular.|D46|-|D|[{tag},{d}]", lboot([abs(a) - abs(b) for a, b in zip(Dg[46], DR)]))
        _ph = {p_: [f(r, "nov") for k in ks for r in lrows(f"{arm}_lg{k}")[:-1] if float(r["gen"]) > 30 and int(r["t"]) % 150 == p_]
               for p_ in (0, 50, 100)}
        say(f"G.post.nov_regular_rows_by_t%150=0/50/100[{tag},{d}]", [round(float(np.mean(_ph[p_])), 3) for p_ in (0, 50, 100)])
        say(f"G.post.shutdown_row_nov_excess[{tag},{d}]", round(float(np.mean([f(lrows(f'{arm}_lg{k}')[-1], 'nov') - np.mean(
            [f(r, 'nov') for r in lrows(f'{arm}_lg{k}')[-6:-1]]) for k in ks])), 3))

        # slope of D per 50 generations over regular rows with generation 100-150 (per seed OLS, then bootstrap)
        def slopeD(k):
            A_ = {r["t"]: r for r in lrows(f"{arm}_lg{k}")[:-1]}; Z_ = {r["t"]: r for r in lrows(f"g0d{d}_lg{k}")[:-1]}
            # arms are not step-aligned in generation; pair each K4 row with the K0 row nearest in generation
            zg = np.array([float(r["gen"]) for r in Z_.values()]); zl = np.array([math.log(f(r, "etaH")) for r in Z_.values()])
            xs, ys = [], []
            for r in A_.values():
                g = float(r["gen"])
                if 100 <= g <= 150:
                    xs.append(g); ys.append(math.log(leff(r)) - zl[np.argmin(abs(zg - g))])
            return float(np.polyfit(xs, ys, 1)[0]) * 50
        say(f"G.post.D_slope_per50gen_100to150[{tag},{d}]", lboot([slopeD(k) for k in ks]))
    say(f"G.post.gap_K0-K4_gen46[{d}]", lboot([la(f"g0d{d}_lg{k}", 46) - la(f"g4d{d}_lg{k}", 46) for k in ks]))
    say(f"G.post.dlog_alpha_K0_gen46/150[{d}]", [round(float(np.mean([la(f'g0d{d}_lg{k}', g) for k in ks])), 3) for g in (46, 150)])
    say(f"G.post.dlog_alpha_K0_gen100to150[{d}]", lboot([la(f"g0d{d}_lg{k}", 150) - la(f"g0d{d}_lg{k}", 100) for k in ks]))
    say(f"G.post.gap_change_gen100to150[{d}]", lboot([(la(f"g0d{d}_lg{k}", 150) - la(f"g4d{d}_lg{k}", 150))
                                                      - (la(f"g0d{d}_lg{k}", 100) - la(f"g4d{d}_lg{k}", 100)) for k in ks]))
    say(f"G.post.gap_change_gen46to100[{d}]", lboot([(la(f"g0d{d}_lg{k}", 100) - la(f"g4d{d}_lg{k}", 100))
                                                     - (la(f"g0d{d}_lg{k}", 46) - la(f"g4d{d}_lg{k}", 46)) for k in ks]))
    say(f"G.post.dlog_alpha_K4costed_gen46/90/150[{d}]", [round(float(np.mean([la(f'g4d{d}ckn_lg{k}', g) for k in ks])), 3) for g in (46, 90, 150)])
    # identity: arms of a tag share founders, so D(g) = log(1 + 4 n(g)) - gap(g) up to rounding; the fixed-step account
    # predicts gap -> log(1 + 4 n). n here: mean over regular rows with generation 100-150 in the uncosted K = 4 arm
    _n = float(np.mean([f(r, "nov") for k in ks for r in lrows(f"g4d{d}_lg{k}")[:-1] if float(r["gen"]) >= 100]))
    say(f"G.post.nov_regular_gen100-150[uncosted,{d}]", round(_n, 3))
    say(f"G.post.null_target_gap=log(1+4n)[{d}]", round(math.log(1 + 4 * _n), 3))
_lm =[json.load(open(os.path.join(D, r, "config.json")))["minutes"] for r in sorted(os.listdir(D)) if "_lg" in r and done(r)]
say("G.run_minutes_p5/p50/p95", [round(float(x), 1) for x in np.percentile(_lm, [5, 50, 95])])
say("G.run_minutes_min/max", [round(float(min(_lm)), 1), round(float(max(_lm)), 1)])
say("G.post.D150_zero_needs_n[S/M]", [round((math.exp(OUT["G.LR1.gap_K0-K4_gen150[S]"][0]) - 1) / 4, 3), round((math.exp(OUT["G.LR1.gap_K0-K4_gen150[M]"][0]) - 1) / 4, 3)])
# ---------------- H. addendum (v3): replication of C1/C2 on a third CPU class (tags _wp0.._wp19; prereg/p1_controls.md) ----------------
# Readouts H.C1* / H.C2* are those of the frozen scorer frozen_scorers/p1c_score_rep3.py (= section F on the _wp tags).
# Everything labelled H.post was added after the frozen scorer had run.
print("== H. addendum (v3): replication of C1/C2 on a third CPU class (cpu3), 20 fresh seed tags ==")
import zlib
WP = range(20)
_wpr = sorted(r for r in os.listdir(D) if "_wp" in r)
say("H.runs_done/total", f"{sum(done(r) for r in _wpr)}/{len(_wpr)}")
say("H.seed=crc32(j2live|1.4|tag)_all_runs", all(json.load(open(os.path.join(D, r, "config.json")))["seed"] ==
                                                zlib.crc32(f"j2live|1.4|_{r.split('_')[-1]}".encode()) % 2 ** 31 for r in _wpr))
def bdiff(a, b, B=10000, seed=0):  # unpaired bootstrap of mean(a) - mean(b) (replication minus main grid; post hoc)
    a, b = np.asarray(a, float), np.asarray(b, float); g = np.random.default_rng(seed)
    m = a[g.integers(0, len(a), (B, len(a)))].mean(1) - b[g.integers(0, len(b), (B, len(b)))].mean(1)
    return [round(float(a.mean() - b.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]
def c1(tag, rng, d):
    ks = [k for k in rng if all(done(f"{a}{tag}{k}") for a in (f"g0d{d}", f"g4d{d}", f"g4d{d}ckn"))]
    a0 = np.array([dlog(f"g0d{d}{tag}{k}", "etaH", 0) for k in ks])
    a4 = np.array([dlog(f"g4d{d}{tag}{k}", "etaH", 0) for k in ks])
    a4c = np.array([dlog(f"g4d{d}ckn{tag}{k}", "etaH", 0) for k in ks])
    ls = np.array([math.log(f(ends(f"g4d{d}ckn{tag}{k}")[0][1], "etaH") * (1 + f(ends(f"g4d{d}ckn{tag}{k}")[0][1], "K")
                   * f(ends(f"g4d{d}ckn{tag}{k}")[0][1], "nov"))) - math.log(f(ends(f"g0d{d}{tag}{k}")[0][1], "etaH")) for k in ks])
    return ks, a0, a4, a4c, ls
def c2(tag, rng, d):
    ks = [k for k in rng if done(f"g0d{d}cn{tag}{k}") and done(f"g4d{d}cn{tag}{k}")]
    ok = [k for k in ks if last_n(f"g0d{d}cn{tag}{k}") >= 50 and last_n(f"g4d{d}cn{tag}{k}") >= 50]
    a0 = np.array([dlog(f"g0d{d}cn{tag}{k}", "etaH", 0) for k in ok]); a4 = np.array([dlog(f"g4d{d}cn{tag}{k}", "etaH", 0) for k in ok])
    return ks, ok, a0, a4
for d in ("S", "M"):
    ks, a0, a4, a4c, ls = c1("_wp", WP, d)
    _, m0, m4, m4c, mls = c1("_wg", range(60), d)
    say(f"H.C1.n[{d}]", len(ks))
    say(f"H.C1.dlog_etaH_K0[{d}]", boot(a0))
    say(f"H.C1.dlog_etaH_K4ckn[{d}]", boot(a4c))
    say(f"H.C1.dlog_etaH_K4_uncosted[{d}]", boot(a4))
    say(f"H.C1a.gap_K0-K4ckn[{d}]", boot(a0 - a4c))
    say(f"H.C1b.log_s_K4ckn-log_alpha_K0[{d}]", boot(ls))
    say(f"H.C1c.costed-uncosted_gap[{d}]", boot((a0 - a4c) - (a0 - a4)))
    say(f"H.C1.nov_end_K4ckn[{d}]", boot([f(ends(f"g4d{d}ckn_wp{k}")[0][1], "nov") for k in ks]))
    say(f"H.post.gap_K0-K4_uncosted[{d}]", boot(a0 - a4))
    say(f"H.post.rep-main.gap_K0-K4_uncosted[{d}]", bdiff(a0 - a4, m0 - m4))
    say(f"H.post.rep-main.C1a[{d}]", bdiff(a0 - a4c, m0 - m4c))
    say(f"H.post.rep-main.C1b[{d}]", bdiff(ls, mls))
    say(f"H.post.rep-main.C1c[{d}]", bdiff((a0 - a4c) - (a0 - a4), (m0 - m4c) - (m0 - m4)))
    ks2, ok, b0, b4 = c2("_wp", WP, d)
    _, _, n0, n4 = c2("_wg", range(60), d)
    say(f"H.C2.n_used/n[{d}]", f"{len(ok)}/{len(ks2)}")
    say(f"H.C2.dlog_etaH_K0[{d}]", boot(b0))
    say(f"H.C2.dlog_etaH_K4[{d}]", boot(b4))
    say(f"H.C2b.gap_K0-K4[{d}]", boot(b0 - b4))
    say(f"H.post.rep-main.C2b[{d}]", bdiff(b0 - b4, n0 - n4))
    say(f"H.C2.steps_per_gen_K0_frozen_t_end/46[{d}]", boot([json.load(open(os.path.join(D, f"g0d{d}cn_wp{k}", "config.json")))["t_end"] / 46 for k in ks2]))
    say(f"H.orig.steps_per_gen_K0[{d}]", boot([json.load(open(os.path.join(D, f"g0d{d}_wp{k}", "config.json")))["t_end"] / 46 for k in WP if done(f"g0d{d}_wp{k}")]))
    say(f"H.C2.n_end_K0[{d}]", boot([last_n(f"g0d{d}cn_wp{k}") for k in ks2]))
    say(f"H.orig.n_end_K0[{d}]", boot([last_n(f"g0d{d}_wp{k}") for k in WP if done(f"g0d{d}_wp{k}")]))
    say(f"H.post.seeds_K4ckn_below_K0[{d}]", f"{int(sum(a0 - a4c > 0))}/{len(ks)}")
    say(f"H.post.seeds_K4_below_K0_uncosted[{d}]", f"{int(sum(a0 - a4 > 0))}/{len(ks)}")
    say(f"H.post.seeds_K4cn_below_K0cn[{d}]", f"{int(sum(b0 - b4 > 0))}/{len(ok)}")
_hm = [json.load(open(os.path.join(D, r, "config.json")))["minutes"] for r in _wpr if done(r)]
say("H.run_minutes_p5/p50/p95", [round(float(x), 1) for x in np.percentile(_hm, [5, 50, 95])])
say("H.run_minutes_max", round(float(max(_hm)), 1))
say("H.runs_over_15_minutes", sorted(r for r in _wpr if json.load(open(os.path.join(D, r, "config.json")))["minutes"] > 15))
say("H.all_S/M_runs_reached_gen46", all(last_gen(r) >= 46 for r in _wpr))
for d in ("S", "M"):  # post hoc: tag _wp0 held the slow, suspended runs (paper section 10); results without it
    ks2, ok, b0, b4 = c2("_wp", range(1, 20), d)
    ks, a0, a4, a4c, ls = c1("_wp", range(1, 20), d)
    say(f"H.post.without_wp0.C1a/C2b/C1b[{d}]", [boot(a0 - a4c), boot(b0 - b4), boot(ls)])
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json"), "w"), indent=1)
