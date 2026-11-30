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
json.dump(OUT, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "numbers.json"), "w"), indent=1)
