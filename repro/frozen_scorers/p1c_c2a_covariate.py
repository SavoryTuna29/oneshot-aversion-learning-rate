"""C2-a fallback (designs/p1_redteam_controls.md): C2-a missed, so the delay effect in the cn arms is analysed with
steps/gen as a covariate. Per-seed OLS: y ~ 1 + [delay M] + [delay L] + log(steps/gen), cn arms, seeds with n_end >= 50
in both K0 and K4. y1 = K0 dlog_alpha; y2 = gap (K0 - K4). Seed-bootstrap CIs (10,000, default_rng(0)), resampling
seeds within each delay class. The outcome choice was made after C2-a missed (the prereg names the regression, not y).
-> runs/p1c_c2a_covariate.json"""
import csv, json, math, os
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "j2live")
GENS = 46


def ends(r):
    allr = list(csv.DictReader(open(os.path.join(D, r, "log.csv"))))
    rows = [x for x in allr if x["H"] != ""]
    return math.log(float(rows[-1]["etaH"]) / float(rows[0]["etaH"])), int(allr[-1]["n"])


rows = []
for di, d in enumerate("SML"):
    for k in range(60):
        a0, n0 = ends(f"g0d{d}cn_wg{k}")
        a4, n4 = ends(f"g4d{d}cn_wg{k}")
        if n0 < 50 or n4 < 50:
            continue
        spg = json.load(open(os.path.join(D, f"g0d{d}cn_wg{k}", "config.json")))["t_end"] / GENS
        rows.append((di, a0, a0 - a4, math.log(spg)))
R = np.array(rows)


def fit(R):
    X = np.column_stack([np.ones(len(R)), R[:, 0] == 1, R[:, 0] == 2, R[:, 3]]).astype(float)
    return [np.linalg.lstsq(X, R[:, j], rcond=None)[0] for j in (1, 2)]


est = fit(R)
rng = np.random.default_rng(0)
idx = [np.where(R[:, 0] == c)[0] for c in range(3)]
B = []
for _ in range(10000):
    s = np.concatenate([rng.choice(i, len(i)) for i in idx])
    try:
        B.append(np.concatenate(fit(R[s])))
    except np.linalg.LinAlgError:
        pass
B = np.array(B)
names = ["const", "delayM", "delayL", "log_spg"]
out = {"n_by_delay": [int(len(i)) for i in idx]}
for j, y in enumerate(("K0_dlog_alpha", "gap_K0-K4")):
    out[y] = {nm: [round(float(est[j][i]), 3), round(float(np.percentile(B[:, 4 * j + i], 2.5)), 3),
                   round(float(np.percentile(B[:, 4 * j + i], 97.5)), 3)] for i, nm in enumerate(names)}
for c in range(3):
    out[f"log_spg_range_{'SML'[c]}"] = [round(float(R[idx[c], 3].min()), 3), round(float(R[idx[c], 3].max()), 3)]
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(D), "p1c_c2a_covariate.json"), "w"), indent=1)
