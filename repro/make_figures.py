"""Figures 1-3 of paper.md from numbers.json (run reproduce_numbers.py first).  python make_figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(H, "numbers.json")))
OUT = os.path.join(H, "..", "figs")
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
KCOL = {0: "#6da7ec", 1: "#2a78d6", 2: "#1c5cab", 4: "#0d366b"}  # one sequential hue: K is a dose
KMRK = {0: "o", 1: "s", 2: "^", 4: "D"}
DCOL = {"S": "#2a78d6", "M": "#eb6834", "L": "#1baf7a"}  # categorical slots 1-3
DX = {"S": 2.0, "M": 7.5, "X": 11.0, "L": 16.0}
DLAB = {"S": "1-3", "M": "5-10", "X": "10-12", "L": "12-20"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})


def eb(ax, x, v, **kw):
    m, lo, hi = v
    ax.errorbar([x], [m], yerr=[[m - lo], [hi - m]], capsize=0, elinewidth=1.2, markersize=6, **kw)


def shade(ax, x0=9.25, x1=18.5):
    ax.axvspan(x0, x1, color=GRID, alpha=0.55, zorder=-2, lw=0)
    ax.text((x0 + x1) / 2, 0.98, "confounded with generation time\n(no claim; see section 4.5)",
            transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=INK2)


def zero(ax):
    ax.axhline(0, color=INK2, lw=0.8, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=-1)


# Figure 1: net response of eta*H by delay, one line per K
fig, ax = plt.subplots(figsize=(5.2, 3.4))
zero(ax)
for K in (0, 1, 2, 4):
    ds = ["S", "M", "X", "L"] if K in (0, 4) else ["S", "M", "L"]
    xs, ms = [], []
    for d in ds:
        v = N[f"B.dlog_etaH[K{K},X]"] if d == "X" else N[f"A.dlog_etaH[K{K},{d}]"]
        eb(ax, DX[d], v, color=KCOL[K], marker=KMRK[K], linestyle="none")
        xs.append(DX[d]); ms.append(v[0])
    ax.plot(xs[:2], ms[:2], color=KCOL[K], lw=2, label=f"K = {K}")  # lines only between the two unconfounded delays
    ax.annotate(f"K={K}", (xs[-1], ms[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=8)
shade(ax)
ax.set_xticks([DX[d] for d in DX], [DLAB[d] for d in DX])
ax.set_xlabel("illness delay after a toxic bite (steps, uniform range)")
ax.set_ylabel("net response  Δlog(η·H), 46 generations")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax.set_xlim(0.5, 18.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_kdelay.png"), dpi=200)

# Figure 2: decomposition into the gain H and the rate eta (two panels, one shared measure)
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
for ax, key, title in ((axs[0], "dlog_H", "gain H"), (axs[1], "dlog_eta", "rate η")):
    zero(ax)
    for d in ("S", "M", "L"):
        ks = (0, 1, 2, 4)
        vs = [N[f"A.{key}[K{K},{d}]"] for K in ks]
        for K, v in zip(ks, vs):
            eb(ax, K, v, color=DCOL[d], marker="o", linestyle="none")
        ax.plot(ks, [v[0] for v in vs], color=DCOL[d], lw=2, label=f"delay {DLAB[d]}")
    ax.set_title(f"Δlog {title}", fontsize=9, color=INK)
    ax.set_xticks((0, 1, 2, 4))
    ax.set_xlabel("one-shot gain K (fixed)")
axs[0].set_ylabel("change over 46 generations (log)")
axs[0].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_decomposition.png"), dpi=200)

# Figure 3: (a) the K0 - K4 gap by delay; (b) eta's fall and two controls
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
ax = axs[0]
zero(ax)
for d in ("S", "M", "X", "L"):
    v = N["B.gap_K0-K4[X]"] if d == "X" else N[f"A.gap_K0-K4[{d}]"]
    eb(ax, DX[d], v, color="#2a78d6", marker="o" if d != "X" else "s", linestyle="none",
       markerfacecolor=SURF if d == "X" else "#2a78d6")
ax.set_xlim(0.5, 18.5)
shade(ax)
ax.set_xticks([DX[d] for d in DX], [DLAB[d] for d in DX])
ax.set_xlabel("illness delay (steps)")
ax.set_ylabel("K0 − K4 in Δlog(η·H)")
ax.set_title("(a) one-shot effect (K0 − K4) by delay", fontsize=9, color=INK)
ax = axs[1]
zero(ax)
arms = (("live", "evolvable K\n(reference)"), ("livesplit", "baseline rate\nsplit off"), ("live_mm", "matched\nmutation sd"))
for i, (a, lab) in enumerate(arms):
    eb(ax, i, N[f"E.dlog_eta[{a}]"], color=("#2a78d6", "#eb6834", "#1baf7a")[i], marker="o", linestyle="none")
ax.set_xticks(range(3), [l for _, l in arms], fontsize=8)
ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Δlog η (evolvable K)")
ax.set_title("(b) η's fall and two controls (60 seeds)", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_gap_and_eta.png"), dpi=200)
# Figure 4: the K0 - K4 gap under the two red-team controls (section F)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
zero(ax)
SET = (("original", "#2a78d6", "o", lambda d: N.get(f"A.gap_K0-K4[{d}]")),
       ("C1: one-shot step costed", "#eb6834", "s", lambda d: N.get(f"F.C1a.gap_K0-K4ckn[{d}]")),
       ("C2: toxin cost paid at the bite", "#1baf7a", "^", lambda d: N.get(f"F.C2b.gap_K0-K4[{d}]")))
for j, (lab, col, mk, get) in enumerate(SET):
    for i, d in enumerate(("S", "M", "L")):
        v = get(d)
        if v is None:
            continue
        hollow = (j == 2 and d == "L")  # n = 16 surviving seeds
        eb(ax, i + (j - 1) * 0.22, v, color=col, marker=mk, linestyle="none", label=lab if i == 0 else None,
           markerfacecolor=SURF if hollow else col)
ax.set_xticks(range(3), ["1-3", "5-10", "12-20"])
ax.set_xlabel("illness delay (steps)")
ax.set_ylabel("K0 − K4 in Δlog(η·H)")
ax.set_title("(a) one-shot effect under the controls", fontsize=9, color=INK)
ax.set_ylim(-0.75, 1.2)
ax.legend(frameon=False, fontsize=7, loc="upper center")
ax.annotate("16 of 60 seeds\n(rest < 50 agents)", (2 + 0.22, N["F.C2b.gap_K0-K4[L]"][0]), xytext=(1.5, -0.62),
            fontsize=7, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
ax = axs[1]
ax.grid(axis="y", color=GRID, lw=0.6, zorder=-1)
for j, (lab, col, mk, key) in enumerate((("original (cost at onset)", "#2a78d6", "o", "F.orig.steps_per_gen_K0"),
                                        ("C2 (cost at the bite)", "#1baf7a", "^", "F.C2.steps_per_gen_K0_reached46"))):
    for i, d in enumerate(("S", "M", "L")):
        eb(ax, i + (j - 0.5) * 0.2, N[f"{key}[{d}]"], color=col, marker=mk, linestyle="none", label=lab if i == 0 else None)
ax.set_ylim(0, 170)
ax.set_xticks(range(3), ["1-3", "5-10", "12-20"])
ax.set_xlabel("illness delay (steps)")
ax.set_ylabel("steps per generation (K = 0)")
ax.set_title("(b) generation time by delay", fontsize=9, color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig4_controls.png"), dpi=200)
print("figures written to", os.path.abspath(OUT))
