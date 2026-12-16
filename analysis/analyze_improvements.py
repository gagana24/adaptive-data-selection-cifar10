import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from al.data import MINORITY_CLASSES
from al.strategies import PRETTY

RES, FIG = "results", os.path.join("results", "figures")
plt.rcParams.update({"savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
COL = {"random": "#8c8c8c", "entropy": "#e69f00", "bald": "#d55e00", "bald_t20": "#7a2e00",
       "badge": "#0072b2", "cb_badge": "#009e73", "cb_badge_v2": "#56b4e9", "cb_badge_v3": "#004d38"}
STY = {"bald_t20": "-", "cb_badge_v2": "-", "cb_badge_v3": "-", "bald": "--", "cb_badge": "--",
       "badge": ":", "random": ":", "entropy": ":"}


def load():
    runs = defaultdict(dict)
    for p in glob.glob(os.path.join(RES, "raw", "*.json")):
        d = json.load(open(p))
        runs[d["method"]][d["seed"]] = d["history"]
    return runs


runs = load()
mrec = lambda r: float(np.mean([r["per_class_recall"][c] for c in MINORITY_CLASSES]))
aulc = lambda y: (np.asarray(y)[1:] + np.asarray(y)[:-1]).sum() / 2 / (len(y) - 1)


def series(m, fn):
    return np.array([[fn(r) for r in runs[m][s]] for s in sorted(runs[m])])


def summary_row(m):
    acc, f1, mi = series(m, lambda r: r["accuracy"]), series(m, lambda r: r["macro_f1"]), series(m, mrec)
    au = np.array([aulc(a) for a in acc])
    t = [r["selection_time"] for s in runs[m] for r in runs[m][s] if "selection_time" in r]
    f = lambda v: f"{100*v.mean():.2f} ± {100*v.std():.2f}"
    return (f"| {PRETTY[m]} | {len(runs[m])} | {f(acc[:, -1])} | {f(f1[:, -1])} | {f(au)} | "
            f"{f(mi[:, -1])} | {np.mean(t):.1f} |")


def paired(a, b):
    seeds = sorted(set(runs[a]) & set(runs[b]))
    da = [100 * (runs[a][s][-1]["accuracy"] - runs[b][s][-1]["accuracy"]) for s in seeds]
    dl = [100 * (aulc([r["accuracy"] for r in runs[a][s]]) - aulc([r["accuracy"] for r in runs[b][s]]))
          for s in seeds]
    dm = [100 * (mrec(runs[a][s][-1]) - mrec(runs[b][s][-1])) for s in seeds]
    fmt = lambda v: ", ".join(f"{x:+.2f}" for x in v) + f" (mean {np.mean(v):+.2f}" + \
        (", consistent" if all(x > 0 for x in v) or all(x < 0 for x in v) else ", mixed") + ")"
    return f"| {PRETTY[a]} − {PRETTY[b]} | {fmt(da)} | {fmt(dl)} | {fmt(dm)} |"


order = [m for m in ["random", "entropy", "bald", "bald_t20", "badge", "cb_badge",
                     "cb_badge_v2", "cb_badge_v3"] if m in runs]
lines = ["# Improved variants vs. originals", "",
         "Same seeds (0, 1, 2), same initial sets, candidates and initialisations as the original "
         "runs, so all differences are paired. All variants tried are listed.", "",
         "| Method | seeds | Final acc | Final macro-F1 | AULC acc | Minority recall | Sel. time (s) |",
         "|---|---|---|---|---|---|---|"] + [summary_row(m) for m in order]
lines += ["", "## Paired differences (pp, per seed)", "",
          "| A − B | Δ final acc | Δ AULC | Δ minority recall |", "|---|---|---|---|"]
for a, b in [("bald_t20", "bald"), ("bald_t20", "entropy"), ("bald_t20", "random"),
             ("cb_badge_v2", "cb_badge"), ("cb_badge_v3", "cb_badge"), ("cb_badge_v2", "badge"),
             ("cb_badge_v3", "badge"), ("cb_badge_v2", "random"), ("cb_badge_v3", "random")]:
    if a in runs and b in runs:
        lines.append(paired(a, b))

lines += ["", "## Minority share of the labeled set (overshoot check, 0.5 = balanced)", "",
          "| Method | " + " | ".join(str(r["n_labeled"]) for r in runs["random"][0]) + " |",
          "|---|" + "---|" * len(runs["random"][0])]
for m in [x for x in ["badge", "cb_badge", "cb_badge_v2", "cb_badge_v3"] if x in runs]:
    sh = series(m, lambda r: sum(r["labeled_class_counts"][c] for c in MINORITY_CLASSES)
                / sum(r["labeled_class_counts"])).mean(0)
    lines.append(f"| {PRETTY[m]} | " + " | ".join(f"{v:.3f}" for v in sh) + " |")
open(os.path.join(RES, "improvements.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))


def curves(methods, fname, title, fn=lambda r: r["accuracy"], ylabel="Accuracy minus Random (pp)"):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    base = series("random", fn)
    x = [r["n_labeled"] for r in runs["random"][0]]
    ax.axhline(0, color="#6b6b6b", lw=1)
    for m in methods:
        if m not in runs:
            continue
        d = 100 * (series(m, fn) - base)
        ax.plot(x, d.mean(0), STY[m], marker="o", ms=4, lw=2, color=COL[m], label=PRETTY[m])
        ax.fill_between(x, d.mean(0) - d.std(0), d.mean(0) + d.std(0), color=COL[m], alpha=0.08, lw=0)
    ax.set_xticks(x)
    ax.set_xlabel("Number of labeled images")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


curves(["entropy", "bald", "bald_t20"], "improve_bald.png",
       "BALD with 10 vs. 20 MC passes (paired gain over Random)")
curves(["badge", "cb_badge", "cb_badge_v2", "cb_badge_v3"], "improve_cb_badge.png",
       "Class-balanced BADGE variants (paired gain over Random)")
curves(["badge", "cb_badge", "cb_badge_v2", "cb_badge_v3"], "improve_cb_badge_minority.png",
       "Class-balanced BADGE variants: minority recall (gain over Random)", fn=mrec,
       ylabel="Minority recall minus Random (pp)")
print("figures written")
