import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from al.data import CLASS_NAMES, MINORITY_CLASSES

RES = "results"
OUT = "report_figures"
os.makedirs(OUT, exist_ok=True)

MAIN = ["entropy", "bald", "badge", "cb_badge"]
NAME = {"random": "Random", "entropy": "Entropy", "bald": "BALD", "badge": "BADGE",
        "cb_badge": "CB-BADGE", "bald_t20": "BALD ($T{=}20$)",
        "cb_badge_v2": "CB-BADGE v2", "cb_badge_v3": "CB-BADGE v3"}
COLOR = {"random": "#7f7f7f", "entropy": "#e69f00", "bald": "#d55e00", "badge": "#0072b2",
         "cb_badge": "#009e73", "bald_t20": "#8c2d04", "cb_badge_v2": "#56b4e9",
         "cb_badge_v3": "#004d38"}
LS = {"random": ":", "entropy": "--", "bald": "-", "badge": "--", "cb_badge": "-",
      "bald_t20": "-.", "cb_badge_v2": "-.", "cb_badge_v3": "-"}
MK = {"random": "o", "entropy": "v", "bald": "s", "badge": "^", "cb_badge": "D",
      "bald_t20": "P", "cb_badge_v2": "X", "cb_badge_v3": "*"}
MAJORITY = [c for c in range(10) if c not in MINORITY_CLASSES]
ONE_COL, TWO_COL = 3.3, 7.0

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.3,
    "lines.markersize": 3.5, "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})

DATA = {}


def load_runs():
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(RES, "raw", "*.json"))):
        with open(path) as f:
            d = json.load(f)
        runs[d["method"]][d["seed"]] = d["history"]
    return runs


RUNS = load_runs()
SEEDS = sorted(RUNS["badge"])
X = np.array([r["n_labeled"] for r in RUNS["badge"][SEEDS[0]]])


def per_seed(method, fn):
    return np.array([[fn(r) for r in RUNS[method][s]] for s in SEEDS], dtype=float)


def acc(r):
    return 100 * r["accuracy"]


def f1(r):
    return 100 * r["macro_f1"]


def minority_recall(r):
    return 100 * np.mean([r["per_class_recall"][c] for c in MINORITY_CLASSES])


def minority_share(r):
    n = np.array(r["labeled_class_counts"])
    return 100 * n[MINORITY_CLASSES].sum() / n.sum()


def aulc(y):
    return (y[..., 1:] + y[..., :-1]).sum(-1) / 2 / (y.shape[-1] - 1)


def check_limits(fig, name):
    from matplotlib.collections import Collection
    from matplotlib.patches import Rectangle
    for ax in fig.axes:
        (x0, x1), (y0, y1) = sorted(ax.get_xlim()), sorted(ax.get_ylim())
        pts = []
        for ln in ax.lines:
            if ln.get_transform() == ax.transData:
                pts.append(np.asarray(ln.get_xydata(), float))
        for c in ax.collections:
            if isinstance(c, Collection):
                if len(c.get_offsets()) and c.get_offset_transform() == ax.transData:
                    pts.append(np.asarray(c.get_offsets(), float))
                for path in c.get_paths():
                    if c.get_transform() == ax.transData:
                        pts.append(path.vertices)
        for pa in ax.patches:
            if isinstance(pa, Rectangle) and pa.get_transform().contains_branch(ax.transData):
                x, y, w, h = pa.get_x(), pa.get_y(), pa.get_width(), pa.get_height()
                pts.append(np.array([[x, y], [x + w, y + h]]))
        if not pts:
            continue
        P = np.vstack([q for q in pts if q.size])
        P = P[np.isfinite(P).all(1)]
        tol = 1e-9 * max(1, abs(y1 - y0))
        bad = (P[:, 0] < x0 - 1e-9) | (P[:, 0] > x1 + 1e-9) | (P[:, 1] < y0 - tol) | (P[:, 1] > y1 + tol)
        if bad.any():
            raise ValueError(f"{name}: {bad.sum()} plotted points fall outside the axes "
                             f"limits x=[{x0:g},{x1:g}] y=[{y0:g},{y1:g}], e.g. {P[bad][:3]}")


def save(fig, name):
    fig.canvas.draw()
    check_limits(fig, name)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def curve(ax, method, fn, label=None):
    y = per_seed(method, fn)
    mu, sd = y.mean(0), y.std(0, ddof=1)
    ax.fill_between(X, mu - sd, mu + sd, color=COLOR[method], alpha=0.15, lw=0)
    ax.plot(X, mu, LS[method], color=COLOR[method], marker=MK[method],
            label=label or NAME[method])
    return mu, sd


def label_axis(ax):
    ax.set_xticks(X)
    ax.set_xticklabels([f"{v:,}" for v in X])
    ax.set_xlabel("Labeled training images")


def panel_tag(ax, tag):
    ax.set_title(tag, loc="left", fontweight="bold")


def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.5), sharey=True)
    out = {}
    for ax, fn, ylab, tag in [(axes[0], acc, "Test accuracy (%)", "(a) Test accuracy"),
                              (axes[1], f1, "Macro-F1 (%)", "(b) Macro-F1")]:
        for m in MAIN:
            mu, sd = curve(ax, m, fn)
            out.setdefault(tag, {})[m] = {"mean": mu.round(2).tolist(), "std": sd.round(2).tolist()}
        ax.set_ylabel(ylab)
        ax.yaxis.set_tick_params(labelleft=True)
        label_axis(ax)
        panel_tag(ax, tag)
    axes[0].set_ylim(40, 75)
    axes[0].set_yticks(range(40, 76, 5))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(MAIN), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    DATA["fig1_learning_curves"] = {"x_labels": X.tolist(), **out}
    save(fig, "fig1_learning_curves")


def fig_minority():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.5))
    out = {"(a) minority recall": {}, "(b) minority share of labeled set": {}}
    for m in MAIN:
        mu, sd = curve(axes[0], m, minority_recall)
        out["(a) minority recall"][m] = {"mean": mu.round(2).tolist(), "std": sd.round(2).tolist()}
        mu, sd = curve(axes[1], m, minority_share)
        out["(b) minority share of labeled set"][m] = {"mean": mu.round(2).tolist(),
                                                       "std": sd.round(2).tolist()}
    axes[0].set_ylabel("Mean recall, minority classes (%)")
    axes[0].set_ylim(25, 75)
    axes[0].set_yticks(range(25, 76, 5))
    panel_tag(axes[0], "(a) Recall on the five minority classes")
    axes[1].axhline(50, color="k", lw=0.7)
    axes[1].text(X[0], 50.8, "50% minority-group\nshare reference", fontsize=7, va="bottom")
    axes[1].set_ylabel("Minority share of labeled set (%)")
    axes[1].set_ylim(15, 60)
    axes[1].set_yticks(range(15, 61, 5))
    panel_tag(axes[1], "(b) Class balance of the labeled set")
    for ax in axes:
        label_axis(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(MAIN), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    DATA["fig2_minority"] = out
    save(fig, "fig2_minority")


def fig_per_class_recall():
    fig, ax = plt.subplots(figsize=(TWO_COL, 2.3))
    w = 0.8 / len(MAIN)
    out = {}
    for i, m in enumerate(MAIN):
        rec = 100 * np.array([RUNS[m][s][-1]["per_class_recall"] for s in SEEDS])
        mu, sd = rec.mean(0), rec.std(0, ddof=1)
        out[m] = {"mean": mu.round(2).tolist(), "std": sd.round(2).tolist()}
        ax.bar(np.arange(10) + (i - (len(MAIN) - 1) / 2) * w, mu, w * 0.92, yerr=sd,
               color=COLOR[m], label=NAME[m], error_kw={"lw": 0.6, "capsize": 1.2})
    ax.set_xticks(range(10))
    ax.set_xticklabels([n + ("*" if c in MINORITY_CLASSES else "")
                        for c, n in enumerate(CLASS_NAMES)])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test recall at 3,500 labels (%)")
    ax.grid(axis="x", visible=False)
    ax.set_yticks(range(0, 101, 20))
    ax.legend(ncol=len(MAIN), loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.text(1.0, -0.2, "* minority class in the initial labeled set", transform=ax.transAxes,
            ha="right", fontsize=7)
    DATA["fig3_per_class_recall"] = {"classes": CLASS_NAMES, **out}
    save(fig, "fig3_per_class_recall")


def fig_label_distribution():
    fig, axes = plt.subplots(1, len(MAIN), figsize=(TWO_COL, 2.4), sharey=True, sharex=True)
    init = np.array(RUNS["badge"][SEEDS[0]][0]["labeled_class_counts"])
    out = {"initial": init.tolist()}
    final_n = X[-1]
    for ax, m in zip(axes, MAIN):
        cnt = np.array([RUNS[m][s][-1]["labeled_class_counts"] for s in SEEDS]).mean(0)
        out[m] = cnt.round(1).tolist()
        y = np.arange(10)[::-1]
        cols = [COLOR[m] if c in MINORITY_CLASSES else "#e3e3e3" for c in range(10)]
        ax.barh(y, cnt, color=cols, height=0.75)
        ax.barh(y, init, color="none", edgecolor="k", lw=0.5, height=0.75, hatch="////")
        ax.axvline(final_n / 10, color="k", lw=0.7, ls="--")
        ax.set_title(NAME[m])
        ax.set_yticks(y)
        ax.set_yticklabels([n + ("*" if c in MINORITY_CLASSES else "")
                            for c, n in enumerate(CLASS_NAMES)])
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 520)
        ax.set_xticks([0, 250, 500])
    fig.supxlabel("Labeled images per class after 5 rounds (mean of 3 seeds)", fontsize=8, y=0.06)
    fig.tight_layout()
    fig.text(0.5, -0.03, "Hatched = initial labeled set (160 or 40); dashed line = balanced "
             "share (350); coloured bars = minority classes (*).", ha="center", fontsize=7)
    DATA["fig4_label_distribution"] = {"classes": CLASS_NAMES, **out}
    save(fig, "fig4_label_distribution")


def fig_selection_time():
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.9))
    order = ["cb_badge", "badge", "bald", "entropy"]
    out = {}
    rng = np.random.default_rng(0)
    for i, m in enumerate(order):
        t = np.array([r["selection_time"] for s in SEEDS for r in RUNS[m][s]
                      if "selection_time" in r])
        out[m] = {"median_s": round(float(np.median(t)), 4), "mean_s": round(float(t.mean()), 4),
                  "std_s": round(float(t.std(ddof=1)), 4), "n_rounds": int(t.size),
                  "all_s": t.round(4).tolist()}
        ax.barh(i, np.median(t), color=COLOR[m], height=0.6)
        ax.scatter(t, i + rng.uniform(-0.18, 0.18, t.size), s=5, color="k", lw=0, zorder=3)
    labels = []
    for m in order:
        mu = out[m]["median_s"]
        labels.append(f"{NAME[m]} ({'< 0.01' if mu < 0.01 else f'{mu:.1f}'} s)")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(labels)
    tmax = max(max(v["all_s"]) for v in out.values())
    ax.set_xlim(0, np.ceil(tmax / 5) * 5)
    ax.set_xlabel("Selection time per round (s), 5,000 candidates\n"
                  "bar = median; dots = all 15 rounds (5 rounds \u00d7 3 seeds)")
    ax.grid(axis="y", visible=False)
    DATA["fig5_selection_time"] = out
    save(fig, "fig5_selection_time")


PAIRS = [("bald", "entropy"), ("badge", "entropy"), ("cb_badge", "entropy"),
         ("badge", "bald"), ("cb_badge", "badge")]


def fig_paired():
    metrics = [("Final accuracy", lambda m: per_seed(m, acc)[:, -1]),
               ("Area under the accuracy curve", lambda m: aulc(per_seed(m, acc))),
               ("Final minority-class recall", lambda m: per_seed(m, minority_recall)[:, -1])]
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL, 2.1), sharey=True, sharex=True)
    out = {}
    ypos = np.arange(len(PAIRS))[::-1]
    for ax, (title, fn) in zip(axes, metrics):
        out[title] = {}
        for y, (a, b) in zip(ypos, PAIRS):
            d = fn(a) - fn(b)
            out[title][f"{a} - {b}"] = {"per_seed": d.round(2).tolist(),
                                        "mean": round(float(d.mean()), 2)}
            ax.plot([d.min(), d.max()], [y, y], color="#bdbdbd", lw=1.5, zorder=1)
            ax.scatter(d, [y] * len(d), s=10, facecolor="white", edgecolor="k", lw=0.6, zorder=2)
            ax.scatter([d.mean()], [y], marker="|", s=90, color=COLOR[a], lw=2, zorder=3)
        ax.axvline(0, color="k", lw=0.7)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Difference (percentage points)")
    lim = max(abs(v) for t in out.values() for p in t.values() for v in p["per_seed"]) * 1.12
    axes[0].set_xlim(-lim, lim)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([f"{NAME[a]} $-$ {NAME[b]}" for a, b in PAIRS])
    fig.text(0.5, -0.07, "Circles = the 3 seeds (paired: same initial set, candidates and "
             "initialisation); vertical tick = mean.", ha="center", fontsize=7)
    fig.tight_layout()
    DATA["fig6_paired_differences"] = out
    save(fig, "fig6_paired_differences")


def fig_bald_T():
    with open(os.path.join(RES, "bald_analysis.json")) as f:
        ba = json.load(f)
    rows = [r for r in ba["T_sensitivity"] if r["T"] > 1]
    T = np.array([r["T"] for r in rows])
    rho = np.array([r["spearman_vs_T100"] for r in rows])
    ov = 100 * np.array([r["top500_overlap_vs_T100"] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(ONE_COL, 1.75))
    axes[0].plot(T, rho, "-o", color=COLOR["bald"])
    axes[0].set_ylabel("Spearman $\\rho$")
    axes[0].set_ylim(0, 1)
    axes[1].plot(T, ov, "-s", color=COLOR["bald"])
    axes[1].set_ylabel("Top-500 overlap (%)")
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(T)
        ax.set_xticklabels(T)
        ax.minorticks_off()
        ax.axvline(10, color="k", lw=0.6, ls=":")
        ax.set_xlabel("MC dropout passes $T$")
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.93))
    fig.suptitle("Agreement of BALD scores with $T{=}100$ passes", fontsize=8, y=0.99)
    DATA["fig7_bald_T"] = {"T": T.tolist(), "spearman_vs_T100": rho.round(3).tolist(),
                           "top500_overlap_pct": ov.round(1).tolist(),
                           "note": "round-0 model, seed 0, 5,000 candidates; T=1 omitted "
                                   "because BALD is 0 for every image with one pass"}
    save(fig, "fig7_bald_T")


def fig_top500_classes():
    with open(os.path.join(RES, "bald_analysis.json")) as f:
        ba = json.load(f)
    h = ba["top500_true_class_hist"]
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.9))
    w = 0.38
    x = np.arange(10)
    ax.bar(x - w / 2, h["entropy"], w, color=COLOR["entropy"], label=NAME["entropy"])
    ax.bar(x + w / 2, h["bald"], w, color=COLOR["bald"], label=NAME["bald"])
    ax.axhline(50, color="k", lw=0.7, ls="--", label="Expected from the pool (50)")
    ax.set_xticks(x)
    ax.set_xticklabels([n + ("*" if c in MINORITY_CLASSES else "")
                        for c, n in enumerate(CLASS_NAMES)], rotation=40, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Images in top-500 batch")
    ax.set_ylim(0, 165)
    ax.set_yticks([0, 25, 50, 75, 100, 125])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=1)
    DATA["fig8_top500_true_classes"] = {"classes": CLASS_NAMES, **h,
                                        "overlap_entropy_bald": ba["top500_overlap_entropy_bald"],
                                        "note": "round-0 model, seed 0"}
    save(fig, "fig8_top500_true_classes")


def fig_cb_quota():
    m = "cb_badge"
    recs = [[r for r in RUNS[m][s] if "info" in r] for s in SEEDS]
    q = np.array([[sum(r["info"]["quotas"][c] for c in MINORITY_CLASSES) for r in rs] for rs in recs])
    t = np.array([[sum(r["acquired_true_hist"][c] for c in MINORITY_CLASSES) for r in rs]
                  for rs in recs])
    rounds = np.arange(1, q.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(ONE_COL, 1.9))
    w = 0.38
    ax.bar(rounds - w / 2, q.mean(0), w, yerr=q.std(0, ddof=1), color="#bdbdbd",
           label="Quota for minority classes", error_kw={"lw": 0.6, "capsize": 1.5})
    ax.bar(rounds + w / 2, t.mean(0), w, yerr=t.std(0, ddof=1), color=COLOR[m],
           label="Selected images truly minority", error_kw={"lw": 0.6, "capsize": 1.5})
    ax.axhline(250, color="k", lw=0.7, ls="--", label="50% reference (250 of 500)")
    ax.set_xticks(rounds)
    ax.set_xlabel("Acquisition round")
    ax.set_ylabel("Images (of 500)")
    ax.set_ylim(0, 740)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=1)
    DATA["fig9_cb_badge_quota"] = {"rounds": rounds.tolist(),
                                   "quota_mean": q.mean(0).round(1).tolist(),
                                   "quota_std": q.std(0, ddof=1).round(1).tolist(),
                                   "true_minority_mean": t.mean(0).round(1).tolist(),
                                   "true_minority_std": t.std(0, ddof=1).round(1).tolist(),
                                   "dashed_line": "250 = 50% reference (250 of 500); the pool "
                                                  "is nearly but not exactly balanced"}
    save(fig, "fig9_cb_badge_quota")


def fig_followup():
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 2.0))
    out = {}
    for ax, base_m, methods, fn, ylab, tag in [
            (axes[0], "badge", ["cb_badge", "cb_badge_v2", "cb_badge_v3"], minority_recall,
             "Minority recall $-$ BADGE (pp)", "(a) Class-balanced BADGE variants"),
            (axes[1], "entropy", ["bald", "bald_t20"], acc,
             "Accuracy $-$ Entropy (pp)", "(b) BALD with $T{=}10$ vs. $T{=}20$")]:
        base = per_seed(base_m, fn)
        out[tag] = {"baseline": base_m}
        for m in methods:
            d = per_seed(m, fn) - base
            mu, sd = d.mean(0), d.std(0, ddof=1)
            out[tag][m] = {"mean": mu.round(2).tolist(), "std": sd.round(2).tolist()}
            ax.fill_between(X, mu - sd, mu + sd, color=COLOR[m], alpha=0.12, lw=0)
            ax.plot(X, mu, LS[m], color=COLOR[m], marker=MK[m], label=NAME[m])
        ax.axhline(0, color="k", lw=0.7)
        ax.text(0.02, 0.03, f"0 = {NAME[base_m]}", transform=ax.transAxes, fontsize=7,
                va="bottom", ha="left")
        ax.set_ylabel(ylab)
        label_axis(ax)
        panel_tag(ax, tag)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=3,
                  handlelength=2.2, columnspacing=1.2)
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(np.floor(lo), np.ceil(hi))
    fig.tight_layout()
    DATA["fig10_followup"] = out
    save(fig, "fig10_followup")


def fig_bn_artifact():
    with open(os.path.join(RES, "bn_artifact_check.json")) as f:
        bn = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 1.85),
                             gridspec_kw={"width_ratios": [1, 1.4]})
    n = np.arange(1000, 3501, 500)
    left = n % 64
    axes[0].bar(range(len(n)), left, color=["#d55e00" if v < 8 else "#bdbdbd" for v in left],
                width=0.6)
    for i, v in enumerate(left):
        axes[0].text(i, v + 1, str(v), ha="center", fontsize=7)
    axes[0].set_xticks(range(len(n)))
    axes[0].set_xticklabels([f"{v:,}" for v in n])
    axes[0].set_xlabel("Labeled training images")
    axes[0].set_ylabel("Images in last mini-batch")
    axes[0].grid(axis="x", visible=False)
    panel_tag(axes[0], "(a) Leftover batch per epoch (batch size 64)")

    seeds = sorted(int(k[-1]) for k in bn if k.startswith("seed"))
    as_run = [bn[f"seed{s}"]["as_run"] for s in seeds]
    fixed = [bn[f"seed{s}"]["tiny_batch_dropped"] for s in seeds]
    xb = np.arange(len(seeds))
    wb = 0.34
    axes[1].bar(xb - wb / 2, as_run, wb, color="#bdbdbd", label="Trained as in the study")
    axes[1].bar(xb + wb / 2, fixed, wb, color="#d55e00", label="4-image last batch dropped")
    for i in range(len(seeds)):
        axes[1].text(xb[i] - wb / 2, as_run[i] + 1.5, f"{as_run[i]:.1f}", ha="center", fontsize=7)
        axes[1].text(xb[i] + wb / 2, fixed[i] + 1.5, f"{fixed[i]:.1f}", ha="center", fontsize=7)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([f"Labeled set {i + 1}\n(seed {s})" for i, s in enumerate(seeds)])
    axes[1].set_xlim(-0.6, len(seeds) - 0.4)
    axes[1].set_ylim(0, 100)
    axes[1].set_yticks(range(0, 101, 20))
    axes[1].set_ylabel("Test accuracy (%)")
    axes[1].grid(axis="x", visible=False)
    axes[1].legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    panel_tag(axes[1], "(b) Retrained at 2,500 labels without the 4-image batch")
    fig.tight_layout()
    DATA["fig11_bn_artifact"] = {"labeled": n.tolist(), "last_batch_size": left.tolist(),
                                 "seeds": seeds, "as_run_at_2500": as_run,
                                 "tiny_batch_dropped": fixed}
    save(fig, "fig11_bn_artifact")


if __name__ == "__main__":
    fig_learning_curves()
    fig_minority()
    fig_per_class_recall()
    fig_label_distribution()
    fig_selection_time()
    fig_paired()
    fig_bald_T()
    fig_top500_classes()
    fig_cb_quota()
    fig_followup()
    fig_bn_artifact()
    with open(os.path.join(OUT, "figure_data.json"), "w") as f:
        json.dump(DATA, f, indent=1)
    print("wrote figure_data.json")
