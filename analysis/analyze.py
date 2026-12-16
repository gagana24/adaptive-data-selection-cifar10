import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from al.data import CLASS_NAMES, MINORITY_CLASSES
from al.strategies import PRETTY

RES = "results"
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

ORDER = ["random", "entropy", "bald", "badge", "cb_badge"]
COLORS = {"random": "#8c8c8c", "entropy": "#e69f00", "bald": "#d55e00",
          "badge": "#0072b2", "cb_badge": "#009e73"}
STYLES = {"random": ":", "entropy": "--", "bald": "-", "badge": "--", "cb_badge": "-"}
MAJORITY = [c for c in range(10) if c not in MINORITY_CLASSES]

plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 200,"font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})


def load():
    runs = defaultdict(dict)
    for path in glob.glob(os.path.join(RES, "raw", "*.json")):
        with open(path) as f:
            d = json.load(f)
        runs[d["method"]][d["seed"]] = d["history"]
    return {m: runs[m] for m in ORDER if m in runs}


def stack(runs, method, fn):
    seeds = sorted(runs[method])
    return np.array([[fn(rec) for rec in runs[method][s]] for s in seeds])


def x_axis(runs, method):
    s = sorted(runs[method])[0]
    return np.array([rec["n_labeled"] for rec in runs[method][s]])


def minority_recall(rec):
    return float(np.mean([rec["per_class_recall"][c] for c in MINORITY_CLASSES]))


def majority_recall(rec):
    return float(np.mean([rec["per_class_recall"][c] for c in MAJORITY]))


def min_minority_frac(rec):
    counts = np.array(rec["labeled_class_counts"])
    return counts[MINORITY_CLASSES].sum() / counts.sum()


def curve_plot(runs, fn, ylabel, fname, title, methods=ORDER):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in methods:
        if m not in runs:
            continue
        y = 100 * stack(runs, m, fn)
        x = x_axis(runs, m)
        mu, sd = y.mean(0), y.std(0)
        ax.plot(x, mu, STYLES[m], color=COLORS[m], marker="o", ms=3.5, lw=2,
                label=f"{PRETTY[m]}  ({mu[-1]:.1f}% at {int(x[-1]):,})")
        ax.fill_between(x, mu - sd, mu + sd, color=COLORS[m], alpha=0.12)
    ax.set_xlabel("Number of labeled training images")
    ax.set_ylabel(f"{ylabel} (%)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def per_class_bar(runs, fname, rnd=-1):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    methods = [m for m in ORDER if m in runs]
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        vals = 100 * np.array([runs[m][s][rnd]["per_class_recall"] for s in sorted(runs[m])])
        mu, sd = vals.mean(0), vals.std(0)
        ax.bar(np.arange(10) + (i - len(methods) / 2 + 0.5) * w, mu, w,
               yerr=sd, color=COLORS[m], label=PRETTY[m], capsize=1.5,
               error_kw={"lw": 0.7})
    labels = [n + ("*" if c in MINORITY_CLASSES else "") for c, n in enumerate(CLASS_NAMES)]
    ax.set_xticks(range(10))
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Test recall (%)")
    ax.set_title("Per-class recall at 3,500 labels (* = minority in initial set)")
    ax.set_ylim(30, 95)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def class_distribution_plot(runs, fname):
    methods = [m for m in ORDER if m in runs]
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, methods):
        init = np.mean([runs[m][s][0]["labeled_class_counts"] for s in runs[m]], 0)
        final = np.mean([runs[m][s][-1]["labeled_class_counts"] for s in runs[m]], 0)
        cols = ["#cc6677" if c in MINORITY_CLASSES else "#4477aa" for c in range(10)]
        ax.bar(range(10), final, color=cols, alpha=0.85)
        ax.bar(range(10), init, color="k", alpha=0.25, label="initial L0")
        ax.axhline(final.sum() / 10, color="k", lw=0.8, ls="--")
        ax.set_title(PRETTY[m], fontsize=9)
        ax.set_xticks(range(10))
        ax.set_xticklabels([n[:4] for n in CLASS_NAMES], rotation=90, fontsize=7)
        ax.grid(False)
    axes[0].set_ylabel("# labeled images (final)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Final labeled-set composition (red = minority classes, dashed = perfectly balanced)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def selection_time_plot(runs, fname):
    methods = [m for m in ORDER if m in runs]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    mus, sds = [], []
    for m in methods:
        t = [rec["selection_time"] for s in runs[m] for rec in runs[m][s] if "selection_time" in rec]
        mus.append(np.mean(t))
        sds.append(np.std(t))
    ax.bar(range(len(methods)), mus, yerr=sds, color=[COLORS[m] for m in methods], capsize=3)
    for i, v in enumerate(mus):
        ax.text(i, v * 1.6 + 0.002, "≈0 s" if v < 0.01 else f"{v:.1f} s", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([PRETTY[m] for m in methods], rotation=15, fontsize=8)
    ax.set_ylabel("Selection time per round (s, log)")
    ax.set_title("Acquisition cost per round (5,000 candidates)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def cb_prediction_plot(runs, fname):
    if "cb_badge" not in runs:
        return
    m = "cb_badge"
    pred = stack(runs, m, lambda r: sum(r["info"]["pred_hist"][c] for c in MINORITY_CLASSES)
                 if "info" in r else np.nan)[:, :-1]
    true = stack(runs, m, lambda r: sum(r["acquired_true_hist"][c] for c in MINORITY_CLASSES)
                 if "acquired_true_hist" in r else np.nan)[:, :-1]
    quota = stack(runs, m, lambda r: sum(r["info"]["quotas"][c] for c in MINORITY_CLASSES)
                  if "info" in r else np.nan)[:, :-1]
    rounds = np.arange(1, pred.shape[1] + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    w = 0.27
    ax.bar(rounds - w, quota.mean(0), w, color="#bbbbbb", label="minority quota (from deficits)")
    ax.bar(rounds, pred.mean(0), w, color="#009e73", label="selected, predicted minority")
    ax.bar(rounds + w, true.mean(0), w, color="#cc6677", label="selected, truly minority")
    ax.set_xlabel("Acquisition round")
    ax.set_ylabel("# of the 500 selected images")
    ax.set_title("CB-BADGE: intended vs. actual minority acquisitions")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def acquired_minority_plot(runs, fname):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for m in ORDER:
        if m not in runs:
            continue
        y = stack(runs, m, lambda r: sum(r["acquired_true_hist"][c] for c in MINORITY_CLASSES) / 500
                  if "acquired_true_hist" in r else np.nan)[:, :-1]
        rounds = np.arange(1, y.shape[1] + 1)
        ax.plot(rounds, y.mean(0), STYLES[m], marker="o", color=COLORS[m], lw=2, label=PRETTY[m])
    ax.axhline(0.5, color="k", lw=0.7)
    ax.set_xlabel("Acquisition round")
    ax.set_ylabel("Share of batch from minority classes")
    ax.set_title("Who gets selected? (0.5 = pool proportion)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def aulc(y):
    y = np.asarray(y)
    return (y[..., 1:] + y[..., :-1]).sum(-1) / 2 / (y.shape[-1] - 1)


def summary(runs):
    rows = {}
    for m in runs:
        acc = stack(runs, m, lambda r: r["accuracy"])
        f1 = stack(runs, m, lambda r: r["macro_f1"])
        mino = stack(runs, m, minority_recall)
        sel = [rec["selection_time"] for s in runs[m] for rec in runs[m][s] if "selection_time" in rec]
        rows[m] = {
            "n_seeds": acc.shape[0],
            "final_acc": (acc[:, -1].mean(), acc[:, -1].std()),
            "final_f1": (f1[:, -1].mean(), f1[:, -1].std()),
            "aulc_acc": (aulc(acc).mean(), aulc(acc).std()),
            "aulc_f1": (aulc(f1).mean(), aulc(f1).std()),
            "final_minority_recall": (mino[:, -1].mean(), mino[:, -1].std()),
            "final_majority_recall": (stack(runs, m, majority_recall)[:, -1].mean(),
                                      stack(runs, m, majority_recall)[:, -1].std()),
            "final_minority_share": stack(runs, m, min_minority_frac)[:, -1].mean(),
            "sel_time": (np.mean(sel), np.std(sel)),
            "acc_curve": acc.mean(0).tolist(),
            "f1_curve": f1.mean(0).tolist(),
            "per_seed_final_acc": acc[:, -1].tolist(),
            "per_seed_final_f1": f1[:, -1].tolist(),
            "per_seed_aulc_acc": aulc(acc).tolist(),
        }

    def pm(t, pct=True):
        return f"{100*t[0]:.2f} ± {100*t[1]:.2f}" if pct else f"{t[0]:.2f} ± {t[1]:.2f}"

    lines = ["# Results summary", "",
             "Mean ± std over seeds. Accuracy/F1/recall in %. AULC = mean metric over the 6 "
             "evaluation points (1,000 → 3,500 labels).", "",
             "| Method | Final acc | Final macro-F1 | AULC acc | AULC macro-F1 | "
             "Minority recall | Majority recall | Minority share of L | Sel. time (s) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in rows:
        r = rows[m]
        lines.append(f"| {PRETTY[m]} | {pm(r['final_acc'])} | {pm(r['final_f1'])} | "
                     f"{pm(r['aulc_acc'])} | {pm(r['aulc_f1'])} | {pm(r['final_minority_recall'])} | "
                     f"{pm(r['final_majority_recall'])} | {100*r['final_minority_share']:.1f}% | "
                     f"{pm(r['sel_time'], False)} |")

    lines += ["", "## Accuracy (%) at each labeling budget", ""]
    xs = x_axis(runs, next(iter(runs)))
    lines.append("| Method | " + " | ".join(str(x) for x in xs) + " |")
    lines.append("|---|" + "---|" * len(xs))
    for m in rows:
        lines.append(f"| {PRETTY[m]} | " + " | ".join(f"{100*v:.2f}" for v in rows[m]["acc_curve"]) + " |")
    lines += ["", "## Macro-F1 (%) at each labeling budget", ""]
    lines.append("| Method | " + " | ".join(str(x) for x in xs) + " |")
    lines.append("|---|" + "---|" * len(xs))
    for m in rows:
        lines.append(f"| {PRETTY[m]} | " + " | ".join(f"{100*v:.2f}" for v in rows[m]["f1_curve"]) + " |")

    lines += ["", "## Paired comparisons (difference per seed, percentage points)", ""]
    pairs = [("bald", "entropy"), ("bald", "random"), ("cb_badge", "badge"),
             ("cb_badge", "random"), ("badge", "random"), ("cb_badge", "bald")]
    lines.append("| A − B | Δ final acc per seed | mean | Δ AULC acc per seed | mean | Δ final minority recall | mean |")
    lines.append("|---|---|---|---|---|---|---|")
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        seeds = sorted(set(runs[a]) & set(runs[b]))
        if not seeds:
            continue
        da = [100 * (runs[a][s][-1]["accuracy"] - runs[b][s][-1]["accuracy"]) for s in seeds]
        acc_a = {s: [r["accuracy"] for r in runs[a][s]] for s in seeds}
        acc_b = {s: [r["accuracy"] for r in runs[b][s]] for s in seeds}
        dl = [100 * (aulc(np.array(acc_a[s])) - aulc(np.array(acc_b[s]))) for s in seeds]
        dm = [100 * (minority_recall(runs[a][s][-1]) - minority_recall(runs[b][s][-1])) for s in seeds]
        f = lambda v: ", ".join(f"{x:+.2f}" for x in v)
        lines.append(f"| {PRETTY[a]} − {PRETTY[b]} | {f(da)} | {np.mean(da):+.2f} | "
                     f"{f(dl)} | {np.mean(dl):+.2f} | {f(dm)} | {np.mean(dm):+.2f} |")

    with open(os.path.join(RES, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    print("\n".join(lines))


def main():
    runs = load()
    if not runs:
        print("no results yet")
        return
    print({m: sorted(runs[m]) for m in runs})
    curve_plot(runs, lambda r: r["accuracy"], "Test accuracy",
               "learning_curve_accuracy.png", "Learning curves: test accuracy")
    curve_plot(runs, lambda r: r["macro_f1"], "Test macro-F1",
               "learning_curve_macro_f1.png", "Learning curves: macro-F1")
    curve_plot(runs, minority_recall, "Mean recall of minority classes",
               "learning_curve_minority_recall.png",
               "Minority-class recall (auto, cat, dog, horse, truck)")
    curve_plot(runs, lambda r: r["accuracy"], "Test accuracy", "bald_vs_entropy.png",
               "BALD vs. its uncertainty baseline", methods=["random", "entropy", "bald"])
    curve_plot(runs, minority_recall, "Mean recall of minority classes", "cb_vs_badge_minority.png",
               "CB-BADGE vs. BADGE: minority recall", methods=["random", "badge", "cb_badge"])
    curve_plot(runs, min_minority_frac, "Minority share of labeled set",
               "labeled_minority_share.png", "Does the labeled set become balanced? (50% = balanced)")
    per_class_bar(runs, "per_class_recall_final.png")
    class_distribution_plot(runs, "labeled_class_distribution.png")
    selection_time_plot(runs, "selection_time.png")
    cb_prediction_plot(runs, "cb_badge_quota_vs_actual.png")
    acquired_minority_plot(runs, "acquired_minority_share.png")
    summary(runs)
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
