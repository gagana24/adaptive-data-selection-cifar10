import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from al.data import (load_cifar10, make_initial_split, candidate_subset,
                     CLASS_NAMES, MINORITY_CLASSES, NUM_CLASSES)
from al.model import SmallCNN
from al.strategies import bald_scores
from al.train import mc_dropout_probs

plt.rcParams.update({"savefig.dpi": 200, "axes.spines.top": False, "axes.spines.right": False})
FIG = os.path.join("results", "figures")
os.makedirs(FIG, exist_ok=True)


def rankdata(a):
    r = np.empty(len(a))
    r[np.argsort(a)] = np.arange(len(a))
    return r


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def topk_set(scores, k):
    return set(np.argsort(-scores)[:k].tolist())


def show_grid(x_uint8, idx, labels, title, fname, scores=None):
    n = len(idx)
    cols = min(n, 8)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.75 + 0.35))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for i, j in enumerate(idx):
        ax = np.atleast_1d(axes).ravel()[i]
        ax.imshow(x_uint8[j].permute(1, 2, 0).numpy())
        t = CLASS_NAMES[labels[i]]
        if scores is not None:
            t += f"\n{scores[i]:.2f}"
        ax.set_title(t, fontsize=10)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=500)
    args = ap.parse_args()
    torch.set_num_threads(8)

    x_tr, y_tr, x_te, y_te = load_cifar10("data")
    ck = torch.load(os.path.join("results", "cache", f"round0_seed{args.seed}.pt"),
                    weights_only=False)
    model = SmallCNN()
    model.load_state_dict(ck["state"])
    labeled, pool = make_initial_split(y_tr, args.seed)
    cand = np.setdiff1d(candidate_subset(pool, 5000, args.seed, 0), labeled)
    xc = x_tr[cand]
    yc = y_tr[cand].numpy()
    out = {}

    t0 = time.time()
    mc_ref = mc_dropout_probs(model, xc, T=100, seed=1)
    t_ref = time.time() - t0
    bald_ref, ent_ref, exp_ref = [v.numpy() for v in bald_scores(mc_ref)]

    Ts = [1, 2, 5, 10, 20, 50]
    mc50 = mc_dropout_probs(model, xc, T=50, seed=2)
    sens = []
    ref_top = topk_set(bald_ref, args.k)
    for T in Ts:
        t0 = time.time()
        _ = mc_dropout_probs(model, xc, T=T, seed=3)
        dt = time.time() - t0
        b, _, _ = bald_scores(mc50[:T])
        b = b.numpy()
        sens.append({"T": T, "spearman_vs_T100": spearman(b, bald_ref) if T > 1 else float("nan"),
                     "top500_overlap_vs_T100": len(topk_set(b, args.k) & ref_top) / args.k,
                     "seconds": dt})
    out["T_sensitivity"] = sens
    out["T100_seconds"] = t_ref

    fig, ax1 = plt.subplots(figsize=(5.5, 3.4))
    Tv = [s["T"] for s in sens[1:]]
    ax1.plot(Tv, [s["spearman_vs_T100"] for s in sens[1:]], "o-", color="#d55e00",
             label="Spearman ρ of BALD scores")
    ax1.plot(Tv, [s["top500_overlap_vs_T100"] for s in sens[1:]], "s--", color="#0072b2",
             label="top-500 overlap")
    ax1.axvline(10, color="k", lw=0.7, ls=":")
    ax1.set_xscale("log")
    ax1.set_xticks(Tv)
    ax1.set_xticklabels(Tv)
    ax1.set_xlabel("MC dropout passes T")
    ax1.set_ylabel("Agreement with T = 100")
    ax1.set_ylim(0, 1.25)
    ax2 = ax1.twinx()
    ax2.bar(Tv, [s["seconds"] for s in sens[1:]], width=[t * 0.25 for t in Tv],
            color="#999999", alpha=0.35, label="time (s)")
    ax2.set_ylabel("Scoring time for 5,000 images (s)")
    ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    ax1.set_title("How many stochastic passes does BALD need?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bald_T_sensitivity.png"))
    plt.close(fig)

    mc10 = mc50[:10]
    bald, ent, expent = [v.numpy() for v in bald_scores(mc10)]
    top_b = topk_set(bald, args.k)
    top_e = topk_set(ent, args.k)
    out["top500_overlap_entropy_bald"] = len(top_b & top_e) / args.k
    out["spearman_entropy_bald"] = spearman(bald, ent)

    fig, ax = plt.subplots(figsize=(5.2, 4))
    sc = ax.scatter(ent, bald, c=expent, s=4, cmap="viridis", alpha=0.6)
    thr_b = np.sort(bald)[-args.k]
    thr_e = np.sort(ent)[-args.k]
    ax.axhline(thr_b, color="#d55e00", lw=1, ls="--", label="BALD top-500 cut")
    ax.axvline(thr_e, color="#e69f00", lw=1, ls="--", label="Entropy top-500 cut")
    xs = np.linspace(0, np.log(10), 50)
    ax.plot(xs, xs, "k:", lw=0.8, label="BALD = entropy (bound)")
    plt.colorbar(sc, label="expected entropy E[H(p_t)] (aleatoric)")
    ax.set_xlabel("Predictive entropy H[E p]  (total uncertainty)")
    ax.set_ylabel("BALD (mutual information, epistemic)")
    ax.set_title(f"Round-0 candidates: top-500 overlap = {100*out['top500_overlap_entropy_bald']:.0f}%")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bald_vs_entropy_scatter.png"))
    plt.close(fig)

    pred = mc10.mean(0).argmax(1).numpy()
    hist = {}
    for name, s in [("entropy", ent), ("bald", bald)]:
        top = np.argsort(-s)[:args.k]
        hist[name] = np.bincount(yc[top], minlength=NUM_CLASSES).tolist()
        out[f"{name}_top_model_error_rate"] = float((pred[top] != yc[top]).mean())
        out[f"{name}_top_minority_share"] = float(np.isin(yc[top], MINORITY_CLASSES).mean())
        out[f"{name}_top_mean_expected_entropy"] = float(expent[top].mean())
    out["top500_true_class_hist"] = hist
    out["candidate_model_error_rate"] = float((pred != yc).mean())

    fig, ax = plt.subplots(figsize=(7, 3.2))
    w = 0.38
    ax.bar(np.arange(10) - w / 2, hist["entropy"], w, color="#e69f00", label="Entropy top-500")
    ax.bar(np.arange(10) + w / 2, hist["bald"], w, color="#d55e00", label="BALD top-500")
    ax.axhline(50, color="k", lw=0.7, ls="--")
    ax.set_xticks(range(10))
    ax.set_xticklabels([n + ("*" if c in MINORITY_CLASSES else "") for c, n in enumerate(CLASS_NAMES)],
                       rotation=20, fontsize=8)
    ax.set_ylabel("# selected (true class)")
    ax.set_title("Round-0 selections by true class (* = minority, dashed = uniform)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "bald_entropy_class_hist.png"))
    plt.close(fig)

    top_bald = np.argsort(-bald)[:8]
    show_grid(xc, top_bald, yc[top_bald], "Highest BALD (models disagree) -- true label, BALD score",
              "examples_top_bald.png", bald[top_bald])
    aleatoric = np.where((ent >= thr_e) & (bald < np.median(bald)))[0]
    aleatoric = aleatoric[np.argsort(-ent[aleatoric])][:8]
    if len(aleatoric):
        show_grid(xc, aleatoric, yc[aleatoric],
                  "High entropy but LOW BALD (every dropout sample is equally unsure) -- true label, entropy",
                  "examples_high_entropy_low_bald.png", ent[aleatoric])

    rng = np.random.RandomState(0)
    ex = [rng.choice(np.where(y_te.numpy() == c)[0]) for c in range(10)]
    fig, axes = plt.subplots(1, 10, figsize=(10, 1.4))
    for c, (ax, j) in enumerate(zip(axes, ex)):
        ax.imshow(x_te[j].permute(1, 2, 0).numpy())
        ax.set_title(CLASS_NAMES[c] + ("*" if c in MINORITY_CLASSES else ""), fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "cifar10_examples.png"))
    plt.close(fig)

    with open(os.path.join("results", "bald_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
