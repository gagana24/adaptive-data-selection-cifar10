import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

from al.data import (load_cifar10, make_synthetic, make_initial_split,
                     candidate_subset, NUM_CLASSES)
from al.model import SmallCNN
from al.strategies import STRATEGIES
from al.train import train_model, evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="cifar10", choices=["cifar10", "synthetic"])
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--methods", nargs="+", default=list(STRATEGIES))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--budget", type=int, default=500)
    p.add_argument("--candidates", type=int, default=5000)
    p.add_argument("--mc-passes", type=int, default=10)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    return p.parse_args()


def train_and_eval(x_train, y_train, x_test, y_test, labeled, seed, r, args,
                   cache_path=None):
    if cache_path and os.path.exists(cache_path):
        ck = torch.load(cache_path, weights_only=False)
        model = SmallCNN(num_classes=NUM_CLASSES)
        model.load_state_dict(ck["state"])
        model.eval()
        return model, ck["metrics"], ck["train_time"]
    t0 = time.time()
    model = train_model(x_train[labeled], y_train[labeled], epochs=args.epochs,
                        batch_size=args.batch_size, lr=args.lr,
                        seed=1000 * seed + r)
    train_time = time.time() - t0
    metrics = evaluate(model, x_test, y_test)
    if cache_path:
        torch.save({"state": model.state_dict(), "metrics": metrics,
                    "train_time": train_time}, cache_path)
    return model, metrics, train_time


def run_one(method, seed, data, args):
    x_train, y_train, x_test, y_test = data
    strategy = STRATEGIES[method]
    cfg = {"mc_passes": args.mc_passes}
    rng = np.random.RandomState(seed + 12345)

    labeled, pool = make_initial_split(y_train, seed)
    history = []
    cache_dir = os.path.join(args.out, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    ckpt = os.path.join(cache_dir, f"partial_{method}_seed{seed}.pkl")
    start = 0
    if os.path.exists(ckpt):
        with open(ckpt, "rb") as f:
            st = pickle.load(f)
        labeled, history, start = st["labeled"], st["history"], st["next_round"]
        rng.set_state(st["rng"])
        print(f"[{method:8s} seed {seed}] resuming at round {start}", flush=True)

    for r in range(start, args.rounds + 1):
        cache = os.path.join(cache_dir, f"round0_seed{seed}.pt") if r == 0 else None
        model, metrics, train_time = train_and_eval(
            x_train, y_train, x_test, y_test, labeled, seed, r, args, cache)
        counts = np.bincount(y_train[labeled].numpy(), minlength=NUM_CLASSES)
        rec = {"round": r, "n_labeled": int(len(labeled)),
               "labeled_class_counts": counts.tolist(),
               "train_time": train_time, **metrics}
        print(f"[{method:8s} seed {seed}] round {r}  n={len(labeled):5d}  "
              f"acc={metrics['accuracy']:.4f}  macroF1={metrics['macro_f1']:.4f}  "
              f"(train {train_time:.0f}s)", flush=True)

        if r < args.rounds:
            cand = candidate_subset(pool, args.candidates, seed, r)
            cand = np.setdiff1d(cand, labeled)
            t0 = time.time()
            chosen, info = strategy(model, x_train, cand, args.budget,
                                    labeled, y_train, cfg, rng)
            sel_time = time.time() - t0
            assert len(set(chosen.tolist())) == len(chosen) == args.budget
            assert not np.isin(chosen, labeled).any()
            acq_hist = np.bincount(y_train[chosen].numpy(), minlength=NUM_CLASSES)
            rec.update({"selection_time": sel_time,
                        "acquired_true_hist": acq_hist.tolist(),
                        "acquired_idx": chosen.tolist(),
                        "info": info})
            print(f"      selected {len(chosen)} in {sel_time:.1f}s  "
                  f"true-class hist {acq_hist.tolist()}", flush=True)
            labeled = np.concatenate([labeled, chosen])
        history.append(rec)
        with open(ckpt, "wb") as f:
            pickle.dump({"labeled": labeled, "history": history,
                         "next_round": r + 1, "rng": rng.get_state()}, f)
    return history


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.data == "cifar10":
        data = load_cifar10(args.data_root)
    else:
        data = make_synthetic()
        args.candidates = min(args.candidates, 1500)
        args.budget = min(args.budget, 100)
    print(f"train {tuple(data[0].shape)}  test {tuple(data[2].shape)}  "
          f"threads {torch.get_num_threads()}")

    raw_dir = os.path.join(args.out, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    t_all = time.time()
    for seed in args.seeds:
        for method in args.methods:
            path = os.path.join(raw_dir, f"{method}_seed{seed}.json")
            if os.path.exists(path):
                print(f"skip {path} (exists)")
                continue
            t0 = time.time()
            hist = run_one(method, seed, data, args)
            with open(path, "w") as f:
                json.dump({"method": method, "seed": seed, "history": hist}, f)
            print(f"==> {method} seed {seed} done in {(time.time()-t0)/60:.1f} min "
                  f"(total {(time.time()-t_all)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
