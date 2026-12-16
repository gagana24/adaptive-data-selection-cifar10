import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from al.data import load_cifar10, make_initial_split, normalize, NUM_CLASSES
from al.model import SmallCNN
from al.train import augment, evaluate

RES = "results"
BATCH_SIZE = 64


def train(x_uint8, y, seed, min_batch, epochs=40, bs=BATCH_SIZE, lr=1e-3):
    torch.manual_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    n = len(y)
    steps = int(np.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 3, total_steps=epochs * steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for s in range(steps):
            idx = perm[s * bs:(s + 1) * bs]
            if len(idx) < min_batch:
                continue
            loss = F.cross_entropy(model(augment(normalize(x_uint8[idx]))), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


def main():
    torch.set_num_threads(8)
    x_train, y_train, x_test, y_test = load_cifar10("data")
    out = {"note": "Random, 2,500 labels, same labeled sets and init seeds; only the 4-image "
                   "last batch dropped. Produced by check_bn_artifact.py."}
    for seed in [0, 1]:
        with open(os.path.join(RES, "raw", f"random_seed{seed}.json")) as f:
            h = json.load(f)["history"]
        lab, _ = make_initial_split(y_train, seed)
        lab = np.concatenate([np.asarray(lab)] + [np.asarray(h[r]["acquired_idx"]) for r in range(3)])
        assert len(lab) == h[3]["n_labeled"] == 2500, len(lab)
        accs = {}
        for key, min_batch in [("as_run", 2), ("tiny_batch_dropped", 16)]:
            t0 = time.time()
            model = train(x_train[lab], y_train[lab], 1000 * seed + 3, min_batch)
            accs[key] = round(100 * evaluate(model, x_test, y_test)["accuracy"], 2)
            print(f"seed {seed} | {key:18s} | acc {accs[key]:.2f} | "
                  f"reported {100 * h[3]['accuracy']:.2f} | {time.time() - t0:.0f}s", flush=True)
        out[f"seed{seed}"] = accs
    out["leftover_batch_size"] = {str(n): n % BATCH_SIZE or BATCH_SIZE
                                  for n in range(1000, 3501, 500)}
    with open(os.path.join(RES, "bn_artifact_check.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
