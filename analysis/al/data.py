import os
import pickle
import tarfile
import urllib.request

import numpy as np
import torch

CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
NUM_CLASSES = 10

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

MINORITY_CLASSES = [1, 3, 5, 7, 9]
INIT_PER_MAJORITY = 160
INIT_PER_MINORITY = 40


def download_cifar10(root):
    folder = os.path.join(root, "cifar-10-batches-py")
    if os.path.isdir(folder):
        return folder
    os.makedirs(root, exist_ok=True)
    archive = os.path.join(root, "cifar-10-python.tar.gz")
    if not os.path.exists(archive):
        print(f"Downloading CIFAR-10 from {CIFAR_URL} ...")
        urllib.request.urlretrieve(CIFAR_URL, archive)
    with tarfile.open(archive, "r:gz") as tar:
        members = [m for m in tar.getmembers()
                   if m.name.startswith("cifar-10-batches-py")
                   and ".." not in m.name and not os.path.isabs(m.name)]
        tar.extractall(root, members=members)
    return folder


def _load_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    x = np.asarray(d[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    y = np.asarray(d[b"labels"], dtype=np.int64)
    return x, y


def load_cifar10(root="data"):
    folder = download_cifar10(root)
    xs, ys = [], []
    for i in range(1, 6):
        x, y = _load_batch(os.path.join(folder, f"data_batch_{i}"))
        xs.append(x)
        ys.append(y)
    x_test, y_test = _load_batch(os.path.join(folder, "test_batch"))
    return (torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys)),
            torch.from_numpy(x_test), torch.from_numpy(y_test))


def make_synthetic(n_train=3000, n_test=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(NUM_CLASSES, 3, 1, 1, generator=g) * 200

    def gen(n):
        y = torch.randint(0, NUM_CLASSES, (n,), generator=g)
        x = base[y] + torch.randn(n, 3, 32, 32, generator=g) * 60
        return x.clamp(0, 255).to(torch.uint8), y

    x_tr, y_tr = gen(n_train)
    x_te, y_te = gen(n_test)
    return x_tr, y_tr, x_te, y_te


def normalize(x_uint8):
    return (x_uint8.float() / 255.0 - MEAN) / STD


def make_initial_split(y_train, seed, per_majority=INIT_PER_MAJORITY,
                       per_minority=INIT_PER_MINORITY, minority=MINORITY_CLASSES):
    rng = np.random.RandomState(seed)
    y = y_train.numpy()
    labeled = []
    for c in range(NUM_CLASSES):
        idx_c = np.where(y == c)[0]
        n = per_minority if c in minority else per_majority
        n = min(n, len(idx_c))
        labeled.append(rng.choice(idx_c, n, replace=False))
    labeled = np.concatenate(labeled)
    mask = np.ones(len(y), dtype=bool)
    mask[labeled] = False
    pool = np.where(mask)[0]
    return labeled, pool


def candidate_subset(pool_idx, n_candidates, seed, round_idx):
    rng = np.random.RandomState(10_000 * seed + round_idx)
    n = min(n_candidates, len(pool_idx))
    return rng.choice(pool_idx, n, replace=False)
