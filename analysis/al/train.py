import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import normalize, NUM_CLASSES
from .model import SmallCNN, set_mc_dropout


def augment(x):
    b = x.size(0)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    ox = torch.randint(0, 9, (b,))
    oy = torch.randint(0, 9, (b,))
    out = torch.empty_like(x)
    for i in range(b):
        out[i] = xp[i, :, oy[i]:oy[i] + 32, ox[i]:ox[i] + 32]
    flip = torch.rand(b) < 0.5
    out[flip] = out[flip].flip(3)
    return out


def train_model(x_uint8, y, epochs=40, batch_size=64, lr=1e-3,
                weight_decay=5e-4, seed=0, verbose=False):
    torch.manual_seed(seed)
    model = SmallCNN(num_classes=NUM_CLASSES)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = len(y)
    steps_per_epoch = max(1, int(np.ceil(n / batch_size)))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr * 3, total_steps=epochs * steps_per_epoch)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot, correct, loss_sum = 0, 0, 0.0
        for s in range(steps_per_epoch):
            idx = perm[s * batch_size:(s + 1) * batch_size]
            if len(idx) < 2:
                continue
            xb = augment(normalize(x_uint8[idx]))
            yb = y[idx]
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
            tot += len(idx)
        if verbose and (ep + 1) % 10 == 0:
            print(f"    epoch {ep+1:3d}  loss {loss_sum/tot:.3f}  "
                  f"train-acc {correct/tot:.3f}  ({time.time()-t0:.0f}s)")
    model.eval()
    return model


@torch.no_grad()
def predict_probs(model, x_uint8, batch_size=500):
    model.eval()
    out = []
    for i in range(0, len(x_uint8), batch_size):
        out.append(F.softmax(model(normalize(x_uint8[i:i + batch_size])), 1))
    return torch.cat(out)


@torch.no_grad()
def predict_probs_and_emb(model, x_uint8, batch_size=500):
    model.eval()
    ps, hs = [], []
    for i in range(0, len(x_uint8), batch_size):
        logits, h = model(normalize(x_uint8[i:i + batch_size]), return_emb=True)
        ps.append(F.softmax(logits, 1))
        hs.append(h)
    return torch.cat(ps), torch.cat(hs)


@torch.no_grad()
def mc_dropout_probs(model, x_uint8, T=10, batch_size=500, seed=0):
    set_mc_dropout(model)
    torch.manual_seed(seed)
    out = torch.empty(T, len(x_uint8), NUM_CLASSES)
    for i in range(0, len(x_uint8), batch_size):
        xb = normalize(x_uint8[i:i + batch_size])
        for t in range(T):
            out[t, i:i + len(xb)] = F.softmax(model(xb), 1)
    model.eval()
    return out


def confusion_matrix(y_true, y_pred, k=NUM_CLASSES):
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def compute_metrics(y_true, y_pred, k=NUM_CLASSES):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    support = cm.sum(1).astype(float)
    predicted = cm.sum(0).astype(float)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    return {
        "accuracy": float(tp.sum() / len(y_true)),
        "macro_f1": float(f1.mean()),
        "per_class_recall": recall.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def evaluate(model, x_test, y_test):
    probs = predict_probs(model, x_test)
    return compute_metrics(y_test.numpy(), probs.argmax(1).numpy())
