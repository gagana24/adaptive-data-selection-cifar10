import numpy as np
import torch

from .data import NUM_CLASSES
from .train import mc_dropout_probs, predict_probs_and_emb

EPS = 1e-12


def entropy(p, dim=-1):
    return -(p * torch.log(p + EPS)).sum(dim)


def bald_scores(mc_probs):
    mean_p = mc_probs.mean(0)
    total = entropy(mean_p)
    expected = entropy(mc_probs).mean(0)
    return total - expected, total, expected


def top_k(scores, cand_idx, k):
    order = torch.argsort(scores, descending=True)[:k].numpy()
    return cand_idx[order], order


def gradient_embeddings(probs, emb):
    n, c = probs.shape
    onehot = torch.zeros_like(probs)
    onehot[torch.arange(n), probs.argmax(1)] = 1.0
    g = (probs - onehot).unsqueeze(2) * emb.unsqueeze(1)
    return g.reshape(n, -1)


def kmeanspp_seeding(X, k, rng, init=None):
    n = X.shape[0]
    init = [] if init is None else [int(i) for i in init]
    n_free = n - len(init)
    if k <= 0:
        return np.array([], dtype=np.int64)
    if k >= n_free:
        return np.setdiff1d(np.arange(n), init)
    X = X.double()
    sq_norm = (X * X).sum(1)
    if init:
        C = X[init]
        d2 = (sq_norm[:, None] - 2 * X @ C.T + (C * C).sum(1)[None, :]).clamp_min(0).min(1).values
        d2[init] = 0.0
        p = (d2 / d2.sum()).numpy() if float(d2.sum()) > 0 else None
        first = int(rng.choice(n, p=p)) if p is not None else int(
            rng.choice(np.setdiff1d(np.arange(n), init)))
        chosen = list(init) + [first]
        new_d2 = (sq_norm - 2 * X @ X[first] + sq_norm[first]).clamp_min(0)
        d2 = torch.minimum(d2, new_d2)
        d2[chosen] = 0.0
        n_init = len(init)
    else:
        first = int(torch.argmax(sq_norm))
        chosen = [first]
        d2 = (sq_norm - 2 * X @ X[first] + sq_norm[first]).clamp_min(0)
        d2[first] = 0.0
        n_init = 0
    for _ in range(1, k):
        total = float(d2.sum())
        if total <= 0:
            remaining = np.setdiff1d(np.arange(n), chosen)
            nxt = int(rng.choice(remaining))
        else:
            p = (d2 / total).numpy()
            nxt = int(rng.choice(n, p=p))
        chosen.append(nxt)
        new_d2 = (sq_norm - 2 * X @ X[nxt] + sq_norm[nxt]).clamp_min(0)
        d2 = torch.minimum(d2, new_d2)
        d2[chosen] = 0.0
    return np.array(chosen[n_init:], dtype=np.int64)


def select_random(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    chosen = rng.choice(cand_idx, min(k, len(cand_idx)), replace=False)
    return chosen, {}


def select_entropy(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    mc = mc_dropout_probs(model, x_train[cand_idx], T=cfg["mc_passes"],
                          seed=int(rng.randint(1 << 30)))
    _, total, _ = bald_scores(mc)
    chosen, order = top_k(total, cand_idx, k)
    pred = mc.mean(0).argmax(1).numpy()
    return chosen, {"pred_hist": np.bincount(pred[order], minlength=NUM_CLASSES).tolist()}


def select_bald(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    mc = mc_dropout_probs(model, x_train[cand_idx], T=cfg["mc_passes"],
                          seed=int(rng.randint(1 << 30)))
    bald, total, expected = bald_scores(mc)
    chosen, order = top_k(bald, cand_idx, k)
    pred = mc.mean(0).argmax(1).numpy()
    return chosen, {
        "pred_hist": np.bincount(pred[order], minlength=NUM_CLASSES).tolist(),
        "mean_bald_selected": float(bald[order].mean()),
        "mean_bald_candidates": float(bald.mean()),
        "mean_entropy_selected": float(total[order].mean()),
    }


def select_badge(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    probs, emb = predict_probs_and_emb(model, x_train[cand_idx])
    g = gradient_embeddings(probs, emb)
    pos = kmeanspp_seeding(g, k, rng)
    pred = probs.argmax(1).numpy()
    return cand_idx[pos], {"pred_hist": np.bincount(pred[pos], minlength=NUM_CLASSES).tolist()}


def class_quotas(labeled_counts, k, available):
    n_c = np.asarray(labeled_counts, dtype=float)
    N = n_c.sum()
    deficit = np.maximum(0.0, N / NUM_CLASSES - n_c)
    quotas = np.zeros(NUM_CLASSES, dtype=int)
    if deficit.sum() <= 0:
        return quotas, k, deficit
    remaining = k
    spare = np.asarray(available, dtype=int).copy()
    active = deficit > 0
    while remaining > 0:
        w = np.where(active & (spare > 0), deficit, 0.0)
        if w.sum() <= 0:
            break
        raw = remaining * w / w.sum()
        alloc = np.floor(raw).astype(int)
        short = remaining - alloc.sum()
        if short > 0:
            order = np.argsort(-(raw - alloc))
            for c in order[:short]:
                alloc[c] += 1
        alloc = np.minimum(alloc, spare)
        if alloc.sum() == 0:
            break
        quotas += alloc
        spare -= alloc
        remaining -= alloc.sum()
    return quotas, remaining, deficit


def select_cb_badge(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    probs, emb = predict_probs_and_emb(model, x_train[cand_idx])
    g = gradient_embeddings(probs, emb)
    pred = probs.argmax(1).numpy()
    labeled_counts = np.bincount(y_train[labeled_idx].numpy(), minlength=NUM_CLASSES)
    available = np.bincount(pred, minlength=NUM_CLASSES)
    quotas, leftover, deficit = class_quotas(labeled_counts, k, available)

    chosen_pos = []
    for c in range(NUM_CLASSES):
        if quotas[c] == 0:
            continue
        group = np.where(pred == c)[0]
        sel = kmeanspp_seeding(g[group], int(quotas[c]), rng)
        chosen_pos.extend(group[sel].tolist())

    n_fill = k - len(chosen_pos)
    if n_fill > 0:
        rest = np.setdiff1d(np.arange(len(cand_idx)), chosen_pos)
        sel = kmeanspp_seeding(g[rest], n_fill, rng)
        chosen_pos.extend(rest[sel].tolist())
    chosen_pos = np.array(chosen_pos, dtype=np.int64)
    return cand_idx[chosen_pos], {
        "pred_hist": np.bincount(pred[chosen_pos], minlength=NUM_CLASSES).tolist(),
        "quotas": quotas.tolist(),
        "deficits": deficit.tolist(),
        "filled_by_badge": int(n_fill),
    }


def select_bald_t20(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    return select_bald(model, x_train, cand_idx, k, labeled_idx, y_train,
                       {**cfg, "mc_passes": 20}, rng)


def largest_remainder(values, total):
    values = np.asarray(values, dtype=float)
    if values.sum() <= 0 or total <= 0:
        return np.zeros(len(values), dtype=int)
    raw = total * values / values.sum()
    out = np.floor(raw).astype(int)
    short = int(total - out.sum())
    for c in np.argsort(-(raw - out))[:short]:
        out[c] += 1
    return out


def select_cb_badge_v2(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng,
                       difficulty=False, alpha=0.5):
    probs, emb = predict_probs_and_emb(model, x_train[cand_idx])
    g = gradient_embeddings(probs, emb)
    pred = probs.argmax(1).numpy()
    n_c = np.bincount(y_train[labeled_idx].numpy(), minlength=NUM_CLASSES).astype(float)
    N = n_c.sum()
    available = np.bincount(pred, minlength=NUM_CLASSES)

    if difficulty:
        norms = g.norm(dim=1).numpy()
        u = np.array([norms[pred == c].mean() if available[c] > 0 else np.nan
                      for c in range(NUM_CLASSES)])
        u = np.where(np.isnan(u), np.nanmax(u), u)
        w = (1 - alpha) / NUM_CLASSES + alpha * u / u.sum()
    else:
        w = np.full(NUM_CLASSES, 1.0 / NUM_CLASSES)
    target = (N + k) * w
    deficit = np.maximum(0.0, target - n_c)

    need = min(k, int(round(deficit.sum())))
    quotas = np.minimum(largest_remainder(deficit, need), available)

    chosen_pos = []
    for c in range(NUM_CLASSES):
        if quotas[c] > 0:
            group = np.where(pred == c)[0]
            sel = kmeanspp_seeding(g[group], int(quotas[c]), rng)
            chosen_pos.extend(group[sel].tolist())
    n_fill = k - len(chosen_pos)
    if n_fill > 0:
        sel = kmeanspp_seeding(g, n_fill, rng, init=chosen_pos)
        chosen_pos.extend(sel.tolist())
    chosen_pos = np.array(chosen_pos, dtype=np.int64)
    return cand_idx[chosen_pos], {
        "pred_hist": np.bincount(pred[chosen_pos], minlength=NUM_CLASSES).tolist(),
        "quotas": quotas.tolist(),
        "deficits": deficit.tolist(),
        "target_share": w.tolist(),
        "filled_by_badge": int(n_fill),
    }


def select_cb_badge_v3(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng):
    return select_cb_badge_v2(model, x_train, cand_idx, k, labeled_idx, y_train, cfg, rng,
                              difficulty=True)


STRATEGIES = {
    "random": select_random,
    "entropy": select_entropy,
    "bald": select_bald,
    "badge": select_badge,
    "cb_badge": select_cb_badge,
    "bald_t20": select_bald_t20,
    "cb_badge_v2": select_cb_badge_v2,
    "cb_badge_v3": select_cb_badge_v3,
}

PRETTY = {
    "random": "Random",
    "entropy": "Entropy (MC)",
    "bald": "BALD (MC dropout)",
    "badge": "BADGE",
    "cb_badge": "Class-Balanced BADGE",
    "bald_t20": "BALD, T=20",
    "cb_badge_v2": "CB-BADGE v2 (post-batch target)",
    "cb_badge_v3": "CB-BADGE v3 (+ difficulty weights)",
}
