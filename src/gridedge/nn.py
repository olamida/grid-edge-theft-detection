"""Tiny detectors trained in NumPy (logistic regression = 8-1, MLP = 8-8-1) and int post-training quantisation with
integer-only inference (symmetric per-tensor weights, int activations, int32 accumulators, int32 multiplier + shift requantisation;
same scheme as Jacob et al. 2018 in spirit, re-implemented here)."""
from __future__ import annotations
import numpy as np

CLIP = 6.0       # standardised features are clipped to +-CLIP before quantisation


def standardise_fit(X):
    return X.mean(0), X.std(0) + 1e-9


def prep(X, mu, sd):
    return np.clip((X - mu) / sd, -CLIP, CLIP)


def init(sizes, rng):
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(sizes[:-1], sizes[1:])]


def forward(params, X):
    h = X
    for i, (W, b) in enumerate(params):
        h = h @ W + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)
    return h[:, 0]


def train(X, y, sizes, seed, epochs=500, lr=0.02, wd=1e-3):
    """Full-batch Adam on class-balanced binary cross-entropy. Returns list of (W, b)."""
    rng = np.random.default_rng(seed)
    params = init(sizes, rng)
    y = y.astype(float); n1 = max(y.sum(), 1); n0 = max(len(y) - y.sum(), 1)
    w = np.where(y > 0, len(y) / (2 * n1), len(y) / (2 * n0)) / len(y)
    m = [[np.zeros_like(p) for p in l] for l in params]; v = [[np.zeros_like(p) for p in l] for l in params]
    for t in range(1, epochs + 1):
        hs, h = [X], X
        for i, (W, b) in enumerate(params):
            h = h @ W + b
            if i < len(params) - 1:
                h = np.maximum(h, 0)
            hs.append(h)
        g = ((1 / (1 + np.exp(-h[:, 0])) - y) * w)[:, None]
        for i in range(len(params) - 1, -1, -1):
            gW = hs[i].T @ g + wd * params[i][0]; gb = g.sum(0)
            if i > 0:
                g = (g @ params[i][0].T) * (hs[i] > 0)
            for k, grad in enumerate((gW, gb)):
                m[i][k] = 0.9 * m[i][k] + 0.1 * grad
                v[i][k] = 0.999 * v[i][k] + 0.001 * grad ** 2
                params[i][k][...] -= lr * (m[i][k] / (1 - 0.9 ** t)) / (np.sqrt(v[i][k] / (1 - 0.999 ** t)) + 1e-8)
    return params


# ------------------------------------------------------------- integer-only inference
def quantise_model(params, Xcal, w_bits=8, act_bits=8):
    qa = 2 ** (act_bits - 1) - 1
    qw = 2 ** (w_bits - 1) - 1
    in_scale = CLIP / qa
    h = Xcal; a_scale = [in_scale]
    for i, (W, b) in enumerate(params[:-1]):
        h = np.maximum(h @ W + b, 0)
        a_scale.append(np.abs(h).max() / qa + 1e-12)
    layers = []
    for i, (W, b) in enumerate(params):
        sw = np.abs(W).max() / qw + 1e-12
        Wq = np.clip(np.round(W / sw), -qw, qw).astype(np.int8)
        bq = np.round(b / (a_scale[i] * sw)).astype(np.int64)
        if i < len(params) - 1:
            real = a_scale[i] * sw / a_scale[i + 1]
            shift = 0
            while real * (1 << shift) < 2 ** 30 and shift < 40:
                shift += 1
            layers.append(dict(W=Wq, b=bq, M0=min(int(round(real * (1 << shift))), 2 ** 31 - 1), shift=shift, relu=True))
        else:
            layers.append(dict(W=Wq, b=bq, M0=0, shift=0, relu=False))
    return dict(layers=layers, act_bits=act_bits, w_bits=w_bits, in_scale=in_scale)


def quantise_input(model, Xs):
    qa = 2 ** (model["act_bits"] - 1) - 1
    return np.clip(np.round(Xs / model["in_scale"]), -qa, qa).astype(np.int64)


def int_forward_batch(model, Xq):
    """Vectorised integer inference (int64 intermediates). Returns int logits (n,)."""
    a = Xq.astype(np.int64); qa = 2 ** (model["act_bits"] - 1) - 1
    for L in model["layers"]:
        acc = a @ L["W"].astype(np.int64) + L["b"]
        if L["relu"]:
            acc = np.maximum(acc, 0)
            a = np.minimum((acc * L["M0"] + (1 << (L["shift"] - 1))) >> L["shift"], qa)
        else:
            a = acc
    return a[:, 0]


def int_forward_ref(model, xq):
    """Reference scalar implementation with Python integers only (loops, no numpy arithmetic); mirrors c/detector.c."""
    qa = 2 ** (model["act_bits"] - 1) - 1
    a = [int(v) for v in xq]
    for L in model["layers"]:
        W = L["W"].tolist(); b = L["b"].tolist(); n_in, n_out = len(W), len(W[0])
        out = []
        for j in range(n_out):
            acc = int(b[j])
            for i in range(n_in):
                acc += int(W[i][j]) * a[i]
            if L["relu"]:
                acc = max(acc, 0)
                acc = min((acc * L["M0"] + (1 << (L["shift"] - 1))) >> L["shift"], qa)
            out.append(acc)
        a = out
    return a[0]


def int_scores(model, Xs):
    return int_forward_batch(model, quantise_input(model, Xs)).astype(float)


def counts(model, params_n_in=8):
    """Counted (not measured) model sizes in bytes: int8 weights as stored by c/detector.c, int32 biases, int32 M0 + uint8 shift per hidden layer."""
    L = model["layers"]
    n_w = sum(l["W"].size for l in L); n_b = sum(l["b"].size for l in L); n_h = sum(1 for l in L if l["relu"])
    bits = model["w_bits"]
    return dict(n_weights=n_w, n_biases=n_b, macs=n_w,
                flash_bytes_int8_storage=n_w + 4 * n_b + 5 * n_h,
                flash_bytes_packed=int(np.ceil(n_w * bits / 8)) + 4 * n_b + 5 * n_h,
                ram_bytes=params_n_in + 2 * max(l["W"].shape[1] for l in L) + 4)
