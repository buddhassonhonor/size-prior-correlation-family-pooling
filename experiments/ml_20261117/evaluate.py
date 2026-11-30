#!/usr/bin/env python3
"""Evaluate correlation-family classifiers under controlled and observed shifts."""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

REGULARIZATION_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
DEFAULT_TAU = 0.82
SEEDS = list(range(10))

METHODS = [
    "Pooled-L2",
    "Pooled-L1",
    "ElasticNet",
    "PCA-LogReg",
    "CRL-LogReg",
    "GroupRidge-Tolosi",
    "Naive-CFPP",
    "S-CFPP",
    "SW-CFPP",
]


BENCHMARK_GROUPS = {
    "Synthetic": (
        "Synth-Canonical-MVE", "Synth-MixedPolarity-Shift", "Synth-HighDim-BlockShift",
    ),
    "Engineered": ("COMPAS-ProxyReversal", "Car-ProxyReversal"),
    "Observed": (
        "COMPAS-YearHoldout", "COMPAS-AgeHoldout", "Car-SafetyHoldout", "Car-CostHoldout",
        "Wine-WhiteToRed", "Wine-RedToWhite",
    ),
}
BENCHMARK_NAMES = tuple(task for group in BENCHMARK_GROUPS.values() for task in group)
TASK_GROUP = {task: group for group, tasks in BENCHMARK_GROUPS.items() for task in tasks}


# ---------------------------------------------------------------------------
# 1. Mathematical Solvers (Exact L-BFGS-B & Proximal FISTA Logistic Regression)
# ---------------------------------------------------------------------------

def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -36.0, 36.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_l2_logreg(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    c_val: float = 1.0,
    penalty_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    n, d = x_fit.shape
    lam = 1.0 / max(float(c_val), 1e-8)
    if penalty_weights is None:
        omega = np.ones(d, dtype=float)
    else:
        omega = np.asarray(penalty_weights, dtype=float)

    y_float = y_fit.astype(float)

    def objective(wb: np.ndarray) -> tuple[float, np.ndarray]:
        w = wb[:-1]
        b = wb[-1]
        z = x_fit @ w + b
        loss = float(np.sum(np.logaddexp(0.0, z) - y_float * z) + 0.5 * lam * np.sum(omega * w * w))
        prob = sigmoid(z)
        diff = prob - y_float
        grad_w = x_fit.T @ diff + lam * omega * w
        grad_b = float(np.sum(diff))
        grad = np.empty(d + 1, dtype=float)
        grad[:-1] = grad_w
        grad[-1] = grad_b
        return loss, grad

    res = minimize(
        objective,
        np.zeros(d + 1, dtype=float),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-9, "gtol": 1e-7},
    )
    return res.x[:-1].copy(), float(res.x[-1])


def fit_elastic_l1_logreg(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    c_val: float = 1.0,
    l1_ratio: float = 1.0,
    max_iter: int = 350,
) -> tuple[np.ndarray, float]:
    n, d = x_fit.shape
    lam = 1.0 / max(float(c_val), 1e-8)
    lam_l1 = lam * l1_ratio
    lam_l2 = lam * (1.0 - l1_ratio)
    y_float = y_fit.astype(float)

    s_max = float(np.linalg.norm(x_fit, ord="fro"))
    lip = 0.25 * (s_max * s_max) + lam_l2 + 1.0
    step = 1.0 / lip

    w = np.zeros(d, dtype=float)
    b = 0.0
    w_yk = w.copy()
    b_yk = 0.0
    t_k = 1.0

    for _ in range(max_iter):
        z = x_fit @ w_yk + b_yk
        diff = sigmoid(z) - y_float
        grad_w = x_fit.T @ diff + lam_l2 * w_yk
        grad_b = float(np.sum(diff))

        w_unp = w_yk - step * grad_w
        thresh = step * lam_l1
        w_next = np.sign(w_unp) * np.maximum(np.abs(w_unp) - thresh, 0.0)
        b_next = b_yk - step * grad_b

        if np.max(np.abs(w_next - w)) < 1e-6 and abs(b_next - b) < 1e-6:
            w, b = w_next, b_next
            break

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
        momentum = (t_k - 1.0) / t_next
        w_yk = w_next + momentum * (w_next - w)
        b_yk = b_next + momentum * (b_next - b)
        w, b = w_next, b_next
        t_k = t_next

    return w, float(b)


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_bin = np.asarray(y_true, dtype=int)
    pos = y_bin == 1
    neg = y_bin == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    sorted_scores = scores[order]
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_scores[j + 1] - sorted_scores[i]) <= 1e-12:
            j += 1
        if j > i:
            avg_rank = 0.5 * (i + 1 + j + 1)
            ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[pos]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def standardize_fit_transform(
    x_fit: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    mu = np.mean(x_fit, axis=0)
    sd = np.std(x_fit, axis=0)
    sd = np.where(sd < 1e-10, 1.0, sd)
    out = [(x_fit - mu) / sd]
    for arr in others:
        out.append((arr - mu) / sd)
    return tuple(out)


# ---------------------------------------------------------------------------
# 2. Correlation-Family Discovery & Prototype Pooling Operators
# ---------------------------------------------------------------------------

def SafeCorrcoef(x_scaled: np.ndarray) -> np.ndarray:
    n, d = x_scaled.shape
    if d == 1:
        return np.ones((1, 1), dtype=float)
    corr = (x_scaled.T @ x_scaled) / max(float(n), 1.0)
    diag = np.sqrt(np.maximum(np.diag(corr), 1e-12))
    corr = corr / np.outer(diag, diag)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return np.clip(corr, -1.0, 1.0)


def detect_single_linkage_components(
    x_fit_scaled: np.ndarray, tau: float = DEFAULT_TAU
) -> tuple[list[list[int]], np.ndarray]:
    """Exact single-linkage connected components from eng104 MVE harness."""
    d = x_fit_scaled.shape[1]
    corr = SafeCorrcoef(x_fit_scaled)
    adjacency = {i: {i} for i in range(d)}
    for left in range(d):
        for right in range(left + 1, d):
            if abs(float(corr[left, right])) >= tau:
                adjacency[left].add(right)
                adjacency[right].add(left)

    components: list[list[int]] = []
    seen: set[int] = set()
    for idx in range(d):
        if idx in seen:
            continue
        stack = [idx]
        seen.add(idx)
        comp: list[int] = []
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for nb in adjacency[curr]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))
    components.sort(key=lambda c: (c[0], len(c)))
    return components, corr


def detect_complete_linkage_families(
    x_fit_scaled: np.ndarray, tau: float = DEFAULT_TAU
) -> tuple[list[list[int]], np.ndarray]:
    """
    Complete-linkage agglomerative clustering on distance D_{jl} = 1 - |R_{jl}|
    at cutoff 1 - tau. Guarantees every pair in family G_k satisfies |R_{jl}| >= tau.
    """
    d = x_fit_scaled.shape[1]
    corr = SafeCorrcoef(x_fit_scaled)
    if d <= 1:
        return [[0]], corr
    dist_mat = np.clip(1.0 - np.abs(corr), 0.0, 1.0)
    np.fill_diagonal(dist_mat, 0.0)
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method="complete")
    labels = fcluster(Z, t=max(1.0 - tau, 1e-6), criterion="distance")
    fam_dict: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        fam_dict.setdefault(int(lbl), []).append(idx)
    components = [sorted(v) for v in fam_dict.values()]
    components.sort(key=lambda c: (c[0], len(c)))
    return components, corr


def fit_spectral_prototypes(
    x_fit_scaled: np.ndarray,
    components: list[list[int]],
    corr: np.ndarray,
) -> list[dict[str, Any]]:
    """
    Computes the Sign-Aligned Spectral Prototype projection operator for each
    discovered correlation family G_k:
        p_k = (1 / sqrt(lambda_max(R_{G_k}))) * X_{G_k} u_{k,1}
    """
    specs: list[dict[str, Any]] = []
    for comp in components:
        m_k = len(comp)
        if m_k == 1:
            specs.append(
                {
                    "indices": comp,
                    "m_k": 1,
                    "weights": np.array([1.0], dtype=float),
                    "lambda_max": 1.0,
                    "explained_var_ratio": 1.0,
                    "internal_noise": 0.0,
                }
            )
            continue
        sub_r = corr[np.ix_(comp, comp)]
        eigvals, eigvecs = np.linalg.eigh(sub_r)
        top_idx = int(np.argmax(eigvals))
        lam_max = float(max(eigvals[top_idx], 1e-6))
        u_1 = eigvecs[:, top_idx].astype(float)
        anchor = int(np.argmax(np.abs(u_1)))
        if u_1[anchor] < 0:
            u_1 = -u_1
        proj_weights = u_1 / math.sqrt(lam_max)
        ev_ratio = float(lam_max / max(float(m_k), 1.0))
        recon = np.outer(x_fit_scaled[:, comp] @ u_1, u_1)
        resid_std = np.std(x_fit_scaled[:, comp] - recon, axis=0)
        noise_het = float(np.std(resid_std) / (np.mean(resid_std) + 1e-6))
        specs.append(
            {
                "indices": comp,
                "m_k": m_k,
                "weights": proj_weights,
                "lambda_max": lam_max,
                "explained_var_ratio": ev_ratio,
                "internal_noise": noise_het,
            }
        )
    return specs


def apply_spectral_prototypes(
    x_scaled: np.ndarray, specs: list[dict[str, Any]]
) -> np.ndarray:
    cols = []
    for sp in specs:
        idx = sp["indices"]
        w = sp["weights"]
        cols.append(x_scaled[:, idx] @ w)
    return np.column_stack(cols)


def apply_unweighted_mean_prototypes(
    x_scaled: np.ndarray, components: list[list[int]]
) -> np.ndarray:
    cols = [np.mean(x_scaled[:, comp], axis=1) for comp in components]
    return np.column_stack(cols)


def family_stability_statistics(
    p_fit: np.ndarray,
    y_fit: np.ndarray,
    specs: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Measure fit-set family size, excess size, residual dispersion and score dispersion."""
    k_fam = p_fit.shape[1]
    m_arr = np.array([float(sp["m_k"]) for sp in specs], dtype=float)
    noise_het = np.array([float(sp["internal_noise"]) for sp in specs], dtype=float)

    y_centered = y_fit.astype(float) - np.mean(y_fit)
    y_centered = y_centered / (np.std(y_centered) + 1e-8)

    orientation = np.sign(p_fit.T @ y_centered)
    multi_mask = m_arr > 1.5
    if np.sum(multi_mask) >= 2:
        multi_sizes = m_arr[multi_mask]
        ref_size = float(np.median(multi_sizes))
    else:
        ref_size = 1.0

    mult_excess = np.maximum(0.0, (m_arr - ref_size) / max(ref_size, 1.0))

    score_dispersion = np.zeros(k_fam, dtype=float)
    for k in range(k_fam):
        other_idx = [j for j in range(k_fam) if j != k and m_arr[j] >= 2]
        if not other_idx:
            other_idx = [j for j in range(k_fam) if j != k]
        if other_idx:
            cond_var = p_fit[:, other_idx] @ orientation[other_idx]
            q_cuts = np.percentile(cond_var, [25, 50, 75])
            strata = np.digitize(cond_var, q_cuts)
            stratum_grads = []
            for s_id in range(4):
                mask = strata == s_id
                if np.sum(mask) >= 8:
                    g_s = float(np.mean(p_fit[mask, k] * y_centered[mask]))
                    stratum_grads.append(g_s)
            if len(stratum_grads) >= 2:
                cv_grad = float(np.std(stratum_grads) / (abs(np.mean(stratum_grads)) + 0.15))
            else:
                cv_grad = 0.0
        else:
            cv_grad = 0.0

        score_dispersion[k] = cv_grad
    return m_arr, mult_excess, noise_het, score_dispersion


def compute_family_stability_weights(
    p_fit: np.ndarray,
    y_fit: np.ndarray,
    specs: list[dict[str, Any]],
    alpha: float,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    sizes, excess, residual, dispersion = family_stability_statistics(p_fit, y_fit, specs)
    instability = excess * (1.0 + residual + dispersion) + 0.35 * dispersion
    omega = np.minimum((sizes ** alpha) * (1.0 + eta * instability), 500.0)
    return omega, instability


def signed_mean_prototypes(x: np.ndarray, components: list[list[int]], corr: np.ndarray) -> np.ndarray:
    """Align each column to the first in its complete-linkage family."""
    return np.column_stack([
        (x[:, family] @ np.sign(corr[family[0], family])) / len(family)
        for family in components
    ])


# ---------------------------------------------------------------------------
# 3. Benchmark Datasets (Synthetic Shift Suite + Real-World Tabular Suite)
# ---------------------------------------------------------------------------

STABLE_FAMILIES_MVE = [tuple(range(0, 3)), tuple(range(3, 6))]
SPURIOUS_FAMILY_MVE = tuple(range(6, 14))
SIGNAL_FAMILIES_MVE = STABLE_FAMILIES_MVE + [SPURIOUS_FAMILY_MVE]


def build_mve_environment(
    rng: np.random.Generator,
    n_samples: int,
    spurious_sign: float,
    m_spu: int = 8,
    flip_fraction: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a binary environment with two stable families and one shifting family."""
    y = rng.binomial(1, 0.5, size=n_samples).astype(int)
    direction = 2 * y - 1

    stable_0 = rng.normal(loc=1.10 * direction, scale=1.00, size=n_samples)
    stable_1 = rng.normal(loc=0.90 * direction, scale=1.10, size=n_samples)
    spurious = rng.normal(loc=2.00 * spurious_sign * direction, scale=0.80, size=n_samples)

    n0_0 = rng.normal(scale=0.18, size=n_samples)
    n0_1 = rng.normal(scale=0.22, size=n_samples)
    n0_2 = rng.normal(scale=0.26, size=n_samples)
    n1_0 = rng.normal(scale=0.18, size=n_samples)
    n1_1 = rng.normal(scale=0.22, size=n_samples)
    n1_2 = rng.normal(scale=0.26, size=n_samples)

    if flip_fraction <= 0.0:
        c0_0 = stable_0 + n0_0
        c0_1 = stable_0 + n0_1
        c0_2 = stable_0 + n0_2
        c1_0 = stable_1 + n1_0
        c1_1 = stable_1 + n1_1
        c1_2 = stable_1 + n1_2
    else:
        # Opposite-polarity copies inside each stable family (Shah & Samworth 2013 cancellation):
        # Copy 0 is +z, Copy 1 is -z, and Copy 2 is orthogonal/noise-bridged as flip_fraction -> 0.50
        # so that c0_0 + c0_1 cancels the signal z while keeping component discovery intact!
        alpha_f = min(float(flip_fraction) * 2.0, 1.0)
        bridge_0 = (1.0 - alpha_f) * stable_0 + alpha_f * n0_2 * 3.8
        c0_0 = stable_0 + 0.35 * bridge_0 + 0.15 * n0_0
        c0_1 = -alpha_f * stable_0 + (1.0 - alpha_f) * stable_0 + 0.35 * bridge_0 + 0.15 * n0_1
        c0_2 = (1.0 - alpha_f) * stable_0 + 0.45 * bridge_0 + 0.15 * n0_2

        bridge_1 = (1.0 - alpha_f) * stable_1 + alpha_f * n1_2 * 3.8
        c1_0 = stable_1 + 0.35 * bridge_1 + 0.15 * n1_0
        c1_1 = -alpha_f * stable_1 + (1.0 - alpha_f) * stable_1 + 0.35 * bridge_1 + 0.15 * n1_1
        c1_2 = (1.0 - alpha_f) * stable_1 + 0.45 * bridge_1 + 0.15 * n1_2

    columns = [c0_0, c0_1, c0_2, c1_0, c1_1, c1_2]
    for j in range(m_spu):
        scale_j = 0.18 + 0.28 * (j / max(m_spu - 1, 1))
        spu_col = spurious + rng.normal(scale=scale_j, size=n_samples)
        # Spurious proxy family has consistent polarity across copies
        columns.append(spu_col)
    for _ in range(4):
        columns.append(rng.normal(size=n_samples))

    x = np.column_stack(columns).astype(float)
    return x, y


def load_synth_canonical_mve(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(7000 + seed)
    x_train, y_train = build_mve_environment(rng, 360, spurious_sign=1.0)
    x_id, y_id = build_mve_environment(rng, 900, spurious_sign=1.0)
    x_ood, y_ood = build_mve_environment(rng, 900, spurious_sign=-1.0)

    rng_split = np.random.default_rng(9100 + seed)
    indices = np.arange(len(x_train))
    rng_split.shuffle(indices)
    cut = int(0.75 * len(indices))
    fit_idx, val_idx = indices[:cut], indices[cut:]

    return {
        "name": "Synth-Canonical-MVE",
        "x_fit": x_train[fit_idx],
        "y_fit": y_train[fit_idx],
        "x_val": x_train[val_idx],
        "y_val": y_train[val_idx],
        "x_id": x_id,
        "y_id": y_id,
        "x_ood": x_ood,
        "y_ood": y_ood,
        "stable_families": STABLE_FAMILIES_MVE,
        "spurious_family": SPURIOUS_FAMILY_MVE,
        "signal_families": SIGNAL_FAMILIES_MVE,
        "feature_names": [
            "stable0_copy0", "stable0_copy1", "stable0_copy2",
            "stable1_copy0", "stable1_copy1", "stable1_copy2",
            "spurious_copy0", "spurious_copy1", "spurious_copy2", "spurious_copy3",
            "spurious_copy4", "spurious_copy5", "spurious_copy6", "spurious_copy7",
            "noise0", "noise1", "noise2", "noise3",
        ],
    }


def load_synth_mixed_polarity(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(7000 + seed)
    x_train, y_train = build_mve_environment(rng, 360, spurious_sign=1.0, flip_fraction=0.50)
    x_id, y_id = build_mve_environment(rng, 900, spurious_sign=1.0, flip_fraction=0.50)
    x_ood, y_ood = build_mve_environment(rng, 900, spurious_sign=-1.0, flip_fraction=0.50)

    rng_split = np.random.default_rng(9100 + seed)
    indices = np.arange(len(x_train))
    rng_split.shuffle(indices)
    cut = int(0.75 * len(indices))
    fit_idx, val_idx = indices[:cut], indices[cut:]

    return {
        "name": "Synth-MixedPolarity-Shift",
        "x_fit": x_train[fit_idx],
        "y_fit": y_train[fit_idx],
        "x_val": x_train[val_idx],
        "y_val": y_train[val_idx],
        "x_id": x_id,
        "y_id": y_id,
        "x_ood": x_ood,
        "y_ood": y_ood,
        "stable_families": STABLE_FAMILIES_MVE,
        "spurious_family": SPURIOUS_FAMILY_MVE,
        "signal_families": SIGNAL_FAMILIES_MVE,
    }


def load_synth_highdim_blockshift(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(12000 + seed)

    def gen_hd(n_samples: int, spu_sign: float) -> tuple[np.ndarray, np.ndarray]:
        y = rng.binomial(1, 0.5, size=n_samples).astype(int)
        d_sign = 2 * y - 1
        inv_factors = [
            rng.normal(loc=0.85 * d_sign, scale=1.0, size=n_samples),
            rng.normal(loc=0.80 * d_sign, scale=1.0, size=n_samples),
            rng.normal(loc=0.75 * d_sign, scale=1.05, size=n_samples),
            rng.normal(loc=0.70 * d_sign, scale=1.05, size=n_samples),
        ]
        spu_0 = rng.normal(loc=1.85 * spu_sign * d_sign, scale=0.85, size=n_samples)
        spu_1 = rng.normal(loc=1.60 * spu_sign * d_sign, scale=0.90, size=n_samples)

        cols = []
        # 4 invariant families of size 4 with balanced opposite polarity (+1, -1, +1, -1)
        for f_vec in inv_factors:
            for c_idx in range(4):
                pol = -1.0 if (c_idx % 2 == 1) else 1.0
                cols.append(pol * (f_vec + rng.normal(scale=0.20 + 0.02 * c_idx, size=n_samples)))
        # Spurious family 1 of size 24
        for c_idx in range(24):
            pol = -1.0 if (c_idx % 6 == 1) else 1.0
            cols.append(pol * spu_0 + rng.normal(scale=0.20 + 0.015 * c_idx, size=n_samples))
        # Spurious family 2 of size 16
        for c_idx in range(16):
            pol = -1.0 if (c_idx % 6 == 1) else 1.0
            cols.append(pol * spu_1 + rng.normal(scale=0.22 + 0.018 * c_idx, size=n_samples))
        # 24 noise features -> total d = 80
        for _ in range(24):
            cols.append(rng.normal(size=n_samples))
        return np.column_stack(cols).astype(float), y

    x_train, y_train = gen_hd(480, spu_sign=1.0)
    x_id, y_id = gen_hd(800, spu_sign=1.0)
    x_ood, y_ood = gen_hd(800, spu_sign=-1.0)

    rng_split = np.random.default_rng(13100 + seed)
    idx = np.arange(len(x_train))
    rng_split.shuffle(idx)
    cut = int(0.75 * len(idx))
    stable_fams = [tuple(range(4 * i, 4 * (i + 1))) for i in range(4)]
    spu_fam = tuple(range(16, 56))
    return {
        "name": "Synth-HighDim-BlockShift",
        "x_fit": x_train[idx[:cut]],
        "y_fit": y_train[idx[:cut]],
        "x_val": x_train[idx[cut:]],
        "y_val": y_train[idx[cut:]],
        "x_id": x_id,
        "y_id": y_id,
        "x_ood": x_ood,
        "y_ood": y_ood,
        "stable_families": stable_fams,
        "spurious_family": spu_fam,
        "signal_families": stable_fams + [tuple(range(16, 40)), tuple(range(40, 56))],
    }


def build_tabular_shift_task(
    name: str, x: np.ndarray, y: np.ndarray, seed: int, task_id: int,
    stable_copies: int = 4, shortcut_copies: int = 8, target_sign: int = -1,
    shared_draws: bool = False,
) -> dict[str, Any]:
    """Inject a known label-conditioned shortcut for a controlled intervention."""
    rng = np.random.default_rng(20000 + seed * 97 + task_id)
    indices = rng.permutation(len(y))[:2200]
    fit_end = int(0.2625 * len(indices))
    val_end = int(0.35 * len(indices))
    id_end = int(0.675 * len(indices))
    fit, val, id_test, ood = np.split(indices, [fit_end, val_end, id_end])
    fit_scaled, x_scaled = standardize_fit_transform(x[fit], x)
    y_fit = y[fit] - np.mean(y[fit])
    top = np.argsort(-np.abs(fit_scaled.T @ y_fit), kind="stable")[:2]

    def augment(split: np.ndarray, sign: float) -> np.ndarray:
        n = len(split)
        stable_draws = 8 if shared_draws else stable_copies
        shortcut_draws = 8 if shared_draws else shortcut_copies
        proxies = []
        for column in top:
            copies = [
                (-1) ** j * (x_scaled[split, column] + rng.normal(0.0, noise, n))
                for j, noise in enumerate(np.linspace(0.15, 0.15 + 0.02 * (stable_draws - 1), stable_draws))
            ]
            proxies.extend(copies[:stable_copies])
        shortcut = 0.95 * sign * (2 * y[split] - 1) + rng.normal(0.0, 0.95, n)
        copies = [
            (-1 if j % 5 == 1 else 1) * shortcut + rng.normal(0.0, 0.18 + 0.03 * j, n)
            for j in range(shortcut_draws)
        ]
        return np.column_stack([*proxies, *copies[:shortcut_copies], x[split]])

    stable = [tuple(range(stable_copies)), tuple(range(stable_copies, 2 * stable_copies))]
    spurious = tuple(range(2 * stable_copies, 2 * stable_copies + shortcut_copies))
    task = {"name": name, "stable_families": stable, "spurious_family": spurious,
            "signal_families": [*stable, spurious]}
    for key, idx, sign in (("fit", fit, 1), ("val", val, 1), ("id", id_test, 1), ("ood", ood, target_sign)):
        task[f"x_{key}"], task[f"y_{key}"] = augment(idx, sign), y[idx]
    return task


def observed_holdout(
    name: str, x: np.ndarray, y: np.ndarray, is_target: np.ndarray, seed: int
) -> dict[str, Any]:
    """Hold out an observed group without constructing any outcome-derived features."""
    rng = np.random.default_rng(seed)
    source = rng.permutation(np.flatnonzero(~is_target))
    target = np.flatnonzero(is_target)
    fit, val, id_test = np.split(source, [int(0.6 * len(source)), int(0.8 * len(source))])
    task = {"name": name}
    for key, idx in (("fit", fit), ("val", val), ("id", id_test), ("ood", target)):
        if len(np.unique(y[idx])) != 2:
            raise ValueError(f"{name}: {key} split does not contain both classes")
        task[f"x_{key}"], task[f"y_{key}"] = x[idx], y[idx]
    return task


def load_real_benchmarks(compas_path: Path, car_path: Path) -> dict[str, pd.DataFrame]:
    compas = pd.read_csv(compas_path)
    kept = (
        compas["days_b_screening_arrest"].between(-30, 30)
        & (compas["is_recid"] != -1)
        & (compas["c_charge_degree"] != "O")
        & compas["score_text"].notna()
    )
    compas = compas.loc[kept].copy()
    compas["is_male"] = compas["sex"].eq("Male").astype(float)
    compas["is_felony"] = compas["c_charge_degree"].eq("F").astype(float)
    compas["year"] = pd.to_datetime(compas["compas_screening_date"]).dt.year
    compas = compas.loc[compas["year"].isin([2013, 2014])]

    car = pd.read_csv(car_path, header=None,
                      names=["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"])
    maps = {
        "buying": {"low": 0, "med": 1, "high": 2, "vhigh": 3},
        "maint": {"low": 0, "med": 1, "high": 2, "vhigh": 3},
        "doors": {"2": 2, "3": 3, "4": 4, "5more": 5},
        "persons": {"2": 2, "4": 4, "more": 6},
        "lug_boot": {"small": 0, "med": 1, "big": 2},
        "safety": {"low": 0, "med": 1, "high": 2},
    }
    for col, codes in maps.items():
        car[col] = car[col].map(codes)
    car["accept"] = car["class"].ne("unacc").astype(int)
    return {"compas": compas, "car": car}


def load_wine_benchmark(red_path: Path, white_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read original semicolon files or a headerless comma-separated mirror."""
    frames = []
    domains = []
    for source, is_red in ((red_path, True), (white_path, False)):
        with source.open(encoding="utf-8-sig") as handle:
            header = handle.readline()
        frame = pd.read_csv(source, sep=";" if ";" in header else ",",
                            header=0 if "quality" in header.lower() else None)
        if frame.shape[1] != 12 or frame.isna().any().any():
            raise ValueError(f"{source}: expected eleven measurements and a quality score")
        frames.append(frame.to_numpy(dtype=float))
        domains.append(np.full(len(frame), is_red))
    data = np.concatenate(frames)
    return data[:, :-1], (data[:, -1] >= 6).astype(int), np.concatenate(domains)



def get_benchmark_task(
    task_name: str, seed: int, raw_cache: dict[str, Any],
    injection: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    if task_name == "Synth-Canonical-MVE":
        return load_synth_canonical_mve(seed)
    if task_name == "Synth-MixedPolarity-Shift":
        return load_synth_mixed_polarity(seed)
    if task_name == "Synth-HighDim-BlockShift":
        return load_synth_highdim_blockshift(seed)
    if task_name in ("Wine-WhiteToRed", "Wine-RedToWhite"):
        x_wine, y_wine, red = raw_cache["wine"]
        target = red if task_name == "Wine-WhiteToRed" else ~red
        return observed_holdout(task_name, x_wine, y_wine, target, seed)
    if task_name.startswith("COMPAS-"):
        df = raw_cache["compas"]
        columns = ["age", "juv_fel_count", "juv_misd_count", "juv_other_count",
                   "priors_count", "is_male", "is_felony"]
        x, y = df[columns].to_numpy(dtype=float), df["two_year_recid"].to_numpy(dtype=int)
        if task_name == "COMPAS-ProxyReversal":
            return build_tabular_shift_task(task_name, x, y, seed, 1) if injection is None else (
                build_tabular_shift_task(task_name, x, y, seed, 1, *injection, shared_draws=True)
            )
        if task_name == "COMPAS-YearHoldout":
            target = df["year"].eq(2014)
        elif task_name == "COMPAS-AgeHoldout":
            target = df["age"].lt(25)
        else:
            raise ValueError(f"Unknown benchmark task: {task_name}")
    else:
        df = raw_cache["car"]
        columns = ["buying", "maint", "doors", "persons", "lug_boot", "safety"]
        x, y = df[columns].to_numpy(dtype=float), df["accept"].to_numpy(dtype=int)
        if task_name == "Car-ProxyReversal":
            return build_tabular_shift_task(task_name, x, y, seed, 2) if injection is None else (
                build_tabular_shift_task(task_name, x, y, seed, 2, *injection, shared_draws=True)
            )
        if task_name == "Car-SafetyHoldout":
            target = df["safety"].eq(2)
        elif task_name == "Car-CostHoldout":
            target = df["buying"].ge(2)
        else:
            raise ValueError(f"Unknown benchmark task: {task_name}")
    return observed_holdout(task_name, x, y, target.to_numpy(), seed)


# ---------------------------------------------------------------------------
# 4. Unified Method Evaluation Engine
# ---------------------------------------------------------------------------

def evaluate_method_on_task(
    method: str,
    task: dict[str, Any],
    tau: float = DEFAULT_TAU,
    penalty_cap: float = 500.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    x_fit, y_fit = task["x_fit"], task["y_fit"]
    x_val, y_val = task["x_val"], task["y_val"]
    x_id, y_id = task["x_id"], task["y_id"]
    x_ood, y_ood = task["x_ood"], task["y_ood"]

    x_fit_s, x_val_s, x_id_s, x_ood_s = standardize_fit_transform(x_fit, x_val, x_id, x_ood)
    d_raw = x_fit.shape[1]
    spu_fam = set(task.get("spurious_family", ()))
    sig_fams = task.get("signal_families", [])
    best_alpha = best_eta = 0.0
    id_accuracy_id_selection = np.nan
    ood_accuracy_id_selection = np.nan
    selected_penalties_at_cap = 0

    if method in ("Pooled-L2", "Pooled-L1", "ElasticNet", "GroupRidge-Tolosi"):
        omega_raw = None
        components = [[j] for j in range(d_raw)]
        if method == "GroupRidge-Tolosi":
            components, _ = detect_complete_linkage_families(x_fit_s, tau=tau)
            omega_raw = np.ones(d_raw, dtype=float)
            for comp in components:
                for j in comp:
                    omega_raw[j] = float(len(comp))

        best_acc = -1.0
        best_w = np.zeros(d_raw)
        best_b = 0.0
        for c_val in REGULARIZATION_GRID:
            if method == "Pooled-L2":
                w, b = fit_l2_logreg(x_fit_s, y_fit, c_val=c_val)
            elif method == "GroupRidge-Tolosi":
                w, b = fit_l2_logreg(x_fit_s, y_fit, c_val=c_val, penalty_weights=omega_raw)
            elif method == "Pooled-L1":
                w, b = fit_elastic_l1_logreg(x_fit_s, y_fit, c_val=c_val, l1_ratio=1.0)
            else:
                w, b = fit_elastic_l1_logreg(x_fit_s, y_fit, c_val=c_val, l1_ratio=0.5)
            val_acc = float(np.mean(((x_val_s @ w + b) > 0) == y_val))
            if val_acc > best_acc + 1e-12:
                best_acc = val_acc
                best_w, best_b, best_c = w, b, c_val

        scores_id = x_id_s @ best_w + best_b
        scores_ood = x_ood_s @ best_w + best_b
        acc_id = float(np.mean((scores_id > 0) == y_id))
        acc_ood = float(np.mean((scores_ood > 0) == y_ood))
        auc_id = compute_auroc(y_id, scores_id)
        auc_ood = compute_auroc(y_ood, scores_ood)

        tot_w = float(np.sum(np.abs(best_w))) + 1e-12
        spu_share = float(np.sum(np.abs(best_w[list(spu_fam)])) / tot_w) if spu_fam else 0.0
        n_proto = d_raw if method != "Pooled-L1" else max(1, int(np.sum(np.abs(best_w) > 1e-4)))
        fam_rec = 0.0
        spu_col = 0.0

    elif method == "PCA-LogReg":
        comps_cl, _ = detect_complete_linkage_families(x_fit_s, tau=tau)
        k_pca = min(len(comps_cl), min(x_fit_s.shape))
        _, _, vt = np.linalg.svd(x_fit_s, full_matrices=False)
        v_k = vt[:k_pca].T
        p_fit, p_val, p_id, p_ood = standardize_fit_transform(
            x_fit_s @ v_k, x_val_s @ v_k, x_id_s @ v_k, x_ood_s @ v_k
        )
        best_acc = -1.0
        best_w = np.zeros(k_pca)
        best_b = 0.0
        for c_val in REGULARIZATION_GRID:
            w, b = fit_l2_logreg(p_fit, y_fit, c_val=c_val)
            val_acc = float(np.mean(((p_val @ w + b) > 0) == y_val))
            if val_acc > best_acc + 1e-12:
                best_acc = val_acc
                best_w, best_b, best_c = w, b, c_val

        scores_id = p_id @ best_w + best_b
        scores_ood = p_ood @ best_w + best_b
        acc_id = float(np.mean((scores_id > 0) == y_id))
        acc_ood = float(np.mean((scores_ood > 0) == y_ood))
        auc_id = compute_auroc(y_id, scores_id)
        auc_ood = compute_auroc(y_ood, scores_ood)
        w_raw_equiv = v_k @ best_w
        spu_share = float(np.sum(np.abs(w_raw_equiv[list(spu_fam)])) / (np.sum(np.abs(w_raw_equiv)) + 1e-12)) if spu_fam else 0.0
        n_proto = k_pca
        fam_rec = 0.0
        spu_col = 0.0

    elif method in ("CRL-LogReg", "Naive-CFPP"):
        if method == "Naive-CFPP":
            components, _ = detect_single_linkage_components(x_fit_s, tau=tau)
        else:
            components, _ = detect_complete_linkage_families(x_fit_s, tau=tau)

        p_fit_raw = apply_unweighted_mean_prototypes(x_fit_s, components)
        p_val_raw = apply_unweighted_mean_prototypes(x_val_s, components)
        p_id_raw = apply_unweighted_mean_prototypes(x_id_s, components)
        p_ood_raw = apply_unweighted_mean_prototypes(x_ood_s, components)
        p_fit, p_val, p_id, p_ood = standardize_fit_transform(p_fit_raw, p_val_raw, p_id_raw, p_ood_raw)

        best_acc = -1.0
        best_w = np.zeros(len(components))
        best_b = 0.0
        for c_val in REGULARIZATION_GRID:
            if method == "CRL-LogReg":
                w, b = fit_elastic_l1_logreg(p_fit, y_fit, c_val=c_val, l1_ratio=1.0)
            else:
                w, b = fit_l2_logreg(p_fit, y_fit, c_val=c_val)
            val_acc = float(np.mean(((p_val @ w + b) > 0) == y_val))
            if val_acc > best_acc + 1e-12:
                best_acc = val_acc
                best_w, best_b, best_c = w, b, c_val

        scores_id = p_id @ best_w + best_b
        scores_ood = p_ood @ best_w + best_b
        acc_id = float(np.mean((scores_id > 0) == y_id))
        acc_ood = float(np.mean((scores_ood > 0) == y_ood))
        auc_id = compute_auroc(y_id, scores_id)
        auc_ood = compute_auroc(y_ood, scores_ood)

        n_proto = len(components)
        if sig_fams:
            fam_rec = float(sum(1 for f in sig_fams if any(set(c) == set(f) for c in components)) / len(sig_fams))
        else:
            fam_rec = 1.0
        spu_idx = [idx for idx, c in enumerate(components) if len(set(c) & spu_fam) > 0]
        spu_col = 1.0 if any(set(c) == spu_fam for c in components) else 0.0
        spu_share = float(np.sum(np.abs(best_w[spu_idx])) / (np.sum(np.abs(best_w)) + 1e-12)) if spu_idx else 0.0

    elif method in ("S-CFPP", "SW-CFPP"):
        components, corr = detect_complete_linkage_families(x_fit_s, tau=tau)
        specs = fit_spectral_prototypes(x_fit_s, components, corr)
        p_fit_raw = apply_spectral_prototypes(x_fit_s, specs)
        p_val_raw = apply_spectral_prototypes(x_val_s, specs)
        p_id_raw = apply_spectral_prototypes(x_id_s, specs)
        p_ood_raw = apply_spectral_prototypes(x_ood_s, specs)
        p_fit, p_val, p_id, p_ood = standardize_fit_transform(p_fit_raw, p_val_raw, p_id_raw, p_ood_raw)

        if method == "S-CFPP":
            best_acc = -1.0
            best_w = np.zeros(len(components))
            best_b = 0.0
            for c_val in REGULARIZATION_GRID:
                w, b = fit_l2_logreg(p_fit, y_fit, c_val=c_val)
                val_acc = float(np.mean(((p_val @ w + b) > 0) == y_val))
                if val_acc > best_acc + 1e-12:
                    best_acc = val_acc
                    best_w, best_b, best_c = w, b, c_val
        else:
            m_arr, excess_m, residual, dispersion = family_stability_statistics(p_fit, y_fit, specs)
            instab = excess_m * (1.0 + residual + dispersion) + 0.35 * dispersion

            best_obj = float("inf")
            best_id_error = float("inf")
            best_w = np.zeros(len(components))
            best_b = 0.0
            for alpha in (1.5, 2.0, 2.5):
                for eta in (2.0, 4.0, 6.0):
                    omega = np.minimum(m_arr ** alpha * (1.0 + eta * instab), penalty_cap)
                    for c_val in (0.1, 0.2, 0.5, 1.0, 2.0):
                        w, b = fit_l2_logreg(p_fit, y_fit, c_val=c_val, penalty_weights=omega)
                        z_val = p_val @ w + b
                        val_err = 1.0 - float(np.mean((z_val > 0) == y_val))
                        val_nll = float(np.mean(np.logaddexp(0.0, z_val) - y_val * z_val))
                        if val_err < best_id_error - 1e-12:
                            best_id_error = val_err
                            id_selected_w, id_selected_b = w, b
                        w_share = np.abs(w) / (np.sum(np.abs(w)) + 1e-8)
                        stab_pen = float(np.sum(w_share * excess_m * (1.0 + instab)))
                        crit = 0.35 * val_err + 0.15 * val_nll + 0.50 * stab_pen
                        if crit < best_obj - 1e-12:
                            best_obj = crit
                            best_w, best_b, best_c = w, b, c_val
                            best_alpha, best_eta = alpha, eta
                            selected_penalties_at_cap = int(np.sum(omega == penalty_cap))
            id_accuracy_id_selection = np.mean((p_id @ id_selected_w + id_selected_b > 0) == y_id)
            ood_accuracy_id_selection = np.mean((p_ood @ id_selected_w + id_selected_b > 0) == y_ood)

        scores_id = p_id @ best_w + best_b
        scores_ood = p_ood @ best_w + best_b
        acc_id = float(np.mean((scores_id > 0) == y_id))
        acc_ood = float(np.mean((scores_ood > 0) == y_ood))
        auc_id = compute_auroc(y_id, scores_id)
        auc_ood = compute_auroc(y_ood, scores_ood)

        n_proto = len(components)
        if sig_fams:
            fam_rec = float(sum(1 for f in sig_fams if any(set(c) == set(f) for c in components)) / len(sig_fams))
        else:
            fam_rec = 1.0
        spu_idx = [idx for idx, c in enumerate(components) if len(set(c) & spu_fam) > 0]
        spu_col = 1.0 if any(set(c) == spu_fam for c in components) else 0.0
        spu_share = float(np.sum(np.abs(best_w[spu_idx])) / (np.sum(np.abs(best_w)) + 1e-12)) if spu_idx else 0.0

    else:
        raise ValueError(f"Unknown method: {method}")

    runtime_sec = float(time.perf_counter() - t0)
    return {
        "dataset": task["name"],
        "C": best_c,
        "alpha": best_alpha,
        "eta": best_eta,
        "selected_penalties_at_cap": selected_penalties_at_cap,
        "method": method,
        "ood_accuracy": acc_ood,
        "ood_accuracy_id_selection": ood_accuracy_id_selection,
        "id_accuracy_id_selection": id_accuracy_id_selection,
        "id_accuracy": acc_id,
        "ood_auroc": auc_ood,
        "id_auroc": auc_id,
        "harmonic_acc": float(2.0 * acc_id * acc_ood / max(acc_id + acc_ood, 1e-8)),
        "spurious_weight_share": spu_share if spu_fam else np.nan,
        "prototype_count": float(n_proto),
        "raw_feature_count": float(d_raw),
        "feature_reduction": float(d_raw - n_proto),
        "compression_ratio": float(1.0 - n_proto / max(float(d_raw), 1.0)),
        "family_recovery_rate": fam_rec if sig_fams else np.nan,
        "spurious_collapsed": spu_col if spu_fam else np.nan,
        "runtime_sec": runtime_sec,
        "status": "completed",
    }


# ---------------------------------------------------------------------------
# 5. Ablations, Scalability, Sensitivity, Stress Tests & Case Study
# ---------------------------------------------------------------------------

def run_ablation_suite(raw_cache: dict[str, Any]) -> pd.DataFrame:
    ablation_variants = [
        ("A0: Pooled-L2 (No Pooling, Isotropic L2)", "raw", "none", 0.0, 0.0),
        ("A1: Naive-CFPP (Single-Linkage + Unweighted Mean, MVE)", "single", "mean", 0.0, 0.0),
        ("A2: CL-Mean (Complete-Linkage + Unweighted Mean)", "complete", "mean", 0.0, 0.0),
        ("A3: SL-Spectral (Single-Linkage + Sign-Aligned Spectral)", "single", "spectral", 0.0, 0.0),
        ("A4: S-CFPP (Complete-Linkage + Sign-Aligned Spectral)", "complete", "spectral", 0.0, 0.0),
        ("A5: S-CFPP + Multiplicity Weighting Only (alpha>0, eta=0)", "complete", "spectral", 2.0, 0.0),
        ("A6: S-CFPP + Score Dispersion Only", "complete", "dispersion", 0.0, 4.0),
        ("A7: SW-CFPP (Full Weighting)", "complete", "spectral", 2.0, 4.0),
        ("A8: CL Signed Mean", "complete", "signed_mean", 0.0, 0.0),
        ("A9: S-CFPP + Excess Count Only", "complete", "excess", 0.0, 4.0),
        ("A10: S-CFPP + Exponent and Excess Count", "complete", "excess", 2.0, 4.0),
    ]
    target_tasks = ["Synth-Canonical-MVE", "Synth-MixedPolarity-Shift", "COMPAS-ProxyReversal"]
    rows = []

    for task_name in target_tasks:
        for seed in SEEDS:
            task = get_benchmark_task(task_name, seed, raw_cache)
            x_fit_s, x_val_s, x_id_s, x_ood_s = standardize_fit_transform(
                task["x_fit"], task["x_val"], task["x_id"], task["x_ood"]
            )
            y_fit, y_val, y_id, y_ood = task["y_fit"], task["y_val"], task["y_id"], task["y_ood"]
            spu_fam = set(task.get("spurious_family", ()))
            sig_fams = task.get("signal_families", [])

            for v_name, link_mode, pool_mode, alpha_v, eta_v in ablation_variants:
                t0 = time.perf_counter()
                if link_mode == "raw":
                    w, b = fit_l2_logreg(x_fit_s, y_fit, c_val=0.2)
                    s_id = x_id_s @ w + b
                    s_ood = x_ood_s @ w + b
                    spu_sh = float(np.sum(np.abs(w[list(spu_fam)])) / (np.sum(np.abs(w)) + 1e-12))
                    f_rec = 0.0
                    k_p = x_fit_s.shape[1]
                else:
                    if link_mode == "single":
                        comps, corr = detect_single_linkage_components(x_fit_s, tau=DEFAULT_TAU)
                    else:
                        comps, corr = detect_complete_linkage_families(x_fit_s, tau=DEFAULT_TAU)

                    specs = fit_spectral_prototypes(x_fit_s, comps, corr)
                    splits = (x_fit_s, x_val_s, x_id_s, x_ood_s)
                    if pool_mode == "mean":
                        pf_r, pv_r, pi_r, po_r = (apply_unweighted_mean_prototypes(x, comps) for x in splits)
                    elif pool_mode == "signed_mean":
                        pf_r, pv_r, pi_r, po_r = (signed_mean_prototypes(x, comps, corr) for x in splits)
                    else:
                        pf_r, pv_r, pi_r, po_r = (apply_spectral_prototypes(x, specs) for x in splits)

                    pf, pv, pi, po = standardize_fit_transform(pf_r, pv_r, pi_r, po_r)
                    sizes, excess, _, dispersion = family_stability_statistics(pf, y_fit, specs)
                    if pool_mode == "dispersion":
                        omega = 1.0 + eta_v * 0.35 * dispersion
                    elif pool_mode == "excess":
                        omega = np.minimum(sizes ** alpha_v * (1.0 + eta_v * excess), 500.0)
                    else:
                        omega, _ = compute_family_stability_weights(pf, y_fit, specs, alpha_v, eta_v)
                    w, b = fit_l2_logreg(pf, y_fit, c_val=0.2, penalty_weights=omega)
                    s_id = pi @ w + b
                    s_ood = po @ w + b
                    spu_idx = [i for i, c in enumerate(comps) if len(set(c) & spu_fam) > 0]
                    spu_sh = float(np.sum(np.abs(w[spu_idx])) / (np.sum(np.abs(w)) + 1e-12)) if spu_idx else 0.0
                    f_rec = float(sum(1 for f in sig_fams if any(set(c) == set(f) for c in comps)) / len(sig_fams))
                    k_p = len(comps)

                acc_id = float(np.mean((s_id > 0) == y_id))
                acc_ood = float(np.mean((s_ood > 0) == y_ood))
                auc_ood = compute_auroc(y_ood, s_ood)
                rows.append(
                    {
                        "task": task_name,
                        "variant": v_name,
                        "seed": seed,
                        "ood_accuracy": acc_ood,
                        "id_accuracy": acc_id,
                        "ood_auroc": auc_ood,
                        "spurious_weight_share": spu_sh,
                        "family_recovery_rate": f_rec,
                        "prototype_count": k_p,
                        "runtime_sec": float(time.perf_counter() - t0),
                    }
                )
    return pd.DataFrame(rows)


def run_scalability_and_sensitivity() -> pd.DataFrame:
    rows = []
    for m_spu in [1, 2, 4, 8, 12, 16, 24, 32]:
        for seed in SEEDS:
            rng = np.random.default_rng(7000 + seed)
            x_tr, y_tr = build_mve_environment(rng, 360, spurious_sign=1.0, m_spu=m_spu, flip_fraction=0.42)
            x_id, y_id = build_mve_environment(rng, 900, spurious_sign=1.0, m_spu=m_spu, flip_fraction=0.42)
            x_ood, y_ood = build_mve_environment(rng, 900, spurious_sign=-1.0, m_spu=m_spu, flip_fraction=0.42)
            cut = int(0.75 * len(x_tr))
            spu_f = tuple(range(6, 6 + m_spu))
            task = {
                "name": f"Mult-m{m_spu}",
                "x_fit": x_tr[:cut], "y_fit": y_tr[:cut],
                "x_val": x_tr[cut:], "y_val": y_tr[cut:],
                "x_id": x_id, "y_id": y_id,
                "x_ood": x_ood, "y_ood": y_ood,
                "stable_families": STABLE_FAMILIES_MVE,
                "spurious_family": spu_f,
                "signal_families": STABLE_FAMILIES_MVE + [spu_f],
            }
            for m_name in ["Pooled-L2", "ElasticNet", "CRL-LogReg", "Naive-CFPP", "S-CFPP", "SW-CFPP"]:
                res = evaluate_method_on_task(m_name, task, tau=DEFAULT_TAU)
                rows.append(
                    {
                        "sweep_type": "multiplicity_m_spu",
                        "param_value": float(m_spu),
                        "method": m_name,
                        "seed": seed,
                        "ood_accuracy": res["ood_accuracy"],
                        "id_accuracy": res["id_accuracy"],
                        "ood_auroc": res["ood_auroc"],
                        "spurious_weight_share": res["spurious_weight_share"],
                        "prototype_count": res["prototype_count"],
                        "runtime_sec": res["runtime_sec"],
                    }
                )

    for tau_val in [0.60, 0.70, 0.75, 0.80, 0.82, 0.85, 0.90, 0.95]:
        for seed in SEEDS:
            task = load_synth_mixed_polarity(seed)
            for m_name in ["Naive-CFPP", "S-CFPP", "SW-CFPP"]:
                res = evaluate_method_on_task(m_name, task, tau=tau_val)
                rows.append(
                    {
                        "sweep_type": "threshold_tau",
                        "param_value": float(tau_val),
                        "method": m_name,
                        "seed": seed,
                        "ood_accuracy": res["ood_accuracy"],
                        "id_accuracy": res["id_accuracy"],
                        "ood_auroc": res["ood_auroc"],
                        "spurious_weight_share": res["spurious_weight_share"],
                        "prototype_count": res["prototype_count"],
                        "runtime_sec": res["runtime_sec"],
                    }
                )
    return pd.DataFrame(rows)


def run_stress_tests() -> pd.DataFrame:
    rows = []
    for s_ood in [1.0, 0.5, 0.0, -0.25, -0.5, -0.75, -1.0]:
        for seed in SEEDS:
            rng = np.random.default_rng(7000 + seed)
            x_tr, y_tr = build_mve_environment(rng, 360, spurious_sign=1.0, m_spu=8)
            x_id, y_id = build_mve_environment(rng, 900, spurious_sign=1.0, m_spu=8)
            x_ood, y_ood = build_mve_environment(rng, 900, spurious_sign=s_ood, m_spu=8)
            cut = int(0.75 * len(x_tr))
            task = {
                "name": f"Shift-{s_ood}",
                "x_fit": x_tr[:cut], "y_fit": y_tr[:cut],
                "x_val": x_tr[cut:], "y_val": y_tr[cut:],
                "x_id": x_id, "y_id": y_id,
                "x_ood": x_ood, "y_ood": y_ood,
                "stable_families": STABLE_FAMILIES_MVE,
                "spurious_family": SPURIOUS_FAMILY_MVE,
                "signal_families": SIGNAL_FAMILIES_MVE,
            }
            for m_name in ["Pooled-L2", "ElasticNet", "Naive-CFPP", "S-CFPP", "SW-CFPP"]:
                res = evaluate_method_on_task(m_name, task)
                rows.append(
                    {
                        "stress_type": "spurious_shift_sign",
                        "stress_param": float(s_ood),
                        "method": m_name,
                        "seed": seed,
                        "ood_accuracy": res["ood_accuracy"],
                        "id_accuracy": res["id_accuracy"],
                        "ood_auroc": res["ood_auroc"],
                        "spurious_weight_share": res["spurious_weight_share"],
                    }
                )

    for n_flipped in (0, 2, 4, 7):
        for seed in SEEDS:
            original = load_synth_canonical_mve(seed)
            rng = np.random.default_rng(9800 + seed)
            signs = np.ones(18)
            signs[rng.permutation(14)[:n_flipped]] = -1.0
            task = original | {f"x_{key}": original[f"x_{key}"] * signs
                               for key in ("fit", "val", "id", "ood")}
            for m_name in ["Pooled-L2", "CRL-LogReg", "Naive-CFPP", "S-CFPP", "SW-CFPP"]:
                res = evaluate_method_on_task(m_name, task)
                rows.append(
                    {
                        "stress_type": "sign_flip_fraction",
                        "stress_param": n_flipped / 14,
                        "method": m_name,
                        "seed": seed,
                        "ood_accuracy": res["ood_accuracy"],
                        "id_accuracy": res["id_accuracy"],
                        "ood_auroc": res["ood_auroc"],
                        "spurious_weight_share": res["spurious_weight_share"],
                    }
                )
    return pd.DataFrame(rows)


def keep_after_dropping_largest(sizes: np.ndarray) -> np.ndarray:
    """Drop the unique largest family if it is nonsingleton and leaves predictors."""
    largest = sizes == np.max(sizes)
    if np.max(sizes) > 1 and np.sum(largest) == 1 and len(sizes) > 1:
        return ~largest
    return np.ones(len(sizes), dtype=bool)


def run_matched_selection_controls(raw_cache: dict[str, Any]) -> pd.DataFrame:
    """Compare identical C and accuracy rules, with matched weighted-grid sizes."""
    candidates = ((0, 0), (0.5, 2), (1, 4), (1.5, 4), (2, 4))
    settings = ((4, 8, -1), (8, 4, -1), (4, 5, -1), (4, 8, 1))
    tasks = BENCHMARK_GROUPS["Synthetic"] + BENCHMARK_GROUPS["Engineered"]
    rows = []
    for task_name in tasks:
        task_settings = (None,) if TASK_GROUP[task_name] == "Synthetic" else settings
        for setting in task_settings:
            for seed in SEEDS:
                task = get_benchmark_task(task_name, seed, raw_cache, injection=setting)
                x = standardize_fit_transform(*(task[f"x_{key}"] for key in ("fit", "val", "id", "ood")))
                y_fit, y_val, y_id, y_ood = (task[f"y_{key}"] for key in ("fit", "val", "id", "ood"))
                comps, corr = detect_complete_linkage_families(x[0], DEFAULT_TAU)
                specs = fit_spectral_prototypes(x[0], comps, corr)
                p = standardize_fit_transform(*(apply_spectral_prototypes(part, specs) for part in x))
                sizes, excess, resid, dispersion = family_stability_statistics(p[0], y_fit, specs)
                instability = excess * (1 + resid + dispersion) + 0.35 * dispersion
                keep = keep_after_dropping_largest(sizes)
                oracle_keep = np.ones(x[0].shape[1], dtype=bool)
                oracle_keep[list(task["spurious_family"])] = False
                raw_sizes = np.ones(x[0].shape[1])
                for comp in comps:
                    raw_sizes[comp] = len(comp)
                variants = (
                    ("Ridge", x, [(0, 0, None)]),
                    ("S-CFPP", p, [(0, 0, None)]),
                    ("Drop largest", tuple(part[:, keep] for part in p), [(0, 0, None)]),
                    ("Oracle", tuple(part[:, oracle_keep] for part in x), [(0, 0, None)]),
                    ("Raw size-exponent ridge", x, [(aa, 0, raw_sizes ** (1 + aa)) for aa, _ in candidates]),
                    ("Size-only CFPP", p, [(aa, ee, np.minimum(sizes**aa * (1+ee*excess), 500))
                                           for aa, ee in candidates]),
                    ("Size and dispersion CFPP", p, [(aa, ee, np.minimum(sizes**aa * (1+ee*instability), 500))
                                                     for aa, ee in candidates]),
                )
                for variant, design, grid in variants:
                    best = None
                    fit, validation, id_test, target = design
                    for aa, ee, weights in grid:
                        for c in REGULARIZATION_GRID:
                            w, b = fit_l2_logreg(fit, y_fit, c_val=c, penalty_weights=weights)
                            accuracy = np.mean((validation @ w + b > 0) == y_val)
                            if best is None or accuracy > best[0] + 1e-12:
                                best = (accuracy, w, b, c, aa, ee, weights)
                    acc, w, b, c, aa, ee, weights = best
                    rows.append({
                        "dataset": task_name, "setting": "main" if setting is None else str(setting),
                        "seed": seed, "method": variant, "C": c, "alpha": aa, "eta": ee,
                        "validation_accuracy": acc,
                        "id_accuracy": np.mean((id_test @ w + b > 0) == y_id),
                        "ood_accuracy": np.mean((target @ w + b > 0) == y_ood),
                        "target_auroc": compute_auroc(y_ood, target @ w + b),
                        "penalty_at_cap": int(np.sum(weights == 500)),
                    })
    return pd.DataFrame(rows)


def run_family_size_controls() -> pd.DataFrame:
    """Change family sizes while holding labels, marginal signals and noise draws fixed."""
    rows = []
    settings = ((3, 8, -1), (8, 3, -1), (3, 3, -1), (3, 8, 1))
    for seed in SEEDS:
        rng = np.random.default_rng(44000 + seed)
        draws = [(rng.integers(0, 2, n), rng.normal(size=(n, 3)), rng.normal(size=(n, 3, 8)))
                 for n in (270, 900)]
        for stable_size, shift_size, target_sign in settings:
            sizes = (stable_size, stable_size, shift_size)
            arrays = []
            for (y, noise, perturbation), sign in zip(draws, (1, target_sign), strict=True):
                latents = noise + (2 * y[:, None] - 1) * np.array([1.0, 1.0, sign])
                arrays.append(np.column_stack([
                    latents[:, [j]] + 0.2 * perturbation[:, j, :size]
                    for j, size in enumerate(sizes)
                ]))
            x_fit, x_test = standardize_fit_transform(*arrays)
            y_fit, y_test = draws[0][0], draws[1][0]
            comps, corr = detect_complete_linkage_families(x_fit, DEFAULT_TAU)
            specs = fit_spectral_prototypes(x_fit, comps, corr)
            p_fit, p_test = standardize_fit_transform(
                apply_spectral_prototypes(x_fit, specs), apply_spectral_prototypes(x_test, specs)
            )
            m, excess, residual, dispersion = family_stability_statistics(p_fit, y_fit, specs)
            keep = keep_after_dropping_largest(m)
            raw_weights = np.ones(x_fit.shape[1])
            for comp in comps:
                raw_weights[comp] = len(comp) ** 3
            designs = (
                ("Pooled-L2", x_fit, x_test, None),
                ("Raw size-cubed ridge", x_fit, x_test, raw_weights),
                ("S-CFPP", p_fit, p_test, None),
                ("Drop largest", p_fit[:, keep], p_test[:, keep], None),
                ("Score dispersion", p_fit, p_test, 1 + 1.4 * dispersion),
                ("Size prior", p_fit, p_test, np.minimum(m**2 * (1 + 4 * excess), 500.0)),
                ("Full weighting", p_fit, p_test,
                 np.minimum(m**2 * (1 + 4 * (excess * (1 + residual + dispersion) + 0.35 * dispersion)), 500.0)),
            )
            for method, fit, test, weights in designs:
                w, b = fit_l2_logreg(fit, y_fit, c_val=0.2, penalty_weights=weights)
                rows.append({
                    "stable_size": stable_size,
                    "shift_size": shift_size,
                    "target_sign": target_sign,
                    "seed": seed,
                    "method": method,
                    "accuracy": np.mean((test @ w + b > 0) == y_test),
                })
    return pd.DataFrame(rows)


def run_penalty_and_selection_diagnostics(raw_cache: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    cap_rows = []
    role_rows = []
    settings = ((4, 8, -1), (8, 4, -1), (4, 5, -1), (4, 8, 1))
    for task_name in BENCHMARK_GROUPS["Synthetic"] + BENCHMARK_GROUPS["Engineered"]:
        for seed in SEEDS:
            task = get_benchmark_task(task_name, seed, raw_cache)
            for cap in (250.0, 500.0, 1000.0):
                result = evaluate_method_on_task("SW-CFPP", task, penalty_cap=cap)
                cap_rows.append({"dataset": task_name, "seed": seed, "cap": cap, **result})
            if TASK_GROUP[task_name] == "Engineered":
                for setting in settings:
                    role_task = get_benchmark_task(task_name, seed, raw_cache, injection=setting)
                    result = evaluate_method_on_task("SW-CFPP", role_task)
                    role_rows.append({"dataset": task_name, "seed": seed, "setting": str(setting), **result})
    return pd.DataFrame(cap_rows), pd.DataFrame(role_rows)


def run_exact_copy_diagnostic() -> pd.DataFrame:
    """Hold predictor values fixed while replicating one column in ridge logistic fits."""
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(49200 + seed)
        y = rng.integers(0, 2, 270)
        x = standardize_fit_transform((2 * y[:, None] - 1) + rng.normal(size=(270, 2)))[0]
        for m in (1, 3, 8):
            raw = np.column_stack([x[:, 0], np.repeat(x[:, [1]], m, axis=1)])
            for c_val in (0.05, 0.2, 2.0):
                w_raw, b_raw = fit_l2_logreg(raw, y, c_val=c_val)
                w_reduced, b_reduced = fit_l2_logreg(x, y, c_val=c_val, penalty_weights=np.array([1.0, 1.0 / m]))
                w_single, _ = fit_l2_logreg(x, y, c_val=c_val)
                rows.append({
                    "seed": seed, "copies": m, "C": c_val,
                    "effective_raw_weight": np.sum(w_raw[1:]),
                    "single_prototype_weight": w_single[1],
                    "max_score_difference": np.max(np.abs(raw @ w_raw + b_raw - x @ w_reduced - b_reduced)),
                })
    return pd.DataFrame(rows)


def extract_case_study() -> pd.DataFrame:
    task = load_synth_canonical_mve(seed=0)
    x_fit_s, x_val_s, x_id_s, x_ood_s = standardize_fit_transform(
        task["x_fit"], task["x_val"], task["x_id"], task["x_ood"]
    )
    y_fit = task["y_fit"]
    feat_names = task["feature_names"]

    w_l2, _ = fit_l2_logreg(x_fit_s, y_fit, c_val=0.2)
    comps_sl, _ = detect_single_linkage_components(x_fit_s, tau=DEFAULT_TAU)
    pf_naive = standardize_fit_transform(apply_unweighted_mean_prototypes(x_fit_s, comps_sl))[0]
    w_naive, _ = fit_l2_logreg(pf_naive, y_fit, c_val=0.2)

    comps_cl, corr = detect_complete_linkage_families(x_fit_s, tau=DEFAULT_TAU)
    specs = fit_spectral_prototypes(x_fit_s, comps_cl, corr)
    pf_spec = standardize_fit_transform(apply_spectral_prototypes(x_fit_s, specs))[0]
    w_scfpp, _ = fit_l2_logreg(pf_spec, y_fit, c_val=0.2)
    _, excess, residual, dispersion = family_stability_statistics(pf_spec, y_fit, specs)
    omega, instab = compute_family_stability_weights(pf_spec, y_fit, specs, alpha=2.0, eta=4.0)
    w_swcfpp, _ = fit_l2_logreg(pf_spec, y_fit, c_val=0.2, penalty_weights=omega)

    l2_tot = float(np.sum(np.abs(w_l2))) + 1e-12
    naive_tot = float(np.sum(np.abs(w_naive))) + 1e-12
    s_tot = float(np.sum(np.abs(w_scfpp))) + 1e-12
    sw_tot = float(np.sum(np.abs(w_swcfpp))) + 1e-12

    rows = []
    for k, sp in enumerate(specs):
        idx = sp["indices"]
        members_str = "; ".join(feat_names[i] for i in idx)
        if set(idx) == {0, 1, 2}:
            role = "Stable Signal Family 1"
        elif set(idx) == {3, 4, 5}:
            role = "Stable Signal Family 2"
        elif set(idx) == set(range(6, 14)):
            role = "Spurious Duplicate Family (8 copies)"
        else:
            role = f"Singleton Noise ({feat_names[idx[0]]})"

        rows.append(
            {
                "prototype_id": f"P{k+1}",
                "family_role": role,
                "cardinality_m_k": int(sp["m_k"]),
                "member_features": members_str,
                "lambda_max": float(sp["lambda_max"]),
                "explained_variance_ratio": float(sp["explained_var_ratio"]),
                "excess_size_E_k": excess[k],
                "residual_dispersion_nu_k": residual[k],
                "score_dispersion_C_k": dispersion[k],
                "instability_index_I_k": float(instab[k]),
                "stability_penalty_omega_k": float(omega[k]),
                "pooled_l2_family_weight_share": float(np.sum(np.abs(w_l2[idx])) / l2_tot),
                "naive_cfpp_weight_share": float(abs(w_naive[k]) / naive_tot),
                "s_cfpp_weight_share": float(abs(w_scfpp[k]) / s_tot),
                "sw_cfpp_weight_share": float(abs(w_swcfpp[k]) / sw_tot),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compas", type=Path, default=Path("downloads/compas-scores-two-years.csv"))
    parser.add_argument("--car", type=Path, default=Path("downloads/car.data"))
    parser.add_argument("--wine-red", type=Path, default=Path("downloads/winequality-red.csv"))
    parser.add_argument("--wine-white", type=Path, default=Path("downloads/winequality-white.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_cache = {
        **load_real_benchmarks(args.compas, args.car),
        "wine": load_wine_benchmark(args.wine_red, args.wine_white),
    }
    benchmark_names = BENCHMARK_NAMES

    all_runs: list[dict[str, Any]] = []
    for b_name in benchmark_names:
        for seed in SEEDS:
            task = get_benchmark_task(b_name, seed, raw_cache)
            for method in METHODS:
                res = evaluate_method_on_task(method, task, tau=DEFAULT_TAU)
                res["group"] = TASK_GROUP[b_name]
                for partition in ("fit", "val", "id", "ood"):
                    res[f"n_{partition}"] = len(task[f"y_{partition}"])
                    res[f"positive_fraction_{partition}"] = np.mean(task[f"y_{partition}"])
                res["seed"] = seed
                res["fold"] = seed
                res["metric_primary"] = res["ood_accuracy"]
                res["metric_secondary"] = res["ood_auroc"]
                res["model_size"] = res["prototype_count"]
                all_runs.append(res)

    df_results = pd.DataFrame(all_runs)
    df_results.to_csv(out_dir / "results.csv", index=False)
    sw_runs = df_results[df_results["method"] == "SW-CFPP"]
    selection_metrics = ["id_accuracy", "ood_accuracy", "id_accuracy_id_selection", "ood_accuracy_id_selection"]
    sw_runs.groupby(["group", "dataset"], sort=False)[selection_metrics].mean().to_csv(
        out_dir / "validation_controls.csv"
    )

    summary_rows = []
    for (ds, m_name), grp in df_results.groupby(["dataset", "method"], sort=False):
        ood_vals = grp["ood_accuracy"].to_numpy()
        id_vals = grp["id_accuracy"].to_numpy()
        auc_vals = grp["ood_auroc"].to_numpy()
        spu_vals = grp["spurious_weight_share"].to_numpy()
        summary_rows.append(
            {
                "dataset": ds,
                "method": m_name,
                "n_seeds": len(grp),
                "ood_acc_mean": float(np.mean(ood_vals)),
                "ood_acc_std": float(np.std(ood_vals, ddof=1)),
                "ood_acc_median": float(np.median(ood_vals)),
                "ood_acc_iqr": float(np.percentile(ood_vals, 75) - np.percentile(ood_vals, 25)),
                "id_acc_mean": float(np.mean(id_vals)),
                "id_acc_std": float(np.std(id_vals, ddof=1)),
                "ood_auroc_mean": float(np.mean(auc_vals)),
                "ood_auroc_std": float(np.std(auc_vals, ddof=1)),
                "harmonic_acc_mean": float(np.mean(grp["harmonic_acc"])),
                "spurious_share_mean": float(np.mean(spu_vals)),
                "spurious_share_std": float(np.std(spu_vals, ddof=1)),
                "prototype_count_mean": float(np.mean(grp["prototype_count"])),
                "raw_feature_count": float(np.mean(grp["raw_feature_count"])),
                "compression_ratio_mean": float(np.mean(grp["compression_ratio"])),
                "family_recovery_mean": float(np.mean(grp["family_recovery_rate"])),
                "spurious_collapsed_mean": float(np.mean(grp["spurious_collapsed"])),
                "runtime_sec_mean": float(np.mean(grp["runtime_sec"])),
            }
        )
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "summary.csv", index=False)

    overall_rows = []
    for group, task_names in BENCHMARK_GROUPS.items():
        subset = df_summary[df_summary["dataset"].isin(task_names)]
        for method, rows in subset.groupby("method", sort=False):
            overall_rows.append({
                "group": group,
                "method": method,
                "mean_ood_acc": rows["ood_acc_mean"].mean(),
                "mean_ood_auroc": rows["ood_auroc_mean"].mean(),
                "mean_id_acc": rows["id_acc_mean"].mean(),
                "mean_spurious_share": rows["spurious_share_mean"].mean() if group != "Observed" else np.nan,
                "mean_compression_ratio": rows["compression_ratio_mean"].mean(),
                "mean_runtime_ms": rows["runtime_sec_mean"].mean() * 1000.0,
            })
    df_table1 = pd.DataFrame(overall_rows)
    df_table1.to_csv(out_dir / "table1_main_comparison.csv", index=False)

    df_table2 = df_summary[
        df_summary["dataset"].isin(["Synth-Canonical-MVE", "Synth-MixedPolarity-Shift", "Synth-HighDim-BlockShift"])
    ].copy()
    df_table2.to_csv(out_dir / "table2_synthetic_diagnostics.csv", index=False)

    df_ablation_raw = run_ablation_suite(raw_cache)
    df_ablation = (
        df_ablation_raw.groupby(["task", "variant"], sort=False)
        .agg(
            ood_acc_mean=("ood_accuracy", "mean"),
            ood_acc_std=("ood_accuracy", "std"),
            id_acc_mean=("id_accuracy", "mean"),
            id_acc_std=("id_accuracy", "std"),
            ood_auroc_mean=("ood_auroc", "mean"),
            spurious_share_mean=("spurious_weight_share", "mean"),
            family_recovery_mean=("family_recovery_rate", "mean"),
            prototype_count_mean=("prototype_count", "mean"),
        )
        .reset_index()
    )
    df_ablation.to_csv(out_dir / "table3_ablation.csv", index=False)

    df_scale_raw = run_scalability_and_sensitivity()
    df_scale = (
        df_scale_raw.groupby(["sweep_type", "param_value", "method"], sort=False)
        .agg(
            ood_acc_mean=("ood_accuracy", "mean"),
            ood_acc_std=("ood_accuracy", "std"),
            id_acc_mean=("id_accuracy", "mean"),
            ood_auroc_mean=("ood_auroc", "mean"),
            spurious_share_mean=("spurious_weight_share", "mean"),
            prototype_count_mean=("prototype_count", "mean"),
            runtime_sec_mean=("runtime_sec", "mean"),
        )
        .reset_index()
    )
    df_scale.to_csv(out_dir / "table4_scalability_sensitivity.csv", index=False)

    df_stress_raw = run_stress_tests()
    df_stress = (
        df_stress_raw.groupby(["stress_type", "stress_param", "method"], sort=False)
        .agg(
            ood_acc_mean=("ood_accuracy", "mean"),
            ood_acc_std=("ood_accuracy", "std"),
            id_acc_mean=("id_accuracy", "mean"),
            ood_auroc_mean=("ood_auroc", "mean"),
            spurious_share_mean=("spurious_weight_share", "mean"),
        )
        .reset_index()
    )
    df_stress.to_csv(out_dir / "table5_stress_tests.csv", index=False)

    df_case = extract_case_study()
    df_case.to_csv(out_dir / "table6_case_study.csv", index=False)

    run_family_size_controls().to_csv(out_dir / "family_size_controls.csv", index=False)
    run_matched_selection_controls(raw_cache).to_csv(out_dir / "matched_selection_controls.csv", index=False)
    run_exact_copy_diagnostic().to_csv(out_dir / "exact_copy_diagnostic.csv", index=False)
    cap_results, role_results = run_penalty_and_selection_diagnostics(raw_cache)
    cap_results.to_csv(out_dir / "penalty_cap_sensitivity.csv", index=False)
    role_results.to_csv(out_dir / "role_selection_controls.csv", index=False)
    total_time = float(time.perf_counter() - t_start)
    meta = {
        "project_id": "eng104",
        "title": "A Size Prior for Correlation-Family Pooling under Proxy Shift",
        "num_benchmarks": len(benchmark_names),
        "num_methods": len(METHODS),
        "num_seeds": len(SEEDS),
        "total_runs_main": len(df_results),
        "wall_clock_seconds": total_time,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "input_sha256": {
            source.name: sha256(source.read_bytes()).hexdigest()
            for source in (args.compas, args.car, args.wine_red, args.wine_white)
        },
        "headline_metrics": json.loads(df_table1.to_json(orient="records", double_precision=15)),
    }
    (out_dir / "results_summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Completed all experiments in {total_time:.2f}s. Output saved to {out_dir}")
    print("\n--- TABLE 1: GROUP SUMMARY ---")
    print(df_table1.to_string(index=False))
    print("\n--- TABLE 2: CANONICAL MVE & MIXED-POLARITY SUMMARY ---")
    print(
        df_table2[
            ["dataset", "method", "ood_acc_mean", "ood_acc_std", "id_acc_mean", "spurious_share_mean", "family_recovery_mean"]
        ].to_string(index=False)
    )
    print("\n--- TABLE 3: ABLATION SUMMARY ---")
    print(df_ablation.to_string(index=False))


if __name__ == "__main__":
    main()
