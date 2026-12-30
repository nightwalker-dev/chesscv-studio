"""Self-calibrating per-square classifier: {empty, white piece, black piece}.

Trained from a frame whose position is KNOWN (the starting position, or any FEN),
so it adapts to the user's pieces, board and lighting without a pre-trained model.
During play it adapts from verified moves, and a global gain term cancels sudden
brightness changes.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .features import D

EMPTY, WHITE, BLACK = 0, 1, 2


def is_dark(s: int) -> bool:
    return (s % 8 + s // 8) % 2 == 0          # a1 is dark


class SquareModel:
    def __init__(self, min_var: np.ndarray | None = None, prior_strength: float = 4.0):
        # stats[square colour (0 light / 1 dark)][state] -> mean, var, n
        self.mu = np.zeros((2, 3, D), np.float64)
        self.var = np.ones((2, 3, D), np.float64) * 400.0
        self.n = np.zeros((2, 3), np.float64)
        self.min_var = np.array([36, 4, 4, 36, 4, 4, 25], np.float64) if min_var is None else min_var
        self.prior_strength = prior_strength
        self.ref_empty_L = np.ones(2) * 100.0
        self.fitted = False

    # -------------------------------------------------------- state snapshot
    def snapshot(self) -> Dict[str, Any]:
        return {
            "mu": self.mu.copy(),
            "var": self.var.copy(),
            "n": self.n.copy(),
            "ref_empty_L": self.ref_empty_L.copy(),
            "fitted": bool(self.fitted),
        }

    def restore(self, snap: Dict[str, Any]) -> None:
        self.mu = snap["mu"].copy()
        self.var = snap["var"].copy()
        self.n = snap["n"].copy()
        self.ref_empty_L = snap["ref_empty_L"].copy()
        self.fitted = bool(snap["fitted"])

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None):
        """X: (64,D) features; labels: (64,) in {EMPTY, WHITE, BLACK}; weights: (64,) in [0,1]."""
        w = np.ones(64) if weights is None else np.asarray(weights, np.float64)
        ok = w > 0.55
        dark = np.array([is_dark(s) for s in range(64)])
        pooled_mu = np.zeros((3, D))
        pooled_var = np.ones((3, D)) * 400.0
        for c in range(3):
            m = ok & (labels == c)
            if m.sum() >= 2:
                pooled_mu[c] = np.average(X[m], axis=0, weights=w[m])
                pooled_var[c] = np.average((X[m] - pooled_mu[c]) ** 2, axis=0, weights=w[m]) + self.min_var
        k = self.prior_strength
        for sc in (0, 1):
            for c in range(3):
                m = ok & (labels == c) & (dark == bool(sc))
                n = float(w[m].sum())
                mean = np.average(X[m], axis=0, weights=w[m]) if n > 0 else pooled_mu[c]
                kk = k * (0.25 if c == EMPTY else 1.0)
                self.mu[sc, c] = (n * mean + kk * pooled_mu[c]) / (n + kk)
                self.n[sc, c] = n
        res = np.zeros(D)
        tot = 0.0
        for s_ in range(64):
            if ok[s_]:
                sc, c = int(dark[s_]), int(labels[s_])
                res += w[s_] * (X[s_] - self.mu[sc, c]) ** 2
                tot += w[s_]
        shared = res / max(tot, 1.0) + self.min_var
        for sc in (0, 1):
            for c in range(3):
                self.var[sc, c] = shared
        for sc in (0, 1):
            self.ref_empty_L[sc] = self.mu[sc, EMPTY, 3] if self.mu[sc, EMPTY, 3] > 1 else 100.0
        self.fitted = True

    def update(self, X, labels, weights, rate: float = 0.15):
        """Exponential adaptation from a VERIFIED position."""
        dark = np.array([is_dark(s) for s in range(64)])
        for s in range(64):
            if weights[s] < 0.8:
                continue
            sc, c = int(dark[s]), int(labels[s])
            d = X[s] - self.mu[sc, c]
            self.mu[sc, c] += rate * d
            self.var[sc, c] = (1 - rate) * self.var[sc, c] + rate * np.maximum(d * d, self.min_var)

    # ---------------------------------------------------------------- gain
    def estimate_gain(self, X: np.ndarray, expected_labels: np.ndarray) -> float:
        """Global brightness ratio now vs. training time, from squares expected to be EMPTY."""
        ratios = []
        for s in range(64):
            if expected_labels[s] == EMPTY:
                ref = self.mu[int(is_dark(s)), EMPTY, 3]
                if ref > 8:
                    ratios.append(X[s, 3] / ref)
        return float(np.clip(np.median(ratios), 0.4, 2.5)) if len(ratios) >= 6 else 1.0

    # ------------------------------------------------------------ inference
    def loglik(self, X: np.ndarray) -> np.ndarray:
        """(64,3) log-likelihood of each state per square (Gaussian, diagonal)."""
        out = np.zeros((64, 3))
        for s in range(64):
            sc = int(is_dark(s))
            for c in range(3):
                v = self.var[sc, c]
                out[s, c] = -0.5 * np.sum((X[s] - self.mu[sc, c]) ** 2 / v + np.log(v))
        return out

    @staticmethod
    def log_posterior(ll: np.ndarray, temperature: float = 3.0) -> np.ndarray:
        """Tempered log-softmax."""
        z = ll / temperature
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
