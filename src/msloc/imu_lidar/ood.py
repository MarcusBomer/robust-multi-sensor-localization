"""Feature-space OOD detection for learned fusion fallback."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MahalanobisOOD:
    """Mahalanobis-distance detector fit on training fusion features."""

    mean: np.ndarray
    inv_cov: np.ndarray
    threshold: float

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        *,
        quantile: float = 0.95,
        regularization: float = 1e-6,
    ) -> "MahalanobisOOD":
        """Fit detector and choose threshold from training scores only."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least two samples")
        if not 0.0 < quantile <= 1.0:
            raise ValueError("quantile must be in (0, 1]")

        mean = X.mean(axis=0)
        centered = X - mean
        cov = np.cov(centered, rowvar=False)
        if cov.ndim == 0:
            cov = np.asarray([[float(cov)]], dtype=np.float64)
        cov = np.asarray(cov, dtype=np.float64)
        cov += np.eye(cov.shape[0], dtype=np.float64) * regularization
        inv_cov = np.linalg.pinv(cov)

        detector = cls(mean=mean, inv_cov=inv_cov, threshold=0.0)
        scores = detector.score_many(X)
        threshold = float(np.quantile(scores, quantile))
        return cls(mean=mean, inv_cov=inv_cov, threshold=threshold)

    def score(self, x: np.ndarray) -> float:
        """Return squared Mahalanobis distance for one feature vector."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != self.mean.shape[0]:
            raise ValueError(f"expected feature dimension {self.mean.shape[0]}, got {x.shape[0]}")
        diff = x - self.mean
        return float(diff @ self.inv_cov @ diff)

    def score_many(self, X: np.ndarray) -> np.ndarray:
        """Return squared Mahalanobis distances for a feature matrix."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.mean.shape[0]:
            raise ValueError(f"expected shape (n, {self.mean.shape[0]}), got {X.shape}")
        diff = X - self.mean
        return np.einsum("ij,jk,ik->i", diff, self.inv_cov, diff)

    def is_ood(self, x: np.ndarray) -> bool:
        """Return True when a feature vector lies outside the training threshold."""
        return self.score(x) > self.threshold

    def fallback_mask(self, X: np.ndarray) -> np.ndarray:
        """Return boolean mask selecting samples that should use fallback fusion."""
        return self.score_many(X) > self.threshold
