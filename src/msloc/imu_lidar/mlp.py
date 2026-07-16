"""Tiny MLP for adaptive sensor fusion (numpy inference; optional torch mirror)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TinyFusionMLP:
    """Two-layer network producing ``sigmoid(z)`` in ``(0, 1)``."""

    w1: np.ndarray  # (hidden, in_dim)
    b1: np.ndarray  # (hidden,)
    w2: np.ndarray  # (1, hidden)
    b2: float
    feature_clip: float = 1e6

    def _clip_features(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        clip = float(self.feature_clip)
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip), -clip, clip)

    def forward_numpy(self, x: np.ndarray) -> float:
        x = self._clip_features(x).reshape(-1)
        h = np.maximum(0.0, self.w1 @ x + self.b1)
        z = float(np.dot(self.w2.reshape(-1), h) + self.b2)
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0))))

    def forward_torch(self, x: np.ndarray) -> float:
        """Mirror numpy forward using PyTorch if available."""
        import torch

        with torch.no_grad():
            xt = torch.as_tensor(self._clip_features(x), dtype=torch.float64).reshape(-1)
            h = torch.relu(torch.mv(torch.as_tensor(self.w1), xt) + torch.as_tensor(self.b1))
            z = torch.dot(torch.as_tensor(self.w2.reshape(-1)), h) + self.b2
            return float(torch.sigmoid(z).item())

    def to_torch_module(self):
        """Export as a trainable ``torch.nn.Module``."""
        import torch

        class FusionModule(torch.nn.Module):
            def __init__(self, mlp: TinyFusionMLP):
                super().__init__()
                self.fc1 = torch.nn.Linear(mlp.w1.shape[1], mlp.w1.shape[0], dtype=torch.float64)
                self.fc2 = torch.nn.Linear(mlp.w2.shape[1], 1, dtype=torch.float64)
                with torch.no_grad():
                    self.fc1.weight.copy_(torch.as_tensor(mlp.w1))
                    self.fc1.bias.copy_(torch.as_tensor(mlp.b1))
                    self.fc2.weight.copy_(torch.as_tensor(mlp.w2))
                    self.fc2.bias.copy_(torch.as_tensor([mlp.b2]))

            def forward(self, x):
                h = torch.relu(self.fc1(x))
                return torch.sigmoid(self.fc2(h)).squeeze(-1)

        return FusionModule(self)


def default_fusion_mlp(seed: int = 7, *, in_dim: int = 6, hidden: int = 16) -> TinyFusionMLP:
    """Deterministic random weights (inference-only placeholder for coursework demos)."""
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((hidden, in_dim)) * 0.25
    b1 = rng.standard_normal(hidden) * 0.05
    w2 = rng.standard_normal((1, hidden)) * 0.35
    b2 = float(rng.standard_normal() * 0.05)
    return TinyFusionMLP(w1=w1, b1=b1, b2=b2, w2=w2)


def compute_optimal_alpha(
    t_imu: np.ndarray,
    t_icp: np.ndarray,
    t_gt: np.ndarray,
    *,
    eps: float = 1e-9,
) -> float:
    """Closed-form optimal blend weight minimising ``||t_blend − t_gt||``.

    ``t_blend = (1−α)·t_imu + α·t_icp`` → solve for α, clamp to [0, 1].
    """
    d = t_icp - t_imu
    d_sq = float(np.dot(d, d))
    if d_sq < eps:
        return 0.5  # both estimates coincide — any α is equivalent
    alpha = float(np.dot(t_gt - t_imu, d) / d_sq)
    return float(np.clip(alpha, 0.0, 1.0))


def collect_training_samples(
    t_imu_list: list[np.ndarray],
    t_icp_list: list[np.ndarray],
    t_gt_list: list[np.ndarray],
    features_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Build (features, optimal_alpha) arrays for supervised training."""
    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    for t_imu, t_icp, t_gt, feats in zip(t_imu_list, t_icp_list, t_gt_list, features_list):
        alpha = compute_optimal_alpha(t_imu, t_icp, t_gt)
        X_rows.append(feats)
        y_rows.append(alpha)
    return np.stack(X_rows, axis=0), np.asarray(y_rows, dtype=np.float64)


def train_fusion_mlp(
    X: np.ndarray,
    y: np.ndarray,
    *,
    hidden: int = 16,
    seed: int = 42,
    epochs: int = 2000,
    lr: float = 0.01,
    verbose: bool = True,
) -> TinyFusionMLP:
    """Train a ``TinyFusionMLP`` using a small NumPy Adam optimizer.

    Returns a numpy-compatible ``TinyFusionMLP`` with trained weights.
    """
    rng = np.random.default_rng(seed)
    in_dim = X.shape[1]
    # Xavier-like init
    w1 = rng.standard_normal((hidden, in_dim)) * np.sqrt(2.0 / (in_dim + hidden))
    b1 = np.zeros(hidden)
    w2 = rng.standard_normal((1, hidden)) * np.sqrt(2.0 / (hidden + 1))
    b2 = np.asarray(0.0, dtype=np.float64)

    feature_clip = 1e6
    X = np.asarray(X, dtype=np.float64)
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=feature_clip, neginf=-feature_clip), -feature_clip, feature_clip)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = max(X.shape[0], 1)
    param_clip = 1e6
    grad_clip = 1e6

    def sanitize_in_place(param: np.ndarray) -> None:
        param[...] = np.clip(
            np.nan_to_num(param, nan=0.0, posinf=param_clip, neginf=-param_clip),
            -param_clip,
            param_clip,
        )

    def predict() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sanitize_in_place(w1)
        sanitize_in_place(b1)
        sanitize_in_place(w2)
        sanitize_in_place(b2)
        z1 = np.einsum("nd,hd->nh", X, w1, optimize=False) + b1
        z1 = np.clip(np.nan_to_num(z1, nan=0.0, posinf=param_clip, neginf=-param_clip), -param_clip, param_clip)
        h = np.maximum(0.0, z1)
        z2 = np.einsum("nh,oh->no", h, w2, optimize=False) + float(b2)
        z2 = np.nan_to_num(z2, nan=0.0, posinf=param_clip, neginf=-param_clip)
        pred = (1.0 / (1.0 + np.exp(-np.clip(z2, -60.0, 60.0)))).ravel()
        return pred, h, z1

    pred0, _, _ = predict()
    if verbose:
        print(f"  initial loss = {float(np.mean((pred0 - y) ** 2)):.6f}")

    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, max(int(epochs), 1) + 1):
        pred, h, z1 = predict()
        dloss = (2.0 / n) * (pred - y)
        dz2 = dloss * pred * (1.0 - pred)
        gw2 = np.einsum("n,nh->h", dz2, h, optimize=False).reshape(1, -1)
        gb2 = np.asarray(np.sum(dz2), dtype=np.float64)
        dh = dz2.reshape(-1, 1) @ w2
        dz1 = dh * (z1 > 0.0)
        gw1 = np.einsum("nh,nd->hd", dz1, X, optimize=False)
        gb1 = np.sum(dz1, axis=0)
        grads = [
            np.clip(np.nan_to_num(grad, nan=0.0, posinf=grad_clip, neginf=-grad_clip), -grad_clip, grad_clip)
            for grad in (gw1, gb1, gw2, gb2)
        ]

        for i, grad in enumerate(grads):
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad
            v[i] = beta2 * v[i] + (1.0 - beta2) * (grad * grad)
            m_hat = m[i] / (1.0 - beta1 ** step)
            v_hat = v[i] / (1.0 - beta2 ** step)
            params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)
            sanitize_in_place(params[i])

    mlp = TinyFusionMLP(w1=w1, b1=b1, w2=w2, b2=float(b2), feature_clip=feature_clip)

    if verbose:
        pred, _, _ = predict()
        final_loss = float(np.mean((pred - y) ** 2))
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        print(f"  final loss = {final_loss:.6f}  rmse = {rmse:.4f}")

    return mlp


def fusion_features(
    *,
    t_imu: np.ndarray,
    t_icp: np.ndarray,
    icp_rmse: float,
    gyro_norm: float,
    vel_norm: float,
    dt: float,
) -> np.ndarray:
    """Hand-crafted normalized features for the fusion head."""
    ti = float(np.linalg.norm(t_imu))
    tc = float(np.linalg.norm(t_icp))
    inv_dt = 1.0 / max(dt, 1e-3)
    return np.asarray(
        [
            ti * inv_dt,
            tc * inv_dt,
            float(icp_rmse),
            float(gyro_norm),
            float(vel_norm),
            float(dt),
        ],
        dtype=np.float64,
    )


def analytical_fusion_alpha(
    icp_rmse: float,
    *,
    rmse_low: float = 0.1,
    rmse_high: float = 0.5,
    t_imu: np.ndarray | None = None,
    t_icp: np.ndarray | None = None,
) -> float:
    """Rule-based alpha: trust ICP when residuals are low AND IMU/ICP agree.

    Returns alpha in [0, 1] where 1 = full ICP, 0 = full IMU.
    """
    rmse_quality = 1.0 - np.clip((icp_rmse - rmse_low) / (rmse_high - rmse_low), 0.0, 1.0)

    if t_imu is not None and t_icp is not None:
        ti_norm = float(np.linalg.norm(t_imu))
        disagreement = float(np.linalg.norm(t_icp - t_imu))
        max_disp = max(ti_norm, 0.01)  # avoid div by zero for stationary frames
        agreement = 1.0 - np.clip(disagreement / max_disp, 0.0, 1.0)
        return float(rmse_quality * agreement)

    return float(rmse_quality)


def blend_SE3(
    *,
    R_imu: np.ndarray,
    t_imu: np.ndarray,
    R_icp: np.ndarray,
    t_icp: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend translations linearly; interpolate rotation geodesically toward ICP."""
    return blend_SE3_split(
        R_imu=R_imu,
        t_imu=t_imu,
        R_icp=R_icp,
        t_icp=t_icp,
        alpha_translation=alpha,
        alpha_rotation=alpha,
    )


def blend_SE3_split(
    *,
    R_imu: np.ndarray,
    t_imu: np.ndarray,
    R_icp: np.ndarray,
    t_icp: np.ndarray,
    alpha_translation: float,
    alpha_rotation: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend SE(3) with separate translation and rotation trust weights.

    ``alpha_translation`` and ``alpha_rotation`` both follow the existing
    convention: 0 trusts the navigation prior, 1 trusts the LiDAR/KISS branch.
    Keeping this as a sibling of :func:`blend_SE3` preserves old scalar-alpha
    callers while allowing DA-OGF to express degradation-specific trust.
    """
    from .rotation import matrix_to_rotvec, rotvec_to_matrix

    alpha_t = float(np.clip(alpha_translation, 0.0, 1.0))
    alpha_r = float(np.clip(alpha_rotation, 0.0, 1.0))
    t = (1.0 - alpha_t) * np.asarray(t_imu, dtype=np.float64) + alpha_t * np.asarray(t_icp, dtype=np.float64)
    delta = matrix_to_rotvec(np.asarray(R_imu, dtype=np.float64).T @ np.asarray(R_icp, dtype=np.float64))
    r_blend = np.asarray(R_imu, dtype=np.float64) @ rotvec_to_matrix(alpha_r * delta)
    return r_blend, t
