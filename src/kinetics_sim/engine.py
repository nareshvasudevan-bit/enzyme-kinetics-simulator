from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def mm_rate(S: np.ndarray, Km: float, Vmax: float) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    Km = float(Km)
    Vmax = float(Vmax)
    if Km <= 0 or Vmax <= 0:
        raise ValueError("Km and Vmax must be > 0.")
    return (Vmax * S) / (Km + S)


@dataclass(frozen=True)
class SimConfig:
    Km: float = 20.0
    Vmax: float = 100.0
    s_min: float = 0.5
    s_max: float = 200.0
    n_points: int = 12
    replicates: int = 3

    # noise model: v_obs = v_true + Normal(0, sigma_abs + sigma_rel*v_true)
    sigma_abs: float = 0.0
    sigma_rel: float = 0.05

    # outliers
    outlier_prob: float = 0.0
    outlier_scale: float = 4.0  # multiplies noise sigma

    seed: int | None = 0


def simulate_dataset(cfg: SimConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)

    if cfg.s_min <= 0 or cfg.s_max <= cfg.s_min:
        raise ValueError("Require 0 < s_min < s_max.")
    if cfg.n_points < 3:
        raise ValueError("n_points should be >= 3.")
    if cfg.replicates < 1:
        raise ValueError("replicates should be >= 1.")
    if cfg.sigma_abs < 0 or cfg.sigma_rel < 0:
        raise ValueError("sigma_abs/sigma_rel must be >= 0.")
    if not (0.0 <= cfg.outlier_prob <= 1.0):
        raise ValueError("outlier_prob must be between 0 and 1.")

    S_unique = np.geomspace(cfg.s_min, cfg.s_max, cfg.n_points)
    S = np.repeat(S_unique, cfg.replicates)

    v_true = mm_rate(S, cfg.Km, cfg.Vmax)
    sigma = cfg.sigma_abs + cfg.sigma_rel * v_true

    noise = rng.normal(0.0, sigma, size=v_true.shape)

    is_outlier = rng.random(v_true.shape) < cfg.outlier_prob
    if np.any(is_outlier):
        noise[is_outlier] += rng.normal(0.0, cfg.outlier_scale * sigma[is_outlier])

    v_obs = v_true + noise
    v_obs_clipped = np.maximum(v_obs, 0.0)

    return {
        "S_unique": S_unique,
        "S": S,
        "v_true": v_true,
        "v_obs": v_obs,
        "v_obs_clipped": v_obs_clipped,
        "sigma": sigma,
        "is_outlier": is_outlier,
        "cfg": cfg,
    }
