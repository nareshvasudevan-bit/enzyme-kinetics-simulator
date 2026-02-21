from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import curve_fit

from .engine import mm_rate


@dataclass(frozen=True)
class FitResult:
    Km_hat: float
    Vmax_hat: float
    Km_se: float | None
    Vmax_se: float | None
    cov: np.ndarray | None
    success: bool
    message: str


def _mm_model(S, Km, Vmax):
    return mm_rate(S, Km, Vmax)


def fit_mm(
    S: np.ndarray,
    v: np.ndarray,
    sigma: np.ndarray | None = None,
    bounds: tuple[tuple[float, float], tuple[float, float]] = ((1e-9, 1e-9), (np.inf, np.inf)),
) -> FitResult:
    S = np.asarray(S, dtype=float)
    v = np.asarray(v, dtype=float)

    if S.shape != v.shape:
        raise ValueError("S and v must have the same shape.")
    if np.any(S <= 0):
        raise ValueError("All substrate concentrations must be > 0 for this fitter.")
    if np.any(~np.isfinite(v)) or np.any(~np.isfinite(S)):
        raise ValueError("S and v must be finite.")

    Vmax0 = float(np.nanpercentile(v, 95))
    Vmax0 = max(Vmax0, 1e-6)
    Km0 = float(np.median(S))

    try:
        popt, pcov = curve_fit(
            _mm_model,
            S,
            v,
            p0=(Km0, Vmax0),
            sigma=sigma,
            absolute_sigma=(sigma is not None),
            bounds=bounds,
            maxfev=20000,
        )
        Km_hat, Vmax_hat = map(float, popt)

        Km_se = Vmax_se = None
        if pcov is not None and np.all(np.isfinite(pcov)):
            se = np.sqrt(np.diag(pcov))
            Km_se, Vmax_se = float(se[0]), float(se[1])

        return FitResult(Km_hat, Vmax_hat, Km_se, Vmax_se, pcov, True, "ok")
    except Exception as e:
        return FitResult(np.nan, np.nan, None, None, None, False, f"{type(e).__name__}: {e}")
