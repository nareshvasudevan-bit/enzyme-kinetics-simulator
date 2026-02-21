import numpy as np

from kinetics_sim.engine import SimConfig, simulate_dataset
from kinetics_sim.fit import fit_mm


def test_fit_recovers_parameters_reasonably():
    cfg = SimConfig(
        Km=25.0,
        Vmax=120.0,
        s_min=0.5,
        s_max=300.0,
        n_points=14,
        replicates=4,
        sigma_abs=0.0,
        sigma_rel=0.03,
        outlier_prob=0.0,
        seed=42,
    )
    sim = simulate_dataset(cfg)
    fit = fit_mm(sim["S"], sim["v_obs"], sigma=sim["sigma"])

    assert fit.success
    assert np.isfinite(fit.Km_hat) and np.isfinite(fit.Vmax_hat)
    assert abs(fit.Km_hat - cfg.Km) / cfg.Km < 0.15
    assert abs(fit.Vmax_hat - cfg.Vmax) / cfg.Vmax < 0.10
