# Enzyme Kinetics Simulator (Michaelis–Menten)

Simulate v vs [S] datasets with replicates, noise, optional outliers, and fit Km/Vmax via nonlinear least squares.

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e .

python cli.py --Km 20 --Vmax 100 --sigma_rel 0.05 --outlier_prob 0.05 --csv out.csv

streamlit run app_streamlit.py

pip install pytest
pytest -q


---

## `cli.py`
```python
from __future__ import annotations
import argparse

from kinetics_sim.engine import SimConfig, simulate_dataset
from kinetics_sim.fit import fit_mm
from kinetics_sim.io import to_dataframe


def main() -> None:
    p = argparse.ArgumentParser(description="Enzyme kinetics simulator + MM fit")
    p.add_argument("--Km", type=float, default=20.0)
    p.add_argument("--Vmax", type=float, default=100.0)
    p.add_argument("--s_min", type=float, default=0.5)
    p.add_argument("--s_max", type=float, default=200.0)
    p.add_argument("--n_points", type=int, default=12)
    p.add_argument("--replicates", type=int, default=3)
    p.add_argument("--sigma_abs", type=float, default=0.0)
    p.add_argument("--sigma_rel", type=float, default=0.05)
    p.add_argument("--outlier_prob", type=float, default=0.0)
    p.add_argument("--outlier_scale", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clip", action="store_true", help="Fit clipped rates (no negatives).")
    p.add_argument("--csv", type=str, default="", help="Optional path to save CSV.")
    args = p.parse_args()

    cfg = SimConfig(
        Km=args.Km,
        Vmax=args.Vmax,
        s_min=args.s_min,
        s_max=args.s_max,
        n_points=args.n_points,
        replicates=args.replicates,
        sigma_abs=args.sigma_abs,
        sigma_rel=args.sigma_rel,
        outlier_prob=args.outlier_prob,
        outlier_scale=args.outlier_scale,
        seed=args.seed,
    )

    sim = simulate_dataset(cfg)
    v_fit = sim["v_obs_clipped"] if args.clip else sim["v_obs"]

    fit = fit_mm(sim["S"], v_fit, sigma=sim["sigma"])

    print(f"True Km={cfg.Km:.6g}, Vmax={cfg.Vmax:.6g}")
    if fit.success:
        print(
            f"Fit  Km={fit.Km_hat:.6g} (SE={fit.Km_se}), "
            f"Vmax={fit.Vmax_hat:.6g} (SE={fit.Vmax_se})"
        )
    else:
        print(f"Fit failed: {fit.message}")

    df = to_dataframe(sim)
    if args.csv:
        df.to_csv(args.csv, index=False)
        print(f"Saved: {args.csv}")


if __name__ == "__main__":
    main()
# enzyme-kinetics-simulator
Python tool to simulate Michaelis–Menten enzyme kinetics with noise/outliers and fit Km/Vmax with validation tests.
