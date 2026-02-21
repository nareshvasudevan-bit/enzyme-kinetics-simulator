from __future__ import annotations

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from kinetics_sim.engine import SimConfig, simulate_dataset
from kinetics_sim.fit import fit_mm
from kinetics_sim.io import to_dataframe


st.set_page_config(page_title="Enzyme Kinetics Simulator", layout="wide")
st.title("Enzyme Kinetics Simulator (Michaelis–Menten)")

with st.sidebar:
    st.header("Parameters")
    Km = st.number_input("Km", min_value=1e-9, value=20.0, format="%.6g")
    Vmax = st.number_input("Vmax", min_value=1e-9, value=100.0, format="%.6g")

    st.subheader("Substrate grid")
    s_min = st.number_input("S min", min_value=1e-9, value=0.5, format="%.6g")
    s_max = st.number_input("S max", min_value=1e-9, value=200.0, format="%.6g")
    n_points = st.slider("Points", 3, 50, 12)
    replicates = st.slider("Replicates per [S]", 1, 20, 3)

    st.subheader("Noise model")
    sigma_abs = st.number_input("sigma_abs", min_value=0.0, value=0.0, format="%.6g")
    sigma_rel = st.number_input("sigma_rel (fraction of v)", min_value=0.0, value=0.05, format="%.6g")

    st.subheader("Outliers")
    outlier_prob = st.slider("Outlier probability", 0.0, 0.5, 0.0, 0.01)
    outlier_scale = st.slider("Outlier scale", 1.0, 10.0, 4.0, 0.5)

    st.subheader("Reproducibility")
    seed = st.number_input("Seed", min_value=0, value=0, step=1)
    fit_clipped = st.checkbox("Fit clipped rates (no negatives)", value=False)

cfg = SimConfig(
    Km=Km,
    Vmax=Vmax,
    s_min=s_min,
    s_max=s_max,
    n_points=int(n_points),
    replicates=int(replicates),
    sigma_abs=sigma_abs,
    sigma_rel=sigma_rel,
    outlier_prob=float(outlier_prob),
    outlier_scale=float(outlier_scale),
    seed=int(seed),
)

sim = simulate_dataset(cfg)
v_fit = sim["v_obs_clipped"] if fit_clipped else sim["v_obs"]
fit = fit_mm(sim["S"], v_fit, sigma=sim["sigma"])

c1, c2 = st.columns([2, 1], gap="large")

with c1:
    fig = plt.figure()
    ax = plt.gca()

    ax.scatter(sim["S"], v_fit, label="observed")

    Sgrid = np.geomspace(cfg.s_min, cfg.s_max, 300)
    v_true_grid = (cfg.Vmax * Sgrid) / (cfg.Km + Sgrid)
    ax.plot(Sgrid, v_true_grid, label="true")

    if fit.success:
        v_fit_grid = (fit.Vmax_hat * Sgrid) / (fit.Km_hat + Sgrid)
        ax.plot(Sgrid, v_fit_grid, label="fit")

    ax.set_xscale("log")
    ax.set_xlabel("[S]")
    ax.set_ylabel("v")
    ax.legend()
    st.pyplot(fig)

with c2:
    st.subheader("Fit results")
    st.write(f"**True** Km = {cfg.Km:.6g}, Vmax = {cfg.Vmax:.6g}")

    if fit.success:
        st.success("Fit succeeded")
        st.write(f"**Estimated** Km = {fit.Km_hat:.6g}")
        st.write(f"**Estimated** Vmax = {fit.Vmax_hat:.6g}")
        if fit.Km_se is not None:
            st.write(f"SE(Km) = {fit.Km_se:.3g}")
            st.write(f"SE(Vmax) = {fit.Vmax_se:.3g}")
    else:
        st.error(f"Fit failed: {fit.message}")

    st.subheader("Data")
    df = to_dataframe(sim)
    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "simulated_kinetics.csv", "text/csv")
