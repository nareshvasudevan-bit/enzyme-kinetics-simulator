from __future__ import annotations
import pandas as pd


def to_dataframe(sim: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "S": sim["S"],
            "v_true": sim["v_true"],
            "v_obs": sim["v_obs"],
            "v_obs_clipped": sim["v_obs_clipped"],
            "sigma": sim["sigma"],
            "is_outlier": sim["is_outlier"],
        }
    )
