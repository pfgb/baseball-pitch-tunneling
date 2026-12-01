from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

# Defining constants

Y_DECISION: float = 23.8
Y_PLATE_FRONT: float = 17.0/12.0
STATCAST_Y_0: float = 50.0

# Functions
def time_to_y(v_y0: ArrayLike, a_y: ArrayLike, y_target: float, y_0: float = STATCAST_Y_0) -> NDArray[np.float64]:
    """
    Solves the quadratic equation (using Citardauq formula for numerical stability) to find the arrival time t_target at depth y_target.
    Returns a NumPy array: vectorized calculation
    """
    # Ensuring they are proper arrays
    v_y0 = np.asarray(v_y0, dtype=np.float64)
    a_y = np.asarray(a_y, dtype=np.float64)

    delta_y = y_0 - y_target
    discriminant = (v_y0 ** 2) - 2 * a_y * delta_y

    # Avoids issues with extreme and unlikely scenarios
    valid = discriminant >= 0
    safe_discriminant = np.where(valid, discriminant, np.nan)
    t_target = (2 * delta_y) / (- v_y0 + np.sqrt(safe_discriminant))

    return t_target

def compute_plane_coordinates(df: pd.DataFrame, y_target: float, y_0: float = STATCAST_Y_0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Given a DataFrame with pitches calculates the (x, z) coordinate at the moment the pitched reached depth y_target
    """
    v_y0 = df["vy0"].to_numpy()
    a_y = df["ay"].to_numpy()
    t_target = time_to_y(v_y0 = v_y0, a_y = a_y, y_target = y_target, y_0 = y_0)

    x_0 = df["release_pos_x"].to_numpy(dtype=np.float64)
    z_0 = df["release_pos_z"].to_numpy(dtype=np.float64)

    v_x0 = df["vx0"].to_numpy(dtype=np.float64)
    v_z0 = df["vz0"].to_numpy(dtype=np.float64)

    a_x = df["ax"].to_numpy(dtype=np.float64)
    a_z = df["az"].to_numpy(dtype=np.float64)    

    x_target = x_0 + v_x0 * t_target + 0.5 * a_x * (t_target ** 2)
    z_target = z_0 + v_z0 * t_target + 0.5 * a_z * (t_target ** 2)
   
    return x_target, z_target

def compute_pitcher_tunnel_metrics(df, min_pitches = 30):
    """
    Given a DataFrame with pitches:
    - Aggregates by pitcher and pitch type (primary and secondary pitches) given a minimum sample size;
    - Calculates the mean locations for each combination;
    - Calculates the pairwise transverse Euclidian distances (in inches) at both Y_DECISION and Y_PLATE_FRONT
    - Calculates the 
    """

    return metrics



