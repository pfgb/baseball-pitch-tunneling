from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

# Defining constants

Y_DECISION: float = 23.8
Y_PLATE_FRONT: float = 17.0/12.0
STATCAST_Y_0: float = 50.0

# Functions
def time_to_y(v_y0: ArrayLike, a_y: ArrayLike, y_target: float, y_0: float = 50.0) -> NDArray[np.float64]:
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

def compute_plane_coordinates(df, y_target, y_0= 50.0):
    """
    Given a DataFrame with pitches calculates the (x, z) coordinate at the moment the pitched reached depth y_target
    """
    
    return df_plane

def compute_pitcher_tunnel_metrics(df, min_pitches = 30):
    """
    Given a DataFrame with pitches:
    - Aggregates by pitcher and pitch type;
    - Calculates the mean locations for each combination;
    - Calculates the pairwise transverse Euclidian distances (in inches) at both Y_DECISION and Y_PLATE_FRONT
    """

    return metrics



