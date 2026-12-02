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

def compute_pitcher_tunnel_metrics(df: pd.DataFrame, min_pitches = 30) -> pd.DataFrame:
    """
    Given a DataFrame with pitches:
    - Aggregates by pitcher and pitch type (primary and secondary pitches) given a minimum sample size;
    - Calculates the mean locations for each combination;
    - Calculates the pairwise transverse Euclidian distances (in inches) at both Y_DECISION and Y_PLATE_FRONT
    - Calculates the tunneling ratio: distance at the plate / distance at decision line
    """

    output_columns = [
        "pitcher",
        "player_name",
        "p_throws",
        "primary_pitch",
        "secondary_pitch",
        "primary_count",
        "secondary_count",
        "decision_eucl_in",
        "plate_eucl_in",
        "tunnel_ratio",
    ]

    if df.empty:
        print("df.empty")
        return pd.DataFrame(columns=output_columns)

    work = df.copy()
    work["x_dec"], work["z_dec"] = compute_plane_coordinates(work, y_target=Y_DECISION)
    work["x_plate"], work["z_plate"] = compute_plane_coordinates(work, y_target=Y_PLATE_FRONT)

    grouped = (
        work.groupby(["pitcher", "player_name", "p_throws", "pitch_type"], as_index=False)
        .agg(
            n_pitches = ("pitch_type", "size"),
            mean_x_dec = ("x_dec", "mean"),
            mean_z_dec = ("z_dec", "mean"),
            mean_x_plate = ("x_plate", "mean"),
            mean_z_plate = ("z_plate", "mean")
        )
    )
    qualified = grouped[grouped["n_pitches"] >= min_pitches].copy()

    if qualified.empty:
        print("qualified.empty")
        return pd.DataFrame(columns=output_columns)

    # Sort so the highest-usage pitch type appears first per pitcher (tie-break alphabetically)
    qualified = qualified.sort_values(
        by=["pitcher", "n_pitches", "pitch_type"],
        ascending=[True, False, True]
    )

    records: list[dict[str, object]] = []

    for (pitcher_id, player_name, p_throws), group in qualified.groupby(
        ["pitcher", "player_name", "p_throws"], sort=False
    ):

        if len(group) < 2:
            continue

        primary = group.iloc[0]
        secondaries = group.iloc[1:]

        for _, sec in secondaries.iterrows():
            # In feet
            decision_eucl_ft = np.hypot(sec["mean_x_dec"] - primary["mean_x_dec"], sec["mean_z_dec"] - primary["mean_z_dec"])
            plate_eucl_ft = np.hypot(sec["mean_x_plate"] - primary["mean_x_plate"], sec["mean_z_plate"] - primary["mean_z_plate"])
            # Transforming to inches (1 feet = 12 inches)
            decision_eucl_in = 12 * decision_eucl_ft
            plate_eucl_in = 12 * plate_eucl_ft

            tunnel_ratio = (plate_eucl_in / decision_eucl_in if decision_eucl_in > 0.0 else np.nan)

            records.append({
                        "pitcher": pitcher_id,
                        "player_name": player_name,
                        "p_throws": p_throws,
                        "primary_pitch": primary["pitch_type"],
                        "secondary_pitch": sec["pitch_type"],
                        "primary_count": int(primary["n_pitches"]),
                        "secondary_count": int(sec["n_pitches"]),
                        "decision_eucl_in": decision_eucl_in,
                        "plate_eucl_in": plate_eucl_in,
                        "tunnel_ratio": tunnel_ratio,        
            })

    if not records:
        return pd.DataFrame(columns=output_columns)
            

    return pd.DataFrame(records, columns=output_columns)



