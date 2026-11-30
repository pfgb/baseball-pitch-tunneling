import numpy as np
import pandas as pd
import pytest

from tunneling.kinematics import(
    Y_DECISION,
    Y_PLATE_FRONT,
    time_to_y,
    compute_plane_coordinates,
    compute_pitcher_tunnel_metrics
)

def test_time_to_y_constant_velocity_no_drag():
    v_y0 = np.array([-130.0])
    a_y = np.array([1e-9])
    t_target = time_to_y(v_y0, a_y, y_target=24.0, y_0=50.0)

    expected_t = (50.0 - 24.0) / 130.0
    assert np.isclose(t[0], expected_t, atol=1e-6)

def test_time_to_y_drag_increases_flight_time():
    # Positive acceleration along the y-axis slows down the ball and increases t_target
    v_y0 = np.array([-135.0])
    t_target_small_drag = time_to_y(v_y0, a_y = np.array([20.0]), y_target=Y_DECISION)
    t_target_large_drag = time_to_y(v_y0, a_y = np.array([35.0]), y_target=Y_DECISION)

    assert (t_target_large_drag[0] > t_target_small_drag[0])

def test_time_to_y_t_target_recovers_y_target():
    # Check if t_target recovers y_target
    v_y0 = np.array([-135.0, -115.0])
    a_y = np.array([20.0, 35.0])
    t_target = time_to_y(v_y0 = v_y0, a_y = a_y, y_target=Y_DECISION, y_0=50.0)
    check_y = 50.0 + v_y0 * t_target + (a_y * t_target ** 2) / 2

    assert np.allclose(check_y, Y_DECISION, atol=1e-6)

def test_compute_plane_coordinates_quadratic_motion():
    # Verify x(t) and z(t) match the kinematic equations at y_target
    df = pd.DataFrame({
            "release_pos_x": [-2.0],
            "v_x0": [5.0],
            "a_x": [-10.0],
            "v_y0": [-130.0],
            "a_y": [25.0],
            "release_pos_z": [6.0],
            "v_z0": [-4.0],
            "a_z": [-20.0],
        })

    y_target = 25.0
    x_out, z_out = compute_plane_coordinates(df, y_target=y_target)

    # Checking it indepedently
    delta = df["v_y0"].to_numpy() ** 2 - df["a_y"].to_numpy() * (50.0 - y_target)
    t_expected = (- df["v_y0"].to_numpy() - np.sqrt(delta)) / df["a_y"].to_numpy()
    x_expected = df["release_pos_x"].to_numpy() + df["v_x0"].to_numpy() * t_expected + 0.5 * df["a_x"].to_numpy() * (t_expected ** 2)
    z_expected = df["release_pos_z"].to_numpy() + df["v_z0"].to_numpy() * t_expected + 0.5 * df["a_z"].to_numpy() * (t_expected ** 2)

    assert np.allclose(x_out, x_expected, atol=1e-6)
    assert np.allclose(z_out, z_expected, atol=1e-6)




def test_environment_and_package_import():
    """Verify that the tunneling package can be imported.  """
    import tunneling

    assert tunneling is not None