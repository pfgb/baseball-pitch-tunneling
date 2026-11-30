
# Defining constants
Y_DECISION = 23.8
Y_PLATE_FRONT = 17.0/12.0

# Functions
def time_to_y(v_y0, a_y, y_target, y_0 = 50.0):
    """
    Solves the quadratic equation to find the arrival time t_target at depth y_target.
    Returns a NumPy array: vectorized calculation
    """

    return t_target # NumPy array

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



