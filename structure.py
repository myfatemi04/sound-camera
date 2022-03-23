import numpy as np

mic_locations_old = (
    (-0.0232, 0.0401, 0.0),
    (-0.0463, 0, 0),
    (-0.0232, -0.0401, 0.0),
    (0.0232, -0.0401, 0.0),
    (0.0463, 0, 0),
    (0.0232, 0.0401, 0.0),
)

mic_locations = (
    (-0.0232, -0.0401, 0.0),
    (+0.0232, -0.0401, 0.0),
    (+0.0463, 0, 0),
    (+0.0232, +0.0401, 0.0),
    (-0.0232, +0.0401, 0.0),
    (-0.0463, 0, 0),
)

# rotate each location by 30 deg ccw.
mic_locations = tuple(
    ((x * np.cos(-np.pi / 6) + y * np.sin(-np.pi / 6)),
     (x * -np.sin(-np.pi / 6) + y * np.cos(-np.pi / 6)), z)
    for x, y, z in mic_locations
)

pairs_0 = set((
    (0, 3),
    (1, 4),
    (2, 5),
    (0, 2),
    (0, 4),
    (2, 4),
    (1, 3),
    (1, 5),
    (3, 5),
))

pairs = set((
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 4),
    (3, 5),
    (4, 5),
))


def get_sample_locations(theta_granularity, phi_granularity, include_only_top_hemisphere=True):
    """
    Chooses the places to check for a sound.
    """

    radius = 1
    theta_step = np.pi / theta_granularity
    phi_step = (2 * np.pi) / phi_granularity

    xyz_coordinates = []

    for theta in np.arange(0, (np.pi / 2 if include_only_top_hemisphere else np.pi) + theta_step, theta_step):
        for phi in np.arange(0, 2 * np.pi, phi_step):
            xyz_coordinates.append((
                radius * np.sin(theta) * np.cos(phi),
                radius * np.sin(theta) * np.sin(phi),
                radius * np.cos(theta)
            ))

            if theta == 0 or theta == np.pi:
                break

    return xyz_coordinates
