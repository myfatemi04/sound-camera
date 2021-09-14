import math

def xyz_to_spherical(xyz: tuple) -> tuple:
	"""
	Converts a position in xyz coordinates to a position in Spherical coordinates.
	"""

	x, y, z = xyz
	r = (x**2 + y**2)**0.5
	theta = math.atan2(y, x)
	phi = math.atan2(r, z)
	rho = (x**2 + y ** 2 + z**2)**0.5
	return (rho, theta, phi)