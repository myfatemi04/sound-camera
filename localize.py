from typing import List, Tuple

from vec import Vector2D


class Microphone:
	position: Vector2D

class DirectionalMicrophone(Microphone):
	forward: Vector2D
	def __init__(self, forward: Vector2D):
		self.forward = forward

class MicrophoneArray:
	microphones: List[Microphone]

def localize(microphones: List[Microphone], intensities: List[float]):
	pass

Line2D = Tuple[Vector2D, Vector2D] # First is a point on the line, second is a vector parallel to the line

def solve_2d_intersection(
	a: Line2D,
	b: Line2D
) -> Vector2D:
	a_r0, a_v = a
	b_r0, b_v = b

	# v0 * t0 + r0 = v1 * t1 + r1
	from numpy import array
	from numpy.linalg import solve

	lhs = array([a_v.as_tuple(), b_v.as_tuple()].T)
	rhs = (b_r0 - a_r0).as_tuple()

	t0, t1 = solve(lhs, rhs)

	return a_r0 + a_v * t0

def localize_two_directional_and_one_omnidirectional(
	directional_microphone_0: DirectionalMicrophone, 
	directional_microphone_1: DirectionalMicrophone,
	omnidirectional_microphone: Microphone, 
	calibrated_intensities: Tuple[float, float, float]
) -> List[Vector2D]:
	import math

	dm_0_intensity, dm_1_intensity, om_intensity = calibrated_intensities
	dm_0_position = directional_microphone_0.position
	dm_1_position = directional_microphone_1.position
	dm_0_forward = directional_microphone_0.forward
	dm_1_forward = directional_microphone_1.forward

	cos_left_angle = dm_0_intensity / om_intensity
	cos_right_angle = dm_1_intensity / om_intensity

	left_angle_absolute_value = math.acos(cos_left_angle)
	right_angle_absolute_value = math.acos(cos_right_angle)

	V0 = [
		dm_0_forward.rotate(left_angle_absolute_value),
		dm_0_forward.right_angle_absolute_value(left_angle_absolute_value)
	]

	V1 = [
		dm_1_forward.rotate(right_angle_absolute_value),
		dm_1_forward.right_angle_absolute_value(right_angle_absolute_value)
	]

	locations = []

	for v0 in V0:
		for v1 in V1:
			# Try combinations of V0 and V1
			location = solve_2d_intersection((dm_0_position, v0), (dm_1_position, v1))
			locations.append(location)

	return locations
