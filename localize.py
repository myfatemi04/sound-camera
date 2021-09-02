from typing import List, Tuple

from vec import Vector2D


class Microphone:
	position: 'Vector2D'

class DirectionalMicrophone(Microphone):
	forward: 'Vector2D'
	def __init__(self, forward: 'Vector2D'):
		self.forward = forward

class MicrophoneArray:
	microphones: List[Microphone]

def localize(microphones: List[Microphone], intensities: List[float]):
	pass

def localize_two_directional_and_one_omnidirectional(
	directional_microphone_0: DirectionalMicrophone, 
	directional_microphone_1: DirectionalMicrophone,
	omnidirectional_microphone: Microphone, 
	calibrated_intensities: Tuple[float, float, float]
):
	dm_0_intensity, dm_1_intensity, om_intensity = calibrated_intensities

	cos_left_angle = dm_0_intensity / om_intensity
	cos_right_angle = dm_1_intensity / om_intensity
