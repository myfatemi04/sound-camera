from typing import List, Tuple
from dataclasses import dataclass

@dataclass
class Vector3D:
	x: float
	y: float
	z: float

	def __add__(self, other: 'Vector3D'):
		return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)
	
	def __sub__(self, other: 'Vector3D'):
		return Vector3D(self.x + other.x, self.y + other.y, self.z + other.z)

	def __mul__(self, scalar: float):
		return Vector3D(self.x * scalar, self.y * scalar, self.z * scalar)

class Microphone:
	position: Vector3D

class DirectionalMicrophone(Microphone):
	forward: Vector3D
	def __init__(self, forward: Vector3D):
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
