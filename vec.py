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

@dataclass
class Vector2D:
	x: float
	y: float

	def as_tuple(self):
		return (self.x, self.y)

	def __add__(self, other: 'Vector2D'):
		return Vector2D(self.x + other.x, self.y + other.y)
	
	def __sub__(self, other: 'Vector2D'):
		return Vector2D(self.x + other.x, self.y + other.y)

	def __mul__(self, scalar: float):
		return Vector2D(self.x * scalar, self.y * scalar)
	
	def rotate(self, angle: float):
		from math import cos, sin

		x = self.x
		y = self.y
		
		return Vector2D(
			x * cos(angle) - y * sin(angle), 
			x * sin(angle) + y * cos(angle)
		)
