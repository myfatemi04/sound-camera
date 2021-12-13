import numpy as np

def calculate_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	return np.correlate(a, b, mode='full')

# for pairs of signals, generates a 2D map that represents likelihood of sound sources

class XCorrMap:
	def __init__(self, height, width):
		self.xcorr_map = np.zeros((height, width))

	def add_xcorr(self, correlation: np.ndarray, ax: int, ay: int, bx: int, by: int):
		"""
		Given a cross correlation between two signals and the microphone locations of
		each signal, votes for the possible sound source locations.

		Essentially the voting is done with hyperbolas that have foci at the microphones.
		Hyperbolas have a constant distance between each point.
		We parametrize the hyperbolas and render them.

		For a given sound delay D, the equation of the hyperbola is: idk.
		I should go to Osborne office hours to ask about this.
		"""
		center_idx = len(correlation) // 2