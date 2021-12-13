from typing import List, Tuple
import numpy as np

def calculate_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	return np.correlate(a, b, mode='full')

# for pairs of signals, generates a 2D map that represents likelihood of sound sources

class XCorrMap:
	def __init__(self, frames_per_distance):
		self.xcorrs: List[Tuple[np.ndarray, float, float, float, float]] = []
		self.frames_per_distance = frames_per_distance

	def calculate_likelihood(self, x: float, y: float) -> float:
		"""
		Calculates the likelihood that a sound source is at a given location.
		This works by calculating the expected time delay for each of the microphones
		"""

		correlation = 0

		for (xcorr, ax, ay, bx, by) in self.xcorrs:
			distance_a = np.sqrt((x - ax)**2 + (y - ay)**2)
			distance_b = np.sqrt((x - bx)**2 + (y - by)**2)
			frame_difference = int((distance_a - distance_b) * self.frames_per_distance)
			correlation += xcorr[len(xcorr) // 2 + frame_difference]

		return correlation

	def add_xcorr(self, correlation: np.ndarray, ax: float, ay: float, bx: float, by: float):
		"""
		Given a cross correlation between two signals and the microphone locations of
		each signal, votes for the possible sound source locations.

		Essentially the voting is done with hyperbolas that have foci at the microphones.
		Hyperbolas have a constant distance between each pofloat.
		We parametrize the hyperbolas and render them.

		For a given sound delay D, the equation of the hyperbola is: idk.
		I should go to Osborne office hours to ask about this.

		Maybe instead of adding to the heatmap directly, we can lazily calculate these values.

		We can just store a list of the cross-correlations, and every time we want to check the
		value of part of the heatmap, we can compare the likelihood to the stored xcorrs.
		"""

		self.xcorrs.append((correlation, ax, ay, bx, by))

def main():
	import matplotlib.pyplot as plt

	# speed of sound = 343 m / s
	# frames per second = 44100 Hz
	# frames per distance = 44100 / 343
	
	xm = XCorrMap(44100 / 343)
	
	a = (0, 0)
	b = (1, 0)
	c = (0, 1)

	a_signal = np.zeros((44100,))
	a_signal[:10] = 1

	b_signal = np.zeros((44100,))
	b_signal[10:20] = 1

	c_signal = np.zeros((44100,))
	c_signal[20:30] = 1

	xm.add_xcorr(calculate_xcorr(a_signal, b_signal), *a, *b)
	xm.add_xcorr(calculate_xcorr(a_signal, c_signal), *a, *c)

	canvas = np.zeros((100, 100))

	for y in range(100):
		for x in range(100):
			canvas[y][x] = xm.calculate_likelihood(x - 50, y - 50)
	
	plt.imshow(canvas)
	plt.show()

if __name__ == '__main__':
	main()
