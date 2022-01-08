from typing import List, Tuple
import numpy as np

from oscilloscope_sample import calculate_sample_rate, read_oscilloscope_csv

# THIS IS NORMALIZED
def calculate_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
	return np.correlate(a, b, mode='full') / (np.linalg.norm(a) * np.linalg.norm(b))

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
			frame_difference_float = (distance_a - distance_b) * self.frames_per_distance
			frame_difference_lower = int(np.floor(frame_difference_float))
			split = frame_difference_float - frame_difference_lower
			xcorr_lower = xcorr[len(xcorr) // 2 + frame_difference_lower]
			xcorr_upper = xcorr[len(xcorr) // 2 + frame_difference_lower + 1]
			# linear interpolation; allows for better gradients
			correlation += (1 - split) * xcorr_lower + split * xcorr_upper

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

	def calculate_gradient(self, x: float, y: float, dx: float = 0.01, dy: float = 0.01):
		x0 = self.calculate_likelihood(x - dx, y)
		x1 = self.calculate_likelihood(x + dx, y)
		y0 = self.calculate_likelihood(x, y - dy)
		y1 = self.calculate_likelihood(x, y + dy)
		return ((x1 - x0) / (2 * dx), (y1 - y0) / (2 * dy))

	def find_closest_max(self, x: float, y: float):
		"""
		gradient ascent!
		calculates the gradient of the likelihood function at a given point.
		"""

		gradient_clip = 1
		lr = 1

		for _ in range(100):
			fx, fy = self.calculate_gradient(x, y)
			fx = np.clip(fx, -gradient_clip, gradient_clip)
			fy = np.clip(fy, -gradient_clip, gradient_clip)
			x += lr * fx
			y += lr * fy
			print("x: {}, y: {}, likelihood: {}".format(x, y, self.calculate_likelihood(x, y)))

		return x, y

	def find_best_angles(self, radius: float):
		prev_likelihood = 0
		angles = []
		best_theta = None
		# go in 360 steps
		for theta in np.linspace(0, 2 * np.pi, 360):
			x = radius * np.cos(theta)
			y = radius * np.sin(theta)
			likelihood = self.calculate_likelihood(x, y)
			if likelihood > prev_likelihood:
				prev_likelihood = likelihood
				best_theta = theta
			elif likelihood < prev_likelihood:
				if best_theta is not None:
					angles.append((best_theta, prev_likelihood))
					best_theta = None
		return angles

def main():
	import matplotlib.pyplot as plt
	import time

	oscope = read_oscilloscope_csv('tek0008ALL.csv')
	# only select data after the threshold was triggered
	# and only select a certain period of that data, too
	oscope = oscope[(0 <= oscope.index) & (oscope.index < 0.01)]
	sr = int(1 / calculate_sample_rate(oscope))
	
	xm = XCorrMap(sr / 343)

	# A C
	# 
	# B
	# where A is the origin.

	a = (0, 0)
	b = (0, +0.1225)
	c = (0.0525, 0)

	a_signal = oscope['CH1'].to_numpy()
	b_signal = oscope['CH2'].to_numpy()
	c_signal = oscope['CH3'].to_numpy()

	print("Signal length:", len(a_signal))

	xcorr_start = time.time()

	xm.add_xcorr(calculate_xcorr(a_signal, b_signal), *a, *b)
	xm.add_xcorr(calculate_xcorr(b_signal, c_signal), *b, *c)
	xm.add_xcorr(calculate_xcorr(c_signal, a_signal), *c, *a)

	canvas_start = time.time()

	width = 500
	height = 500
	canvas = np.ones((height, width))

	for y in range(height):
		for x in range(width):
			canvas[height - y - 1][x] = max(1.0, xm.calculate_likelihood((x - width // 2) / 5, (y - height // 2) / 5))

	end = time.time()

	print("XCorr time:", canvas_start - xcorr_start)
	print("Canvas time:", end - canvas_start)

	print(xm.find_best_angles(10))

	plt.imshow(canvas ** 4)
	plt.show()

if __name__ == '__main__':
	main()
