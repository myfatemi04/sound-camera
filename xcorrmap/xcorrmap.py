from typing import List, Tuple
import numpy as np

from oscilloscope_sample import calculate_sample_rate, read_oscilloscope_csv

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
	# from simsnd import Scene
	# from scipy.io import wavfile

	# sr, signal = wavfile.read('test.wav')

	# # speed of sound = 343 m / s
	# # frames per second = 44100 Hz
	# # frames per distance = 44100 / 343

	# # A bunch of simulated sound source generators
	# sound_sources = [
	# 	(-10, -5, lambda t: signal[t] if t > 0 else 0),
	# 	(-10, 5, lambda t: signal[t] if t > 0 else 0),
	# 	(10, 5, lambda t: signal[t] if t > 0 else 0),
	# ]

	# scene = Scene(sound_sources, sr / 343)

	oscope = read_oscilloscope_csv('oscope0.csv')
	# only select data after the threshold was triggered
	# and only select a certain period of that data, too
	oscope = oscope[(0 <= oscope.index) & (oscope.index < 0.01)]
	sr = int(1 / calculate_sample_rate(oscope))
	
	xm = XCorrMap(sr / 343)

	a = (0, 0)
	b = (0.07, 0)
	c = (0, -0.12)

	# scale = 0.25
	
	# a = (-scale, -scale)
	# b = (scale, -scale)
	# c = (0, scale)
	# d = (0, 0)

	start = sr * 1
	end = start + sr * 1

	a_signal = oscope['CH1'].to_numpy()
	b_signal = oscope['CH2'].to_numpy()
	c_signal = oscope['CH3'].to_numpy()

	print(len(a_signal))

	# a_signal = scene.record(*a, start, end)
	# b_signal = scene.record(*b, start, end)
	# c_signal = scene.record(*c, start, end)

	xm.add_xcorr(calculate_xcorr(a_signal, b_signal), *a, *b)
	xm.add_xcorr(calculate_xcorr(b_signal, c_signal), *b, *c)

	width = 500
	height = 500
	canvas = np.ones((height, width))

	for y in range(width):
		for x in range(height):
			canvas[y][x] = max(1.0, xm.calculate_likelihood((x - width // 2) / 5, (y - height // 2) / 5))

	# for (x, y, _) in sound_sources:
	# 	canvas[y + width // 2][x + height // 2] = 1
	
	plt.imshow(canvas ** 4)
	plt.show()

if __name__ == '__main__':
	main()
