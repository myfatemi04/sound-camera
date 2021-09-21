import collections
import math

import numpy as np


class SlidingDFTProcessor:
	def __init__(
		self, window_size: int, sample_rate: int,
		frequencies: np.ndarray, intensities: np.ndarray = None,
		phases: np.ndarray = None
	):
		self.window = collections.deque(maxlen=window_size)
		self.window_size = window_size
		self.sample_rate = sample_rate

		if len(frequencies.shape) > 1:
			raise ValueError("frequencies must be a 1D array of output frequencies")

		
		if intensities is None:
			intensities = np.zeros_like(frequencies)
		elif len(intensities.shape) > 1:
			raise ValueError("intensities must be a 1D array of output intensities")

		if phases is None:
			phases = np.zeros_like(intensities)
		elif len(phases.shape) > 1:
			raise ValueError("phases must be a 1D array of output phases")

		if phases.shape != intensities.shape \
			or phases.shape != frequencies.shape \
				or intensities.shape != frequencies.shape:
			raise ValueError(
				"intensities, phases, and frequencies arrarys must have the same length; "
				"they are parallel arrays where each item corresponds to a given frequency"
			)

		self.frequencies = frequencies
		self.intensities = np.copy(intensities)
		self.phases = np.copy(phases)
		self.frame_number = 0

	# dft(frequency) = 1/n * sum(voltage[k] * exp(-2pi*i*frequency*time[k]) for k in range(n))
	# to optimize this, we can use the previous sum instead of recalculating the sum every time we get a frame
	# change in dft(frequency) = 1/n * (new_voltage - old_voltage) * exp(-2pi*i*frequency*time[k])
	def add_frame(self, sample: int):
		self.window.append(sample)
		if len(self.window) < self.window_size:
			return

		newest_voltage = self.window[-1]
		oldest_voltage = self.window[0]

		oldest_frame_number = self.frame_number - self.window_size + 1
		newest_frame_number = self.frame_number

		self.frame_number += 1

		for i, frequency in enumerate(self.frequencies):
			# "rotation" when we were in the oldest frame
			oldest_theta = -2 * math.pi * frequency * oldest_frame_number / self.sample_rate
			# x (real component)
			oldest_intensity = math.cos(oldest_theta) * oldest_voltage
			# y (imaginary component)
			oldest_phase = math.sin(oldest_theta) * oldest_voltage
			# "rotation" of the current frame
			newest_theta = -2 * math.pi * frequency * newest_frame_number / self.sample_rate
			# x (real component)
			newest_intensity = math.cos(newest_theta) * newest_voltage
			# y (imaginary component)
			newest_phase = math.sin(newest_theta) * newest_voltage

			# adjust the "center of mass" accordingly
			self.intensities[i] += (newest_intensity - oldest_intensity) / self.window_size
			self.phases[i] += (newest_phase - oldest_phase) / self.window_size
