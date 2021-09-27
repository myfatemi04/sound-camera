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

		self.frequencies: np.ndarray = frequencies
		self.reals: np.ndarray = np.copy(intensities)
		self.imaginaries: np.ndarray = np.copy(phases)
		self.frame_number: int = 0

	# dft(frequency) = 1/n * sum(voltage[k] * exp(-2pi*i*frequency*time[k]) for k in range(n))
	# to optimize this, we can use the previous sum instead of recalculating the sum every time we get a frame
	# change in dft(frequency) = 1/n * (new_voltage - old_voltage) * exp(-2pi*i*frequency*time[k])
	def add_frame(self, sample: int):
		self.window.append(sample)
		self.frame_number += 1

		newest_voltage = self.window[-1]
		newest_frame_number = self.frame_number
		
		# calculate the adjustment of the "center of mass" from the new sample

		# "rotation" of the current frame
		newest_thetas = -2 * np.pi * (newest_frame_number / self.sample_rate) * self.frequencies
		# x (real component)
		newest_real = np.cos(newest_thetas) * newest_voltage
		# y (imaginary component)
		newest_imag = np.sin(newest_thetas) * newest_voltage

		self.reals += newest_real / self.window_size
		self.imaginaries += newest_imag / self.window_size
		
		# Check if we have enough signals
		if len(self.window) >= self.window_size:
			# Remove the dropped sample

			oldest_voltage = self.window[0]
			oldest_frame_number = self.frame_number - self.window_size + 1

			# "rotation" when we were in the oldest frame
			oldest_thetas = -2 * np.pi * (oldest_frame_number / self.sample_rate) * self.frequencies
			# x (real component)
			oldest_real = np.cos(oldest_thetas) * oldest_voltage
			# y (imaginary component)
			oldest_imag = np.sin(oldest_thetas) * oldest_voltage

			self.reals -= oldest_real / self.window_size
			self.imaginaries -= oldest_imag / self.window_size			

