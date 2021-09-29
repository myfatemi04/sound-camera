import math

import numpy as np


class SlidingDBProcessor:
	def __init__(
		self, window_size: int, sample_rate: int
	):
		self.window = [0] * window_size
		self.window_size = window_size
		self.sample_rate = sample_rate

		self.frame_number: int = 0
		self.power = 0.0

	@property
	def db(self):
		return 10 * math.log10(self.power)

	# decibels = mean(samples[a:b] ** 2)
	def add_frame(self, newest_voltage: int):
		oldest_voltage = self.window[self.frame_number % 10]
		self.window[self.frame_number % 10] = newest_voltage

		self.frame_number += 1

		# Remove the dropped sample
		self.power += (newest_voltage ** 2 - oldest_voltage ** 2) / self.window_size
