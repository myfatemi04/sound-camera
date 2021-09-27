import collections
import math

import numpy as np


class SlidingDBProcessor:
	def __init__(
		self, window_size: int, sample_rate: int
	):
		self.window = collections.deque(maxlen=window_size)
		self.window_size = window_size
		self.sample_rate = sample_rate

		self.frame_number: int = 0
		self.power = 0.0

	@property
	def db(self):
		return 10 * math.log10(self.power)

	# decibels = mean(samples[a:b] ** 2)
	def add_frame(self, sample: int):
		self.window.append(sample)
		self.frame_number += 1

		newest_voltage = self.window[-1]
		newest_frame_number = self.frame_number
		newest_power = newest_voltage ** 2

		self.power += newest_power / self.window_size

		# Check if we have enough signals
		if self.frame_number >= self.window_size:
			# Remove the dropped sample
			oldest_voltage = self.window[-self.window_size]
			oldest_frame_number = self.frame_number - self.window_size + 1
			oldest_power = oldest_voltage ** 2

			self.power -= oldest_power / self.window_size

			if 10 * np.log10(self.power) < -90:
				print(self.frame_number, "POWER VERY LOW", newest_power, oldest_power)
