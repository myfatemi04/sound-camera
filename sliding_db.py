from circular import Circular
import math


class SlidingDBProcessor:
	def __init__(
		self, window_size: int, sample_rate: int, reference_power = 1e-12
	):
		self.window = Circular(window_size)
		self.window_size = window_size
		self.sample_rate = sample_rate

		self.frame_number: int = 0
		self.power = 0.0
		self.reference_power = reference_power

	@property
	def db(self):
		return 10 * math.log10(self.power / self.reference_power)

	# decibels = mean(samples[a:b] ** 2)
	def add_frame(self, newest_voltage: int):
		oldest_voltage = \
		self.window.add(newest_voltage)

		self.frame_number += 1

		# self.power = self.window.max_amplitude()
		# Remove the dropped sample
		self.power += (newest_voltage ** 2 - oldest_voltage ** 2) / self.window_size
