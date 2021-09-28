from preprocess import SoundPreprocessorMultiChannel
from typing import List

import numpy as np


class SoundPreprocessorMultiChannelTestDataGenerator:
	"""
	Class used for generating test data for the SoundPreprocessorMultiChannel class.
	"""

	def __init__(self, sample_rate: int, delays: List[int]):
		self.sample_rate = sample_rate
		self.delays = delays
		self.frame_number = 0
		self.channel_count = len(delays)
		
	def generate(self, frame_count: int):
		# shape: (frame_count,)
		frame_numbers = np.arange(self.frame_number, self.frame_number + frame_count)
		# shape: (frame_count,)
		timestamps = frame_numbers / self.sample_rate
		# shape: (channel_count, frame_count)
		adjusted_timestamps = np.array([
			timestamps - self.delays[channel_number]
			for channel_number in range(self.channel_count)
		])
		self.frame_number += frame_count

		# shape: (channel_count, frame_count)
		result = np.sin(2 * np.pi * adjusted_timestamps)
		return result

def test_preprocessor():
	pre = SoundPreprocessorMultiChannel(16000, 8, 0.5)
	gen = SoundPreprocessorMultiChannelTestDataGenerator(16000, [
		0.0001,
		0.0002,
		0.0003,
		0.0004,
		0.0005,
		0.0006,
		0.0007,
		0.0008
	])

	data = gen.generate(10000)
	pre.feed_frames(data)

	start_frames = np.array([p.impulse_start_frame for p in pre.individual_preprocessors])
	print((start_frames - min(start_frames)) / 16000)
	
	# result:
	# 0.0000
	# 0.0001
	# 0.00018
	# 0.0003
	# 0.00043
	# 0.0005
	# 0.0006
	# 0.00068
	# Overall, decent accuracy!

if __name__ == "__main__":
	test_preprocessor()
