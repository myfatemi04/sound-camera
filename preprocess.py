
from typing import Union

import numpy as np

from sliding_db import SlidingDBProcessor


class SoundPreprocessorSingleChannel:
	def __init__(self, sample_rate: int, db_processor: SlidingDBProcessor, db_jump_minimum: float):
		self.sample_rate = sample_rate
		self.frame_number = 0
		self.db_processor = db_processor
		self.db_jump_minimum = db_jump_minimum
		self.db_stream = [0] * 10
		"""
		This is the maximum amount of time between impulses such that they are interpreted as the same impulse.
		"""
		self.association_period = 0.001 * self.sample_rate
		"""
		If this is None, then we are currently not in an impulse.
		If this is a number, then it is set to the frame number of the start of the impulse.
		"""
		self.impulse_start_frame: Union[int, None] = None

	def feed_frames(self, frames: np.ndarray):
		for frame in frames:
			self.db_processor.add_frame(frame)
			self.frame_number += 1
			# circular buffer
			previous_value = self.db_stream[self.frame_number % 10]
			self.db_stream[self.frame_number % 10] = self.db_processor.db

			db_jump = self.db_processor.db - previous_value
			if db_jump > self.db_jump_minimum:
				if self.impulse_start_frame is None or (self.frame_number - self.impulse_start_frame) > self.association_period:
					self.impulse_start_frame = self.frame_number

class SoundPreprocessorMultiChannel:
	def __init__(self, sample_rate: int, num_channels: int, db_jump_minimum: float):
		self.sample_rate = sample_rate
		self.individual_preprocessors = [
			SoundPreprocessorSingleChannel(
				sample_rate,
				SlidingDBProcessor(100, sample_rate),
				db_jump_minimum
			)
			for _ in range(num_channels)
		]

	def feed_frames(self, all_frames: np.ndarray):
		for pre, frames in zip(self.individual_preprocessors, all_frames):
			pre.feed_frames(frames)

