from typing import Union

import numpy as np

from sliding_db import SlidingDBProcessor


class SoundPreprocessorSingleChannel:
	def __init__(self, sample_rate: int, short_term: int, long_term: int):
		self.sample_rate = sample_rate
		self.frame_number = 0
		self.db_processor_short_term = SlidingDBProcessor(short_term, sample_rate)
		self.db_processor_long_term = SlidingDBProcessor(long_term, sample_rate)
		self.db_history_short_term = []
		self.db_history_long_term = []
		self.impulse_start_frame: Union[int, None] = None
		"""
		If this is None, then we are currently not in an impulse.
		If this is a number, then it is set to the frame number of the start of the impulse.
		"""

	def feed_frames(self, frames: np.ndarray):
		for frame in frames:
			self.db_processor_short_term.add_frame(frame)
			self.db_processor_long_term.add_frame(frame)
			self.db_history_short_term.append(self.db_processor_short_term.db)
			self.db_history_long_term.append(self.db_processor_long_term.db)
			self.frame_number += 1
			st = self.db_processor_short_term.db
			lt = self.db_processor_long_term.db
			if st > lt:
				if self.impulse_start_frame is None:
					self.impulse_start_frame = self.frame_number
			else:
				self.impulse_start_frame = None

class SoundPreprocessorMultiChannel:
	def __init__(self, sample_rate: int, num_channels: int):
		self.sample_rate = sample_rate
		self.individual_preprocessors = [
			SoundPreprocessorSingleChannel(
				sample_rate,
				10, 25
			)
			for _ in range(num_channels)
		]

	def feed_frames(self, all_frames: np.ndarray):
		for pre, frames in zip(self.individual_preprocessors, all_frames):
			pre.feed_frames(frames)

