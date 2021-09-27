from typing import Union
from sliding_db import SlidingDBProcessor
import numpy as np

from spectrometer import Spectrometer


class SoundPreprocessorSingleChannel:
	def __init__(self, sample_rate: int, db_processor: SlidingDBProcessor, db_threshold: float):
		self.sample_rate = sample_rate
		self.db_processor = db_processor
		self.frame_number = 0
		self.db_threshold = db_threshold
		"""
		If this is None, then we are currently not in an impulse.
		If this is a number, then it is set to the frame number of the start of the impulse.
		"""
		self.impulse_start_frame: Union[int, None] = None

	def feed_frames(self, frames: np.ndarray):
		for frame in frames:
			self.db_processor.add_sample(frame)
			self.frame_number += 1
			in_impulse = self.db_processor.db > self.db_threshold
			
			if in_impulse and self.impulse_start_frame is None:
				self.impulse_start_frame = self.frame_number
			elif not in_impulse and self.impulse_start_frame is not None:
				self.impulse_start_frame = None

class SoundPreprocessorMultiChannel:
	def __init__(self, spectrometer: Spectrometer, num_channels: int):
		self.individual_preprocessors = [SoundPreprocessorSingleChannel(spectrometer) for _ in range(num_channels)]

	def feed_frames(self, all_frames: np.ndarray, start_time: float, sample_rate: int):
		for pre, frames in zip(self.individual_preprocessors, all_frames):
			pre.feed_frames(frames, start_time, sample_rate)

