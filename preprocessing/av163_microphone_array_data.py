from typing import List, Tuple

import numpy as np


class AV163MicrophoneArrayData:
	def __init__(self, channel_filenames: List[str], center_xyz: Tuple[float, float, float], sample_rate: int):
		self.channel_filenames = channel_filenames
		self.center_xyz = center_xyz
		self.sample_rate = sample_rate

	def rotate(self, num_microphones: int):
		"""
		Useful for data augmentation. Simulates a rotation of the microphone array
		by shifting the channels forward by num_microphones.
		
		For example:
		```
		1 2 3 4 5 6 7 8
		becomes
		2 3 4 5 6 7 8 1
		```
		"""
		new_channel_filenames = self.channel_filenames[num_microphones:] + self.channel_filenames[:num_microphones]
		return AV163MicrophoneArrayData(
			new_channel_filenames,
			self.center_xyz,
			self.sample_rate
		)

	@property
	def num_microphones(self):
		return len(self.channel_filenames)
	
	def read_frames(self) -> Tuple[np.ndarray, np.ndarray]:
		"""
		Returns (array[frame #] = timestamp, array[microphone #][frame #] = reading)
		"""

		from scipy.io import wavfile

		all_data = []
		for channel_filename in self.channel_filenames:
			sample_rate, data = wavfile.read(channel_filename)
			
			if len(data.shape) != 1:
				raise Exception(
					f"Expected mono audio file: {channel_filename}"
				)

			if sample_rate != self.sample_rate:
				raise Exception(
					f"Sample rate mismatch: {channel_filename} has sample rate {sample_rate}, expected {self.sample_rate}"
				)
			
			all_data.append(data)
		
		frame_count = max(len(data) for data in all_data)
		duration = frame_count / self.sample_rate

		timestamps = np.linspace(0, duration, frame_count)
		all_frames = np.array([
			# Pad with zeros to make the frame count the same
			np.concatenate((
				np.array(data),
				np.zeros(frame_count - len(data))
			), axis=0)
			for data in all_data
		])
		
		return timestamps, all_frames
