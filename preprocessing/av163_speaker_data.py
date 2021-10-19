from typing import Tuple, Union

import numpy as np


class AV163SpeakerData:
	def __init__(
		self,
		timestamps: np.ndarray,
		xyz: np.ndarray,
		ground_truth_audio_file: Union[str, None] = None
	):
		self.timestamps = timestamps
		self.xyz = xyz
		self.ground_truth_audio_file: Union[str, None] = ground_truth_audio_file
	
	def rotate(self, radians: float):
		"""
		Rotates the speaker data by the given radians around the Y axis.

		Useful for data augmentation where we want to simulate a rotation
		of the microphone array.
		"""

		rotation_matrix = np.array([
			[np.cos(radians), -np.sin(radians), 0],
			[np.sin(radians), np.cos(radians), 0],
			[0, 0, 1]
		])

		new_xyz = np.dot(self.xyz, rotation_matrix)

		return AV163SpeakerData(self.timestamps, new_xyz, self.ground_truth_audio_file)
	
	@classmethod
	def load(
		cls,
		position_data_file: str,
		ground_truth_audio_file: Union[str, None] = None
	) -> 'AV163SpeakerData':
		"""
		Loads data for a specific speaker.
		Requires a positional data file. If a ground truth audio file is provided,
		it will be used to generate a ground truth audio stream.
		"""

		import re

		timestamps = []
		xyz = []

		with open(position_data_file) as file:
			for line in file.readlines():
				# each line of the file is "Timestamp  (ignored)  X  Y  Z"
				timestamp_str, _, x, y, z = re.split('\\s+', line.strip())
				timestamps.append(float(timestamp_str))
				xyz.append([float(x), float(y), float(z)])
		
		return cls(np.array(timestamps), np.array(xyz), ground_truth_audio_file)
	
	def relative_to_xyz(self, xyz: Tuple[float, float, float]):
		return AV163SpeakerData(self.timestamps, self.xyz - xyz)

	def to_stream(self, sample_rate: int, num_frames: int) -> Tuple[Union[np.ndarray, None], np.ndarray]:
		"""
		Returns an array of shape [num_frames, num_microphones]
		containing the XYZ for each frame.
		"""

		audio_frames = None

		if self.ground_truth_audio_file is not None:
			from scipy.io import wavfile

			# _ is sample rate. It's ignored here, because we already know it.
			_, audio_frames = wavfile.read(self.ground_truth_audio_file)
			
			audio_frames = audio_frames[:num_frames]

		audio_frames = np.zeros(num_frames)
		position_frames = np.zeros((num_frames, 3))
		last_timestamp = 0

		for timestamp, xyz in zip(self.timestamps, self.xyz):
			last_frame = int(last_timestamp * sample_rate)
			current_frame = int(timestamp * sample_rate)

			if current_frame > num_frames:
				break

			position_frames[last_frame:current_frame] = xyz

			last_timestamp = timestamp

		return audio_frames, position_frames		
