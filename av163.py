from typing import List, Tuple

import numpy as np

FRAME_WIDTH = 16000
class AV163MicrophoneArrayData:
	def __init__(self, channel_filenames: List[str], center_xyz: Tuple[float, float, float], sample_rate: int):
		self.channel_filenames = channel_filenames
		self.center_xyz = center_xyz
		self.sample_rate = sample_rate

	@property
	def num_microphones(self):
		return len(self.channel_filenames)
	
	def read_frames(self) -> Tuple[np.ndarray, np.ndarray]:
		"""
		Returns an array containing the timestamp and an array with each column corresponding to a microphone.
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

class AV163SinglePositionalData:
	def __init__(self, timestamps: np.ndarray, xyz: np.ndarray):
		self.timestamps = timestamps
		self.xyz = xyz
	
	@classmethod
	def load_from_path(cls, path: str):
		import re

		timestamps = []
		xyz = []

		with open(path) as file:
			for line_untrimmed in file.readlines():
				line = line_untrimmed.strip()
				split = re.split('\\s+', line)
				timestamp_str, _, *xyz_str = split
				timestamps.append(float(timestamp_str))
				xyz.append([*map(float, xyz_str)])
		
		return cls(np.array(timestamps), np.array(xyz))
	
	def relative_to_xyz(self, xyz: Tuple[float, float, float]):
		return AV163SinglePositionalData(self.timestamps, self.xyz - xyz)

	def to_spherical_frames(self, sample_rate: int):
		"""
		Returns an array of shape [num_frames, 3]
		containing the rho, theta, and phi coordinates of each frame.
		"""

		from xyz_to_spherical import xyz_to_spherical

		frames = np.empty((int(self.timestamps[-1] * sample_rate), 3), dtype=np.float32)
		last_timestamp = 0

		for timestamp, xyz in zip(self.timestamps, self.xyz):
			last_frame = int(last_timestamp * sample_rate)
			current_frame = int(timestamp * sample_rate)

			frames[last_frame:current_frame] = xyz_to_spherical(xyz)

			last_timestamp = timestamp

		return frames

class AV163AnnotatedDataset:
	def __init__(
		self,
		microphone_array_data_multiple_arrays: List[AV163MicrophoneArrayData],
		positional_data: List[AV163SinglePositionalData],
	):
		self.microphone_array_data_multiple_arrays = microphone_array_data_multiple_arrays
		self.positional_data = positional_data


# from http://glat.info/ma/av16.3/README
microphone_array_center_xyz = (
	None,
	(0,  0.4, 0),
	(0, -0.4, 0),
)


def load_annotated_dataset_from_path(path: str, folder_prefix: str) -> AV163AnnotatedDataset:
	"""
	Loads an annotated dataset from a folder.

	Example usage: load_annotated_dataset_from_path('av163_annotated/seq01-1p-0000', 'seq01-1p-0000')
	
	Note that this requires 'folder_prefix' to also be in the pathname. This is because all files in the folder
	are prefixed with 'folder_prefix'.
	"""

	import os

	wav_files_folder = os.path.join(path, '16kHz')
	annotations_folder = os.path.join(path, 'annotation')

	# ex: seq01-1p-0000_array1_mic1.wav
	microphone_array_data = [
		AV163MicrophoneArrayData(
			[
				os.path.join(wav_files_folder, f'{folder_prefix}_array{a}_mic{m}.wav')
				for m in (1, 2, 3, 4, 5, 6, 7, 8)
			],
			microphone_array_center_xyz[a],
			16000
		)
		for a in (1, 2)
	]

	positional_data = []
	get_positional_data_path = lambda p: os.path.join(annotations_folder, f'{folder_prefix}-person{p}-interpolated.3dmouthgt')

	# ex file: seq01-1p-0000-person1-interpolated.3dmouthgt
	person_number = 1
	while os.path.exists(get_positional_data_path(person_number)):
		try:
			positional_data.append(
				AV163SinglePositionalData.load_from_path(get_positional_data_path(person_number))
			)
			person_number += 1
		except Exception as e:
			print(f'Error loading positional data for person {person_number}')
			print(e)
			break

	return AV163AnnotatedDataset(microphone_array_data, positional_data)

first_array_microphone_index_to_angle_deg = [((i + 4) % 8) * 45 for i in range(8)]

def create_stream(dataset: AV163AnnotatedDataset):
	"""
	Creates waveforms and corresponding positional data.
	Returns:
	- waveforms: array of shape (num_microphones, num_frames)
	- positional_data: array of shape (num_positions, num_frames, 3)
	
	...where the three values in position_data correspond to rho, phi, and theta, respectively.
	"""

	first_mic_array = dataset.microphone_array_data_multiple_arrays[0]
	
	_, all_waveforms = first_mic_array.read_frames()
	num_frames = all_waveforms.shape[1]
	all_positions = np.empty((len(dataset.positional_data), num_frames, 3), dtype=np.float32)

	for i, positional_data in enumerate(dataset.positional_data):
		positional_frames = positional_data.to_spherical_frames(first_mic_array.sample_rate)
		if len(positional_frames) > num_frames:
			all_positions[i] = positional_frames[:num_frames]
		else:
			new_frames = num_frames - len(positional_frames)
			all_positions[i] = np.concatenate((positional_frames, np.zeros((new_frames, 3))), axis=0)

	print(all_waveforms.shape, all_positions.shape)

	return all_waveforms, all_positions
