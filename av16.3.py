import array
from typing import Generator, List, Tuple
from wave import Wave_read
from wave import open as wave_open

import numpy as np

FRAME_WIDTH = 16000
class AV163MicrophoneArrayData:
	def __init__(self, channel_filenames: List[str], center_xyz: Tuple[float, float, float], frame_width: float = 1 / 16000):
		self.channel_filenames = channel_filenames
		self.center_xyz = center_xyz
		self.frame_width = frame_width
	
	def iterate_frames(self, chunk_size: int) -> Generator[Tuple[float, np.ndarray]]:
		"""
		Reads num_frames from each channel file. Returns the current timestamp and the array of frames.
		"""
		channel_files: List[Wave_read] = [wave_open(filename, 'r') for filename in self.channel_filenames]
		timestamp = 0
		format_size = {
			1: 'B',
			2: 'h',
			4: 'i'
		}[channel_files[0].getsampwidth()]

		a = array.array(format_size, [0] * chunk_size)

		while True:
			# https://www.cameronmacleod.com/blog/reading-wave-python
			channel_data = []
			for f in channel_files:
				data_bytes = f.readframes(chunk_size)
				a.clear()
				a.frombytes(data_bytes)
				channel_data.append(np.array(a))
			start_timestamp = timestamp
			timestamp += chunk_size * self.frame_width

			yield (start_timestamp, np.array(channel_data).astype(np.uint8))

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

class AV163AnnotatedDataset:
	def __init__(
		self,
		microphone_array_data: List[AV163MicrophoneArrayData],
		positional_data: List[AV163SinglePositionalData],
	):
		self.microphone_array_data = microphone_array_data
		self.positional_data = positional_data

def iterate_synchronized_data(
	microphone_array_data: AV163MicrophoneArrayData,
	all_positional_data: List[AV163SinglePositionalData],
	microphone_array_sample_count: int
):
	"""
	Reads `microphone_array_sample_count` samples from each channel file.
	Yields the current timestamp, the array of frames, and the earlier
	indexes of the positional data that with a timestamp >= the start time
	of the microphone array data.
	"""

	# stores the index within each positional data array that is at or after the start
	# of the most recently-read microphone array data
	positional_data_indexes = [0] * len(all_positional_data)
	for timestamp, frames in microphone_array_data.iterate_frames(microphone_array_sample_count):
		for k in range(positional_data_indexes):
			positional_data = all_positional_data[k]
			while positional_data_indexes[k] < len(positional_data)\
				and positional_data.timestamps[positional_data_indexes[k]] <= timestamp:
				positional_data_indexes[k] += 1
		
		yield (timestamp, frames, tuple(positional_data_indexes))

import os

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

	wav_files_folder = os.path.join(path, '16kHz')
	annotations_folder = os.path.join(path, 'annotation')

	# ex: seq01-1p-0000_array1_mic1.wav
	microphone_array_data = [
		AV163MicrophoneArrayData(
			[
				os.path.join(wav_files_folder, f'{folder_prefix}_array{a}_mic{m}.wav')
				for m in (1, 2, 3, 4, 5, 6, 7, 8)
			],
			microphone_array_center_xyz[a]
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


