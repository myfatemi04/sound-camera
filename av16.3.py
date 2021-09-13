
from typing import List, Tuple
import numpy as np


class AV163MicrophoneArrayData:
	def __init__(self, channel_files: List[str], center_xyz: Tuple[float, float, float]):
		self.channel_files = channel_files
		self.center_xyz = center_xyz

class AV163PositionalData:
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
		return AV163PositionalData(self.timestamps, self.xyz - xyz)
				
class AV163AnnotatedDataset:
	def __init__(
		self,
		microphone_array_data: List[AV163MicrophoneArrayData],
		positional_data: List[AV163PositionalData],
	):
		self.microphone_array_data = microphone_array_data
		self.positional_data = positional_data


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
				AV163PositionalData.load_from_path(get_positional_data_path(person_number))
			)
			person_number += 1
		except Exception as e:
			print(f'Error loading positional data for person {person_number}')
			print(e)
			break

	return AV163AnnotatedDataset(microphone_array_data, positional_data)


