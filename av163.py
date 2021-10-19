from typing import List, Tuple, Union

import numpy as np

from preprocessing.av163_microphone_array_data import AV163MicrophoneArrayData
from preprocessing.av163_speaker_data import AV163SpeakerData


class AV163AnnotatedDataset:
	def __init__(
		self,
		microphone_arrays_data: List[AV163MicrophoneArrayData],
		positional_data: List[AV163SpeakerData],
	):
		self.microphone_arrays_data = microphone_arrays_data
		self.speaker_data = positional_data

	def simulate_microphone_array_rotation(self, num_microphones: int):
		"""
		Augments the dataset by simulating a rotation of the microphone array.
		This rotates all positional data by pi/2 * microphones_to_rotate_by and
		rotates the microphone array channels by one microphone.
		"""
		new_microphone_arrays_data = [
			microphone_array_data.rotate(num_microphones)
			for microphone_array_data in self.microphone_arrays_data
		]

		new_positional_data = [
			speaker_data.rotate(num_microphones * np.pi / 2)
			for speaker_data in self.speaker_data
		]

		return AV163AnnotatedDataset(
			microphone_arrays_data=new_microphone_arrays_data,
			positional_data=new_positional_data,
		)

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
				os.path.join(
					wav_files_folder,
					f'{folder_prefix}_array{array_number}_mic{mic_number}.wav'
				)
				for mic_number in range(1, 8 + 1)
			],
			microphone_array_center_xyz[array_number],
			16000
		)
		for array_number in (1, 2)
	]

	speaker_data = []
	get_speaker_position_file = lambda p: os.path.join(annotations_folder, f'{folder_prefix}-person{p}-interpolated.3dmouthgt')

	# ex file: seq01-1p-0000-person1-interpolated.3dmouthgt
	person_number = 1
	while os.path.exists(get_speaker_position_file(person_number)):
		try:
			speaker_data.append(
				AV163SpeakerData.load(get_speaker_position_file(person_number))
			)
			person_number += 1
		except Exception as e:
			print(f'Error loading positional data for person {person_number}')
			print(e)
			break

	return AV163AnnotatedDataset(microphone_array_data, speaker_data)

first_array_microphone_index_to_angle_deg = [((i + 4) % 8) * 45 for i in range(8)]

def create_stream(dataset: AV163AnnotatedDataset) -> Tuple[np.ndarray, np.ndarray]:
	"""
	Returns array[microphone][frame] = waveform, array[speaker][frame] = [x, y, z]
	"""

	first_mic_array = dataset.microphone_arrays_data[0]
	
	_, all_waveforms = first_mic_array.read_frames()
	num_frames = all_waveforms.shape[1]
	all_positions = np.empty((len(dataset.speaker_data), num_frames, 3), dtype=np.float32)

	for i, positional_data in enumerate(dataset.speaker_data):
		ground_truth_audio, frames = positional_data.to_stream(first_mic_array.sample_rate, num_frames)
		if len(frames) >= num_frames:
			all_positions[i] = frames[:num_frames]
		else:
			print(frames.shape)
			padding = np.zeros((num_frames - len(frames), 3))
			all_positions[i] = np.concatenate((frames, padding), axis=0)

	return all_waveforms, all_positions
