from typing import List, Tuple, Union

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

class AV163AnnotatedDataset:
	def __init__(
		self,
		microphone_arrays_data: List[AV163MicrophoneArrayData],
		positional_data: List[AV163SpeakerData],
	):
		self.microphone_arrays_data = microphone_arrays_data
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

def create_stream(dataset: AV163AnnotatedDataset):
	"""
	Creates waveforms and corresponding positional data.
	Returns:
	- waveforms: array of shape (num_microphones, num_frames)
	- positional_data: array of shape (num_positions, num_frames, 3); spherical
	
	...where the three values in position_data correspond to rho, phi, and theta, respectively.
	"""

	first_mic_array = dataset.microphone_arrays_data[0]
	
	_, all_waveforms = first_mic_array.read_frames()
	num_frames = all_waveforms.shape[1]
	all_positions = np.empty((len(dataset.positional_data), num_frames, 3), dtype=np.float32)

	for i, positional_data in enumerate(dataset.positional_data):
		frames = positional_data.to_stream(first_mic_array.sample_rate, num_frames)
		if len(frames) >= num_frames:
			all_positions[i] = frames[:num_frames]
		else:
			padding = np.zeros((num_frames - len(frames), 3))
			all_positions[i] = np.concatenate((frames, padding), axis=0)

	return all_waveforms, all_positions
