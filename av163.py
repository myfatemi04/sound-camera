from typing import Generator, List, Tuple

import numpy as np
from scipy.io import wavfile

from preprocess import SoundPreprocessorMultiChannel
from spectrometer import Spectrometer
from xyz_to_spherical import xyz_to_spherical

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

def iterate_synchronized_data(
	microphone_array_data: AV163MicrophoneArrayData,
	all_positional_data: List[AV163SinglePositionalData],
	chunk_length: int
) -> Generator[Tuple[float, np.ndarray, Tuple[int, ...]], None, None]:
	"""
	Reads `chunk_length` samples from each channel file.
	Yields the current timestamp, the array of frames, and the earliest
	*indexes* of the positional data that with a timestamp >= the start time
	of the microphone array data.
	"""

	# stores the index within each positional data array that is at or after the start
	# of the most recently-read microphone array data
	positional_data_indexes = [0] * len(all_positional_data)

	# read all frames from all channels
	timestamps, all_frames = microphone_array_data.read_frames()

	# read chunks of length `chunk_length`
	for x in range(0, len(timestamps), chunk_length):
		timestamp = timestamps[x]
		frames = all_frames[:, x:x + chunk_length]

		# in each positional data array,
		for k, positional_data in enumerate(all_positional_data):
			# bump the index until it's at or after the current timestamp
			while positional_data_indexes[k] < len(positional_data.timestamps) \
				and positional_data.timestamps[positional_data_indexes[k]] < timestamp:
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


def generate_impulses_db_and_angles(dataset: AV163AnnotatedDataset):
	"""
	Generates training data in the form `(timestamp[], (differences, intensities)[], angular position[])`
	"""

	first_array_microphone_data = dataset.microphone_array_data_multiple_arrays[0]

	# spec = Spectrometer(fft_size=11)
	processor = SoundPreprocessorMultiChannel(
		16000,
		len(first_array_microphone_data.channel_filenames)
	)

	timestamps: List[float] = []
	# # list of ([differences1, differences2, ...], ([intensities1, intensities2, ...]))
	# X: List[Tuple[List[np.ndarray], List[np.ndarray]]] = []
	# list of (impulse start1, impulse start2, ...)
	all_impulse_starts: List[np.ndarray] = []
	# list of (theta, phi)
	all_angles: List[Tuple[float, float]] = []

	# sample_rate = 16000

	print("initialized; iterating over synchronized data")

	import time

	latest_impulse_frame = 0

	tstart = time.time()
	for timestamp, all_frames, position_indexes \
		in iterate_synchronized_data(
			first_array_microphone_data,
			dataset.positional_data,
			640
		):

		processor.feed_frames(all_frames)

		positions = [
			# positional data stream #X
			dataset
				.positional_data[x]
				# 's current position
				.xyz[position_indexes[x]]
				# relative to the first array's origin
				- first_array_microphone_data.center_xyz
			for x in range(len(position_indexes))
		]

		positions_angular = [
			xyz_to_spherical(position)[1:] # theta and phi
			for position in positions
		]

		impulse_starts = [p.impulse_start_frame for p in processor.individual_preprocessors]
		earliest_start = impulse_starts[0]
		last_latest_impulse_frame = latest_impulse_frame
		for start in impulse_starts:
			if start is None:
				break

			# if start <= last_latest_impulse_frame:
			# 	break

			if start < earliest_start:
				earliest_start = start
			
			# keep track
			if start > latest_impulse_frame:
				latest_impulse_frame = start
		else:
			timestamps.append(timestamp)
			# list of time differences
			all_impulse_starts.append(impulse_starts)
			# note: only uses the first positional data stream for the y
			all_angles.append(
				positions_angular[0]
			)
			
	tend = time.time()
	print("elapsed:", tend - tstart)

	# shapes are (6056,) (6056, 8) (6056, 8) (6056, 2)
	# there are 8 microphones. first has a value for the impulse frame number, second has a value for all dbs
	np_timestamps = np.array(timestamps, dtype=np.float32)
	np_X = np.array(all_impulse_starts, dtype=np.int32)
	np_y = np.array(all_angles, dtype=np.float32)
	np_db_short_term = np.array([
		p.db_history_short_term
		for p in processor.individual_preprocessors
	], dtype=np.float32)
	np_db_long_term = np.array([
		p.db_history_long_term
		for p in processor.individual_preprocessors
	], dtype=np.float32)

	return np_timestamps, (np_X, np_y), (np_db_short_term, np_db_long_term)


def filter_training_data(
	timestamps: List[float],
	X: List[Tuple[List[np.ndarray], List[np.ndarray]]],
	y: List[Tuple[float, float]],
	minimum_intensity: float = 0.1
):
	"""
	Filters training data by only returning rows where the intensity is greater than 0 for a given frequency.
	This also changes the shape of the dataset. The shape of the row is now (timestamp, (difference, intensity), (theta, phi))

	`(timestamp[], (differences, intensities)[], angular position[])`
	"""

	filtered_timestamps = []
	filtered_X = []
	filtered_y = []

	for i in range(len(timestamps)):
		timestamp = timestamps[i]
		all_differences, all_intensities = X[i]
		valid_frequency_buckets: List[int] = []

		if len(all_intensities) == 0:
			raise ValueError('No intensities found')

		# Find out which frequency intervals to choose
		frequency_bucket_count = len(all_intensities[0])
		for frequency_bucket in range(frequency_bucket_count):
			for intensities in all_intensities:
				if intensities[frequency_bucket] > minimum_intensity:
					valid_frequency_buckets.append(frequency_bucket)
					break
		
		# For each valid frequency interval, add a row containing the
		# timestamp, (the jump in intensity, the intensity), and the angular position
		for frequency_bucket in valid_frequency_buckets:
			filtered_timestamps.append(timestamp)
			filtered_X.append((
				*[differences[frequency_bucket] for differences in all_differences],
				*[intensities[frequency_bucket] for intensities in all_intensities]
			))
			filtered_y.append(y[i])

	return \
		np.array(filtered_timestamps, dtype=np.float32), \
		np.array(filtered_X, dtype=np.float32), \
		np.array(filtered_y, dtype=np.float32)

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
			all_positions[i] = np.c_[positional_frames, np.zeros((new_frames, 3))]

	print(all_waveforms.shape, all_positions.shape)

	return all_waveforms, all_positions
