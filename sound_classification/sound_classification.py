import random
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
import torchaudio

Audio = Tuple[torch.Tensor, float]

def open_audio_file(file) -> Audio:
	signal, sample_rate = torchaudio.load(file)
	return signal, sample_rate

def ensure_stereo(audio: Audio):
	signal, sample_rate = audio

	channel_count = signal.shape[0]
	if channel_count == 1:
		signal = torch.stack([signal, signal])

	return signal, sample_rate

def resample(audio: Audio, new_sample_rate: float):
	signal, sample_rate = audio
	
	resampler = torchaudio.transforms.Resample(sample_rate, new_sample_rate)
	
	return resampler(signal), new_sample_rate

def pad_or_truncate(audio: Audio, length_ms: float):
	signal, sample_rate = audio
	channel_count, frame_count = signal.shape
	max_frame_count = (sample_rate // 1000) * length_ms

	if frame_count > max_frame_count:
		return signal[:, :max_frame_count], sample_rate

	elif frame_count < max_frame_count:
		# Randomly divide padding between beginning and end
		total_padding = max_frame_count - frame_count

		padding_start_length = random.randint(0, total_padding)
		padding_end_length = total_padding - padding_start_length

		# Pad with 0s
		padding_start = torch.zeros((channel_count, padding_start_length))
		padding_end = torch.zeros((channel_count, padding_end_length))

		return torch.cat((padding_start, signal, padding_end), 1), sample_rate

	else:
		return audio

def shift(audio: Audio, max_shift_proportion):
	signal, sample_rate = audio
	_, frame_count = signal.shape
	max_shift = max_shift_proportion * frame_count
	shift_amount = random.randint(-max_shift, max_shift)
	return (signal.roll(shift_amount), sample_rate)

def create_spectrogram(audio: Audio, n_mels=64, n_fft=1024, hop_length=None):
	signal, sample_rate = audio
	top_db = 80

	to_spectrogram = torchaudio.transforms.MelSpectrogram(sample_rate, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
	to_db = torchaudio.transforms.AmplitudeToDB(top_db=top_db)

	# spec has shape [channel, n_mels, time], where channel is mono, stereo etc
	spectrogram = to_spectrogram(signal)

	# Convert to decibels
	spectrogram = to_db(spectrogram)

	return spectrogram

def mask_frequencies_and_times(spectrogram, max_mask_pct=0.1, n_freq_masks=1, n_time_masks=1):
	"""
	Masks some frequencies and time bins. This allows the model to generalize better.
	"""

	_, n_mels, n_steps = spectrogram.shape
	# when values are substituted, what are they replaced with?
	mask_value = spectrogram.mean()
	augmented_spectrogram = spectrogram

	freq_mask_param = max_mask_pct * n_mels
	maximum_frequency_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param)
	for _ in range(n_freq_masks):
		augmented_spectrogram = maximum_frequency_mask(augmented_spectrogram, mask_value)

	maximum_time_mask = max_mask_pct * n_steps
	time_masker = torchaudio.transforms.TimeMasking(maximum_time_mask)
	for _ in range(n_time_masks):
		augmented_spectrogram = time_masker(augmented_spectrogram, mask_value)

	return augmented_spectrogram

import torch.utils.data


class SoundDataset(torch.utils.data.Dataset):
	def __init__(self, df: pd.DataFrame, root_dir: Path):
		self.df = df
		self.root_dir = str(root_dir)
		self.duration_ms = 4000
		self.sample_rate = 44100
		self.channel_count = 2
		self.max_shift_proportion = 0.4
		
	def __len__(self):
		return len(self.df)

	def __getitem__(self, idx):
		"""
		Gets an item from the dataset, and applies all preprocessing steps.
		"""
		
		file = self.root_dir + self.df['relative_path'].iloc[idx]
		class_id = self.df['classID'].iloc[idx]

		audio = open_audio_file(file)
		
		# Standardizes audio - ensures that they are stereo, and that they have the same
		# sample rate and length.
		audio_sampled = resample(audio, self.sample_rate)
		audio_stereo = ensure_stereo(audio_sampled)
		audio_padded = pad_or_truncate(audio_stereo, self.duration_ms)

		# Augments audio by shifting it
		audio_shifted = shift(audio_padded, self.max_shift_proportion)

		# Creates spectrogram
		spectrogram = create_spectrogram(audio_shifted, n_mels=64, n_fft=1024, hop_len=None)

		# Mask some frequencies and time bins
		spectrogram_masked = mask_frequencies_and_times(spectrogram, max_mask_pct=0.1, n_freq_masks=2, n_time_masks=2)

		return spectrogram_masked, class_id


def main():
	dataset_path = Path('D:/MLData/Urban Sound 8K/UrbanSound8K')

	# Read metadata file
	metadata_file = dataset_path/'metadata'/'UrbanSound8K.csv'
	df = pd.read_csv(metadata_file)

	# Construct file path by concatenating fold and file name
	df['relative_path'] = '/fold' + df['fold'].astype(str) + '/' + df['slice_file_name'].astype(str)

	# Take relevant columns
	df = df[['relative_path', 'classID']]
	print(df.head())

	dataset = SoundDataset(df, dataset_path)
	size = len(dataset)

	train_size = int(size * 0.8)
	val_size = size - train_size

	import torch.utils.data

	# Create train and validation datasets
	train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

	# Create data loaders
	batch_size = 32
	train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


if __name__ == '__main__':
	main()
