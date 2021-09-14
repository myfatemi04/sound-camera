import numpy as np

from spectrometer import Spectrometer


class SoundPreprocessorSingleChannel:
	def __init__(self, spectrometer: Spectrometer):
		self.spectrometer: Spectrometer = spectrometer
		self.intensities_ema: np.ndarray = np.zeros(spectrometer.fft_bucket_count)
		self.differences: np.ndarray = np.zeros(spectrometer.fft_bucket_count)
		self.decay = 0.8

	def feed_frames(self, frames: np.ndarray, start_time: float, sample_rate: float):
		intensities = self.spectrometer.get_spectrogram(frames)
		differences = intensities - self.intensities_ema
		self.intensities_ema = self.intensities_ema * (1 - self.decay) + intensities * self.decay
		self.differences = differences

class SoundPreprocessorMultiChannel:
	def __init__(self, spectrometer: Spectrometer, num_channels: int):
		self.individual_preprocessors = [SoundPreprocessorSingleChannel(spectrometer) for _ in range(num_channels)]

	def feed_frames(self, all_frames: np.ndarray, start_time: float, sample_rate: int):
		for pre, frames in zip(self.individual_preprocessors, all_frames):
			pre.feed_frames(frames, start_time, sample_rate)

