import numpy as np

from spectrometer import Spectrometer


class SoundPreprocessorSingleChannel:
	def __init__(self, spectrometer: Spectrometer):
		self.spectrometer = spectrometer
		self.intensities_ema = np.zeros(spectrometer.fft_bucket_count)
		self.differences = np.zeros(spectrometer.fft_bucket_count)
		self.decay = 0.8

	def feed_frames(self, frames: np.ndarray, start_time: float, frame_duration: float):
		intensities = self.spectrometer.get_spectrogram(frames)
		differences = intensities - self.intensities_ema
		self.intensities_ema = self.intensities_ema * (1 - self.decay) + intensities * self.decay
		self.differences = differences

class SoundProcessorMultiChannel:
	def __init__(self, spectrometer: Spectrometer, num_channels: int):
		self.individual_preprocessors = [SoundPreprocessorSingleChannel(spectrometer) for _ in range(num_channels)]

	def feed_frames(self, frames_s: np.ndarray, start_time: float, frame_duration: float):
		for pre in self.individual_preprocessors:
			pre.feed_frames(frames_s, start_time, frame_duration)

