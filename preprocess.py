import numpy as np
from spectrometer import Spectrometer

def process_frames(raw_waveforms: np.ndarray, timestamp: float):
	"""
	Reads some frames and intensities and time delays of any frequency buckets
	"""
	spectra = [np.fft.rfft(waveform) for waveform in raw_waveforms]
	print(spectra)

class SoundPreprocessor:
	def __init__(self, spectrometer: Spectrometer):
		self.spectrometer = spectrometer
		self.previous_intensities = np.zeros(spectrometer.fft_bucket_count)
		self.differences = np.zeros(spectrometer.fft_bucket_count)
		self.decay = 0.8

	def feed_frames(self, frames: np.ndarray, start_time: float, frame_duration: float):
		intensities = self.spectrometer.get_spectrogram(frames)
		differences = intensities - self.previous_intensities
		self.previous_intensities = self.previous_intensities * (1 - self.decay) + intensities * self.decay
		self.differences = differences