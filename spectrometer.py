import numpy as np


class Spectrometer:
	def __init__(self, fft_size: int):
		self.fft_size = fft_size
		self.fft_bucket_count = (fft_size + 1) // 2
	
	def get_spectrogram(self, frames: np.ndarray):
		magnitudes: np.ndarray = np.abs(np.fft.rfft(frames, n=self.fft_size))
		magnitudes /= self.fft_size
		return magnitudes
