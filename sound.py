import numpy as np
import sounddevice as sd
import time

fftsize = 10

def get_spectrogram(frames):
	# print(frames.shape) # (1136, 1)
	# print(frames)
	intensities_this_channel = frames[:, 0]
	magnitude = np.abs(np.fft.rfft(intensities_this_channel, n=fftsize))
	magnitude /= fftsize
	return magnitude

def audio_callback(indata, frames, time, status):
	intensities_this_channel = get_spectrogram(indata)

stream = sd.InputStream(callback=audio_callback, channels=1)

print("Starting stream")
print("Device:", stream.device)
print("Channels:", stream.channels)
print("Sample rate:", stream.samplerate)

with stream:
	print("Collecting data for five seconds")
	time.sleep(5)

print("Ended")
