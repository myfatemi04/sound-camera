"""
Installing on Windows:
pip install noisereduce

Because pyaudio needs portaudio.h, and we don't want to spend time building portaudio on windows, we use pipwin because it handles everything for us.
pip install pipwin
pipwin install pyaudio

"""

import noisereduce
import pyaudio
import math
import numpy as np
from scipy.io import wavfile

p = pyaudio.PyAudio()

def find_input_devices():
	infos = []
	# iterate over devices
	for i in range(p.get_device_count()):
		info = p.get_device_info_by_index(i)
		if info.get('maxInputChannels') > 0:
			infos.append(info)
	return infos

width = 2
stream = p.open(rate=16000, channels=1, input=1, format=pyaudio.get_format_from_width(width))
record_duration = 5
chunk_size = 1024
record_frames = 5 * 16000
record_chunks = math.ceil(record_frames / chunk_size)

print("Recording for", record_duration, "seconds")

frames = []
for i in range(record_chunks):
	chunk = stream.read(chunk_size)
	frames.append(chunk)

print("Done recording")

# close the streams as soon as we're done recording
stream.close()
p.terminate()

buffer = b''.join(frames)
arr: np.ndarray = np.frombuffer(buffer, dtype=np.int16)
# assert: record_frames <= arr.shape <= record_frames + chunk_size

reduced_arr: np.ndarray = noisereduce.reduce_noise(arr, 16000)

wavfile.write('nr_original.wav', 16000, arr)
wavfile.write('nr_filtered.wav', 16000, reduced_arr)
