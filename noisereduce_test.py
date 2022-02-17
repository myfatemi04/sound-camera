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
import threading
import time
from scipy.io import wavfile
import scipy.stats as stats

p = pyaudio.PyAudio()

def find_input_devices():
	infos = []
	# iterate over devices
	for i in range(p.get_device_count()):
		info = p.get_device_info_by_index(i)
		if info.get('maxInputChannels') > 0:
			infos.append(info)
	return infos


# stores the time of recording and the time that processing completed for each chunk
perf_logging = []
# stores the filtered chunks
filtered_chunks = []
# stores the prefiltered chunks
chunks = []

def noise_reduction_worker():
	global chunks
	i = 0
	while recording:
		while i < len(chunks):
			timestamp, chunk = chunks[i]
			filtered_chunk = noisereduce.reduce_noise(chunk, 16000)
			end_timestamp = time.time()
			perf_logging.append((timestamp, end_timestamp))
			filtered_chunks.append(filtered_chunk)

			i += 1

t = threading.Thread(target=noise_reduction_worker)

width = 2
stream = p.open(rate=16000, channels=1, input=1, format=pyaudio.get_format_from_width(width))
record_duration = 30
chunk_size = 1024
record_frames = record_duration * 16000
record_chunks = math.ceil(record_frames / chunk_size)

print("Recording for", record_duration, "seconds")

recording = True
t.start()

for i in range(record_chunks):
	read_start = time.time()
	buffer = stream.read(chunk_size)
	arr: np.ndarray = np.frombuffer(buffer, dtype=np.int16)
	# we record the timestamp for performance monitoring
	chunks.append((read_start, arr))

recording = False
# close the streams as soon as we're done recording
stream.close()
p.terminate()

t.join()
print("Done recording")

# analyze performance
processing_times = np.array([end_time - start_time for (start_time, end_time) in perf_logging])
mean = np.mean(processing_times)
std = np.std(processing_times)
print(f"mean processing time: {mean:.4f}")
print(f"std dev: {std:.4f}")

lower_t = stats.t.ppf(0.025, len(perf_logging))
upper_t = stats.t.ppf(0.975, len(perf_logging))

print(f"95% confidence interval: {mean + lower_t * std:.4f} to {mean + upper_t * std:.4f}")
print(f"max: {np.max(processing_times):.4f}")
print(f"min: {np.min(processing_times):.4f}")

print(f"n samples: {len(processing_times)}")

arr: np.ndarray = np.concatenate([chunk for timestamp, chunk in chunks])
# assert: record_frames <= arr.shape <= record_frames + chunk_size

reduced_arr: np.ndarray = noisereduce.reduce_noise(arr, 16000)

wavfile.write('nr_original.wav', 16000, arr)
wavfile.write('nr_filtered.wav', 16000, reduced_arr)
wavfile.write('nr_filtered_in_chunks.wav', 16000, np.concatenate(filtered_chunks))
