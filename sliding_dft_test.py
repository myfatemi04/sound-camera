import numpy as np

import sliding_dft


def sliding_dft_test():
	import time

	import sounddevice as sd
	
	sample_rate = 44100
	processor = sliding_dft.SlidingDFTProcessor(100, sample_rate, np.linspace(100, 1500, 10))

	test_count = 0
	elapsed_time = 0

	intensities_stream = []

	def audio_callback(frames, *_):
		nonlocal test_count, elapsed_time

		start = time.time()
		frames = frames[:, 0]
		for frame in frames:
			processor.add_frame(frame)
		end = time.time()

		if len(processor.window) >= processor.window_size:
			intensities_stream.append(np.copy(processor.intensities))

		test_count += 1
		elapsed_time += end - start

	stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=sample_rate)

	print("Starting stream")
	print("Device:", stream.device)
	print("Channels:", stream.channels)
	print("Sample rate:", stream.samplerate)

	with stream:
		print("Collecting data for five seconds")
		time.sleep(5)

	print(f"processed {processor.frame_number} / {5 * sample_rate} frames")

	import matplotlib.pyplot as plt

	plt.imshow(np.array(intensities_stream).T, aspect='auto', origin='lower')
	plt.show()

if __name__ == "__main__":
	sliding_dft_test()
