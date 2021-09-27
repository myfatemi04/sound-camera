import numpy as np

import sliding_dft


def sliding_dft_test():
	import time

	import sounddevice as sd
	
	sample_rate = 44100
	# processor = sliding_dft.SlidingDFTProcessor(441, sample_rate)
	# # np.array([100, 200, 400, 800, 1600, 3200], dtype=np.float64))
	processor = sliding_dft.SlidingDFTProcessor(441, sample_rate, np.linspace(100, 1500, 100)) # np.array([100, 200, 400, 800, 1600, 3200], dtype=np.float64))

	print("Frequency bins:", processor.frequencies)

	test_count = 0
	elapsed_time = 0

	intensities_stream = []

	def audio_callback(frames, *_):
		nonlocal test_count, elapsed_time

		start = time.time()
		frames = frames[:, 0]
		for frame in frames:
			processor.add_frame(frame)
			if len(processor.window) >= processor.window_size:
				intensities = processor.reals ** 2 + processor.imaginaries ** 2
				intensities_stream.append(intensities)
		end = time.time()

		test_count += 1
		elapsed_time += end - start

	def use_simulated_data():
		i = 0
		all_frames = []
		frames = []
		while i < sample_rate * 5:
			t = i / sample_rate
			frames.append(10 * np.sin(2 * np.pi * t / 440))
			if len(frames) == sample_rate // 440:
				audio_callback(np.array([frames]).T)
				frames = []
				all_frames += frames
			i += 1

	def use_recorded_data():
		stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=sample_rate)

		print("Starting stream")
		print("Device:", stream.device)
		print("Channels:", stream.channels)
		print("Sample rate:", stream.samplerate)

		with stream:
			print("Collecting data for five seconds")
			time.sleep(5)

	use_simulated_data()

	print(intensities_stream[-1])

	print(f"processed {processor.frame_number} / {5 * sample_rate} frames")

	import matplotlib.pyplot as plt

	plt.imshow(np.array(intensities_stream).T, aspect='auto', origin='lower')
	plt.show()

if __name__ == "__main__":
	sliding_dft_test()
