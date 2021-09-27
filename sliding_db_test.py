import numpy as np

import sliding_db


def sliding_db_test():
	import time

	import sounddevice as sd
	
	sample_rate = 44100
	processor = sliding_db.SlidingDBProcessor(sample_rate // 100, sample_rate)

	test_count = 0
	elapsed_time = 0

	db_series = []
	time_series = []

	def audio_callback(frames, *_):
		nonlocal test_count, elapsed_time

		start = time.time()
		frames = frames[:, 0]
		
		for frame in frames:
			processor.add_frame(frame)
			if len(processor.window) >= processor.window_size:
				db_series.append(processor.db)
				time_series.append(processor.frame_number)

		end = time.time()

		test_count += 1
		elapsed_time += end - start

	def use_recorded_data():
		stream = sd.InputStream(callback=audio_callback, channels=1, samplerate=sample_rate)

		print("Starting stream")
		print("Device:", stream.device)
		print("Channels:", stream.channels)
		print("Sample rate:", stream.samplerate)

		with stream:
			print("Collecting data for five seconds")
			time.sleep(5)

	use_recorded_data()

	print(db_series[-1])

	print(f"processed {processor.frame_number} / {5 * sample_rate} frames")

	import matplotlib.pyplot as plt
	
	plt.plot(np.array(time_series), np.array(db_series))
	plt.show()

if __name__ == "__main__":
	sliding_db_test()
