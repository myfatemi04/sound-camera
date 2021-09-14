import time

import numpy as np

from preprocess import SoundPreprocessorSingleChannel


def test_wav(filename: str):
	import wave

	wav: wave.Wave_read = wave.open(filename, 'rb')
	wav.readframes(64000)

	processor = SoundPreprocessorSingleChannel()

	n = 1000
	f = 100
	start = time.time()
	for x in range(n):
		start_time = (x * 1000) / 16000
		frames = np.array(list(wav.readframes(f)))
		processor.feed_frames(frames, start_time, 1/16000)
	end = time.time()

	print(f"{(end - start) / n * 1000:.2f}ms each for {n} x {f}")

def test_realtime():
	import sounddevice as sd

	def audio_callback(*_):
		pass

	stream = sd.InputStream(callback=audio_callback, channels=1)

	print("Starting stream")
	print("Device:", stream.device)
	print("Channels:", stream.channels)
	print("Sample rate:", stream.samplerate)

	with stream:
		print("Collecting data for five seconds")
		time.sleep(5)

	print("Ended")


if __name__ == "__main__":
	test_file = 'av163_annotated/seq01-1p-0000/16kHz/seq01-1p-0000_array1_mic1.wav'
	test_wav(test_file)
	# main()

