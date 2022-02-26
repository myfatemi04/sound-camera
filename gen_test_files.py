# Generate files by combining several sounds with different delays together.

import scipy.io.wavfile as wf
import numpy as np

import pydub

blank = bytes(np.zeros((44100 * 10), dtype=np.int16))
channel_0 = pydub.AudioSegment(
    blank, sample_width=2, channels=1, frame_rate=44100)
channel_1 = pydub.AudioSegment(
    blank, sample_width=2, channels=1, frame_rate=44100)

car = pydub.AudioSegment.from_wav('sfx/car.wav')
bird = pydub.AudioSegment.from_wav('sfx/bird.wav')

channel_0 = channel_0.overlay(car.split_to_mono()[0], 0.0)
channel_1 = channel_1.overlay(car.split_to_mono()[0], 0.0005)

ch0s = channel_0.get_array_of_samples()
ch1s = channel_1.get_array_of_samples()

signal = np.zeros((car.frame_rate * 10, 2), dtype=np.int16)
signal[:len(ch0s), 0] = ch0s
signal[:len(ch1s), 1] = ch1s

wf.write('birdcar.wav', channel_0.frame_rate, signal)
