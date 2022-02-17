# Generate files by combining several sounds with different delays together.

import scipy.io.wavfile as wf
import numpy as np

import pydub

car = pydub.AudioSegment.from_wav('sfx/car.wav')
bird = pydub.AudioSegment.from_wav('sfx/bird.wav')

channel_0 = car.overlay(bird, position=0.05)
channel_1 = car.overlay(bird, position=0.049)

signal = np.zeros((car.frame_rate * 10, 2), dtype=np.int16)
ch0s = channel_0.get_array_of_samples()
ch1s = channel_1.get_array_of_samples()

signal[:len(ch0s), 0] = ch0s
signal[:len(ch1s), 1] = ch1s

wf.write('birdcar.wav', channel_0.frame_rate, signal)
