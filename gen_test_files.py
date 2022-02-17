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
# signal[:int(channel_0.frame_count()), 0] = channel_0.get_array_of_samples()
# signal[:int(channel_1.frame_count()), 1] = channel_1.get_array_of_samples()
wf.write('birdcar.wav', channel_0.frame_rate, signal)

exit()

sr = 44100
signal = np.zeros((sr * 10, 2))

car_sr, car = wf.read('sfx/car.wav')
bird_sr, bird = wf.read('sfx/bird.wav')

car = car.astype(np.float32)
bird = bird.astype(np.float32)

car_start_ch0 = 0
car_start_ch1 = int(sr * 0.001)

bird_start_ch0 = int(sr * 0.01 + sr * 0.001)
bird_start_ch1 = int(sr * 0.01)

signal[car_start_ch0:car_start_ch0 + len(car), 0] += car[:, 0]
signal[car_start_ch1:car_start_ch1 + len(car), 1] += car[:, 0]

signal[bird_start_ch0:bird_start_ch0 + len(bird), 0] += bird[:, 0]
signal[bird_start_ch1:bird_start_ch1 + len(bird), 1] += bird[:, 0]

wf.write('birdcar.wav', sr, signal)
