import numpy as np

import scipy.io.wavfile as wf
import matplotlib.pyplot as plt

from test_spectrogram import get_time_delay_of_arrival_in_seconds, mic_locations

def signed_sqrt(a):
    return np.where(a > 0, np.sqrt(a), -np.sqrt(-a))

def extract_overlap(a, b):
    """
    Given two sounds that are temporally aligned, generate a sound based on the portions that best correlate between the two.
    """

    # Element-wise correlation
    correlations = (a / 2e15) * (b / 2e15)
    a_filtered = a * correlations
    b_filtered = b * correlations
    combined = (a_filtered + b_filtered) / 2

    return np.cbrt(combined) * 2e15

def extract_overlap_fast(a, b):
    return (a * b) * (a + b) / 2


sr, waveform = wf.read('test.wav')

# for i in range(8):
#     plt.subplot(4, 2, i + 1)
#     plt.plot(waveform[:, i])

# plt.show()

delay_0 = round(get_time_delay_of_arrival_in_seconds(mic_locations[0], (1, 0, 0)) * sr)
delay_1 = round(get_time_delay_of_arrival_in_seconds(mic_locations[3], (1, 0, 0)) * sr)

signal_0 = waveform[:, 4]
signal_1 = waveform[:, 5]

plt.subplot(2, 2, 1)
plt.plot(extract_overlap(signal_0[delay_0 - delay_1:], signal_1[:-(delay_0 - delay_1)]))
plt.subplot(2, 2, 2)
plt.plot(extract_overlap(signal_1[delay_0 - delay_1:], signal_0[:-(delay_0 - delay_1)]))
plt.subplot(2, 2, 3)
plt.plot(signal_0)
plt.subplot(2, 2, 4)
plt.plot(signal_1)
plt.show()
