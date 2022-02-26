from scipy.io import wavfile
import numpy as np


def get_phase_shifters(frequencies, step):
    """
    Gets the phase shifts for each frequency for step seconds.
    If you want the phase shifts for each frequency for Xs, do phase_shifts ** (X / step seconds).
    You can't get the phase shifters for a value below step seconds because there are multiple solutions
    for complex roots.
    """
    shift_in_one_second = frequencies * step
    return np.exp(shift_in_one_second * 1j * 2 * np.pi)


def complex_dot(a, b):
    return a.real * b.real + a.imag * b.imag


def sigmoid(x):
    return -1 + 2/(1 + np.exp(-x))


def get_most_likely_delay(signal_1_fft, signal_2_fft, frequencies):
    """
    Finds the most likely delay that signal 2 would be compared to signal 1.
    """
    # eps = 1e-7
    # phases_1 = signal_1_fft / (eps + np.abs(signal_1_fft))
    # phases_2 = signal_2_fft / (eps + np.abs(signal_2_fft))
    min_delay = -0.00500
    max_delay = 0.00500
    delay_step = 0.00001

    for freq_index in range(len(frequencies)):
        if frequencies[freq_index] == 440:
            break

    # print(complex_dot(signal_2_fft[440], signal_1_fft[440] *
    #       get_phase_shifters(np.array([440]), 0.0005)[0]))

    # print(complex_dot(signal_2_fft[440], signal_1_fft[440] *
    #       get_phase_shifters(np.array([440]), 0.005)[0]))

    # print(np.abs((signal_2_fft[440], signal_1_fft[440])))

    best_dot = None
    best_delay = None
    for i in range(int((max_delay - min_delay) / delay_step)):
        delay = min_delay + delay_step * i
        # Fast forward signal 1 by a certain amount
        # shifted_phases_1 = phases_1 * get_phase_shifters(frequencies, delay)
        # dot = np.sum(shifted_phases_1.real * phases_2.real) + \
        #     np.sum(shifted_phases_1.imag * phases_2.imag)
        shifted_1 = signal_1_fft * \
            get_phase_shifters(frequencies, delay)  # / \
        # (1e-7 + np.abs(signal_1_fft))

        dot = np.sum(complex_dot(shifted_1, signal_2_fft))

        if np.abs(delay - 0.02) < 1e-7:
            # print(f"{dot:.5f} {delay:.5f} vs. {best_dot:.5f} {best_delay:.5f}")
            pass

        if best_delay is None:
            best_dot = dot
            best_delay = delay

        if dot > best_dot:
            best_dot = dot
            best_delay = delay
            # print(f"{dot:.5f} at {delay:.5f}")

    return best_delay


times = np.linspace(0, 1, 16000)

delay = 0.0035

print(f"True delay: {delay:.5f}")

# signal_0 = np.sin(2 * np.pi * 440 * times)
# signal_1 = np.sin(2 * np.pi * 440 * (times + delay))
sr, signal_raw = wavfile.read('./bruno_mars.wav')
signal_raw = signal_raw[:, 0]
chunk_size = 1024
# signal 0 is delayed by 441/44100
start = sr * 11
signal_0 = signal_raw[start:start + chunk_size]
signal_1 = signal_raw[start + int(delay * 44100)
                                  :start + int(delay * 44100) + chunk_size]

signal_0_fft = np.fft.fft(signal_0)
signal_1_fft = np.fft.fft(signal_1)

freq = np.fft.fftfreq(len(signal_0), 1/sr)

best_delay = get_most_likely_delay(signal_0_fft, signal_1_fft, freq)

print(f"Best delay: {best_delay:.5f}")
