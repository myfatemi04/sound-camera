import matplotlib.pyplot as plt
import time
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


def get_most_likely_delay_from_ffts(signal_1_fft, signal_2_fft, frequencies, max_delay):
    """
    Finds the most likely delay that signal 2 would be compared to signal 1.
    """

    min_delay = -max_delay
    delay_step = max_delay / 10000

    dots = []
    delays = []

    best_dot = None
    best_delay = None
    for i in range(int((max_delay - min_delay) / delay_step)):
        delay = min_delay + delay_step * i

        shifted_1 = signal_1_fft * \
            get_phase_shifters(frequencies, delay)

        dot = np.sum(complex_dot(shifted_1, signal_2_fft))

        dots.append(dot)
        delays.append(delay)

        if best_delay is None:
            best_dot = dot
            best_delay = delay

        if dot > best_dot:
            best_dot = dot
            best_delay = delay

    plot = False
    if plot:
        plt.plot(delays, dots)
        plt.xlabel("Shift between signals (s)")
        plt.ylabel("Alignment of phases of FFT")
        plt.show()

    return best_delay


def get_most_likely_delay_from_xcorr(signal_1, signal_2, sample_rate):
    signal_1_pad = np.zeros((len(signal_1) * 3))
    start = len(signal_1)
    end = len(signal_1) * 2
    signal_1_pad[start:end] = signal_1

    xcorrs = []
    shifts = []
    max_xcorr = None
    max_xcorr_shift = None
    for shift in range(-len(signal_1) + 1, len(signal_1)):
        xcorr = np.sum(signal_2 * signal_1_pad[start+shift:end+shift])
        xcorrs.append(xcorr)
        shifts.append(shift)

        if abs((shift / sample_rate) - (0.06 / 343)) < 1e-4:
            # Expected delay is 0.06m / (343 m/s).
            print(
                f"shift: {1000 * shift / sample_rate:.2f}ms. xcorr: {xcorr:e}, max_xcorr: {max_xcorr:e}, max_xcorr_shift: {1000 * max_xcorr_shift / sample_rate:.2f}ms")
            pass

        if max_xcorr_shift is None:
            max_xcorr_shift = shift
            max_xcorr = xcorr

        if xcorr > max_xcorr:
            max_xcorr = xcorr
            max_xcorr_shift = shift

    plot = False
    if plot:
        plt.plot(shifts, xcorrs)
        plt.xlabel("Shift between signals (s)")
        plt.ylabel("Cross correlation")
        plt.show()

    return max_xcorr_shift / sample_rate


def test_delay(signal_0, signal_1, sr, max_delay, method='xcorr'):
    if method == 'xcorr':
        return get_most_likely_delay_from_xcorr(signal_0, signal_1, sr)
    elif method == 'fft':
        signal_0_fft = np.fft.fft(signal_0)
        signal_1_fft = np.fft.fft(signal_1)

        freq = np.fft.fftfreq(len(signal_0), 1/sr)

        best_delay = get_most_likely_delay_from_ffts(
            signal_0_fft, signal_1_fft, freq, max_delay)

        return best_delay


np.random.seed(0)


def test_params(chunk_size, method, it, max_delay):
    # sr, signal_raw = wavfile.read('./bruno_mars.wav')
    # signal_raw = signal_raw[:, 0]

    sr, signal_raw = wavfile.read(
        './Sample_Sound_Recordings/speech_1ft_0deg_maxvol.wav')
    signal = signal_raw[sr//2:][:chunk_size]
    pred = test_delay(signal[:, 2], signal[:, 5], sr, max_delay, method)
    print(f"{pred * 1000:.2}ms")

    return 0

    # it = number of iterations
    errs = []
    for delay in (np.random.randn(it) * max_delay):
        start = sr * 11
        signal_0 = signal_raw[start:start + chunk_size]
        signal_1 = signal_raw[start +
                              int(delay * sr):start + int(delay * sr) + chunk_size]
        pred = test_delay(signal_0, signal_1, sr, max_delay,
                          chunk_size=chunk_size, method=method)
        err = np.abs(pred - delay)
        errs.append(err)

    errs = np.array(errs) / max_delay
    mean = np.mean(errs)
    std = np.std(errs)
    lower_95 = mean - 2 * std
    upper_95 = mean + 2 * std
    return mean


print('method\tchunk_size\tmean\ttime per second of audio')
for method in ['xcorr', 'fft']:
    for chunk_size in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]:
        iterations = 1
        max_delay = 0.005  # (chunk_size / 44100) * 0.5
        start = time.time()
        mean = test_params(chunk_size, method, iterations, max_delay)
        end = time.time()
        total_seconds_of_audio = chunk_size * iterations / 44100
        print(
            f"{method}\t{chunk_size}\t{mean:.3f}\t{(end - start)/total_seconds_of_audio:.3f}")

"""
Expected delay for speech_1ft_0deg_maxvol
between data from microphone 3 and microphone 6:
0.17 ms.
"""
