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


def get_most_likely_delay_from_ffts(signal_1_fft, signal_2_fft, frequencies):
    """
    Finds the most likely delay that signal 2 would be compared to signal 1.
    """

    min_delay = -0.00500
    max_delay = 0.00500
    delay_step = 0.00001

    best_dot = None
    best_delay = None
    for i in range(int((max_delay - min_delay) / delay_step)):
        delay = min_delay + delay_step * i

        shifted_1 = signal_1_fft * \
            get_phase_shifters(frequencies, delay)

        dot = np.sum(complex_dot(shifted_1, signal_2_fft))

        if best_delay is None:
            best_dot = dot
            best_delay = delay

        if dot > best_dot:
            best_dot = dot
            best_delay = delay

    return best_delay


def get_most_likely_delay_from_xcorr(signal_1, signal_2, sample_rate):
    max_delay = len(signal_1) / sample_rate

    signal_1_pad = np.zeros((len(signal_1) * 3))
    start = len(signal_1)
    end = len(signal_1) * 2
    signal_1_pad[start:end] = signal_1

    max_xcorr = None
    max_xcorr_shift = None
    for shift in range(-len(signal_1) + 1, len(signal_1)):
        xcorr = np.sum(signal_2 * signal_1_pad[start+shift:end+shift])

        if max_xcorr_shift is None:
            max_xcorr_shift = shift
            max_xcorr = xcorr

        if xcorr > max_xcorr:
            max_xcorr = xcorr
            max_xcorr_shift = shift

    return max_xcorr_shift / sample_rate


def test_delay(delay, chunk_size=4096, method='xcorr'):
    # print(f"True delay: {delay:.5f}")

    sr, signal_raw = wavfile.read('./bruno_mars.wav')
    signal_raw = signal_raw[:, 0]
    start = sr * 11
    signal_0 = signal_raw[start:start + chunk_size]
    signal_1 = signal_raw[start +
                          int(delay * sr):start + int(delay * sr) + chunk_size]

    if method == 'xcorr':
        return get_most_likely_delay_from_xcorr(signal_0, signal_1, sr)
    elif method == 'fft':
        signal_0_fft = np.fft.fft(signal_0)
        signal_1_fft = np.fft.fft(signal_1)

        freq = np.fft.fftfreq(len(signal_0), 1/sr)

        best_delay = get_most_likely_delay_from_ffts(
            signal_0_fft, signal_1_fft, freq)

        return best_delay


np.random.seed(0)

errs = []
max_delay = 0.005
for delay in (np.random.randn(100) * max_delay):
    pred = test_delay(delay, chunk_size=10240)
    err = np.abs(pred - delay)
    errs.append(err)
    print(pred, delay)

errs = np.array(errs) / max_delay
mean = np.mean(errs)
std = np.std(errs)

print(f"{mean:.3f} ~ error")
print(f"{mean - 2*std:.3f} < error < {mean + 2*std:.3f}")
