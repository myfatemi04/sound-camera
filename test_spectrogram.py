import librosa
import numpy as np
from PIL import Image
import noisereduce as nr

from channel_permutation import get_channel_order
from non_maximum_suppression import get_non_maximum_suppression_indexes
from structure import get_sample_locations, mic_locations


def complex_dot_product(a: np.ndarray, b: np.ndarray):
    """
    Used to find the alignment between phases
    """
    return a.real * b.real + a.imag * b.imag


def get_distance(location_1, location_2):
    distance = (
        (location_1[0] - location_2[0]) ** 2 +
        (location_1[1] - location_2[1]) ** 2 +
        (location_1[2] - location_2[2]) ** 2
    ) ** 0.5

    return distance


def get_time_delay_of_arrival_in_seconds(mic_location, source_location):
    return get_distance(mic_location, source_location) / 343


def save_spectrogram_image(spectrogram):
    logged = np.log(np.abs(spectrogram) + 0.1)
    logged_max = np.max(logged)
    logged_min = np.min(logged)

    logged_scaled = (logged - logged_min) / (logged_max - logged_min)
    logged_bitmap = (logged_scaled * 255).astype(np.uint8)

    Image.fromarray(logged_bitmap[::-1]).save('./spectrogram.png')


def get_xcorr(sig_a, sig_b, tdoa_a, tdoa_b):
    if tdoa_a < tdoa_b:
        # B comes after A.
        # Chop off the most recent part of B by `difference` frames.
        difference = tdoa_b - tdoa_a
        a_seg = sig_a[difference:]
        b_seg = sig_b[:-difference]
    elif tdoa_a > tdoa_b:
        # A comes after B.
        # Chop off the most recent part of A by `difference` frames.
        difference = tdoa_a - tdoa_b
        a_seg = sig_a[:-difference]
        b_seg = sig_b[difference:]
    else:
        a_seg = sig_a
        b_seg = sig_b

    return (a_seg * b_seg).sum()


def estimate_sounds_no_transforms(waveform, sample_rate):
    import time
    start = time.time()

    all_xyz = []
    all_correlations = []

    formed_beam = np.zeros(waveform.shape[1])
    for xyz in get_sample_locations(theta_granularity=16, phi_granularity=16):
        formed_beam[:] = 0
        for mic in range(len(waveform)):
            delay = int(get_time_delay_of_arrival_in_seconds(
                mic_locations[mic], xyz) * sample_rate)

            # If delay < 0, then we should be playing future sounds earlier.
            # If delay > 0, then we should be playing past sounds later.
            if delay < 0:
                formed_beam[:-delay] += waveform[mic][delay:]
            else:  # Include delay == 0
                formed_beam[delay:] += waveform[mic][:-delay]

        average_beam = formed_beam / len(waveform)

        all_xyz.append(xyz)
        all_correlations.append(np.mean(average_beam ** 2))

    all_xyz = np.array(all_xyz)
    all_correlations = np.array(all_correlations)

    end = time.time()
    # print(f"Time: {end - start:.2f}")

    return all_xyz, all_correlations


def filter_frequencies(spectrogram, start_index, end_index):
    return np.concatenate(
        (
            np.zeros((6, start_index, spectrogram.shape[-1])),
            spectrogram[:, start_index:end_index, :],
            np.zeros((6, spectrogram.shape[-2] -
                     end_index, spectrogram.shape[-1]))
        ),
        axis=1
    )


def estimate_sounds(waveform, sample_rate, do_frequency_bucketing_method: bool = True):
    # Estimates sounds in a raw waveform, making some adjustments along the way.

    # waveform = nr.reduce_noise(waveform, sample_rate)

    # Create a spectrogram.
    # This is done by taking the fft of the last fft_window_length frames, skipping fft_hop_length frames between steps.
    fft_hop_length = 128
    fft_frequency_count = 2048
    fft_window_length = fft_frequency_count
    spectrogram = librosa.stft(
        waveform,
        n_fft=fft_frequency_count,
        hop_length=fft_hop_length,
        win_length=fft_window_length
    )

    # phases = spectrogram / (np.abs(spectrogram) + 0.0001)

    # all_xyz, all_correlations = estimate_sounds_no_transforms(waveform, sample_rate)

    if do_frequency_bucketing_method:
        all_frequency_buckets = []
        all_xyz = []
        all_correlations = []

        # Now, divide into frequency buckets.
        sound_localization_frequency_bucket_count = 6
        frequencies_per_bucket = spectrogram.shape[-2] // sound_localization_frequency_bucket_count
        frequency_buckets = [
            (0, 125),
            (125, 250),
            (250, 500),
            (500, 750),
            (750, 1000),
            (1000, 2000)
        ]
        for bucket_number in range(sound_localization_frequency_bucket_count):
            masked_spectrogram = filter_frequencies(
                spectrogram, int(frequency_buckets[bucket_number][0] * 1025 / 2048), int(frequency_buckets[bucket_number][1] * 1025 / 2048))

            masked_spectrogram_phases = masked_spectrogram / \
                (np.abs(spectrogram) + 0.00001)

            filtered_signal = librosa.istft(
                masked_spectrogram_phases, n_fft=fft_frequency_count, hop_length=fft_hop_length, win_length=fft_window_length)

            xyz, correlations = estimate_sounds_no_transforms(
                filtered_signal, sample_rate)

            # indexes = get_non_maximum_suppression_indexes(
            #     xyz, correlations, 0.4, 0)

            # print(len(indexes))

            # for index in indexes:
            #     all_frequency_buckets.append(bucket_number)
            #     all_xyz.append(xyz[index])
            #     all_correlations.append(correlations[index])

            max_index = np.argmax(correlations)
            max_xyz = xyz[max_index]
            max_correlation = correlations[max_index]

            all_frequency_buckets.append(bucket_number)
            all_xyz.append(max_xyz)
            all_correlations.append(max_correlation)

        # reconstructed_based_on_phases = librosa.istft(
        #     phases, n_fft=fft_frequency_count, hop_length=fft_hop_length, win_length=fft_window_length)

        # all_xyz, all_correlations = estimate_sounds_no_transforms(
        #     reconstructed_based_on_phases, sample_rate)

        return all_frequency_buckets, all_xyz, all_correlations
    else:
        phases = spectrogram / (np.abs(spectrogram) + 0.0001)

        reconstructed_based_on_phases = librosa.istft(
            phases, n_fft=fft_frequency_count, hop_length=fft_hop_length, win_length=fft_window_length)

        all_xyz, all_correlations = estimate_sounds_no_transforms(
            reconstructed_based_on_phases, sample_rate
        )

        return all_xyz, all_correlations


if __name__ == "__main__":
    import os
    import scipy.io.wavfile as wf
    import noisereduce as nr

    sample_rate = 16000
    for filename in sorted(os.listdir('./Sample_Sound_Recordings')):
        print(filename)
        if filename.endswith("json"):
            continue
        waveform, _ = librosa.load(
            './Sample_Sound_Recordings/' + filename, sr=sample_rate, mono=False)

        waveform = nr.reduce_noise(waveform, sample_rate)

        int32_waveform = (waveform * (2 ** 31)).T.astype(np.int32)
        # wf.write('./denoised_' + filename, sample_rate, int32_waveform)

        # _, waveform_wf = wf.read('./audio/' + filename)
        # print(np.max(np.abs((waveform_wf / (2 ** 31)).T - waveform)))
        # To scale a scipy.io.wavfile waveform, divide by 2^31 and transpose.
        # The maximum error will be ~4e-10.

        waveform = waveform[get_channel_order(waveform)]
        all_xyz = []
        all_correlations = []

        for i in range(0, len(waveform), 4096):
            section = waveform[i:i + 4096]
            xyz, corr = estimate_sounds(section, sample_rate, plot=True)
            # idx = get_non_maximum_suppression_indexes(xyz, corr, 0.5, 0.0001)
            # all_xyz.extend(xyz[idx])
            # all_correlations.extend(corr[idx])
            all_xyz.extend(xyz)
            all_correlations.extend(corr)

        import matplotlib.pyplot as plt
        from mpl_toolkits import mplot3d

        all_xyz = np.array(all_xyz)
        all_correlations = np.array(all_correlations)
        indices = np.arange(len(all_xyz))
        indices = get_non_maximum_suppression_indexes(
            all_xyz, all_correlations, 0.5, 0.0003)
        for index in indices:
            for index2 in indices:
                print(get_distance(all_xyz[index], all_xyz[index2]))

        ax = plt.axes(projection='3d')
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        plot = ax.scatter3D(all_xyz[indices, 0], all_xyz[indices, 1],
                            all_xyz[indices, 2], c=all_correlations[indices], s=50)
        # plt.colorbar(plot)
        plt.show()

        # break
