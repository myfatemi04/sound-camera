import librosa
import numpy as np
from PIL import Image
import noisereduce as nr


mic_locations_old = (
    (-0.0232, 0.0401, 0.0),
    (-0.0463, 0, 0),
    (-0.0232, -0.0401, 0.0),
    (0.0232, -0.0401, 0.0),
    (0.0463, 0, 0),
    (0.0232, 0.0401, 0.0),
)

mic_locations = (
    (-0.0232, -0.0401, 0.0),
    (+0.0232, -0.0401, 0.0),
    (+0.0463, 0, 0),
    (+0.0232, +0.0401, 0.0),
    (-0.0232, +0.0401, 0.0),
    (-0.0463, 0, 0),
)

# rotate each location by 30 deg ccw.
mic_locations = tuple(
    ((x * np.cos(-np.pi / 6) + y * np.sin(-np.pi / 6)),
     (x * -np.sin(-np.pi / 6) + y * np.cos(-np.pi / 6)), z)
    for x, y, z in mic_locations
)

pairs_0 = set((
    (0, 3),
    (1, 4),
    (2, 5),
    (0, 2),
    (0, 4),
    (2, 4),
    (1, 3),
    (1, 5),
    (3, 5),
))

pairs = set((
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 4),
    (3, 5),
    (4, 5),
))


def complex_dot_product(a: np.ndarray, b: np.ndarray):
    """
    Used to find the alignment between phases
    """
    return a.real * b.real + a.imag * b.imag


def get_sample_locations(theta_granularity, phi_granularity, include_only_top_hemisphere=True):
    """
    Chooses the places to check for a sound.
    """

    radius = 1
    theta_step = np.pi / theta_granularity
    phi_step = (2 * np.pi) / phi_granularity

    xyz_coordinates = []

    for theta in np.arange(0, (np.pi / 2 if include_only_top_hemisphere else np.pi) + theta_step, theta_step):
        for phi in np.arange(0, 2 * np.pi, phi_step):
            xyz_coordinates.append((
                radius * np.sin(theta) * np.cos(phi),
                radius * np.sin(theta) * np.sin(phi),
                radius * np.cos(theta)
            ))

            if theta == 0 or theta == np.pi:
                break

    return xyz_coordinates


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


def estimate_sounds(waveform, sample_rate, plot=False):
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

    all_frequency_buckets = []
    all_xyz = []
    all_correlations = []

    # Now, divide into frequency buckets.
    sound_localization_frequency_bucket_count = 6
    frequencies_per_bucket = spectrogram.shape[-2] // sound_localization_frequency_bucket_count
    for bucket_number in range(sound_localization_frequency_bucket_count):
        masked_spectrogram = filter_frequencies(
            spectrogram, bucket_number * frequencies_per_bucket, (bucket_number + 1) * frequencies_per_bucket)

        masked_spectrogram_phases = masked_spectrogram / \
            (np.abs(spectrogram) + 0.00001)

        filtered_signal = librosa.istft(
            masked_spectrogram_phases, n_fft=fft_frequency_count, hop_length=fft_hop_length, win_length=fft_window_length)

        # print(bucket_number, np.mean(filtered_signal ** 2) ** 0.5)

        xyz, correlations = estimate_sounds_no_transforms(
            filtered_signal, sample_rate)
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

    # if plot:
    #     import matplotlib.pyplot as plt
    #     from mpl_toolkits import mplot3d

    #     ax = plt.axes(projection='3d')
    #     ax.scatter3D(all_xyz[:, 0], all_xyz[:, 1],
    #                  all_xyz[:, 2], c=all_correlations, cmap='coolwarm')
    #     plt.show()

    return all_frequency_buckets, all_xyz, all_correlations


def get_channel_order_from_active_channels(active_channels):
    active_channels = np.array(active_channels)
    active_channels_padded = np.array([*active_channels, *active_channels])
    active_channel_indexes = np.arange(len(active_channels))
    active_channel_indexes_padded = [
        *active_channel_indexes, *active_channel_indexes]
    contiguous_true_block_start_index = active_channels_padded.argmin() + \
        (active_channels == False).sum()
    contiguous_true_block_end_index = contiguous_true_block_start_index + \
        active_channels.sum()

    return active_channel_indexes_padded[contiguous_true_block_start_index:contiguous_true_block_end_index]


def get_channel_order(waveform):
    """
    Find the indexes of the active channels.
    For some reason, the ReSpeaker array sometimes randomly rotates the order in which audio
    channels are returned. However, the order is always a cyclic permutation of
    6 input channels (which are active) and 2 output channels (which are inactive).
    So, to find the correct order of input channels, we anchor our cyclic permutation on the 2
    output channels... it's complicated.
    """

    active_channels = np.max(np.abs(waveform), axis=1) > 0.2

    return get_channel_order_from_active_channels(active_channels)

    # active_channels = np.max(np.abs(waveform), axis=1) > 0.2
    # active_channels_padded = np.array([*active_channels, *active_channels])
    # active_channel_indexes = np.arange(waveform.shape[0])
    # active_channel_indexes_padded = [*active_channel_indexes, *active_channel_indexes]
    # contiguous_true_block_start_index = active_channels_padded.argmin() + (active_channels == False).sum()
    # contiguous_true_block_end_index = contiguous_true_block_start_index + active_channels.sum()

    # return active_channel_indexes_padded[contiguous_true_block_start_index:contiguous_true_block_end_index]


if __name__ == "__main__":
    import os
    import scipy.io.wavfile as wf
    import noisereduce as nr

    sample_rate = 16000
    for filename in sorted(os.listdir('./audio')):
        print(filename)
        waveform, _ = librosa.load(
            './audio/' + filename, sr=sample_rate, mono=False)

        waveform = nr.reduce_noise(waveform, sample_rate)

        int32_waveform = (waveform * (2 ** 31)).T.astype(np.int32)
        wf.write('./denoised_' + filename, sample_rate, int32_waveform)

        # _, waveform_wf = wf.read('./audio/' + filename)
        # print(np.max(np.abs((waveform_wf / (2 ** 31)).T - waveform)))
        # To scale a scipy.io.wavfile waveform, divide by 2^31 and transpose.
        # The maximum error will be ~4e-10.

        waveform = waveform[get_channel_order(waveform)]
        estimate_sounds(waveform, sample_rate, plot=True)
