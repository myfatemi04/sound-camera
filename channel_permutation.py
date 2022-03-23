import numpy as np
from test_spectrogram import get_channel_order_from_active_channels


class ChannelPermutationDetector:
    def __init__(self, num_channels: int, num_expected_channels: int):
        self.active_channels = [False for _ in range(num_channels)]
        self.needs_calibration = True
        self.num_expected_channels = num_expected_channels

    def detect_permutation(self, waveforms: np.ndarray):
        num_channels = waveforms.shape[0]
        for channel in range(num_channels):
            if not self.active_channels[channel]:
                if is_single_active(waveforms[channel]):
                    if not self.needs_calibration:
                        print("ERROR: EXTRA ACTIVE CHANNELS")
                        self.active_channels = [
                            False for _ in range(num_channels)]
                        self.needs_calibration = True

                        print(waveforms[channel])

                    self.active_channels[channel] = True

        if sum(self.active_channels) == self.num_expected_channels:
            self.needs_calibration = False
            return get_channel_order_from_active_channels(self.active_channels)

        return None


def is_single_active(waveform: np.ndarray):
    return np.max(np.abs(waveform)) > 0.1


def is_multi_active(waveform: np.ndarray):
    return np.max(np.abs(waveform), axis=1) > 0.1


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

    return get_channel_order_from_active_channels(is_multi_active(waveform))
