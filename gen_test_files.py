# Generate files by combining several sounds with different delays together.

from re import S
from typing import Dict, List, Tuple
import scipy.io.wavfile as wf
import numpy as np

import pydub


def generate_signal(segments: Dict[str, pydub.AudioSegment], delays: Dict[str, List[Tuple[float, float]]], frame_rate=44100):
    """
    segments
    delays: a mapping from segment to a list of delays. Each "delay" has a delay, in seconds, per channel.
    """
    total_frames = 0
    for segment_name in segments.keys():
        if segment_name not in delays:
            continue
        start_time = max((max(delay)
                         for delay in delays[segment_name]), default=0)
        length = segments[segment_name].duration_seconds
        end_frame = int((start_time + length) * frame_rate)
        total_frames = max(total_frames, end_frame)

    blank = bytes(np.zeros(total_frames, dtype=np.int16))

    channel_0 = pydub.AudioSegment(
        blank, sample_width=2, channels=1, frame_rate=frame_rate)
    channel_1 = pydub.AudioSegment(
        blank, sample_width=2, channels=1, frame_rate=frame_rate)

    for segment_name, segment in segments.items():
        if segment_name not in delays.keys():
            continue

        for segment_delay in delays[segment_name]:
            # delays are enumerated by ms
            channel_0 = channel_0.overlay(segment, segment_delay[0] * 1000)
            channel_1 = channel_1.overlay(segment, segment_delay[1] * 1000)

    ch0s = channel_0.get_array_of_samples()
    ch1s = channel_1.get_array_of_samples()

    # print(total_frames, len(ch0s), len(ch1s))

    signal = np.zeros((max(len(ch0s), len(ch1s)), 2), dtype=np.int16)
    signal[:len(ch0s), 0] = ch0s
    signal[:len(ch1s), 1] = ch1s

    return signal


segments = {
    'car': pydub.AudioSegment.from_file('./sfx/car.wav').split_to_mono()[0],


    'bird': pydub.AudioSegment.from_file('./sfx/bird.wav').split_to_mono()[0],
}

delays = {
    'car': [(1.1, 1.1003)],
    'bird': [(1.0006, 1.0000)]  # , (1.1200, 1.1203)]
}

sr = 44100

signal = generate_signal(segments, delays, sr)

wf.write('simulated_data/car.wav', sr, signal)
