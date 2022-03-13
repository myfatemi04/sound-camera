from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def analyze_sound_sources(sources: List[Tuple[float, float, float, float]], min_E, plot=False, plot_title=''):
    """
    Analyzes a bunch of sound sources
    A sound source is defined by (x, y, z, E), E being the "energy level" (I don't know exactly what this means)
    It finds the mean and standard deviation of the angle relative to the microphone array.
    The array is in the XY plane.
    """

    # Create a list of (XY angle, E)
    angle_and_E = [(np.arctan2(y, x), E)
                   for (x, y, _, E) in sources if E > min_E]

    angles = [angle for angle, _ in angle_and_E]

    mean = np.mean(angles)
    std = np.std(angles)

    if plot:
        plt.title(plot_title)
        plt.xlabel('Angle (radians)')
        plt.ylabel('Number of localizations')
        plt.hist(angles, 25)
        plt.show()

    return mean, std


def parse_odas_output(content: str):
    import re
    import json

    packets = re.split(r'(?<=\})\n(?=\{)', content)
    all_sources = []
    for packet in packets:
        packet = json.loads(packet)
        # packet contains "timeStamp", "src".{"x", "y", "z", "E"}
        for src in packet['src']:
            all_sources.append((src['x'], src['y'], src['z'], src['E']))

    return all_sources


with open('./Sample_Sound_Recordings/speech_2ft_0deg_maxvol.json', 'r') as f:
    all_sources = parse_odas_output(f.read())
    analyze_sound_sources(all_sources, min_E=0.1, plot=True,
                          plot_title='Histogram of predicted directions of arrival')

exit()


for sound_type in ['streetsounds', 'speech']:
    for dist, deg in [(1, 0), (2, 0), (3, 0), (1, 45), (2, 45), (1, 90), (2, 90)]:
        with open(f'./Sample_Sound_Recordings/{sound_type}_{dist}ft_{deg}deg_maxvol.json', 'r') as f:
            all_sources = parse_odas_output(f.read())
            mean, std = analyze_sound_sources(all_sources, min_E=0.2)
            print(
                f"{sound_type} {dist} dist {deg} deg -> mean: {mean:.2f}, std: {std:.2f}")
