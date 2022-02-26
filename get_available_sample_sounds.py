"""
Lists files in Sample_Sound_Recordings and parses metadata about each file.
Sample_Sound_Recordings contains sound files and ODAS localizations for recordings made manually with the microphone array and some measured locations.
"""


def get_available_sample_sounds():
    import os

    sample_sounds = []

    for path in os.listdir('./Sample_Sound_Recordings'):
        sound_type, ft_str, deg_str, vol_str = path.split("_")
        ft = float(ft_str.replace("ft", ""))
        deg = float(deg_str.replace("deg", ""))
        vol = vol_str.replace("vol", "")

        sample_sounds.append({
            "path": path,
            "sound_type": sound_type,
            "ft": ft,
            "deg": deg,
            "vol": vol
        })

    return sample_sounds
