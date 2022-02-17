from typing import Callable, Union
import numpy as np
import scipy.signal

sample_rate = 16000

def create_spectrogram(signal, fs=sample_rate):
  """
  Returns the frequencies, timestamps, and intensities of the spectrogram of a signal
  """
  f, t, spectrogram = scipy.signal.spectrogram(signal, fs, nperseg=1024)
  return f, t, spectrogram

class BufferedSpectrogram:
  def __init__(self):
    self.prev = None

  def next(self, chunk):
    if self.prev is None:
      self.prev = chunk
      return None
    else:
      prev = self.prev
      f, t, spec = create_spectrogram(np.concatenate((prev, chunk), axis=0))
      # copy the second half
      self.prev = chunk
      if prev is not None:
        return f, t[len(t)//2:], spec[len(spec)//2:, :]
      else:
        return f, t, spec

def get_padded_subsection(signal: np.ndarray, start: int, end: int, subsection: Union[np.ndarray, None] = None) -> np.ndarray:
  """
  Returns a designated section of the signal, zero-padded wherever needed. (If start is negative, then the first -start indices will be zero-padded)
  """
  
  subsection = np.zeros((end - start, *signal.shape[1:])) if (subsection is None) else subsection

  first_valid_index_offset = 0 if start >= 0 else -start
  first_valid_index = max(0, start)
  last_valid_index_offset = len(subsection) - max(0, end - len(signal))
  last_valid_index = min(len(signal), end)

  subsection[first_valid_index_offset:last_valid_index_offset] = signal[first_valid_index:last_valid_index]
  
  return subsection

import pyaudio

'''
mic_index = -1
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
  info = p.get_device_info_by_index(i)
  if info.get('maxInputChannels') > 0:
    mic_index = i
    break

p.terminate()
'''

class AudioInterface:
  def __init__(self, read_frames: Callable[[int], Union[np.ndarray, None]]):
    """
    Generic function to read frames
    """
    self.read_frames = read_frames

s_machine = BufferedSpectrogram()

import scipy.io.wavfile as wf

sample_rate, all_frames = wf.read('birdcar.wav')
frame_ptr = 0
def read_birdcar(n_frames: int) -> np.ndarray:
  global frame_ptr, all_frames
  frames = all_frames[frame_ptr:frame_ptr+n_frames]
  frame_ptr += n_frames
  return frames

stream = AudioInterface(read_birdcar)

chunk = () # can be initially anything except None
chunk_size = 1024
while chunk is not None:
  chunk = stream.read_frames(chunk_size)
  if chunk is not None:
    f, t, spec = s_machine.next(chunk)
all_match_levels = []

shifted_spec = np.concatenate((np.zeros((100, len(f))), spec))

part_size = 1000
part = spec[1000:][:part_size]
subsection = np.zeros_like(part)

import time

start = time.time()

max_lookback = 1000

for i in range(-max_lookback, 0):
  subsection = get_padded_subsection(spec, 1000 + i, 1000 + i + part.shape[0], subsection)
  multiplied = np.minimum(part, subsection)
  # axis 0 goes along time axis
  matches_at_each_frequency = np.sqrt(np.sum(multiplied, axis=0))
  all_match_levels.append([matches_at_each_frequency])

end = time.time()

print(f"{end - start} seconds for matching {max_lookback / sample_rate} seconds of audio")

# spectrum showing correlation at each frequency level at each time step
match_spectra = np.concatenate(all_match_levels)
match_levels = np.sum(match_spectra, axis=1)

import matplotlib.pyplot as plt
plt.plot(range(len(match_levels)), match_levels)
plt.show()

plt.imshow(match_spectra)
plt.xticks(np.arange(0, len(f), len(f) // 5), f[::len(f) // 5])
plt.yticks(np.arange(0, max_lookback, max_lookback // 5), np.arange(-max_lookback, 0, max_lookback // 5))
# plt.ylabel("Frequency (arb. units)")
# plt.xlabel("Time (# samples)")
# plt.imshow(spec[::-1, :] ** 0.5)
plt.show()

