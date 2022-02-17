from typing import Union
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

mic_index = -1
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
  info = p.get_device_info_by_index(i)
  if info.get('maxInputChannels') > 0:
    mic_index = i
    break

# stream = p.open(sample_rate, channels=1, format=pyaudio.paInt16, input=True, input_device_index=mic_index)
s_machine = BufferedSpectrogram()

all_spec = []

import scipy.io.wavfile as wf

sample_rate, all_frames = wf.read('bruno_mars.wav')
all_frames = all_frames[sample_rate * 10:, 0] + all_frames[sample_rate * 10:, 1]

chunk_size = 1024
nchunks = 100
start = 2000
for x in range(start, start + nchunks):
  # frames = stream.read(1024)
  frames = all_frames[x * chunk_size:(x + 1) * chunk_size]
  result = s_machine.next(frames)
  if result:
    f, t, spec = result
    all_spec.append(spec)

# stream.close()
p.terminate()

f, t, spec = scipy.signal.spectrogram(all_frames[300000:], sample_rate, nperseg=sample_rate // 10, noverlap=1024, mode='complex')
spec = np.abs(spec).T

# spec = np.concatenate(all_spec, axis=1)

# Once we have the spectrogram, we can shift it around and see which parts have the most overlap

all_match_levels = []

shifted_spec = np.concatenate((np.zeros((100, len(f))), spec))

part = spec[1000:2000]
subsection = np.zeros_like(part)

for i in range(-500, 500):
  subsection = get_padded_subsection(spec, 1000 + i, 1000 + i + part.shape[0], subsection)
  multiplied = np.minimum(part, subsection)
  # axis 0 goes along time axis
  matches_at_each_frequency = np.sqrt(np.sum(multiplied, axis=0))
  all_match_levels.append([matches_at_each_frequency])

# spectrum showing correlation at each frequency level at each time step
match_spectra = np.concatenate(all_match_levels)
match_levels = np.sum(match_spectra, axis=1)

import matplotlib.pyplot as plt
plt.plot(range(len(match_levels)), match_levels)
plt.imshow(match_spectra)
plt.xticks(np.arange(0, len(f), len(f) // 5), f[::len(f) // 5])
plt.yticks(np.arange(0, 1000, 1000 // 5), np.arange(-1000, 0, 1000 // 5))
# plt.ylabel("Frequency (arb. units)")
# plt.xlabel("Time (# samples)")
# plt.imshow(spec[::-1, :] ** 0.5)
plt.show()

