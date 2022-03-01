from typing import Callable, Union
import numpy as np
import scipy.signal

sample_rate = 16000

def create_spectrogram(signal, fs=sample_rate):
  """
  Returns the frequencies, timestamps, and intensities of the spectrogram of a signal
  """
  f, t, spectrogram = scipy.signal.spectrogram(signal, fs, nperseg=512, noverlap=505)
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
        return f, t[len(t)//2:], spec[:, len(t)//2:]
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

'''
import pyaudio

mic_index = -1
p = pyaudio.PyAudio()
for i in range(p.get_device_count()):
  info = p.get_device_info_by_index(i)
  if info.get('maxInputChannels') > 0:
    mic_index = i
    break

p.terminate()
'''

import scipy.io.wavfile as wf

sample_rate, all_frames = wf.read('birdcar.wav')
frame_ptr = 0
def read_birdcar(n_frames: int) -> np.ndarray:
  global frame_ptr, all_frames
  frames = all_frames[frame_ptr:frame_ptr+n_frames]
  frame_ptr += n_frames
  return frames

s0m = BufferedSpectrogram()
s1m = BufferedSpectrogram()

import time

start = time.time()

chunk = () # can be initially anything except None
chunk_size = 1024
initialized = False
while chunk is not None:
  chunk = read_birdcar(chunk_size)

  if not initialized:
    s0m.next(chunk[:, 0])
    s1m.next(chunk[:, 1])
    initialized = True
    continue

  if chunk is not None:
    if len(chunk) < chunk_size:
      break

    f, t, spec0 = s0m.next(chunk[:, 0])
    f, t, spec1 = s1m.next(chunk[:, 1])

    # print(f'{f.shape}, {t.shape}, {spec0.shape}, {spec1.shape}')

    # now, see where spec0 and spec1 overlap the most
    max_lookback = 100
    max_spec0_overlap = 0
    max_spec1_overlap = 0
    # moving back spec0
    for i in range(-max_lookback, 0):
      overlap = spec0 * get_padded_subsection(spec1, i, i+len(spec1))
      if np.sum(overlap) > max_spec0_overlap:
        max_spec0_overlap = np.sum(overlap)
      
    # moving back spec1
    for i in range(-max_lookback, 0):
      overlap = spec1 * get_padded_subsection(spec0, i, i+len(spec0))
      if np.sum(overlap) > max_spec1_overlap:
        max_spec1_overlap = np.sum(overlap)

    # print(f"{max_spec0_overlap:.2f} {max_spec1_overlap:.2f}")

end = time.time()
print(f"{end-start:.2f} seconds to process {frame_ptr/sample_rate:.2f} seconds of audio")
