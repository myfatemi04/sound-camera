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

f, t, spec = scipy.signal.spectrogram(all_frames[300000:], 1, nperseg=sample_rate // 10, mode='complex')
spec = np.abs(spec)

# spec = np.concatenate(all_spec, axis=1)

import matplotlib.pyplot as plt
plt.imshow(spec[::-1, :] ** 0.5)
plt.show()
