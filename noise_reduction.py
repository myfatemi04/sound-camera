import noisereduce as nr
from scipy.io import wavfile
import pyaudio

p = pyaudio.PyAudio()
stream = p.open(16000, 1)
stream.terminate()
p.close()
