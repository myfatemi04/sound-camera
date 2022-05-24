import numpy as np
import matplotlib.pyplot as plt
import scipy.io.wavfile as wf

sr, data = wf.read("../birdcar.wav")

channel = data[:, 0]

# offsets = (0, 4, 8, 16, 7, 28)  # , 10, 20, 30, 6)
offsets = (0, 100)
length = 200


plt.subplots_adjust(hspace=1, wspace=0.2)

layers = []

for i, offset in enumerate(offsets):
    plt.subplot(len(offsets) // 2, 2, i + 1)
    section = channel[20000 + offset:20000 + offset + length]
    # plt.plot([80 - offset, 80 - offset], [min(section), max(section)])
    plt.plot(section)
    plt.title(['Left', 'Right'][i])
    # plt.title("Channel {}".format(i + 1))
    layers.append(section)
    plt.xlim(0, length)

plt.show()

plt.subplots_adjust(hspace=1)

for i, offset in enumerate(offsets):
    plt.subplot(len(offsets) // 2, 2, i + 1)
    section = channel[20000 + offset:20000 + offset + length]
    # plt.plot([80, 80], [min(section), max(section)])
    plt.plot(range(offset, length + offset), section)
    plt.xlim(0, length)
    plt.title("Channel {}".format(i + 1))

plt.show()

summed = np.sum(layers, axis=0)

plt.subplot(2, 2, 1)
plt.subplots_adjust(hspace=0.5)
plt.title("Non-Beamformed")
plt.plot(summed / len(offsets))
plt.ylim(-1500, 2000)

plt.subplot(2, 2, 2)
plt.title("Beamformed")
plt.plot(channel[20000:20000+length])
plt.ylim(-1500, 2000)

plt.show()
