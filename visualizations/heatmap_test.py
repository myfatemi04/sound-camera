import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.use('agg')

fig = plt.figure(figsize=(10, 10), dpi=100)

for q in range(100):
    plt.cla()

    x = [np.random.rand() * 5 for i in range(20)]
    y = [np.random.rand() * 5 for i in range(20)]

    ax = sns.kdeplot(x, y=y, cmap="Blues", shade=True)
    ax.set_frame_on(False)

    plt.axis('off')

    def get_image(fig):
        fig.canvas.draw()
        data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        im = data.reshape((int(h), int(w), -1))
        # convert to BGR
        im = im[:, :, ::-1]
        return im

    cv2.imshow('test', get_image(fig))
    if ord('q') == cv2.waitKey(1):
        break
