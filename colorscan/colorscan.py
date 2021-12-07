import cv2
import numpy as np

cap = cv2.VideoCapture(0)

def show(frame):
	cv2.imshow('frame', frame[:, ::-1])

desired_color = np.array([0, 0, 255])
n = np.linalg.norm(desired_color)

while True:
	_, frame = cap.read()

	dot = np.inner(frame, desired_color) / (np.linalg.norm(frame, axis=2) * n)
	dot_with_axis = dot[:, :, np.newaxis]
	scaling = 1 / (1 + np.exp(-100 * (dot_with_axis - 0.95)))

	# \frac{1}{1+e^{-\left(10\left(x-0.5\right)\right)}}

	# grayscale_dot = 256 * np.stack((dot, dot, dot), axis=2)

	conv: np.ndarray = frame * scaling + (np.mean(frame, axis=2, keepdims=True)) * (1 - scaling)

	show(conv.astype(np.uint8))

	if cv2.waitKey(1) & 0xFF == ord('q'):
		break
