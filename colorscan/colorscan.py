import cv2
import numpy as np

cap = cv2.VideoCapture(0)

def show(frame):
	cv2.imshow('frame', frame[:, ::-1])

def get_color_match(frame, color):
	# Colors can be thought of conceptually as 3D vectors,
	# The elements of which can be any orthogonal basis.
	# The "match" between two colors is essentially the
	# dot product between the two vectors. This is equivalent
	# to the cosine of the angle between the two vectors.
	dot = np.inner(frame, color) / (np.linalg.norm(frame, axis=2) * np.linalg.norm(color))
	return dot

desired_color = np.array([0, 0, 255])

while True:
	_, frame = cap.read()

	# \frac{1}{1+e^{-\left(10\left(x-0.5\right)\right)}}

	dot_with_axis = get_color_match(frame, desired_color)[:, :, np.newaxis]
	scaling = 1 / (1 + np.exp(-100 * (dot_with_axis - 0.95)))
	conv = frame * scaling + (np.mean(frame, axis=2, keepdims=True)) * (1 - scaling)

	# show(conv.astype(np.uint8))

	color_match = dot_with_axis > 0.9
	color_match_pixels = color_match * np.uint8(255)
	# dilate
	color_match_pixels = cv2.dilate(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.dilate(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.dilate(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.erode(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.erode(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.erode(color_match_pixels, np.ones((3, 3), np.uint8))
	color_match_pixels = cv2.erode(color_match_pixels, np.ones((3, 3), np.uint8))

	contours, hierarchy = cv2.findContours(color_match.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

	color_match_pixels = cv2.cvtColor(color_match_pixels, cv2.COLOR_GRAY2BGR)

	contours = sorted(contours, key=cv2.contourArea, reverse=True)

	cv2.drawContours(color_match_pixels, contours[:4], -1, (0, 0, 255), 1)

	show(color_match_pixels)

	if cv2.waitKey(1) & 0xFF == ord('q'):
		break
