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

def get_color_contours(frame, color):
	# The "contour" of a color is the set of points in the
	# image that have the same color as the color.
	# This is equivalent to finding the points in the image
	# that have the same dot product as the color.
	dot = get_color_match(frame, color)
	contours = np.where(dot >= 0.9)
	return contours

def dilate_erode(image, dilations, erosions):
	kernel = np.ones((3, 3), np.uint8)
	# Dilate and erode the image to remove noise.
	for _ in range(dilations):
		image = cv2.dilate(image, kernel)
	for _ in range(erosions):
		image = cv2.erode(image, kernel)
	return image

desired_color = np.array([40, 0, 255])

while True:
	_, frame = cap.read()

	# \frac{1}{1+e^{-\left(10\left(x-0.5\right)\right)}}

	dot = get_color_match(frame, desired_color)
	dot_with_axis = dot[:, :, np.newaxis]
	scaling = 1 / (1 + np.exp(-100 * (dot_with_axis - 0.95)))
	conv = frame * scaling + (np.mean(frame, axis=2, keepdims=True)) * (1 - scaling)

	color_match = dot_with_axis
	# color_match -= np.min(color_match)
	# color_match /= np.max(color_match)
	color_match_pixels = ((color_match) * 255).astype(np.uint8)
	# color_match_pixels = cv2.equalizeHist(color_match_pixels)
	color_match_pixels = cv2.bilateralFilter(color_match_pixels, 9, 75, 75)
	# color_match_pixels = dilate_erode(color_match_pixels, 3, 4)
	# color_match_pixels = cv2.cvtColor(color_match_pixels, cv2.COLOR_GRAY2BGR)

	# print(color_match_pixels.shape)

	contours, hierarchy = cv2.findContours((color_match > 0.9).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
	contours = sorted(contours, key=cv2.contourArea, reverse=True)

	# print(contours)

	mask: np.ndarray = np.zeros(frame.shape[:-1], np.uint8)
	for i, contour in enumerate(contours):
		moments = cv2.moments(contour)
		if moments['m00'] > 0:
			x = int(moments['m10'] / moments['m00'])
			y = int(moments['m01'] / moments['m00'])

			# create a mask for the contour
			mask.fill(0)
			cv2.drawContours(mask, contours, i, 1, -1)

			# find the average color match
			average_color_match = np.sum(color_match[:, :, 0] * mask) / np.sum(mask)

			# print(average_color_match)

			if average_color_match > 0.95:
				cv2.circle(conv, (x, y), 3, (0, int(255 * average_color_match), 0), -1)

	# show(color_match_pixels)
	show(conv.astype(np.uint8))

	if cv2.waitKey(1) & 0xFF == ord('q'):
		break
