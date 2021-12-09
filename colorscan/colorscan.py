import cv2
import numpy as np

cap = cv2.VideoCapture(0)

def show(frame, window_name='frame'):
	cv2.imshow(window_name, frame[:, ::-1])

def get_color_match(frame, color):
	# Colors can be thought of conceptually as 3D vectors,
	# The elements of which can be any orthogonal basis.
	# The "match" between two colors is essentially the
	# dot product between the two vectors. This is equivalent
	# to the cosine of the angle between the two vectors.
	dot = np.inner(frame, color) / (np.linalg.norm(frame, axis=2) * np.linalg.norm(color))
	return dot

def get_color_contours(frame, color, threshold):
	# Threshold determines which pixels are considered to be part of the color.
	# This is used to determine which pixels can be part of the contour.
	# Threshold should be from 0 to 1.
	# The "contour" of a color is the set of points in the
	# image that have the same color as the color.
	# This is equivalent to finding the points in the image
	# that have the same dot product as the color.
	color_match = get_color_match(frame, color)[:, :, np.newaxis]
	color_match_pixels = ((color_match) * 255).astype(np.uint8)
	color_match_pixels = cv2.bilateralFilter(color_match_pixels, 9, 75, 75)

	contours, _ = cv2.findContours((color_match > threshold).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
	contours = sorted(contours, key=cv2.contourArea, reverse=True)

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
			contour_match = np.sum(color_match[:, :, 0] * mask) / np.sum(mask)

			yield (contour, contour_match, (x, y))

def dilate_erode(image, dilations, erosions):
	kernel = np.ones((3, 3), np.uint8)
	# Dilate and erode the image to remove noise.
	for _ in range(dilations):
		image = cv2.dilate(image, kernel)
	for _ in range(erosions):
		image = cv2.erode(image, kernel)
	return image

def get_color_enhanced_image(frame, color) -> np.ndarray:
	match = get_color_match(frame, color)
	proportion = 1 / (1 + np.exp(-100 * (match - 0.95)))
	proportion = proportion[:, :, np.newaxis]
	gray_frame = (np.mean(frame, axis=2, keepdims=True))
	return frame * proportion + gray_frame * (1 - proportion)

def get_calibration_basis(landmarks):
	# Calibrates the camera to the plane based on three landmarks.
	# Assumes that the landmarks are oriented in the bottom left of the image.
	# Assumes the top-most landmark is at the back.
	# After that, assumes the right-most landmark is at the right.
	# The remaining landmark is the center.
	# This function returns the origin, the x-axis, and the y-axis.
	# Remember, images are flipped along the Y axis

	print(landmarks)

	topmost_idx = max(range(len(landmarks)), key=lambda i: -landmarks[i][1])
	topmost = landmarks[topmost_idx]
	landmarks = landmarks[topmost_idx + 1:] + landmarks[:topmost_idx]
	# !!! flipped 
	rightmost_idx = max(range(len(landmarks)), key=lambda i: -landmarks[i][0])
	rightmost = landmarks[rightmost_idx]
	landmarks = landmarks[rightmost_idx + 1:] + landmarks[:rightmost_idx]
	center = landmarks[0]

	print(topmost, rightmost, center)

	i = (rightmost[0] - center[0], rightmost[1] - center[1])
	j = (topmost[0] - center[0], topmost[1] - center[1])

	return (center, i, j)

def get_transformed_position(origin, i, j, position):
	# Transforms a position from the plane to the camera.
	# The origin is the center of the camera.
	# The i and j vectors are the x and y axes of the camera.
	# The position is a tuple of the x and y coordinates of the position.
	
	# Find relative positions.
	x = position[0] - origin[0]
	y = position[1] - origin[1]

	# x dot i, y dot j
	return (x * i[0] + y * i[1], x * j[0] + y * j[1])

def get_transform_to_plane_position(landmarks):
	if len(landmarks) < 3:
		return None

	# Returns a function that transforms a position from the camera to a position on the plane.
	origin, i, j = get_calibration_basis(landmarks)
	return lambda position: get_transformed_position(origin, i, j, position)

transform_to_plane_position = None
origin = None
i = None
j = None

# calibration_color = np.array([40, 0, 255])
calibration_color = np.array([20, 20, 163])
# detection_color = np.array([3, 252, 28])
detection_color = np.array([37, 90, 25])

estimated_locations_canvas = np.zeros((640, 480, 3), dtype=np.uint8)

while True:
	_, frame = cap.read()

	show(frame, "Color")

	detection_sketched = get_color_enhanced_image(frame, detection_color).astype(np.uint8)

	if transform_to_plane_position is None:
		calibration_landmarks = []
		for shape, match, center in get_color_contours(frame, calibration_color, 0.9):
			if match > 0.7:
				calibration_landmarks.append(center)

		if len(calibration_landmarks) == 3:
			origin, i, j = get_calibration_basis(calibration_landmarks)
			transform_to_plane_position = lambda position: get_transformed_position(origin, i, j, position)
			print("Calibrated.")

	if transform_to_plane_position is not None:
		cv2.circle(detection_sketched, origin, 5, (255, 255, 255), -1)
		cv2.line(detection_sketched, origin, (origin[0] + i[0], origin[1] + i[1]), (255, 0, 0), 2)
		cv2.line(detection_sketched, origin, (origin[0] + j[0], origin[1] + j[1]), (0, 0, 255), 2)
		detection_landmarks = []
		for shape, match, center in get_color_contours(frame, detection_color, 0.9):
			if match > 0.6:
				cv2.circle(detection_sketched, center, 5, (255, 255, 255), -1)
				detection_landmarks.append(center)
		
		detection_transformed_positions = list(map(transform_to_plane_position, detection_landmarks))

		print(detection_transformed_positions)
		
		# Render the estimated locations
		estimated_locations_canvas.fill(0)
		for position in detection_transformed_positions:
			x = position[0] / np.linalg.norm(i)
			y = position[1] / np.linalg.norm(j)
			
			cv2.circle(estimated_locations_canvas, (int(x), int(y)), 5, (255, 255, 255), 1)

		show(estimated_locations_canvas, "Estimated Locations")

	show(get_color_enhanced_image(frame, calibration_color).astype(np.uint8), "Calibration markers")
	show(detection_sketched, "Detection markers")

	if cv2.waitKey(1) & 0xFF == ord('q'):
		break
