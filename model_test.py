
import numpy as np


def test_train():
	print("starting model_test.test_train()")

	from sklearn.model_selection import train_test_split

	from av163 import (first_array_microphone_index_to_angle_deg,
	                   generate_impulses_db_and_angles, load_annotated_dataset_from_path)
	from model import MicrophoneArrayTimeDelaysToPosition, test, train

	print("starting load_annotated_dataset_from_path()")

	prefix = 'seq03-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	print("starting generate_training_data()")

	import pickle

	def save(*v):
		with open('data.pkl', 'wb') as timestamps_file:
			pickle.dump(v, timestamps_file) 

		print("saved data")

	def load():
		with open('data.pkl', 'rb') as tp:
			v = pickle.load(tp) 

		print("loaded data")
		
		return v

	# timestamps, (all_impulse_frames, all_angles), (all_db_short_term, all_db_long_term) = load()

	timestamps, (all_impulse_frames, all_angles), (all_db_short_term, all_db_long_term) = generate_impulses_db_and_angles(dataset)
	save(timestamps, (all_impulse_frames, all_angles), (all_db_short_term, all_db_long_term))

	# _, frames = dataset.microphone_array_data_multiple_arrays[0].read_frames()

	print(all_impulse_frames)

	last_theta = found = i = 0
	while found < 10 and i < len(all_angles):
		impulse_frames = all_impulse_frames[i]
		theta = all_angles[i][0]

		earliest_impulse_index = np.argmin(impulse_frames)

		padding = 100
		window_start = max(0, min(impulse_frames) - padding)
		window_end = min(all_db_short_term.shape[1], max(impulse_frames) + padding)

		if theta != last_theta:
			# found a unique part
			# this array contains the frames for each microphone in this section of interest
			earliest_detection_theta = first_array_microphone_index_to_angle_deg[earliest_impulse_index]
			section_db10 = all_db_short_term[:, window_start:window_end]
			section_db25 = all_db_long_term[:, window_start:window_end]
			# section_frames = frames[:, window_start:window_end]
			print(i, window_start, window_end, f"true theta: {theta * 180 / np.pi:.2f}, earliest detection theta: {earliest_detection_theta:.2f}", impulse_frames)

			import matplotlib.pyplot as plt

			plt.clf()

			channel_count = section_db10.shape[0]
			for j in range(channel_count):
				plt.subplot(channel_count, 1, j + 1)
				# plt.plot(section_frames[j], color='black')
				plt.plot(section_db10[j], color='red' if j == earliest_impulse_index else 'blue')
				plt.plot(section_db25[j], color='black')
				plt.axvline(impulse_frames[j] - window_start, color='green')
			
			plt.show()
			
			last_theta = theta
			found += 1
		i += 1

	ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, all_impulse_frames, all_angles, test_size=0.2)

	model = MicrophoneArrayTimeDelaysToPosition(num_microphones=8, num_output_slices=1)
	train(model, X_train, y_train)
	test(model, X_test, y_test)

if __name__ == '__main__':
	test_train()
