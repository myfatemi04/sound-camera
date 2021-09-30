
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

	def save(timestamps, X, y):
		with open('data.pkl', 'wb') as timestamps_file:
			pickle.dump((timestamps, X, y), timestamps_file) 

		print("saved data")

	def load():
		with open('data.pkl', 'rb') as tp:
			timestamps, X, y = pickle.load(tp) 

		print("loaded data")
		
		return timestamps, X, y

	# timestamps, all_impulse_starts, all_db, all_angles = load()

	timestamps, all_impulse_starts, all_db, all_angles = generate_impulses_db_and_angles(dataset)
	save(timestamps, all_impulse_starts, all_db, all_angles)

	# _, frames = dataset.microphone_array_data_multiple_arrays[0].read_frames()

	last_theta = found = i = 0
	while found < 10 and i < len(all_angles):
		impulse_starts = all_impulse_starts[i]
		theta = all_angles[i][0]

		window_start = max(0, min(impulse_starts) - 10)
		window_end = min(all_db.shape[1], max(impulse_starts) + 10)

		if theta != last_theta:
			# found a unique part
			# this array contains the frames for each microphone in this section of interest
			print(all_db.shape)

			section_frames = all_db[:, window_start:window_end]
			print(window_start, window_end)

			import matplotlib.pyplot as plt

			plt.clf()

			for i in range(len(all_db)):
				plt.subplot(len(all_db), 1, i + 1)
				plt.plot(section_frames[i])
			
			plt.show()
			
			last_theta = theta
			found += 1
		i += 1

	ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, all_impulse_starts, all_angles, test_size=0.2)

	model = MicrophoneArrayTimeDelaysToPosition(num_microphones=8, num_output_slices=1)
	train(model, X_train, y_train)
	test(model, X_test, y_test)

if __name__ == '__main__':
	test_train()
