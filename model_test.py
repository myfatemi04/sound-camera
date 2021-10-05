
import numpy as np

from av163 import create_stream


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

	waveforms, positions = create_stream(dataset)
	r = 0

	# ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, all_impulse_frames, all_angles, test_size=0.2)

	# model = MicrophoneArrayTimeDelaysToPosition(num_microphones=8, num_output_slices=1)
	# train(model, X_train, y_train)
	# test(model, X_test, y_test)

if __name__ == '__main__':
	test_train()
