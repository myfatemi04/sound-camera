
import numpy as np


def test_train():
	print("starting model_test.test_train()")

	from sklearn.model_selection import train_test_split

	from av163 import generate_training_data, load_annotated_dataset_from_path
	from model import MicrophoneArrayTimeDelaysToPosition, test, train

	print("starting load_annotated_dataset_from_path()")

	prefix = 'seq03-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	print("starting generate_training_data()")

	import pickle

	def save(timestamps, X, y):
		with open('timestamps.pkl', 'wb') as timestamps_file:
			pickle.dump(timestamps, timestamps_file) 

		with open("X.pkl", "wb") as X_file:
			pickle.dump(X, X_file)

		with open("y.pkl", "wb") as y_file:
			pickle.dump(y, y_file)

		print("saved data")

	def load():
		with open('timestamps.pkl', 'rb') as tp:
			timestamps = pickle.load(tp) 

		with open("X.pkl", "rb") as xp:
			X = pickle.load(xp)

		with open("y.pkl", "rb") as yp:
			y = pickle.load(yp)

		print("loaded data")
		
		return timestamps, X, y


	# timestamps, X, y = generate_training_data(dataset)
	# save(timestamps, X, y)
	timestamps, X, y = load()

	ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, X, y, test_size=0.2)

	model = MicrophoneArrayTimeDelaysToPosition(num_microphones=8, num_output_slices=1)
	train(model, X_train, y_train)
	test(model, X_test, y_test)

if __name__ == '__main__':
	test_train()
