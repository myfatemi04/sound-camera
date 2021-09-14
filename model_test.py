from sklearn.model_selection import train_test_split

from model import MicrophoneArrayIntensitiesToPosition


def test_train():
	from av163 import (filter_training_data, generate_training_data,
	                   load_annotated_dataset_from_path)
	from model import test, train

	prefix = 'seq01-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	timestamps, X, y = filter_training_data(*generate_training_data(dataset))
	ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, X, y, test_size=0.2)

	model = MicrophoneArrayIntensitiesToPosition(num_microphones=8, num_output_slices=1)
	train(model, X_train, y_train)
	test(model, X_test, y_test)

if __name__ == '__main__':
	test_train()
