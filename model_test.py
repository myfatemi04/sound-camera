
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import KFold

from av163 import create_stream, load_annotated_dataset_from_path
from model import (MicrophoneArrayWaveformToLikelihoods,
                   positional_data_to_likelihoods, test, train)

def test_train():
	prefix = 'seq03-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	# waveforms[microphone #][frame #]
	# positions[position stream #][frame #]
	waveforms, positions = create_stream(dataset)

	# likelihoods[microphone #][position stream #][frame #]
	likelihoods = positional_data_to_likelihoods(positions)
	# likelihoods[microphone #][frame #]
	likelihoods = np.sum(likelihoods, axis=1)

	# Chop up waveforms and likelihoods so we can make a training set
	# Length of each window will be 256 frames
	window_length = 1024
	frame_count = waveforms.shape[-1]
	Waveforms = []
	Likelihoods = []
	for x in range(0, frame_count, window_length):
		if x + window_length > frame_count:
			break

		Waveforms.append(waveforms[:, x:x+window_length])
		Likelihoods.append(likelihoods[:, x:x+window_length])

	# Here: maybe check for decibel level?

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	kfold = KFold(n_splits=5, shuffle=True)

	accuracies = []
	for train_indexes, test_indexes in kfold.split(Waveforms):
		model = MicrophoneArrayWaveformToLikelihoods(8)
		train(model, Waveforms[train_indexes], Likelihoods[train_indexes], epochs=1)
		accuracy = test(model, Waveforms[test_indexes], Likelihoods[test_indexes])
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		import torch
		pred = model(torch.tensor([Waveforms[0]]))
		print(torch.sum(pred))

		print("Predicted:", pred)
		print("Actual:", Likelihoods[0])

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
