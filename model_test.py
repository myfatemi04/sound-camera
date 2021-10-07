
import matplotlib.pyplot as plt
import numpy as np
import torch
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
	window_length = 4096
	frame_count = waveforms.shape[-1]
	Waveforms = []
	Likelihoods = []
	for x in range(0, frame_count, window_length):
		if x + window_length > frame_count:
			break

		waveform = waveforms[:, x:x+window_length]
		likelihood = likelihoods[:, x:x+window_length]

		waveform = (waveform - np.min(waveform)) / (np.max(waveform) - np.min(waveform))

		Waveforms.append(waveform)
		Likelihoods.append(likelihood)

	# Here: maybe check for decibel level?

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	kfold = KFold(n_splits=5, shuffle=True)

	accuracies = []
	for train_indexes, test_indexes in kfold.split(Waveforms):
		model = MicrophoneArrayWaveformToLikelihoods(8)
		train(model, Waveforms[train_indexes], Likelihoods[train_indexes], epochs=5)
		accuracy = test(model, Waveforms[test_indexes], Likelihoods[test_indexes])
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		with torch.no_grad():
			pred_values = model(torch.tensor(Waveforms[test_indexes])).detach().numpy()
			true_values = Likelihoods[test_indexes]

			plt.tight_layout()
			plt.subplots_adjust(
				left   = 0.125, # the left side of the subplots of the figure
				right  = 0.9,   # the right side of the subplots of the figure
				bottom = 0.1,   # the bottom of the subplots of the figure
				top    = 0.9,   # the top of the subplots of the figure
				wspace = 0.5,   # the amount of width reserved for blank space between subplots
				hspace = 0.5,   # the amount of height reserved for white space between subplots
			)

			for x in range(8):
				plt.subplot(2, 4, x+1)
				plt.title("Microphone " + str(x + 1))
				plt.plot([0, 1], [0, 1], color='blue')
				plt.scatter(true_values[x], pred_values[x], color='red')
				plt.xlabel("True")
				plt.ylabel("Predicted")

			plt.show()

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
