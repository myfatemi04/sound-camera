
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from av163 import create_stream, load_annotated_dataset_from_path
from model import (MicrophoneArrayWaveformToLikelihoods,
                   positional_data_to_likelihoods, test, train)


def create_chunks(waveforms, likelihoods, chunk_size):
	frame_count = len(waveforms)

	Waveforms = []
	Likelihoods = []
	for x in range(0, frame_count, chunk_size):
		if x + chunk_size > frame_count:
			break

		waveform = waveforms[:, x:x+chunk_size]
		likelihood = likelihoods[:, x:x+chunk_size]

		max_db = np.max(waveform) - np.min(waveform)
		if max_db == 0:
			continue

		if (np.max(waveform) - np.min(waveform)) > 0:
			waveform = (waveform - np.min(waveform)) / (np.max(waveform) - np.min(waveform))

			Waveforms.append(waveform)
			Likelihoods.append(likelihood)

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	return Waveforms, Likelihoods

def test_train():
	prefix = 'seq45-3p-1111'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	# waveforms[microphone #][frame #]
	# positions[position stream #][frame #][.r, .theta, .phi]
	waveforms, positions = create_stream(dataset)

	thetas = positions[:, :, 1]

	# # likelihoods[microphone #][position stream #][frame #]
	# likelihoods = positional_data_to_likelihoods(positions)
	# # likelihoods[microphone #][frame #]
	# likelihoods = np.sum(likelihoods, axis=1) / likelihoods.shape[1]

	# Chop up waveforms and likelihoods so we can make a training set
	# Length of each window will be 256 frames
	window_size = 1024

	waveform_chunks, output_chunks = create_chunks(waveforms, thetas, window_size)
	
	kfold = KFold(n_splits=5, shuffle=True)

	accuracies = []
	for train_indexes, test_indexes in kfold.split(waveform_chunks):
		model = MicrophoneArrayWaveformToLikelihoods(8)
		train(model, waveform_chunks[train_indexes], output_chunks[train_indexes], epochs=16, batch_size=256)
		accuracy = test(model, waveform_chunks[test_indexes], output_chunks[test_indexes])
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		show_plots = True
		if show_plots:
			with torch.no_grad():
				pred_values = model(torch.tensor(waveform_chunks[test_indexes])).detach().numpy()
				true_values = output_chunks[test_indexes]

				plt.tight_layout()
				plt.subplots_adjust(wspace=0.5, hspace=0.5)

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
