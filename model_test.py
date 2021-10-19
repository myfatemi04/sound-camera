
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from av163 import create_stream, load_annotated_dataset_from_path
from model import calculate_average_loss, train
from models.alexa import AlexaNet, alexa_loss_fn


def create_chunks(waveforms, positions, chunk_size):
	"""
	Returns array[chunk][frame] = waveform, array[chunk][frame][speaker #] = [x, y, z]
	"""

	frame_count = waveforms.shape[1]

	Waveforms = []
	Likelihoods = []
	for x in range(0, frame_count, chunk_size):
		if x + chunk_size > frame_count:
			break

		waveform = waveforms[:, x:x+chunk_size]
		position = positions[:, x:x+chunk_size]

		max_db = np.max(waveform) - np.min(waveform)
		if max_db == 0:
			continue

		if (np.max(waveform) - np.min(waveform)) > 0:
			waveform = (waveform - np.min(waveform)) / (np.max(waveform) - np.min(waveform))

			Waveforms.append(waveform)
			Likelihoods.append(position)

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	return Waveforms, Likelihoods

def test_train():
	prefix = 'seq02-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	# waveforms[microphone #][frame #]
	# positions[position stream #][frame #][x, y, z]
	waveforms, positions = create_stream(dataset)

	# Chop up waveforms and likelihoods so we can make a training set
	window_size = 16000

	waveform_chunks, position_chunks = create_chunks(waveforms, positions, window_size)
	# position_chunks[chunk][position stream #][frame] = [x, y, z]
	position_chunks = position_chunks[:, :, 0]
	# position_chunks[chunk][position stream #] = [x, y, z]

	kfold = KFold(n_splits=5, shuffle=True)

	accuracies = []
	for train_indexes, validation_indexes in kfold.split(waveform_chunks):
		model = AlexaNet(8, window_size)
		with torch.autograd.anomaly_mode.set_detect_anomaly(True):
			train(
				model,
				waveform_chunks[train_indexes],
				position_chunks[train_indexes],
				# placeholder for intensities
				np.ones(position_chunks[train_indexes].shape[:-1]),
				epochs=10,
				batch_size=256,
			)
		accuracy = calculate_average_loss(
			model, 
			waveform_chunks[validation_indexes],
			position_chunks[validation_indexes],
			alexa_loss_fn,
		)
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		show_plots = True
		if show_plots:
			plt.tight_layout()
			plt.subplots_adjust(wspace=0.5, hspace=0.5)

			with torch.no_grad():
				pred_proba = model(torch.tensor(waveform_chunks[validation_indexes])).detach().numpy()
				true_proba = position_chunks[validation_indexes]

				print(pred_proba.shape, true_proba.shape)

				for i in range(8):
					plt.subplot(2, 4, i + 1)
					plt.scatter(true_proba[:, i], pred_proba[:, i])
					plt.plot([0, 1], [0, 1], 'k--')
					plt.title(f"{i}")

				plt.show()

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
