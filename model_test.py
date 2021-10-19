
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from av163 import create_stream, load_annotated_dataset_from_path
from model import calculate_average_loss, train
from models.alexa import AlexaNet, alexa_loss_fn
from models.alexa.util import active_positions_to_coarse_likelihoods_x_y


def create_chunks(waveforms, positions, chunk_size, min_db: float = 35):
	"""
	Returns array[chunk][frame] = waveform, array[chunk][frame][speaker #] = [x, y, z]
	"""

	import math

	frame_count = waveforms.shape[1]

	Waveforms = []
	Likelihoods = []
	for x in range(0, frame_count, chunk_size):
		if x + chunk_size > frame_count:
			break

		waveform = waveforms[:, x:x+chunk_size]
		position = positions[:, x:x+chunk_size]

		max_db = math.log10(np.max(np.abs(waveform))) * 10
		if max_db >= min_db:
			waveform = (waveform - np.min(waveform)) / max_db

			Waveforms.append(waveform)
			Likelihoods.append(position)

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	return Waveforms, Likelihoods

def test_train():
	prefix = 'seq02-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	root_dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	waveform_chunks = []
	position_chunks = []

	# augment data by simulating microphone array rotations
	for microphones_to_rotate_by in range(8):
		dataset = root_dataset.simulate_microphone_array_rotation(microphones_to_rotate_by)

		# waveforms[microphone #][frame #]
		# positions[position stream #][frame #][x, y, z]
		waveforms, positions = create_stream(dataset)

		# Chop up waveforms and likelihoods so we can make a training set
		window_size = 16000

		waveform_chunks_, position_chunks_ = create_chunks(waveforms, positions, window_size)
		# position_chunks[chunk][position stream #][frame] = [x, y, z]
		position_chunks_ = position_chunks_[:, :, 0]
		# position_chunks[chunk][position stream #] = [x, y, z]

		waveform_chunks.extend(waveform_chunks_)
		position_chunks.extend(position_chunks_)

	waveform_chunks = np.array(waveform_chunks, dtype=np.float32)
	position_chunks = np.array(position_chunks, dtype=np.float32)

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
				epochs=20,
				batch_size=256,
			)
		accuracy = calculate_average_loss(
			model, 
			waveform_chunks[validation_indexes],
			position_chunks[validation_indexes],
			# placeholder for intensities
			np.ones(position_chunks[train_indexes].shape[:-1]),
			alexa_loss_fn,
		)
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		show_plots = True
		if show_plots:
			plt.tight_layout()
			plt.subplots_adjust(wspace=0.5, hspace=0.5)

			with torch.no_grad():
				pred_coarse, pred_angles, pred_distances = model(torch.tensor(waveform_chunks[validation_indexes]))
				true_coarse, true_x, true_y = active_positions_to_coarse_likelihoods_x_y(
					position_chunks[validation_indexes],
					np.ones(position_chunks[validation_indexes].shape[:-1]),
					8
				)

				for microphones_to_rotate_by in range(8):
					plt.subplot(2, 4, microphones_to_rotate_by + 1)
					plt.scatter(true_coarse[:, microphones_to_rotate_by], pred_coarse[:, microphones_to_rotate_by])
					plt.plot([0, 1], [0, 1], 'k--')
					plt.title(f"{microphones_to_rotate_by}")

				plt.show()

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
