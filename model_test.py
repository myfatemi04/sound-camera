
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from av163 import create_stream, load_annotated_dataset_from_path
from device import DEVICE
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

		max_db = math.log10(np.max(np.abs(waveform)) + 1e-8) * 10
		if max_db >= min_db:
			waveform = (waveform - np.min(waveform)) / max_db

			Waveforms.append(waveform)
			Likelihoods.append(position)

	# Shapes are (num_instances, num_microphones, window_length)
	Waveforms = np.array(Waveforms, dtype=np.float32)
	Likelihoods = np.array(Likelihoods, dtype=np.float32)

	return Waveforms, Likelihoods

def load_training_data(window_size: int):
	import os
	import pickle

	pickle_file = f"av163_train_data_{window_size}.pkl"

	if os.path.exists(pickle_file):
		with open(pickle_file, "rb") as f:
			return pickle.load(f)

	waveform_chunks: np.ndarray = np.zeros((0, 8, window_size), dtype=np.float32)
	position_chunks: np.ndarray = np.zeros((0, 1, 3), dtype=np.float32)

	for subdirectory in ['seq01-1p-0000', 'seq02-1p-0000', 'seq03-1p-0000', 'seq11-1p-0100', 'seq15-1p-0100']:
		dataset_path = 'av163_annotated/' + subdirectory
		root_dataset = load_annotated_dataset_from_path(dataset_path, subdirectory)
		print("Loading", dataset_path, "...")

		# augment data by simulating microphone array rotations
		for microphones_to_rotate_by in range(8):
			dataset = root_dataset.simulate_microphone_array_rotation(microphones_to_rotate_by)

			# waveforms[microphone #][frame #]
			# positions[position stream #][frame #][x, y, z]
			waveforms, positions = create_stream(dataset)

			# Chop up waveforms and likelihoods so we can make a training set
			waveform_chunks_, position_chunks_ = create_chunks(waveforms, positions, window_size)
			# position_chunks[chunk][position stream #][frame] = [x, y, z]
			position_chunks_ = position_chunks_[:, :, 0]
			# position_chunks[chunk][position stream #] = [x, y, z]

			waveform_chunks = np.concatenate((waveform_chunks, waveform_chunks_))
			position_chunks = np.concatenate((position_chunks, position_chunks_))

	with open(pickle_file, "wb") as f:
		pickle.dump((waveform_chunks, position_chunks), f)

	return waveform_chunks, position_chunks

def test_train():
	window_size = 4000
	waveform_chunks, position_chunks = load_training_data(window_size)

	print(waveform_chunks.shape)

	kfold = KFold(n_splits=5, shuffle=True)

	pretrained = False

	accuracies = []
	for train_indexes, validation_indexes in kfold.split(waveform_chunks):
		model = AlexaNet(8, window_size).to(DEVICE)
		if pretrained:
			model.load_state_dict(torch.load("model0.pt"))
		else:
			train(
				model,
				waveform_chunks[train_indexes],
				position_chunks[train_indexes],
				# placeholder for intensities
				np.ones(position_chunks[train_indexes].shape[:-1]),
				epochs=5,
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

			torch.save(model.state_dict(), "model.pt")

			with torch.no_grad():
				to_predict = torch.tensor(waveform_chunks[validation_indexes], device=DEVICE)
				pred_coarse, pred_angles, pred_distances = model(to_predict)
				pred_coarse = pred_coarse.detach().cpu().numpy()
				pred_angles = pred_angles.detach().cpu().numpy()
				true_coarse, true_x, true_y = active_positions_to_coarse_likelihoods_x_y(
					position_chunks[validation_indexes],
					np.ones(position_chunks[validation_indexes].shape[:-1]),
					8
				)
				true_coarse = true_coarse.detach().cpu().numpy()
				true_angles = torch.atan2(true_y, true_x).detach().cpu().numpy()

				for mic in range(8):
					plt.subplot(2, 4, mic + 1)
					plt.scatter(pred_angles[:, mic], true_angles[:, mic])
					plt.xlabel("True coarse value")
					plt.ylabel("Predicted coarse value")
					plt.plot([0, 1], [0, 1], 'k--')
					plt.title(f"{mic}")

				plt.show()

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
