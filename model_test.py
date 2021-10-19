
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from alexa_model import AlexaNet
from av163 import create_stream, load_annotated_dataset_from_path
from model import (MicrophoneArrayWaveformToAngle, calculate_average_loss, likelihoods_loss_fn,
                   positional_data_to_likelihoods, train)


def create_chunks(waveforms, likelihoods, chunk_size):
	frame_count = waveforms.shape[1]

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
	prefix = 'seq02-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	# waveforms[microphone #][frame #]
	# positions[position stream #][frame #][.r, .theta, .phi]
	waveforms, positions = create_stream(dataset)
	# thetas[position stream #][frame #]
	thetas = positions[:, :, 1]

	likelihoods = positional_data_to_likelihoods(positions)
	# likelihoods[microphone #][position stream #][frame #]
	likelihoods = np.sum(likelihoods, axis=1) / likelihoods.shape[1]
	# likelihoods[microphone #][frame #]

	# Chop up waveforms and likelihoods so we can make a training set
	window_size = 16000

	waveform_chunks, output_chunks = create_chunks(waveforms, likelihoods, window_size)
	# (output_chunks[chunk #])[region #][frame #] = probability
	output_chunks = output_chunks.mean(axis=2)
	# (output_chunks[chunk #])[region #] = probability

	# vvv ignore this for now
	# # (output_chunks[chunk #])[position stream #][frame #]
	# output_chunks = output_chunks.reshape(output_chunks.shape[0], output_chunks.shape[-1])
	# # (output_chunks[chunk #])[frame #] = theta
	# output_chunks = output_chunks.mean(axis=1)
	# # (output_chunks[chunk #]) = theta

	kfold = KFold(n_splits=5, shuffle=True)

	microphone_angles = torch.tensor([
		np.pi * (i + 4) / 4
		for i in range(8)
	])

	def likelihoods_to_angles(likelihoods):
		# computes a weighted average of microphone angles
		# for single case, this is
		# torch.dot(predicted likelihoods, theta)
		# we use raw multiplication here because we need to do this over a batch
		angles = torch.sum(likelihoods * microphone_angles, dim=1) / torch.sum(likelihoods, dim=1)
		return angles

	def direction_of_arrival_loss_fn(predicted_theta_batch: torch.Tensor, theta_batch: torch.Tensor):
		return torch.mean(1 - torch.cos(predicted_theta_batch - theta_batch))

	def normalize_angles(a):
		return (a % (2 * np.pi) + 2 * np.pi) % (2 * np.pi)

	accuracies = []
	for train_indexes, validation_indexes in kfold.split(waveform_chunks):
		model = AlexaNet(8, window_size)
		train(
			model,
			waveform_chunks[train_indexes],
			output_chunks[train_indexes],
			epochs=10,
			batch_size=256,
			loss_fn=likelihoods_loss_fn,
		)
		accuracy = calculate_average_loss(
			model, 
			waveform_chunks[validation_indexes],
			output_chunks[validation_indexes],
			loss_fn=likelihoods_loss_fn,
		)
		print("Validation loss:", accuracy)
		accuracies.append(accuracy)

		show_plots = True
		if show_plots:
			plt.tight_layout()
			plt.subplots_adjust(wspace=0.5, hspace=0.5)

			with torch.no_grad():
				pred_proba = model(torch.tensor(waveform_chunks[validation_indexes])).detach().numpy()
				true_proba = output_chunks[validation_indexes]

				print(pred_proba.shape, true_proba.shape)

				for i in range(8):
					plt.subplot(2, 4, i + 1)
					plt.scatter(true_proba[:, i], pred_proba[:, i])
					plt.plot([0, 1], [0, 1], 'k--')
					plt.title(f"{i}")

				plt.show()

				# pred_thetas = model(torch.tensor(waveform_chunks[validation_indexes]))
				# true_thetas = output_chunks[validation_indexes]

				# pred_thetas = normalize_angles(pred_thetas)
				# true_thetas = normalize_angles(true_thetas)

				# plt.title("Scatterplot")
				# plt.plot([0, 2 * np.pi], [0, 2 * np.pi], color='blue')
				# plt.scatter(true_thetas, pred_thetas, color='red')
				# plt.xlabel("True")
				# plt.ylabel("Predicted")

				# plt.show()

	print("Average validation loss:", np.mean(accuracies))

if __name__ == '__main__':
	test_train()
