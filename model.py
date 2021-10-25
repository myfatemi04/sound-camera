import numpy as np
import torch
from device import DEVICE

from models.alexa import alexa_loss_fn


def positional_data_to_likelihoods(positional_data: np.ndarray) -> np.ndarray:
	angles = np.array([
		np.pi * (i + 4) / 4
		for i in range(8)
	])

	thetas = positional_data[:, :, 2]

	angle_similarities = np.array([
		(np.cos(thetas - angles[mic]) + 1) / 2
		for mic in range(8)
	])

	return angle_similarities


def train(
	model: torch.nn.Module,
	X_train: np.ndarray,
	true_positions: np.ndarray,
	true_intensities: np.ndarray,
	epochs = 5,
	batch_size = 32,
	verbose = True
):
	"""
	Trains the Alexa network
	"""

	optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

	for epoch in range(epochs):
		running_loss = 0.0
		num_batches = 0
		for batch_start in range(0, len(X_train), batch_size):
			X_batch = torch.tensor(
				X_train[batch_start:batch_start + batch_size],
				requires_grad=True,
				device=DEVICE
			)
			true_positions_batch = torch.tensor(
				true_positions[batch_start:batch_start + batch_size],
				requires_grad=True,
				device=DEVICE
			)
			true_intensities_batch = torch.tensor(
				true_intensities[batch_start:batch_start + batch_size],
				requires_grad=True,
				device=DEVICE
			)

			pred_coarse, pred_angles, pred_distances = model(X_batch)
			loss = alexa_loss_fn(
				pred_coarse,
				pred_angles,
				pred_distances,
				true_positions_batch,
				true_intensities_batch
			)

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

			running_loss += loss.item()
			num_batches += 1

		if verbose:
			print(f"Epoch {epoch+1}: Loss {running_loss / num_batches}")


def calculate_average_loss(
	model: torch.nn.Module,
	X_test: np.ndarray,
	true_positions: np.ndarray,
	true_intensities: np.ndarray,
	loss_fn,
	batch_size = 32,
):
	total_loss = 0
	num_batches = 0

	with torch.no_grad():
		for batch_start in range(0, len(X_test), batch_size):
			X_batch = torch.tensor(X_test[batch_start:batch_start + batch_size], device=DEVICE)
			true_positions_batch = torch.tensor(true_positions[batch_start:batch_start + batch_size], device=DEVICE)
			true_intensities_batch = torch.tensor(true_intensities[batch_start:batch_start + batch_size], device=DEVICE)

			pred_coarse, pred_angles, pred_distances = model(X_batch)
			loss = loss_fn(
				pred_coarse,
				pred_angles,
				pred_distances,
				true_positions_batch,
				true_intensities_batch
			)
			total_loss += loss.item()
			num_batches += 1

	return total_loss / num_batches

