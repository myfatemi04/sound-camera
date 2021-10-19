import numpy as np
import torch

from alexa_model import alexa_loss_fn


class MicrophoneArrayWaveformToAngle(torch.nn.Module):
	"""
	Converts a n waveforms into n likelihood channels.
	In is a tensor of shape (batch_size, num_waveforms, num_frames), and
	out is a tensor of shape (batch_size, num_waveforms, num_frames). The
	only difference is that the input tensor is for voltage,
	and the output tensor is the likelihood of a sound coming
	from that direction.

	The "likelihood" is measured as 1 - sigmoid(((true angle - estimated angle) / radius) ** 2).
	This produces a bell-shaped curve, with a width adjustable by the radius hyperparameter.

	This is based on 

	MODEL ARCHITECTURE:
	```text
	Input
	Conv1D of kernel size 7, stride 1, padding 3, with 32 features.
	MaxPool1D of kernel size 2, stride 2.
	ReLU.

	Conv1D of kernel size 3, stride 1, padding 1, with 16 features.
	Conv1D of kernel size 3, stride 1, padding 1, with 8 features.
	ReLU.
	```
	"""

	def __init__(self, num_input_channels: int):
		super().__init__()

		self.conv1d_1 = torch.nn.Conv1d(num_input_channels, 32, 15, stride=1, padding=7)

		self.conv1d_2 = torch.nn.Conv1d(32, 16, 3, stride=1, padding=1)
		self.conv1d_3 = torch.nn.Conv1d(16, 8, 3, stride=1, padding=1)

		self.linear_1 = torch.nn.Linear(8, 1)

	def forward(self, x: torch.Tensor):
		x = self.conv1d_1(x)
		x = torch.relu(self.conv1d_2(x))
		x = torch.mean(self.conv1d_3(x), dim=2)
		x = torch.sigmoid(x)
		x = self.linear_1(x)
		x = x.view(x.shape[0])
		
		return x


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


def likelihoods_loss_fn(y_pred: torch.Tensor, likelihoods: torch.Tensor):
	"""
	y_pred is a tensor of shape (batch_size, num_waveforms, num_frames)
	positional_data is a tensor of the same shape. Uses cross entropy loss.

	This requires that y_pred is scaled from 0 - 1. The last layer of the network
	should be a sigmoid.
	"""
	# actual_means = torch.mean(positional_data, dim=2)

	crossentropy = likelihoods * -torch.log(y_pred) + (1 - likelihoods) * -torch.log(1 - y_pred)

	return torch.mean(crossentropy)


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

	optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

	for epoch in range(epochs):
		running_loss = 0.0
		num_batches = 0
		for batch_start in range(0, len(X_train), batch_size):
			X_batch                = torch.tensor(X_train[batch_start:batch_start + batch_size], requires_grad=True)
			true_positions_batch   = torch.tensor(true_positions[batch_start:batch_start + batch_size], requires_grad=True)
			true_intensities_batch = torch.tensor(true_intensities[batch_start:batch_start + batch_size], requires_grad=True)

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
	y_test: np.ndarray,
	batch_size = 32,
	loss_fn = likelihoods_loss_fn
):
	total_loss = 0
	num_batches = 0

	with torch.no_grad():
		for batch_start in range(0, len(X_test), batch_size):
			X_batch        = torch.tensor(X_test[batch_start:batch_start + batch_size])
			y_batch_actual = torch.tensor(y_test[batch_start:batch_start + batch_size])

			y_batch_pred = model(X_batch)
			loss = loss_fn(y_batch_pred, y_batch_actual)
			total_loss += loss.item()
			num_batches += 1

	return total_loss / num_batches

