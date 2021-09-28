from typing import Union

import numpy as np
import torch


class MicrophoneArrayIntensitiesToPosition(torch.nn.Module):
	"""
	Converts microphone array intensities and time delays to a position.
	The position is based on a coarse location, which specifies the region,
	and an azimuthal angle, and a polar angle.
	"""

	def __init__(self, num_microphones: int, num_output_slices: int):
		super().__init__()

		self.dense_0 = torch.nn.Linear(num_microphones * 2, 6)
		self.output = torch.nn.Linear(6, num_output_slices * 2)
	
	def forward(self, intensities_and_delays: torch.Tensor):
		"""
		Dense --> Dense --> Dense --> Output
		"""
		x = self.dense_0(intensities_and_delays)
		# x = torch.nn.functional.relu(x)
		# x = self.dense_1(x)
		# x = torch.nn.functional.relu(x)
		# x = self.dense_2(x)
		x = torch.nn.functional.relu(x)
		x = self.output(x)
		return x

class MicrophoneArrayTimeDelaysToPosition(torch.nn.Module):
	"""
	Converts microphone array time delays to a position.
	The position is based on a coarse location, which specifies the region,
	and an azimuthal angle, and a polar angle.
	"""

	def __init__(self, num_microphones: int, num_output_slices: int):
		super().__init__()

		self.dense_0 = torch.nn.Linear(num_microphones * 2, 6)
		self.output = torch.nn.Linear(6, num_output_slices * 2)

	def forward(self, delays: torch.Tensor):
		"""
		Dense --> Dense --> Dense --> Output
		Input is [delay1, delay2, ..., delayN]
		where N is the number of microphones.
		"""
		x = self.dense_0(delays)
		x = torch.nn.functional.relu(x)
		x = self.output(x)
		return x


def loss_fn(predicted_positions_batch: torch.Tensor, actual_positions_batch: torch.Tensor):
	"""
	Loss function for the model. For each position, the loss is
	sin (azimuthal angle difference) * sin (polar angle difference / 2)

	As both differences between angles trend to 0, the loss trends to 0.
	"""
	return torch.mean(torch.abs(
			torch.sin(predicted_positions_batch[:, 0] - actual_positions_batch[:, 0])
		# * torch.sin((predicted_positions_batch[:, 1] - actual_positions_batch[:, 1]) / 2)
	))

def loss_fn_sum(predicted_positions_batch: torch.Tensor, actual_positions_batch: torch.Tensor):
	"""
	Loss function for the model. For each position, the loss is
	sin (azimuthal angle difference) * sin (polar angle difference / 2)

	As both differences between angles trend to 0, the loss trends to 0.
	"""
	return torch.mean(
			torch.abs(torch.sin(predicted_positions_batch[:, 0] - actual_positions_batch[:, 0]))
		+ torch.abs(torch.sin((predicted_positions_batch[:, 1] - actual_positions_batch[:, 1]) / 2))
	)


def train(
	model: Union[MicrophoneArrayIntensitiesToPosition, MicrophoneArrayTimeDelaysToPosition],
	X_train: np.ndarray,
	y_train: np.ndarray
):
	optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
	
	epochs = 40
	batch_size = 32
	for epoch in range(epochs):
		running_loss = 0.0
		num_batches = 0
		for batch_start in range(0, len(X_train), batch_size):
			X_batch        = torch.tensor(X_train[batch_start:batch_start + batch_size], requires_grad=True)
			y_batch_actual = torch.tensor(y_train[batch_start:batch_start + batch_size], requires_grad=True)

			y_batch_pred = model(X_batch)
			loss = loss_fn(y_batch_pred, y_batch_actual)

			optimizer.zero_grad()
			loss.backward()
			optimizer.step()

			running_loss += loss.item()
			num_batches += 1

		print(f"Epoch {epoch}: Loss {running_loss / num_batches}")


def test(model: MicrophoneArrayIntensitiesToPosition, X_test: np.ndarray, y_test: np.ndarray):
	batch_size = 32
	total_loss = 0.0
	num_batches = 0

	with torch.no_grad():
		for batch_start in range(0, len(X_test), batch_size):
			X_batch        = torch.tensor(X_test[batch_start:batch_start + batch_size], requires_grad=True)
			y_batch_actual = torch.tensor(y_test[batch_start:batch_start + batch_size], requires_grad=True)

			y_batch_pred = model(X_batch)
			loss = loss_fn(y_batch_pred, y_batch_actual)
			total_loss += loss.item()
			num_batches += 1

		print(f"Validation loss: {total_loss / num_batches}")

	return total_loss / num_batches

