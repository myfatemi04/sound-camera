import torch
from sklearn.model_selection import train_test_split

from av163 import (AV163AnnotatedDataset, filter_training_data,
                   generate_training_data)


class MicrophoneArrayIntensitiesToPosition(torch.nn.Module):
	"""
	Converts microphone array intensities and time delays to a position.
	The position is based on a coarse location, which specifies the region,
	and an azimuthal angle, and a polar angle.
	"""

	def __init__(self, num_microphones: int, num_output_slices: int):
		super(MicrophoneArrayIntensitiesToPosition, self).__init__()
		self.dense_0 = torch.nn.Linear(num_microphones, 128)
		self.dense_1 = torch.nn.Linear(128, 128)
		self.dense_2 = torch.nn.Linear(128, 128)
		self.output = torch.nn.Linear(128, num_output_slices * 2)
	
	def forward(self, intensities_and_delays: torch.Tensor):
		"""
		Dense --> Dense --> Dense --> Output
		"""
		x = self.dense_0(intensities_and_delays)
		x = torch.functional.relu(x)
		x = self.dense_1(x)
		x = torch.functional.relu(x)
		x = self.dense_2(x)
		x = torch.functional.relu(x)
		x = self.output(x)
		return x

def loss_fn(predicted_positions: torch.Tensor, actual_positions: torch.Tensor):
	"""
	Loss function for the model. For each position, the loss is
	sin (azimuthal angle difference) * sin (polar angle difference / 2)

	As both differences between angles trend to 0, the loss trends to 0.
	"""
	loss = torch.tensor(0, requires_grad=True)
	for predicted_position, actual_position in zip(predicted_positions, actual_positions):
		# predicted_region_likelihood = predicted_position[0]
		# actual_region_likelihood = actual_position[0]
		azimuthal_angle_difference = predicted_position[1] - actual_position[1]
		polar_angle_difference = predicted_position[2] - actual_position[2]
		loss += torch.sin(azimuthal_angle_difference) * torch.sin(polar_angle_difference / 2)
	return loss

def train(dataset: AV163AnnotatedDataset):
	model = MicrophoneArrayIntensitiesToPosition(num_microphones=8, num_output_slices=3)
	optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

	timestamps, X, y = filter_training_data(*generate_training_data(dataset))
	ts_train, ts_test, X_train, X_test, y_train, y_test = train_test_split(timestamps, X, y, test_size=0.2)
	
	epochs = 100
	batch_size = 32
	for epoch in range(epochs):
		optimizer.zero_grad()
		for batch_start in range(0, len(X_train), batch_size):
			X_batch = X_train[batch_start:batch_start + batch_size]
			y_batch = y_train[batch_start:batch_start + batch_size]
			y_batch_pred = model(torch.tensor(X_batch))
			loss = loss_fn(y_batch_pred, y_batch)
			loss.backward()
			optimizer.step()

		if epoch % 10 == 0:
			print(f"Epoch {epoch}: Loss {loss.item()}")
