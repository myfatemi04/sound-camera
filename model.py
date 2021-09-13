import torch


class MicrophoneArrayIntensitiesToPosition(torch.nn.Module):
	"""
	Converts microphone array intensities and time delays to a position.
	The position is based on a coarse location, which specifies the region,
	and an azimuthal angle, and a polar angle.
	"""

	def __init__(self, num_microphones: int, num_output_slices: int):
		super(MicrophoneArrayIntensitiesToPosition, self).__init__()
		self.dense_0 = torch.nn.Linear(num_microphones * 2, 128)
		self.dense_1 = torch.nn.Linear(128, 128)
		self.dense_2 = torch.nn.Linear(128, 128)
		self.output = torch.nn.Linear(128, num_output_slices * 3)
	
	def forward(self, intensities_and_delays: torch.Tensor):
		"""
		Dense --> Dense --> Dense --> Output
		"""
		x = self.dense_0(intensities_and_delays)
		x = torch.nn.functional.relu(x)
		x = self.dense_1(x)
		x = torch.nn.functional.relu(x)
		x = self.dense_2(x)
		x = torch.nn.functional.relu(x)
		x = self.output(x)
		return x

def loss_fn(predicted_positions: torch.Tensor, actual_positions: torch.Tensor):
	"""
	Loss function for the model.
	For each position, the loss is
	sin (azimuthal angle difference)
 * sin (polar angle difference / 2)
	"""
	loss = torch.tensor(0, requires_grad=True)
	for predicted_position, actual_position in zip(predicted_positions, actual_positions):
		predicted_region_likelihood = predicted_position[0]
		actual_region_likelihood = actual_position[0]
		azimuthal_angle_difference = predicted_position[1] - actual_position[1]
		polar_angle_difference = predicted_position[2] - actual_position[2]
		loss += torch.sin(azimuthal_angle_difference) * torch.sin(polar_angle_difference / 2)
	return loss
