import torch
import torch.nn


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
