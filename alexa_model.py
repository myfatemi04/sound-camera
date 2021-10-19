import torch
import torch.nn as nn


class BasicBlock(nn.Module):
	"""
	Basic Block - convolutional layer, batch normalization, and ReLU activation
	"""

	def __init__(self, in_channels, out_channels, stride=1):
		super().__init__()

		self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
		self.bn1 = nn.BatchNorm1d(out_channels)
		self.relu = nn.ReLU(inplace=True)
	
	def forward(self, x: torch.Tensor):
		x = self.conv1(x)
		x = self.bn1(x)
		x = self.relu(x)
		return x

class SEBlock(nn.Module):
	"""
	Squeeze and Excitation Block - global average pooling, two dense layers, multiplication with input features
	"""
	
	def __init__(self, features: int):
		super().__init__()
		self.lin1 = nn.Linear(features, features // 2)
		self.lin2 = nn.Linear(features // 2, features)
	
	def forward(self, x: torch.Tensor):
		original_x = x
		x = torch.mean(x, dim=2)
		x = self.lin1(x)
		x = self.lin2(x)
		return original_x * x.unsqueeze(2)

class ResSEBlock(nn.Module):
	"""
	Residual + SE Block.

	"""

	def __init__(self, in_features: int, out_features: int, max_pool_size: int):
		super().__init__()
		self.basic_1 = BasicBlock(in_features, out_features)
		self.conv_1 = nn.Conv1d(out_features, out_features, kernel_size=3, stride=1)
		self.bn_1 = nn.BatchNorm1d(out_features)
		self.se = SEBlock(out_features)
		self.max_pool_size = max_pool_size
	
	def forward(self, x: torch.Tensor):
		x = self.basic_1(x)
		x = torch.dropout(x, p=0.5, train=self.training)
		x = self.conv_1(x)
		x = self.bn_1(x)
		x = x + self.se(x)
		x = torch.relu(x)
		x = torch.max_pool1d(x, kernel_size=self.max_pool_size, stride=self.max_pool_size)
		return x

def wave_norm(x: torch.Tensor):
	"""
	Normalizes waveforms to [-1, 1]
	"""
	x = x - x.min(1, keepdim=True)[0]
	x = x / x.max(1, keepdim=True)[0]
	return x * 2 - 1

class AlexaNet(nn.Module):
	def __init__(self, num_microphones: int, window_size: int):
		super().__init__()

		self.basic_1 = BasicBlock(num_microphones, num_microphones)
		self.res_1 = ResSEBlock(num_microphones, 64, max_pool_size=3)
		self.res_2 = ResSEBlock(64, 128, max_pool_size=3)
		# account for shrinking window size due to res_1 and res_2 max pooling
		window_size = (window_size // 3) // 3

		# Here, we add residual blocks until the window size <= 20.
		# The window is shrunk by a factor of 3 each time.

		res_rest = []
		while (window_size // 3) > 20:
			res_rest.append(ResSEBlock(128, 128, max_pool_size=3))
			window_size = window_size // 3

		self.res_rest = nn.ModuleList(res_rest)

		self.lin_1 = nn.Linear(128, 256)
		# output is 8 coarse likelihoods and 8 fine likelihoods, each with an angle and a distance
		self.lin_to_coarse = nn.Linear(256, 8)
		self.lin_to_angles = nn.Linear(256, 8)
		self.lin_to_distances = nn.Linear(256, 8)

	def forward(self, x: torch.Tensor):
		x = wave_norm(x)
		x = self.basic_1(x)
		x = torch.max_pool1d(x, kernel_size=3, stride=3) # 8 features
		x = self.res_1(x) # 64 features
		x = self.res_2(x) # 128 features
		for res_block in self.res_rest:
			x = res_block(x) # 128 features
		x = torch.mean(x, dim=2)

		x = self.lin_1(x)
		x = torch.relu(x)
		x = torch.dropout(x, p=0.5, train=self.training)

		coarse_likelihoods = torch.sigmoid(self.lin_to_coarse(x))
		angles = torch.tanh(self.lin_to_angles(x))
		distances = torch.tanh(self.lin_to_distances(x))
		
		return coarse_likelihoods, angles, distances

def coarse_loss(predicted_coarse_likelihoods: torch.Tensor, coarse_likelihoods: torch.Tensor):
	"""
	Computes the loss for the coarse likelihoods using mean cross entropy.
	"""

	return torch.mean(
		     coarse_likelihoods  * torch.log(1e-8 + predicted_coarse_likelihoods) +
		(1 - coarse_likelihoods) * torch.log(1e-8 + (1 - predicted_coarse_likelihoods))
	)

def fine_loss(
	# [batch][coarse] = angle
	pred_angles: torch.Tensor,
	# [batch][coarse] = distance
	pred_distances: torch.Tensor,
	# [batch][coarse] = x
	true_x: torch.Tensor,
	# [batch][coarse] = y
	true_y: torch.Tensor,
	# Only predicted positions
	true_active_regions: torch.Tensor
):
	"""
	Computes the euclidean distance between the predicted and actual positions
	for all actually active regions
	"""

	# parallel tensors
	# [batch][coarse] = x
	pred_x, pred_y = angles_and_distances_to_positions(pred_angles, pred_distances)

	# [batch][coarse] = distance
	distances = (pred_x - true_x) ** 2 + (pred_y - true_y) ** 2

	# [batch] = loss
	return torch.sum(distances * true_active_regions) / torch.sum(true_active_regions)

def angles_and_distances_to_positions(angles: torch.Tensor, distances: torch.Tensor):
	import math

	adjusted_angles = angles + torch.arange(0, angles.shape[0]).to(angles.device) * (2 * math.pi / angles.shape[0])

	x = distances * torch.cos(adjusted_angles)
	y = distances * torch.sin(adjusted_angles)

	return x, y
