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

def active_positions_to_coarse_likelihoods_x_y(
	# [speaker] = [x, y]
	active_positions_batch: torch.Tensor,
	# [speaker] = intensity
	active_position_intensities_batch: torch.Tensor,
	num_coarse_regions: int
):
	"""
	This function should only be called on data that DOES NOT NEED A GRADIENT.
	"""

	import math

	batch_size = active_positions_batch.shape[0]

	# [batch][coarse region] = total intensity
	total_intensities_batch = torch.zeros(batch_size, num_coarse_regions)
	# [batch][coarse region] = x
	X_batch = torch.zeros(batch_size, num_coarse_regions)
	# [batch][coarse region] = y
	Y_batch = torch.zeros(batch_size, num_coarse_regions)
	
	for batch in range(batch_size):
		active_positions = active_positions_batch[batch]
		active_position_intensities = active_position_intensities_batch[batch]

		for (x, y, z), intensity in zip(active_positions, active_position_intensities):
			# -2pi to 2pi radians
			angle = math.atan2(y, x)
			# 0 to 2pi radians
			angle = angle + 2 * math.pi if angle < 0 else angle
			# 0 to coarse region
			coarse_region = int(angle / (2 * math.pi / num_coarse_regions))

			total_intensities_batch[batch][coarse_region] += intensity
			X_batch[batch][coarse_region] += x * intensity
			Y_batch[batch][coarse_region] += y * intensity

		for coarse_region in range(num_coarse_regions):
			if total_intensities_batch[batch][coarse_region] > 0:
				X_batch[batch][coarse_region] /= total_intensities_batch[batch][coarse_region]
				Y_batch[batch][coarse_region] /= total_intensities_batch[batch][coarse_region]

	return total_intensities_batch, X_batch, Y_batch

def alexa_loss_fn(
	pred_coarse: torch.Tensor,
	pred_angles: torch.Tensor,
	pred_distances: torch.Tensor,
	true_positions: torch.Tensor,
	true_position_intensities: torch.Tensor,
	coarse_loss_weight: float = 0.5,
	fine_loss_weight: float = 0.5
):
	true_coarse, true_x, true_y = active_positions_to_coarse_likelihoods_x_y(
		true_positions,
		true_position_intensities,
		pred_coarse.shape[1]
	)

	coarse_loss = coarse_loss_fn(pred_coarse, true_coarse)
	fine_loss = fine_loss_fn(pred_angles, pred_distances, true_x, true_y, true_coarse)

	return coarse_loss_weight * coarse_loss + fine_loss_weight * fine_loss

def coarse_loss_fn(
	# [batch][coarse] = likelihood
	pred_coarse: torch.Tensor,
	# [batch][coarse] = ground truth
	true_coarse: torch.Tensor
):
	"""
	Computes the loss for the coarse likelihoods using mean cross entropy.
	"""

	return torch.mean(
		     true_coarse  * torch.log(1e-8 + pred_coarse) +
		(1 - true_coarse) * torch.log(1e-8 + (1 - pred_coarse))
	)

def fine_loss_fn(
	# [batch][coarse] = angle
	pred_angles: torch.Tensor,
	# [batch][coarse] = distance
	pred_distances: torch.Tensor,
	# [batch][coarse] = x
	true_x: torch.Tensor,
	# [batch][coarse] = y
	true_y: torch.Tensor,
	# make sure fine loss is only for regions with an active source
	true_intensity: torch.Tensor
):
	"""
	Computes the euclidean distance between the predicted and actual positions
	for all actually active regions
	"""

	true_intensity_binary = true_intensity > 0

	# parallel tensors
	# [batch][coarse] = x
	pred_x, pred_y = angles_and_distances_to_positions(pred_angles, pred_distances)

	# [batch][coarse] = distance
	distances = (pred_x - true_x) ** 2 + (pred_y - true_y) ** 2

	# [batch] = loss
	return torch.sum(distances * true_intensity_binary) / torch.sum(true_intensity_binary)

def angles_and_distances_to_positions(angles_batch: torch.Tensor, distances_batch: torch.Tensor):
	import math

	regions = angles_batch.shape[1]

	# adjusts angles from 0..1 to angles within the slice of the region
	adjusted_angles = angles_batch + torch.arange(0, regions).to(angles_batch.device) * (2 * math.pi / regions)

	x = distances_batch * torch.cos(adjusted_angles)
	y = distances_batch * torch.sin(adjusted_angles)

	return x, y
