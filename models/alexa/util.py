import torch

from device import DEVICE


def wave_norm(x: torch.Tensor):
	"""
	Normalizes waveforms to [-1, 1]
	"""
	x = x - x.min(1, keepdim=True)[0]
	x = x / x.max(1, keepdim=True)[0]
	return x * 2 - 1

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
	total_intensities_batch = torch.zeros((batch_size, num_coarse_regions), requires_grad=False, device=DEVICE)
	# [batch][coarse region] = x
	X_batch = torch.zeros((batch_size, num_coarse_regions), requires_grad=False, device=DEVICE)
	# [batch][coarse region] = y
	Y_batch = torch.zeros((batch_size, num_coarse_regions), requires_grad=False, device=DEVICE)
	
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
			intensity = total_intensities_batch[batch][coarse_region].item()
			if intensity > 0:
				X_batch[batch][coarse_region] = X_batch[batch][coarse_region] / intensity
				Y_batch[batch][coarse_region] = Y_batch[batch][coarse_region] / intensity

	return total_intensities_batch, X_batch, Y_batch

def angles_and_distances_to_positions(angles_batch: torch.Tensor, distances_batch: torch.Tensor):
	import math

	regions = angles_batch.shape[1]

	# adjusts angles from 0..1 to angles within the slice of the region
	adjusted_angles = angles_batch + torch.arange(0, regions).to(angles_batch.device) * (2 * math.pi / regions)

	x = distances_batch * torch.cos(adjusted_angles)
	y = distances_batch * torch.sin(adjusted_angles)

	return x, y

