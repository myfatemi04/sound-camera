import torch

from .util import (active_positions_to_coarse_likelihoods_x_y,
                   angles_and_distances_to_positions)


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

	print(f"{coarse_loss=}, {fine_loss=}")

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

	return -torch.mean(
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

	true_angles = torch.atan2(true_y, true_x).detach()
	distances = 1 - torch.cos(true_angles - pred_angles) ** 3

	# # parallel tensors
	# # [batch][coarse] = x
	# # [batch][coarse] = y
	# pred_x, pred_y = angles_and_distances_to_positions(pred_angles, pred_distances)

	# # [batch][coarse] = distance
	# distances = (pred_x - true_x) ** 2 + (pred_y - true_y) ** 2

	# [batch] = loss
	return torch.sum(distances * true_intensity_binary) / torch.sum(true_intensity_binary)
