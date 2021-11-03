import torch

class SoundClassifier(torch.nn.Module):
	def __init__(self):
		super().__init__()

		convolutional_layers_list = []
		for in_features, out_features, kernel_size in [(2, 8, 5), (8, 16, 3), (16, 32, 3), (32, 64, 3)]:
			padding = kernel_size // 2
			conv = torch.nn.Conv2d(
				in_features,
				out_features,
				kernel_size=kernel_size,
				stride=(2, 2),
				padding=padding
			)
			relu = torch.nn.ReLU()
			batch_norm = torch.nn.BatchNorm2d(out_features)
			torch.nn.init.kaiming_normal_(conv.weight, a=0.1)
			conv.bias.data.zero_()
			convolutional_layers_list += [conv, relu, batch_norm]

		self.convolutional_layers = torch.nn.Sequential(*convolutional_layers_list)

		# Linear Classifier
		self.pooling = torch.nn.AdaptiveAvgPool2d(output_size=1)
		self.linear = torch.nn.Linear(in_features=64, out_features=10)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = self.convolutional_layers(x)
		x = self.pooling(x)
		x = self.linear(x.view(x.shape[0], -1))
		return x
