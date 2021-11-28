from pathlib import Path

import pandas as pd
import torch
import torch.utils.data

from model import SoundClassifier
from preprocessing import SoundDataset

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def train(model: torch.nn.Module, train_dl: torch.utils.data.DataLoader, epochs: int):
	loss_fn = torch.nn.CrossEntropyLoss()
	optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
	scheduler = torch.optim.lr_scheduler.OneCycleLR(
		optimizer,
		max_lr=0.001,
		steps_per_epoch=int(len(train_dl)),
		epochs=epochs,
		anneal_strategy='linear'
	)

	# Repeat for each epoch
	for epoch in range(epochs):
		running_loss = 0.0
		correct = 0
		total = 0

		# Repeat for each batch in the training set
		for i, data in enumerate(train_dl):
			# Get the input features and target labels, and put them on the GPU
			x, y_true_probabilities = data[0].to(device), data[1].to(device)

			# Normalize the inputs
			x = (x - x.mean()) / x.std()

			optimizer.zero_grad()
			y_pred = model(x)
			loss = loss_fn(y_pred, y_true_probabilities)
			loss.backward()
			optimizer.step()
			scheduler.step()

			# Get the predicted class with the highest score
			_, prediction = torch.max(y_pred, 1)
			# Count of predictions that matched the target label
			correct += (prediction == y_true_probabilities).sum().item()
			total += prediction.shape[0]
			
			running_loss += loss.item()
		
		# Print stats at the end of the epoch
		batch_count = len(train_dl)
		average_loss = running_loss / batch_count
		accuracy = correct / total
		print(f'Epoch: {epoch}, Loss: {average_loss:.2f}, Accuracy: {accuracy:.2f}')

	print('Finished Training')


def main():
	dataset_path = Path('D:/MLData/Urban Sound 8K/UrbanSound8K')

	# Read metadata file
	metadata_file = dataset_path/'metadata'/'UrbanSound8K.csv'
	df = pd.read_csv(metadata_file)

	# Construct file path by concatenating fold and file name
	df['relative_path'] = '/audio/fold' + df['fold'].astype(str) + '/' + df['slice_file_name'].astype(str)

	# Take relevant columns
	df = df[['relative_path', 'classID']]
	print(df.head())

	dataset = SoundDataset(df, dataset_path)
	size = len(dataset)

	train_size = int(size * 0.8)
	val_size = size - train_size

	import torch.utils.data

	# Create train and validation datasets
	train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

	# Create data loaders
	batch_size = 32
	train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

	model = SoundClassifier().to(device)

	train(model, train_loader, epochs=10)

	torch.save(model.state_dict(), 'sound-classifier.pt')


if __name__ == '__main__':
	main()
