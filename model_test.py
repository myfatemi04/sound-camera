
def test_train():
	from model import train
	from av163 import load_annotated_dataset_from_path

	prefix = 'seq01-1p-0000'
	dataset_path = 'av163_annotated/' + prefix
	dataset = load_annotated_dataset_from_path(dataset_path, prefix)

	train(dataset)

if __name__ == '__main__':
	test_train()
