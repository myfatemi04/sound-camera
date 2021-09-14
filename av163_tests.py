import av163

def test_iterate_synchronized_data(folder: str, prefix: str):
	dataset = av163.load_annotated_dataset_from_path(folder, prefix)
	first_array_microphone_data = dataset.microphone_array_data_multiple_arrays[0]
	for timestamp, all_frames, position_indexes \
		in av163.iterate_synchronized_data(
			first_array_microphone_data,
			dataset.positional_data,
			640
		):
		print(timestamp, all_frames.shape, position_indexes)

if __name__ == '__main__':
	test_iterate_synchronized_data('av163_annotated/seq01-1p-0000', 'seq01-1p-0000')
