import av163
import preprocess
import spectrometer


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

def test_fft_synchronized_data(folder: str, prefix: str):
	dataset = av163.load_annotated_dataset_from_path(folder, prefix)
	first_array_microphone_data = dataset.microphone_array_data_multiple_arrays[0]

	spec = spectrometer.Spectrometer(fft_size=11)
	processor = preprocess.SoundPreprocessorMultiChannel(
		spec,
		len(first_array_microphone_data.channel_filenames)
	)

	for timestamp, all_frames, position_indexes \
		in av163.iterate_synchronized_data(
			first_array_microphone_data,
			dataset.positional_data,
			640
		):
		processor.feed_frames(all_frames, timestamp, sample_rate=16000)
		print(
			processor.individual_preprocessors[0].differences
		)


if __name__ == '__main__':
	test_fft_synchronized_data('av163_annotated/seq01-1p-0000', 'seq01-1p-0000')
